"""Is takibi: durum, yonetici notu, metin aramasi ve CSV. Model ve Ollama gerekmez."""

import csv
import io
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from core.admin import AdminAuth
from core.csv_export import csv_lines, safe_cell
from core.feedback import FeedbackStore
from core.question_log import QuestionLog

PASSWORD = "test-sifresi-123"


def test_canlidaki_tablolar_kayip_olmadan_guncellenir(tmp_path):
    """2. adimin dosyasi: iki tablo da var, is takibi sutunlari yok."""
    path = tmp_path / "kayit.db"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with sqlite3.connect(path) as conn:
        conn.execute(QuestionLog.SCHEMA)
        conn.execute(FeedbackStore.SCHEMA)
        conn.execute("INSERT INTO questions (created_at, query, status) VALUES (?, 'eski soru', 'yanit')", (now,))
        conn.execute("INSERT INTO feedback (created_at, rating, query, answer) VALUES (?, 'up', 'eski', 'cevap')", (now,))
    for store in (QuestionLog(path), FeedbackStore(path), QuestionLog(path)):  # ikinci acilis da sorunsuz
        (row,) = store.recent()
        assert (row["review"], row["admin_note"]) == ("yeni", "")
    (old,) = QuestionLog(path).recent()
    # Cevaplar kaydedilmeden onceki satirlar: cevap ve sohbet bos, panel bunu soyler.
    assert (old["query"], old["answer"], old["conversation"], old["conversation_size"]) == ("eski soru", "", "", 1)
    log = QuestionLog(path)
    log.add(query="yeni soru", status="yanit", answer="yeni cevap", conversation="s1")
    assert log.recent()[0]["answer"] == "yeni cevap"


@pytest.fixture
def log(tmp_path):
    return QuestionLog(tmp_path / "kayit.db")


def test_durum_ve_not_ayri_ayri_degisir(log):
    first, second = log.add(query="a", status="yanit"), log.add(query="b", status="yanit")
    assert log.track(first, review="incelendi")["review"] == "incelendi"
    row = log.track(first, admin_note="  05321234567 aradı  ")
    assert (row["review"], row["admin_note"]) == ("incelendi", "[telefon] aradı")  # not da maskelenir
    assert log.track(first, admin_note="")["admin_note"] == ""
    assert [row["id"] for row in log.recent(review="yeni")] == [second]
    assert log.track(999, review="incelendi") is None
    with pytest.raises(ValueError):
        log.track(first, review="uydurma")


def test_takip_edilen_kayit_da_doksan_gunde_silinir(tmp_path):
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    clock = lambda: now.timestamp()
    log = QuestionLog(tmp_path / "kayit.db", clock)
    log.track(log.add(query="a", status="yanit"), review="duzeltildi", admin_note="gizli-not-izi")
    now += timedelta(days=91)
    assert log.recent() == []
    assert b"gizli-not-izi" not in log.path.read_bytes()


@pytest.mark.parametrize("text, found", [
    ("STAJ ISLAK", ["Islak imzalı staj defteri"]),  # sira onemli degil, her kelime gecmeli
    ("öğrenci işleri", ["ÖĞRENCİ İŞLERİ nerede?"]),
    ("ogrenci", ["ÖĞRENCİ İŞLERİ nerede?"]),  # Turkce harf yazmadan da bulunur
    ("%", ["ÖĞRENCİ İŞLERİ nerede?", "Islak imzalı staj defteri"]),  # joker degil; harf yoksa suzmez
    ("staj burs", []),
])
def test_turkce_harfle_arama(log, text, found):
    log.add(query="Islak imzalı staj defteri", status="yanit")
    log.add(query="ÖĞRENCİ İŞLERİ nerede?", status="yanit")
    assert [row["query"] for row in log.recent(text=text)] == found


def test_arama_notlara_ve_cevaplara_da_bakar(log, tmp_path):
    log.track(log.add(query="a", status="yanit"), admin_note="yönerge eksik")
    assert len(log.recent(text="yonerge")) == 1
    log.add(query="b", status="yanit", answer="İşyeri Eğitimi formu")
    assert [row["query"] for row in log.recent(text="isyeri egitimi")] == ["b"]
    store = FeedbackStore(tmp_path / "kayit.db")
    store.add(rating="down", query="a", answer="Harç tutarı", note="Tarih yanlış")
    assert len(store.recent(text="harc")) == len(store.recent(text="yanlış")) == 1
    assert store.recent(rating="up", text="harc") == []


# --- CSV ---


@pytest.mark.parametrize("text, expected", [
    ("=1+1", "'=1+1"),
    ("+90", "'+90"),
    ("-2", "'-2"),
    ("@SUM(A1)", "'@SUM(A1)"),
    ("  =1", "  '=1"),
    ("\t=1", "\t'=1"),
    ("＝1+1", "'＝1+1"),
    ("soru;=1", "soru;'=1"),  # dosya virgulle ya da noktali virgulle bolunurse yeni hucre
    ('soru,"=1', 'soru,"\'=1'),
    ("soru\n=1", "soru\n'=1"),
    ("2026-2027 güz, 25+25 gün; a@b", "2026-2027 güz, 25+25 gün; a@b"),
])
def test_formul_calismaz_duz_metin_bozulmaz(text, expected):
    assert safe_cell(text) == expected


def test_csv_excel_bicimi():
    rows = [{"id": 1, "query": 'tırnak " ve ;\nsatır', "sources": ["https://a", "https://b"]}]
    text = "".join(csv_lines(rows, ["id", "query", "sources"]))
    assert text.startswith("\ufeff")
    parsed = list(csv.reader(io.StringIO(text[1:], newline=""), delimiter=";"))
    assert parsed == [["id", "query", "sources"], ["1", 'tırnak " ve ;\nsatır', "https://a\nhttps://b"]]
    assert "".join(csv_lines([], ["id"])) == '\ufeff"id"\r\n'  # kayit yoksa yalniz baslik


def test_butun_kayitlar_parca_parca_okunur(log):
    for i in range(7):
        log.add(query=f"soru {i}", status="yanit" if i % 2 else "kaynak_yok")
    assert [row["query"] for row in log.every(batch=2, statuses=["yanit"])] == ["soru 5", "soru 3", "soru 1"]


# --- API ---


@pytest.fixture
def client(monkeypatch):
    import api

    monkeypatch.setattr(api, "_admin_auth", AdminAuth(PASSWORD))
    http = TestClient(api.app)
    http.headers["Authorization"] = f"Bearer {http.post('/admin/login', json={'password': PASSWORD}).json()['token']}"
    return http, api


@pytest.mark.parametrize("name", ["questions", "feedback"])
def test_panelden_durum_ve_not(client, name):
    http, api = client
    api.get_question_log().add(query="soru", status="kaynak_yok")
    api.get_feedback_store().add(rating="down", query="soru", answer="cevap")
    item = http.patch(f"/admin/{name}/1", json={"review": "duzeltildi", "admin_note": "PR açıldı"}).json()
    assert (item["review"], item["admin_note"], item["sources"]) == ("duzeltildi", "PR açıldı", [])
    assert len(http.get(f"/admin/{name}?review=duzeltildi&q=pr").json()["items"]) == 1
    assert http.get(f"/admin/{name}?review=yeni").json()["items"] == []
    assert http.patch(f"/admin/{name}/99", json={"review": "yeni"}).status_code == 404
    assert http.patch(f"/admin/{name}/1", json={"review": "uydurma"}).status_code == 422
    assert http.patch(f"/admin/{name}/1", json={"admin_note": "x" * 1001}).status_code == 422
    assert http.get(f"/admin/{name}/1").status_code == 405


@pytest.mark.parametrize("name", ["questions", "feedback"])
def test_csv_ekrandaki_suzgeci_kullanir(client, name):
    http, api = client
    for text in ("=HYPERLINK(1) staj", "burs"):
        api.get_question_log().add(query=text, status="kaynak_yok")
        api.get_feedback_store().add(rating="down", query=text, answer="cevap")
    response = http.get(f"/admin/{name}.csv?q=staj")
    assert response.headers["content-type"] == "text/csv; charset=utf-8"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-disposition"] == f'attachment; filename="{name}.csv"'
    (row,) = csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"), newline=""), delimiter=";")
    assert row["query"] == "'=HYPERLINK(1) staj" and row["review"] == "yeni"
    # Yeni sutun CSV'de unutulmasin; conversation_size sutun degil, panel icin sayilan degerdir.
    assert set(row) == set(http.get(f"/admin/{name}").json()["items"][0]) - {"conversation_size"}
