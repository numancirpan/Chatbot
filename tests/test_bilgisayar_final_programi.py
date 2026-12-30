"""Bilgisayar'in final programi: bot, Numan'in gonderdigi Google tablosunu satir satir aynen tasir.

tests/veri/bilgisayar-final.csv tablonun kendisidir (ilk hali 30 Aralik 2026'da uc kez okundu). Bolum tabloyu degistirince
sabah karsilastirmasi (pipeline/kaynak_bildir.py) veriyle birlikte yeniler; ikisi ayri kalirsa bu test duser.
"""
import csv
import re
from pathlib import Path

import pytest

from core.program_satirlari import split_rows
from core.sinav_programi import exam_row_index, live_table_note
from tests.test_uluslararasi_hedef import _bm25_bot

UNIT = "bilgisayar_muhendisligi"
TITLE = "Bilgisayar Mühendisliği - 2026-2027 Güz Final Sınav Programı"
ROWS = list(csv.DictReader((Path(__file__).parent / "veri" / "bilgisayar-final.csv").open(encoding="utf-8")))
ROW = re.compile(r"(\d+) OCAK (\S+) \| (\d\d:\d\d) \| (\d)\.SINIF \| (\S+) ([^|]+?) \| ([^|]+?)(?: \| (.+))?")
DAYS = {"Pazartesi": "PAZARTESİ", "Salı": "SALI", "Çarşamba": "ÇARŞAMBA", "Perşembe": "PERŞEMBE", "Cuma": "CUMA"}
PROJECTS = ("İBSPF 109", "MS321", "MS332", "BM439", "BM440", "BM455", "BM465", "BM471", "BM478", "BM496")


@pytest.fixture(scope="module")
def bot():
    return _bm25_bot()


@pytest.fixture(scope="module")
def chunks(bot):
    return [chunk for chunk in bot.chunks if chunk["source_title"] == TITLE]


def test_her_satir_tabloyla_ayni(chunks):
    table = [line for chunk in chunks if chunk["chunk_tipi"] == "tablo" for line in chunk["content"].splitlines()]
    found = set()
    for line in table:
        day, weekday, clock, year, codes, name, room, note = ROW.fullmatch(line).groups()
        found.add((year, codes, name, weekday, f"{int(day):02d}.01.2027", clock, room.removeprefix("Salon: "), note or ""))
    expected = set()
    for row in ROWS:
        code, name = row["ders_kodu"], row["ders_adi"]
        if " – " in name:  # kod sutununda BM101, ad sutununda "BM111 – Algoritmalar ...": iki kod da aranabilmeli
            other, name = name.split(" – ")
            code = f"{code}/{other}"
        expected.add((row["sinif"], code, name, DAYS[row["gun"]], row["tarih"], row["baslangic"], row["salon"].rstrip("."), row["not"]))
    assert len(table) == len(ROWS) and found == expected


def test_satirlar_modele_alt_alta_gider(chunks):
    for chunk in chunks:
        if chunk["chunk_tipi"] == "tablo":
            assert split_rows(chunk["content"]).splitlines() == chunk["content"].splitlines()


def test_proje_derslerine_gun_yazilmaz(chunks):
    (intro,) = [chunk["content"] for chunk in chunks if chunk["chunk_tipi"] != "tablo"]
    listed = intro.split("Proje dersleri:")[-1]
    assert all(code in listed for code in PROJECTS) and "saat-salon atanmaz" in intro
    assert not re.search(r"ocak|\d\d:\d\d", listed, re.I)
    table = " ".join(chunk["content"] for chunk in chunks if chunk["chunk_tipi"] == "tablo")
    assert not any(code in table for code in PROJECTS)


def _first(bot, query):
    return bot.new_session(UNIT).hybrid_search(query, k=20)[0]


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row["ders_kodu"])
def test_her_ders_adiyla_ve_koduyla_bulunur(bot, row):
    """Programin dersi tasiyan parcasi kanitin basindadir; tabloda iki kodu olan ders ikisiyle de bulunur."""
    *other, name = row["ders_adi"].split(" – ")
    codes = [row["ders_kodu"], *other]
    for query in [f"{name} finali ne zaman?", f"{name} final sınavı hangi salonda?", *(f"{code} final sınavı saat kaçta?" for code in codes)]:
        first = _first(bot, query)
        assert first["source_title"] == TITLE and "/".join(codes) in first["content"], query


@pytest.mark.parametrize("query, code", [
    ("Veritabanı finali ne zaman?", "BM309"), ("veri tabanı finali nerede", "BM309"), ("Nesne finali hangi gün?", "BM205/BM225"),
    ("İşletim sistemlerinin finali ne zaman?", "BM305"), ("bm 477 finali ne zaman", "BM477"), ("Gömülü Sistem Uygulamaları finali ne zaman?", "BM471"),
])
def test_ogrencinin_kisa_yazdigi_ders_de_bulunur(bot, query, code):
    first = _first(bot, query)
    assert first["source_title"] == TITLE and code in first["content"]


@pytest.mark.parametrize("query", ["Yapay Zeka finali ne zaman?", "Final notları ne zaman açıklanır?", "Final sınavına girmezsem ne olur?",
                                   "Benim final sınavlarım ne zaman?", "Veritabanı dersi hangi gün?", "Veritabanı vizesi ne zaman?"])
def test_baska_soruda_program_satiri_one_alinmaz(bot, query):
    assert exam_row_index(query, UNIT, bot.chunks) is None


def test_finallerin_ilk_gunu_programdan(bot):
    session = bot.new_session(UNIT)
    assert session.hybrid_search("Finaller ne zaman başlıyor?", k=20)[0]["source_title"] == TITLE
    assert "bölümün sınav programından" in session._scope_rule("Finaller ne zaman başlıyor?")
    assert session._exam_page_index("Veritabanı Yönetim Sistemleri final sınavı ne zaman?") is None


def test_canli_tablonun_okundugu_gun_kanitta(bot, chunks):
    text = bot._format_evidence_text([chunks[1]])
    assert "canlı Google tablosundan 30.12.2026 tarihinde okundu" in text and chunks[1]["source_url"] in text
    other = next(chunk for chunk in bot.chunks if chunk["source_title"].startswith("Makine Mühendisliği - 2026-2027 Güz Final"))
    assert live_table_note(other) == ""
