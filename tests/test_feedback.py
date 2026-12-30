"""Geri bildirim: SQLite deposu ve POST /feedback. Model ve Ollama gerekmez."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from core.feedback import FeedbackStore


def test_store_adds_and_summarizes(tmp_path):
    store = FeedbackStore(tmp_path / "sub" / "feedback.db")  # klasor yoksa olusturulur
    first = store.add(rating="up", query="Staj kaç gün?", answer="30 iş günü [Kaynak 1].")
    second = store.add(
        rating="down",
        query="Yaz okulu ne zaman?",
        answer="Bilmiyorum.",
        note="  Tarih eksik  ",
        sources=["https://example.edu/yaz-okulu"],
        language="en",
        model="gemini-test",
    )
    assert second == first + 1
    assert store.summary() == {"total": 2, "up": 1, "down": 1}

    latest = store.recent(limit=1)[0]
    assert latest["rating"] == "down"
    assert latest["note"] == "Tarih eksik"  # bastaki/sondaki bosluk kirpilir
    assert latest["sources"] == ["https://example.edu/yaz-okulu"]
    assert latest["language"] == "en" and latest["model"] == "gemini-test"
    assert [row["rating"] for row in store.recent(rating="up")] == ["up"]


def test_store_rejects_unknown_rating(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.db")
    with pytest.raises(ValueError):
        store.add(rating="meh", query="soru", answer="cevap")


def test_store_has_no_ip_or_session_columns(tmp_path):
    path = tmp_path / "feedback.db"
    FeedbackStore(path)
    columns = {row[1] for row in sqlite3.connect(path).execute("PRAGMA table_info(feedback)")}
    assert columns == {"id", "created_at", "rating", "query", "answer", "note", "sources", "language", "model", "review", "admin_note", "reason", "user_reason"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    import api

    monkeypatch.setattr(api, "_feedback_store", None)
    monkeypatch.setattr(api.settings, "FEEDBACK_DB_PATH", str(tmp_path / "feedback.db"))
    monkeypatch.setattr(api.settings, "ANSWER_MODEL", "gemini-test")
    return TestClient(api.app), api


def test_post_feedback_saves_row(client):
    http, api = client
    response = http.post(
        "/feedback",
        json={
            "rating": "down",
            "query": "Staj kaç gün?",
            "answer": "Bilmiyorum.",
            "note": "Yanlış",
            "sources": ["https://example.edu/staj", "javascript:alert(1)"],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["id"] == 1

    row = api.get_feedback_store().recent()[0]
    assert row["sources"] == ["https://example.edu/staj"]  # http(s) olmayan adres atilir
    assert row["model"] == "gemini-test"
    assert row["language"] == "tr"


@pytest.mark.parametrize(
    "payload",
    [
        {"rating": "meh", "query": "soru", "answer": "cevap"},
        {"rating": "up", "query": "", "answer": "cevap"},
        {"rating": "up", "query": "soru", "answer": "cevap", "note": "x" * 1001},
        {"rating": "up", "query": "soru", "answer": "cevap", "language": "de"},
        {"rating": "down", "query": "soru", "answer": "cevap", "user_reason": "baska"},
    ],
)
def test_post_feedback_rejects_bad_input(client, payload):
    http, api = client
    assert http.post("/feedback", json=payload).status_code == 422
    assert api.get_feedback_store().summary()["total"] == 0


def test_begenmeme_nedeni_kaydedilir_ve_suzulur(client):
    http, api = client
    base = {"query": "Staj kaç gün?", "answer": "40 gün."}
    http.post("/feedback", json={**base, "rating": "down", "user_reason": "eski"})
    http.post("/feedback", json={**base, "rating": "down"})  # neden secmek zorunlu degil; eski arayuz de boyle gonderir
    http.post("/feedback", json={**base, "rating": "up", "user_reason": "yanlis"})  # begenide nedenin anlami yok

    store = api.get_feedback_store()
    assert [row["user_reason"] for row in store.recent()] == ["", "", "eski"]
    assert [row["id"] for row in store.recent(user_reason="eski")] == [1]
    assert [row["id"] for row in store.recent(rating="down", user_reason="")] == [2]
    assert store.recent(user_reason="eski")[0]["reason"] == ""  # yoneticinin teshisi ayri sutun
    with pytest.raises(ValueError):
        store.add(rating="down", query="soru", answer="cevap", user_reason="baska")


def test_nedensiz_eski_dosya_kayitlari_korunur(tmp_path):
    """Canlidaki tablo: user_reason yok. Acilista sutun eklenir, kayit ve yonetici isaretleri kalir."""
    path = tmp_path / "canli.db"
    now = FeedbackStore(tmp_path / "saat.db")._timestamp()
    with sqlite3.connect(path) as conn:
        conn.execute(FeedbackStore.SCHEMA)
        for column in ("review TEXT NOT NULL DEFAULT 'yeni'", "admin_note TEXT NOT NULL DEFAULT ''", "reason TEXT NOT NULL DEFAULT ''"):
            conn.execute(f"ALTER TABLE feedback ADD COLUMN {column}")
        conn.execute(
            "INSERT INTO feedback (created_at, rating, query, answer, review, reason) VALUES (?, 'down', 'eski soru', 'cevap', 'incelendi', 'belge_yok')",
            (now,),
        )
        conn.execute("PRAGMA user_version = 1")
    store = FeedbackStore(path)
    store.add(rating="down", query="yeni soru", answer="cevap", user_reason="eksik")
    new, old = FeedbackStore(path).recent()  # ikinci acilis sutunu yeniden eklemeye calismaz
    assert (new["query"], new["user_reason"]) == ("yeni soru", "eksik")
    assert (old["query"], old["user_reason"], old["review"], old["reason"]) == ("eski soru", "", "incelendi", "belge_yok")
