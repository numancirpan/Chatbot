"""Kota uyarisi: gunluk kota dolunca ogrenciye ne zaman yeniden deneyecegi soylenir (modelsiz)."""

import datetime

import pytest
from fastapi.testclient import TestClient

from core.llm import LLMError
from core.prompts import daily_quota_reset_hour
from tests.conftest import RecordingProvider

QUESTION = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"
UTC = datetime.timezone.utc


@pytest.fixture
def ask(no_models, monkeypatch):
    import core.chatbot as chatbot

    def run(error, language="tr"):
        monkeypatch.setattr(chatbot, "get_provider", lambda: RecordingProvider(error=error))
        return chatbot.RAGChatbot("").chat(QUESTION, language=language)

    return run


@pytest.mark.parametrize(
    "moment, hour",
    [
        (datetime.datetime(2026, 12, 26, 9, 0, tzinfo=UTC), 11),  # kis: Pasifik gece yarisi = 11.00
        (datetime.datetime(2027, 3, 13, 9, 0, tzinfo=UTC), 11),  # yaz saatinden bir gun once
        (datetime.datetime(2027, 3, 15, 9, 0, tzinfo=UTC), 10),  # ABD yaz saati (Mart 14'ten sonra)
        (datetime.datetime(2027, 7, 1, 9, 0, tzinfo=UTC), 10),
        (datetime.datetime(2027, 11, 8, 9, 0, tzinfo=UTC), 11),  # Kasim'in ilk pazari (7) bitti
    ],
)
def test_reset_hour_follows_us_daylight_saving(moment, hour):
    assert daily_quota_reset_hour(moment) == hour


def test_daily_quota_says_when_to_try_again(ask, monkeypatch):
    import core.chatbot as chatbot

    monkeypatch.setattr(chatbot, "daily_quota_reset_hour", lambda: 11)
    result = ask(LLMError("gunluk", quota=True, quota_kind="gunluk"))
    assert result["durum"] == "kota" and result["kota_turu"] == "gunluk"
    assert "Bugünlük" in result["cevap"] and "11.00 sonrasında" in result["cevap"]
    assert result["kaynaklar"]  # ilgili belgeler yine listelenir


def test_daily_quota_in_english(ask, monkeypatch):
    import core.chatbot as chatbot

    monkeypatch.setattr(chatbot, "daily_quota_reset_hour", lambda: 10)
    result = ask(LLMError("gunluk", quota=True, quota_kind="gunluk"), language="en")
    assert "daily limit" in result["cevap"] and "after 10:00" in result["cevap"]


@pytest.mark.parametrize("kind", ["dakikalik", "yerel", ""])
def test_minute_limit_asks_to_retry_in_a_minute(ask, kind):
    result = ask(LLMError("sinir", quota=True, quota_kind=kind))
    assert result["durum"] == "kota" and result["kota_turu"] == "dakikalik"
    assert "bir dakika sonra" in result["cevap"]


def test_no_quota_type_outside_quota(ask):
    assert ask(LLMError("baglanti reddedildi"))["kota_turu"] is None


def test_eval_counts_daily_quota_answer_as_unavailable(ask, monkeypatch):
    from tests.eval_answers import deterministic_flags

    result = ask(LLMError("gunluk", quota=True, quota_kind="gunluk"))
    assert "llm_unavailable" in deterministic_flags(result["cevap"])


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_api_returns_quota_type(no_models, monkeypatch, path):
    import api
    import core.chatbot as chatbot

    monkeypatch.setattr(chatbot, "get_provider", lambda: RecordingProvider(error=LLMError("g", quota=True, quota_kind="gunluk")))
    monkeypatch.setattr(api, "_engine", None)
    monkeypatch.setattr(api, "_sessions", type(api._sessions)())
    text = TestClient(api.app).post(path, json={"query": QUESTION, "session_id": "Q", "deneme": True}).text
    compact = text.replace('": "', '":"')
    assert '"durum":"kota"' in compact and '"kota_turu":"gunluk"' in compact
