"""Cevabin turu ("durum"): arayuz cevap metninden tahmin etmek yerine bunu okur (modelsiz)."""

import pytest
from fastapi.testclient import TestClient

from core import llm
from core.llm import LLMError
from tests.conftest import RecordingProvider

QUESTION = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"


@pytest.fixture
def ask(no_models, monkeypatch):
    import core.chatbot as chatbot

    def run(question=QUESTION, *, answer=None, error=None, scope=""):
        provider = RecordingProvider(answer=answer, error=error)
        monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
        return chatbot.RAGChatbot(scope).chat(question)

    return run


def test_belgeye_dayanan_cevap(ask):
    result = ask()
    assert result["durum"] == "yanit" and result["kaynaklar"]


def test_alinti_yoksa_kaynak_yok(ask):
    result = ask(answer={"alinti": [], "cevap": "Yemekhane hafta sonu açıktır."})
    assert result["durum"] == "kaynak_yok" and result["kaynaklar"] == []


def test_bolum_belli_degilse_bolum_gerekli(ask):
    assert ask("Zorunlu staj kaç iş günü?")["durum"] == "bolum_gerekli"


def test_kota_ile_kesinti_ayrilir_ve_kaynaklar_kalir(ask):
    quota = ask(error=LLMError("sinir", quota=True))
    down = ask(error=LLMError("baglanti reddedildi"))
    assert (quota["durum"], down["durum"]) == ("kota", "kesinti")
    assert quota["kaynaklar"] and down["kaynaklar"]


def test_selamlama_sohbet(ask):
    assert ask("merhaba")["durum"] == "sohbet"


def test_durum_onceki_sorudan_kalmaz(no_models, monkeypatch):
    import core.chatbot as chatbot

    provider = RecordingProvider(error=LLMError("sinir", quota=True))
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    bot = chatbot.RAGChatbot()
    assert bot.chat(QUESTION)["durum"] == "kota"
    provider.error = None
    assert bot.chat(QUESTION)["durum"] == "yanit"


def test_kota_cevabi_yogunlugu_soyler(ask):
    result = ask(error=LLMError("sinir", quota=True))
    assert "çok sayıda soru" in result["cevap"] and result["kaynaklar"]
    assert "ulaşılamıyor" in ask(error=LLMError("baglanti reddedildi"))["cevap"]


def test_akista_sira_beklemesi_durum_olarak_gorunur(no_models, monkeypatch):
    import core.chatbot as chatbot

    class Waiting(RecordingProvider):
        def stream_json(self, *args, **kwargs):
            llm._notify_wait(12.4)  # saglayici dakikalik sinir icin sira bekliyormus gibi
            yield from super().stream_json(*args, **kwargs)

    monkeypatch.setattr(chatbot, "get_provider", lambda: Waiting())
    events = []
    result = chatbot.RAGChatbot("").chat(QUESTION, on_event=lambda kind, data: events.append((kind, data)))
    statuses = [data for kind, data in events if kind == "status"]
    assert any("yaklaşık 12 saniye" in text for text in statuses)
    assert result["durum"] == "yanit"

@pytest.mark.parametrize("statuses, quota", [([429, 429], True), ([503, 503], False), ([429, 503], False), ([503, 429], True)])
def test_son_denemenin_nedeni_gecerli(monkeypatch, statuses, quota):
    class Response:
        headers = {}

        def __init__(self, status):
            self.status_code = status

    replies = [Response(status) for status in statuses]
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(llm.settings, "LLM_MAX_RETRIES", 1)
    monkeypatch.setattr(llm.settings, "LLM_SERVER_RETRIES", 1)
    with pytest.raises(LLMError) as caught:
        llm.OpenAICompatibleProvider("http://x.test", "k").generate_json("m", "istem", {})
    assert caught.value.quota is quota


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_api_durumu_dondurur(no_models, fake_llm, monkeypatch, path):
    import api

    monkeypatch.setattr(api, "_engine", None)
    monkeypatch.setattr(api, "_sessions", type(api._sessions)())
    text = TestClient(api.app).post(path, json={"query": QUESTION, "session_id": "D"}).text
    assert '"durum":"yanit"' in text.replace('": "', '":"')
