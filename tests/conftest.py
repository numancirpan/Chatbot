"""Ortak test ayarlari.

Birim testleri (`pytest -m "not models"`) gercek modelleri, ChromaDB'yi ve Ollama'yi
kullanmaz; bu sayede GitHub Actions'ta ve modeli olmayan her makinede saniyeler icinde
calisir. Gercek arama olcumu (Katman 1) `tests/test_retrieval.py` icindedir.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class RecordingProvider:
    """Ollama yerine gecen sahte LLM: sabit alinti-once JSON doner, istemleri kaydeder."""

    name = "fake"

    def __init__(self, answer: dict | None = None, error: Exception | None = None):
        self.answer = answer or {
            "alinti": ["Test kanit cumlesi. [Kaynak 1]"],
            "cevap": "Sayın öğrencimiz, bu bir test cevabıdır [Kaynak 1].",
        }
        self.error = error
        self.calls = []

    def generate_json(self, model, prompt, schema, *, options=None, timeout=None, chat=False):
        self.calls.append({"model": model, "prompt": prompt, "options": options or {}, "chat": chat})
        if self.error:
            raise self.error
        return json.dumps(self.answer, ensure_ascii=False)

    def stream_json(self, model, prompt, schema, *, options=None, timeout=None):
        # Gercek akisi taklit eder: ayni metni 7'ser karakterlik parcalar halinde verir.
        text = self.generate_json(model, prompt, schema, options=options, timeout=timeout)
        for start in range(0, len(text), 7):
            yield text[start : start + 7]

    def list_models(self):
        return []

    def is_available(self):
        return self.error is None

    def unload(self, model):
        return None


@pytest.fixture
def fake_llm(monkeypatch):
    """core.chatbot'un LLM cagrilarini sahte saglayiciya yonlendirir; gonderilen istemleri listeler."""
    import core.chatbot as chatbot

    provider = RecordingProvider()
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    return provider.calls


@pytest.fixture
def llm_down(monkeypatch):
    """LLM'e hic ulasilamiyormus gibi davranir (Ollama kapali)."""
    import core.chatbot as chatbot
    from core.llm import LLMError

    provider = RecordingProvider(error=LLMError("baglanti reddedildi"))
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    return provider


@pytest.fixture
def no_models(monkeypatch):
    """Vektor veritabanini ve reranker'i kapatir: arama yalnizca BM25 ile calisir."""
    import core.chatbot as chatbot

    monkeypatch.setattr(chatbot, "ENABLE_RERANKER", False)
    monkeypatch.setattr(chatbot.RAGChatbot, "_read_vector_store_count", lambda self: 0)


@pytest.fixture(autouse=True)
def own_record_db(tmp_path, monkeypatch):
    """Her test kendi bos kayit dosyasiyla calisir; /chat cagiran testler gercek var/ dosyasina yazmaz."""
    from core import settings

    monkeypatch.setattr(settings, "FEEDBACK_DB_PATH", str(tmp_path / "kayitlar.db"))
    if "api" in sys.modules:
        monkeypatch.setattr(sys.modules["api"], "_feedback_store", None)
        monkeypatch.setattr(sys.modules["api"], "_question_log", None)
        monkeypatch.setattr(sys.modules["api"], "_candidate_store", None)


@pytest.fixture(autouse=True)
def no_question_limits(monkeypatch):
    """Testler tek adresten art arda sorar; soru siniri yalniz tests/test_soru_siniri.py'de aciktir."""
    from core import settings

    for name in ("BROWSER_QUESTIONS_PER_MINUTE", "BROWSER_QUESTIONS_PER_DAY", "NETWORK_QUESTIONS_PER_MINUTE", "NETWORK_QUESTIONS_PER_DAY"):
        monkeypatch.setattr(settings, name, 0)
    if "api" in sys.modules:
        monkeypatch.setattr(sys.modules["api"], "_question_limiter", None)
