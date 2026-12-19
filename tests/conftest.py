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


class FakeOllamaResponse:
    """Ollama'nin /api/generate cevabini taklit eder: alinti-once JSON bicimi."""

    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return {"response": json.dumps(self._payload, ensure_ascii=False)}


@pytest.fixture
def fake_llm(monkeypatch):
    """core.chatbot'un Ollama cagrilarini yakalar; gonderilen istemleri listeler."""
    import core.chatbot as chatbot

    calls = []
    answer = {"alinti": ["Test kanit cumlesi. [Kaynak 1]"], "cevap": "Sayın öğrencimiz, bu bir test cevabıdır [Kaynak 1]."}

    def fake_post(url, *args, **kwargs):
        calls.append(kwargs.get("json", {}))
        return FakeOllamaResponse(answer)

    monkeypatch.setattr(chatbot.requests, "post", fake_post)
    return calls


@pytest.fixture
def no_models(monkeypatch):
    """Vektor veritabanini ve reranker'i kapatir: arama yalnizca BM25 ile calisir."""
    import core.chatbot as chatbot

    monkeypatch.setattr(chatbot, "ENABLE_RERANKER", False)
    monkeypatch.setattr(chatbot.RAGChatbot, "_read_vector_store_count", lambda self: 0)
