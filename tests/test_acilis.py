"""Sunucu acilisi: arama ilk ogrenci sormadan bir kez calisir, sorun cikarsa sunucu yine acilir."""

import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def app(no_models, fake_llm, monkeypatch):
    import api

    monkeypatch.setattr(api, "_engine", None)
    monkeypatch.setattr(api, "_sessions", type(api._sessions)())
    monkeypatch.setattr(api.settings, "ANNOUNCEMENTS_URL", "")
    return api


def _wait_for(condition):
    deadline = time.monotonic() + 30
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)
    return condition()


def test_acilista_arama_isinir_dil_modeli_cagrilmaz(app, fake_llm, monkeypatch):
    from core.chatbot import RAGChatbot

    searched = []
    search = RAGChatbot.hybrid_search
    monkeypatch.setattr(RAGChatbot, "hybrid_search", lambda self, query, **k: searched.append(search(self, query, **k)) or searched[-1])
    with TestClient(app.app) as client:
        assert _wait_for(lambda: searched)
        assert client.get("/health").json()["session_count"] == 0  # isinma bir sohbet acmaz
    assert searched[0] and not fake_llm


def test_isinma_basarisiz_olsa_da_sunucu_acilir(app, monkeypatch, capsys):
    from core.chatbot import RAGChatbot

    def broken(self, query, **k):
        raise RuntimeError("model yok")

    monkeypatch.setattr(RAGChatbot, "hybrid_search", broken)
    output = []
    with TestClient(app.app) as client:
        assert _wait_for(lambda: output.append(capsys.readouterr().out) or "isinma" in "".join(output))
        assert client.get("/health").json()["status"] == "ok"
