"""API birim testleri: oturumlar, saglik kontrolu, giris dogrulama. Model ve Ollama gerekmez."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(no_models, fake_llm, monkeypatch):
    import api

    # Her test temiz bir motor ve bos oturum listesiyle baslar.
    monkeypatch.setattr(api, "_engine", None)
    monkeypatch.setattr(api, "_sessions", type(api._sessions)())
    return TestClient(api.app), api


def test_health_ok(client):
    http, _ = client
    response = http.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["chunk_count"] > 0
    assert body["session_count"] == 0


def test_sessions_keep_separate_history(client):
    http, api = client
    assert http.post("/chat", json={"query": "Zorunlu staj kaç gün?", "session_id": "A"}).status_code == 200
    assert http.post("/chat", json={"query": "Yaz okulu ne zaman başlar?", "session_id": "B"}).status_code == 200
    assert http.post("/chat", json={"query": "Peki bölünebilir mi?", "session_id": "A"}).status_code == 200

    a, b = api._sessions["A"], api._sessions["B"]
    assert len(a.message_history.messages) == 4  # 2 soru + 2 cevap
    assert len(b.message_history.messages) == 2
    # Agir kaynaklar paylasilir, gecmis paylasilmaz.
    assert a.chunks is b.chunks is api._engine.chunks
    assert a.message_history is not b.message_history
    assert len(api._engine.message_history.messages) == 0


def test_reset_memory_only_clears_that_session(client):
    http, api = client
    http.post("/chat", json={"query": "Zorunlu staj kaç gün?", "session_id": "A"})
    http.post("/chat", json={"query": "Zorunlu staj kaç gün?", "session_id": "B"})
    assert http.post("/reset-memory", json={"session_id": "A"}).json() == {"status": "ok"}
    assert len(api._sessions["A"].message_history.messages) == 0
    assert len(api._sessions["B"].message_history.messages) == 2


def test_oldest_session_is_dropped_over_limit(client, monkeypatch):
    http, api = client
    monkeypatch.setattr(api, "MAX_SESSIONS", 3)
    for i in range(5):
        http.post("/reset-memory", json={"session_id": f"s{i}"})
    assert list(api._sessions) == ["s2", "s3", "s4"]


def test_missing_session_id_uses_default_session(client):
    http, api = client
    assert http.post("/chat", json={"query": "Merhaba"}).status_code == 200
    assert api.DEFAULT_SESSION_ID in api._sessions


def test_too_long_session_id_is_rejected(client):
    http, _ = client
    response = http.post("/chat", json={"query": "Merhaba", "session_id": "x" * 129})
    assert response.status_code == 400


def test_too_short_query_is_rejected(client):
    http, _ = client
    assert http.post("/chat", json={"query": "a"}).status_code == 422


def test_llm_down_returns_sources_instead_of_500(no_models, llm_down, monkeypatch):
    import api
    from core.chatbot import LLM_UNAVAILABLE_TEXT

    monkeypatch.setattr(api, "_engine", None)
    monkeypatch.setattr(api, "_sessions", type(api._sessions)())
    response = TestClient(api.app).post("/chat", json={"query": "Yaz okulunda en fazla kaç AKTS ders alınabilir?", "session_id": "A"})

    assert response.status_code == 200
    body = response.json()
    assert LLM_UNAVAILABLE_TEXT in body["cevap"]
    assert body["kaynaklar"], "LLM kapaliyken de ilgili kaynaklar listelenmeli"
