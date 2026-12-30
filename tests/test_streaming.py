"""Cevabin parca parca akisi: LLM akisi, cevap okuyucu, chat(on_event) ve /chat/stream."""

import json

import pytest
import requests
from fastapi.testclient import TestClient

from core import llm
from core.chatbot import ANSWER_SCHEMA
from core.prompts import AnswerStreamReader
from tests.conftest import RecordingProvider

QUESTION = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"


@pytest.mark.parametrize("size", [1, 3, 8, 1000])
def test_answer_reader_rebuilds_cevap_from_any_chunking(size):
    raw = json.dumps(
        {"alinti": ['Bir "alıntı" [Kaynak 1]'], "cevap": 'Sayın öğrencimiz,\nÜst sınır "24" AKTS\\dir. [Kaynak 1]'},
        ensure_ascii=True,  # \u00dc gibi kacislar da sinansin
    )
    reader = AnswerStreamReader()
    streamed = "".join(reader.feed(raw[i : i + size]) for i in range(0, len(raw), size))
    assert streamed == json.loads(raw)["cevap"]


def test_answer_reader_ignores_text_before_cevap():
    reader = AnswerStreamReader()
    assert reader.feed('{"alinti": ["cevap gibi gorunen alinti"], ') == ""
    assert reader.feed('"cevap": "Merhaba') == "Merhaba"
    assert reader.feed('"}') == ""


class FakeStream:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        return None

    def iter_lines(self):
        yield from self.lines


def test_ollama_stream_yields_response_pieces(monkeypatch):
    lines = [json.dumps({"response": "{\"cev"}), b"", json.dumps({"response": "ap\": \"x\"}"}), json.dumps({"done": True})]
    sent = {}

    def fake_post(url, json=None, stream=False, timeout=None):
        sent.update(url=url, stream=stream, payload=json)
        return FakeStream([line.encode() if isinstance(line, str) else line for line in lines])

    monkeypatch.setattr(llm.requests, "post", fake_post)
    pieces = list(llm.OllamaProvider("http://o.test").stream_json("m", "istem", ANSWER_SCHEMA))
    assert "".join(pieces) == '{"cevap": "x"}'
    assert sent["stream"] is True and sent["payload"]["stream"] is True and sent["url"].endswith("/api/generate")


def test_ollama_stream_connection_error_is_llm_error(monkeypatch):
    def fake_post(*args, **kwargs):
        raise requests.ConnectionError("kapali")

    monkeypatch.setattr(llm.requests, "post", fake_post)
    with pytest.raises(llm.LLMError):
        list(llm.OllamaProvider("http://o.test").stream_json("m", "istem", {}))


def test_stub_stream_falls_back_to_one_piece():
    assert len(list(llm.StubProvider().stream_json("stub", "istem", ANSWER_SCHEMA))) == 1


def test_chat_events_and_same_final_answer(no_models, monkeypatch):
    import core.chatbot as chatbot

    provider = RecordingProvider()
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    plain = chatbot.RAGChatbot().chat(QUESTION)

    events = []
    streamed = chatbot.RAGChatbot().chat(QUESTION, on_event=lambda kind, data: events.append((kind, data)))

    assert streamed == plain  # akis, son cevabi degistirmez
    kinds = [kind for kind, _ in events]
    assert kinds[:3] == ["status", "evidence", "status"]
    assert set(kinds[3:]) == {"token"}
    assert "".join(data for kind, data in events if kind == "token") == provider.answer["cevap"]


def _read_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_chat_stream_endpoint(no_models, fake_llm, monkeypatch):
    import api

    monkeypatch.setattr(api, "_engine", None)
    monkeypatch.setattr(api, "_sessions", type(api._sessions)())
    http = TestClient(api.app)

    response = http.post("/chat/stream", json={"query": QUESTION, "session_id": "S"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _read_sse(response.text)

    assert events[0] == ("status", "Resmi kaynaklarda aranıyor")
    kind, final = events[-1]
    assert kind == "done"
    assert set(final) == {"query", "cevap", "kaynaklar", "durum", "kota_turu", "oneriler", "iletisim"}
    assert final["kota_turu"] is None  # yalniz kota durumunda dolar
    assert final["kaynaklar"]
    assert any(kind == "token" for kind, _ in events)
    # oturum gecmisine normal /chat gibi yazildi
    assert len(api._sessions["S"].message_history.messages) == 2


ENGLISH_ANSWER = {"alinti": ["Test kanit cumlesi. [Kaynak 1]"], "cevap": "Sayın öğrencimiz, the limit is 24 ECTS [Kaynak 1]. However, please check with your faculty."}


def test_english_interface_answers_in_english(no_models, monkeypatch):
    import core.chatbot as chatbot

    provider = RecordingProvider(answer=ENGLISH_ANSWER)
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    events = []
    result = chatbot.RAGChatbot().chat(QUESTION, on_event=lambda k, d: events.append((k, d)), language="en")

    assert result["cevap"].startswith("Dear student,\nThe limit is 24 ECTS")
    assert "However, please check" in result["cevap"]  # Ingilizce satir filtresi Ingilizce cevapta calismaz
    assert "\n\nSources: [Kaynak 1]" in result["cevap"] and "Dayanak" not in result["cevap"]
    assert "İNGİLİZCE" in provider.calls[-1]["prompt"]
    assert events[0] == ("status", "Searching the official sources")


def test_turkish_interface_unchanged(no_models, fake_llm):
    import core.chatbot as chatbot

    result = chatbot.RAGChatbot().chat(QUESTION, language="tr")
    assert result["cevap"].startswith("Sayın öğrencimiz")
    assert "Dayanak: [Kaynak 1]" in result["cevap"]
    assert "İNGİLİZCE" not in fake_llm[-1]["prompt"]


def test_english_fixed_texts(no_models, llm_down):
    import core.chatbot as chatbot

    down = chatbot.RAGChatbot().chat(QUESTION, language="en")
    assert down["cevap"].startswith("Dear student,\nThe language model that writes answers cannot be reached")
    assert chatbot.RAGChatbot().chat("hello", language="en")["cevap"].startswith("Hello, I am here.")
    assert chatbot.RAGChatbot().chat("merhaba", language="en")["cevap"].startswith("Hello, I am here.")


def test_english_question_without_language_is_detected(no_models, fake_llm):
    import core.chatbot as chatbot

    chatbot.RAGChatbot().chat("How many ECTS can I take in summer school?")
    assert "İNGİLİZCE" in fake_llm[-1]["prompt"]


def test_chat_stream_endpoint_english(no_models, monkeypatch):
    import api
    import core.chatbot as chatbot

    monkeypatch.setattr(chatbot, "get_provider", lambda: RecordingProvider(answer=ENGLISH_ANSWER))
    monkeypatch.setattr(api, "_engine", None)
    monkeypatch.setattr(api, "_sessions", type(api._sessions)())
    http = TestClient(api.app)

    events = _read_sse(http.post("/chat/stream", json={"query": QUESTION, "session_id": "E", "language": "en"}).text)
    assert events[0] == ("status", "Searching the official sources")
    assert events[-1][1]["cevap"].startswith("Dear student,")
    plain = http.post("/chat", json={"query": QUESTION, "session_id": "E2", "language": "en"}).json()
    assert plain["cevap"].startswith("Dear student,")
    assert http.post("/chat", json={"query": QUESTION, "language": "de"}).status_code == 422
