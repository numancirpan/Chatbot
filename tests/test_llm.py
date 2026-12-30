"""core/llm.py: saglayicilarin istek bicimi ve hata davranisi. Ag kullanilmaz."""

import json

import pytest
import requests

from core import llm
from core.chatbot import ANSWER_SCHEMA


class FakeResponse:
    def __init__(self, payload, status=200, headers=None, text=""):
        self.payload = payload
        self.status = status
        self.status_code = status
        self.headers = headers or {}
        self.text = text

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"HTTP {self.status}")

    def json(self):
        return self.payload


@pytest.fixture
def captured(monkeypatch):
    sent = []

    def install(response):
        def fake_post(url, json=None, headers=None, timeout=None):
            sent.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
            if isinstance(response, Exception):
                raise response
            return response

        monkeypatch.setattr(llm.requests, "post", fake_post)
        return sent

    return install


def test_ollama_generate_payload(captured):
    sent = captured(FakeResponse({"response": '{"alinti": [], "cevap": "x"}'}))
    provider = llm.OllamaProvider("http://ollama.test:11434/")
    text = provider.generate_json("qwen2.5:7b", "istem", ANSWER_SCHEMA, options={"num_ctx": 8192}, timeout=12)

    assert text == '{"alinti": [], "cevap": "x"}'
    request = sent[0]
    assert request["url"] == "http://ollama.test:11434/api/generate"
    assert request["timeout"] == 12
    assert request["json"]["format"] == ANSWER_SCHEMA
    assert request["json"]["stream"] is False and request["json"]["think"] is False
    assert request["json"]["options"] == {"num_ctx": 8192}


def test_ollama_chat_mode_uses_chat_endpoint(captured):
    sent = captured(FakeResponse({"message": {"content": "{}"}}))
    assert llm.OllamaProvider("http://o.test").generate_json("hakem", "istem", {}, chat=True) == "{}"
    assert sent[0]["url"].endswith("/api/chat")
    assert sent[0]["json"]["messages"] == [{"role": "user", "content": "istem"}]


@pytest.mark.parametrize(
    "response",
    [requests.ConnectionError("kapali"), FakeResponse({}, status=500), FakeResponse({"baska": 1})],
    ids=["baglanti-yok", "http-500", "metin-yok"],
)
def test_ollama_errors_become_llm_error(captured, response):
    captured(response)
    with pytest.raises(llm.LLMError):
        llm.OllamaProvider("http://o.test").generate_json("m", "istem", {})


def test_openai_compatible_payload_and_parse(captured):
    sent = captured(FakeResponse({"choices": [{"message": {"content": '{"cevap": "ok"}'}}]}))
    provider = llm.OpenAICompatibleProvider("https://api.test/v1/", "gizli")
    text = provider.generate_json("model-x", "istem", ANSWER_SCHEMA, options={"temperature": 0.05, "stop": ["Soru:"]})

    assert text == '{"cevap": "ok"}'
    request = sent[0]
    assert request["url"] == "https://api.test/v1/chat/completions"
    assert request["headers"]["Authorization"] == "Bearer gizli"
    assert request["json"]["response_format"]["json_schema"]["schema"] == ANSWER_SCHEMA
    assert request["json"]["temperature"] == 0.05
    assert request["json"]["stop"] == ["Soru:"]


def test_openai_compatible_bad_body_is_llm_error(captured):
    captured(FakeResponse({"error": "kota doldu"}))
    with pytest.raises(llm.LLMError):
        llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {})


@pytest.fixture
def sequence(monkeypatch):
    """Her istekte siradaki cevabi doner; beklemeleri kaydeder, gercekten beklemez."""
    calls, waits = [], []

    def install(*responses):
        queue = list(responses)

        def fake_post(url, json=None, headers=None, timeout=None):
            calls.append(url)
            item = queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        monkeypatch.setattr(llm.requests, "post", fake_post)
        monkeypatch.setattr(llm.time, "sleep", waits.append)
        monkeypatch.setattr(llm.settings, "LLM_MAX_RETRIES", 2)
        monkeypatch.setattr(llm.settings, "LLM_SERVER_RETRIES", 2)
        monkeypatch.setattr(llm.settings, "LLM_RETRY_BASE_SECONDS", 2)
        return calls, waits

    return install


def _ok(text='{"cevap": "ok"}'):
    return FakeResponse({"choices": [{"message": {"content": text}}]})


def test_openai_retries_after_quota_and_respects_retry_after(sequence):
    calls, waits = sequence(FakeResponse({}, status=429, headers={"Retry-After": "7"}), _ok())
    text = llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {})
    assert text == '{"cevap": "ok"}'
    assert len(calls) == 2
    assert waits == [7.0]


def test_openai_backoff_without_retry_after_then_gives_up(sequence):
    calls, waits = sequence(*[FakeResponse({}, status=503)] * 3)
    with pytest.raises(llm.LLMError, match="3 deneme"):
        llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {})
    assert len(calls) == 3
    assert waits == [2, 4]  # son denemeden sonra beklenmez


def test_openai_quota_message_is_clear(sequence):
    sequence(*[FakeResponse({}, status=429)] * 3)
    with pytest.raises(llm.LLMError, match="HTTP 429"):
        llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {})


def test_openai_retries_connection_errors(sequence):
    calls, waits = sequence(requests.ConnectionError("koptu"), _ok())
    assert llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {}) == '{"cevap": "ok"}'
    assert len(calls) == 2


def test_openai_retries_broken_body(sequence):
    class Broken(FakeResponse):
        def json(self):
            raise ValueError("Expecting value: line 1 column 1")

    calls, waits = sequence(Broken({}), _ok())
    assert llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {}) == '{"cevap": "ok"}'
    assert len(calls) == 2


def test_openai_connect_timeout_is_short(captured):
    sent = captured(_ok())
    llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {})
    connect, read = sent[0]["timeout"]
    assert connect <= 10 and read == llm.settings.LLM_TIMEOUT_SECONDS


def test_openai_does_not_retry_client_errors(sequence):
    calls, waits = sequence(FakeResponse({"error": "anahtar gecersiz"}, status=401))
    with pytest.raises(llm.LLMError):
        llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {})
    assert len(calls) == 1 and waits == []


def test_openai_long_retry_after_gives_up_without_waiting(sequence):
    # Retry-After bekleme ust sinirini (25 sn) asiyorsa ogrenci bosuna beklemez: hemen kota hatasi.
    calls, waits = sequence(FakeResponse({}, status=429, headers={"Retry-After": "3600"}), _ok())
    with pytest.raises(llm.LLMError) as info:
        llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {})
    assert info.value.quota and len(calls) == 1 and waits == []


def test_openai_quota_waits_longer_but_within_total_limit(sequence, monkeypatch):
    # 429'da 10 sn, sonra 20 sn beklenirdi; toplam 25 sn'yi asacagi icin ikinci beklemeye girilmez.
    monkeypatch.setattr(llm.settings, "LLM_QUOTA_WAIT_SECONDS", 10)
    monkeypatch.setattr(llm.settings, "LLM_MAX_WAIT_SECONDS", 25)
    calls, waits = sequence(*[FakeResponse({}, status=429)] * 3)
    with pytest.raises(llm.LLMError, match="HTTP 429") as info:
        llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {})
    assert info.value.quota and waits == [10] and len(calls) == 2


def test_openai_reads_gemini_retry_delay(sequence):
    body = '[{"error": {"code": 429, "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "17s"}]}}]'
    calls, waits = sequence(FakeResponse({}, status=429, text=body), _ok())
    assert llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {}) == '{"cevap": "ok"}'
    assert waits == [17.0]


def test_openai_wait_is_announced(sequence):
    calls, waits = sequence(FakeResponse({}, status=429, headers={"Retry-After": "7"}), _ok())
    seen = []
    with llm.wait_notice(seen.append):
        llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {})
    assert seen == [7.0]


def test_rate_gate_queues_then_refuses():
    now = [0.0]
    gate = llm.RateGate(2, clock=lambda: now[0])
    assert gate.reserve(25) == 0.0
    now[0] = 10.0
    assert gate.reserve(25) == 0.0
    now[0] = 40.0
    assert gate.reserve(25) == 20.0  # ilk istegin yeri 60. saniyede bosalir
    assert gate.reserve(25) is None  # sonraki yer 70. saniyede: 30 sn bekleme ust siniri asar
    now[0] = 61.0
    assert gate.reserve(25) == 9.0  # 10. saniyedeki istegin yeri 70'te bosalir


def test_rate_gate_off_when_zero():
    gate = llm.RateGate(0)
    assert all(gate.reserve(0) == 0.0 for _ in range(100))


def test_provider_refuses_when_gate_is_full(sequence, monkeypatch):
    calls, waits = sequence(_ok())
    provider = llm.OpenAICompatibleProvider("https://api.test/v1", "k")
    provider.gate = llm.RateGate(1, clock=lambda: 0.0)
    provider.gate.reserve(0)
    monkeypatch.setattr(llm.settings, "LLM_MAX_WAIT_SECONDS", 25)
    with pytest.raises(llm.LLMError) as info:
        provider.generate_json("m", "istem", {})
    assert info.value.quota and calls == []


def test_openai_strips_code_fence(sequence):
    sequence(_ok('```json\n{"cevap": "ok"}\n```'))
    assert llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {}) == '{"cevap": "ok"}'


def test_gemini_style_base_url(sequence):
    calls, _ = sequence(_ok())
    llm.OpenAICompatibleProvider("https://generativelanguage.googleapis.com/v1beta/openai/", "k").generate_json("m", "x", {})
    assert calls == ["https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"]


def test_stub_follows_schema():
    provider = llm.StubProvider()
    data = json.loads(provider.generate_json("stub", "istem", ANSWER_SCHEMA))
    assert isinstance(data["alinti"], list) and data["alinti"]
    assert data["cevap"] == llm.STUB_TEXT
    judge_schema = {
        "type": "object",
        "properties": {"grounded": {"type": "boolean"}, "unsupported": {"type": "array", "items": {"type": "string"}}},
    }
    assert json.loads(provider.generate_json("stub", "x", judge_schema)) == {"grounded": True, "unsupported": [llm.STUB_TEXT]}
    assert len(provider.calls) == 2


def test_create_provider_by_name(monkeypatch):
    assert isinstance(llm.create_provider("ollama"), llm.OllamaProvider)
    assert isinstance(llm.create_provider("stub"), llm.StubProvider)
    monkeypatch.setattr(llm.settings, "LLM_API_BASE_URL", "")
    with pytest.raises(ValueError):
        llm.create_provider("openai")
    monkeypatch.setattr(llm.settings, "LLM_API_BASE_URL", "https://api.test/v1")
    assert isinstance(llm.create_provider("openai"), llm.OpenAICompatibleProvider)
    with pytest.raises(ValueError):
        llm.create_provider("bilinmeyen")


def test_chatbot_works_end_to_end_with_stub(no_models, monkeypatch):
    import core.chatbot as chatbot

    stub = llm.StubProvider()
    monkeypatch.setattr(chatbot, "get_provider", lambda: stub)
    bot = chatbot.RAGChatbot()
    result = bot.chat("Yaz okulunda en fazla kaç AKTS ders alınabilir?")
    assert llm.STUB_TEXT in result["cevap"]
    assert stub.calls and "KANITLAR" in stub.calls[0]["prompt"]
