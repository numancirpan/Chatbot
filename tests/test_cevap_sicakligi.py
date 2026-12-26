"""Cevap modeline giden istek sicaklik 0 ile gider: canli bot ve K2 ayni ayari kullanir (modelsiz)."""

import core.chatbot as chatbot
from core.llm import OpenAICompatibleProvider
from core.prompts import ANSWER_SCHEMA


def test_answer_temperature_is_zero():
    assert chatbot.ANSWER_TEMPERATURE == 0


def test_answer_request_carries_zero(no_models, fake_llm):
    bot = chatbot.RAGChatbot("bilgisayar_muhendisligi")
    bot.chat("Yaz okulunda en fazla kaç AKTS ders alınabilir?")
    answer_calls = [c for c in fake_llm if "KANITLAR:" in c["prompt"]]
    assert answer_calls and answer_calls[-1]["options"]["temperature"] == 0


def test_gemini_payload_sends_zero_not_default():
    # 0 "yanlis" bir deger gibi atlanip saglayicinin varsayilanina dusmemeli.
    payload = OpenAICompatibleProvider._payload("model-x", "istem", ANSWER_SCHEMA, {"temperature": 0})
    assert payload["temperature"] == 0 and "temperature" in payload
