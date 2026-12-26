"""Modele giden kanit parcasi sayisi tek ayardan gelir: settings.ANSWER_CHUNKS (modelsiz)."""

import re

import pytest

from core import settings

QUESTION = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"


def _sources_in_prompt(prompt):
    evidence = prompt.split("KANITLAR:")[1].split("Öğrenci Sorusu:")[0]
    return sorted({int(n) for n in re.findall(r"^\[Kaynak (\d+)\]", evidence, flags=re.MULTILINE)})


def test_default_is_twenty():
    assert settings.ANSWER_CHUNKS == 20


@pytest.mark.parametrize("count", [3, 8])
def test_prompt_carries_configured_number_of_chunks(no_models, fake_llm, monkeypatch, count):
    import core.chatbot as chatbot

    monkeypatch.setattr(settings, "ANSWER_CHUNKS", count)
    bot = chatbot.RAGChatbot("bilgisayar_muhendisligi")
    bot.chat(QUESTION)
    found = _sources_in_prompt(fake_llm[-1]["prompt"])
    assert found == list(range(1, len(found) + 1)) and len(found) <= count
    assert len(found) == min(count, len(bot.last_answer_context)) and len(bot.last_answer_context) <= count


def test_search_asks_for_at_least_the_configured_number(no_models, fake_llm, monkeypatch):
    import core.chatbot as chatbot

    monkeypatch.setattr(settings, "ANSWER_CHUNKS", 12)
    bot = chatbot.RAGChatbot("bilgisayar_muhendisligi")
    asked = []
    original = bot.hybrid_search
    monkeypatch.setattr(bot, "hybrid_search", lambda query, k=5, **kw: asked.append(k) or original(query, k=k, **kw))
    bot.chat(QUESTION)
    assert asked and asked[-1] >= 12
