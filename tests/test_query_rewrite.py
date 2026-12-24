"""Aramadan once sorgu duzeltme (CHATBOT_QUERY_REWRITE, varsayilan kapali) ve Ingilizce sorunun
aramada Turkceye cevrilmesi (CHATBOT_TRANSLATE_ENGLISH, varsayilan acik)."""

import json

import pytest

import core.chatbot as chatbot
from core.llm import LLMError
from core.prompts import needs_turkish_search
from tests.conftest import RecordingProvider


class RewriteThenAnswer(RecordingProvider):
    """Ilk cagrida duzeltilmis sorguyu, sonra normal cevabi doner."""

    def __init__(self, rewritten="Bütünleme sınavına kimler girebilir?", rewrite_error=None):
        super().__init__()
        self.rewritten = rewritten
        self.rewrite_error = rewrite_error

    def generate_json(self, model, prompt, schema, **kwargs):
        if schema is chatbot.REWRITE_SCHEMA:
            self.calls.append({"prompt": prompt, "kind": "rewrite"})
            if self.rewrite_error:
                raise self.rewrite_error
            return json.dumps({"sorgu": self.rewritten}, ensure_ascii=False)
        return super().generate_json(model, prompt, schema, **kwargs)


@pytest.fixture
def bot_with(no_models, monkeypatch):
    def build(provider, enabled=True):
        monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
        monkeypatch.setattr(chatbot.settings, "QUERY_REWRITE", enabled)
        bot = chatbot.RAGChatbot()
        searched = []
        original = bot.hybrid_search

        def spy(query, *args, **kwargs):
            searched.append(query)
            return original(query, *args, **kwargs)

        monkeypatch.setattr(bot, "hybrid_search", spy)
        return bot, searched

    return build


def test_disabled_by_default_makes_no_extra_call(bot_with):
    provider = RewriteThenAnswer()
    bot, searched = bot_with(provider, enabled=False)
    bot.chat("butte kimler girebilir ya")
    assert not [c for c in provider.calls if c.get("kind") == "rewrite"]
    assert searched == ["butte kimler girebilir ya"]


def test_search_uses_rewritten_query_but_answer_prompt_keeps_user_question(bot_with):
    provider = RewriteThenAnswer()
    bot, searched = bot_with(provider)
    bot.chat("butte kimler girebilir ya")
    assert searched == ["Bütünleme sınavına kimler girebilir?"]
    answer_prompt = [c for c in provider.calls if c.get("kind") != "rewrite"][0]["prompt"]
    assert "Öğrenci Sorusu: butte kimler girebilir ya" in answer_prompt


def test_rewrite_prompt_includes_previous_questions(bot_with):
    provider = RewriteThenAnswer()
    bot, _ = bot_with(provider)
    bot.chat("Yaz okulunda en fazla kaç AKTS alınır?")
    bot.chat("peki ücreti ne kadar")
    last_rewrite = [c for c in provider.calls if c.get("kind") == "rewrite"][-1]["prompt"]
    assert "- Yaz okulunda en fazla kaç AKTS alınır?" in last_rewrite


@pytest.mark.parametrize("rewritten, error", [("", None), ("x" * 500, None), ("kullanilmaz", LLMError("kapali"))])
def test_falls_back_to_original_query(bot_with, rewritten, error):
    provider = RewriteThenAnswer(rewritten=rewritten, rewrite_error=error)
    bot, searched = bot_with(provider)
    bot.chat("butte kimler girebilir ya")
    assert searched == ["butte kimler girebilir ya"]


ENGLISH_QUESTION = "How many ECTS can I take in summer school?"


def rewrites(provider):
    return [c for c in provider.calls if c.get("kind") == "rewrite"]


def test_english_question_is_searched_in_turkish_but_answered_as_asked(bot_with):
    provider = RewriteThenAnswer(rewritten="Yaz okulunda en fazla kaç AKTS alınabilir?")
    bot, searched = bot_with(provider, enabled=False)
    result = bot.chat(ENGLISH_QUESTION, language="en")
    assert searched == ["Yaz okulunda en fazla kaç AKTS alınabilir?"]
    answer_prompt = [c for c in provider.calls if c.get("kind") != "rewrite"][0]["prompt"]
    assert f"Öğrenci Sorusu: {ENGLISH_QUESTION}" in answer_prompt
    assert "İNGİLİZCE" in answer_prompt
    assert result["query"] == ENGLISH_QUESTION
    assert result["cevap"].startswith("Dear student,")


def test_turkish_question_in_english_interface_is_not_translated(bot_with):
    provider = RewriteThenAnswer()
    bot, searched = bot_with(provider, enabled=False)
    bot.chat("Yaz okulunda en fazla kaç AKTS alınır?", language="en")
    assert not rewrites(provider)
    assert searched == ["Yaz okulunda en fazla kaç AKTS alınır?"]


def test_translation_can_be_switched_off(bot_with, monkeypatch):
    provider = RewriteThenAnswer()
    bot, searched = bot_with(provider, enabled=False)
    monkeypatch.setattr(chatbot.settings, "TRANSLATE_ENGLISH", False)
    bot.chat(ENGLISH_QUESTION, language="en")
    assert not rewrites(provider)
    assert searched == [ENGLISH_QUESTION]


@pytest.mark.parametrize("error", [LLMError("kapali"), LLMError("HTTP 429", quota=True)])
def test_failed_translation_searches_with_english_text_and_still_answers(bot_with, error):
    provider = RewriteThenAnswer(rewrite_error=error)
    bot, searched = bot_with(provider, enabled=False)
    result = bot.chat(ENGLISH_QUESTION, language="en")
    assert searched == [ENGLISH_QUESTION]
    assert result["durum"] == "yanit"


def test_stream_reports_searching_before_the_translation_call(bot_with):
    provider = RewriteThenAnswer()
    bot, _ = bot_with(provider, enabled=False)
    calls_at_first_status = []
    bot.chat(ENGLISH_QUESTION, on_event=lambda kind, _: calls_at_first_status.append(len(provider.calls)), language="en")
    assert calls_at_first_status[0] == 0


@pytest.mark.parametrize(
    "query, language, expected",
    [
        ("How do I freeze my registration at Düzce University?", "tr", True),
        ("summer school limit", "en", True),
        ("Yaz okulunda en fazla kaç AKTS alınır?", "en", False),
        ("staj kac gun", "tr", False),
        ("Mezuniyet için stajın bitmesi için ne gerekir?", "tr", False),
        ("Çift anadal için ortalamam kaç olmalı?", "en", False),
        ("Bütünleme sınavına kimler girebilir?", "tr", False),
    ],
)
def test_needs_turkish_search(query, language, expected):
    assert needs_turkish_search(query, language) is expected
