"""Aramadan once sorgu duzeltme (CHATBOT_QUERY_REWRITE). Varsayilan kapali."""

import json

import pytest

import core.chatbot as chatbot
from core.llm import LLMError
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
