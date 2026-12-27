"""Takip sorulari: konusuz kisa soru onceki sorunun devami sayilir. Model ve Ollama gerekmez."""

import pytest

import core.chatbot as chatbot
from core.intents import is_elliptical_query
from tests.conftest import RecordingProvider


@pytest.mark.parametrize(
    "query, expected",
    [
        ("spesifik gün istiyorum", True),
        ("daha net söyler misin", True),
        ("ne kadar sürüyor", True),
        ("Zorunlu staj kaç iş günü?", False),  # konusu var (staj)
        ("Transkript nereden alınır?", False),  # konusu var (belge)
        ("Yaz okulunda en fazla kaç AKTS ders alınabilir ve ücreti nedir acaba", False),  # uzun
    ],
)
def test_is_elliptical_query(query, expected):
    assert is_elliptical_query(query) is expected


@pytest.fixture
def bot(no_models, monkeypatch):
    provider = RecordingProvider()
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    bot = chatbot.RAGChatbot()
    searched = []
    original = bot.hybrid_search

    def spy(query, *args, **kwargs):
        searched.append(query)
        return original(query, *args, **kwargs)

    monkeypatch.setattr(bot, "hybrid_search", spy)
    return bot, searched, provider.calls


def test_short_follow_up_keeps_previous_question(bot):
    bot, searched, calls = bot
    bot.chat("Yaz okulunda en fazla kaç AKTS alınabilir?")
    bot.chat("kesin sayı istiyorum")
    # Arama onceki soruyla birlikte yapilir, cevap istemi onceki konusmayi gorur.
    assert "Yaz okulunda en fazla kaç AKTS alınabilir?" in searched[-1]
    assert "Öğrenci: Yaz okulunda en fazla kaç AKTS alınabilir?" in calls[-1]["prompt"]


def test_chain_of_follow_ups_anchors_to_first_real_question(bot):
    bot, searched, _ = bot
    bot.chat("Zorunlu staj kaç iş günü?")
    bot.chat("spesifik gün istiyorum")
    bot.chat("daha net söyler misin")
    assert "Zorunlu staj kaç iş günü?" in searched[-1]
    assert "spesifik gün istiyorum" not in searched[-1]


def test_new_topic_question_does_not_carry_old_question(bot):
    bot, searched, calls = bot
    bot.chat("Zorunlu staj kaç iş günü?")
    bot.chat("Transkript nereden alınır?")
    assert searched[-1] == "Transkript nereden alınır?"
    assert "Sohbet Geçmişi:\nYok" in calls[-1]["prompt"]


def test_first_short_question_has_nothing_to_continue(bot):
    bot, searched, _ = bot
    bot.chat("ne kadar sürüyor")
    assert searched[-1] == "ne kadar sürüyor"


FOLLOW_UP_RULE = "Bu bir sohbetin devamı"
SHORT_RULE = "en çok iki kısa cümle"


def test_ilk_soruda_istem_degismez(bot):
    # K2'nin sorulari tek turludur: takip kurali onlarin istemine girmez.
    bot, _, calls = bot
    bot.chat("Yaz okulunda en fazla kaç AKTS alınabilir?")
    assert FOLLOW_UP_RULE not in calls[-1]["prompt"] and SHORT_RULE not in calls[-1]["prompt"]


def test_takipte_modele_ogrencinin_kendi_cumlesi_gider(bot):
    bot, searched, calls = bot
    bot.chat("Yaz okulunda en fazla kaç AKTS alınabilir?")
    bot.chat("yani daha az alsam sorun olmaz")
    prompt = calls[-1]["prompt"]
    assert "Yaz okulunda en fazla kaç AKTS alınabilir?" in searched[-1]  # arama onceki soruyla
    assert prompt.endswith("Öğrenci Sorusu: yani daha az alsam sorun olmaz")
    assert FOLLOW_UP_RULE in prompt and SHORT_RULE in prompt


def test_bolum_cevabinda_soru_onceki_soruyla_gider(bot):
    bot, _, calls = bot
    bot.chat("Zorunlu staj kaç iş günü?")
    bot.chat("Bilgisayar Mühendisliği")
    assert "Zorunlu staj kaç iş günü?" in calls[-1]["prompt"].rsplit("Öğrenci Sorusu:", 1)[1]


@pytest.mark.parametrize("query", ["Yaz okulu ücreti ne kadar?", "Yatay geçiş başvurusu nasıl yapılır?"])
def test_ya_ile_baslayan_yeni_konu_takip_sayilmaz(bot, query):
    bot, searched, calls = bot
    bot.chat("Transkript nereden alınır?")
    bot.chat(query)
    assert "Transkript" not in searched[-1]
    assert FOLLOW_UP_RULE not in calls[-1]["prompt"]


def test_takip_en_yakin_soruya_baglanir(bot):
    bot, searched, _ = bot
    bot.chat("Transkript nereden alınır?")
    bot.chat("Yaz okulunda en fazla kaç AKTS alınabilir?")
    bot.chat("kesin sayı istiyorum")
    assert "Yaz okulunda en fazla kaç AKTS alınabilir?" in searched[-1] and "Transkript" not in searched[-1]
