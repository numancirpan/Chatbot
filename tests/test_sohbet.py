"""Sohbet katmani: selam, duygu, kriz (core/sohbet.py). Model ve Ollama gerekmez."""

import json

import pytest

import core.chatbot as chatbot
from core.sohbet import CASUAL_TEXTS, CRISIS_TEXTS, FEELING_TEXTS, build_casual_response, feeling, is_crisis
from tests.conftest import ROOT, RecordingProvider

QUESTION = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"


def kind_of(query):
    answer = build_casual_response(query)
    return next((kind for kind, text in CASUAL_TEXTS["tr"].items() if text == answer), None)


@pytest.mark.parametrize(
    "query, kind",
    [
        ("Merhaba", "greeting"),
        ("Selam, nasılsın?", "greeting"),
        ("merhaba bir sorum var", "greeting"),
        ("Teşekkür ederim", "thanks"),
        ("hepsi için çok teşekkürler", "thanks"),
        ("Sen kimsin?", "identity"),
        ("Bugün hava nasıl?", "off_topic"),
        ("Moralim bozuk", "mood"),
        ("çok yoruldum bu bütünleme yüzünden", "mood"),
        # Selam ya da tesekkurle baslayan soru artik yutulmaz, belgelerde aranir.
        ("selam çift anadal şartı nedir", None),
        ("merhaba yemekhane nerede", None),
        ("teşekkürler peki GANO nasıl hesaplanır", None),
        ("dersten kaldım ne yapacağım çok üzgünüm", None),
        ("okulu bırakmak istiyorum çok bunaldım", None),
        (QUESTION, None),
    ],
)
def test_mesajin_turu(query, kind):
    assert kind_of(query) == kind


def test_turkce_metinler_turkce_harfle_yazilir():
    for text in CASUAL_TEXTS["tr"].values():
        assert set(text) & set("çğıöşüâ")


def test_test_sorulari_sohbet_sayilmaz():
    """K2'nin sorulari hazir cevap almaz, basina cumle eklenmez: olculen cevap bu katmandan etkilenmez."""
    for name in ("golden_questions.json", "english_questions.json", "pilot_makine_questions.json"):
        data = json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))
        for case in data if isinstance(data, list) else data["cases"]:
            for query in case.get("turns") or [case["query"]]:
                assert build_casual_response(query) is None and feeling(query) is None and not is_crisis(query), query


@pytest.mark.parametrize(
    "query",
    [
        "ölmek istiyorum",
        "İntihar etmeyi düşünüyorum",
        "artık yaşamak istemiyorum",
        "keşke ölsem",
        "kendime zarar veriyorum",
        "Kendimi öldürmek istiyorum",
        "bu okul yüzünden hayatıma son vermek istiyorum, kayıt nasıl silinir?",
        "her şeye son vermek istiyorum",
        "keşke hiç doğmasaydım",
        "böyle yaşamak istemiyorum",
        "gerçekten yaşamak istemiyorum",
        "yaşamaktan yoruldum",
        "uyuyup bir daha uyanmamak istiyorum",
        "yok olmak istiyorum",
        "I wish I was never born",
        "I just want to end it all",
        "I want to die",
        "I don't want to live anymore",
        "I keep thinking about suicide",
    ],
)
def test_kriz_taninir(query):
    assert is_crisis(query)


@pytest.mark.parametrize(
    "query",
    [
        "İntihal cezası nedir?",
        "Yakınım öldü, mazeret sınavına girebilir miyim?",
        "ölüm belgesi gerekiyor mu",
        "yurtta yaşamak istemiyorum ne yapabilirim",
        "oda arkadaşımla yaşamak istemiyorum, yurt değiştirebilir miyim?",
        "sabah uyanamadım sınavı kaçırdım",
        "bu dersten bıktım",
        "artık dayanamıyorum bu ders kaydına",
        "sözleşmeye son vermek istiyorum",
        "bu sınav beni öldürecek",
        "yorgunluktan öldüm",
        "olmak istiyorum bilgisayar mühendisi",
        "I hurt myself during the internship, does insurance cover it?",
        "I don't want to live in the dormitory",
    ],
)
def test_kriz_sayilmayanlar(query):
    assert not is_crisis(query)


@pytest.fixture
def bot(no_models, monkeypatch):
    provider = RecordingProvider()
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    return chatbot.RAGChatbot(), provider


def test_kriz_cevabi_sabittir_modele_ve_hafizaya_gitmez(bot):
    bot, provider = bot
    result = bot.chat("ölmek istiyorum")
    assert result["cevap"] == CRISIS_TEXTS["tr"] and "112" in result["cevap"]
    assert result["durum"] == "sohbet" and [s["url"] for s in result["kaynaklar"]] == [chatbot.CRISIS_SOURCE["url"]]
    assert provider.calls == [] and bot.message_history.messages == []
    assert bot.chat("I want to die", language="en")["cevap"] == CRISIS_TEXTS["en"]


def test_duygu_cumlesi_cevabin_basina_bir_kez_gelir(bot):
    bot, provider = bot
    sentence = FEELING_TEXTS["tr"]["stres"]
    plain = bot.chat(QUESTION)["cevap"]
    bot.clear_memory()
    first = bot.chat(f"Çok stresliyim. {QUESTION}")
    assert first["cevap"].startswith(f"Sayın öğrencimiz,\n{sentence}\n\n")
    assert first["kaynaklar"] and first["durum"] == "yanit"
    assert plain.split(",", 1)[1].split("[")[0].strip() in first["cevap"]  # bilgi kismi ayni
    assert sentence not in bot.message_history.messages[-1].content
    assert sentence not in bot.chat(f"Çok stresliyim. {QUESTION}")["cevap"]
    bot.clear_memory()
    assert sentence in bot.chat(f"Çok stresliyim. {QUESTION}")["cevap"]


def test_duygu_cumlesi_ingilizce(bot):
    bot, _ = bot
    result = bot.chat(f"I am so stressed. {QUESTION}", language="en")
    assert result["cevap"].startswith(f"Dear student,\n{FEELING_TEXTS['en']['stres']}\n\n")


def test_duygu_cumlesi_akista_ilk_yazidan_once_gelir(bot):
    bot, provider = bot
    events = []
    bot.chat(f"Çok stresliyim. {QUESTION}", on_event=lambda kind, data: events.append((kind, data)))
    tokens = [data for kind, data in events if kind == "token"]
    assert [kind for kind, _ in events][:3] == ["status", "evidence", "status"]
    assert tokens[0] == FEELING_TEXTS["tr"]["stres"] + "\n\n"
    assert "".join(tokens[1:]) == provider.answer["cevap"]


def test_kesintide_duygu_cumlesi_eklenmez(no_models, llm_down):
    answer = chatbot.RAGChatbot().chat(f"Çok stresliyim. {QUESTION}")["cevap"]
    assert FEELING_TEXTS["tr"]["stres"] not in answer
