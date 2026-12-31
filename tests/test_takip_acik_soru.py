"""Takip mesaji aramadan once LLM ile tam soruya cevrilir (sahte LLM; model ve Gemini gerekmez)."""

import json

import pytest

import core.chatbot as chatbot
from core.llm import LLMError
from core.prompts import FOLLOW_UP_SCHEMA


class ScriptedProvider:
    """Takip istemine verilen cevabi, cevap istemine sabit JSON'u doner; istemleri kaydeder."""

    name = "fake"

    def __init__(self, follow_up=None, follow_up_error=None):
        self.follow_up = follow_up
        self.follow_up_error = follow_up_error
        self.calls = []

    def generate_json(self, model, prompt, schema, *, options=None, timeout=None, chat=False):
        kind = "takip" if schema is FOLLOW_UP_SCHEMA else "cevap"
        self.calls.append({"kind": kind, "prompt": prompt, "timeout": timeout})
        if kind == "takip":
            if self.follow_up_error:
                raise self.follow_up_error
            return json.dumps(self.follow_up, ensure_ascii=False)
        return json.dumps(
            {"alinti": ["Test kanit cumlesi. [Kaynak 1]"], "cevap": "Sayın öğrencimiz, test cevabı [Kaynak 1]."},
            ensure_ascii=False,
        )

    def stream_json(self, model, prompt, schema, *, options=None, timeout=None):
        yield self.generate_json(model, prompt, schema, options=options, timeout=timeout)

    def list_models(self):
        return []

    def is_available(self):
        return True


def make_bot(monkeypatch, provider):
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    bot = chatbot.RAGChatbot()
    searched = []
    original = bot.hybrid_search

    def spy(query, *args, **kwargs):
        searched.append(query)
        return original(query, *args, **kwargs)

    monkeypatch.setattr(bot, "hybrid_search", spy)
    return bot, searched


def answer_prompts(provider):
    return [c["prompt"] for c in provider.calls if c["kind"] == "cevap"]


def test_ilk_soruda_takip_cagrisi_yok(no_models, monkeypatch):
    provider = ScriptedProvider(follow_up={"yeni_konu": False, "soru": "x"})
    bot, searched = make_bot(monkeypatch, provider)
    bot.chat("Yaz okulunda en fazla kaç AKTS alınabilir?")
    assert [c["kind"] for c in provider.calls] == ["cevap"]
    assert searched == ["Yaz okulunda en fazla kaç AKTS alınabilir?"]
    assert "Sohbet Geçmişi:\nYok" in answer_prompts(provider)[-1]


def test_selamlamadan_sonraki_ilk_soruda_takip_cagrisi_yok(no_models, monkeypatch):
    provider = ScriptedProvider(follow_up={"yeni_konu": False, "soru": "x"})
    bot, _ = make_bot(monkeypatch, provider)
    bot.chat("merhaba")
    bot.chat("Yaz okulunda en fazla kaç AKTS alınabilir?")
    assert [c["kind"] for c in provider.calls] == ["cevap"]


def test_uzun_genel_takip_tam_soruyla_aranir(no_models, monkeypatch):
    # Kelime kurallari bu mesaji takip saymiyordu (uzun, "peki" yok); arama konusuz kaliyordu.
    full = "Yaz okulunda başka bir üniversiteden de ders alabilir miyim?"
    provider = ScriptedProvider(follow_up={"yeni_konu": False, "soru": full})
    bot, searched = make_bot(monkeypatch, provider)
    bot.chat("Yaz okulunda en fazla kaç AKTS alınabilir?")
    bot.chat("orada bir yandan o kalan dersleri başka yerden de alabilir miyim")
    assert searched[-1].startswith(full)
    takip = [c for c in provider.calls if c["kind"] == "takip"][-1]
    assert "Öğrenci: Yaz okulunda en fazla kaç AKTS alınabilir?" in takip["prompt"]
    assert "Son mesaj: orada bir yandan o kalan dersleri başka yerden de alabilir miyim" in takip["prompt"]
    # Cevap istemi sohbet gecmisini gorur, modele ogrencinin kendi cumlesi gider.
    prompt = answer_prompts(provider)[-1]
    assert "Öğrenci: Yaz okulunda en fazla kaç AKTS alınabilir?" in prompt
    assert prompt.rstrip().endswith("Öğrenci Sorusu: orada bir yandan o kalan dersleri başka yerden de alabilir miyim")


def test_tam_soru_modele_de_gider(no_models, monkeypatch):
    """30 Ara: yaz okulunun kurali 1. kanittaydi ama model yalniz "birini bıraksam" cumlesini goruyordu."""
    full = "Yaz okuluna kaydolduktan sonra bir dersi bırakabilir miyim?"
    provider = ScriptedProvider(follow_up={"yeni_konu": False, "soru": full})
    bot, _ = make_bot(monkeypatch, provider)
    bot.chat("Yaz okulunda en fazla kaç AKTS alabilirim?")
    assert "tam hâli" not in answer_prompts(provider)[-1]  # ilk soruda istem degismez
    bot.chat("kaydolduktan sonra birini bıraksam")
    prompt = answer_prompts(provider)[-1]
    assert f"tam hâli: {full}" in prompt
    assert prompt.endswith("Öğrenci Sorusu: kaydolduktan sonra birini bıraksam")


@pytest.mark.parametrize("follow_up", [{"yeni_konu": True, "soru": "Burs başvurusu nasıl yapılır?"}, None])
def test_yeni_konuda_ve_hatada_tam_soru_satiri_yok(no_models, monkeypatch, follow_up):
    provider = ScriptedProvider(follow_up=follow_up, follow_up_error=None if follow_up else LLMError("kota"))
    bot, _ = make_bot(monkeypatch, provider)
    bot.chat("Yaz okulunda en fazla kaç AKTS alabilirim?")
    bot.chat("Burs başvurusu nasıl yapılır?")
    assert "tam hâli" not in answer_prompts(provider)[-1]


def test_yeni_konu_aynen_aranir_ama_gecmis_cevaba_gider(no_models, monkeypatch):
    provider = ScriptedProvider(follow_up={"yeni_konu": True, "soru": "Transkript nereden alınır?"})
    bot, searched = make_bot(monkeypatch, provider)
    bot.chat("Zorunlu staj kaç iş günü?")
    bot.chat("Transkript nereden alınır?")
    assert searched[-1] == "Transkript nereden alınır?"
    assert "Öğrenci: Zorunlu staj kaç iş günü?" in answer_prompts(provider)[-1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"follow_up_error": LLMError("kota", quota=True)},
        {"follow_up": {"yeni_konu": False, "soru": ""}},
        {"follow_up": {"yeni_konu": False, "soru": "x" * 500}},
        {"follow_up": ["liste"]},
    ],
)
def test_takip_cagrisi_olmazsa_eski_yol(no_models, monkeypatch, kwargs):
    provider = ScriptedProvider(**kwargs)
    bot, searched = make_bot(monkeypatch, provider)
    bot.chat("Yaz okulunda en fazla kaç AKTS alınabilir?")
    bot.chat("kesin sayı istiyorum")
    # Eski yol: kelime kurallari kisa soruyu onceki soruya baglar.
    assert "Yaz okulunda en fazla kaç AKTS alınabilir?" in searched[-1]
    assert answer_prompts(provider)  # cevap yine uretildi


def test_ayar_kapaliyken_takip_cagrisi_yok(no_models, monkeypatch):
    monkeypatch.setattr(chatbot.settings, "FOLLOW_UP_REWRITE", False)
    provider = ScriptedProvider(follow_up={"yeni_konu": False, "soru": "x"})
    bot, _ = make_bot(monkeypatch, provider)
    bot.chat("Yaz okulunda en fazla kaç AKTS alınabilir?")
    bot.chat("kesin sayı istiyorum")
    assert all(c["kind"] == "cevap" for c in provider.calls)


def test_takip_istemi_kisa_ve_kaynak_etiketsiz(no_models, monkeypatch):
    provider = ScriptedProvider(follow_up={"yeni_konu": False, "soru": "Staj kaç gün?"})
    bot, _ = make_bot(monkeypatch, provider)
    bot.chat("Zorunlu staj kaç iş günü?")
    bot.chat("peki bitince yapsam")
    takip = [c for c in provider.calls if c["kind"] == "takip"][-1]
    assert "[Kaynak" not in takip["prompt"]
    assert takip["timeout"] == chatbot.settings.FOLLOW_UP_REWRITE_TIMEOUT


def test_sohbet_kurallari_onceki_durum_ve_kosul(no_models, monkeypatch):
    provider = ScriptedProvider(follow_up={"yeni_konu": False, "soru": "Vize sınavına giremezsem mazeret sınavına girebilir miyim?"})
    bot, _ = make_bot(monkeypatch, provider)
    bot.chat("Bütünleme sınavına kimler girebilir?")
    first = answer_prompts(provider)[-1]
    bot.chat("yok vazgeçtim, vizeydi o")
    second = answer_prompts(provider)[-1]
    for text in ("kendi durumu için söylediği bilgi", "olumsuz koşulla başlama"):
        assert text not in first  # ilk soruda istem degismez (K2)
        assert text in second


def test_ingilizce_yeni_konu_turkcesiyle_aranir(no_models, monkeypatch):
    provider = ScriptedProvider(follow_up={"yeni_konu": True, "soru": "Transkript nereden alınır?"})
    bot, searched = make_bot(monkeypatch, provider)
    bot.chat("How many ECTS can I take in summer school?")
    bot.chat("Where can I get my transcript?")
    assert searched[-1] == "Transkript nereden alınır?"
    # Ek ceviri istegi yok: ikinci mesajda yalniz takip ve cevap cagrisi.
    assert [c["kind"] for c in provider.calls][-2:] == ["takip", "cevap"]
