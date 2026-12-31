"""Bozuk bicimli model ciktisi ogrencinin ekranina ham JSON olarak cikmaz (30 Ara takip testi, vize mazereti sorusu)."""
import json

import pytest

import core.chatbot as chatbot
from core.prompts import broken_output

GOOD = json.dumps({"alinti": ["Rapor üç iş günü içinde verilir. [Kaynak 1]"], "cevap": "Raporu üç iş günü içinde vermelisiniz [Kaynak 1]."}, ensure_ascii=False)
CUT_IN_QUOTE = '{\n"alinti": [\n"Sayın öğrencimiz, vize sınavına giremedim.\\n\\nDayanak: [Kaynak 1] Yönetmelik'
CUT_IN_ANSWER = '{"alinti": ["Rapor üç iş günü içinde verilir. [Kaynak 1]"], "cevap": "Raporu üç iş'


class Provider:
    name = "fake"

    def __init__(self, *outputs):
        self.outputs, self.options = list(outputs), []

    def generate_json(self, model, prompt, schema, *, options=None, timeout=None, chat=False):
        self.options.append(options or {})
        return self.outputs.pop(0)

    def stream_json(self, model, prompt, schema, *, options=None, timeout=None):
        yield self.generate_json(model, prompt, schema, options=options)

    def list_models(self):
        return []

    def is_available(self):
        return True


@pytest.fixture(scope="module")
def shared():
    from tests.test_uluslararasi_hedef import _bm25_bot

    return _bm25_bot()


@pytest.fixture
def ask(monkeypatch, shared):
    def run(*outputs, on_event=None):
        provider = Provider(*outputs)
        monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
        bot = shared.new_session("bilgisayar_muhendisligi")
        evidence = [next(c for c in bot.chunks if "üç iş günü" in c["content"])]
        answer = bot.generate_response("Vize sınavına hasta olduğum için giremedim, ne yapmalıyım?", evidence, on_event=on_event)
        return {"cevap": answer, "durum": bot.last_status}, provider
    return run


@pytest.mark.parametrize("raw, broken", [(GOOD, False), (CUT_IN_QUOTE, True), (CUT_IN_ANSWER, True), ("Düz yazı cevap.", False), ("", False)])
def test_bozuk_cikti_taninir(raw, broken):
    assert broken_output(raw) == broken


@pytest.mark.parametrize("cut", [CUT_IN_QUOTE, CUT_IN_ANSWER])
@pytest.mark.parametrize("stream", [False, True])
def test_bozuk_cikti_bir_kez_yeniden_istenir(ask, cut, stream):
    result, provider = ask(cut, GOOD, on_event=(lambda *_: None) if stream else None)
    assert "üç iş günü" in result["cevap"] and "alinti" not in result["cevap"]
    assert len(provider.options) == 2 and "stop" in provider.options[0] and "stop" not in provider.options[1]


def test_iki_kez_bozuksa_ham_cikti_yerine_kesinti_yazilir(ask):
    result, _ = ask(CUT_IN_QUOTE, CUT_IN_QUOTE)
    assert "alinti" not in result["cevap"] and "{" not in result["cevap"] and result["durum"] == "kesinti"


def test_onceki_evet_hayir_baska_isleme_tasinmaz(shared):
    rule = shared._follow_up_rule("Öğrenci: x")
    assert "yalnız o sorudaki işlem ve zaman içindir" in rule and "kendi şartıyla karşılaştır" in rule
    assert "koşulları sayıp bırakma" in rule and "nasıl yapacağını" in rule  # "peki iki stajı birleştirsem"
    assert shared._follow_up_rule("Yok") == ""  # ilk soruda istem degismez, K2 ayni kalir
