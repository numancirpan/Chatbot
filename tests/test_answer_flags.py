from tests.eval_answers import deterministic_flags


def test_clarification_is_its_own_category():
    answer = "Sayın öğrencimiz,\nBu bilgi bölüm veya fakülteye göre değişebilmektedir. Lütfen bölüm/program belirterek tekrar sorunuz."
    assert "clarification" in deterministic_flags(answer)


def test_clean_answer_has_no_flags():
    assert deterministic_flags("Sayın öğrencimiz, zorunlu staj 25 iş günüdür ve yaz döneminde yapılır.") == []


def test_forbidden_closing_is_flagged():
    assert "forbidden:saygilarimizla" in deterministic_flags("Sayın öğrencimiz, staj 25 iş günüdür. Saygılarımızla")


def test_double_verified_needs_grounded_behavior_and_clean_format():
    from tests.eval_answers import is_double_verified

    ok = {"grounded": True, "behavior_ok": True, "flags": ["no_answer"]}  # dogru bir ret de gecer
    assert is_double_verified(ok)
    assert not is_double_verified({**ok, "grounded": False})
    assert not is_double_verified({**ok, "behavior_ok": False})
    assert not is_double_verified({**ok, "flags": ["forbidden:saygilarimizla"]})


def test_cleanup_strips_closing_phrases():
    from core.chatbot import RAGChatbot

    cleanup = RAGChatbot._cleanup_response  # self kullanmiyor
    assert cleanup(None, "Staj 25 iş günüdür.\nSaygılarımızla,") == "Staj 25 iş günüdür."
    assert cleanup(None, "İletişime geçiniz. Saygılarımla.") == "İletişime geçiniz."
    assert cleanup(None, "Saygın bir kurum.") == "Saygın bir kurum."
