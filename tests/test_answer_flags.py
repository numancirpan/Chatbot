from tests.eval_answers import deterministic_flags


def test_clarification_is_its_own_category():
    answer = "Sayın öğrencimiz,\nBu bilgi bölüm veya fakülteye göre değişebilmektedir. Lütfen bölüm/program belirterek tekrar sorunuz."
    assert "clarification" in deterministic_flags(answer)


def test_clean_answer_has_no_flags():
    assert deterministic_flags("Sayın öğrencimiz, zorunlu staj 25 iş günüdür ve yaz döneminde yapılır.") == []


def test_forbidden_closing_is_flagged():
    assert "forbidden:saygilarimizla" in deterministic_flags("Sayın öğrencimiz, staj 25 iş günüdür. Saygılarımızla")
