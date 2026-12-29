"""29 Ara A kosusunda (rapor/kosu-28) kalan yanlislarin genel nedenlerine karsi kurallar (modelsiz).

- "Transkript nereden alınır?": belgeyi "e-Devlet Kapısı üzerinden temin ediniz" diye anlatan duyuru
  BM25'te 94. siradaydi; soru "nereden/nasıl alınır" diye sorulunca o anlatimla da aranir.
- "Final tarihleri nereden öğrenilir?": takvim satiri secilirken aramanin genel karsiliklari
  (final -> dönem sonu sınavları) kullanilmiyordu, takvim satiri one alinmadi.
- Istem: tarih "nereden" sorulunca da takvimin tarihleri yazilir; sorudaki kelime kanitta baska bir
  durumu anlatan cumlede geciyorsa (yaz okulu sorusunda bahar bütünlemesi) o cumle cevap sayilmaz.
"""

import pytest

import core.chatbot as chatbot
from core.intents import DOCUMENT_REQUEST_SEARCH, expand_search_terms
from core.takvim import calendar_query


@pytest.mark.parametrize(
    "query",
    [
        "Transkript nereden alınır?",
        "Onaylı transkripti nereden alırım?",
        "Öğrenci belgesi nasıl alınır?",
        "not dökümü belgesi nerden çıkarılır",
    ],
)
def test_belge_nereden_alinir_temin_anlatimiyla_aranir(query):
    expanded = expand_search_terms(query)
    assert expanded.startswith(query) and DOCUMENT_REQUEST_SEARCH in expanded


@pytest.mark.parametrize(
    "query",
    [
        "Transkriptte geçtiğim ders görünmüyor",  # belge istemiyor
        "Öğrenci belgesi kaç gün geçerli?",  # nereden/nasil yok
        "Staj nasıl yapılır?",  # belge kelimesi yok
        "Belgesel izlemek ders sayılır mı?",  # nasil/nereden yok
        "Geçici mezuniyet belgesi nereden alınır?",  # Diploma Yönergesi anlatir
        "Diploma nasıl teslim alınır?",
    ],
)
def test_belge_temin_anlatimi_yalniz_alma_sorusunda(query):
    assert DOCUMENT_REQUEST_SEARCH not in expand_search_terms(query)


def test_takvim_sorgusu_aramanin_karsiliklarini_kullanir():
    sorgu = calendar_query("Final tarihleri nereden öğrenilir?")
    assert "donem sonu sinavlari" in sorgu
    assert "tarih" not in sorgu.split()


def test_takvim_sorgusu_eski_davranisi_korur():
    assert calendar_query("Ders kaydı ne zaman başlar?") == "ders kaydi kayitlari"


def _answer_prompt(fake_llm, question):
    bot = chatbot.RAGChatbot("bilgisayar_muhendisligi")
    bot.chat(question)
    calls = [c for c in fake_llm if "KANITLAR:" in c["prompt"]]
    assert calls
    return calls[-1]["prompt"]


def test_istem_tarih_nereden_ogrenilir_kurali(no_models, fake_llm):
    prompt = _answer_prompt(fake_llm, "Final tarihleri nereden öğrenilir?")
    assert "tarihlerin nereden öğrenileceğini soruyorsa" in prompt
    assert "yalnız bir adres verip bırakma" in prompt


def test_istem_baska_durumdaki_kelime_cevap_sayilmaz(no_models, fake_llm):
    prompt = _answer_prompt(fake_llm, "Yaz okulunda bütünleme sınavı olur mu?")
    assert "o cümle cevap değildir" in prompt
    assert "sorulanın aralarında geçmediğini belirt" in prompt
