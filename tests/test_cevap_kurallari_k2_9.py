"""K2 #9'da (26 Ara) kotu sayilan cevaplarin genel nedenlerine karsi istem ve arama kurallari (modelsiz).

- Evet/hayir sorusuna acik evet/hayir yazilmiyordu (DC ile gecme, burs kesilmesi, ders muafiyeti).
- "X ile Y ayni mi?" sorusunda iki tanim yan yana yazilip karsilastirma yapilmiyordu (AGNO/GANO).
- Ayni soruya farkli durumlar icin iki cevap varken biri seciliyordu (staj sonradan saydirma).
- "bırakmak" yonergelerde "kayıt silme"; "GANO" yonetmelikte "AGNO".
- "staj dışında" sorusunda "staj" kelimesi aramayi staj sayfalarina cekiyordu.
"""

import pytest

import core.chatbot as chatbot
from core.intents import drop_excluded_terms, expand_search_terms


def _answer_prompt(fake_llm, question):
    bot = chatbot.RAGChatbot("bilgisayar_muhendisligi")
    bot.chat(question)
    calls = [c for c in fake_llm if "KANITLAR:" in c["prompt"]]
    assert calls
    return calls[-1]["prompt"]


def test_istem_evet_hayir_kurali(no_models, fake_llm):
    prompt = _answer_prompt(fake_llm, "DC ile geçilir mi?")
    assert "evet/hayır sorusuysa" in prompt
    assert "sorulan durumun belgelerde geçmediğini açıkça söyle" in prompt


def test_istem_terim_karsilastirma_kurali(no_models, fake_llm):
    prompt = _answer_prompt(fake_llm, "AGNO ve GANO aynı şey mi?")
    assert "iki terimin aynı olup olmadığını ya da farkını soruyorsa" in prompt
    assert "yan yana sıralayıp karşılaştırmayı okuyucuya bırakma" in prompt


def test_istem_farkli_durumlar_kurali(no_models, fake_llm):
    prompt = _answer_prompt(fake_llm, "Stajımı döneminde yapamazsam sonra nasıl saydırırım?")
    assert "her durumu ayrı ayrı yaz" in prompt


@pytest.mark.parametrize(
    "query",
    ["Yandalı bırakmak istersem ne olur?", "yandal bırakma işlemi nasıl yapılır", "ÇAP'tan vazgeçersem ne olur"],
)
def test_birakmak_kayit_silme_ile_aranir(query):
    expanded = expand_search_terms(query)
    assert expanded.startswith(query) and expanded.endswith("kayıt silme ilişiğin kesilmesi")


def test_gano_agno_ile_aranir():
    assert "agno ağırlıklı genel not ortalaması" in expand_search_terms("AGNO ve GANO aynı şey mi?")


def test_kok_kelime_ortasinda_eslesmez():
    assert expand_search_terms("Akademik takvim ne zaman açıklanır?") == "Akademik takvim ne zaman açıklanır?"


@pytest.mark.parametrize(
    "query, expected",
    [
        ("Mezun olmak için staj dışında hangi şartlar var?", "Mezun olmak için hangi şartlar var?"),
        ("staj hariç mezuniyet koşulları nelerdir", "mezuniyet koşulları nelerdir"),
        ("Stajlar haricinde kaç dersim kalabilir?", "kaç dersim kalabilir?"),
    ],
)
def test_disarida_birakilan_konu_aramadan_cikar(query, expected):
    assert drop_excluded_terms(query) == expected


@pytest.mark.parametrize(
    "query",
    ["Yurt dışında staj yapabilir miyim?", "Mesai dışında başvuru yapılır mı?", "Zorunlu staj kaç gün?"],
)
def test_yer_kaliplari_ve_normal_soru_degismez(query):
    assert drop_excluded_terms(query) == query


def test_arama_disarida_birakilan_konuyu_kullanmaz(no_models, monkeypatch):
    bot = chatbot.RAGChatbot("bilgisayar_muhendisligi")
    seen = []
    original = bot.bm25_search.search

    def spy(text, k=5, allowed_indexes=None):
        seen.append(text)
        return original(text, k=k, allowed_indexes=allowed_indexes)

    monkeypatch.setattr(bot.bm25_search, "search", spy)
    bot.hybrid_search("Mezun olmak için staj dışında hangi şartlar var?", k=5)
    assert seen and all("staj" not in text.lower() for text in seen)
