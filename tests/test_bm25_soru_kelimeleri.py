"""BM25 sorgusundan soru kelimeleri atilir; e5'e giden soru ve belge dizini degismez (modelsiz)."""

from core.retrieval import BM25Search, query_search_tokens, search_tokens


def test_question_words_are_dropped():
    assert query_search_tokens("Disiplin cezası türleri nelerdir?") == ["disi", "ceza", "turl"]
    assert query_search_tokens("Yaz okulu nasıl yapılır?") == ["yaz", "okul", "yapi"]
    assert query_search_tokens("Ders kaydı ne zaman başlıyor mu?") == ["ders", "kayd", "zama", "basl"]


def test_english_question_words_are_dropped():
    assert query_search_tokens("What is the credit limit?") == ["is", "cred", "limi"]


def test_turkish_words_that_look_english_are_kept():
    # normalize_text "iş" kelimesini "is" yapar; Ingilizce "is" diye atilirsa "iş günü" sorusu bozulur
    assert query_search_tokens("Zorunlu staj kaç iş günü?") == ["zoru", "staj", "is", "gunu"]


def test_only_whole_words_are_dropped():
    # "kim" bir soru kelimesi, "kimlik" degil; "ne" atilir, "neden" kalir (sebep anlaminda da gecer)
    assert query_search_tokens("Kimlik kartı kim verir?") == ["kiml", "kart", "veri"]
    assert "nede" in query_search_tokens("Kayıt silinmesine neden olan durumlar")


def test_all_question_words_falls_back_to_original():
    assert query_search_tokens("Nedir?") == ["nedi"]
    assert query_search_tokens("ne nasıl") == ["ne", "nasi"]


def test_index_keeps_every_word():
    # Belge tarafi degismez: "nelerdir" gecen parca dizinde ayni kelimelerle durur
    assert search_tokens("Kayıt şartları nelerdir") == ["kayi", "sart", "nele"]


def test_question_word_no_longer_outweighs_topic():
    chunks = [
        {"content": "Sıkça sorulan: belgeler nelerdir, harçlar nelerdir, takvim nelerdir?", "source_title": "SSS"},
        {"content": "Öğrencilere verilecek disiplin cezaları şunlardır: uyarma, kınama, uzaklaştırma.", "source_title": "Disiplin Yönetmeliği"},
        {"content": "Yaz okulu ders kaydı ilan edilen tarihlerde yapılır.", "source_title": "Yaz Okulu"},
    ]
    top = BM25Search(chunks).search("Disiplin cezası türleri nelerdir?", k=1)
    assert top[0]["source_title"] == "Disiplin Yönetmeliği"
