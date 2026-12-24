"""Resmi belge basliklarinin dogru cikarildigini dener (pipeline/smart_chunker.py)."""

from pipeline.smart_chunker import extract_title, formal_document_title, turkish_title_case


def test_resmi_gazete_ust_bilgisi_baslik_olmaz():
    text = (
        "11 Mayıs 2025 PAZAR\nResmî Gazete\nSayı : 32897\nYÖNETMELİK\nDüzce Üniversitesinden:\n"
        "DÜZCE ÜNİVERSİTESİ LİSANS EĞİTİM-ÖĞRETİM VE\nSINAV YÖNETMELİĞİ\nBİRİNCİ BÖLÜM\nAmaç\nMADDE 1- ..."
    )
    assert formal_document_title(text) == "Düzce Üniversitesi Lisans Eğitim-Öğretim ve Sınav Yönetmeliği"


def test_satira_bolunmus_tireli_baslik_birlesir():
    text = "DÜZCE ÜNİVERSİTESİ TIP FAKÜLTESİ EĞİTİM-\nÖĞRETİM VE SINAV YÖNETMELİĞİ\nBİRİNCİ BÖLÜM\nMADDE 1"
    assert formal_document_title(text) == "Düzce Üniversitesi Tıp Fakültesi Eğitim-Öğretim ve Sınav Yönetmeliği"


def test_tc_ve_ek_satirlari_atlanir():
    text = "T.C.\nDÜZCEÜNİVERSİTESİ\nPEDAGOJİK FORMASYON EĞİTİMİ SERTİFİKA PROGRAMINA İLİŞKİN\nUSUL VE ESASLAR\nAmaç\n"
    assert formal_document_title(text) == (
        "Düzce Üniversitesi Pedagojik Formasyon Eğitimi Sertifika Programına İlişkin Usul ve Esaslar"
    )


def test_hakkinda_yonetmelik_iki_satirda():
    text = (
        "Resmi Gazete Tarihi: 28.12.2006 Resmi Gazete Sayısı: 26390\n"
        "YÜKSEKÖĞRETĠM KURUMLARININ YURTDIġINDAKĠ KAPSAMA DAHĠL\nPROGRAMLARI TESĠSĠ HAKKINDA\nYÖNETMELĠK\nBĠRĠNCĠ BÖLÜM\n"
    )
    assert formal_document_title(text).endswith("Programları Tesisi Hakkında Yönetmelik")


def test_iki_kez_yazilmis_baslik_tek_kalir():
    text = "ORMAN FAKÜLTESİ\nSTAJ UYGULAMA YÖNERGESİ\nORMAN FAKÜLTESİ\nSTAJ UYGULAMA YÖNERGESİ\nBİRİNCİ BÖLÜM\n"
    assert formal_document_title(text) == "Orman Fakültesi Staj Uygulama Yönergesi"


def test_resmi_baslik_yoksa_bos():
    assert formal_document_title("Staj başvuruları 1 Haziran'da başlar.\nAyrıntılar için bölüme yazın.") == ""


def test_metnin_icinde_gecen_kelime_basligi_degistirmez():
    # Eskiden ilk 1800 karakterde "transkript" gecince baslik "Öğrenci Belgesi ve Transkript İşlemleri" oluyordu.
    text = "Ders Kayıt Rehberi\n" + ("Ders seçimi danışman onayıyla yapılır. " * 20) + "Transkript için öğrenci işlerine başvurun."
    assert extract_title(text, "https://ornek.duzce.edu.tr/sayfa/abcd/ders-kayit", "genel", "html") == "Ders Kayıt Rehberi"


def test_turkce_buyuk_kucuk_harf():
    assert turkish_title_case("İŞLETME FAKÜLTESİ UYGULAMALI EĞİTİMLER YÖNERGESİ") == (
        "İşletme Fakültesi Uygulamalı Eğitimler Yönergesi"
    )
    assert turkish_title_case("DUZCE UNIVERSITESI YATAY GECIS ESASLARI") == "Duzce Universitesi Yatay Gecis Esaslari"


def test_aramada_universite_on_eki_atilir():
    from core.retrieval import index_text

    chunk = {"content": "MADDE 20 - Bütünleme sınavı...", "source_title": "Düzce Üniversitesi Lisans Eğitim-Öğretim ve Sınav Yönetmeliği"}
    assert index_text(chunk).startswith("Lisans Eğitim-Öğretim ve Sınav Yönetmeliği\n")


def test_e_imza_satiri_baslik_olmaz():
    import pipeline.smart_chunker as sc

    letter = "Bu belge, güvenli elektronik imza ile imzalanmıştır.\nBelge Doğrulama Kodu :*X* Pin Kodu :1\nT.C.\nDÜZCE ÜNİVERSİTESİ REKTÖRLÜĞÜ\nKonu\n: Zorunlu Staj Bilgilendirmesi\nİLGİLİ MAKAMA\n" + "metin " * 40
    assert sc.subject_line(letter) == "Zorunlu Staj Bilgilendirmesi"
    assert sc.subject_line("Konu : Ödeme Beyanı ve Fatura Talebi Hk.\nmetin") == "Ödeme Beyanı ve Fatura Talebi Hk"
    stripped = sc.strip_letterhead("Bu belge,güvenli elektronik imza ile imzalanmıştır.\nEvrak Tarih ve Sayısı: 26.06.2025-589386\nDÜZCE ÜNİVERSİTESİ ULUSLARARASI ÖĞRENCİ KABULÜ YÖNERGESİ")
    assert stripped == "DÜZCE ÜNİVERSİTESİ ULUSLARARASI ÖĞRENCİ KABULÜ YÖNERGESİ"
    chunks = sc.process_entry({"url": "https://content.duzce.edu.tr/file/9ded02e1-090a-4fcc-87b5-9a7773f3b937", "icerik": letter, "icerik_tipi": "pdf", "kategori": "belge_pdf"})
    assert chunks and chunks[0]["source_title"] == "Zorunlu Staj Bilgilendirmesi"


def test_staj_kurali_istemde(no_models, fake_llm):
    import core.chatbot as chatbot

    bot = chatbot.RAGChatbot()
    bot.conversation_state["program_scope"] = "bilgisayar_muhendisligi"
    bot.chat("Bilgisayar mühendisliği zorunlu staj kaç iş günü?")
    prompt = fake_llm[-1]["prompt"]
    assert "genel kural gibi yazma" in prompt and "BM399 ve BM499" in prompt
