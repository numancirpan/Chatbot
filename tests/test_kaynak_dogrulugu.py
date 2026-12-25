"""Kaynak dogrulugu (26 Ara): lisans disi duzey belgeleri, kopya parcalar, SSS basligi, kopya sayan olcum."""

from core.chatbot import unique_chunks
from core.intents import names_other_level
from pipeline.smart_chunker import extract_title
from tests.eval_answers import CopyIndex


def test_on_lisans_ve_lisansustu_belgesi_lisans_sorusunda_geri_planda():
    devamsizlik = "Devamsızlık sınırı yüzde kaç?"
    assert names_other_level({"source_title": "D.Ü. Ön Lisans Eğitim Öğretim ve Sınav Yönetmeliği"}, devamsizlik)
    assert names_other_level({"source_title": "D.Ü. Lisansüstü Eğitim Öğretim Yönetmeliği"}, devamsizlik)
    assert names_other_level({"source_title": "Pedagojik Formasyon Eğitimi Sertifika Programına İlişkin Usul ve Esasları"}, "AGNO nasıl hesaplanır?")
    assert not names_other_level({"source_title": "D.Ü. Lisans Eğitim-Öğretim ve Sınav Yönetmeliği"}, devamsizlik)


def test_iki_duzeyi_kapsayan_belge_ve_duzeyi_anan_soru_etkilenmez():
    # Önlisans/Lisans birlikte: lisans ogrencisini de kapsar.
    assert not names_other_level({"source_title": "Yükseköğretim Önlisans/Lisans Yatay Geçiş Yönetmeliği"}, "Yatay geçiş şartları")
    assert not names_other_level({"source_title": "D.Ü. Önlisans-Lisans Ölçme ve Değerlendirme Yönergesi"}, "Bütünleme")
    # Soru duzeyi kendisi aniyorsa belge kalir.
    assert not names_other_level({"source_title": "D.Ü. Lisansüstü Eğitim Öğretim Yönetmeliği"}, "Yüksek lisans başvurusu nasıl yapılır?")
    assert not names_other_level({"source_title": "Pedagojik Formasyon Eğitimi Sertifika Programı Yönergesi"}, "Formasyon ücreti ne kadar?")


def test_ayni_metnin_kopyasi_kanitta_ikinci_kez_yer_almaz():
    chunks = [
        {"chunk_id": 1, "content": "MADDE 22- (1) Öğrenciler derslerin %70'ine devam etmek zorundadır."},
        {"chunk_id": 2, "content": "MADDE 22 - (1) Öğrenciler derslerin %70’ine devam etmek zorundadır."},
        {"chunk_id": 3, "content": "MADDE 23- (1) Sınavlar ara sınav ve yarıyıl sonu sınavıdır."},
        {"chunk_id": 4, "content": "Bambaşka bir parça."},
    ]
    assert [c["chunk_id"] for c in unique_chunks(chunks, 3)] == [1, 3, 4]


def test_sss_sayfasinin_ilk_sorusu_baslik_olmaz():
    text = "-Çakışan dersleri seçebilir miyim?\n\nDüzce Üniversitesi Lisans Yönetmeliği\n"
    url = "https://mf.duzce.edu.tr/sayfa/8a10/ders-kayitlari-esnasinda-sikca-sorulan-sorular-ve-cevaplari"
    assert extract_title(text, url, "staj", "html") == "Ders kayıtları esnasında sıkça sorulan sorular ve cevapları"


def test_kopya_olcumu_ayni_metni_ve_ayni_basligi_tanir():
    a = "https://content.duzce.edu.tr/file/aaaaaaaa-1111-2222-3333-444444444444"
    b = "https://content.duzce.edu.tr/file/bbbbbbbb-1111-2222-3333-444444444444"
    c = "https://content.duzce.edu.tr/file/cccccccc-1111-2222-3333-444444444444"
    d = "https://content.duzce.edu.tr/file/dddddddd-1111-2222-3333-444444444444"
    index = CopyIndex([
        {"source_url": a, "source_title": "D.Ü. Ders Muafiyeti Esasları", "content": "MADDE 5- Muafiyet başvurusu ilk iki haftada yapılır."},
        {"source_url": b, "source_title": "Düzce Üniversitesi Ders Muafiyeti Esasları", "content": "Başka sürümün başka bir parçası."},
        {"source_url": c, "source_title": "Yaz Okulu Yönergesi", "content": "MADDE 5- Muafiyet başvurusu ilk iki haftada yapılır."},
        {"source_url": d, "source_title": "Burs Yönergesi", "content": "Burs şartları."},
    ])
    assert index.is_copy(a, a)
    assert index.is_copy(a, b)  # ayni baslik, ikisi de belge dosyasi
    assert index.is_copy(a, c)  # ayni parca metni
    assert not index.is_copy(a, d)
