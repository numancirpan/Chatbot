"""Daha yeni tarihli ust belge notu (data/belge_etiketleri.json "yeni_ust_belge"). Model gerekmez."""

import core.chatbot as chatbot
from core.etiketler import Labels, label_errors, load_labels
from tests.conftest import RecordingProvider

BM_CAP = "https://bm.mf.duzce.edu.tr/sayfa/fdcb/cift-anadal-ve-yandal"
MF_CAP = "https://mf.duzce.edu.tr/sayfa/8955/cift-anadal-programlari"
CAP_YONERGE = "https://content.duzce.edu.tr/file/00fe64d0-8de8-4cd4-be02-35ca9eaa1196"


def small(extra=None):
    doc = {"adres": "https://a.duzce.edu.tr/sayfa/1a/eski", "baslik": "Eski sayfa", "duzey": ["lisans"],
           "birim": ["universite"], "konu": "cap_yandal", "dayanak": "test"}
    if extra:
        doc.update(extra)
    return {
        "duzeyler": {"lisans": "Lisans"},
        "birimler": {"universite": {"ad": "Düzce Üniversitesi", "ust": None, "soruda": []}},
        "konular": {"cap_yandal": "ÇAP"},
        "belgeler": [
            doc,
            {"adres": "https://content.duzce.edu.tr/file/11111111-2222-3333-4444-555555555555", "baslik": "Yeni Yönerge",
             "duzey": ["lisans"], "birim": ["universite"], "konu": "cap_yandal", "dayanak": "test"},
        ],
    }


def test_ust_belge_basligi_kendi_etiketinden():
    ref = {"adres": "https://content.duzce.edu.tr/file/11111111-2222-3333-4444-555555555555", "tarih": "01.08.2024"}
    labels = Labels(small({"yeni_ust_belge": [ref]}))
    assert labels.label_for("https://a.duzce.edu.tr/sayfa/1a/eski").newer_rules == (("Yeni Yönerge", "01.08.2024"),)
    assert labels.label_for(ref["adres"]).newer_rules == ()


def test_yazim_hatalari_yakalanir():
    assert label_errors(small({"yeni_ust_belge": [{"adres": "https://yok.duzce.edu.tr/x", "tarih": "01.08.2024"}]}))
    ref = {"adres": "https://content.duzce.edu.tr/file/11111111-2222-3333-4444-555555555555"}
    assert any("tarihsiz" in e for e in label_errors(small({"yeni_ust_belge": [ref]})))


def test_gercek_dosyada_bilgisayar_cap_sayfasi_isaretli():
    labels = load_labels()
    newer = labels.label_for(BM_CAP).newer_rules
    assert [date for _, date in newer] == ["01.08.2024", "01.08.2024"]
    assert labels.label_for(CAP_YONERGE).newer_rules == ()
    # Kosu 21: fakultenin cift anadal sayfasi (3,00) isaretsizdi, bot once 3,00'i yazdi.
    assert [date for _, date in labels.label_for(MF_CAP).newer_rules] == ["01.08.2024"]


def test_not_yonergeyi_once_yazdirir():
    note = chatbot.RAGChatbot._newer_rule_note({"etiket": load_labels().label_for(MF_CAP)})
    assert "önce onu yaz" in note and "başvuru yolu" in note and "sayfanın adıyla" in note


def test_not_yalniz_isaretli_kaynakta_cikar(no_models, monkeypatch):
    monkeypatch.setattr(chatbot, "get_provider", lambda: RecordingProvider())
    bot = chatbot.RAGChatbot()
    labels = load_labels()
    old = {"source_title": "Çift Anadal ve Yandal", "source_url": BM_CAP, "content": "en az 3,00",
           "etiket": labels.label_for(BM_CAP)}
    new = {"source_title": "Çift Anadal Yönergesi", "source_url": CAP_YONERGE, "content": "en az 2,72",
           "etiket": labels.label_for(CAP_YONERGE)}
    text = bot._format_evidence_text([old, new])
    first, second = text.split("---")
    assert "daha yeni tarihli" in first and "01.08.2024" in first
    assert "daha yeni tarihli" not in second
    assert bot._format_evidence_text([new, {"source_title": "x", "source_url": "https://x", "content": "y"}]).count("Not:") == 0
