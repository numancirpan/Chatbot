"""Yalniz yabanci uyruklu ogrencilere ait belgeler (etiket hedefi "uluslararasi") soru bunu anmazsa geri
plana alinir; anarsa normal yarisir (K2 #11, 27 Ara: burs sorulari Türkiye Bursları ile cevaplaniyordu)."""

import json
import os

import pytest

from core.etiketler import INTERNATIONAL, LABELS_FILE, DocumentLabel, Labels, label_errors, read_labels_file
from core.intents import names_international, names_other_level

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _label(audience=""):
    return DocumentLabel(
        title="Türkiye Bursları Başarı Burs Programı",
        levels=frozenset({"on_lisans", "lisans", "lisansustu"}),
        units=frozenset({"universite"}),
        topic="burs",
        reason="test",
        audience=audience,
    )


def _chunk(audience=""):
    return {"source_title": "Türkiye Bursları Başarı Burs Programı", "etiket": _label(audience)}


@pytest.mark.parametrize("query", ["Burs başvurusu nasıl yapılır?", "Burs almak için hangi şartlar gerekiyor?",
                                   "Yabancı dil hazırlıkta burs var mı?"])
def test_soru_anmazsa_uluslararasi_belge_geri_plana_alinir(query):
    assert names_other_level(_chunk(INTERNATIONAL), query)


@pytest.mark.parametrize("query", ["Yabancı uyruklu öğrenciler burs alabilir mi?", "Türkiye Bursları başvurusu ne zaman?",
                                   "YÖS ile kayıt olan öğrenci harç öder mi?", "Uluslararası öğrenci kabul şartları",
                                   "How can international students apply for a scholarship?"])
def test_soru_anarsa_uluslararasi_belge_normal_yarisir(query):
    assert names_international(query)
    assert not names_other_level(_chunk(INTERNATIONAL), query)


def test_hedefsiz_belgeye_dokunulmaz():
    assert not names_other_level(_chunk(""), "Burs başvurusu nasıl yapılır?")


def test_etiket_dosyasi_hedefi_okur_ve_yanlis_degeri_yakalar():
    data = read_labels_file(LABELS_FILE)  # birimlere kaynak listesindeki bolumler de eklenir
    assert label_errors(data) == []
    bad = json.loads(json.dumps(data))
    bad["belgeler"][0]["hedef"] = "yabanci"
    assert any("taninmayan hedef" in error for error in label_errors(bad))


def test_sekiz_belge_uluslararasi_hedefli():
    data = json.load(open(LABELS_FILE, encoding="utf-8"))
    labels = Labels(data)
    marked = sorted(item["baslik"] for item in data["belgeler"] if item.get("hedef") == INTERNATIONAL)
    assert len(marked) == 8
    burs = labels.label_for("https://ogrenciisleri.duzce.edu.tr/duyuru/d4fb/turkiye-burslari-basari-burs-programi")
    assert burs.audience == INTERNATIONAL
    # Yemek Bursu Yönergesi herkes icin
    yemek = labels.label_for("https://content.duzce.edu.tr/file/839f5e5e-8ca6-47cc-a059-fb694eabea59")
    assert yemek is None or yemek.audience == ""


def _bm25_bot(chunks_file=None):
    """Gercek parcalarla, vektorsuz (yalniz BM25) arama; model indirmez. chunks_file: baska bir parca dosyasiyla kurar."""
    import contextlib
    import io

    import core.chatbot as cb

    original = (cb.RAGChatbot._read_vector_store_count, cb.RAGChatbot._get_vector_store)
    original_file, cb.CHUNKS_FILE = cb.CHUNKS_FILE, str(chunks_file or cb.CHUNKS_FILE)
    cb.RAGChatbot._read_vector_store_count = lambda self: 0
    cb.RAGChatbot._get_vector_store = lambda self: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            bot = cb.RAGChatbot()
        bot.enable_reranker = False
        return bot.new_session("bilgisayar_muhendisligi")
    finally:
        cb.RAGChatbot._read_vector_store_count, cb.RAGChatbot._get_vector_store = original
        cb.CHUNKS_FILE = original_file


@pytest.fixture(scope="module")
def session():
    if not os.path.exists(os.path.join(ROOT, "data", "chunks.json")):
        pytest.skip("chunks.json yok")
    return _bm25_bot()


def _international(chunk):
    label = chunk.get("etiket")
    return label is not None and label.audience == INTERNATIONAL


def test_genel_burs_sorusunda_uluslararasi_belge_ilk_onda_yok(session):
    results = session.hybrid_search("Burs başvurusu nasıl yapılır?", k=10)
    assert not any(_international(chunk) for chunk in results)


def test_yabanci_ogrenci_sorusunda_uluslararasi_belge_geri_gelir(session):
    results = session.hybrid_search("Yabancı uyruklu öğrenciler için burs başvurusu nasıl yapılır?", k=5)
    assert any(_international(chunk) for chunk in results)
