"""Belge etiketlerinin aramada kullanimi: secilen bolumu ilgilendirmeyen belge gelmez (modelsiz, yalniz BM25)."""

import json
from pathlib import Path

import pytest

import core.etiketler as etiketler
from core.etiketler import DocumentLabel, document_labels
from core.intents import hidden_for_scope, names_other_level
from core.sources import enrich_chunk_metadata

ROOT = Path(__file__).resolve().parents[1]
BM = "bilgisayar_muhendisligi"
# Arayuzde (web/src/config/site.ts) secilebilen bolumler
SITE_SCOPES = [BM, "insaat_muhendisligi", "isletme", "mimarlik", "orman_muhendisligi"]
QUESTIONS = [
    "Zorunlu staj kaç iş günü?",
    "Staj defteri ne zaman teslim edilir?",
    "Bitirme tezi nasıl hazırlanır?",
    "İşletmede mesleki eğitim başvurusu nasıl yapılır?",
    "Hazırlık sınıfı kaç yıl sürer?",
]


@pytest.fixture(scope="module")
def engine():
    import core.chatbot as chatbot

    patch = pytest.MonkeyPatch()
    patch.setattr(chatbot, "ENABLE_RERANKER", False)
    patch.setattr(chatbot.RAGChatbot, "_read_vector_store_count", lambda self: 0)
    yield chatbot.RAGChatbot()
    patch.undo()


def _chunk(*units, levels=("lisans",), topic="staj", title="Belge"):
    return {"source_title": title, "etiket": DocumentLabel(title, frozenset(levels), frozenset(units), topic, "test")}


@pytest.mark.parametrize("scope", SITE_SCOPES)
@pytest.mark.parametrize("question", QUESTIONS)
def test_secilen_bolume_baska_birimin_belgesi_gelmez(engine, scope, question):
    results = engine.new_session(scope).hybrid_search(question, k=20)
    assert results
    for chunk in results:
        assert document_labels().applies_to_unit(chunk["etiket"], scope), (scope, chunk["source_title"])


@pytest.mark.parametrize("scope", ["endustri_muhendisligi", "mekatronik_muhendisligi", "biyomedikal_muhendisligi"])
def test_otekilerin_benzer_belgeleri_adaylari_tuketmez(engine, scope):
    """Yedi bolumde de staj ve bitirme sayfasi var: elenenler adaylari tuketirse kanit 20 parcanin altina iner."""
    for question in ("Bitirme tezi nasıl hazırlanır?", "Staj defteri nasıl hazırlanır?"):
        assert len(engine.new_session(scope).hybrid_search(question, k=20)) == 20


def test_soru_baska_birimi_anarsa_belgesi_gelir(engine):
    results = engine.new_session(BM).hybrid_search("Orman Fakültesi stajı kaç gün?", k=20)
    assert any("orman_fakultesi" in chunk["etiket"].units for chunk in results)


@pytest.mark.parametrize(
    "unit, query, hidden",
    [
        ("tip_fakultesi", "Tıp Fakültesine yatay geçiş", False),
        ("tip_fakultesi", "Hangi tip burslar var?", True),  # "tip" burada tur demek
        ("isletme_fakultesi", "Staj yaptığım işletme değişirse ne olur?", True),  # is yeri, bolum degil
        ("isletme_fakultesi", "İşletme Fakültesinde staj kaç gün?", False),
        ("egitim_fakultesi", "Eğitim öğretim yılı ne zaman başlıyor?", True),
        ("muhendislik_fakultesi", "staj kaç gün", False),
        ("universite", "staj kaç gün", False),
    ],
)
def test_birim_soruda_anilmis_mi(unit, query, hidden):
    assert hidden_for_scope(_chunk(unit), BM, query) is hidden


def test_bolum_secilmemisse_etiket_belge_saklamaz():
    assert hidden_for_scope(_chunk("ziraat_fakultesi"), "", "staj kaç gün") is False


def test_listedeki_fakultenin_belgesi_bolum_secmeyene_gelmez():
    """Ortak belgeleri toplanan fakulte (data/bolum_kaynaklari.json "genel"): duyurusu genel cevap olmasin."""
    chunk = _chunk("isletme_fakultesi")
    assert hidden_for_scope(chunk, "", "Mazeret sınavına nasıl başvururum?") is True
    assert hidden_for_scope(chunk, "", "İşletme Fakültesinde mazeret sınavına nasıl başvururum?") is False
    assert hidden_for_scope(chunk, "saglik_yonetimi", "Mazeret sınavına nasıl başvururum?") is False


def test_hazirliktaki_bolum_yalniz_secilince_ya_da_anilinca_gelir(monkeypatch):
    """Verisi eklenen ama testini gecmeyen bolumun kurali, bolum secmeyen ogrenciye cevap olmasin."""
    import core.intents as intents

    data = etiketler.read_labels_file()
    data["birimler"]["orman_fakultesi"]["hazirlik"] = True
    monkeypatch.setattr(intents, "document_labels", lambda: etiketler.Labels(data))
    chunk = _chunk("orman_fakultesi")
    assert hidden_for_scope(chunk, "", "staj kaç gün") is True
    assert hidden_for_scope(chunk, "", "Orman Fakültesi stajı kaç gün") is False
    assert hidden_for_scope(chunk, "orman_muhendisligi", "staj kaç gün") is False


def test_acilan_bolumun_belgesi_de_bolum_secilmeden_genel_soruya_gelmez():
    """30 Ara: bes bolum acilinca bolum secmeyen ogrencinin aramasi %90,4'ten %81,9'a dusuyordu."""
    chunk = _chunk("makine_muhendisligi")
    assert hidden_for_scope(chunk, "", "staj kaç gün") is True
    for query in ("Makine Mühendisliği stajı kaç gün", "MM301 dersinin ön koşulu var mı?", "MM301 ile BM309 aynı gün mü?"):
        assert hidden_for_scope(chunk, "", query) is False, query
    assert hidden_for_scope(chunk, "makine_muhendisligi", "staj kaç gün") is False
    assert hidden_for_scope(_chunk(BM), "", "staj kaç gün") is False
    assert hidden_for_scope(_chunk("muhendislik_fakultesi"), "", "staj kaç gün") is False


def test_etiketsiz_belge_saklanmaz_yalniz_geri_kalir(engine):
    """Yeni taranan belge etiketlenene kadar kaybolmaz: basligi baska fakulteyi adlandirsa bile aranir."""
    index = next(i for i, c in enumerate(engine.chunks) if "Orman Fakültesi Staj Uygulama" in c["source_title"])
    title = engine.chunks[index]["source_title"]
    unlabeled = dict(engine.chunks[index], etiket=None)
    assert hidden_for_scope(unlabeled, BM, "staj kaç gün") is False
    session = engine.new_session(BM)
    session.chunks = list(engine.chunks)
    session.chunks[index] = unlabeled
    # soru fakulteyi anmiyor: belgenin kendi cumlesiyle aranir, etiketli hali gelmezdi
    sentence = " ".join(unlabeled["content"].split()[:12])
    assert hidden_for_scope(engine.chunks[index], BM, "staj") is True
    assert any(c["chunk_id"] == unlabeled["chunk_id"] for c in session.hybrid_search(sentence, k=20)), title


def test_duzey_etiketten_gelir_baslik_yaniltamaz():
    query = "Mezuniyet şartları nelerdir?"
    doctorate = _chunk(BM, levels=("lisansustu",), title="Yeterlilik Sınavı Hakk.")
    form = _chunk("universite", levels=("lisans",), title="Ön Lisans Diploması Alma Talep Formu")
    assert names_other_level(doctorate, query) and not names_other_level(form, query)
    assert not names_other_level(doctorate, "Doktora yeterlik sınavı ne zaman?")
    assert names_other_level(_chunk("universite", topic="formasyon"), query)
    # etiketsizse eski baslik tahmini surer
    assert names_other_level({"source_title": "D.Ü. Lisansüstü Eğitim Öğretim Yönetmeliği", "etiket": None}, query)


def test_ortak_metin_iki_belgenin_de_birimini_tasir():
    labels = document_labels()
    forest = "https://content.duzce.edu.tr/file/a771c727-6a6f-4522-aa5a-b441617eaf33"
    faculty = "https://content.duzce.edu.tr/file/0060a4d6-6dad-424e-baf6-0bed4c103d1b"
    alone = enrich_chunk_metadata({"content": "metin", "source_url": forest})
    shared = enrich_chunk_metadata({"content": "metin", "source_url": forest, "alt_urls": [faculty]})
    assert hidden_for_scope(alone, BM) and not hidden_for_scope(shared, BM)
    assert labels.label_for(forest).units == {"orman_fakultesi"}  # belgenin kendi etiketi degismez


def test_kopya_adres_ayni_etiketi_alir():
    """Tarama ayni belgeyi obur adresinden alirsa etiket kaybolmasin."""
    labels = document_labels()
    data = etiketler.read_labels_file()
    copies = [(item["adres"], url) for item in data["belgeler"] for url in item.get("kopyalar", [])]
    assert copies
    for url, copy in copies:
        assert labels.label_for(url) == labels.label_for(copy)


def test_etiket_dosyasi_yoksa_bot_calisir(monkeypatch, capsys):
    """Docker'in vektor hazirlama asamasinda dosya yoktur; eksik dosya botu durdurmaz, yalniz uyarir."""
    def missing(*_):
        raise FileNotFoundError

    document_labels.cache_clear()
    monkeypatch.setattr(etiketler, "load_labels", missing)
    try:
        chunk = enrich_chunk_metadata({"content": "metin", "source_url": "https://ornek", "source_title": "Orman Fakültesi Staj"})
        assert chunk["etiket"] is None and hidden_for_scope(chunk, BM) is False
        assert "UYARI" in capsys.readouterr().out
    finally:
        document_labels.cache_clear()


def test_golden_sorularin_kaynagi_bilgisayar_seciliyken_aramada(engine):
    """Etiket yuzunden hicbir golden kaynagi aramanin disinda kalmaz (soru soru, gercek parcalarla)."""
    from core.doc_urls import resolve_source_url, source_key

    golden = json.loads((ROOT / "data" / "golden_questions.json").read_text(encoding="utf-8"))
    by_source = {}
    for chunk in engine.chunks:
        by_source.setdefault(source_key(chunk["source_url"]), []).append(chunk)
    for case in golden:
        chunks = by_source.get(source_key(resolve_source_url(case["source_url"], engine.chunks)), [])
        assert not any(hidden_for_scope(chunk, BM, case["query"]) for chunk in chunks), case["id"]
