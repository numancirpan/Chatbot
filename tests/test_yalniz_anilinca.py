"""Ozel bir grubun belgesi (etiket "yalniz_anilinca") soru o grubu anmazsa geri plana alinir (28 Ara olcumu:
K2 yanlislarinin cogu baska bir grubun kuralini veriyordu: hazirlik, TOMER, azami sure ek sure, sosyal transkript)."""

import os

import pytest

from core.etiketler import DocumentLabel, label_errors, load_labels, read_labels_file
from core.intents import names_group, names_other_level
from tests.test_uluslararasi_hedef import ROOT, _bm25_bot


def _chunk(words=()):
    label = DocumentLabel(title="D.Ü. Yabancı Dil Hazırlık Sınıfı Eğitim Öğretim Yönergesi", levels=frozenset({"lisans"}),
                          units=frozenset({"universite"}), topic="yabanci_dil", reason="test", named_only=tuple(words))
    return {"source_title": label.title, "etiket": label}


def test_grup_anilmazsa_geri_plana_alinir():
    assert names_other_level(_chunk(["hazirlik", "prep"]), "Bütünleme sınavı var mı?")


@pytest.mark.parametrize("query", ["Hazırlık sınıfında bütünleme var mı?", "hazirlikta devamsizlik siniri", "Is there a prep class?"])
def test_grup_anilirsa_normal_yarisir(query):
    assert names_group(("hazirlik", "prep"), query)
    assert not names_other_level(_chunk(["hazirlik", "prep"]), query)


def test_alansiz_belgeye_dokunulmaz():
    assert names_group((), "Bütünleme sınavı var mı?")
    assert not names_other_level(_chunk(), "Bütünleme sınavı var mı?")


def test_yazim_hatasi_yakalanir():
    data = read_labels_file()
    data["belgeler"][0] = dict(data["belgeler"][0], yalniz_anilinca=["Hazırlık"])
    assert any("yalniz_anilinca" in error for error in label_errors(data))
    assert label_errors(read_labels_file()) == []


def test_isaretli_belgeler_golden_kaynagi_degil():
    import json

    labels = load_labels()
    marked = {key for key, label in labels.documents.items() if label.named_only}
    titles = {labels.documents[key].title for key in marked}
    # 28 Ara: 8 ozel grup belgesi; kosu 21 sonrasi 7 degisim/ortak program belgesi ve veri taramasinda bulunan
    # 35 ozel grup ya da konu belgesi (kariyer, ozel ogrenci, formasyon, uzaktan ogretim...) eklendi.
    assert len(titles) >= 40, titles
    # Golden'in bekledigi hicbir kaynak bu belgelerden biri degil: K1 beklenen kaynagi kaybetmez.
    golden = json.load(open(os.path.join(ROOT, "data", "golden_questions.json"), encoding="utf-8"))
    assert not [g["id"] for g in golden if (labels.label_for(g["source_url"]) or _chunk()["etiket"]).named_only]


@pytest.fixture(scope="module")
def session():
    if not os.path.exists(os.path.join(ROOT, "data", "chunks.json")):
        pytest.skip("chunks.json yok")
    return _bm25_bot()


def _marked(chunk):
    label = chunk.get("etiket")
    return label is not None and bool(label.named_only)


@pytest.mark.parametrize("query", ["Bütünleme sınavı var mı?", "Transkript nereden alınır?", "Devamsızlık sınırı nedir?",
                                   "Final tarihleri nereden öğrenilir?", "Transkript belgesini nereden alabilirim?",
                                   "Yaz okulunda başarısız olduğum dersin bütünlemesi var mı?"])
def test_genel_soruda_ozel_grup_belgesi_ilk_onda_yok(session, query):
    assert not any(_marked(chunk) for chunk in session.hybrid_search(query, k=10))


@pytest.mark.parametrize("query", ["Sosyal transkript nereden alınır?", "TÖMER sınavına giremezsem ne olur?",
                                   "Azami süre sonunda ek sınav hakkı var mı?", "Erasmus dönüşü transkript nasıl işlenir?",
                                   "Orhun değişim programında bütünleme var mı?"])
def test_grubu_anan_soruda_belge_gelir(session, query):
    assert any(_marked(chunk) for chunk in session.hybrid_search(query, k=5))
