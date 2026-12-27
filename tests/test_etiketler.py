"""Belge etiketleri (data/belge_etiketleri.json) ve onlari okuyan core/etiketler.py. Modelsiz calisir."""

import copy
import json
from pathlib import Path

import pytest

from core.doc_urls import resolve_source_url
from core.etiketler import DocumentLabel, document_key, label_errors, load_labels, read_labels_file
from core.intents import PROGRAM_SCOPE_LABELS, SCOPE_FACULTIES

ROOT = Path(__file__).resolve().parents[1]
BM = "bilgisayar_muhendisligi"
# Yeni taranan birkac belge etiketsiz olabilir (o belge saklanmaz); ama etiketler veriden kopmamali.
MIN_LABELED = 0.95


@pytest.fixture(scope="module")
def data():
    return read_labels_file()


@pytest.fixture(scope="module")
def labels():
    return load_labels()


@pytest.fixture(scope="module")
def chunks():
    return json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))


def _label(*units, levels=("lisans",)):
    return DocumentLabel("Belge", frozenset(levels), frozenset(units), "staj", "test")


def test_dosyada_yazim_hatasi_yok(data):
    assert label_errors(data) == []


def test_yazim_hatalari_yakalanir(data):
    broken = copy.deepcopy(data)
    broken["belgeler"] = [
        dict(broken["belgeler"][0], birim=["muhendislk"]),
        dict(broken["belgeler"][1], duzey=[]),
        dict(broken["belgeler"][2], konu="stajj", dayanak=""),
        broken["belgeler"][3],
        dict(broken["belgeler"][4], kopyalar=[broken["belgeler"][3]["adres"] + "/"]),
    ]
    broken["birimler"]["makine_muhendisligi"] = {"ad": "Makine", "ust": "yok_boyle_birim"}
    text = "\n".join(label_errors(broken))
    for expected in ("taninmayan birim 'muhendislk'", "duzey bos", "taninmayan konu 'stajj'", "dayanak bos",
                     "iki kez yazilmis", "birim makine_muhendisligi: ust birim gecersiz"):
        assert expected in text


def test_verideki_belgelerin_etiketi_var(labels, chunks):
    documents = {document_key(chunk["source_url"]): chunk["source_title"] for chunk in chunks}
    missing = sorted(title for key, title in documents.items() if key not in labels.documents)
    assert len(missing) <= (1 - MIN_LABELED) * len(documents), f"etiketsiz belgeler: {missing}"


@pytest.mark.parametrize(
    "one, other",
    [
        # ayni belge: eski cdn, yeni content ve panel adresi, elle eklenmis #bolum
        ("https://cdn.duzce.edu.tr/File/GetFile/e61c395b-bd05-4300-b312-0753ab748943#devam-zorunlulugu",
         "https://content.duzce.edu.tr/file/e61c395b-bd05-4300-b312-0753ab748943"),
        # ayni sayfa: arkasindaki ad degisse, eksik ya da buyuk harfli olsa da
        ("https://bm.mf.duzce.edu.tr/sayfa/4a82/staj", "https://bm.mf.duzce.edu.tr/Sayfa/4a82/yeni-ad/"),
        ("https://www.duzce.edu.tr/sayfa/2bd9/akademik-takvim", "https://duzce.edu.tr/sayfa/2bd9"),
    ],
)
def test_ayni_belge_ayni_anahtar(one, other):
    assert document_key(one) == document_key(other)


def test_farkli_sitelerin_ayni_numarali_sayfasi_karismaz():
    assert document_key("https://bm.mf.duzce.edu.tr/sayfa/4a82/staj") != document_key("https://mf.duzce.edu.tr/sayfa/4a82/staj")


def test_birim_agaci_bolum_fakulte_universite(labels):
    assert labels.unit_chain(BM) == [BM, "muhendislik_fakultesi", "universite"]
    assert labels.unit_chain("olmayan_bolum") == []


def test_arayuzdeki_bolumler_agacta(labels):
    """Kodun tanidigi her bolum agacta olmali; yoksa o bolum secilince etiketler ise yaramaz."""
    for scope in PROGRAM_SCOPE_LABELS:
        assert labels.unit_chain(scope)[-1:] == ["universite"], scope
    for scope, faculty in SCOPE_FACULTIES.items():
        assert labels.unit_chain(scope)[1] == f"{faculty}_fakultesi", scope


def test_ogrenci_kendi_bolumunu_fakultesini_ve_universiteyi_gorur(labels):
    for unit in (BM, "muhendislik_fakultesi", "universite"):
        assert labels.applies_to_unit(_label(unit), BM)
    for unit in ("orman_fakultesi", "insaat_muhendisligi", "teknoloji_fakultesi"):
        assert not labels.applies_to_unit(_label(unit), BM)
    # iki birimi birden kapsayan belge ikisine de acik
    shared = _label("muhendislik_fakultesi", "teknoloji_fakultesi")
    assert labels.applies_to_unit(shared, BM) and labels.applies_to_unit(shared, "teknoloji_fakultesi")


def test_bilinmeyen_saklanmaz(labels):
    """Etiketsiz belge ve agacta olmayan bolum: bilgi yoklugu belgeyi saklama nedeni degildir."""
    assert labels.applies_to_unit(None, BM) and labels.applies_to_level(None)
    assert labels.applies_to_unit(_label("orman_fakultesi"), "olmayan_bolum")


def test_duzey(labels):
    assert labels.applies_to_level(_label("universite", levels=("on_lisans", "lisans")))
    assert not labels.applies_to_level(_label("universite", levels=("lisansustu",)))
    assert labels.applies_to_level(_label("universite", levels=("lisansustu",)), "lisansustu")


def test_golden_kaynaklari_bilgisayar_seciliyken_saklanmaz(labels, chunks):
    """En buyuk risk: tek dogru belgeyi yanlis etiketle saklamak. Golden sorularin kaynagi acik kalmali."""
    golden = json.loads((ROOT / "data" / "golden_questions.json").read_text(encoding="utf-8"))
    for case in golden:
        label = labels.label_for(resolve_source_url(case["source_url"], chunks))
        assert labels.applies_to_unit(label, BM) and labels.applies_to_level(label), (case["id"], label)


@pytest.mark.parametrize(
    "url, units, level_ok",
    [
        # Basligi yaniltan belgeler: kod bunlari bugun basliktan taniyamiyor
        ("https://bm.mf.duzce.edu.tr/sayfa/15e0/yeterlilik-sinavi-hakk", {BM}, False),  # doktora yeterlik
        ("https://content.duzce.edu.tr/file/5ced6017-daa8-46a0-b054-174960aad8da", {"universite"}, True),  # adi on lisans, dolduran lisans ogrencisi
        ("https://content.duzce.edu.tr/file/0060a4d6-6dad-424e-baf6-0bed4c103d1b", {"muhendislik_fakultesi", "teknoloji_fakultesi"}, True),
        ("https://content.duzce.edu.tr/file/5c5910a2-7cf3-475c-86ff-83539c7b73da", {"universite"}, False),  # On Lisans Yonetmeligi
    ],
)
def test_ornek_belgeler(labels, url, units, level_ok):
    label = labels.label_for(url)
    assert label.units == units and labels.applies_to_level(label) is level_ok


def test_etiket_dosyasi_sunucu_imajina_kopyalanir():
    """Dockerfile data/ altindan dosyalari tek tek kopyaliyor; unutulursa canli bot etiketsiz calisir."""
    final_stage = (ROOT / "Dockerfile").read_text(encoding="utf-8").rsplit("\nFROM ", 1)[1]
    assert "data/belge_etiketleri.json" in final_stage


def test_derlemenin_etiketi_asil_belgeninkinden_ayridir(data):
    """Bolum icin derlenen soru-cevap asil belgenin adresini "#..." ile tasir; yalniz o bolum gorur."""
    from core.etiketler import Labels

    url = "https://content.duzce.edu.tr/file/e61c395b-bd05-4300-b312-0753ab748943"
    extended = copy.deepcopy(data)
    base = next(item for item in extended["belgeler"] if item["adres"] == url)
    extended["belgeler"].append(dict(base, adres=f"{url}#makine-mezuniyet", kopyalar=[], birim=["makine_muhendisligi"]))
    assert label_errors(extended) == []
    labels = Labels(extended)
    assert labels.label_for(f"{url}#makine-mezuniyet").units == {"makine_muhendisligi"}
    assert labels.label_for(url).units == {"universite"} == labels.label_for(f"{url}#devam-zorunlulugu").units
    assert not labels.applies_to_unit(labels.label_for(f"{url}#makine-mezuniyet"), BM)
