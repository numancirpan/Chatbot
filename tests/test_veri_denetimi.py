"""Bilgisayardan gelen veri: yerine yenisi gelen dosya cikar, parca adimi yarim kalmaz (pipeline/bolum_cek.py) ve
dal main ile karsilastirilmadan PR baglantisi verilmez (pipeline/veri_denetimi.py)."""
import json
from pathlib import Path

import pytest

from core.etiketler import document_key, label_errors, read_labels_file
from pipeline import bolum_cek, veri_denetimi
from pipeline.veri_denetimi import Data

ROOT = Path(__file__).resolve().parents[1]
FILE = "https://content.duzce.edu.tr/file/{}0000000-0000-4000-8000-000000000000"
OLD, NEW, STAJ, LAW = (FILE.format(letter) for letter in "abcd")
FILLER = {  # ayiklama kisa ya da kendini tekrar eden parcayi gurultu sayar
    OLD: "Mekanik dersi birinci amfide, anatomi dersi laboratuvarda işlenir ve öğretim üyesi sınıfı duyurur.",
    STAJ: "Öğrenci başvuru dilekçesini danışmanına onaylatır, ardından kabul yazısını bölüm sekreterliğine teslim eder.",
    LAW: "Senato kararıyla yürürlüğe giren bu esaslar bütün birimlerde uygulanır, hükümlerini rektör yürütür.",
}
FILLER[NEW] = FILLER[OLD]
UNIT = "biyomedikal_muhendisligi"


def source(url, title="Biyomedikal - Ders Programı"):
    return {"adres": url, "baslik": title, "konu": "ders_sinav_programi"}


def data(program=OLD, extra=(), **texts):
    """Uc belgeli kucuk veri: bolumun programi ve staj sayfasi, baska birimin yonergesi."""
    found = {program: "Pazartesi 09.00", STAJ: "Staj 20 gün", LAW: "Yönerge metni", **dict(extra)}
    found.update({globals()[name]: text for name, text in texts.items()})
    titles = {OLD: "Biyomedikal - Ders Programı", NEW: "Biyomedikal - Ders Programı", STAJ: "Staj", LAW: "Yönerge"}
    records = [{"url": url, "baslik": titles[url], "icerik": text} for url, text in found.items()]
    chunks = [{"source_url": url, "source_title": titles[url], "content": f"{titles[url]}: {text}. {FILLER[url]}", "chunk_id": url, "kategori": "x"}
              for url, text in found.items()]
    listing = {"bolumler": {UNIT: {"kaynaklar": [source(program), source(STAJ, "Staj")]}}}
    return Data(listing, records, chunks)


def text_of(before, after):
    return veri_denetimi.comment(*veri_denetimi.compare(before, after), "veri/duyuru-20270101", "a/b")


def test_yalniz_yeni_dosya_degismisse_pr_baglantisi_verilir():
    text = text_of(data(), data(NEW, NEW="Salı 10.00"))
    assert "compare/main...veri/duyuru-20270101" in text and "birleştirme.**" not in text


def test_metni_ayni_dosya_soylenir():
    assert "okunan metin eskisiyle aynı" in text_of(data(), data(NEW))


@pytest.mark.parametrize("after, reason", [
    (data(NEW, LAW="Başka metin"), "İstenmeyen 1 belge değişmiş: Yönerge"),
    (data(NEW, extra=[(OLD, "Pazartesi 09.00")]), "eski dosya veride kalmış"),
    (data(), "Dalda beklenen değişiklik yok"),
])
def test_beklenmeyen_degisiklikte_baglanti_yerine_uyari_yazilir(after, reason):
    text = text_of(data(), after)
    assert reason in text and "Bu dalı birleştirme" in text and "compare/" not in text


def test_ayiklanmamis_parca_soylenir():
    after = data(NEW)
    after.chunks.append(dict(after.chunks[0], chunk_id="kopya"))
    assert "Tekrar ayıklama yapılmamış: 1 fazla parça" in text_of(data(), after)


def test_yerine_yenisi_gelen_belge_bulunur():
    before = [source(OLD), source(STAJ, "Staj")]
    after = [source(NEW), source(STAJ, "Staj")]
    assert bolum_cek.replaced_documents(before, after, after) == {document_key(NEW): document_key(OLD)}
    # Eski adres listede baska yerde duruyorsa ya da liste degismediyse hicbir sey cikmaz.
    assert bolum_cek.replaced_documents(before, after, [*after, source(OLD, "Başka ad")]) == {}
    assert bolum_cek.replaced_documents(before, before, before) == {}


@pytest.mark.parametrize("place", ["orta", "son"])
def test_etiket_satiri_silinince_dosya_bicimi_korunur(tmp_path, place):
    path = tmp_path / "etiketler.json"
    original = (ROOT / "data" / "belge_etiketleri.json").read_text(encoding="utf-8")
    items = [item for item in json.loads(original)["belgeler"] if not item.get("kopyalar")]
    chosen = items[-1] if place == "son" else items[len(items) // 2]
    path.write_text(original, encoding="utf-8")
    assert bolum_cek.remove_labels({bolum_cek.label_key(chosen["adres"])}, path) == 1
    after = read_labels_file(str(path))
    assert label_errors(after) == [] and len(after["belgeler"]) == len(json.loads(original)["belgeler"]) - 1
    assert len(original.splitlines()) - len(path.read_text(encoding="utf-8").splitlines()) == 1


@pytest.fixture
def scripts(tmp_path, monkeypatch):
    (tmp_path / "pipeline").mkdir()
    (tmp_path / "chunks.json").write_text("eski", encoding="utf-8")
    (tmp_path / "pipeline/smart_chunker.py").write_text("open('chunks.json', 'w').write('ham')", encoding="utf-8")
    monkeypatch.setattr(bolum_cek, "ROOT", tmp_path)
    monkeypatch.setattr(bolum_cek, "CHUNKS", tmp_path / "chunks.json")
    monkeypatch.setenv("PYTHONIOENCODING", "cp1254")  # Windows'ta cikti dosyaya giderken

    def audit_script(code):
        (tmp_path / "pipeline/noise_audit.py").write_text(code, encoding="utf-8")
        return bolum_cek.rebuild_chunks(), (tmp_path / "chunks.json").read_text(encoding="utf-8")

    return audit_script


def test_ayiklama_windows_kodlamasinda_yarida_kalmaz(scripts):
    assert scripts("print('\\uf0b7'); open('chunks.json', 'w').write('ayiklanmis')") == (True, "ayiklanmis")


def test_ayiklama_bozulursa_eski_parcalar_geri_konur(scripts):
    assert scripts("raise SystemExit(1)") == (False, "eski")
