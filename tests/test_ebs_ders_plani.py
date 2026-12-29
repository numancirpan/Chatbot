"""Bilgisayar Mühendisliği'nin ders planı (pipeline/ebs_ders_plani.py): sayfa doğru okunuyor, programlar karışmıyor."""
import json
import re
from pathlib import Path

import pytest

from core.etiketler import load_labels
from pipeline import ebs_ders_plani
from pipeline.ebs_ders_plani import PROGRAMS, add_turkish_names, plan_text, problems, read_page, turkish_names

ROOT = Path(__file__).resolve().parents[1]
URLS = {program: url for program, url in PROGRAMS.values()}
COLUMNS = ["Kodu", "Ders Adı", "Zorunlu mu?", "Ortalama", "T+U Saat", "Kredi", "AKTS"]


def _html(*semesters, year="2026 - 2027"):
    rows = lambda table: "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in table)
    tables = "".join(f"<table>{rows([COLUMNS, *semester])}</table>" for semester in semesters)
    return f"<p>Müfredat</p><option>[Varsayılan] Bilgisayar Mühendisliği, {year}</option><option>2015 - 2016</option>{tables}"


def _course(code, name, credit="3", ects="4"):
    return [code, name, "Evet", "Evet", "3 + 0", credit, ects]


def test_yariyil_toplami_tutmazsa_soylenir():
    good = read_page(_html([_course("BM101", "Bir"), _course("BM103", "İki"), ["Toplam:", "6", "8"]]))
    assert good["year"] == "2026-2027" and problems(good) == []
    wrong = read_page(_html([_course("BM101", "Bir"), ["Toplam:", "6", "8"]]))
    assert "1. yarıyıl" in problems(wrong)[0]
    dotted = read_page(_html([_course("BM101", "."), ["Toplam:", "3", "4"]]))
    assert "bozuk satır" in problems(dotted)[0]


def test_ingilizce_programin_dersine_turkce_adi_eklenir():
    turkish = read_page(_html([_course("BM229", "Sayısal Analiz"), ["Toplam:", "3", "4"]]))
    names_page = read_page(_html([_course("BM229", "Numerical Analysis"), ["Total:", "3", "4"]]))
    english = read_page(_html([_course("CE209", "Numerical analysis"), _course("CE485", "Cyber Security", ects="5"), ["Toplam:", "6", "8"]]))
    missing = add_turkish_names(english, turkish_names(turkish, names_page))
    assert missing == ["CE485 Cyber Security"]  # karşılığı olmayan derse ad uydurulmaz
    text = plan_text(english, "İngilizce")
    assert "CE209 Numerical analysis / Sayısal Analiz (" in text and "CE485 Cyber Security (" in text


def test_iki_yariyilin_ortak_secmelileri_bir_kez_yazilir():
    pool = lambda number, *rows: [_course(f"SEC{number}YY", "Seçmeli"), ["Toplam:", "3", "4"], [f"BM {number}. YY Seçmelisi (SEC) ↑"], *rows]
    page = read_page(_html(
        pool(1, _course("BM420", "Mimari"), _course("BM421", "Grafik"), _course("BM472", "Ağ", ects="5")),
        pool(2, _course("BM420", "Mimari"), _course("BM421", "Grafik"), _course("BM472", "Ağ", ects="4")),
    ))
    text = plan_text(page, "Türkçe")
    assert text.count("BM420 Mimari") == 1
    assert "1. ve 2. YARIYIL SEÇMELİ DERSLERİ (BM Seçmelisi), her ders için T+U Saat: 3 + 0, Kredi: 3, AKTS: 4: BM420 Mimari; BM421 Grafik" in text
    assert re.search(r"1\. YARIYIL SEÇMELİ DERSLERİ .*BM472 Ağ \(.*AKTS: 5\)", text)
    assert re.search(r"2\. YARIYIL SEÇMELİ DERSLERİ .*BM472 Ağ \(.*AKTS: 4\)", text)


def test_ayri_secmeli_gruplar_karismaz():
    """Çevre ve İnşaat sayfaları: bir yarıyılda birkaç grup var, grubun satırında ders kodu olmayabilir."""
    def group(name, ects="4"):
        return [name.split()[0] + ".Seç", name, "Hayır", "Evet", "3 + 0", "3", ects]

    def elective(code, name, ects="4"):
        return [code, name, "Hayır", "Evet", "3 + 0", "3", ects]

    social, technical = [elective("CEV361", "Kentleşme ve Çevre")], [elective("CEV331", "Çevre Hidrolojisi")]
    rows = [group("Sosyal Seçmeli"), group("Teknik Seçmeli"), ["Toplam:", "6", "8"]]
    page = read_page(_html(
        [*rows, ["Sosyal Seçmeli (Sos.Seç) 1. Yarıyıl ↑"], *social, ["Teknik Seçmeli 1. Yarıyıl ↑"], *technical],
        [*rows, ["Sosyal Seçmeli (Sos.Seç) 2. Yarıyıl ↑"], *social, ["Teknik Seçmeli 2. Yarıyıl ↑"], *technical, elective("CEV332", "Arıtma")],
    ))
    assert problems(page) == []
    text = plan_text(page, "", "Çevre Mühendisliği")
    lines = [line for line in text.splitlines() if "SEÇMELİ GRUBUN DERSLERİ" in line and not line.startswith("[TABLO]")]
    assert len(lines) == 3  # iki yarıyılda aynı olan sosyal liste bir kez, farklı teknik listeler ayrı
    assert "1. YARIYIL Sosyal Seçmeli; 2. YARIYIL Sosyal Seçmeli" in lines[0] and "CEV331" not in lines[0]
    assert "CEV332" not in lines[1] and "CEV332" in lines[2]
    assert "Sosyal.Seç Sosyal Seçmeli" in text


def test_grubu_olmayan_kodsuz_satir_hata_sayilir():
    row = ["", "Bilinmeyen Seçmeli", "Hayır", "Evet", "3 + 0", "3", "4"]
    assert any("bozuk satır" in p for p in problems(read_page(_html([row, ["Toplam:", "3", "4"]]))))


def _department_page(name, *semesters):
    return _html(*semesters).replace("Bilgisayar Mühendisliği", f"Mühendislik Fakültesi {name} Normal Öğretim")


def test_tek_programli_bolumun_plani_kendi_adiyla_yazilir(tmp_path, monkeypatch):
    """Elektrik-Elektronik, İnşaat ve Çevre'nin planı yalnız Eğitim Bilgi Sistemi'nde."""
    records, labels, page = tmp_path / "ek.json", tmp_path / "etiket.json", tmp_path / "cevre.html"
    records.write_text("[]", encoding="utf-8")
    labels.write_text((ROOT / "data" / "belge_etiketleri.json").read_text(encoding="utf-8"), encoding="utf-8")
    page.write_text(_department_page("Çevre Mühendisliği", [_course("CEV101", "Çevreye Giriş"), ["Toplam:", "3", "4"]]), encoding="utf-8")
    monkeypatch.setattr(ebs_ders_plani, "SUPPLEMENTAL", records)
    monkeypatch.setattr(ebs_ders_plani, "LABELS", labels)
    assert ebs_ders_plani.main(["--bolum", f"cevre_muhendisligi={page}"]) == 0
    assert ebs_ders_plani.main(["--bolum", f"cevre_muhendisligi={page}"]) == 0  # ikinci kez ekleyince çoğalmaz
    (record,) = json.loads(records.read_text(encoding="utf-8"))
    assert record["baslik"] == "Çevre Mühendisliği - Lisans Ders Planı, 2026-2027 Müfredatı"
    assert "2026-2027 müfredatı, Çevre Mühendisliği, 1. YARIYIL DERS PLANI (yarıyıl toplamı 3 kredi, 4 AKTS): CEV101" in record["icerik"]
    assert "Bilgisayar" not in record["icerik"] and "programın planı" not in record["icerik"]
    lines = [line for line in labels.read_text(encoding="utf-8").splitlines() if record["url"] in line]
    assert len(lines) == 1 and '"birim": ["cevre_muhendisligi"]' in lines[0]


def test_yanlis_bolumun_sayfasi_yazilmaz(tmp_path, monkeypatch):
    records, page = tmp_path / "ek.json", tmp_path / "insaat.html"
    records.write_text("[]", encoding="utf-8")
    page.write_text(_department_page("Çevre Mühendisliği", [_course("CEV101", "Çevreye Giriş"), ["Toplam:", "3", "4"]]), encoding="utf-8")
    monkeypatch.setattr(ebs_ders_plani, "SUPPLEMENTAL", records)
    assert ebs_ders_plani.main(["--bolum", f"insaat_muhendisligi={page}"]) == 1
    assert json.loads(records.read_text(encoding="utf-8")) == []


@pytest.fixture(scope="module")
def chunks():
    data = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    return {program: [c["content"] for c in data if c["source_url"] == url] for program, url in URLS.items()}


@pytest.mark.parametrize(
    "program, course, ects",
    [("Türkçe", "BM229 Sayısal Analiz", 3), ("İngilizce", "CE209 Numerical Analysis / Sayısal Analiz", 4),
     ("Türkçe", "BM397 Yaz Dönemi Stajı I", 3), ("İngilizce", "CE399 Summer Practice I / Yaz Dönemi Stajı I", 2)],
)
def test_verideki_plan_programi_ve_yiliyla_yazar(chunks, program, course, ects):
    found = [line for text in chunks[program] for line in text.splitlines() if course in line]
    assert len(found) == 1
    assert found[0].startswith(f"2026-2027 müfredatı, Bilgisayar Mühendisliği ({program} program), ")
    assert re.search(re.escape(course) + rf" \([^)]*AKTS: {ects}\)", found[0])


def test_bilgisayarin_ders_planlari_kendi_bolumunde(chunks):
    labels = load_labels()
    for program, url in URLS.items():
        assert labels.label_for(url).units == {"bilgisayar_muhendisligi"}
        assert len({m for text in chunks[program] for m in re.findall(r"(\d)\. YARIYIL DERS PLANI", text)}) == 8


@pytest.mark.parametrize("unit", sorted(ebs_ders_plani.DEPARTMENTS))
def test_bolumun_ders_plani_yalniz_kendi_etiketiyle(unit):
    url = ebs_ders_plani.DEPARTMENTS[unit]
    assert load_labels().label_for(url).units == {unit}
    data = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    found = {m for c in data if c["source_url"] == url for m in re.findall(r"(\d)\. YARIYIL DERS PLANI", c["content"])}
    assert len(found) == 8


def test_egitim_bilgi_sistemi_otomatik_okunmaz():
    """robots.txt kapalı: adres yalnız elle eklenen kaynaklarda durur, tarayıcının ve bölüm listelerinin hiçbirinde yoktur."""
    for path in ("pipeline/crawler.py", "data/bolum_kaynaklari.json", "source_rules.json"):
        assert "ebs.duzce.edu.tr" not in (ROOT / path).read_text(encoding="utf-8")
