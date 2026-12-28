"""Bilgisayar Mühendisliği'nin ders planı (pipeline/ebs_ders_plani.py): sayfa doğru okunuyor, programlar karışmıyor."""
import json
import re
from pathlib import Path

import pytest

from core.etiketler import load_labels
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


def test_ders_planlari_yalniz_bilgisayarin(chunks):
    labels = load_labels()
    for program, url in URLS.items():
        assert labels.label_for(url).units == {"bilgisayar_muhendisligi"}
        assert len({m for text in chunks[program] for m in re.findall(r"(\d)\. YARIYIL DERS PLANI", text)}) == 8


def test_egitim_bilgi_sistemi_otomatik_okunmaz():
    """robots.txt kapalı: adres yalnız elle eklenen kaynaklarda durur, tarayıcının ve bölüm listelerinin hiçbirinde yoktur."""
    for path in ("pipeline/crawler.py", "data/bolum_kaynaklari.json", "source_rules.json"):
        assert "ebs.duzce.edu.tr" not in (ROOT / path).read_text(encoding="utf-8")
