"""Bolum belgelerinin okuyuculari (Excel, ders tablosu, is akis semasi) ve Makine derlemelerinin kurallari."""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import pytest

from core.etiketler import load_labels
from pipeline import bolum_cek
from pipeline.ders_tablolari import course_table_blocks, read_course_table
from pipeline.xlsx_tables import fix_serial_dates, is_xlsx, xlsx_text

ROOT = Path(__file__).resolve().parents[1]
MAKINE, BM = "makine_muhendisligi", "bilgisayar_muhendisligi"


# --- Excel ---

def _xlsx(cells: dict, merges=()) -> bytes:
    """Tek sayfalik kucuk bir xlsx; cells: {"A1": "metin"}."""
    main = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    body = "".join(f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>' for ref, text in cells.items())
    joined = "".join(f'<mergeCell ref="{ref}"/>' for ref in merges)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("xl/workbook.xml", f'<workbook {main} xmlns:r="{rel}"><sheets><sheet name="S" sheetId="1" r:id="r1"/></sheets></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", '<Relationships><Relationship Id="r1" Target="worksheets/sheet1.xml"/></Relationships>')
        archive.writestr("xl/worksheets/sheet1.xml", f"<worksheet {main}><sheetData><row>{body}</row></sheetData><mergeCells>{joined}</mergeCells></worksheet>")
    return buffer.getvalue()


def test_ders_programinda_her_ders_gunu_saati_ve_sinifiyla_yazilir():
    content = _xlsx({"A1": "GÜZ DÖNEMİ DERS PROGRAMI", "A2": "GÜN", "B2": "SAAT", "C2": "1.SINIF", "D2": "2.SINIF",
                     "A3": "SALI", "B3": "8.30-9.20", "B4": "9.30-10.20", "B5": "10.30-11.20",
                     "C3": "MM 101 Statik", "D4": "MM 209 Dinamik", "F5": "MM 442 Enerji",
                     "A6": "CUMA", "B6": "8.30-9.20", "D6": "MM 207 Mukavemet I"},
                    merges=("A3:A5", "C3:C5", "D4:D5"))
    assert is_xlsx(content)
    assert xlsx_text(content).split("\n") == [
        "GÜZ DÖNEMİ DERS PROGRAMI",
        "SALI | 08:30-11:20 | 1.SINIF | MM 101 Statik",
        "SALI | 09:30-11:20 | 2.SINIF | MM 209 Dinamik",
        "SALI | 10:30-11:20 | MM 442 Enerji",  # sinif sutunu disinda: sinif tahmin edilmez
        "CUMA | 08:30-09:20 | 2.SINIF | MM 207 Mukavemet I",
    ]


def test_obur_excel_tablosunda_bos_hucre_sutunu_kaydirmaz():
    assert xlsx_text(_xlsx({"A1": "Ders", "B1": "T", "C1": "AKTS", "A2": "Fizik", "C2": "5"})) == "Ders | T | AKTS\nFizik | - | 5"


# --- Ders tablolari ---

PLAN = [
    ["1. YARIYIL DERS PLANI", "", "", "", "1. YARIYIL DERS PLANI", "", "", ""],
    ["Kodu", "Ders Adı", "AKTS", "Açıklama", "Kodu", "Ders Adı", "AKTS", "Açıklama"],
    ["MM304", "ISI TRANSFERİ", "5", "", "MM314", "ISI TRANSFERİ", "4", "Ders kodu değişti."],
    ["MM207", "MUKAVEMET-I", "5", "Değişiklik yok", "MM207", "MUKAVEMET-I", "5", ""],
]
SIDES = ("eski müfredat", "yeni müfredat")


def test_yan_yana_iki_mufredat_ayri_satirlara_yazilir():
    lines = [line for _, items in course_table_blocks(read_course_table(PLAN), sides=SIDES) for line in items]
    assert lines == [
        "eski müfredat, 1. YARIYIL DERS PLANI: MM304 ISI TRANSFERİ (AKTS: 5); MM207 MUKAVEMET-I (AKTS: 5)",
        "yeni müfredat, 1. YARIYIL DERS PLANI: MM314 ISI TRANSFERİ (AKTS: 4; Ders kodu değişti.); MM207 MUKAVEMET-I (AKTS: 5)",
    ]


def test_devam_sayfasi_onceki_sutun_adlarini_kullanir_uymayan_tablo_okunmaz():
    first = read_course_table(PLAN)
    following = read_course_table([["MM1", "A", "2", "", "MM2", "B", "3", ""], ["MM3", "C", "4", "x", "MM4", "D", "6", "y"]], first)
    assert [entry["values"] for section in following["sections"] for entry in section["entries"]] == ["AKTS: 2", "AKTS: 4", "AKTS: 3", "AKTS: 6"]
    assert read_course_table([["MM1", "2"]], first) is None  # hangi sayinin hangi sutuna ait oldugu belli degil
    assert read_course_table([["Form", "Tarih"], ["Form 1", "01.01.2026"]]) is None  # ders tablosu degil


def test_veya_ile_ayrilan_secenekler_ayri_liste_olur():
    table = read_course_table([["8. YARIYIL", "", ""], ["Kodu", "Ders Adı", "AKTS"], ["MM410", "BİTİRME PROJESİ", "10"],
                               ["", "VEYA", ""], ["MM412", "İŞYERİ EĞİTİMİ", "10"]])
    titles = [title for title, _ in course_table_blocks(table)]
    assert titles == ["8. YARIYIL (1. seçenek)", "8. YARIYIL (2. seçenek, belgede VEYA ile ayrılmış)"]


def test_cap_esdegerlik_tablosunda_dersler_eslenir():
    table = read_course_table([["BİYOMEDİKAL", "", "", "MAKİNE", "", ""], ["Kodu", "Ders Adı", "AKTS"] * 2,
                               ["BMM106", "Lineer Cebir", "3", "MM108", "Lineer Cebir", "2"]])
    (_, lines), = course_table_blocks(table, "KABUL EDİLEN DERSLER")
    assert lines == ["KABUL EDİLEN DERSLER: BİYOMEDİKAL BMM106 Lineer Cebir (AKTS: 3) = MAKİNE MM108 Lineer Cebir (AKTS: 2)"]


def test_uzun_listede_her_satir_basligini_tasir():
    rows = [["1. YARIYIL"] + [""] * 2, ["Kodu", "Ders Adı", "AKTS"]] + [[f"MM{n}", "UZUN ADLI BİR SEÇMELİ DERS", "4"] for n in range(100, 160)]
    (_, lines), = course_table_blocks(read_course_table(rows))
    assert len(lines) > 1 and all(line.startswith("1. YARIYIL: MM") and len(line) < 1000 for line in lines)
    assert sum(line.count("AKTS: 4") for line in lines) == 60


def test_word_ders_tablosunda_esit_sayilar_dusmez():
    docx = pytest.importorskip("docx")
    from pipeline.crawler import docx_text

    document = docx.Document()
    table = document.add_table(rows=2, cols=4)
    for row, values in zip(table.rows, (("Kodu", "Dersin Adı", "K", "AKTS"), ("MM410", "Bitirme", "6", "6"))):
        for cell, value in zip(row.cells, values):
            cell.text = value
    assert "MM410 Bitirme (K: 6, AKTS: 6)" in docx_text(document, tables=True)


# --- Is akis semasi ---

def test_semadaki_kutular_yukaridan_asagiya_okunur():
    docx = pytest.importorskip("docx")
    from docx.oxml import parse_xml

    from pipeline.crawler import docx_text, shape_lines

    names = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
             'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
             'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"')
    document = docx.Document()
    for text, x, y in (("Karar bildirilir", 0, 3_000_000), ("Hayır", 2_000_000, 2_050_000), ("Evet", 0, 2_000_000), ("Öğrenci başvurur", 0, 1_000_000)):
        document.element.body.insert(0, parse_xml(
            f'<w:p {names}><w:r><w:drawing><wp:anchor><wp:positionH relativeFrom="page"><wp:posOffset>{x}</wp:posOffset></wp:positionH>'
            f'<wp:positionV relativeFrom="page"><wp:posOffset>{y}</wp:posOffset></wp:positionV><wps:wsp><wps:txbx><w:txbxContent>'
            f'<w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:txbxContent></wps:txbx></wps:wsp></wp:anchor></w:drawing></w:r></w:p>'))
    assert shape_lines(document) == ["Şemadaki kutular, yukarıdan aşağıya:", "Öğrenci başvurur", "Evet | Hayır", "Karar bildirilir"]
    assert "Öğrenci başvurur" not in docx_text(document)  # butun site taramasi eskisi gibi


# --- Derlemeler ---

def _supplemental():
    records = json.loads((ROOT / "data" / "supplemental_sources.json").read_text(encoding="utf-8"))
    return [record for record in records if "#makine-" in record["url"]]


def test_derleme_belgesi_yeniden_cekilince_silinmez():
    base = {"url": "https://content.duzce.edu.tr/file/2d6a9f7a", "icerik": "eski"}
    compiled = {"url": base["url"] + "#makine-staj-soru-cevap", "icerik": "derleme"}
    fresh = {**base, "icerik": "yeni"}
    assert bolum_cek.merge_records([base, compiled], [fresh]) == [compiled, fresh]


def test_derlemeler_kaynagini_soyler_ve_yalniz_makineye_gorunur():
    records, labels = _supplemental(), load_labels()
    assert len(records) == 2
    for record in records:
        assert "resmî belgelerden derlenmiştir" in record["baslik"]
        # Buyuk harfli "Madde 36" metni yonetmelik gibi bolerdi; soru ile cevabi ayrilirdi.
        assert not re.search(r"(?:MADDE|Madde)\s+\d", record["icerik"])
        label = labels.label_for(record["url"])
        assert label.units == (MAKINE,) or list(label.units) == [MAKINE]
        assert labels.applies_to_unit(label, MAKINE) and not labels.applies_to_unit(label, BM)


def test_derlemenin_her_sorusunun_cevabi_ayni_parcada():
    chunks = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    for record in _supplemental():
        texts = [" ".join(chunk["content"].split()) for chunk in chunks if chunk["source_url"] == record["url"]]
        for block in record["icerik"].split("\n\n"):
            question, _, answer = block.partition("\n")
            if question.endswith("?"):
                first = " ".join(answer.split())[:80]
                assert any(question in text and first in text for text in texts), question


def test_powerpoint_text_follows_slide_order():
    import io
    import zipfile

    from pipeline.pptx_metni import is_pptx, pptx_text

    space = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
    slide = "<s {0}>" + "<a:p><a:r><a:t>{1}</a:t></a:r><a:r><a:t>{2}</a:t></a:r></a:p><a:p/></s>"
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as file:
        file.writestr("ppt/slides/slide10.xml", slide.format(space, "Staj ", "sonrası"))
        file.writestr("ppt/slides/slide2.xml", slide.format(space, "Staj ", "öncesi"))
        file.writestr("ppt/slideLayouts/slideLayout1.xml", slide.format(space, "Şablon ", "yazısı"))
    assert is_pptx(data.getvalue())
    assert not is_pptx(_xlsx({"A1": "Ders"}))
    assert pptx_text(data.getvalue()) == "Staj öncesi\n\nStaj sonrası"


def test_excelin_sayi_olarak_sakladigi_gun_ve_saat_yazilir():
    """İşletme Fakültesi'nin sinav programlarinda "05.01.2027 | 11:00" yerine "46392 | 0.4583..." okunuyordu."""
    assert fix_serial_dates("ISL117 | Matematik | 46392 | 0.4583333333333333 | Ali Kuşçu") == "ISL117 | Matematik | 05.01.2027 | 11:00 | Ali Kuşçu"
    assert fix_serial_dates("AIB101 | 46392 | 10:00-10:45 | FEF 305") == "AIB101 | 05.01.2027 | 10:00-10:45 | FEF 305"
    # Yaninda saat olmayan sayi (oda, ogrenci sayisi) oldugu gibi kalir.
    assert fix_serial_dates("Derslik | 46392 | FEF 305") == "Derslik | 46392 | FEF 305"


@pytest.mark.parametrize("rows, lines", [
    # İşletme ve Sağlık Yönetimi: baska sutun adlari, Romen rakamli yariyil
    ([["I. Yarıyıl", "", "", "II. Yarıyıl", "", ""], ["Dersin Kodu", "DERSİN ADI", "AKTS", "Dersin Kodu", "DERSİN ADI", "AKTS"],
      ["ISL101", "İşletme Bilimlerine Giriş", "6", "ISL102", "Yönetim ve Organizasyon", "6"]],
     ["I. Yarıyıl: ISL101 İşletme Bilimlerine Giriş (AKTS: 6)", "II. Yarıyıl: ISL102 Yönetim ve Organizasyon (AKTS: 6)"]),
    # Resim, Heykel, Müzik kataloglari: dersin adi kodundan onceki sutunda; ad okunurken dusuyordu
    ([["Ders Adı", "Kodu", "Yarıyıl", "AKTS"], ["Sanat Teknolojileri I", "RES103", "1. Yarıyıl", "3,0"]],
     ["Ders listesi: RES103 Sanat Teknolojileri I (Yarıyıl: 1. Yarıyıl, AKTS: 3,0)"]),
])
def test_ders_tablosunun_baska_bicimleri(rows, lines):
    assert [line for _, block in course_table_blocks(read_course_table(rows)) for line in block] == lines


def test_sinav_programi_ders_plani_sayilmaz():
    assert read_course_table([["Sıra No", "Ders Kodu", "Ders Adı", "Tarih"], ["1", "GİT101", "Psikolojiye Giriş", "6.1.2027"]]) is None
