"""PDF tablolarinin satir satir okunmasi (pipeline/pdf_tables.py) ve parcalanmasi (modelsiz).

Akademik takvim ve harc tablolarinda PyMuPDF'in duz metni hucreleri sutun sutun dokuyordu: olayin tarihi
ya da fakultenin ucreti, ait oldugu satirdan kopuyordu. Her satir artik sutun adlariyla tek satir.
"""

import pytest

from pipeline.pdf_tables import TABLE_END, TABLE_START, pdf_text_with_tables, split_tables, table_rows_text


def test_takvim_satiri_tarihleriyle_birlikte():
    rows = [
        ["2026-2027 GÜZ YARIYILI", "", ""],
        ["Başlangıç", "Bitiş", "Açıklama"],
        ["21.09.2026", "", "Güz Yarıyılı Derslerin Başlaması"],
        ["14.09.2026", "18.09.2026", "Güz Yarıyılı Ders Kayıtları"],
    ]
    result = table_rows_text(rows)
    assert result["lines"] == [
        "2026-2027 GÜZ YARIYILI | Başlangıç: 21.09.2026 | Açıklama: Güz Yarıyılı Derslerin Başlaması",
        "2026-2027 GÜZ YARIYILI | Başlangıç: 14.09.2026 | Bitiş: 18.09.2026 | Açıklama: Güz Yarıyılı Ders Kayıtları",
    ]


def test_harc_satiri_fakulte_ve_ogretim_turuyle():
    rows = [
        ["EĞİTİM BİRİMLERİ", "I.ÖĞRETİM ÖĞRENİM ÜCRETİ YARIYIL", "II.ÖĞRETİM ÖĞRENİM ÜCRETİ YARIYIL"],
        ["MÜHENDİSLİK FAKÜLTESİ", "1438,00", "5674,00"],
        ["ORMAN FAKÜLTESİ", "1438,00", ""],
    ]
    lines = table_rows_text(rows)["lines"]
    assert lines[0] == (
        "EĞİTİM BİRİMLERİ: MÜHENDİSLİK FAKÜLTESİ | I.ÖĞRETİM ÖĞRENİM ÜCRETİ YARIYIL: 1438,00 | "
        "II.ÖĞRETİM ÖĞRENİM ÜCRETİ YARIYIL: 5674,00"
    )
    assert "II.ÖĞRETİM" not in lines[1]  # bos hucreye deger uydurulmaz


def test_birlesik_baslik_saga_uzar_ve_etiket_satiri_birlesir():
    rows = [
        ["", "Başvuru Tarihi", ""],
        ["", "Başlangıç", "Bitiş"],
        ["-Kurum içi,", "09.07.2026", "21.07.2026"],
        ["-Kurumlar arası", "", ""],
    ]
    assert table_rows_text(rows)["lines"] == [
        "-Kurum içi, -Kurumlar arası | Başvuru Tarihi Başlangıç: 09.07.2026 | Başvuru Tarihi Bitiş: 21.07.2026"
    ]


def test_sonraki_sayfadaki_devam_tablosu_onceki_sutun_adlarini_alir():
    first = table_rows_text(
        [["BİRİM", "KONTENJAN", ""], ["", "2.SINIF", "3.SINIF"], ["MÜHENDİSLİK", "3", "1"]]
    )
    cont = table_rows_text([["BİRİM", "KONTENJAN", ""], ["ORMAN", "2", "0"]], first)
    assert cont["lines"] == ["BİRİM: ORMAN | KONTENJAN 2.SINIF: 2 | KONTENJAN 3.SINIF: 0"]


@pytest.mark.parametrize(
    "rows",
    [
        [["Başlık"]],  # tek satir
        [["21.09.2026", "Derslerin başlaması"]],  # sutun adi yok
        [["Açıklama", ""], ["Güz", "21.09.2026"]],  # tarih adsiz sutunda: neyin tarihi belli degil
    ],
)
def test_guvenle_okunamayan_tablo_satira_cevrilmez(rows):
    assert table_rows_text(rows) is None


def test_uzun_sutun_adi_satirda_kisalir_tam_hali_basta_kalir():
    long = "MERKEZİ PUAN İLE YATAY GEÇİŞ (EK-1 MADDE) (GENEL KONTENJANIN %30'su) İlgili Yönetmelik uyarınca zorunludur."
    result = table_rows_text([["PROGRAM", long], ["BİLGİSAYAR MÜH.", "3"]])
    assert result["lines"] == ["PROGRAM: BİLGİSAYAR MÜH. | MERKEZİ PUAN İLE YATAY GEÇİŞ: 3"]
    assert long in result["header"]


def _table_pdf(rows):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((40, 40), "T.C. DUZCE UNIVERSITESI AKADEMIK TAKVIM", fontname="helv")
    widths, x0, y0, height = [110, 110, 300], 40, 60, 22
    for r, row in enumerate(rows):
        x = x0
        for c, text in enumerate(row):
            rect = pymupdf.Rect(x, y0 + r * height, x + widths[c], y0 + (r + 1) * height)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            if text:
                page.insert_text((rect.x0 + 3, rect.y1 - 7), text, fontsize=9, fontname="helv")
            x += widths[c]
    return doc


def test_pdf_tablosu_satir_satir_okunur():
    doc = _table_pdf(
        [
            ["Baslangic", "Bitis", "Aciklama"],
            ["21.09.2026", "", "Guz Yariyili Derslerin Baslamasi"],
            ["14.09.2026", "18.09.2026", "Guz Yariyili Ders Kayitlari"],
        ]
    )
    text = pdf_text_with_tables(doc)
    assert text.startswith("T.C.")  # tablo disi metin kalir
    assert "Baslangic: 21.09.2026 | Aciklama: Guz Yariyili Derslerin Baslamasi" in text
    assert TABLE_START in text and TABLE_END in text


def test_parcalayici_tablo_satirlarini_ayri_parca_yapar():
    from pipeline.smart_chunker import process_entry

    text = (
        "T.C.\nDÜZCE ÜNİVERSİTESİ\n2026-2027 EĞİTİM-ÖĞRETİM YILI HARÇ ÜCRETLERİ\n"
        + "Ödemeler Türkiye Halk Bankası şubelerinden öğrenci numarası beyan edilerek yapılır. " * 3
        + f"\n{TABLE_START} ÖĞRENİM ÜCRETİ TABLOSU\nSütunlar: EĞİTİM BİRİMLERİ | I.ÖĞRETİM\n"
        "ÖĞRENİM ÜCRETİ TABLOSU | EĞİTİM BİRİMLERİ: MÜHENDİSLİK FAKÜLTESİ | I.ÖĞRETİM: 1438,00\n"
        f"ÖĞRENİM ÜCRETİ TABLOSU | EĞİTİM BİRİMLERİ: ORMAN FAKÜLTESİ | I.ÖĞRETİM: 1438,00\n{TABLE_END}\n"
    )
    chunks = process_entry({"url": "https://content.duzce.edu.tr/file/x", "icerik": text, "icerik_tipi": "pdf"})
    rows = [chunk for chunk in chunks if chunk["chunk_tipi"] == "tablo"]
    assert any("MÜHENDİSLİK FAKÜLTESİ | I.ÖĞRETİM: 1438,00" in chunk["content"] for chunk in rows)
    assert all(TABLE_START not in chunk["content"] for chunk in chunks)
    assert any("Halk Bankası" in chunk["content"] for chunk in chunks)  # tablo disi metin kaybolmaz


def test_tablosuz_metin_ayni_kalir():
    plain, tables = split_tables("Madde 1 metni\nikinci satir")
    assert tables == [] and plain == "Madde 1 metni\nikinci satir"


def test_gurultu_denetimi_sadece_sayisi_farkli_tablo_satirlarini_silmez():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
    import noise_audit

    base = "KONTENJAN | BİRİM ADI: MÜHENDİSLİK FAKÜLTESİ | PROGRAM ADI: X PR. | 2.SINIF YURTİÇİ: N | 3.SINIF: 1 " * 3
    chunks = [
        {"chunk_id": "a", "content": base.replace("N", "3"), "chunk_tipi": "tablo"},
        {"chunk_id": "b", "content": base.replace("N", "4"), "chunk_tipi": "tablo"},
    ]
    assert noise_audit.audit(chunks) == {}


def test_yenileme_yalniz_takvim_ve_harc_pdflerini_secer():
    from pipeline.tablolari_yenile import is_table_document

    assert is_table_document({"icerik_tipi": "pdf", "baslik": "2026-2027 Eğitim-Öğretim Yılı Akademik Takvimi"})
    assert is_table_document({"icerik_tipi": "pdf", "baslik": "2026-2027 Eğitim-Öğretim Yılı Harç Ücretleri"})
    assert not is_table_document({"icerik_tipi": "pdf", "baslik": "Ders Görevlendirmelerine İlişkin Usul ve Esaslar", "icerik": "ek ders ücreti"})
    assert not is_table_document({"icerik_tipi": "html", "baslik": "Akademik Takvim"})


def test_eksik_kaynaklar_yalniz_veride_olmayan_adresleri_ceker(monkeypatch):
    import pipeline.crawler as crawler_module
    from pipeline import tablolari_yenile

    calls = []

    class FakeCrawler:
        config = {
            "duyurular": ["https://ogrenciisleri.duzce.edu.tr/duyuru/1", "https://ogrenciisleri.duzce.edu.tr/duyuru/2"],
            "fakulte_bolum": ["https://bm.mf.duzce.edu.tr/sayfa/5910/x"],
        }

        def process_url(self, url, category):
            calls.append(url)
            if url.endswith("/x"):
                return None  # alinamayan adres eklenmez
            return {"url": url, "baslik": "Yeni", "kategori": category, "icerik": "metin"}

    monkeypatch.setattr(crawler_module, "AdvancedUniversityCrawler", FakeCrawler)
    records = [{"url": "https://ogrenciisleri.duzce.edu.tr/duyuru/1/", "icerik": "eski"}]
    added = tablolari_yenile.missing_sources(records)
    assert calls == ["https://ogrenciisleri.duzce.edu.tr/duyuru/2", "https://bm.mf.duzce.edu.tr/sayfa/5910/x"]
    assert [record["url"] for record in added] == ["https://ogrenciisleri.duzce.edu.tr/duyuru/2"]


def test_kontrol_satirlari_ilk_sekizden_sonrakileri_de_gosterir():
    from pipeline.tablolari_yenile import check_rows

    rows = [f"Fakülte {n} | 1.000,00" for n in range(10)] + [
        "MÜHENDİSLİK FAKÜLTESİ | Bilgisayar Mühendisliği (İngilizce) | Birinci öğretim: 50.400,00",
        "Güz Yarıyılı | Ders Kayıtları | Başlangıç: 14.09.2026 | Bitiş: 18.09.2026",
        "Güz Yarıyılı | Ara Sınavlar | Başlangıç: 09.11.2026",
    ]
    assert check_rows(rows) == rows[10:12]
    assert check_rows(rows[:8] + rows[10:11]) == rows[10:11]


def test_on_kontrol_main_disinda_ve_degisiklikte_durur(monkeypatch):
    import subprocess

    from pipeline import tablolari_yenile

    answers = {}

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout=answers[command[1]], stderr="")

    monkeypatch.setattr(tablolari_yenile.subprocess, "run", fake_run)
    answers.update({"branch": "veri/eski\n", "status": ""})
    assert "git checkout main" in tablolari_yenile.preflight()
    answers.update({"branch": "main\n", "status": " M data/chunks.json\n"})
    assert "git checkout -- data/" in tablolari_yenile.preflight()
    answers.update({"branch": "main\n", "status": ""})
    assert tablolari_yenile.preflight() == ""
    assert tablolari_yenile.branch_name().startswith("veri/tablo-satirlari-20")
