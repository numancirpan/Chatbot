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


def _takvim_blogu():
    from pipeline.pdf_tables import TABLE_END, TABLE_START

    g = "GÜZ YARIYILI (21 Eylül 2026 - 02 Ocak 2027)"
    satirlar = [
        "Sütunlar: Başlangıç | Bitiş | Açıklama",
        f"{g} | Başlangıç: 7.09.2026 | Bitiş: 18.09.2026 | Açıklama: Güz Yarıyılı Ders Kayıtları",
        f"{g} | Başlangıç: 21.09.2026 | Açıklama: GÜZ YARIYILI DERSLERİN BAŞLAMASI",
        f"{g} | Başlangıç: BAHAR YARIYILI (08 Şubat 2027 - 04 Haziran 2027)",
        f"{g} | Başlangıç: Başlangıç | Bitiş: Bitiş | Açıklama: Açıklama",
        f"{g} | Başlangıç: 27.01.2027 | Bitiş: 5.02.2027 | Açıklama: Bahar Yarıyılı Ders Kayıtları",
        f"{g} | Başlangıç: 3.04.2027 | Bitiş: 11.04.2027 | Açıklama: Ara Sınavlar",
        f"{g} | Açıklama: MEZUNİYET TÖRENİ (Tören Takvimi Ayrıca İlan Edilecektir.)",
        f"{g} | Başlangıç: YAZ OKULU",
        f"{g} | Başlangıç: Başlangıç | Bitiş: Bitiş | Açıklama: Açıklama",
        f"{g} | Başlangıç: 5.07.2027 | Bitiş: 9.07.2027 | Açıklama: Yaz Okulu Kayıtları",
        f"{g} | Başlangıç: 2026-2027 EĞİTİM ÖĞRETİM YILI TELAFİ PROGRAMI",
        f"{g} | Başlangıç: Derslerin başlaması ve bitimi süresince resmi tatil günlerindeki derslerin telafisi aşağıdaki günlerde yapılır.",
        f"{g} | Başlangıç: {g}",
        f"{g} | Başlangıç: Dersin Bulunduğu Tatil Günü | Açıklama: Telafinin Yapılacağı Tarih",
        f"{g} | Başlangıç: 29 Ekim 2026 Perşembe Cumhuriyet Bayramı | Açıklama: 01 Kasım 2026 Pazar",
    ]
    return "\n".join([f"{TABLE_START} {g}", *satirlar, TABLE_END])


def test_takvimin_bahar_ve_yaz_bolumleri_kendi_basligini_alir():
    from pipeline.pdf_tables import split_tables

    _, tables = split_tables(_takvim_blogu())
    titles = [title for title, _ in tables]
    assert titles == [
        "GÜZ YARIYILI (21 Eylül 2026 - 02 Ocak 2027)",
        "BAHAR YARIYILI (08 Şubat 2027 - 04 Haziran 2027)",
        "YAZ OKULU",
        "2026-2027 EĞİTİM ÖĞRETİM YILI TELAFİ PROGRAMI",
        "GÜZ YARIYILI (21 Eylül 2026 - 02 Ocak 2027)",
    ]
    bahar = dict(tables[1:2])["BAHAR YARIYILI (08 Şubat 2027 - 04 Haziran 2027)"]
    assert "BAHAR YARIYILI (08 Şubat 2027 - 04 Haziran 2027) | Başlangıç: 3.04.2027 | Bitiş: 11.04.2027 | Açıklama: Ara Sınavlar" in bahar
    # Mezuniyet töreni bölüm başlığı değil, baharın satırı olarak kalır
    assert any("MEZUNİYET TÖRENİ" in line for line in bahar)
    everything = [line for _, lines in tables for line in lines]
    assert not any("Başlangıç: Başlangıç" in line for line in everything)  # yinelenen sütun adları atlandı
    assert not any("Ara Sınavlar" in line for line in tables[0][1])  # baharın ara sınavı güz bölümünde değil
    telafi = tables[3][1]
    assert telafi[1].startswith("2026-2027 EĞİTİM ÖĞRETİM YILI TELAFİ PROGRAMI | Derslerin başlaması")  # adsız açıklama satırı
    guz_telafi = tables[4][1]
    assert guz_telafi[0] == "Sütunlar: Dersin Bulunduğu Tatil Günü | Telafinin Yapılacağı Tarih"
    assert guz_telafi[1].endswith("Dersin Bulunduğu Tatil Günü: 29 Ekim 2026 Perşembe Cumhuriyet Bayramı | Telafinin Yapılacağı Tarih: 01 Kasım 2026 Pazar")


def test_bolum_basligi_son_sutunda_ve_birlesik_sutun_adi():
    """2023-2024 takvimi: bölüm satırı 'Açıklama' sütununda, sütun adı 'GÜZ YARIYILI / Açıklama'."""
    from pipeline.pdf_tables import regroup_table

    lines = [
        "Sütunlar: Başlangıç | Bitiş | GÜZ YARIYILI / Açıklama",
        "Başlangıç: 17.07.2023 | Bitiş: 28.07.2023 | GÜZ YARIYILI Açıklama: Yatay Geçiş Başvuruları",
        "GÜZ YARIYILI Açıklama: BAHAR YARIYILI",
        "Başlangıç: Başlangıç | Bitiş: Bitiş | GÜZ YARIYILI Açıklama: Açıklama",
        "Başlangıç: 22.01.2024 | Bitiş: 26.01.2024 | GÜZ YARIYILI Açıklama: Kurumiçi Yatay Geçiş Başvuruları",
    ]
    groups = regroup_table("", lines)
    assert [title for title, _ in groups] == ["", "BAHAR YARIYILI"]
    assert groups[1][1] == [
        "Sütunlar: Başlangıç | Bitiş | Açıklama",
        "BAHAR YARIYILI | Başlangıç: 22.01.2024 | Bitiş: 26.01.2024 | Açıklama: Kurumiçi Yatay Geçiş Başvuruları",
    ]


def test_bolumsuz_tablo_aynen_kalir():
    from pipeline.pdf_tables import regroup_table

    lines = [
        "Sütunlar: Kontenjan / Kurum içi | Kontenjan / Kurumlar arası",
        "MÜHENDİSLİK FAKÜLTESİ | Bilgisayar Mühendisliği | Kontenjan Kurum içi: 3 | Kontenjan Kurumlar arası: 4",
        "MÜHENDİSLİK FAKÜLTESİ | Makine Mühendisliği | Kontenjan Kurum içi: 2 | Kontenjan Kurumlar arası: 2",
    ]
    assert regroup_table("Kontenjanlar", lines) == [("Kontenjanlar", lines)]


def test_iki_satirlik_baslik_ve_gunlu_tarih():
    """Radyo, Televizyon ve Sinema'nin final programi: ikinci baslik satiri her sutun adina yapisiyordu."""
    result = table_rows_text([
        ["RADYO, TELEVİZYON VE SİNEMA BÖLÜMÜ", None, None],
        ["2026-2027 GÜZ DÖNEMİ - FİNAL TAKVİMİ (03-10 OCAK 2027)", None, None],
        ["SıraNo", "Ders Kodu", "Tarih"],
        ["1", "RTS 115", "4.01.2027 Pazartesi"],
        ["2", "", ""],
    ])
    assert result["header"] == "Sütunlar: SıraNo | Ders Kodu | Tarih"
    assert result["lines"] == [
        "RADYO, TELEVİZYON VE SİNEMA BÖLÜMÜ 2026-2027 GÜZ DÖNEMİ - FİNAL TAKVİMİ (03-10 OCAK 2027)"
        " | SıraNo: 1 | Ders Kodu: RTS 115 | Tarih: 4.01.2027 Pazartesi"]


def test_ilk_satir_sutun_adina_karismaz():
    """İşletme Fakültesi takvimi: "05.11.2026 (Perşembe)" deger sayilmayinca ilk satir basliga giriyordu."""
    result = table_rows_text([
        ["FAALİYET", "TARİH"],
        ["Oryantasyon Programı", "05.11.2026 (Perşembe)"],
        ["Başvuru Başlangıcı", "02.11.2026"],
    ])
    assert result["lines"] == ["FAALİYET: Oryantasyon Programı | TARİH: 05.11.2026 (Perşembe)",
                               "FAALİYET: Başvuru Başlangıcı | TARİH: 02.11.2026"]


def test_sinav_programinda_gun_alttaki_satirlara_da_yazilir():
    """Orman Mühendisliği'nin programinda 55 sinavin 50'sinde gun okunmuyordu (birlesik hucre)."""
    result = table_rows_text([
        ["TARİH", "DERS KODU", "SAAT"],
        ["04.01.2027 Pazartesi", "OM463", "10:00-12:00"],
        [None, "OM211", "11:00-11:50"],
        ["05.01.2027 Salı", "OM311", "09:00-09:50"],
        [None, "OM415", None],
    ])
    assert [line.split(" | ")[0] for line in result["lines"]] == ["TARİH: 04.01.2027 Pazartesi"] * 2 + ["TARİH: 05.01.2027 Salı"] * 2
    assert result["lines"][3] == "TARİH: 05.01.2027 Salı | DERS KODU: OM415"  # yazilmayan saat uydurulmaz
