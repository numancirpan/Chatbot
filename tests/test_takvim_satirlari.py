"""Akademik takvimde tarihlerin aciklamaya baglanmasi ve takvim parcalarinin korunmasi (modelsiz)."""

import json
import re
from pathlib import Path

from pipeline.smart_chunker import calendar_rows, looks_like_academic_calendar, process_entry

SAMPLE = """2026-2027 EĞİTİM-ÖĞRETİM YILI AKADEMİK TAKVİMİ
Bitiş
Açıklama
9.07.2026
21.07.2026
Kurumlararası ve Kurumiçi Yatay Geçiş Başvuruları
23.09.2026
Ders Ekleme / Silme
GÜZ YARIYILI DERSLERİN BAŞLAMASI
21.08.2026
10.02.2027
1.02.2027
Başlangıç
7.02.2027
14.07.2027
BAHAR
28.08.2026
Başlangıç
20.09.2027
YAZ OKULU (12 Temmuz-13 Ağustos 2027)
12.07.2027
28.06.2027
Yaz Okulu
"""

LISANSUSTU = """2025-2026 EĞİTİM-ÖĞRETİM YILI LİSANSÜSTÜ AKADEMİK TAKVİMİ
Başlangıç
Bitiş
Açıklama
22.09.2025
DERSLERİN BAŞLAMASI
"""


def test_aralik_ve_bitis_tarihi_aciklamaya_baglanir():
    rows = calendar_rows(SAMPLE).splitlines()
    assert "9.07.2026 – 21.07.2026: Kurumlararası ve Kurumiçi Yatay Geçiş Başvuruları" in rows
    # Yalniz "Bitis / Aciklama" basligi altinda tek tarih bitis tarihidir.
    assert "son gün 23.09.2026: Ders Ekleme / Silme" in rows
    assert "GÜZ YARIYILI DERSLERİN BAŞLAMASI" in rows


def test_tam_baslikta_tek_tarih_o_gunun_tarihidir():
    assert "22.09.2025: DERSLERİN BAŞLAMASI" in calendar_rows(LISANSUSTU).splitlines()


def test_yanlis_eslesme_yapilmaz():
    rows = calendar_rows(SAMPLE).splitlines()
    joined = "\n".join(rows)
    # Toplu tarih dokumu, baslik kelimesi, buyuk harf sutun etiketi, yaziyla kendi tarihini
    # tasiyan satir ve ters sirali iki tarih hicbir satira baglanmaz.
    assert "21.08.2026 10.02.2027 1.02.2027" in rows
    assert ": Başlangıç" not in joined
    assert ": BAHAR" not in joined
    assert "YAZ OKULU (12 Temmuz-13 Ağustos 2027)" in rows
    assert "12.07.2027 28.06.2027" in rows and "Yaz Okulu" in rows


def test_takvim_tanima():
    assert looks_like_academic_calendar(SAMPLE * 4)
    assert not looks_like_academic_calendar("MADDE 1 - Bu yönerge akademik takvim ile ilgilidir. 1.02.2027")


def test_takvimin_tatil_ve_telafi_tablosu_gurultu_sayilmaz():
    # Gun adlari ve tarihlerle dolu telafi tablosu genel gurultu kuralina takilip atiliyordu;
    # "GUZ YARIYILI (21 Eylul 2026 - 02 Ocak 2027)" satiri boyle kaybolmustu.
    days = "\n".join(f"{d:02d} Kasım 2026 {g}" for d, g in zip(range(1, 15), ["Pazar", "Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi"] * 2))
    raw = SAMPLE * 3 + "Telafinin Yapılacağı Tarih\n" + days + "\nGÜZ YARIYILI (21 Eylül 2026 - 02 Ocak 2027)\n" + "1.11.2026\n" * 12
    entry = {"url": "https://example.edu/file/takvim", "icerik": raw, "icerik_tipi": "pdf",
             "baslik": "2026-2027 Eğitim-Öğretim Yılı Akademik Takvimi", "kategori": "merkezi_mevzuat"}
    text = " ".join(c["content"] for c in process_entry(entry))
    assert "GÜZ YARIYILI (21 Eylül 2026 - 02 Ocak 2027)" in text


LETTERHEAD = {"DÜZCE ÜNİVERSİTESİ"}  # antet satiri temizlikte bilerek atilir


def _current_calendar_text() -> str:
    chunks = json.loads(Path("data/chunks.json").read_text(encoding="utf-8"))
    text = " ".join(
        c["content"] for c in chunks if c["source_title"].startswith("2026-2027 Eğitim-Öğretim Yılı Akademik Takvimi")
    )
    return " ".join(text.split())


def test_veride_guncel_takvimin_tarihleri_var():
    text = _current_calendar_text()
    # Takvim tablosu satir satir okunuyor (pipeline/pdf_tables.py): tarih olayla ayni satirda
    assert "Başlangıç: 21.09.2026 | Bitiş: 23.09.2026 | Açıklama: Ders Ekleme / Silme" in text
    assert "GÜZ YARIYILI (21 Eylül 2026 - 02 Ocak 2027)" in text
    assert "BAHAR YARIYILI (08 Şubat 2027 - 04 Haziran 2027)" in text
    # Baharin ara sinavlari bahar basligiyla, guz basligiyla degil (pdf_tables.regroup_table)
    assert "BAHAR YARIYILI (08 Şubat 2027 - 04 Haziran 2027) | Başlangıç: 3.04.2027 | Bitiş: 11.04.2027" in text
    assert "GÜZ YARIYILI (21 Eylül 2026 - 02 Ocak 2027) | Başlangıç: 3.04.2027" not in text


def test_veride_takvim_metni_kaybolmaz():
    # Ham takvimin her aciklama satiri (tarih olmayan, 15 karakterden uzun) veride bulunmali.
    # Yenileme ya da kural degisikligi takvimin bir parcasini dusururse bu test yakalar.
    kb = json.loads(Path("data/knowledge_base.json").read_text(encoding="utf-8"))
    raw = next(
        e["icerik"] for e in kb
        if e.get("icerik_tipi") == "pdf" and e.get("baslik", "").startswith("2026-2027 Eğitim-Öğretim Yılı Akademik Takvimi")
    )
    text = _current_calendar_text()
    from pipeline.pdf_tables import split_tables

    plain, tables = split_tables(raw)
    # Tablo disindaki her aciklama satiri ve tablonun (bolumlerine ayrilmis) her satiri veride olmali
    expected = [" ".join(l.split()) for l in plain.splitlines()] + [
        " ".join(line.split()) for _, lines in tables for line in lines if not line.startswith("Sütunlar:")
    ]
    missing = [
        line for line in expected
        if len(line) > 15 and not line[0].isdigit() and line not in LETTERHEAD and line not in text
    ]
    assert not missing, missing[:5]
    # Ham tablodaki her tarih de veride (bolumleme bir satiri dusurmesin)
    dates = set(re.findall(r"\b\d{1,2}\.\d{2}\.\d{4}\b", raw))
    assert dates and not [d for d in dates if d not in text]


def test_basligi_tablo_satiri_olan_eski_takvimin_yili_metinden_bulunur():
    from pipeline.smart_chunker import calendar_year_of

    raw = SAMPLE.replace("2026", "2023").replace("2027", "2024") * 2
    assert calendar_year_of("Kurumlararası ve Kurumiçi Yatay Geçiş Başvuruları", raw) == 2023
    assert calendar_year_of("2026-2027 Eğitim-Öğretim Yılı Akademik Takvimi", raw) == 2026
    assert calendar_year_of("Staj Yönergesi", "MADDE 1 - Amaç") is None


def test_parca_sonundaki_baslik_sonraki_parcaya_tasinir():
    from pipeline.smart_chunker import split_sentences

    body = "Birinci kural uzun bir cümledir. " * 20
    tail = "Fakülte, 5510 sayılı Kanun hükümleri uyarınca staj yapan öğrencilerin sigorta işlemlerini yapar ve primleri öder."
    text = body + "C. Mühendislik Fakültesinin Sorumlulukları\n1.\n" + tail
    parts = split_sentences(text, len(body) + 50)
    last = parts[-1]
    assert last.startswith("C. Mühendislik Fakültesinin Sorumlulukları 1.")
    assert "sigorta işlemlerini yapar" in last
    assert not parts[0].rstrip().endswith("Sorumlulukları 1.")


def test_veride_staj_sozlesmesindeki_sigorta_maddesi_oznesiyle_ayni_parcada():
    chunks = json.loads(Path("data/chunks.json").read_text(encoding="utf-8"))
    texts = [c["content"] for c in chunks if c["source_title"].startswith("FR22")]
    hit = [t for t in texts if "öğrencilerin sigorta işlemlerini yapar" in t]
    assert hit and all("Mühendislik Fakültesinin Sorumlulukları" in t for t in hit)
