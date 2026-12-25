"""Akademik takvimde tarihlerin aciklamaya baglanmasi (pipeline/smart_chunker.py, modelsiz)."""

import json
from pathlib import Path

from pipeline.smart_chunker import calendar_rows, looks_like_academic_calendar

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
"""


def test_tarih_satirlari_aciklamaya_baglanir():
    rows = calendar_rows(SAMPLE).splitlines()
    assert "9.07.2026 – 21.07.2026: Kurumlararası ve Kurumiçi Yatay Geçiş Başvuruları" in rows
    assert "23.09.2026: Ders Ekleme / Silme" in rows
    assert "GÜZ YARIYILI DERSLERİN BAŞLAMASI" in rows


def test_toplu_tarih_dokumu_bir_satira_baglanmaz():
    # Baslangic sutununun toplu dokumu: hangi satira ait oldugu bilinmez.
    rows = calendar_rows(SAMPLE).splitlines()
    assert "21.08.2026 10.02.2027 1.02.2027" in rows and "Başlangıç" in rows


def test_takvim_tanima():
    assert looks_like_academic_calendar(SAMPLE * 4)
    assert not looks_like_academic_calendar("MADDE 1 - Bu yönerge akademik takvim ile ilgilidir. 1.02.2027")


def test_veride_guncel_takvimde_ders_ekleme_tarihi_var():
    chunks = json.loads(Path("data/chunks.json").read_text(encoding="utf-8"))
    text = " ".join(
        c["content"] for c in chunks if c["source_title"].startswith("2026-2027 Eğitim-Öğretim Yılı Akademik Takvimi")
    )
    assert "23.09.2026: Ders Ekleme / Silme" in " ".join(text.split())
