"""Ders katalogundan (Bologna ders icerikleri) haftalik cizelgeler cikar, dersin kimligi ve tanimi kalir."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.ders_katalogu import MIN_COURSES, trim_course_catalog
from pipeline.smart_chunker import process_entry


def course(code: str, table: bool) -> str:
    head = (f"[TABLO] Ders listesi\nDers listesi: {code} (Yarıyıl: 1. Yarıyıl, T+U Saat: 3 + 0, Kredi: 3,0, AKTS: 5,0);  (Yarıyıl: Türkçe)\n[/TABLO]"
            if table else f"Desen Atölyesi {code[-1]}\n{code}\n1. Yarıyıl\n3 + 0\n3,0\n5,0\nÖn Koşullar\nYok\nDersin Dili\nTürkçe")
    return "\n".join([head, "Dersin Amacı", f"{code} dersinde çizim becerisi kazandırmak.", "Ders Öğrenme Kazanımları",
                      "- Özgün çizim yapar.", "Haftalık Konular (İçerik)", "Hafta", "Konular", "1. Hafta", "Kömür kalem denemeleri",
                      "Kaynaklar", "Eski Bir Kitap, 1998", "AKTS / İş Yükü Tablosu",
                      "[TABLO]", "Sütunlar: Etkinlik | Sayısı", "Etkinlik: Final | Sayısı: 1", "[/TABLO]"])


def catalog(count: int) -> str:
    return "\n".join(course(f"RES{100 + number}", number % 2 == 0) for number in range(count))


def test_identity_and_description_stay_weekly_plan_goes():
    text = trim_course_catalog(catalog(MIN_COURSES))
    for number in range(MIN_COURSES):
        assert f"RES{100 + number}" in text and f"RES{100 + number} dersinde çizim becerisi" in text
    assert "RES100 (Yarıyıl: 1. Yarıyıl, T+U Saat: 3 + 0, Kredi: 3,0, AKTS: 5,0)\nDersin Amacı" in text  # tablo degil, ayni parcada
    assert "Desen Atölyesi 1\nRES101" in text  # dersin adi kodundan onceki satirda
    for gone in ("Kömür kalem", "Eski Bir Kitap", "Etkinlik", "Türkçe", "[TABLO]", "[/TABLO]"):
        assert gone not in text


def test_single_syllabus_and_other_documents_are_untouched():
    text = catalog(MIN_COURSES - 1)
    assert trim_course_catalog(text) == text


def test_truncated_catalog_keeps_its_last_course():
    text = catalog(MIN_COURSES) + "\n[TABLO] Ders listesi\nDers listesi: RES437 (Yarıyıl: 7. Yarıyıl, AKTS: 4,0);  (Yarıyıl: Türkçe)"
    assert trim_course_catalog(text).endswith("RES437 (Yarıyıl: 7. Yarıyıl, AKTS: 4,0)")


def test_chunks_name_the_course_they_describe():
    entry = {"url": "https://content.duzce.edu.tr/file/838dde38-fe04-4656-a400-47df5767c3b9", "baslik": "Resim Ders İçerikleri Katalogu",
             "icerik": catalog(MIN_COURSES), "icerik_tipi": "pdf", "kategori": "fakulte_bolum"}
    chunks = process_entry(entry)
    assert chunks and all("RES1" in chunk["content"] for chunk in chunks)
    assert entry["icerik"] == catalog(MIN_COURSES)  # belgenin tam metni degismez
