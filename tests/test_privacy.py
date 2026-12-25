"""Kisisel bilgi maskesi (core/privacy.py). Buradaki numaralar uydurmadir."""

import pytest

from core.privacy import mask


@pytest.mark.parametrize(
    "text, expected",
    [
        ("bana ali.veli+staj@ogr.example.edu.tr adresinden yazın", "bana [e-posta] adresinden yazın"),
        ("numaram 05321234567", "numaram [telefon]"),
        ("0532 123 45 67 ararsınız", "[telefon] ararsınız"),
        ("+90 (532) 123 45 67", "[telefon]"),
        ("532-123-4567", "[telefon]"),
        ("0380 542 11 33", "[telefon]"),
        ("TC 10000000146, kaydım silinmiş", "TC [numara], kaydım silinmiş"),
        ("TC 100 000 001 46", "TC [numara]"),
        ("öğrenci no 2110205012", "öğrenci no [numara]"),
        ("No:B211020501", "No:B[numara]"),
        ("IBAN TR12 0001 2345 6789 0123 4567 89", "IBAN [numara]"),
        ("kart 1234 5678 9012 3456", "kart [numara]"),
    ],
)
def test_kisisel_bilgi_maskelenir(text, expected):
    assert mask(text) == expected
    assert mask(mask(text)) == expected  # ikinci gecis metni bozmaz


@pytest.mark.parametrize(
    "text",
    [
        "2026-2027 güz yarıyılı 21.09.2026 - 02.01.2027 arasında mı?",
        "12.10.2026-15.10.2026 tarihleri, saat 17:00",
        "2023 2024 2025 yıllarında 240 AKTS ve 2,72 ortalama",
        "BM399 ve BM499 stajı 25+25 iş günü mü?",
        "5510 sayılı kanun ve 2547 sayılı kanunun 44. maddesi",
        "20-30 iş günü, 100 üzerinden 50 alırsam",
    ],
)
def test_tarih_ders_kodu_ve_kanun_numarasi_kalir(text):
    assert mask(text) == text
