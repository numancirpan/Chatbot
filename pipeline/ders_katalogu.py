"""Ders katalogu ("Bologna ders içerikleri"): onlarca dersin art arda dizildigi yuzlerce sayfalik belge.

Resim, Heykel ve Muzik bolumlerinin katalogu uc belgede bir milyon karakter tutuyor. Bunun cogu her ders icin
yinelenen haftalik konu cizelgesi, kaynakca, yeterlilik tablosu ve is yuku hesabi. Oldugu gibi parcalaninca uc belge
1.100 parca ediyor (butun verinin yedide biri) ve bu satirlar ogrencinin sordugu seye cevap vermiyor.

Burada her dersten kimlik satiri (kod, yariyil, T+U, kredi, AKTS), on kosul, amac, icerik ve kazanimlar kalir.
Belgenin tam metni data/knowledge_base.json'da durmaya devam eder; yalniz aramaya giren parcalar kisalir.
"""

from __future__ import annotations

import re
from typing import List

MIN_COURSES = 20  # bundan az haftalik cizelgesi olan belge katalog degildir (tek dersin izlencesi, staj dosyasi)

_WEEKLY = re.compile(r"(?m)^[ \t]*Hafta[ \t]*\n+[ \t]*Konular[ \t]*$")
_KEEP = re.compile(
    r"^(\d+\s*\.\s*YARIYIL|Ders Bilgileri|Ders Adı|Ön Koşul|Dersin (Verilişi|Amacı|İçeriği)|"
    r"Ders(in)? Öğrenme Kazanımları(?! *n?ın? Program))")
_DROP = re.compile(
    r"^(Haftalık Konular|Hafta$|\d+\s*\.\s*Hafta|Konular$|Kaynaklar|Dersin Öğrenme Kazanımlarının|Program Yeterlilik|"
    r"Ölçme Yöntemi|\*DK|AKTS\s*/\s*İş Yükü|Etkinlik|Ders Saati|Dersin (Dili|Seviyesi|Türü|Koordinatörü|Yardımcıları)|Dersi Verenler)")
_CODE = re.compile(r"^[A-ZÇĞİÖŞÜ]{2,4} ?\d{3}$")
_HAS_CODE = re.compile(r"\b[A-ZÇĞİÖŞÜ]{2,4} ?\d{3}\b")
# pipeline/ders_tablolari.py'nin satiri: "Ders listesi: KOD (Yarıyıl: .., T+U Saat: .., Kredi: .., AKTS: ..);  (..)"
_ROW = re.compile(r": (\b[A-ZÇĞİÖŞÜ]{2,4} ?\d{3}\b [^;]*?\(Yarıyıl.*?)(?:;\s+\(|$)")


def is_course_catalog(text: str) -> bool:
    return len(_WEEKLY.findall(text)) >= MIN_COURSES


def _identity(table: List[str]) -> List[str]:
    """Kimlik tablosunun ilk satiri duz metin olur. Tablo olarak kalsa amac ve kazanimlardan ayri parcaya duser,
    o parcada hangi dersten soz edildigi gorunmez. Tablonun kalan satirlari dersin dili, turu gibi alanlardir."""
    text = "\n".join(table)
    found = [match.group(1).strip() for match in map(_ROW.search, table) if match]
    if found:
        return found
    if "Ders Adı" in text and "AKTS" in text:  # sutunlari ayrilamamis kimlik tablosu: satir oldugu gibi kalir
        return [line for line in table if _HAS_CODE.search(line) and not line.startswith("Sütunlar:")]
    return []


def trim_course_catalog(text: str) -> str:
    """Her dersin kimligi, amaci, icerigi ve kazanimlari; haftalik cizelge, kaynakca ve is yuku tablolari cikar."""
    if not is_course_catalog(text):
        return text
    kept: List[str] = []
    keeping = True
    table: List[str] | None = None
    previous = ""  # dersin adi kodundan onceki satirda durur
    for line in text.split("\n") + ["[/TABLO]"]:  # uzun belge kesilince son tablo kapanmamis olabilir
        stripped = " ".join(line.split())
        if stripped.startswith("[TABLO]"):
            table = [stripped]
            continue
        if table is not None:
            table.append(stripped)
            if stripped == "[/TABLO]":
                identity = [row for row in _identity(table) if not kept or row != kept[-1]]  # sayfa asan tablo yinelenir
                if identity:
                    kept += identity
                    keeping = True
                table = None
            continue
        if _CODE.match(stripped):
            if not keeping and previous:
                kept.append(previous)
            keeping = True
        elif _DROP.match(stripped):
            keeping = False
        elif _KEEP.match(stripped):
            keeping = True
        if keeping and stripped != "Ders Bilgileri":
            kept.append(line.strip())
        if stripped:
            previous = stripped
    if kept and kept[-1] == "[/TABLO]":
        kept.pop()
    return "\n".join(kept)
