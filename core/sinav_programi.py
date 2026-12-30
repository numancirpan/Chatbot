"""Sinav gunu sorularinda bolumun kendi sinav programini akademik takvimin onune almak.

Akademik takvim butun universite icin sinav araligini verir (2026-2027 guz finalleri 3 Ocak Pazar gunu acilir);
bolumun programinda ilk sinav baska gun olabilir (4 Ocak Pazartesi). Program parcalari ders ders satirlardan
olustugu icin "Finaller ne zaman basliyor?" sorusunda geride kaliyor, bot takvimin gununu soyluyordu. Bu modul
bolum belliyken programin en erken sinavi tasiyan parcasini basa alir. Baska belge elenmez, takvim de kanitta kalir.
Programinda okunabilir gun olmayan bolumde (yalniz baglanti iceren sayfa) hicbir sey degismez.
"""
import re
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

from core.takvim import asks_date
from core.text import normalize_text

EXAM_TOPIC = "ders_sinav_programi"
# Sinav turu: (sorudaki kelimeler, belge basligindaki ve takvim satirindaki adlar), normalize_text sonrasi.
EXAM_KINDS = (
    (("final", "donem sonu sinav", "yariyil sonu sinav"), ("final", "donem sonu sinav")),
    (("vize", "ara sinav"), ("ara sinav",)),
)
# Soruda bunlardan ve bolum adindan baska kelime varsa (ders adi, not, mazeret, teslim...) soru donemin sinav gununu
# degil baska bir seyi soruyor sayilir ve hicbir sey degismez. Kelime basi eslesir.
_PLAIN_WORDS = ("ne", "zaman", "hangi", "gun", "tarih", "kacinda", "ilk", "son", "basl", "bit", "sona", "er", "sinav", "final",
                "donem", "yariyil", "sonu", "vize", "ara", "guz", "bahar", "bu", "bizim", "bolum", "muhendislig", "yil", "egitim",
                "ogretim", "yapil", "olacak", "var", "mi", "acaba", "peki", "20")
# Bu kelimelerden biri varsa soru sinavin gunu degil, notu, mazereti ya da teslimi hakkindadir.
_OTHER_SUBJECTS = ("not", "itiraz", "mazeret", "rapor", "proje", "odev", "teslim", "butunleme", "tek ders", "cift ders", "form", "basvur")
_TERMS = {"guz": ("guz",), "bahar": ("bahar",)}
_MONTHS = {name: number for number, name in enumerate(
    "ocak subat mart nisan mayis haziran temmuz agustos eylul ekim kasim aralik".split(), 1)}
_NUMERIC = re.compile(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d)")
_WRITTEN = re.compile(r"(?<!\d)(\d{1,2}) (" + "|".join(_MONTHS) + r")\b(?: (\d{4}))?")
_WINDOW = re.compile(r"Başlangıç:\s*([\d.]+)\s*\|\s*Bitiş:\s*([\d.]+)\s*\|\s*Açıklama:\s*([^\n|]*)")
_YEAR = re.compile(r"(20\d\d)\s*-\s*(?:20)?\d\d")
# Bolumler sinavlari araligin birkac gun disina tasiyabiliyor.
_MARGIN = timedelta(days=7)


def exam_kind(query: str, scope: str = "") -> Tuple[str, ...]:
    """Soru bir sinav doneminin gununu soruyorsa belge basligindaki adlari, sormuyorsa bos."""
    normalized = re.sub(r"[^a-z0-9 ]", " ", normalize_text(query))
    padded = f" {normalized}"
    plain = _PLAIN_WORDS + tuple(part for part in scope.split("_") if part)
    if not asks_date(query) or not all(word.startswith(plain) for word in normalized.split()):
        return ()
    return next((names for words, names in EXAM_KINDS if any(f" {word}" in padded for word in words)), ())


def _numeric(text: str) -> Optional[date]:
    match = _NUMERIC.search(text)
    try:
        return date(int(match[3]), int(match[2]), int(match[1])) if match else None
    except ValueError:
        return None


def exam_windows(calendar_texts: List[str], names: Tuple[str, ...]) -> List[Tuple[date, date]]:
    """Akademik takvimde bu sinav turunun araliklari."""
    found = []
    for text in calendar_texts:
        for start, end, label in _WINDOW.findall(text):
            days = _numeric(start), _numeric(end)
            if all(days) and any(name in normalize_text(label) for name in names):
                found.append(days)
    return sorted(set(found))


def first_exam_day(text: str, windows: List[Tuple[date, date]]) -> Optional[date]:
    """Parcadaki en erken sinav gunu. Yalniz sinav araligina dusen gunler sayilir (guncelleme tarihi elenir)."""
    def inside(day: date) -> bool:
        return any(start - _MARGIN <= day <= end + _MARGIN for start, end in windows)

    days = [_numeric(match.group(0)) for match in _NUMERIC.finditer(text)]
    for day, month, year in _WRITTEN.findall(normalize_text(text)):
        # "4 OCAK PAZARTESI" yilsiz yazilabiliyor: yil, sinav araligindan bulunur.
        years = {int(year)} if year else {edge.year for window in windows for edge in window}
        for value in years:
            try:
                days.append(date(value, _MONTHS[month], int(day)))
            except ValueError:
                pass
    return min((day for day in days if day and inside(day)), default=None)


def exam_program_index(query: str, scope: str, chunks: List[Dict], calendar: List[int]) -> Optional[int]:
    """Bolumun en yeni sinav programinda en erken sinavi tasiyan parcanin sirasi; yoksa None."""
    names = exam_kind(query, scope)
    if not scope or not names:
        return None
    windows = exam_windows([chunks[i].get("content", "") for i in calendar], names)
    asked = {term for term in _TERMS if f" {term}" in f" {normalize_text(query)}"}
    found = []
    for index, chunk in enumerate(chunks):
        label = chunk.get("etiket")
        if label is None or label.topic != EXAM_TOPIC or label.units != frozenset({scope}):
            continue
        title = normalize_text(label.title)
        year = _YEAR.search(label.title)
        # "... Programı Duyurusu" sayfasi yalniz degisen sinavlari yazabiliyor; ilk gun ondan okunmaz.
        if not year or "duyuru" in title or not any(name in title for name in names) or any(t not in title for t in asked):
            continue
        day = first_exam_day(chunk.get("content", ""), windows)
        if day:
            found.append((-int(year[1]), day, index))
    if not found:
        return None
    _, day, index = min(found)
    # Tablosu bozuk okunan programda ilk gun kaybolabiliyor (İnşaat'ta 4 Ocak okunamadi, 5 Ocak ilk gun sanildi).
    # Bu yuzden gun, araligin ilk is gunune denk gelmiyorsa programa guvenilmez ve takvim oldugu gibi kalir.
    return index if any(start - _MARGIN <= day <= _first_weekday(start) for start, _ in windows) else None


def exam_page_index(query: str, scope: str, chunks: List[Dict], calendar: List[int]) -> Optional[int]:
    """Programinin tablosu veride olmayan bolumde ("Veritabanı finali ne zaman?") programin yayimlandigi sayfa.

    Bilgisayar ve Elektrik-Elektronik programini Google tablosunda, İnşaat okunamayan bir PDF'te yayimliyor. Dersin gunu
    kanitta yokken sayfa da gelmezse bot yalniz takvimdeki araligi soyluyor, ogrenci programi nerede bulacagini ogrenemiyordu.
    Tablosu veride olan bolumde None: dersin satirini arama bulur.
    """
    normalized = f" {normalize_text(query)}"
    names = next((names for words, names in EXAM_KINDS if any(f" {word}" in normalized for word in words)), ())
    if not scope or not names or not (asks_date(query) or " program" in normalized) or any(f" {word}" in normalized for word in _OTHER_SUBJECTS):
        return None
    windows = exam_windows([chunks[i].get("content", "") for i in calendar], names)
    pages: Dict[int, List[int]] = {}
    for index, chunk in enumerate(chunks):
        label = chunk.get("etiket")
        if label is None or label.topic != EXAM_TOPIC or label.units != frozenset({scope}):
            continue
        title = normalize_text(label.title)
        year = _YEAR.search(label.title)
        if year and any(name in title for name in names):
            pages.setdefault(int(year[1]), []).append(index)
    if not pages:
        return None
    newest = pages[max(pages)]
    if any("duyuru" not in normalize_text(chunks[i]["etiket"].title) and first_exam_day(chunks[i].get("content", ""), windows) for i in newest):
        return None
    return newest[0]


def _first_weekday(day: date) -> date:
    return day + timedelta(days={5: 2, 6: 1}.get(day.weekday(), 0))


def promote_exam_program(ranked: List[int], index: Optional[int]) -> List[int]:
    return ranked if index is None else [index] + [i for i in ranked if i != index]
