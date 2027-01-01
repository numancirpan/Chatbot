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

from core.program_satirlari import split_rows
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
# Dersin gununu, saatini ya da salonunu soran sorudaki soru kelimeleri: dersin adi bunlardan sonra kalandir.
# "Programlama" ders adidir, soru kelimesi degil. Kisa olanlar aynen eslesir: "ve" ile "veritabani", "bu" ile "bulut", "ne" ile "nesne" silinmesin.
_ASKING = re.compile(
    r"ne|hangi|kac|kacta|kacinda|ara|guz|bahar|bu|bizim|var|mi|ve|icin|acaba|peki|yer|yeri|bitis|biter|bitiyor|sonu|\d\d?|20\d\d"
    r"|(?:zaman|gun|tarih|saat|nerede|nerde|salon|sinif|sinav|final|vize|donem|yariyil|bolum|ders|program(?!lama)|yapil|olacak|basl|hafta)\w*")
_PLACE_WORDS = ("nerede", "nerde", "salon", "sinif", "saat", "kacta", "yer")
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

    1 Ocak'a kadar Elektrik-Elektronik ve İnşaat boyleydi; programini veriye alinmadan yayimlayan her bolum boyle olur. Dersin gunu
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


_COURSE_CODE = re.compile(r"[a-z]{2,4}\d{3}")


def _words(text: str) -> List[str]:
    """Kelimeler; "BM 309" ile "BM309" ayni kod sayilir."""
    text = re.sub(r"[^a-z0-9 ]", " ", normalize_text(text))
    return re.sub(r"\b([a-z]{2,4}) (\d{3})\b", r"\1\2", text).split()


def _same_word(asked: str, written: str) -> bool:
    """Kisa kelime ("i", "ii") ve ders kodu aynen; uzun kelime bas harfleriyle ("nesne" ~ "nesneye") ya da ekiyle
    ("sistemlerinin" ~ "sistemleri") taninir. Ek dort harfi gecmez: "veritabani", "veri" degildir."""
    if asked == written:
        return True
    return min(len(asked), len(written)) >= 4 and (written.startswith(asked) or asked.startswith(written) and len(asked) - len(written) <= 4)


def _pairs(words: List[str]) -> List[str]:
    """Yan yana kelimelerin bitisik hali: "veri tabani" ile "veritabani" ayni ders olsun."""
    return [a + b for a, b in zip(words, words[1:])]


def exam_row_index(query: str, scope: str, chunks: List[Dict]) -> Optional[int]:
    """Bolumun en yeni sinav programinda, sorulan dersin satirini tasiyan parca; ders bulunamazsa None.

    Program parcalari onlarca dersin adindan olustugu icin tek dersin adiyla yapilan aramada geride kaliyor:
    30 Aralik'ta kelime aramasinda Bilgisayar'in 35 dersinden 5'i adiyla, 8'i koduyla sorulunca ilk 20 parcaya girmiyordu.
    """
    normalized = f" {normalize_text(query)}"
    names = next((names for words, names in EXAM_KINDS if any(f" {word}" in normalized for word in words)), ())
    if not scope or not names or not (asks_date(query) or any(f" {word}" in normalized for word in _PLACE_WORDS)):
        return None
    named = list(dict.fromkeys(word for word in _words(query) if _COURSE_CODE.fullmatch(word) or not _ASKING.fullmatch(word)))
    # Bolumun adi dersi ayirt etmez ama dersin adinda da gecebilir ("Bilgisayar Mühendisliğine Giriş").
    words = [word for word in named if not word.startswith(tuple(scope.split("_"))[:-1] + ("muhendislig",))]
    if not any(len(word) >= 4 for word in words):
        return None
    # "Proje Yönetimi" bir dersin adi olabilir: boyle bir kelime varsa ancak sorulan butun kelimeleri tasiyan satir sayilir.
    other_subject = any(f" {word}" in normalized for word in _OTHER_SUBJECTS)
    if other_subject and len(words) < 2:
        return None
    programs: Dict[int, List[int]] = {}
    for index, chunk in enumerate(chunks):
        label = chunk.get("etiket")
        if label is None or label.topic != EXAM_TOPIC or label.units != frozenset({scope}) or chunk.get("kategori") == "duyuru":
            continue
        title, year = normalize_text(label.title), _YEAR.search(label.title)
        if year and "duyuru" not in title and any(name in title for name in names):
            programs.setdefault(int(year[1]), []).append(index)
    best, best_score = None, None
    for index in programs[max(programs)] if programs else ():
        for row in split_rows(chunks[index].get("content", "")).splitlines():
            written = _words(row)
            spellings = written + _pairs(written)
            found = {word for word in named if any(_same_word(word, other) for other in spellings)}
            found |= {word for a, b in zip(named, named[1:]) if any(_same_word(a + b, other) for other in written) for word in (a, b)}
            matched = [word for word in words if word in found]
            # Sorulan kelimelerin yarisindan azi gecen satir baska bir derstir.
            if len(matched) * 2 < len(words) or not any(len(word) >= 4 for word in matched):
                continue
            if other_subject and len(matched) < len(words):
                continue
            # Esitlikte adi sorulan kelimeyle baslayan ders secilir: "İngilizce I", "Mesleki İngilizce I" degil.
            starts = any(_COURSE_CODE.fullmatch(code) and _same_word(named[0], name) for code, name in zip(written, written[1:]))
            score = (len(matched), len(found), starts, -len(written))
            if best_score is None or score > best_score:
                best, best_score = index, score
    return best


def live_table_note(item: Dict) -> str:
    """Program bolumun canli Google tablosundan elle okunduysa kanitin basina yazilan satir; degilse bos.

    Bilgisayar programini Google tablosunda yayimliyor ve satirlari sinavlara kadar yerinde degistiriyor ("Güncellendi").
    Dosyanin adresi hic degismedigi icin sabah taramasi bunu gormez; ogrenci tablonun hangi gunku halini okudugunu
    ve son halinin nerede oldugunu bilmeli.
    """
    url, read = item.get("source_url", ""), item.get("cekim_tarihi", "")[:10]
    if not url.startswith("https://docs.google.com/spreadsheets/") or not read:
        return ""
    day = ".".join(reversed(read.split("-")))
    return (
        f"Not: Bu tablo bölümün canlı Google tablosundan {day} tarihinde okundu; bölüm sonradan değiştirmiş olabilir. Bu "
        f"tablodan gün, saat ya da salon yazarsan sonuna bilginin tablonun {day} tarihli hali olduğunu ve sınavdan önce "
        f"tablonun son haline bakılması gerektiğini ekle: {url}\n"
    )


def _first_weekday(day: date) -> date:
    return day + timedelta(days={5: 2, 6: 1}.get(day.weekday(), 0))


def promote_exam_program(ranked: List[int], index: Optional[int]) -> List[int]:
    return ranked if index is None else [index] + [i for i in ranked if i != index]
