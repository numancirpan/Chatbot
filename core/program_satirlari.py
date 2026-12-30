"""Tek satira akmis program tablosunu, modele verilirken satirlarina ayirmak.

Belge parcalanirken satir sonlari silindigi icin sinav ve ders programlarinin satirlari arka arkaya diziliyor:
"... M6-215 5 OCAK SALI | 10:00-10:45 | 2.SINIF | AIB 101 ... 5 OCAK SALI | 12:30-14:00 | 2.SINIF | MM 207 Mukavemet I ...".
Model bir dersin satirini bulurken yandaki satirin gununu alabiliyor (4 Ocak yazip saati dogru vermek gibi).
Burada yalniz satir basi konur: kelime eklenmez, silinmez, sirasi degismez. Arama metni ve veri dosyasi ayni kalir;
yalniz modele giden kanit metni satirli olur.
"""
import re

_DAY = r"(?:pazartes[iİ]|sal[ıI]|[çÇ]ar[şŞ]amba|per[şŞ]embe|cumartes[iİ]|cuma|pazar)"
_MONTH = r"(?:ocak|[şŞ]ubat|mart|n[iİ]san|may[ıI]s|haz[iİ]ran|temmuz|a[ğĞ]ustos|eyl[üÜ]l|ek[iİ]m|kas[ıI]m|aral[ıI]k)"
_DATE = rf"\d{{1,2}} {_MONTH}(?: \d{{4}})? {_DAY}"
_CODE = r"[A-ZÇĞİÖŞÜ]{2,4} ?\d{3}"
_CLOCK = r"\d{1,2}[:.]\d{2}"

# Satirin baslangici, tablonun dizilisine gore, ve tablo saymak icin en az kac satir gerektigi. Sirayla denenir, uyan ilk
# dizilis kullanilir. Dikey cizgili dizilis duz cumlede gecmez, tek satir yeter; otekilerde bir iki tarih cumle icinde de
# gecebilecegi icin uc satir aranir.
_LAYOUTS = tuple((re.compile(rf"(?:^|(?<=\s))(?={row})"), minimum) for row, minimum in (
    # "5 OCAK SALI | 12:30-14:00 | 2.SINIF | MM 207 ..."
    (rf"(?i:{_DATE}) \| {_CLOCK}", 1),
    # haftalik programda "PAZARTESİ | 13:50-16:10 | 4. SINIF | ..."
    (rf"(?i:{_DAY}) \| {_CLOCK}", 1),
    # "5 Ocak Salı BMM411 Polimer Mühendisliği ... 11:30-13:00 M2-106"
    (rf"(?i:{_DATE}) {_CODE}", 3),
    # "ENM215 Olasılık 5 Ocak 2027 Salı 15:30 75dk Z1-Z2 ...": ders kodundan sonra, baska kod gelmeden tarih ve saat
    (rf"{_CODE}(?:/{_CODE})*(?:(?!{_CODE}|\n).){{1,90}}?(?i:{_DATE}) {_CLOCK}", 3),
))


def split_rows(text: str) -> str:
    """Program tablosunun satirlarini alt alta dizer; tablo yoksa metni aynen dondurur."""
    for layout, minimum in _LAYOUTS:
        starts = [match.start() for match in layout.finditer(text)]
        if len(starts) >= minimum:
            edges = [0, *(start for start in starts if start), len(text)]
            return "\n".join(text[a:b].rstrip() for a, b in zip(edges, edges[1:]))
    return text
