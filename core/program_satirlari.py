"""Tek satira akmis program tablosunu, modele verilirken satirlarina ayirmak.

PDF'ten gelen sinav ve ders programlarinda satirlar arka arkaya diziliyor:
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

# Satirin basladigi yer, tablonun dizilisine gore. Sirayla denenir, tabloya uyan ilk dizilis kullanilir:
_ROW_STARTS = (
    # "5 OCAK SALI | 12:30-14:00 | 2.SINIF | MM 207 ..."
    re.compile(rf"(?<=\S) (?=(?i:{_DATE}) \| {_CLOCK})"),
    # haftalik programda "PAZARTESİ | 13:50-16:10 | 4. SINIF | ..."
    re.compile(rf"(?<=\S) (?=(?i:{_DAY}) \| {_CLOCK})"),
    # "5 Ocak Salı BMM411 Polimer Mühendisliği ... 11:30-13:00 M2-106"
    re.compile(rf"(?<=\S) (?=(?i:{_DATE}) {_CODE})"),
    # "ENM215 Olasılık 5 Ocak 2027 Salı 15:30 75dk Z1-Z2 ...": ders kodundan sonra, baska kod gelmeden tarih ve saat
    re.compile(rf"(?<=\S) (?={_CODE}(?:/{_CODE})*(?:(?!{_CODE}|\n).){{1,90}}?(?i:{_DATE}) {_CLOCK})"),
)
# Bir iki tarih cumle icinde de gecebilir; tablo saymak icin en az bu kadar satir aranir.
_MIN_ROWS = 3


def split_rows(text: str) -> str:
    """Metinde en az uc tablo satiri arka arkaya diziliyse her birini kendi satirina alir; yoksa metni aynen dondurur."""
    for pattern in _ROW_STARTS:
        if len(pattern.findall(text)) >= _MIN_ROWS:
            return pattern.sub("\n", text)
    return text
