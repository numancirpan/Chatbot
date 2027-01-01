"""Google tablosunda yayimlanan sinav programi: CSV halini, verideki [TABLO] satirlariyla ayni bicimde yazar.

Bilgisayar ve Elektrik-Elektronik Muhendisligi final programlarini Google tablosunda yayimliyor ve satirlari ayni
adreste degistiriyor. Tablo her sabah okunur; satirlar verideki kayitla ayni bicimde yazildigi icin dogrudan
karsilastirilir ve onaylanan degisiklik kayda elle dokunmadan gecer. Iki bolumun sutunlari ayridir: Bilgisayar'inki
sinif sinif (exam_rows), Elektrik-Elektronik'inki gun gun ve her salon ayri satirda (course_rows). Beklenen sutunlar
yoksa ValueError: tahmin edilmez, elle bakilir.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Dict, List, Tuple
from urllib.parse import parse_qs, urlparse

SHEET_HOST = "docs.google.com"
MONTHS = ("OCAK", "ŞUBAT", "MART", "NİSAN", "MAYIS", "HAZİRAN", "TEMMUZ", "AĞUSTOS", "EYLÜL", "EKİM", "KASIM", "ARALIK")
COLUMNS = ("Ders Kodu", "Ders Adı", "Gün", "Tarih", "Başlangıç", "Salon", "Not")
ROOM_COLUMNS = ("Sınav Tarihi", "Sınav Saati", "Ders Kodu", "Dersin Adı", "Dersin Sorumlusu", "Grup / Şube", "Sınav Binası", "Sınıf No")
WEEKDAYS = ("PAZARTESİ", "SALI", "ÇARŞAMBA", "PERŞEMBE", "CUMA", "CUMARTESİ", "PAZAR")
MANY_TEACHERS = 4  # bitirme projesi gibi derslerde otuza yakin ad yaziyor; satir okunmaz oluyor
_SHEET = re.compile(r"^/spreadsheets/d/([\w-]{20,100})(?:/|$)")
_CLASS = re.compile(r"^(\d)\. Sınıf$")
_DATE = re.compile(r"^(\d{2})\.(\d{2})\.(\d{4})$")
_TIME = re.compile(r"^\d{2}:\d{2}$")
_TIMES = re.compile(r"^\d{2}[.:]\d{2}-\d{2}[.:]\d{2}$")
_ROOM_BLOCK = re.compile(r"(\[TABLO\][^\n]*\n)(.*?)(\n\[/TABLO\])", re.S)
_SECOND_CODE = re.compile(r"^([A-ZÇĞİÖŞÜ]+ ?\d+) – (.+)$")
_READ_DATE = re.compile(r"\d{1,2} \w+ \d{4} tarihinde okunmuştur")
_BLOCK = re.compile(r"(\[TABLO\][^\n]*?(\d)\. sınıf\n)(.*?)(\n\[/TABLO\])", re.S)


def export_url(url: str) -> str:
    """Tablonun herkese acik CSV adresi; Google tablosu degilse bos. Adreste sekme yoksa tablonun ilk sekmesi okunur."""
    parsed = urlparse(url)
    sheet = _SHEET.match(parsed.path) if parsed.scheme == "https" and parsed.netloc == SHEET_HOST else None
    tab = (parse_qs(parsed.query).get("gid") or [""])[0]
    if not sheet or (tab and not tab.isdigit()):
        return ""
    return f"https://{SHEET_HOST}/spreadsheets/d/{sheet.group(1)}/export?format=csv" + (f"&gid={tab}" if tab else "")


def _upper(text: str) -> str:
    return text.replace("i", "İ").replace("ı", "I").upper()


def _row(level: str, cells: Dict[str, str]) -> Tuple[Tuple[str, ...], str]:
    date = _DATE.match(cells["Tarih"])
    if not date or not _TIME.match(cells["Başlangıç"]) or not cells["Ders Adı"] or not 1 <= int(date[2]) <= 12:
        raise ValueError(f"okunamayan satir: {' | '.join(cells.values())[:120]}")
    second = _SECOND_CODE.match(cells["Ders Adı"])
    course = f"{cells['Ders Kodu']}/{second[1]} {second[2]}" if second else f"{cells['Ders Kodu']} {cells['Ders Adı']}"
    room = cells["Salon"].rstrip(".")
    rooms = [f"Salon: {room}" if re.search(r"\d", room) else room] if room else []
    parts = [f"{int(date[1])} {MONTHS[int(date[2]) - 1]} {_upper(cells['Gün'])}", cells["Başlangıç"], f"{level}.SINIF", course, *rooms]
    return (date[3], date[2], date[1], cells["Başlangıç"]), " | ".join(parts + ([cells["Not"]] if cells["Not"] else []))


def exam_rows(text: str) -> Dict[str, List[str]]:
    """CSV -> sinif -> tarih ve saate gore dizili satirlar."""
    found: Dict[str, List[Tuple[Tuple[str, ...], str]]] = {}
    level, header = "", ()
    for raw in csv.reader(io.StringIO(text)):
        cells = [" ".join(cell.split()) for cell in raw]
        filled = [cell for cell in cells if cell]
        if len(filled) == 1:  # "2. Sınıf" ya da "Proje Dersleri" ara basligi
            match = _CLASS.match(filled[0])
            level, header = (match[1] if match else ""), ()
        elif filled and filled[0] == COLUMNS[0]:
            header = tuple(filled)
        elif filled and level:
            if header != COLUMNS:
                raise ValueError(f"beklenmeyen sutunlar: {', '.join(header)[:120]}")
            found.setdefault(level, []).append(_row(level, dict(zip(COLUMNS, cells))))
    if not found:
        raise ValueError("tabloda sinav satiri yok")
    return {level: [line for _, line in sorted(rows, key=lambda row: row[0])] for level, rows in found.items()}


def _room_cells(text: str) -> List[Dict[str, str]]:
    """Her salonu ayri satirda veren tablonun satirlari; baslik satiri bu bicimde degilse bos."""
    header, found = (), []
    for raw in csv.reader(io.StringIO(text)):
        cells = [" ".join(cell.split()) for cell in raw]
        if cells and cells[0] == ROOM_COLUMNS[0]:
            header = tuple(cells)
            if not set(ROOM_COLUMNS) <= set(header):
                raise ValueError(f"beklenmeyen sutunlar: {', '.join(header)[:120]}")
        elif header and sum(map(bool, cells)) > 1:  # tek dolu hucre: gun basligi ya da tablonun altindaki not
            found.append({name: dict(zip(header, cells)).get(name, "") for name in ROOM_COLUMNS})
    return found


def _course(code: str, name: str) -> str:
    """"EEM371 (A) Lab" + "Güç Elektroniği Lab" -> "EEM371 Güç Elektroniği Lab (A)": kod dersin adinin yaninda durur,
    grubun harfi adla karismaz ("C Programlama" sorusunda "(C)" grubu one geciyordu)."""
    groups = re.findall(r"\([^)]*\)", code)
    plain = " ".join(re.sub(r"\([^)]*\)", " ", code).split())
    return " ".join([plain.removesuffix(" Lab") if "Lab" in name else plain, name, *groups])


def course_rows(text: str) -> List[str]:
    """Salon salon yazilmis tablo -> sinav basina bir satir. Ayni dersin gruplari yan yana dursun diye ders koduna gore dizilir."""
    exams: Dict[Tuple[str, ...], Dict[str, List[str]]] = {}
    for cells in _room_cells(text):
        day, times, code, name, teacher, group, building, room = cells.values()
        if not _DATE.match(day) or not _TIMES.match(times) or not all((code, name, group, room)):
            raise ValueError(f"okunamayan satir: {' | '.join(cells.values())[:120]}")
        places = exams.setdefault((code, day, times.replace(".", ":"), name, teacher), {}).setdefault(group, [])
        place = f"{building} {room}".strip()
        # "AEKM Z6, Z7": ayni grubun ikinci salonunda binanin adi yinelenmez
        places.append(room if places and building and places[0].startswith(f"{building} ") else place)
    found = []
    for (code, day, times, name, teacher), groups in exams.items():
        number, month, year = map(int, _DATE.match(day).groups())
        try:
            when = date(year, month, number)
        except ValueError:
            raise ValueError(f"okunamayan tarih: {day}") from None
        who = [teacher if teacher.count("Dr.") < MANY_TEACHERS else "birden çok öğretim elemanı"] if teacher else []
        where = "; ".join(f"{group}: {', '.join(places)}" for group, places in groups.items())
        line = " | ".join([f"{number} {MONTHS[month - 1]} {WEEKDAYS[when.weekday()]}", times, _course(code, name), *who, f"Salon: {where}"])
        found.append(((code[:6], when, times, code), line))  # "EEM261 (B) / EEM201" de EEM261'in yaninda durur
    return [line for _, line in sorted(found, key=lambda item: item[0])]


def project_codes(text: str) -> List[str]:
    """Saati verilmeyen proje derslerinin kodlari (tablonun son bolumu)."""
    codes, inside = [], False
    for raw in csv.reader(io.StringIO(text)):
        filled = [" ".join(cell.split()) for cell in raw if cell.strip()]
        if len(filled) == 1:
            inside = filled[0] == "Proje Dersleri"
        elif inside and filled and filled[0] != COLUMNS[0]:
            codes.append(filled[0])
    return codes


def _edges(blocks) -> Tuple[str, str]:
    """En erken ve en gec sinavin gunu ve saati."""
    def order(line: str) -> Tuple[int, int, str]:
        day, time = line.split(" | ")[:2]
        number, month = day.split()[:2]
        return (MONTHS.index(month) + (12 if MONTHS.index(month) < 7 else 0), int(number), time)  # guz finali Ocak'a sarkar

    lines = sorted((line for block in blocks for line in block), key=order)
    return tuple(" ".join(line.split(" | ")[:2]) for line in (lines[0], lines[-1]))


def update_record(record_text: str, sheet: str) -> str:
    """Kaydin [TABLO] bloklarindaki satirlari tablonun bugunku satirlariyla degistirir.

    Aciklama yazisi elle yazildigi icin ona dokunulmaz; yazidaki ilk ve son sinav ya da proje dersleri artik
    tutmuyorsa ValueError."""
    if _room_cells(sheet):
        return _update_rooms(record_text, course_rows(sheet))
    rows = exam_rows(sheet)
    before = {match[2]: match[3].split("\n") for match in _BLOCK.finditer(record_text)}
    if before and _edges(before.values()) != _edges(rows.values()):
        raise ValueError("ilk ya da son sinavin gunu degismis; kaydin aciklama yazisi elle duzeltilmeli")
    missing = [code for code in project_codes(sheet) if code not in record_text]
    if missing:
        raise ValueError(f"proje dersleri degismis: {', '.join(missing)}")
    levels = [match[2] for match in _BLOCK.finditer(record_text)]
    if sorted(levels) != sorted(rows):
        raise ValueError(f"siniflar tutmuyor: kayitta {', '.join(levels)}, tabloda {', '.join(rows)}")
    return _BLOCK.sub(lambda match: match[1] + "\n".join(rows[match[2]]) + match[4], record_text)


def _update_rooms(record_text: str, rows: List[str]) -> str:
    blocks = _ROOM_BLOCK.findall(record_text)
    if len(blocks) != 1:
        raise ValueError("kayitta tek tablo bekleniyordu")
    if _edges([blocks[0][1].split("\n")]) != _edges([rows]):
        raise ValueError("ilk ya da son sinavin gunu degismis; kaydin aciklama yazisi elle duzeltilmeli")
    return _ROOM_BLOCK.sub(lambda match: match[1] + "\n".join(rows) + match[3], record_text)


def with_read_date(record_text: str, day: date) -> str:
    """Aciklama yazisindaki "30 Aralık 2026 tarihinde okunmuştur" tarihini yeniler."""
    return _READ_DATE.sub(f"{day.day} {MONTHS[day.month - 1].replace('I', 'ı').replace('İ', 'i').capitalize()} {day.year} tarihinde okunmuştur", record_text)


def plain_csv(text: str) -> str:
    """Tablonun satirlari, testin karsilastirdigi sade bicimde (tests/veri/bilgisayar-final.csv ve eem-final.csv)."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    rooms = _room_cells(text)
    if rooms:
        writer.writerow(ROOM_COLUMNS)
        writer.writerows(cells.values() for cells in rooms)
        return out.getvalue()
    writer.writerow(["sinif", "ders_kodu", "ders_adi", "gun", "tarih", "baslangic", "salon", "not"])
    level = ""
    for raw in csv.reader(io.StringIO(text)):
        cells = [" ".join(cell.split()) for cell in raw]
        filled = [cell for cell in cells if cell]
        if len(filled) == 1:
            level = (_CLASS.match(filled[0]) or [None, ""])[1]
        elif filled and level and filled[0] != COLUMNS[0]:
            writer.writerow([level, *cells[:len(COLUMNS)]])
    return out.getvalue()
