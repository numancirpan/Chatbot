"""Google tablosunda yayimlanan sinav programi: CSV halini, verideki [TABLO] satirlariyla ayni bicimde yazar.

Bilgisayar Muhendisligi final programini Google tablosunda yayimliyor ve satirlari ayni adreste degistiriyor. Tablo
her sabah okunur; satirlar verideki kayitla ayni bicimde yazildigi icin dogrudan karsilastirilir ve onaylanan
degisiklik kayda elle dokunmadan gecer. Beklenen sutunlar yoksa ValueError: tahmin edilmez, elle bakilir.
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
_SHEET = re.compile(r"^/spreadsheets/d/([\w-]{20,100})(?:/|$)")
_CLASS = re.compile(r"^(\d)\. Sınıf$")
_DATE = re.compile(r"^(\d{2})\.(\d{2})\.(\d{4})$")
_TIME = re.compile(r"^\d{2}:\d{2}$")
_SECOND_CODE = re.compile(r"^([A-ZÇĞİÖŞÜ]+ ?\d+) – (.+)$")
_READ_DATE = re.compile(r"\d{1,2} \w+ \d{4} tarihinde okunmuştur")
_BLOCK = re.compile(r"(\[TABLO\][^\n]*?(\d)\. sınıf\n)(.*?)(\n\[/TABLO\])", re.S)


def export_url(url: str) -> str:
    """Tablonun herkese acik CSV adresi; Google tablosu degilse ya da sekmesi belli degilse bos."""
    parsed = urlparse(url)
    sheet = _SHEET.match(parsed.path) if parsed.scheme == "https" and parsed.netloc == SHEET_HOST else None
    tab = (parse_qs(parsed.query).get("gid") or [""])[0]
    return f"https://{SHEET_HOST}/spreadsheets/d/{sheet.group(1)}/export?format=csv&gid={tab}" if sheet and tab.isdigit() else ""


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


def with_read_date(record_text: str, day: date) -> str:
    """Aciklama yazisindaki "30 Aralık 2026 tarihinde okunmuştur" tarihini yeniler."""
    return _READ_DATE.sub(f"{day.day} {MONTHS[day.month - 1].replace('I', 'ı').replace('İ', 'i').capitalize()} {day.year} tarihinde okunmuştur", record_text)


def plain_csv(text: str) -> str:
    """Tablonun satirlari, testin karsilastirdigi sade bicimde (tests/veri/bilgisayar-final.csv)."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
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
