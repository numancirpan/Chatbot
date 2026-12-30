"""Excel (.xlsx) dosyasini satir satir okur; ek paket gerektirmez (xlsx, icinde XML olan bir zip'tir).

Bolumler ders ve sinav programini Excel olarak yayimliyor. Duz okunan tabloda "MM 209 Dinamik" hucresinin
hangi gun, saat ve sinifa ait oldugu kaybolur: gun ve saat yalniz birlesik hucrenin ilk satirinda yazar.

- Program tablosu (basliginda GÜN ve SAAT olan): her ders kendi satirina yazilir,
      SALI | 10:10-11:40 | 3.SINIF | MM 303 Termodinamik II ...
  Saat, ders hucresinin kapladigi satirlardan hesaplanir (ilk satirin basi, son satirin sonu).
- Obur tablolar: "hucre | hucre"; bos hucre "-" olur ki sayilar baska sutuna kaymasin.
"""

from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree

_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_TIME = re.compile(r"(\d{1,2})[.:](\d{2})\s*-\s*(\d{1,2})[.:](\d{2})")
_FRACTION = re.compile(r"0[.]\d+")  # Excel'de saat, gunun kesridir: 0.5 = 12:00
_CLOCK_CELL = re.compile(r"\d{1,2}[.:]\d{2}(\s*-|$)")
_DATE_FORMATS = {14, 15, 16, 17, 22}
Grid = Dict[Tuple[int, int], str]


def is_xlsx(content: bytes) -> bool:
    return content[:2] == b"PK" and b"xl/workbook" in content


def _string(node) -> str:
    """<si>/<is> metni; Japonca okunus notlari (rPh) disinda butun <t> parcalari."""
    if node is None:
        return ""
    parts = [node.findtext(f"{_MAIN}t") or ""] + [run.findtext(f"{_MAIN}t") or "" for run in node.findall(f"{_MAIN}r")]
    return "".join(parts)


def _position(ref: str) -> Tuple[int, int]:
    letters, digits = re.fullmatch(r"([A-Z]+)(\d+)", ref).groups()
    column = 0
    for letter in letters:
        column = column * 26 + ord(letter) - 64
    return int(digits), column


def _date_styles(archive: zipfile.ZipFile) -> set:
    """Tarih bicimli hucre stillerinin numaralari."""
    if "xl/styles.xml" not in archive.namelist():
        return set()
    root = ElementTree.fromstring(archive.read("xl/styles.xml"))
    dates = set(_DATE_FORMATS)
    for item in root.iter(f"{_MAIN}numFmt"):
        code = re.sub(r'"[^"]*"|\[[^\]]*\]', "", item.get("formatCode", "")).lower()
        if "y" in code and "d" in code:
            dates.add(int(item.get("numFmtId")))
    formats = root.find(f"{_MAIN}cellXfs")
    return {index for index, xf in enumerate(formats if formats is not None else []) if int(xf.get("numFmtId", 0)) in dates}


def read_sheets(content: bytes) -> List[Tuple[str, Grid, List[Tuple[int, int, int, int]]]]:
    """[(sayfa adi, {(satir, sutun): metin}, birlesik alanlar)]; gizli sayfalar alinmaz."""
    archive = zipfile.ZipFile(io.BytesIO(content))
    shared: List[str] = []
    if "xl/sharedStrings.xml" in archive.namelist():
        root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        shared = [_string(item) for item in root.findall(f"{_MAIN}si")]
    relations = {item.get("Id"): item.get("Target").lstrip("/")
                 for item in ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
    dates = _date_styles(archive)
    sheets = []
    for sheet in ElementTree.fromstring(archive.read("xl/workbook.xml")).iter(f"{_MAIN}sheet"):
        if sheet.get("state") in {"hidden", "veryHidden"}:
            continue
        target = relations[sheet.get(f"{_REL}id")]
        root = ElementTree.fromstring(archive.read(target if target.startswith("xl/") else f"xl/{target}"))
        grid: Grid = {}
        for cell in root.iter(f"{_MAIN}c"):
            kind, value = cell.get("t"), cell.findtext(f"{_MAIN}v")
            if kind == "s":
                text = shared[int(value)] if value is not None else ""
            elif kind == "inlineStr":
                text = _string(cell.find(f"{_MAIN}is"))
            else:
                text = value or ""
                if text and kind is None and int(cell.get("s", 0)) in dates:
                    text = (datetime(1899, 12, 30) + timedelta(days=float(text))).strftime("%d.%m.%Y")
            text = " ".join(text.split())
            if text:
                grid[_position(cell.get("r"))] = text
        merges = []
        for item in root.iter(f"{_MAIN}mergeCell"):
            first, _, last = item.get("ref").partition(":")
            merges.append((*_position(first), *_position(last or first)))
        sheets.append((sheet.get("name", ""), grid, merges))
    return sheets


def fix_serial_dates(line: str) -> str:
    """Excel'in sayi olarak sakladigi gun ve saati yazar: "46392 | 0.4583333333333333" -> "05.01.2027 | 11:00".

    Dosya tarih bicimini tasimayabilir (Isletme Fakultesi'nin sinav programlari oyle). Baska bir sayi (ogrenci no,
    oda no) tarihe donmesin diye yalniz yan yana duran gun ve saat hucrelerine dokunulur.
    """
    cells = line.split(" | ")
    for index in range(len(cells) - 1):
        day, clock = cells[index], cells[index + 1]
        if not (re.fullmatch(r"4[3-9]\d{3}", day) and (_FRACTION.fullmatch(clock) or _CLOCK_CELL.match(clock))):
            continue
        cells[index] = (datetime(1899, 12, 30) + timedelta(days=int(day))).strftime("%d.%m.%Y")
        if _FRACTION.fullmatch(clock):
            minutes = round(float(clock) * 24 * 60)
            cells[index + 1] = f"{minutes // 60:02d}:{minutes % 60:02d}"
    return " | ".join(cells)


def _clock(text: str) -> Optional[Tuple[str, str]]:
    match = _TIME.search(text)
    return (f"{int(match[1]):02d}:{match[2]}", f"{int(match[3]):02d}:{match[4]}") if match else None


def _program_lines(grid: Grid, merges) -> Optional[List[str]]:
    """Program tablosunun satirlari; tabloda GÜN | SAAT basligi yoksa None."""
    header = next((row for (row, col), text in sorted(grid.items())
                   if text.upper() in {"GÜN", "GÜNLER"} and grid.get((row, col + 1), "").upper().startswith("SAAT")), None)
    if header is None:
        return None
    day_col = min(col for (row, col) in grid if row == header)
    time_col = day_col + 1
    span = {(top, left): (bottom, right) for top, left, bottom, right in merges}
    last_row = max(row for row, _ in grid)
    # Sutun -> sinif: "4. SINIF" basligi birlesik oldugu butun sutunlar icin gecerlidir.
    classes: Dict[int, str] = {}
    for (row, col), text in grid.items():
        if row == header and col > time_col:
            for column in range(col, span.get((row, col), (row, col))[1] + 1):
                classes[column] = text
    lines = [text for (row, _), text in sorted(grid.items()) if row < header]
    day, days, times = "", {}, {}
    for row in range(header + 1, last_row + 1):
        day = grid.get((row, day_col), day)
        clock = _clock(grid.get((row, time_col), ""))
        if clock:
            days[row], times[row] = day, clock
        elif (row - 1) in times and any(top < row <= bottom for (top, left), (bottom, _) in span.items() if left == time_col):
            days[row], times[row] = days[row - 1], times[row - 1]  # saati birlesik hucrenin ikinci satiri
    notes = []
    for (row, col), text in sorted(grid.items()):
        if row <= header or col <= time_col:
            continue
        if row not in times:
            notes.append((row, text))
            continue
        bottom = span.get((row, col), (row, col))[0]
        end = max((r for r in times if row <= r <= bottom and days[r] == days[row]), default=row)
        # Sinif basliginin sagina tasan sutunda sinif yazilmaz: hangi sinifin dersi oldugu tahmin edilmez.
        parts = [days[row], f"{times[row][0]}-{times[end][1]}", classes.get(col, ""), text]
        lines.append(" | ".join(part for part in parts if part))
    merged_notes: Dict[int, List[str]] = {}
    for row, text in notes:
        merged_notes.setdefault(row, []).append(text)
    return lines + [" | ".join(texts) for _, texts in sorted(merged_notes.items())]


def _plain_lines(grid: Grid, merges) -> List[str]:
    filled = dict(grid)
    for top, left, bottom, right in merges:  # dikey birlesik hucre her satirinda okunur ("Bölüm" gibi)
        if left == right and bottom > top and (top, left) in grid:
            for row in range(top + 1, bottom + 1):
                filled.setdefault((row, left), grid[(top, left)])
    lines = []
    for row in sorted({row for row, _ in filled}):
        columns = sorted(col for r, col in filled if r == row)
        covered = {col for top, left, bottom, right in merges if top <= row <= bottom for col in range(left + 1, right + 1)}
        cells = [filled.get((row, col), "-") for col in range(columns[0], columns[-1] + 1)
                 if (row, col) in filled or col not in covered]
        lines.append(" | ".join(cells))
    return lines


def xlsx_text(content: bytes) -> str:
    """Butun gorunur sayfalarin metni."""
    pages = []
    for _, grid, merges in read_sheets(content):
        if grid:
            lines = _program_lines(grid, merges) or _plain_lines(grid, merges)
            pages.append("\n".join(fix_serial_dates(line) for line in lines))
    return "\n\n".join(pages)
