"""PDF tablolarini satir satir okur (PyMuPDF find_tables).

Sorun: PyMuPDF'in duz metni (page.get_text) tablo hucrelerini sutun sutun dokuyordu. Akademik takvimde
"GÜZ YARIYILI DERSLERİN BAŞLAMASI" satirinin tarihi (21.09.2026) metnin sonundaki tarih yiginina dusuyor,
harc tablosunda fakulte satiri ile "I. öğretim öğrenim ücreti" sutun basligi ayri parcalara gidiyordu.
Model tarihi ya da ucreti hangi olaya/fakulteye ait oldugunu bilmeden goruyordu.

Burada her tablo satiri tek satirlik bir metin olur, sutun adlariyla birlikte:

    [TABLO] Düzce Üniversitesi Yatay Geçişler Başvuru Takvimi
    Düzce Üniversitesi Yatay Geçişler Başvuru Takvimi | Kurum içi, Kurumlar arası | Başvuru Tarihi Başlangıç: 09.07.2026 | ...
    [/TABLO]

Kurallar:
- Satir, basligini ve sutun adlarini kendisi tasir; parca nerede bolunurse bolunsun anlami kaybolmaz.
- Guvenle okunamayan tablo (sutun adi bulunamayan, tek satirlik ya da hucre sayisi tutmayan) satirlara
  cevrilmez; o bolgenin eski duz metni kullanilir. Yanlis tarih ya da ucret, eksik olandan kotudur.
- Metin kaybolmaz: tablo hucrelerindeki her yazi satirlarda yer alir, tablo disindaki metin de aynen kalir.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence

TABLE_START = "[TABLO]"
TABLE_END = "[/TABLO]"
_LEVEL = "\u241f"  # baslik katmanlari arasi (yazida gecmeyen ayirac)

# Veri satiri isareti: tarih, para ya da sayi. Bu tasiyan ilk satir baslik satirlarini bitirir.
_VALUE = re.compile(r"^\s*(\d{1,2}[./]\d{1,2}[./]\d{2,4}|\d+(?:[.,]\d+)*)\s*(?:TL|₺)?\s*$")


def _clean(cell: Optional[str]) -> str:
    return " ".join(str(cell or "").split())


def _is_value(text: str) -> bool:
    return bool(_VALUE.match(text))


def _row_has_value(row: Sequence[str]) -> bool:
    return any(_is_value(cell) for cell in row if cell)


def _short_name(part: str) -> str:
    """Uzun sutun basliginin kisa adi: aciklama ve dipnot kismi atilir (tam hali tablonun basinda kalir)."""
    if len(part) <= 40:
        return part
    cut = re.split(r"\s\(|\s\*|\.\s", part, maxsplit=1)[0].strip()
    return cut if len(cut) >= 8 else part


def table_rows_text(rows: List[List[Optional[str]]], previous: Optional[dict] = None) -> Optional[dict]:
    """Tablo hucrelerinden satir metinleri; guvenle okunamiyorsa None.

    Ilk satir tek dolu hucreliyse tablonun basligidir. Ardindan veri tasimayan satirlar sutun adlaridir
    (birlesik baslik hucreleri saga dogru uzatilir: "Başvuru Tarihi" + "Başlangıç" / "Bitiş").
    Sonraki satirlar veri satiridir; deger tasimayan ve onceki satirin etiketini suren satir (birlesik
    etiket hucresi) onceki satira eklenir.
    """
    grid = [[_clean(cell) for cell in row] for row in rows if row]
    grid = [row for row in grid if any(row)]
    if len(grid) < 2:
        return None
    width = max(len(row) for row in grid)
    grid = [row + [""] * (width - len(row)) for row in grid]

    title = ""
    # Tablo basligi: yalniz ilk hucresi dolu satir. Ortadaki tek hucre birlesik sutun basligidir ("Başvuru Tarihi").
    if grid[0][0] and sum(1 for cell in grid[0] if cell) == 1 and not _row_has_value(grid[0]):
        title = next(cell for cell in grid[0] if cell)
        grid = grid[1:]

    header_rows: List[List[str]] = []
    while grid and not _row_has_value(grid[0]):
        header_rows.append(grid.pop(0))
    if not header_rows or not grid:
        return None

    # Birlesik baslik hucresi: altindaki satirda o sutunda yazi varsa soldaki baslik saga uzatilir.
    filled: List[List[str]] = []
    for level, row in enumerate(header_rows):
        out = list(row)
        for col in range(1, width):
            below = any(header_rows[lower][col] for lower in range(level + 1, len(header_rows)))
            if not out[col] and out[col - 1] and below:
                out[col] = out[col - 1]
        filled.append(out)
    names = []
    for col in range(width):
        parts: List[str] = []
        for row in filled:
            if row[col] and (not parts or parts[-1] != row[col]):
                parts.append(row[col])
        names.append(_LEVEL.join(parts))

    # Onceki sayfadaki tablonun devami: ayni genislik ve ayni ust baslik, ama alt basliklar yinelenmemis
    # ("III.DÖNEM", "2.SINIF YURTİÇİ"). Sayilar adsiz sutunlara dusmesin diye onceki tablonun adlari kullanilir.
    full_names = names
    if previous and previous["width"] == width and not title:
        first = [cell for cell in header_rows[0] if cell]
        if first and first == [cell for cell in previous["first_header"] if cell]:
            names, full_names, title = previous["names"], previous["full_names"], previous["title"]

    # Sutun adi olmayan sutunlar etiket sutunudur (satirin adi: "Kurum içi", "MÜHENDİSLİK FAKÜLTESİ").
    data: List[List[str]] = []
    for row in grid:
        if data and not _row_has_value(row) and all(not cell for col, cell in enumerate(row) if names[col]):
            # Degersiz devam satiri: birlesik etiket hucresinin ikinci satiri
            for col, cell in enumerate(row):
                if cell:
                    data[-1][col] = f"{data[-1][col]} {cell}".strip()
            continue
        data.append(list(row))
    if not data:
        return None

    short = [" ".join(_short_name(part) for part in name.split(_LEVEL)) if name else "" for name in names]
    lines = []
    for row in data:
        if any(cell and _is_value(cell) and not names[col] for col, cell in enumerate(row)):
            # Sayi ya da tarih adsiz bir sutunda: neyin degeri oldugu belli degil, uydurulmaz.
            return None
        labels = [cell for col, cell in enumerate(row) if cell and not names[col]]
        values = [f"{short[col]}: {cell}" for col, cell in enumerate(row) if cell and names[col]]
        if not values:
            return None
        parts = ([title] if title else []) + labels + values
        lines.append(" | ".join(parts))
    header_line = "Sütunlar: " + " | ".join(name.replace(_LEVEL, " / ") for name in full_names if name)
    return {
        "title": title,
        "lines": lines,
        "header": header_line,
        "width": width,
        "first_header": header_rows[0],
        "names": names,
        "full_names": full_names,
    }


def _page_text_outside(page, boxes) -> str:
    """Sayfanin tablo disindaki metni (okuma sirasiyla)."""
    import pymupdf

    blocks = page.get_text("blocks", sort=True)
    kept = []
    for x0, y0, x1, y1, text, *_ in blocks:
        rect = pymupdf.Rect(x0, y0, x1, y1)
        if any(rect.intersects(box) and (rect & box).get_area() > 0.5 * rect.get_area() for box in boxes):
            continue
        kept.append(text.rstrip())
    return "\n".join(block for block in kept if block.strip())


def pdf_text_with_tables(doc) -> str:
    """Belgenin metni: guvenle okunan tablolar satir satir, gerisi duz metin.

    Tablo bulunmayan sayfada page.get_text() aynen kullanilir (eski davranis).
    """
    import pymupdf

    pages = []
    previous = None
    for page in doc:
        try:
            tables = page.find_tables().tables
        except Exception:
            tables = []
        converted = []
        for table in tables:
            result = table_rows_text(table.extract(), previous)
            if result:
                converted.append((table, result))
                previous = result
        if not converted:
            pages.append(page.get_text())
            continue
        boxes = [pymupdf.Rect(table.bbox) for table, _ in converted]
        outside = _page_text_outside(page, boxes)
        pieces = [outside] if outside else []
        for table, result in converted:
            block = [f"{TABLE_START} {result['title']}".rstrip(), result["header"], *result["lines"], TABLE_END]
            pieces.append("\n".join(block))
        pages.append("\n".join(pieces) + "\n")
    return "".join(pages)


_BLOCK = re.compile(re.escape(TABLE_START) + r"[^\n]*\n(.*?)\n" + re.escape(TABLE_END), re.S)


def split_tables(text: str):
    """Metni tablo bloklari ve geri kalan duz metin olarak ayirir: (duz_metin, [(baslik, [satirlar])])."""
    tables = []
    for match in re.finditer(re.escape(TABLE_START) + r"[ ]?([^\n]*)\n(.*?)\n" + re.escape(TABLE_END), text, re.S):
        tables.append((match.group(1).strip(), [line for line in match.group(2).splitlines() if line.strip()]))
    plain = re.sub(re.escape(TABLE_START) + r"[^\n]*\n.*?\n" + re.escape(TABLE_END) + r"\n?", "\n", text, flags=re.S)
    return plain, tables
