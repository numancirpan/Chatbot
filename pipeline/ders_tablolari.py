"""Ders tablolari (ders plani, cift anadal ders listesi): "Kodu | Ders Adı | ... | AKTS" baslikli tablolar.

Bu tablolarda iki liste ayni satirda yan yana durur: solda eski mufredat, sagda yenisi; ya da solda 1. yariyil,
sagda 2. yariyil. Satir oldugu gibi okununca iki listenin AKTS'si ayni satira duser ve hangisinin hangi
mufredata ait oldugu anlasilmaz. Burada her liste ayri yazilir, basinda hangi liste oldugu durur:

    2024-2025 ve sonrası müfredat, 1. YARIYIL DERS PLANI: MAT 111 MATEMATİK- I (T+U Saat: 5 + 1, AKTS: 6); ...

Iki bolumun esdeger derslerini gosteren tablo (cift anadal) ise bolunmez: satirin iki yani birbirinin karsiligidir.

    ... KABUL EDİLEN DERSLER: BİYOMEDİKAL MÜHENDİSLİĞİ BMM106 Lineer Cebir (AKTS: 3) = MAKİNE MÜHENDİSLİĞİ MM108 ...
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from core.text import normalize_text

MAX_LINE = 900  # parca siniri 1200; baslik her satirda yinelenir
_HUGE = 300  # PyMuPDF butun sayfayi tek birlesik hucre sayabiliyor; o hucrenin metni zaten obur hucrelerde
_SEMESTER = re.compile(r"(?:\d|\b[IVX]+)\s*\.\s*YARIYIL", re.I)  # "1. YARIYIL" ya da "I. Yarıyıl"
# Baska bolumlerin sutun adlari; yalniz AKTS sutunu olan tabloda cevrilir (sinav programinda da "Ders Kodu" var).
_SAME_NAMES = {"dersin kodu": "Kodu", "ders kodu": "Kodu", "dersin adi": "Ders Adı"}
_NO_CHANGE = re.compile(r"(değişiklik (yok|yapılmamıştır)|eski müfredat dile aynı)\.?", re.I)
_NOTE = "Açıklama"

Row = List[str]


def _is_names(row: Row) -> bool:
    """Sutun adlari satiri: "Kodu" ve "Ders Adı"/"Dersin Adı" var, rakam yok."""
    cells = [cell for cell in row if cell]
    return "Kodu" in cells and any(cell in {"Ders Adı", "Dersin Adı"} for cell in cells) and not any(
        re.search(r"\d", cell) for cell in cells)


def _usual_names(row: Row) -> Row:
    """"Dersin Kodu | DERSİN ADI | ... | AKTS" -> "Kodu | Ders Adı | ... | AKTS"."""
    keys = [_SAME_NAMES.get(normalize_text(cell).strip()) for cell in row]
    if "AKTS" not in row or not {"Kodu", "Ders Adı"} <= set(keys):
        return row
    return [key or cell for key, cell in zip(keys, row)]


def _blocks(names: Row, labels: List[Tuple[int, str]]) -> List[Dict]:
    """Yan yana listeler: [{"columns": {sutun: ad}, "label": ust baslik}]."""
    # "Ders Adı | Kodu | ..." (Resim, Heykel, Müzik kataloglari): ad koddan once geliyorsa liste addan baslar.
    kinds = [(col, "ad" if name in {"Ders Adı", "Dersin Adı"} else "kod") for col, name in enumerate(names)
             if name in {"Kodu", "Ders Adı", "Dersin Adı"}]
    first = kinds[0][1]
    starts = [col for col, kind in kinds if kind == first]
    columns = {col: name for col, name in enumerate(names) if name}
    if labels and labels[0][0] < starts[0] and len(labels) == len(starts) + 1:
        # Soldaki listenin sutun adlari bos birakilmis: sagdakinin duzeni gecerlidir.
        shift = starts[0] - labels[0][0]
        columns.update({col - shift: name for col, name in list(columns.items()) if starts[0] <= col < starts[0] + shift})
        starts.insert(0, labels[0][0])
    blocks = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(names)
        own = [text for col, text in labels if start <= col < end] or [text for _, text in labels[:1] if len(labels) == 1]
        blocks.append({"columns": {col: name for col, name in columns.items() if start <= col < end},
                       "label": own[0] if own else ""})
    return blocks


def _entry(cells: Dict[str, str]) -> Dict[str, str]:
    """{"head": "MM106 İstatistik", "values": "T: 3, AKTS: 3", "note": aciklama}"""
    head = " ".join(cells.get(name, "") for name in ("Kodu", "Ders Adı", "Dersin Adı")).strip()
    values = ", ".join(f"{name.rstrip('?')}: {value}" for name, value in cells.items()
                       if value and name not in {"Kodu", "Ders Adı", "Dersin Adı", _NOTE})
    note = cells.get(_NOTE, "")
    return {"head": " ".join(head.split()), "values": values, "note": "" if _NO_CHANGE.fullmatch(note) else note}


def _entry_text(entry: Dict[str, str], note: Optional[str] = None) -> str:
    details = "; ".join(part for part in (entry["values"], entry["note"] if note is None else note) if part)
    return f"{entry['head']} ({details})" if details else entry["head"]


def read_course_table(rows: Sequence[Sequence[Optional[str]]], previous: Optional[Dict] = None) -> Optional[Dict]:
    """Tabloyu listelere ayirir; ders tablosu degilse None.

    previous: onceki sayfadaki tablo. Sutun adi yinelenmeyen devam tablosunda onun adlari kullanilir.
    Donus: {"sections": [{"label", "side", "entries"}], "pairs": bool, "blocks", ...}
    """
    grid = [[" ".join(str(cell or "").split()) for cell in row] for row in rows]
    grid = [["" if len(cell) > _HUGE else cell for cell in row] for row in grid]
    grid = [row for row in grid if any(row)]
    if not grid:
        return None
    width = max(len(row) for row in grid)
    grid = [_usual_names(row + [""] * (width - len(row))) for row in grid]
    blocks: List[Dict] = []
    if not any(_is_names(row) for row in grid):
        if not previous or not re.search(r"\d", grid[0][0]):
            return None
        used = [col for col in range(width) if any(row[col] for row in grid)]
        names = [(index, name) for index, block in enumerate(previous["blocks"]) for name in block["columns"].values()]
        if len(used) != len(names):
            return None  # hangi sayinin hangi sutuna ait oldugu belli degil
        blocks = [{"columns": {}, "label": block["label"]} for block in previous["blocks"]]
        for col, (index, name) in zip(used, names):
            blocks[index]["columns"][col] = name

    sections: List[Dict] = []

    def open_sections() -> List[Dict]:
        opened = [{"label": block["label"], "side": side, "entries": []} for side, block in enumerate(blocks)]
        sections.extend(opened)
        return opened

    current = open_sections() if blocks else []
    carried: Dict[int, str] = {}
    for index, row in enumerate(grid):
        if _is_names(row):
            above = grid[index - 1] if index else []
            labels = [(col, text) for col, text in enumerate(above) if text] if _is_label_row(above) else []
            blocks = _blocks(row, labels)
            current = open_sections()
            continue
        if index + 1 < len(grid) and _is_names(grid[index + 1]) and _is_label_row(row):
            continue  # ust baslik, bir sonraki adimda okunur
        for side, block in enumerate(blocks):
            cells = {name: row[col] for col, name in block["columns"].items() if col < width}
            filled = [name for name, value in cells.items() if value]
            if not filled or all(cells[name] == name for name in filled):
                continue  # bos ya da yinelenen sutun adlari
            entries = current[side]["entries"]
            if len(filled) == 1 and filled[0] == _NOTE:
                # Cok satirli aciklama hucresi: buyuk harfle baslayan parca alttaki dersin, obur parca usttekinin.
                if cells[_NOTE][:1].isupper() or not entries:
                    carried[side] = cells[_NOTE]
                else:
                    entries[-1]["note"] = f"{entries[-1]['note']} {cells[_NOTE]}".strip()
            elif len(filled) == 1 and cells[filled[0]] == "VEYA":
                # "VEYA"dan sonrasi ayni yariyilin ikinci secenegidir; ikisi toplanmasin diye ayri liste olur.
                label = block["label"]
                current[side]["label"] = f"{label} (1. seçenek)"
                current[side] = {"label": f"{label} (2. seçenek, belgede VEYA ile ayrılmış)", "side": side, "entries": []}
                sections.append(current[side])
            else:
                entry = _entry(cells)
                entry["note"] = f"{carried.pop(side, '')} {entry['note']}".strip()
                entries.append(entry)
    if not any(section["entries"] for section in sections):
        return None
    labels = [block["label"] for block in blocks]
    pairs = len(blocks) == 2 and all(labels) and labels[0] != labels[1] and not any(_SEMESTER.search(x) for x in labels)
    return {"sections": sections, "pairs": pairs, "blocks": blocks}


def _is_label_row(row: Row) -> bool:
    """Listelerin ustundeki baslik satiri: en cok uc dolu hucre ve ders kodu yok."""
    cells = [cell for cell in row if cell]
    return 1 <= len(cells) <= 3 and not any(re.match(r"[A-ZÇĞİÖŞÜ]{2,6}\s?\d{3}", cell) for cell in cells)


def _pack(title: str, items: List[str], separator: str = "; ") -> List[str]:
    lines, buffer = [], []
    for item in items:
        if buffer and len(title) + sum(len(x) + 3 for x in buffer) + len(item) > MAX_LINE:
            lines.append(f"{title}: " + separator.join(buffer))
            buffer = []
        buffer.append(item)
    return lines + ([f"{title}: " + separator.join(buffer)] if buffer else [])


def course_table_blocks(table: Dict, caption: str = "", sides: Sequence[str] = ()) -> List[Tuple[str, List[str]]]:
    """[(baslik, [satirlar])]; her satir basligiyla baslar, parca nerede bolunurse bolunsun anlami kalir."""
    def title_of(*parts: str) -> str:
        return ", ".join(part for part in parts if part) or "Ders listesi"

    sections = [section for section in table["sections"] if section["entries"]]
    if table["pairs"]:
        left, right = (block["label"] for block in table["blocks"])
        pairs = zip(*(section["entries"] for section in table["sections"][:2]))
        items = [f"{left} {_entry_text(a)} = {right} {_entry_text(b)}" for a, b in pairs]
        title = title_of(caption)
        return [(title, _pack(title, items))]
    if len(sides) == 2 and len(sections) == 2 and [s["side"] for s in sections] == [0, 1]:
        old, new = (section["entries"] for section in sections)
        if [(e["head"], e["values"]) for e in old] == [(e["head"], e["values"]) for e in new]:
            title = title_of(f"{sides[0]} ile {sides[1]} (ikisinde de aynı)", caption, sections[0]["label"])
            items = []
            for a, b in zip(old, new):
                notes = [f"{side}: {entry['note']}" for side, entry in zip(sides, (a, b)) if entry["note"]]
                items.append(_entry_text(a, "; ".join(notes)))
            return [(title, _pack(title, items))]
    if caption and not sides and all(_SEMESTER.search(section["label"]) for section in sections):
        # Cift anadal listesi: yariyil basina bir iki ders var, uzun baslik her biri icin yinelenmesin.
        semesters = [f"{s['label']}: " + "; ".join(_entry_text(entry) for entry in s["entries"]) for s in sections]
        return [(caption, _pack(caption, semesters, " | "))]
    result = []
    for section in sections:
        side = sides[section["side"]] if len(sides) == len(table["blocks"]) and len(sides) > 1 else ""
        title = title_of(side, caption, section["label"])
        result.append((title, _pack(title, [_entry_text(entry) for entry in section["entries"]])))
    return result


def docx_rows(table) -> List[Row]:
    """python-docx tablosunun hucreleri; birlesik hucrenin yazisi yalniz ilk sutununda kalir.

    Ayirim hucrenin kendisiyle yapilir, yazisiyla degil: "K: 6 | AKTS: 6" ayni yaziyi tasiyan iki ayri hucredir."""
    rows = []
    for row in table.rows:
        cells, last = [], None
        for cell in row.cells:
            cells.append("" if cell._tc is last else " ".join(cell.text.split()))
            last = cell._tc
        rows.append(cells)
    return rows
