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


# "05.11.2026 (Perşembe)", "4.01.2027 Pazartesi", "18.01.2027 – 01.02.2027": gunu tasiyan hucre de deger satiridir.
_DATED = re.compile(r"^\s*\d{1,2}[./]\d{1,2}[./]\d{4}(?!\d).{0,30}$")


def _clean(cell: Optional[str]) -> str:
    return " ".join(str(cell or "").split())


def _is_value(text: str) -> bool:
    return bool(_VALUE.match(text) or _DATED.match(text))


def _row_has_value(row: Sequence[str]) -> bool:
    return any(_is_value(cell) for cell in row if cell)


def _short_name(part: str) -> str:
    """Uzun sutun basliginin kisa adi: aciklama ve dipnot kismi atilir (tam hali tablonun basinda kalir)."""
    if len(part) <= 40:
        return part
    cut = re.split(r"\s\(|\s\*|\.\s", part, maxsplit=1)[0].strip()
    return cut if len(cut) >= 8 else part


def _carry_exam_day(names: Sequence[str], data: List[List[str]]) -> None:
    """Sinav programinda gun, o gunun yalniz ilk satirinda yazar (birlesik hucre); alttaki satirlara da yazilir.

    Yalniz ilk sutunu gun ya da tarih olan ve SAAT sutunu bulunan tabloda: baska takvimde bos tarih gercekten bostur.
    """
    if not names or names[0].upper() not in {"TARİH", "GÜN"} or not any(name.upper().startswith("SAAT") for name in names[1:]):
        return
    day = ""
    for row in data:
        day = row[0] or day
        if any(row[1:]):
            row[0] = day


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
    # Iki satirlik baslik ("... BÖLÜMÜ" / "... FİNAL TAKVİMİ") birlestirilir; yoksa ikincisi her sutun adina yapisir.
    while grid and grid[0][0] and sum(1 for cell in grid[0] if cell) == 1 and not _row_has_value(grid[0]):
        title = f"{title} {grid[0][0]}".strip()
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

    # Sablonda bos kalan satir ("Sıra No: 7", gerisi bos) bilgi tasimaz.
    data = [row for row in data if not (width > 2 and sum(map(bool, row)) == 1 and names[0] and row[0].isdigit())]
    if not data:
        return None

    _carry_exam_day(names, data)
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


_COURSE_CAPTION = re.compile(r".{3,60}Dersleri")


def _course_blocks(page, table, course: dict, sides) -> List[str]:
    """Ders tablosunun bloklari. Basligi tablonun disindaysa ("Fakülte Seçmeli Dersleri") ustundeki son boyle satir."""
    from pipeline.ders_tablolari import course_table_blocks

    caption = ""
    if not any(block["label"] for block in course["blocks"]):
        above = [block[4] for block in page.get_text("blocks", sort=True) if block[3] <= table.bbox[1] + 2]
        captions = [line.strip() for text in above for line in text.splitlines() if _COURSE_CAPTION.fullmatch(line.strip())]
        caption = captions[-1] if captions else ""
    return ["\n".join([f"{TABLE_START} {title}", *lines, TABLE_END])
            for title, lines in course_table_blocks(course, caption, sides)]


def pdf_text_with_tables(doc, courses: bool = False, sides: Sequence[str] = ()) -> str:
    """Belgenin metni: guvenle okunan tablolar satir satir, gerisi duz metin.

    Tablo bulunmayan sayfada page.get_text() aynen kullanilir (eski davranis).
    courses: ders tablolari pipeline/ders_tablolari.py ile okunur (yalniz bolum_cek; butun site taramasi eskisi gibi).
    sides: yan yana iki listenin adlari, or. eski ve yeni mufredat (data/bolum_kaynaklari.json "yan_yana").
    """
    import pymupdf

    from pipeline.ders_tablolari import read_course_table

    pages = []
    previous = previous_course = None
    for page in doc:
        try:
            tables = page.find_tables().tables
        except Exception:
            tables = []
        converted = []
        for table in tables:
            rows = table.extract()
            course = read_course_table(rows, previous_course) if courses else None
            if course:
                converted.append((table, _course_blocks(page, table, course, sides)))
                previous_course = course
                continue
            result = table_rows_text(rows, previous)
            if result:
                block = [f"{TABLE_START} {result['title']}".rstrip(), result["header"], *result["lines"], TABLE_END]
                converted.append((table, ["\n".join(block)]))
                previous = result
        if not converted:
            pages.append(page.get_text())
            continue
        boxes = [pymupdf.Rect(table.bbox) for table, _ in converted]
        outside = _page_text_outside(page, boxes)
        pieces = [outside] if outside else []
        for _, blocks in converted:
            pieces.extend(blocks)
        pages.append("\n".join(pieces) + "\n")
    return "".join(pages)


_BLOCK = re.compile(re.escape(TABLE_START) + r"[^\n]*\n(.*?)\n" + re.escape(TABLE_END), re.S)


HEADER_PREFIX = "Sütunlar:"


def _is_section_text(text: str) -> bool:
    """Tablonun ortasindaki bolum basligi mi? ("BAHAR YARIYILI (08 Şubat 2027 - 04 Haziran 2027)", "YAZ OKULU")"""
    # Parantez icindeki tarih araligi ("08 Şubat 2027 - 04 Haziran 2027") buyuk harf oranina katilmaz.
    letters = [ch for ch in re.sub(r"\([^)]*\)", "", text) if ch.isalpha()]
    return len(text) <= 150 and len(letters) >= 4 and sum(ch.isupper() for ch in letters) >= 0.8 * len(letters)


def regroup_table(title: str, lines: List[str]) -> List[tuple]:
    """Bir tablo blogunu bolumlerine ayirir: [(bolum basligi, [satirlar]), ...].

    Akademik takvimde tek tablo uc bolum tasir: "GÜZ YARIYILI (...)", ortada "BAHAR YARIYILI (...)" ve
    "YAZ OKULU" satirlari, her birinin altinda sutun adlari yinelenir. Okuyucu (table_rows_text) yalniz ilk
    satiri baslik saydigi icin bahar satirlari da "GÜZ YARIYILI" onekiyle yaziliyordu. Burada, kayitli
    satirlar okunurken duzeltilir (yeniden tarama gerekmez):
    - ilk sutunda tek basina duran buyuk harfli satir yeni bolumun basligidir;
    - "Başlangıç: Başlangıç | Bitiş: Bitiş" gibi yinelenen sutun adlari satiri atlanir;
    - bolum basligindan hemen sonra rakamsiz bir satir gelirse o bolumun yeni sutun adlaridir
      ("Dersin Bulunduğu Tatil Günü | Telafinin Yapılacağı Tarih");
    - tek hucreli kucuk harfli satir (aciklama, dipnot) adsiz satir olarak kalir.
    Bu kaliplarin hicbiri yoksa blok oldugu gibi doner."""
    header = lines[0] if lines and lines[0].startswith(HEADER_PREFIX) else ""
    body = lines[1:] if header else list(lines)
    full_names = [name.strip() for name in header[len(HEADER_PREFIX):].split(" | ")] if header else []
    names = [" ".join(_short_name(part) for part in name.split(" / ")) for name in full_names]
    by_length = sorted(set(names), key=len, reverse=True)

    def parse(line: str):
        parts = line.split(" | ")
        if title and parts and parts[0] == title:
            parts = parts[1:]
        fields, labels = [], []
        for part in parts:
            name = next((name for name in by_length if name and part.startswith(f"{name}: ")), None)
            if name:
                fields.append((name, part[len(name) + 2:]))
            else:
                labels.append(part)
        return fields, labels

    parsed = [parse(line) for line in body]

    def is_header_row(fields, labels) -> bool:
        # Sutun adlari satiri: en az iki adli hucre, etiket yok, rakam yok ("Başlangıç | Bitiş | Açıklama")
        return len(fields) >= 2 and not labels and not any(re.search(r"\d", value) for _, value in fields)

    def repeats_names(fields, labels) -> bool:
        # "Başlangıç: Başlangıç | ... | GÜZ YARIYILI Açıklama: Açıklama": her deger kendi sutununun adi
        return bool(fields) and not labels and all(
            name == value.strip() or name.endswith(" " + value.strip()) for name, value in fields
        )

    groups: List[tuple] = []
    current_title, current_header, current_lines = title, header, []
    rename: dict = {}
    after_section = False
    changed = False
    for index, (fields, labels) in enumerate(parsed):
        if len(fields) + len(labels) == 1:
            text = fields[0][1] if fields else labels[0]
            first_column = not fields or bool(names and fields[0][0] == names[0])
            following = next((item for item in parsed[index + 1:] if item[0] or item[1]), ([], []))
            if _is_section_text(text) and (first_column or is_header_row(*following)):
                if current_lines:
                    groups.append((current_title, current_header, current_lines))
                current_title, current_header, current_lines = text, header, []
                rename, after_section, changed = {}, True, True
                continue
        if after_section and is_header_row(fields, labels):
            # Bolumun sutun adlari: sonraki satirlarda bu adlar kullanilir
            rename = {name: value.strip() for name, value in fields}
            current_header = HEADER_PREFIX + " " + " | ".join(value.strip() for _, value in fields)
            after_section, changed = False, True
            continue
        after_section = False
        if repeats_names(fields, labels):
            changed = True  # bolum basligi olmadan yinelenen sutun adlari
            continue
        if (
            len(fields) == 1
            and not labels
            and names
            and fields[0][0] == names[0]
            and len(fields[0][1]) > 60
            and not re.search(r"\d", fields[0][1][:12])
        ):
            # Tek hucreli aciklama satiri (tablo genisligince birlesik hucre): sutun adi yanlis olur, adsiz yazilir
            parts = [fields[0][1]]
            changed = True
        else:
            parts = labels + [f"{rename.get(name, name)}: {value}" for name, value in fields]
        current_lines.append(" | ".join([current_title, *parts] if current_title else parts))
    if not changed:
        return [(title, lines)]
    if current_lines:
        groups.append((current_title, current_header, current_lines))
    return [(group_title, ([group_header] if group_header else []) + group_lines) for group_title, group_header, group_lines in groups]


def split_tables(text: str):
    """Metni tablo bloklari ve geri kalan duz metin olarak ayirir: (duz_metin, [(baslik, [satirlar])]).

    Bolumlu tablolar (akademik takvimin guz, bahar ve yaz okulu bolumleri) regroup_table ile ayri bloklara
    bolunur."""
    tables = []
    for match in re.finditer(re.escape(TABLE_START) + r"[ ]?([^\n]*)\n(.*?)\n" + re.escape(TABLE_END), text, re.S):
        title = match.group(1).strip()
        lines = [line for line in match.group(2).splitlines() if line.strip()]
        tables.extend(regroup_table(title, lines))
    plain = re.sub(re.escape(TABLE_START) + r"[^\n]*\n.*?\n" + re.escape(TABLE_END) + r"\n?", "\n", text, flags=re.S)
    return plain, tables
