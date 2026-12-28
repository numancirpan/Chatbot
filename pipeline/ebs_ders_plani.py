"""Bilgisayar Mühendisliği'nin ders planı: elle kaydedilmiş Eğitim Bilgi Sistemi sayfalarından ek kaynak.

ebs.duzce.edu.tr robots.txt ile otomatik okumaya kapalıdır; bu betik siteye hiç bağlanmaz, adres de tarayıcının
listesine eklenmez. Sayfalar tarayıcıda açılıp "Farklı kaydet" ile alınır, yılda bir kez yenilenir:

    python pipeline/ebs_ders_plani.py --turkce A-tr.html --turkce-en A-en.html --ingilizce B-tr.html
    python pipeline/merge_supplemental_sources.py
    python pipeline/smart_chunker.py

- Yalnız sayfada açık duran (varsayılan) müfredat okunur. Yıl ve program adı her satırın başında yazar: aynı
  dersin AKTS'si iki programda farklıdır (Sayısal Analiz BM229 3, CE209 4).
- İngilizce programın ders adları Türkçe sayfada da İngilizcedir. Türkçe karşılık, Türkçe programın iki dildeki
  sayfası karşılaştırılarak bulunur; bulunamayan ders olduğu gibi kalır ve ekrana yazılır.
- Yarıyılın kredi ya da AKTS toplamı sayfadaki "Toplam" ile tutmazsa hiçbir şey yazılmaz.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pipeline.ders_tablolari import course_table_blocks, read_course_table  # noqa: E402
from pipeline.pdf_tables import TABLE_END, TABLE_START  # noqa: E402

SUPPLEMENTAL = ROOT / "data" / "supplemental_sources.json"
PROGRAMS = {
    "turkce": ("Türkçe", "https://ebs.duzce.edu.tr/Bolum/OgretimProgrami/14?bot=14"),
    "ingilizce": ("İngilizce", "https://ebs.duzce.edu.tr/Bolum/OgretimProgrami/456?bot=520"),
}
_CODE = re.compile(r"[A-ZÇĞİÖŞÜ]{2,6} ?\d[0-9A-Z]*")
_DEFAULT_PLAN = re.compile(r"\[Varsayılan\][^\[]*?(20\d\d)\s*-\s*(20\d\d)")

Course = List[str]  # Kodu, Ders Adı, Zorunlu mu?, Ortalama, T+U Saat, Kredi, AKTS


class _Page(HTMLParser):
    """Sayfadaki tablolar ve tabloların dışındaki metin."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: List[List[List[str]]] = []
        self.text = ""
        self._cell = None
        self._in_table = self._skip = False

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self._skip = True
        elif tag == "table":
            self.tables.append([])
            self._in_table = True
        elif tag == "tr" and self._in_table:
            self.tables[-1].append([])
        elif tag in {"td", "th"} and self._in_table and self.tables[-1]:
            self._cell = ""

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self._skip = False
        elif tag in {"td", "th"} and self._cell is not None:
            self.tables[-1][-1].append(" ".join(self._cell.split()))
            self._cell = None
        elif tag == "table":
            self._in_table = False

    def handle_data(self, data):
        if self._skip:
            return
        if self._cell is not None:
            self._cell += data
        elif not self._in_table:
            self.text += " " + data


def read_page(html: str) -> Dict:
    """{"year": "2026-2027", "semesters": [{"columns", "courses", "electives", "group", "total"}]}"""
    page = _Page()
    page.feed(html)
    plan = _DEFAULT_PLAN.search(" ".join(page.text.split()))
    semesters = []
    for table in page.tables:
        semester = {"columns": table[0], "courses": [], "electives": [], "group": "", "total": None}
        target = semester["courses"]
        for row in table[1:]:
            if len(row) == 1:  # "BM 3. YY Üniversite Seçmelisi (SECSOS3YY) 3. Yarıyıl ↑": altındakiler seçmeli havuzu
                semester["group"] = row[0].split(" (")[0]
                target = semester["electives"]
            elif row[0].rstrip(":") in {"Toplam", "Total"}:
                semester["total"] = (int(row[1]), int(row[2]))
            else:
                target.append(row)
        semesters.append(semester)
    return {"year": f"{plan[1]}-{plan[2]}" if plan else "", "semesters": semesters}


def problems(page: Dict) -> List[str]:
    """Toplamı tutmayan yarıyıllar ve bozuk satırlar (kodu, adı ya da sayısı eksik)."""
    found = [] if page["year"] else ["varsayılan müfredatın yılı bulunamadı"]
    for number, semester in enumerate(page["semesters"], 1):
        for row in semester["courses"] + semester["electives"]:
            if len(row) != 7 or not _CODE.fullmatch(row[0]) or len(row[1].strip(". ")) < 3 or not (row[5] + row[6]).isdigit():
                found.append(f"{number}. yarıyıl, bozuk satır: {' | '.join(row)}")
                continue
        counted = tuple(sum(int(row[i]) for row in semester["courses"] if len(row) == 7 and row[i].isdigit()) for i in (5, 6))
        if counted != semester["total"]:
            found.append(f"{number}. yarıyıl: kredi ve AKTS toplamı {counted}, sayfada {semester['total']}")
    return found


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def turkish_names(turkish: Dict, english: Dict) -> Dict[str, str]:
    """{İngilizce ders adı: Türkçe adı}; aynı programın iki dildeki sayfasından, ders koduyla eşlenir."""
    names: Dict[str, str] = {}
    for left, right in zip(turkish["semesters"], english["semesters"]):
        by_code = {row[0]: row[1] for row in left["courses"] + left["electives"]}
        for row in right["courses"] + right["electives"]:
            if _name_key(row[1]) and row[0] in by_code:
                names[_name_key(row[1])] = by_code[row[0]]
    return names


def add_turkish_names(page: Dict, names: Dict[str, str]) -> List[str]:
    """Ders adının yanına Türkçesini yazar; karşılığı bulunamayanları döndürür."""
    missing = []
    for semester in page["semesters"]:
        for row in semester["courses"] + semester["electives"]:
            turkish = names.get(_name_key(row[1]))
            if turkish and turkish != row[1]:
                row[1] = f"{row[1]} / {turkish}"
            elif not turkish and f"{row[0]} {row[1]}" not in missing:
                missing.append(f"{row[0]} {row[1]}")
    return missing


def _block(title: str, columns: Sequence[str], rows: List[Course]) -> str:
    shared = {tuple(row[2:]) for row in rows}
    if len(rows) > 1 and len(shared) == 1:
        # Seçmeli havuzunda saat, kredi ve AKTS hep aynıdır. Her derste yinelenince "kredi" ve "AKTS" kelimeleri
        # aramada bu listeyi, ilgisiz kredi sorularında bile öne çıkarıyordu; değer başlıkta bir kez yazılır.
        values = ", ".join(f"{name}: {value}" for name, value in zip(columns[2:], shared.pop()))
        title, columns, rows = f"{title}, her ders için {values}", columns[:2], [row[:2] for row in rows]
    table = read_course_table([columns, *rows])
    lines = [line for _, items in course_table_blocks(table, title) for line in items]
    return "\n".join([f"{TABLE_START} {title}", *lines, TABLE_END])


def plan_text(page: Dict, program: str) -> str:
    """Yarıyıl yarıyıl ders planı ve seçmeli havuzları; her satır müfredat yılı ve programla başlar."""
    head = f"{page['year']} müfredatı, Bilgisayar Mühendisliği ({program} program)"
    other = "İngilizce" if program == "Türkçe" else "Türkçe"
    blocks = [
        f"Bilgisayar Mühendisliği ({program} program) lisans ders planı, {page['year']} müfredatı. "
        f"Düzce Üniversitesi Eğitim Bilgi Sistemi'nin Öğretim Programı sayfasından alınmıştır; {other} programın planı ayrı sayfadadır."
    ]
    semesters = page["semesters"]
    for number, semester in enumerate(semesters, 1):
        credit, ects = semester["total"]
        title = f"{head}, {number}. YARIYIL DERS PLANI (yarıyıl toplamı {credit} kredi, {ects} AKTS)"
        blocks.append(_block(title, semester["columns"], semester["courses"]))
    # Güz ve bahar havuzları neredeyse aynıdır; ortak dersler bir kez yazılır, aynı olmayanlar yarıyılıyla ayrılır.
    for number in range(1, len(semesters), 2):
        pair = {number: semesters[number - 1], number + 1: semesters[number]}
        pools = {n: s["electives"] for n, s in pair.items() if s["electives"]}
        if not pools:
            continue
        kind = " ".join(re.sub(r"\d+\. (YY|SM)", "", next(s["group"] for s in pair.values() if s["electives"])).split())
        # Seçmelilerin hepsinde "Zorunlu mu: Hayır, Ortalama: Evet" yazar; başlık seçmeli olduğunu söylüyor.
        columns = [name for i, name in enumerate(semesters[number - 1]["columns"]) if i not in {2, 3}]
        slim = {n: [row[:2] + row[4:] for row in rows] for n, rows in pools.items()}
        common = [row for row in slim[min(slim)] if len(slim) == 2 and all(row in rows for rows in slim.values())]
        if common:
            blocks.append(_block(f"{head}, {number}. ve {number + 1}. YARIYIL SEÇMELİ DERSLERİ ({kind})", columns, common))
        for n, rows in slim.items():
            if only := [row for row in rows if row not in common]:
                note = ", iki yarıyılda aynı olmayanlar" if common else ""
                blocks.append(_block(f"{head}, {n}. YARIYIL SEÇMELİ DERSLERİ ({kind}){note}", columns, only))
    return "\n".join(blocks)


def supplemental_record(page: Dict, program: str, url: str) -> Dict:
    title = f"Bilgisayar Mühendisliği ({program} Program) - Lisans Ders Planı, {page['year']} Müfredatı"
    return {"url": url, "kategori": "fakulte_bolum", "icerik_tipi": "html", "source_title": title, "baslik": title,
            "icerik": plan_text(page, program)}


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--turkce", required=True, type=Path, help="Türkçe programın Türkçe görünümü")
    parser.add_argument("--turkce-en", required=True, type=Path, help="Türkçe programın İngilizce görünümü (yalnız ders adları için)")
    parser.add_argument("--ingilizce", required=True, type=Path, help="İngilizce programın Türkçe görünümü")
    args = parser.parse_args(argv)
    turkish, names_page, english = (read_page(path.read_text(encoding="utf-8")) for path in (args.turkce, args.turkce_en, args.ingilizce))
    pages: List[Tuple[str, Dict]] = [("turkce", turkish), ("ingilizce", english)]
    found = [f"{name}: {problem}" for name, page in pages for problem in problems(page)]
    if found:
        print("Yazılmadı, sayfa ile tutmayan yerler:", *found, sep="\n- ")
        return 1
    missing = add_turkish_names(english, turkish_names(turkish, names_page))
    print("Türkçe karşılığı bulunamayan dersler:", *missing, sep="\n- ")
    records = json.loads(SUPPLEMENTAL.read_text(encoding="utf-8"))
    for name, page in pages:
        program, url = PROGRAMS[name]
        record = supplemental_record(page, program, url)
        same = [i for i, old in enumerate(records) if old["url"] == url]
        if same:
            records[same[0]] = record
        else:
            records.append(record)
        for number, semester in enumerate(page["semesters"], 1):
            print(f"{program} {number}. yarıyıl: {len(semester['courses'])} satır, seçmeli havuzu {len(semester['electives'])}, kredi/AKTS {semester['total']}")
    SUPPLEMENTAL.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
