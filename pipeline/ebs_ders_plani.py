"""Bölümlerin ders planı: elle kaydedilmiş Eğitim Bilgi Sistemi sayfalarından ek kaynak.

ebs.duzce.edu.tr robots.txt ile otomatik okumaya kapalıdır; bu betik siteye hiç bağlanmaz, adres de tarayıcının
listesine eklenmez. Sayfalar tarayıcıda açılıp "Farklı kaydet" ile alınır, yılda bir kez yenilenir:

    python pipeline/ebs_ders_plani.py --turkce A-tr.html --turkce-en A-en.html --ingilizce B-tr.html
    python pipeline/ebs_ders_plani.py --bolum cevre_muhendisligi=cevre.html --bolum insaat_muhendisligi=insaat.html
    python pipeline/merge_supplemental_sources.py
    python pipeline/smart_chunker.py

- İlk komut Bilgisayar'ın iki programı içindir. --bolum, planı başka yerde olmayan tek programlı bölümler içindir;
  sayfada o bölümün adı yazmıyorsa hiçbir şey yazılmaz (dosyalar karışmasın).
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
from pipeline.bolum_cek import LABELS, add_labels, load_departments  # noqa: E402
from pipeline.ders_tablolari import course_table_blocks, read_course_table  # noqa: E402
from pipeline.pdf_tables import TABLE_END, TABLE_START  # noqa: E402

SUPPLEMENTAL = ROOT / "data" / "supplemental_sources.json"
PROGRAMS = {
    "turkce": ("Türkçe", "https://ebs.duzce.edu.tr/Bolum/OgretimProgrami/14?bot=14"),
    "ingilizce": ("İngilizce", "https://ebs.duzce.edu.tr/Bolum/OgretimProgrami/456?bot=520"),
}
# Planı yalnız Eğitim Bilgi Sistemi'nde olan bölümler; adresler bölümlerin kendi sitesindeki bağlantılardır.
DEPARTMENTS = {
    "elektrik_elektronik_muhendisligi": "https://ebs.duzce.edu.tr/tr-TR/Bolum/OgretimProgrami/15?bot=16",
    "insaat_muhendisligi": "https://ebs.duzce.edu.tr/tr-TR/Bolum/OgretimProgrami/120?bot=383",
    "cevre_muhendisligi": "https://ebs.duzce.edu.tr/tr-TR/Bolum/OgretimProgrami/18?bot=20",
}
_CODE = re.compile(r"[A-ZÇĞİÖŞÜ]{2,6} ?\d[0-9A-Z]*")
_DEFAULT_PLAN = re.compile(r"\[Varsayılan\]([^\[]*?)(20\d\d)\s*-\s*(20\d\d)")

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
    """{"year": "2026-2027", "semesters": [{"columns", "courses", "electives", "group", "pools", "total"}]}

    electives bütün seçmeliler, pools aynı satırların grup grup hali: [(grup adı, satırlar)]."""
    page = _Page()
    page.feed(html)
    plan = _DEFAULT_PLAN.search(" ".join(page.text.split()))
    semesters = []
    for table in page.tables:
        semester = {"columns": table[0], "courses": [], "electives": [], "group": "", "pools": [], "total": None}
        target = semester["courses"]
        for row in table[1:]:
            if len(row) == 1:  # "BM 3. YY Üniversite Seçmelisi (SECSOS3YY) 3. Yarıyıl ↑": altındakiler seçmeli havuzu
                semester["group"] = re.split(r" \(| \d+\. Yarıyıl", row[0])[0]
                semester["pools"].append((semester["group"], []))
                target = semester["electives"]
            elif row[0].rstrip(":") in {"Toplam", "Total"}:
                semester["total"] = (int(row[1]), int(row[2]))
            else:
                target.append(row)
                if semester["pools"]:
                    semester["pools"][-1][1].append(row)
        semesters.append(semester)
    return {"year": f"{plan[2]}-{plan[3]}" if plan else "", "name": plan[1].strip(" ,") if plan else "", "semesters": semesters}


def problems(page: Dict) -> List[str]:
    """Toplamı tutmayan yarıyıllar ve bozuk satırlar (kodu, adı ya da sayısı eksik)."""
    found = [] if page["year"] else ["varsayılan müfredatın yılı bulunamadı"]
    for number, semester in enumerate(page["semesters"], 1):
        groups = {name for name, _ in semester["pools"]}
        for row in semester["courses"] + semester["electives"]:
            # Seçmeli grubun satırında ders kodu olmayabilir ("SecÜni", "INS5.YY (3-1)"); o adla bir grup varsa geçerlidir.
            code_ok = len(row) == 7 and (_CODE.fullmatch(row[0]) or (row[2] == "Hayır" and row[1] in groups))
            if not code_ok or len(row[1].strip(". ")) < 3 or not (row[5] + row[6]).isdigit():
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


def _pool_blocks(head: str, semesters: List[Dict]) -> List[str]:
    """Bir yarıyılda birden çok seçmeli grup varsa her grup kendi adıyla yazılır; aynı listeyi taşıyan gruplar bir kez."""
    pools: Dict[Tuple, Dict[int, List[str]]] = {}
    for number, semester in enumerate(semesters, 1):
        for name, rows in semester["pools"]:
            # "Zorunlu mu" hep "Hayır"dır. "Ortalama" da hep "Evet" ise yazılmaz, değilse kalır.
            drop = {2} | ({3} if all(row[3] == "Evet" for row in rows) else set())
            slim = tuple(tuple(v for i, v in enumerate(row) if i not in drop) for row in [semester["columns"], *rows])
            names = pools.setdefault(slim, {}).setdefault(number, [])
            if name not in names:
                names.append(name)
    blocks = []
    for (columns, *rows), where in pools.items():
        title = "; ".join(f"{number}. YARIYIL {', '.join(names)}" for number, names in where.items())
        blocks.append(_block(f"{head}, SEÇMELİ GRUBUN DERSLERİ: {title}", columns, [list(row) for row in rows]))
    return blocks


def plan_text(page: Dict, program: str = "", department: str = "Bilgisayar Mühendisliği") -> str:
    """Yarıyıl yarıyıl ders planı ve seçmeli havuzları; her satır müfredat yılı ve programla başlar."""
    owner = f"{department} ({program} program)" if program else department
    head = f"{page['year']} müfredatı, {owner}"
    other = "İngilizce" if program == "Türkçe" else "Türkçe"
    blocks = [
        f"{owner} lisans ders planı, {page['year']} müfredatı. "
        "Düzce Üniversitesi Eğitim Bilgi Sistemi'nin Öğretim Programı sayfasından alınmıştır"
        + (f"; {other} programın planı ayrı sayfadadır." if program else ".")
    ]
    semesters = page["semesters"]
    several = any(len(semester["pools"]) > 1 for semester in semesters)
    for number, semester in enumerate(semesters, 1):
        credit, ects = semester["total"]
        title = f"{head}, {number}. YARIYIL DERS PLANI (yarıyıl toplamı {credit} kredi, {ects} AKTS)"
        blocks.append(_block(title, semester["columns"], semester["courses"]))
    if several:
        return "\n".join(blocks + _pool_blocks(head, semesters))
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


def supplemental_record(page: Dict, program: str, url: str, department: str = "Bilgisayar Mühendisliği") -> Dict:
    owner = f"{department} ({program} Program)" if program else department
    title = f"{owner} - Lisans Ders Planı, {page['year']} Müfredatı"
    return {"url": url, "kategori": "fakulte_bolum", "icerik_tipi": "html", "source_title": title, "baslik": title,
            "icerik": plan_text(page, program, department)}


def _save(new: List[Dict]) -> None:
    records = json.loads(SUPPLEMENTAL.read_text(encoding="utf-8"))
    for record in new:
        same = [i for i, old in enumerate(records) if old["url"] == record["url"]]
        if same:
            records[same[0]] = record
        else:
            records.append(record)
    SUPPLEMENTAL.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _report(name: str, page: Dict) -> None:
    for number, semester in enumerate(page["semesters"], 1):
        print(f"{name} {number}. yarıyıl: {len(semester['courses'])} satır, seçmeli havuzu {len(semester['electives'])}, kredi/AKTS {semester['total']}")


def add_departments(items: Sequence[str]) -> int:
    """["cevre_muhendisligi=cevre.html", ...]: hepsi doğruysa planlar ve etiketleri yazılır, biri yanlışsa hiçbiri."""
    pages, found = [], []
    for item in items:
        unit, _, path = item.partition("=")
        if unit not in DEPARTMENTS or not path:
            found.append(f"{item}: beklenen biçim bölüm=dosya; bölümler: {', '.join(DEPARTMENTS)}")
            continue
        page, name = read_page(Path(path).read_text(encoding="utf-8")), load_departments()[unit]["ad"]
        if _name_key(name) not in _name_key(page["name"]):
            found.append(f"{path}: sayfa {name} için değil ({page['name'] or 'program adı yok'})")
        found += [f"{unit}: {problem}" for problem in problems(page)]
        pages.append((unit, name, page))
    if found:
        print("Yazılmadı, sayfa ile tutmayan yerler:", *found, sep="\n- ")
        return 1
    new = [supplemental_record(page, "", DEPARTMENTS[unit], name) for unit, name, page in pages]
    _save(new)
    for (unit, name, page), record in zip(pages, new):
        reason = "bölümün Eğitim Bilgi Sistemi sayfası, tarayıcıdan elle kaydedildi (pipeline/ebs_ders_plani.py)"
        add_labels([{"adres": record["url"], "baslik": record["baslik"], "konu": "ders_kaydi"}], unit, LABELS, reason=reason)
        _report(name, page)
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--turkce", type=Path, help="Türkçe programın Türkçe görünümü")
    parser.add_argument("--turkce-en", type=Path, help="Türkçe programın İngilizce görünümü (yalnız ders adları için)")
    parser.add_argument("--ingilizce", type=Path, help="İngilizce programın Türkçe görünümü")
    parser.add_argument("--bolum", action="append", metavar="BÖLÜM=DOSYA", help="tek programlı bölümün sayfası (yinelenebilir)")
    args = parser.parse_args(argv)
    if args.bolum:
        return add_departments(args.bolum)
    if not (args.turkce and args.turkce_en and args.ingilizce):
        parser.error("Bilgisayar için üç dosya da gerekli; öteki bölümler için --bolum")
    turkish, names_page, english = (read_page(path.read_text(encoding="utf-8")) for path in (args.turkce, args.turkce_en, args.ingilizce))
    pages: List[Tuple[str, Dict]] = [("turkce", turkish), ("ingilizce", english)]
    found = [f"{name}: {problem}" for name, page in pages for problem in problems(page)]
    if found:
        print("Yazılmadı, sayfa ile tutmayan yerler:", *found, sep="\n- ")
        return 1
    missing = add_turkish_names(english, turkish_names(turkish, names_page))
    print("Türkçe karşılığı bulunamayan dersler:", *missing, sep="\n- ")
    _save([supplemental_record(page, *PROGRAMS[name]) for name, page in pages])
    for name, page in pages:
        _report(PROGRAMS[name][0], page)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
