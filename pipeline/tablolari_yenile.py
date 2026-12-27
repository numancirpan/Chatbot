"""Takvim ve harc PDF'lerini tablo okuyucuyla (pipeline/pdf_tables.py) yeniden ceker, config.json'da olup
veride olmayan kaynaklari ekler, veriyi yeniden uretir.

Butun siteyi taramadan, yalniz bu belgeler icin. Universitenin belge sunucusu GitHub'dan ve bulut
ortamindan erisilemedigi icin kendi bilgisayarinda calistirilir. Proje klasorunde, sanal ortam acikken:

    python pipeline/tablolari_yenile.py            # cek, parcala, satirlari yazdir
    python pipeline/tablolari_yenile.py --push     # ayrica veri/tablo-satirlari dalini acip GitHub'a gonder

Secilen belgeler: data/knowledge_base.json'daki PDF kayitlarindan basliginda ya da metninin basinda
"akademik takvim", "harç ücret", "katkı payı" ya da "öğrenim ücret" gecenler. Her biri yeniden indirilir; tablolari guvenle okunursa
metni satir satir olur, okunamazsa eski metni aynen kalir. config.json'daki baslangic adreslerinden
veride hic olmayanlar (yeni eklenen kaynaklar) da cekilip eklenir. Sonra smart_chunker ve noise_audit calisir.
Ekrana her belgeden okunan tablo satirlari yazilir: birkacini PDF ile karsilastir.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.text import normalize_text  # noqa: E402
from pipeline.pdf_tables import TABLE_START, split_tables  # noqa: E402

KB = ROOT / "data" / "knowledge_base.json"
MARKERS = ("akademik takvim", "harc ucret", "katki payi", "ogrenim ucret")
BRANCH = "veri/tablo-satirlari"


def is_table_document(record: dict) -> bool:
    if record.get("icerik_tipi") != "pdf":
        return False
    head = normalize_text(f"{record.get('baslik', '')} {str(record.get('icerik', ''))[:400]}")
    return any(marker in head for marker in MARKERS)


def refetch(records: list) -> list:
    import pymupdf

    from pipeline.crawler import AdvancedUniversityCrawler
    from pipeline.pdf_tables import pdf_text_with_tables

    crawler = AdvancedUniversityCrawler()
    changed = []
    for record in records:
        url = record["url"]
        try:
            response = crawler._get(url, timeout=30)
            response.raise_for_status()
            if response.content[:4] != b"%PDF":
                print(f"  PDF degil, atlandi: {url}")
                continue
            text = pdf_text_with_tables(pymupdf.open(stream=response.content, filetype="pdf"))
        except Exception as error:  # ag hatasi: eski metin kalir
            print(f"  ALINAMADI ({type(error).__name__}): {url}")
            continue
        if TABLE_START not in text:
            print(f"  tablo okunamadi, eski metin kaldi: {record.get('baslik') or url}")
            continue
        record["icerik"] = text
        record["cekim_tarihi"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        changed.append(record)
    return changed


def missing_sources(records: list) -> list:
    """config.json'daki baslangic adreslerinden veride olmayanlari cekip yeni kayit olarak dondurur."""
    from core.doc_urls import current_document_url
    from pipeline.crawler import AdvancedUniversityCrawler

    known = {current_document_url(record.get("url", "")).rstrip("/").lower() for record in records}
    crawler = AdvancedUniversityCrawler()
    added = []
    for category, urls in crawler.config.items():
        for url in urls:
            if current_document_url(url).rstrip("/").lower() in known:
                continue
            record = crawler.process_url(url, category)
            if record:
                added.append(record)
                print(f"  eklendi: {record.get('baslik') or url}")
            else:
                print(f"  ALINAMADI: {url}")
    return added


# Gozle kontrol icin her tabloda ilk satirlardan baska bunlari iceren satirlar da yazilir
# (Bilgisayar Muhendisligi'nin harc/kontenjan satiri, ders kaydi ve derslerin baslamasi).
CHECK_WORDS = ("bilgisayar muh", "ders kayit", "derslerin basla", "derslerin bitis", "derslerin sona")


def check_rows(rows: list, limit: int = 6) -> list:
    """Ilk 8 satirdan sonra gelen ve CHECK_WORDS'ten birini iceren satirlar."""
    picked = [row for row in rows[8:] if any(word in normalize_text(row) for word in CHECK_WORDS)]
    return picked[:limit]


def branch_name() -> str:
    """Her calismada yeni dal: ayni ad yerelde ya da GitHub'da varsa komut yarida kalmasin."""
    return f"{BRANCH}-{datetime.now():%Y%m%d-%H%M}"


def preflight() -> str:
    """Calismadan once: main'de ve degisiklik yokken baslanir; yoksa ne yapilacagi yazilir."""
    current = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if current != "main":
        return f"Su an '{current}' dalindasin. Once: git checkout main ; git pull"
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout
    if dirty.strip():
        return "Kayitli olmayan degisiklik var (git status). Once onlari geri al: git checkout -- data/"
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--push", action="store_true", help=f"{BRANCH} dalini acip GitHub'a gonder")
    args = parser.parse_args()
    if args.push:
        problem = preflight()
        if problem:
            print(problem)
            return 2

    records = json.loads(KB.read_text(encoding="utf-8"))
    targets = [record for record in records if is_table_document(record)]
    print(f"{len(targets)} takvim/harc PDF'i yeniden cekiliyor...")
    changed = refetch(targets)
    print(f"{len(changed)} belgenin tablolari satir satir okundu.")
    print("config.json'da olup veride olmayan kaynaklar cekiliyor...")
    added = missing_sources(records)
    records.extend(added)
    if not changed and not added:
        print("Degisen belge yok; veri aynen kaldi.")
        return 1
    KB.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for script in (["pipeline/smart_chunker.py"], ["pipeline/noise_audit.py", "--apply"]):
        subprocess.run([sys.executable, *script], cwd=ROOT, check=True)

    for record in changed + [record for record in added if TABLE_START in record.get("icerik", "")]:
        _, tables = split_tables(record["icerik"])
        rows = [line for _, lines in tables for line in lines if not line.startswith("Sütunlar:")]
        print(f"\n== {record.get('baslik') or record['url']}  ({len(rows)} satir)")
        for line in rows[:8]:
            print(f"  {line[:220]}")
        if len(rows) > 8:
            print(f"  ... ve {len(rows) - 8} satir daha")
        for line in check_rows(rows):
            print(f"  [kontrol] {line[:220]}")

    chunks = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    print(f"\nToplam parca: {len(chunks)} (tablo satiri parcasi: {sum(1 for c in chunks if c.get('chunk_tipi') == 'tablo')})")

    if args.push:
        branch = branch_name()
        commands = [
            ["git", "checkout", "-b", branch],
            ["git", "add", "data/knowledge_base.json", "data/chunks.json"],
            ["git", "commit", "-m", "Veri: takvim ve harç tabloları satır satır, yeni kaynaklar"],
            ["git", "push", "-u", "origin", branch],
        ]
        for command in commands:
            subprocess.run(command, cwd=ROOT, check=True)
        print(f"\n{branch} dali gonderildi. GitHub'da bu daldan main'e PR ac.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
