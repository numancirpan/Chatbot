"""Tek bir bolumun belgelerini ceker, etiketler ve veriyi yeniden uretir (data/bolum_kaynaklari.json).

Butun siteyi taramaz ve sayfalardaki baglantilari izlemez: yalniz listedeki adresler alinir, oteki
bolumlerin kayitlari degismez. Universitenin belge sunucusu GitHub'dan ve bulut ortamindan
erisilemedigi icin kendi bilgisayarinda calistirilir. Proje klasorunde, sanal ortam acikken:

    python pipeline/bolum_cek.py makine_muhendisligi            # cek, etiketle, parcala
    python pipeline/bolum_cek.py makine_muhendisligi --push     # ayrica yeni bir dal acip GitHub'a gonder

- Baslik ve konu listeden gelir: sitede "STAJ" yazan sayfa "Makine Mühendisliği - Staj" olur; model ve
  ogrenci kaynagin hangi bolume ait oldugunu basliktan gorur.
- Etiketler (data/belge_etiketleri.json) veriyle AYNI anda eklenir. Etiketsiz belge saklanmadigi icin
  (core/intents.py hidden_for_scope) sonraya birakilsa baska bolumun ogrencisine de gosterilirdi.
- Alinamayan ya da metni okunamayan dosyalar adi ve adresiyle ekrana ve
  data/reports/bolum_<bolum>.md dosyasina yazilir; elle indirilip bakilabilir.
- Kaynaklarin yarisindan azi alinirsa hicbir dosya degismeden durur (ag ya da site sorunu).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.etiketler import document_key, label_key, read_labels_file  # noqa: E402
from pipeline.tablolari_yenile import preflight  # noqa: E402

KB = ROOT / "data" / "knowledge_base.json"
CHUNKS = ROOT / "data" / "chunks.json"
LABELS = ROOT / "data" / "belge_etiketleri.json"
SOURCES = ROOT / "data" / "bolum_kaynaklari.json"
REPORTS = ROOT / "data" / "reports"
# Bundan kisa metin suphelidir: taranmis resim, bos form ya da yalniz menu.
MIN_TEXT = 200
MIN_FETCHED_RATIO = 0.5
CATEGORY = "fakulte_bolum"

Problem = Tuple[Dict, str]


def load_departments() -> Dict[str, Dict]:
    return json.loads(SOURCES.read_text(encoding="utf-8"))["bolumler"]


def make_crawler():
    from pipeline.crawler import AdvancedUniversityCrawler

    return AdvancedUniversityCrawler()


def fetch(sources: List[Dict], crawler) -> Tuple[List[Dict], List[Problem]]:
    """Listedeki adresleri ceker. Donus: (kayitlar, sorunlular); az metinli kayit iki listede de yer alir."""
    crawler.full_tables = True
    records, problems = [], []
    for source in sources:
        url = source["adres"]
        crawler.side_names = tuple(source.get("yan_yana", ()))
        record = crawler.process_url(url, CATEGORY)
        if not record:
            problems.append((source, crawler.fetch_errors.get(url) or "alinamadi"))
            continue
        record["baslik"] = source["baslik"]
        records.append(record)
        length = len(record["icerik"].strip())
        if length < MIN_TEXT:
            problems.append((source, f"az metin: {length} karakter, taranmis resim ya da bos form olabilir"))
    return records, problems


def merge_records(existing: List[Dict], fetched: List[Dict]) -> List[Dict]:
    """Yeni kayitlar sona eklenir; ayni belgenin eski kaydi cikar, obur kayitlara dokunulmaz.

    Anahtar "#bolum"u da tasir (label_key): belgeye dayanan derleme, belge yeniden cekilince silinmez."""
    keys = {label_key(record["url"]) for record in fetched}
    return [record for record in existing if label_key(record.get("url", "")) not in keys] + fetched


def add_labels(sources: List[Dict], unit: str, path: Path = LABELS) -> int:
    """Etiketi olmayan kaynaklari dosyanin sonuna, var olan satir bicimiyle ekler. Donus: eklenen sayisi."""
    data = read_labels_file(str(path))
    known = {document_key(url) for item in data["belgeler"] for url in [item["adres"], *item.get("kopyalar", [])]}
    lines = []
    for source in sources:
        if document_key(source["adres"]) in known:
            continue
        label = {"adres": source["adres"], "baslik": source["baslik"], "duzey": ["lisans"], "birim": [unit],
                 "konu": source["konu"], "dayanak": "bölümün kendi sitesi (data/bolum_kaynaklari.json)"}
        lines.append("    " + json.dumps(label, ensure_ascii=False))
    if not lines:
        return 0
    head, separator, tail = path.read_text(encoding="utf-8").rpartition("\n  ]")
    if not separator:
        raise ValueError(f"{path}: 'belgeler' listesinin sonu bulunamadi")
    path.write_text(head + ",\n" + ",\n".join(lines) + separator + tail, encoding="utf-8", newline="\n")
    return len(lines)


def report_markdown(unit: str, sources: List[Dict], records: List[Dict], problems: List[Problem]) -> str:
    lines = [f"# Bölüm verisi: {unit}", "", f"Tarih: {datetime.now():%Y-%m-%d %H:%M}", "",
             f"Listede {len(sources)} kaynak, alınan {len(records)}, bakılması gereken {len(problems)}.", "",
             "## Okunamayan ya da az metin veren kaynaklar", ""]
    lines += [f"- {source['baslik']}: {source['adres']} ({reason})" for source, reason in problems] or ["- Yok"]
    lines += ["", "## Alınan kaynaklar", "", "| Başlık | Tür | Karakter | Adres |", "|---|---|---|---|"]
    lines += [f"| {r['baslik']} | {r.get('icerik_tipi', '')} | {len(r['icerik'])} | {r['url']} |" for r in records]
    return "\n".join(lines) + "\n"


def push(unit: str, report: Path) -> None:
    branch = f"veri/bolum-{unit.replace('_', '-')}-{datetime.now():%Y%m%d-%H%M}"
    for command in (
        ["git", "checkout", "-b", branch],
        ["git", "add", *(str(path) for path in (KB, CHUNKS, LABELS, report))],
        ["git", "commit", "-m", f"Veri: {unit} belgeleri ve etiketleri"],
        ["git", "push", "-u", "origin", branch],
    ):
        subprocess.run(command, cwd=ROOT, check=True)
    print(f"\n{branch} dali gonderildi.")


def main(argv: List[str] | None = None) -> int:
    departments = load_departments()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bolum", choices=sorted(departments))
    parser.add_argument("--push", action="store_true", help="yeni bir veri dali acip GitHub'a gonder")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows konsolu Turkce karakterde hata vermesin
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if args.push:
        problem = preflight()
        if problem:
            print(problem)
            return 2

    sources = departments[args.bolum]["kaynaklar"]
    print(f"{args.bolum}: {len(sources)} kaynak cekiliyor...")
    records, problems = fetch(sources, make_crawler())
    print(f"\nAlinan: {len(records)}/{len(sources)}")
    if problems:
        print("Okunamayan ya da az metin veren kaynaklar (elle indirip bakabilirsin):")
        for source, reason in problems:
            print(f"  - {source['baslik']}\n    {source['adres']}\n    neden: {reason[:200]}")
    if len(records) < len(sources) * MIN_FETCHED_RATIO:
        print("\nDURDU: kaynaklarin yarisindan azi alindi, hicbir dosya degismedi. "
              "Internet baglantisini ve bolum sitesinin acildigini kontrol edip yeniden dene.")
        return 2

    existing = json.loads(KB.read_text(encoding="utf-8"))
    KB.write_text(json.dumps(merge_records(existing, records), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fetched = {document_key(record["url"]) for record in records}
    added = add_labels([source for source in sources if document_key(source["adres"]) in fetched], args.bolum, LABELS)
    for script in (["pipeline/smart_chunker.py"], ["pipeline/noise_audit.py", "--apply"]):
        subprocess.run([sys.executable, *script], cwd=ROOT, check=True)

    REPORTS.mkdir(exist_ok=True)
    report = REPORTS / f"bolum_{args.bolum}.md"
    report.write_text(report_markdown(args.bolum, sources, records, problems), encoding="utf-8", newline="\n")
    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    own = sum(1 for chunk in chunks if document_key(chunk["source_url"]) in fetched)
    print(f"\n{added} belge etiketlendi. Bolumun parcasi: {own}, toplam parca: {len(chunks)}. Rapor: {report}")
    if args.push:
        push(args.bolum, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
