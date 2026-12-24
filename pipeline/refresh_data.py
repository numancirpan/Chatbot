"""Veriyi bastan yeniler: siteyi tarar, chunk'lar, temizler, eski veriyle farki yazar.

Universitenin belge sunuculari (panel/cdn.duzce.edu.tr) GitHub'in makinelerinden erisilemedigi
icin bu betik kendi bilgisayarinda calistirilir. Proje klasorunde, sanal ortam acikken:

    python pipeline/refresh_data.py            # derinlik 2
    python pipeline/refresh_data.py --max-depth 3

Sira: crawler -> merge_supplemental_sources -> smart_chunker -> noise_audit --apply -> data_diff.
Eski knowledge_base.json ve chunks.json data/onceki/ klasorune kopyalanir (Git'e girmez); fark
tablosu ekrana ve data/reports/veri_farki.md dosyasina yazilir. Sonuc begenilmezse eskiler
data/onceki/ klasorunden geri kopyalanabilir.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BACKUP = DATA / "onceki"


def run(*args: str) -> None:
    print(f"\n== {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-depth", type=int, default=2)
    args = parser.parse_args(argv)

    BACKUP.mkdir(exist_ok=True)
    for name in ("knowledge_base.json", "chunks.json"):
        shutil.copy2(DATA / name, BACKUP / name)
    print(f"Eski veri kopyalandi: {BACKUP}")

    run("pipeline/crawler.py", "--max-depth", str(args.max_depth))
    run("pipeline/merge_supplemental_sources.py")
    run("pipeline/smart_chunker.py")
    run("pipeline/noise_audit.py", "--apply")

    print("\n== Veri farki")
    diff = subprocess.run(
        [sys.executable, "pipeline/data_diff.py", str(BACKUP), str(DATA)],
        cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout
    report = DATA / "reports" / "veri_farki.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text(diff, encoding="utf-8")
    print(diff)
    print(f"Fark tablosu: {report}")
    print("Sonraki adim: yeni bir dal acip data/knowledge_base.json ve data/chunks.json'i commit'le, gonder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
