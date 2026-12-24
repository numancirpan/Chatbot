"""Veriyi bastan yeniler: siteyi tarar, chunk'lar, temizler, eski veriyle farki yazar.

Universitenin belge sunuculari (panel/cdn.duzce.edu.tr) GitHub'in makinelerinden erisilemedigi
icin bu betik kendi bilgisayarinda calistirilir. Proje klasorunde, sanal ortam acikken:

    python pipeline/refresh_data.py            # derinlik 2
    python pipeline/refresh_data.py --max-depth 3
    python pipeline/refresh_data.py --force    # kayit sayisi sert dussede devam et

Sira: crawler -> merge_supplemental_sources -> smart_chunker -> noise_audit --apply -> data_diff.

- Eski veri, Git'teki son halinden (HEAD) data/onceki/ klasorune kopyalanir. Boylece betik iki kez
  calisirsa yedek, ilk taramanin ciktisiyla ezilmez.
- Crawler alinamayan ya da artik bulunamayan belgelerin eski kaydini korur; tarama raporu
  data/reports/tarama_raporu.md dosyasina yazilir (hangi baglanti neden atlandi, ne alinamadi).
- Bu taramada yeni alinan kayit sayisi oncekinin %70'inin altina duserse betik chunk'lamadan once
  durur ve nedeni rapordan okumani ister.
- Fark tablosu ekrana ve data/reports/veri_farki.md dosyasina yazilir.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BACKUP = DATA / "onceki"
REPORTS = DATA / "reports"
DATA_FILES = ("knowledge_base.json", "chunks.json")
# Yeni alinan kayit sayisi oncekinin bu oraninin altindaysa durulur.
MIN_FRESH_RATIO = 0.7

sys.path.insert(0, str(ROOT / "pipeline"))
import data_diff  # noqa: E402


def run(*args: str) -> None:
    print(f"\n== {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def backup_previous() -> str:
    """Yedegi Git'teki son halden alir; Git yoksa ya da dosya Git'te degilse calisma kopyasindan."""
    BACKUP.mkdir(exist_ok=True)
    source = "Git (HEAD)"
    for name in DATA_FILES:
        try:
            content = subprocess.run(
                ["git", "show", f"HEAD:data/{name}"], cwd=ROOT, check=True, capture_output=True
            ).stdout
            (BACKUP / name).write_bytes(content)
        except (OSError, subprocess.CalledProcessError):
            shutil.copy2(DATA / name, BACKUP / name)
            source = "calisma kopyasi"
    return source


def crawl_summary(knowledge_base: Path) -> dict:
    records = json.loads(knowledge_base.read_text(encoding="utf-8"))
    kept = [r for r in records if r.get("durum") == "onceki_kayit"]
    return {"toplam": len(records), "yeni": len(records) - len(kept), "korunan": len(kept)}


def drop_is_sharp(previous: int, fresh: int, ratio: float = MIN_FRESH_RATIO) -> bool:
    return previous > 0 and fresh < previous * ratio


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--force", action="store_true", help="kayit sayisi sert dussede devam et")
    args = parser.parse_args(argv)
    # Windows konsolu Turkce karakterde hata vermesin
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    source = backup_previous()
    previous_count = len(data_diff.load_json(BACKUP / "knowledge_base.json"))
    print(f"Eski veri kopyalandi ({source}): {BACKUP} ({previous_count} kayit)")

    run("pipeline/crawler.py", "--max-depth", str(args.max_depth))
    summary = crawl_summary(DATA / "knowledge_base.json")
    print(
        f"\nTarama: {summary['yeni']} kayit yeni alindi, {summary['korunan']} kayit onceki haliyle korundu "
        f"(onceki tarama: {previous_count}). Ayrinti: {REPORTS / 'tarama_raporu.md'}"
    )
    if drop_is_sharp(previous_count, summary["yeni"]) and not args.force:
        print(
            f"\nDURDU: Bu taramada yeni alinan kayit ({summary['yeni']}) oncekinin "
            f"%{int(MIN_FRESH_RATIO * 100)}'inin altinda ({previous_count}). Belge sunucusuna ulasilamamis ya da "
            "sitenin adresleri degismis olabilir.\n"
            f"- Nedeni gormek icin: {REPORTS / 'tarama_raporu.md'} ('Alinamayan adresler' ve "
            "'Atlanan belge baglantilari' bolumleri). Bu dosyayi bana gonderebilirsin.\n"
            "- Eski kayitlar korundu, veri kaybolmadi. Yine de devam etmek icin: "
            "python pipeline/refresh_data.py --force"
        )
        return 2

    run("pipeline/merge_supplemental_sources.py")
    run("pipeline/smart_chunker.py")
    run("pipeline/noise_audit.py", "--apply")

    # Fark tablosu ayni surecte hesaplanir. Eskiden ayri bir surecin ciktisi okunuyordu; Windows'ta
    # o surec Turkce karakterleri sistem kod sayfasiyla (cp1254) yazdigi icin betik coktu.
    print("\n== Veri farki")
    diff = data_diff.to_markdown(data_diff.compare(BACKUP, DATA))
    REPORTS.mkdir(exist_ok=True)
    report = REPORTS / "veri_farki.md"
    report.write_text(diff, encoding="utf-8")
    print(diff)
    print(f"Fark tablosu: {report}")
    print(
        "Sonraki adim: yeni bir dal ac, data/knowledge_base.json, data/chunks.json ve data/reports/ "
        "altindaki tarama_raporu.md ile veri_farki.md dosyalarini commit'le, gonder."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
