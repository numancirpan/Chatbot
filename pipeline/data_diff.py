"""Eski ve yeni veri klasörünü karşılaştırıp Markdown özet yazar.

Veri yenileme işinde (crawler -> chunk) neyin değiştiğini PR'a ya da GitHub Actions
özet sayfasına koymak için kullanılır. Hiçbir dosyayı değiştirmez.

Kullanım:
    python pipeline/data_diff.py ESKI_DATA_KLASORU YENI_DATA_KLASORU
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List

ACADEMIC_YEAR_PATTERN = re.compile(r"\b(20\d{2})\s*[-–/]\s*(20\d{2})\b")


def load_json(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def academic_years(texts: Iterable[str]) -> Dict[str, int]:
    """Metinlerde geçen '2025-2026' gibi ardışık akademik yılları sayar."""
    counts: Dict[str, int] = {}
    for text in texts:
        for start, end in ACADEMIC_YEAR_PATTERN.findall(text or ""):
            if int(end) - int(start) != 1:
                continue
            key = f"{start}-{end}"
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def compare(old_dir: Path, new_dir: Path) -> Dict:
    old_kb = {item.get("url"): item for item in load_json(old_dir / "knowledge_base.json") if item.get("url")}
    new_kb = {item.get("url"): item for item in load_json(new_dir / "knowledge_base.json") if item.get("url")}
    old_chunks = load_json(old_dir / "chunks.json")
    new_chunks = load_json(new_dir / "chunks.json")

    added = sorted(set(new_kb) - set(old_kb))
    removed = sorted(set(old_kb) - set(new_kb))
    changed = sorted(
        url for url in set(old_kb) & set(new_kb)
        if old_kb[url].get("icerik_hash") != new_kb[url].get("icerik_hash")
    )
    return {
        "pages": {"old": len(old_kb), "new": len(new_kb)},
        "chunks": {"old": len(old_chunks), "new": len(new_chunks)},
        "added": added,
        "removed": removed,
        "changed": changed,
        "years_old": academic_years(chunk.get("content", "") for chunk in old_chunks),
        "years_new": academic_years(chunk.get("content", "") for chunk in new_chunks),
    }


def _url_list(title: str, urls: List[str], limit: int = 20) -> List[str]:
    if not urls:
        return []
    lines = [f"<details><summary>{title} ({len(urls)})</summary>", ""]
    lines += [f"- {url}" for url in urls[:limit]]
    if len(urls) > limit:
        lines.append(f"- ... ve {len(urls) - limit} tane daha")
    lines += ["", "</details>", ""]
    return lines


def to_markdown(diff: Dict) -> str:
    years = sorted(set(diff["years_old"]) | set(diff["years_new"]))
    lines = [
        "### Veri farkı",
        "",
        "| | Eski | Yeni |",
        "| --- | ---: | ---: |",
        f"| Sayfa | {diff['pages']['old']} | {diff['pages']['new']} |",
        f"| Chunk | {diff['chunks']['old']} | {diff['chunks']['new']} |",
        "",
        f"Yeni sayfa: {len(diff['added'])} · Kaybolan sayfa: {len(diff['removed'])} · İçeriği değişen: {len(diff['changed'])}",
        "",
    ]
    if years:
        lines += ["| Akademik yıl geçen chunk metni | Eski | Yeni |", "| --- | ---: | ---: |"]
        lines += [f"| {year} | {diff['years_old'].get(year, 0)} | {diff['years_new'].get(year, 0)} |" for year in years]
        lines.append("")
    lines += _url_list("Yeni sayfalar", diff["added"])
    lines += _url_list("Kaybolan sayfalar", diff["removed"])
    lines += _url_list("İçeriği değişen sayfalar", diff["changed"])
    return "\n".join(lines)


def main(argv: List[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    print(to_markdown(compare(Path(argv[1]), Path(argv[2]))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
