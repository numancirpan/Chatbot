"""Bilgisayardan gelen veri dalini (veri/duyuru-<tarih>) main ile karsilastirir ve sonucu bir yoruma yazar.

Neden: 30 Aralik'ta tek ders programi icin gelen dal 83 belgeyi degistirmisti, cunku tekrar ayiklama adimi yarida
kalmisti. Konudaki hazir baglantiya basilsaydi bunlar main'e girecekti. Artik PR baglantisi ancak bu denetimden sonra
verilir. Dal yalniz okunur; hicbir sey silinmez, birlestirilmez. .github/workflows/veri-denetimi.yml calistirir:

    python pipeline/veri_denetimi.py eski/data data --dal veri/duyuru-20261230 --cikti yorum.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.etiketler import document_key  # noqa: E402
from pipeline.noise_audit import apply, audit  # noqa: E402

MAX_LISTED = 10


class Data(NamedTuple):
    listing: Dict[str, Any]
    records: List[Dict]
    chunks: List[Dict]


def load(folder: Path) -> Data:
    names = ("bolum_kaynaklari", "knowledge_base", "chunks")
    return Data(*(json.loads((folder / f"{name}.json").read_text(encoding="utf-8")) for name in names))


def _units(data: Data) -> Dict[str, List[Dict]]:
    groups = [*data.listing["bolumler"].items(), *data.listing.get("genel", {}).items()]
    return {unit: entry["kaynaklar"] for unit, entry in groups}


def _texts(data: Data) -> Dict[str, Counter]:
    found: Dict[str, Counter] = {}
    for chunk in data.chunks:
        found.setdefault(document_key(chunk["source_url"]), Counter())[chunk["content"]] += 1
    return found


def compare(before: Data, after: Data) -> Tuple[List[str], List[str]]:
    """(beklenen degisiklikler, sorunlar), okunacak cumleler olarak. Beklenen: yalniz adresi degisen kaynaklarin bolumleri."""
    old_units, new_units = _units(before), _units(after)
    old_keys = {document_key(s["adres"]) for sources in old_units.values() for s in sources}
    new_keys = {document_key(s["adres"]) for sources in new_units.values() for s in sources}
    names = {document_key(r["url"]): r.get("baslik") or r["url"] for r in [*before.records, *after.records]}
    contents = [{document_key(r["url"]): r.get("icerik", "") for r in data.records} for data in (before, after)]
    old_texts, new_texts = _texts(before), _texts(after)

    expected, problems = [], []
    touched = [unit for unit in new_units if new_units[unit] != old_units.get(unit)]
    for source in (s for unit in touched for s in new_units[unit]):
        key = document_key(source["adres"])
        if key in old_keys:
            continue
        replaced = [document_key(s["adres"]) for unit in touched for s in old_units.get(unit, [])
                    if s["baslik"] == source["baslik"] and document_key(s["adres"]) not in new_keys]
        if key not in contents[1]:
            problems.append(f"{source['baslik']}: yeni dosya alınamamış.")
        elif any(contents[0].get(old) == contents[1][key] for old in replaced):
            expected.append(f"{source['baslik']}: dosyanın adresi yeni, okunan metin eskisiyle aynı.")
        else:
            expected.append(f"{source['baslik']}: yeni dosya, {sum(new_texts.get(key, Counter()).values())} parça.")
    for key in sorted(old_keys - new_keys):
        if key in contents[1] or key in new_texts:
            problems.append(f"{names.get(key, key)}: eski dosya veride kalmış, bot ikisini birden görür.")

    allowed = {document_key(s["adres"]) for units in (old_units, new_units) for unit in touched for s in units.get(unit, [])}
    changed = [key for key in old_texts.keys() | new_texts.keys() if old_texts.get(key) != new_texts.get(key)]
    outside = sorted((key for key in changed if key not in allowed), key=lambda key: names.get(key, key))
    if outside:
        listed = ", ".join(names.get(key, key) for key in outside[:MAX_LISTED])
        more = f" ve {len(outside) - MAX_LISTED} belge daha" if len(outside) > MAX_LISTED else ""
        problems.append(f"İstenmeyen {len(outside)} belge değişmiş: {listed}{more}.")
    left = len(after.chunks) - len(apply(after.chunks, audit(after.chunks)))
    if left:
        problems.append(f"Tekrar ayıklama yapılmamış: {left} fazla parça var.")
    others = [key for key in changed if key in allowed and key in old_keys & new_keys]
    if others:
        expected.append(f"Aynı bölümün sayfası da yenilenmiş: {', '.join(sorted(names.get(key, key) for key in others))}.")
    if not expected and not problems:
        problems.append("Dalda beklenen değişiklik yok.")
    return expected, problems


def comment(expected: List[str], problems: List[str], branch: str, repo: str) -> str:
    lines = [f"Bilgisayardan gelen veri denetlendi (`{branch}`).", ""]
    if problems:
        lines += ["**Bu dalı birleştirme.** Beklenmeyen bir şey var:", "", *(f"- {text}" for text in problems)]
        if expected:
            lines += ["", "Beklenen değişiklikler:", "", *(f"- {text}" for text in expected)]
    else:
        lines += ["Yalnız beklenen belgeler değişmiş:", "", *(f"- {text}" for text in expected), "",
                  f"[Buradan PR aç](https://github.com/{repo}/compare/main...{branch}?expand=1). Birleştirmezsen hiçbir şey değişmez."]
    return "\n".join(lines) + "\n"


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("eski", type=Path, help="dalin ciktigi main'in data klasoru")
    parser.add_argument("yeni", type=Path, help="gelen dalin data klasoru")
    parser.add_argument("--dal", required=True)
    parser.add_argument("--cikti", type=Path, required=True)
    parser.add_argument("--repo", default="numancirpan/Chatbot")
    args = parser.parse_args(argv)
    expected, problems = compare(load(args.eski), load(args.yeni))
    text = comment(expected, problems, args.dal, args.repo)
    args.cikti.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
