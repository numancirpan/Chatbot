"""Katman 1'i iki kod surumu arasinda ayni makinede karsilastirir.

Hafif aramada sorgu vektorunu int8 model uretir; int8 hesap islemciye gore cok kucuk farklar
verir. CI her calismada baska bir makine alabildigi icin, ayni kodla iki calistirmada bile birkac
soru yer degistirebiliyor. Bu yuzden bir PR'i onceki bir calismanin sayilariyla degil, ayni isin
icinde, ayni makinede main ile karsilastiriyoruz: fark yalniz koddan gelir.

Kullanim (calisma dizini olculecek kodun kok dizini olmali):
  python tests/k1_compare.py snapshot cikti.json
  python tests/k1_compare.py compare main.json pr.json [--repeat pr2.json]
"""

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SCOPE = "bilgisayar_muhendisligi"


def _scope_result(rate, misses, counts):
    return {
        "query": rate["query"],
        "variant": rate["variant"],
        "counts": counts,
        "missed_queries": sorted({m[0] for m in misses if m[1] == "query"}),
        "missed_variants": sorted(f"{m[0]} | {m[2]}" for m in misses if m[1] == "variant"),
    }


def snapshot(path):
    """Bu dizindeki kodla K1'i olcer: bolum secili degil ve Bilgisayar Muhendisligi secili."""
    from core.chatbot import RAGChatbot
    from tests.test_retrieval import hit_rates, load_cases

    bot = RAGChatbot()
    cases = load_cases()
    data = {
        "genel": _scope_result(*hit_rates(bot, cases)),
        "bolum": _scope_result(*hit_rates(bot.new_session(SCOPE), cases)),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1)


def _ids(items):
    return ", ".join(items) if items else "yok"


def compare(base, head, repeat=None):
    """Iki olcumun farkini Markdown olarak dondurur."""
    labels = (("genel", "Bolum secili degil"), ("bolum", "Bilgisayar Muhendisligi secili"))
    lines = [
        "### Katman 1 - main ile ayni makinede karsilastirma (hafif arama)",
        "",
        "| | main soru | PR soru | main varyant | PR varyant |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, label in labels:
        b, h = base[key], head[key]
        lines.append(f"| {label} | {b['query']:.1%} | {h['query']:.1%} | {b['variant']:.1%} | {h['variant']:.1%} |")
    lines.append("")
    for key, label in labels:
        b, h = base[key], head[key]
        lost = sorted(set(h["missed_queries"]) - set(b["missed_queries"]))
        gained = sorted(set(b["missed_queries"]) - set(h["missed_queries"]))
        lost_v = len(set(h["missed_variants"]) - set(b["missed_variants"]))
        gained_v = len(set(b["missed_variants"]) - set(h["missed_variants"]))
        lines.append(f"**{label}:** PR'la bulunan ana sorular: {_ids(gained)}. PR'la kacan ana sorular: {_ids(lost)}. "
                     f"Varyantlar: {gained_v} kazanildi, {lost_v} kaybedildi.")
        lines.append("")
    if repeat is not None:
        same = repeat == head
        lines.append("Ayni makinede PR olcumu iki kez: " + ("birebir ayni." if same else "FARKLI, karsilastirma da oynayabilir."))
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot")
    snap.add_argument("out")
    comp = sub.add_parser("compare")
    comp.add_argument("base")
    comp.add_argument("head")
    comp.add_argument("--repeat")
    args = parser.parse_args()
    if args.command == "snapshot":
        snapshot(args.out)
        return

    def load(path):
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    print(compare(load(args.base), load(args.head), load(args.repeat) if args.repeat else None))


if __name__ == "__main__":
    main()
