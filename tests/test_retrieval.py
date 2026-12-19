"""Katman 1: Ollama gerektirmeyen retrieval olcumu.

Golden setteki her soru ve her varyant icin dogru kaynak URL'si ilk K sonucta mi?
Calistirma:  python -m pytest tests -q      (esik kontrolu)
             python tests/test_retrieval.py (ayrintili rapor)
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.chatbot import RAGChatbot  # noqa: E402

# Bu dosyadaki testler gercek modelleri ve ChromaDB'yi kullanir; hizli kosuda atlanir.
pytestmark = pytest.mark.models

K = 5
# Esikler olculen mevcut degerin biraz altinda tutulur; dusus = regresyon.
# Tam mod (reranker acik, uretim yolu) ve hizli mod (CHATBOT_ENABLE_RERANKER=0) ayri esik.
THRESHOLDS = {
    True: {"query": 0.55, "variant": 0.47},  # olculen: 0.57 / 0.489 (+ mMiniLM reranker)
    False: {"query": 0.47, "variant": 0.40},  # olculen: 0.49 / 0.421 (RRF + e5-small, 2026-12-06)
}


def load_cases():
    chunks = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    chunk_urls = {u for c in chunks for u in [c["source_url"], *c.get("alt_urls", [])]}
    golden = json.loads((ROOT / "data" / "golden_questions.json").read_text(encoding="utf-8"))
    # Kaynagi chunk'larda olmayan sorular olculemez, disarida birakilir.
    return [c for c in golden if c["source_url"] in chunk_urls]


def hit_rates(bot, cases, k=K):
    hits = {"query": [], "variant": []}
    misses = []
    for case in cases:
        for kind, questions in (("query", [case["query"]]), ("variant", case.get("query_variants", []))):
            for q in questions:
                bot.clear_memory()
                # alt_urls: noise_audit --apply ile silinen kopyalarin URL'leri
                urls = [u for r in bot.hybrid_search(q, k=k)[:k] for u in [r.get("source_url"), *r.get("alt_urls", [])]]
                ok = case["source_url"] in urls
                hits[kind].append(ok)
                if not ok:
                    misses.append((case["id"], kind, q))
    rate = {kind: sum(v) / len(v) for kind, v in hits.items()}
    return rate, misses, {kind: len(v) for kind, v in hits.items()}


_cache = {}


def _measure():
    if not _cache:
        bot = RAGChatbot()
        _cache["result"] = hit_rates(bot, load_cases())
        _cache["min"] = THRESHOLDS[bot.enable_reranker]
    return _cache["result"]


def test_query_hit_rate():
    rate, _, _ = _measure()
    assert rate["query"] >= _cache["min"]["query"], rate


def test_variant_hit_rate():
    rate, _, _ = _measure()
    assert rate["variant"] >= _cache["min"]["variant"], rate


if __name__ == "__main__":
    rate, misses, counts = _measure()
    print(f"hit@{K}: query={rate['query']:.1%} (n={counts['query']})  variant={rate['variant']:.1%} (n={counts['variant']})")
    for m in misses:
        print("MISS", *m)
