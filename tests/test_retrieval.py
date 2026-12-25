"""Katman 1: Ollama gerektirmeyen retrieval olcumu.

Golden setteki her soru ve her varyant icin dogru kaynak URL'si ilk K sonucta mi?
Calistirma:  python -m pytest tests -q      (esik kontrolu)
             python tests/test_retrieval.py (ayrintili rapor)
"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.chatbot import RAGChatbot  # noqa: E402
from core.doc_urls import resolve_source_url, source_key  # noqa: E402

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
    chunk_urls = {source_key(u) for c in chunks for u in [c["source_url"], *c.get("alt_urls", [])]}
    golden = json.loads((ROOT / "data" / "golden_questions.json").read_text(encoding="utf-8"))
    # Kaynagi chunk'larda olmayan sorular olculemez, disarida birakilir. Adresler belge kimligiyle
    # karsilastirilir: golden eski cdn adresini tutar, veri yeni content adresini (core/doc_urls.py).
    # Tarih sorulari "akademik-takvim:guncel" ile verideki en yeni takvime baglanir (core/doc_urls.py).
    golden = [dict(c, source_url=resolve_source_url(c["source_url"], chunks)) for c in golden]
    return [c for c in golden if c["source_url"] and source_key(c["source_url"]) in chunk_urls]


def hit_rates(bot, cases, k=K):
    hits = {"query": [], "variant": []}
    misses = []
    for case in cases:
        for kind, questions in (("query", [case["query"]]), ("variant", case.get("query_variants", []))):
            for q in questions:
                bot.clear_memory()
                # alt_urls: noise_audit --apply ile silinen kopyalarin URL'leri
                results = bot.hybrid_search(q, k=k)[:k]
                urls = [source_key(u) for r in results for u in [r.get("source_url"), *r.get("alt_urls", [])] if u]
                ok = source_key(case["source_url"]) in urls
                hits[kind].append(ok)
                if not ok:
                    misses.append((case["id"], kind, q, [str(r.get("source_title", ""))[:60] for r in results[:3]]))
    rate = {kind: sum(v) / len(v) for kind, v in hits.items()}
    return rate, misses, {kind: len(v) for kind, v in hits.items()}


_cache = {}


def _write_scope_report(rate, counts, misses=()):
    """Ayni sorular, arayuzde Bilgisayar Muhendisligi secili gibi (canli arayuz boyle acilir). Yalniz bilgi; esik yok.

    Kacirilan ana sorularin adlari da yazilir: bir PR'da hangi sorunun dustugu, onceki kosuyla karsilastirilarak gorulur.
    """
    path = os.getenv("RETRIEVAL_REPORT")
    if path:
        missed = sorted(m[0] for m in misses if m[1] == "query")
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(
                f"Bolum secili (Bilgisayar Muhendisligi): soru {rate['query']:.1%} (n={counts['query']}), "
                f"varyant {rate['variant']:.1%} (n={counts['variant']})\n\n"
                f"Bolum secili, kacirilan ana sorular ({len(missed)}): {', '.join(missed) or 'yok'}\n\n"
            )


def english_pairs():
    """Ingilizce set, iki kez: sorunun kendisi (ceviri yokken arama ne buluyor) ve golden'daki Turkce asli.

    Turkce asil, kusursuz cevirinin yerine gecer; LLM gerekmeden cevirinin kazandirabilecegi ust sinir gorulur.
    """
    golden = {case["id"]: case for case in load_cases()}
    english = json.loads((ROOT / "data" / "english_questions.json").read_text(encoding="utf-8"))["cases"]
    pairs = [(case["turns"][0], golden[case["golden_id"]]) for case in english if case["golden_id"] in golden]
    return [{"id": g["id"], "source_url": g["source_url"], "query": q, "query_variants": [g["query"]]} for q, g in pairs]


def _write_english_report(bot):
    """Yalniz bilgi; esik yok."""
    path = os.getenv("RETRIEVAL_REPORT")
    if path:
        lines = ["Ingilizce sorular (hit@5):", ""]
        for label, session in (("bolum secili degil", bot), ("Bilgisayar Muhendisligi secili", bot.new_session("bilgisayar_muhendisligi"))):
            rate, _, counts = hit_rates(session, english_pairs())
            lines.append(f"- {label}: Ingilizce metinle {rate['query']:.1%}, Turkce asliyla {rate['variant']:.1%} (n={counts['query']})")
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n\n")


def _write_report(result, minimum):
    """RETRIEVAL_REPORT ortam degiskeni bir dosya gosteriyorsa sonucu oraya ekler.

    GitHub Actions bu dosyayi calismanin ozet sayfasinda gosterir; boylece her PR'daki
    hit@5 rakami olcum kosusunu ikinci kez calistirmadan gorulur.
    """
    path = os.getenv("RETRIEVAL_REPORT")
    if not path:
        return
    rate, misses, counts = result
    title = os.getenv("RETRIEVAL_REPORT_TITLE", "Katman 1")
    lines = [
        f"### {title}",
        "",
        "| | hit@5 | esik | n |",
        "| --- | --- | --- | --- |",
        f"| soru | {rate['query']:.1%} | {minimum['query']:.0%} | {counts['query']} |",
        f"| varyant | {rate['variant']:.1%} | {minimum['variant']:.0%} | {counts['variant']} |",
        "",
        f"Kacirilan: {len(misses)}",
        "",
    ]
    query_misses = [m for m in misses if m[1] == "query"]
    if query_misses:
        # Yalniz teshis: hangi ana soru kacti ve yerine ilk uc sirada hangi belgeler geldi.
        lines += ["<details><summary>Kacirilan ana sorular</summary>", "", "| id | ilk 3 sonuc |", "| --- | --- |"]
        lines += [f"| {m[0]} | {' / '.join(t.replace('|', ' ') for t in m[3])} |" for m in query_misses]
        lines += ["", "</details>", ""]
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def _measure():
    if not _cache:
        bot = RAGChatbot()
        _cache["result"] = hit_rates(bot, load_cases())
        _cache["min"] = THRESHOLDS[bot.enable_reranker]
        _write_report(_cache["result"], _cache["min"])
        if os.getenv("RETRIEVAL_REPORT") and not bot.enable_reranker:
            scoped, scoped_misses, counts = hit_rates(bot.new_session("bilgisayar_muhendisligi"), load_cases())
            _write_scope_report(scoped, counts, scoped_misses)
            _write_english_report(bot)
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
