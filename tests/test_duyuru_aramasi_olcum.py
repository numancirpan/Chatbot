"""Duyuru aramasinin olcumu (dil modeli yok, gercek e5): 30 Aralik 2026 taramasi ve ona yazilmis sorular.

Iki sey olculur:
- Duyurudan cevaplanan sorularda dogru duyuru ilk 5'te mi ve modele giden ilk 20'de mi?
- Duyurular acikken belge sorulari (Katman 1, Bilgisayar secili) bozuluyor mu?
Sayilar RETRIEVAL_REPORT dosyasina yazilir.
"""

import json
import os
import sys
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from core.chatbot import RAGChatbot  # noqa: E402
from core.duyuru_arama import AnnouncementSearch  # noqa: E402
from test_retrieval import hit_rates, load_cases  # noqa: E402

pytestmark = pytest.mark.models

VERI = ROOT / "tests" / "veri"
SCAN_DAY = date(2026, 12, 30)


def load_search(encoder):
    data = json.loads((VERI / "duyurular-2026-12-30.json").read_text(encoding="utf-8"))
    search = AnnouncementSearch(SimpleNamespace(data=data), encoder, today=lambda: SCAN_DAY)
    search.update()
    return search


def ranks(engine, search):
    """Her soruda beklenen duyurunun sirasi (0 ilk), ilk 20'de yoksa None."""
    rows = []
    for case in json.loads((VERI / "duyuru_sorulari.json").read_text(encoding="utf-8"))["sorular"]:
        bot = engine.new_session(case["bolum"])
        bot.announcement_search = search
        results = bot.hybrid_search(case["soru"], k=20)
        found = [r["chunk_id"].rsplit("/", 1)[1] if "duyuru" in r else "" for r in results]
        rank = next((i for i, code in enumerate(found) if code in case["duyuru"]), None)
        rows.append((case["bolum"], case["soru"], rank, [r["source_title"] for r in results if "duyuru" in r]))
    return rows


def test_duyurular_bulunur_ve_belge_aramasi_bozulmaz():
    engine = RAGChatbot()
    if engine.enable_reranker:
        # Sunucuda reranker kapali. Acikken bu olcum ~25 dakika suruyor ve main'deki isin 45 dakikalik sinirini asiyordu.
        pytest.skip("reranker acik")
    store = engine._get_vector_store() if engine.vector_backend == "light" else None
    started = time.perf_counter()
    search = load_search(getattr(store, "encoder", None))
    build = time.perf_counter() - started
    rows = ranks(engine, search)
    in5, in20 = (sum(rank is not None and rank < k for _, _, rank, _ in rows) for k in (5, 20))

    cases = load_cases()
    off = engine.new_session("bilgisayar_muhendisligi")
    on = engine.new_session("bilgisayar_muhendisligi")
    on.announcement_search = search
    before, missed_before, _ = hit_rates(off, cases)
    after, missed_after, _ = hit_rates(on, cases)
    entered = sum(any("duyuru" in r for r in on.hybrid_search(case["query"], k=20)) for case in cases)
    lost = sorted({m[2] for m in missed_after} - {m[2] for m in missed_before})

    report = [
        f"### Duyuru aramasi ({'BM25 + vektor' if store else 'yalniz BM25'})", "",
        f"- Duyurudan cevaplanan {len(rows)} soru: dogru duyuru ilk 5'te {in5}, ilk 20'de {in20}",
        f"- Katman 1, Bilgisayar secili: duyurusuz soru {before['query']:.1%} varyant {before['variant']:.1%}, "
        f"duyurulu soru {after['query']:.1%} varyant {after['variant']:.1%}",
        f"- {len(cases)} belge sorusunun {entered} tanesinde ilk 20'ye en az bir duyuru girdi",
        f"- {len(search.entries)} duyurunun dizini {build:.1f} saniyede kuruldu",
        f"- Ilk 5'ten dusen belge sorulari: {'; '.join(lost) or 'yok'}", "",
        "| bolum | soru | sira | gelen duyurular |", "| --- | --- | --- | --- |",
        *(f"| {unit} | {q} | {'-' if rank is None else rank + 1} | {' / '.join(t.replace('|', ' ')[:70] for t in titles)} |" for unit, q, rank, titles in rows),
        "",
    ]
    print("\n".join(report))
    if os.getenv("RETRIEVAL_REPORT"):
        with open(os.environ["RETRIEVAL_REPORT"], "a", encoding="utf-8") as handle:
            handle.write("\n".join(report) + "\n")
    assert before["query"] - after["query"] <= 0.02 and before["variant"] - after["variant"] <= 0.02, lost
    assert in20 >= 0.8 * len(rows)


if __name__ == "__main__":
    test_duyurular_bulunur_ve_belge_aramasi_bozulmaz()
