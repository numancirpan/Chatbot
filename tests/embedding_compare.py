"""e5-small ile Gemini embedding'i ayni parcalar ve ayni golden sorularla karsilastirir (K1).

Varsayilan --dry-run: hicbir istek atmaz; kac istek ve yaklasik kac token gerektigini yazar.
Gercek kosu (Numan'in bilgisayarinda, anahtar ortam degiskeninde):

    python tests/embedding_compare.py --dry-run
    python tests/embedding_compare.py --run --model gemini-embedding-001

- Anahtar GEMINI_API_KEY ya da LLM_API_KEY ortam degiskeninden okunur; dosyaya yazilmaz.
- Vektorler .cache/embeddings/ altinda saklanir (git'e girmez). Kota dolarsa kosu durur ve
  ertesi gun ayni komutla kaldigi yerden devam eder; hazir vektorler bir daha istenmez.
- Olcum: iki modelde de hybrid_search'un tamami (BM25 + vektor, RRF), Bilgisayar Muh. secili ve
  bolumsuz; ayrica yalniz vektorle ilk 5. Arama kodu degismez, yalniz vektor deposu degisir.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
CACHE_DIR = ROOT / ".cache" / "embeddings"
BATCH_SIZE = 100  # batchEmbedContents tek istekte en fazla 100 metin alir
CHARS_PER_TOKEN = 3  # Turkce icin kaba tahmin


class QuotaStop(RuntimeError):
    """Kota doldu: o ana kadarki vektorler kaydedildi, kosu sonra devam edebilir."""


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def model_inputs(model: str, texts: Sequence[str], kind: str, titles: Optional[Sequence[str]] = None) -> List[dict]:
    """Modelin istedigi bicim: embedding-2 metne on ek bekler, 001 task_type alir."""
    items = []
    for i, text in enumerate(texts):
        if "embedding-2" in model:
            if kind == "query":
                body = {"content": {"parts": [{"text": f"task: search result | query: {text}"}]}}
            else:
                title = (titles[i] if titles else "") or "none"
                body = {"content": {"parts": [{"text": f"title: {title} | text: {text}"}]}}
        else:
            body = {
                "content": {"parts": [{"text": text}]},
                "taskType": "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT",
            }
        items.append(dict(body, model=f"models/{model}"))
    return items


class GeminiEmbedder:
    """Gemini'nin batchEmbedContents ucuna istek atar; dakikalik siniri kendisi bekler."""

    def __init__(self, model: str, api_key: str, dimensions: int = 768, per_minute: int = 50,
                 post: Optional[Callable] = None, sleep: Callable[[float], None] = time.sleep):
        self.model = model
        self.api_key = api_key
        self.dimensions = dimensions
        self.interval = 60.0 / per_minute if per_minute > 0 else 0.0
        self.sleep = sleep
        if post is None:
            import requests

            post = requests.post
        self.post = post
        self.requests_sent = 0

    def embed(self, texts: Sequence[str], kind: str, titles: Optional[Sequence[str]] = None) -> np.ndarray:
        items = model_inputs(self.model, texts, kind, titles)
        for item in items:
            item["outputDimensionality"] = self.dimensions
        for attempt in range(3):
            if self.requests_sent:
                self.sleep(self.interval)
            self.requests_sent += 1
            response = self.post(
                f"{API_ROOT}/models/{self.model}:batchEmbedContents",
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                json={"requests": items},
                timeout=120,
            )
            if response.status_code == 429:
                body = response.text or ""
                if "PerDay" in body or attempt == 2:
                    raise QuotaStop("Gemini kotasi doldu (429). Ayni komutla daha sonra devam edin.")
                self.sleep(30 * (attempt + 1))
                continue
            if response.status_code >= 400:
                raise RuntimeError(f"Gemini embedding hatasi: HTTP {response.status_code}")
            vectors = np.array([e["values"] for e in response.json()["embeddings"]], dtype=np.float32)
            return normalize(vectors)
        raise QuotaStop("Gemini kotasi doldu (429).")


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class VectorCache:
    """Metin ozetine gore vektor saklar; her istekten sonra diske yazar (kaldigi yerden devam)."""

    def __init__(self, path: Path):
        self.path = path
        self.vectors: Dict[str, np.ndarray] = {}
        if path.exists():
            data = np.load(path)
            self.vectors = {k: data[k] for k in data.files}

    def missing(self, keys: Sequence[str]) -> List[int]:
        return [i for i, k in enumerate(keys) if k not in self.vectors]

    def add(self, keys: Sequence[str], vectors: np.ndarray) -> None:
        for k, v in zip(keys, vectors):
            self.vectors[k] = v
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, **self.vectors)
        os.replace(tmp, self.path)


def fill(cache: VectorCache, embedder, texts: Sequence[str], kind: str, titles=None, batch: int = BATCH_SIZE) -> int:
    keys = [text_key(f"{kind}:{t}") for t in texts]
    todo = cache.missing(keys)
    for start in range(0, len(todo), batch):
        part = todo[start : start + batch]
        vectors = embedder.embed([texts[i] for i in part], kind, [titles[i] for i in part] if titles else None)
        cache.add([keys[i] for i in part], vectors)
    return len(todo)


class CachedVectorStore:
    """hybrid_search'un bekledigi similarity_search arayuzu; sorgu vektoru de onbellekten gelir."""

    def __init__(self, chunk_ids: Sequence[str], chunk_vectors: np.ndarray, cache: VectorCache):
        from core.light_search import _Doc

        self._doc = _Doc
        self.ids = list(chunk_ids)
        self.vectors = chunk_vectors
        self.cache = cache

    def similarity_search(self, query: str, k: int = 4):
        vector = self.cache.vectors.get(text_key(f"query:{query}"))
        if vector is None:
            raise KeyError("sorgu vektoru yok; once --run ile doldurun")
        scores = self.vectors @ vector
        top = np.argsort(-scores)[:k]
        return [self._doc(self.ids[i], float(scores[i])) for i in top]


SCOPES = (("genel", ""), ("bm", "bilgisayar_muhendisligi"))


def search_queries(bot, cases) -> List[str]:
    """hybrid_search'un vektore gonderecegi metinler (genisletilmis soru, bolum adiyla ikinci arama)."""
    captured: List[str] = []

    class Recorder:
        def similarity_search(self, text, k=4):
            captured.append(text)
            return []

    for _, scope in SCOPES:
        session = bot.new_session(scope)
        session._get_vector_store = lambda: Recorder()
        for case in cases:
            for q in [case["query"], *case.get("query_variants", [])]:
                session.hybrid_search(q, k=5)
    return sorted(set(captured))


def plan(chunks: List[dict], queries: Sequence[str], batch: int = BATCH_SIZE) -> dict:
    chars = sum(len(c["content"]) for c in chunks) + sum(len(q) for q in queries)
    return {
        "parca": len(chunks),
        "sorgu": len(queries),
        "istek_toplu": -(-len(chunks) // batch) + -(-len(queries) // batch),
        "metin_sayisi": len(chunks) + len(queries),
        "tahmini_token": chars // CHARS_PER_TOKEN,
    }


def evaluate(bot, cases, store) -> dict:
    from tests.test_retrieval import hit_rates

    out = {}
    for label, scope in SCOPES:
        session = bot.new_session(scope)
        session._get_vector_store = lambda store=store: store
        rate, _, _ = hit_rates(session, cases)
        out[label] = {k: round(v * 100, 1) for k, v in rate.items()}
    return out


def build_bot():
    import core.chatbot as cb

    with contextlib.redirect_stdout(io.StringIO()):
        bot = cb.RAGChatbot()
    bot.enable_reranker = False
    return bot


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="istek atmadan plan yazar (varsayilan)")
    mode.add_argument("--run", action="store_true", help="eksik vektorleri Gemini'den alir ve olcer")
    parser.add_argument("--model", default="gemini-embedding-001")
    parser.add_argument("--dimensions", type=int, default=768)
    parser.add_argument("--rpm", type=int, default=50, help="dakikada en fazla istek")
    args = parser.parse_args(argv)

    from tests.test_retrieval import load_cases

    chunks = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    cases = load_cases()
    bot = build_bot()
    queries = search_queries(bot, cases)
    info = plan(chunks, queries)
    print(json.dumps(info, ensure_ascii=False))
    if not args.run:
        print("Istek atilmadi (--dry-run). Gercek kosu icin --run.")
        return 0

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY") or ""
    if not api_key:
        print("GEMINI_API_KEY ya da LLM_API_KEY tanimli degil.")
        return 2
    cache = VectorCache(CACHE_DIR / f"{args.model}-{args.dimensions}.npz")
    embedder = GeminiEmbedder(args.model, api_key, args.dimensions, args.rpm)
    try:
        fill(cache, embedder, [c["content"] for c in chunks], "document", [c.get("source_title", "") for c in chunks])
        fill(cache, embedder, queries, "query")
    except QuotaStop as exc:
        print(f"{exc} Hazir vektor: {len(cache.vectors)} / {info['metin_sayisi']}. Istek: {embedder.requests_sent}")
        return 3
    vectors = np.stack([cache.vectors[text_key(f"document:{c['content']}")] for c in chunks])
    store = CachedVectorStore([c["chunk_id"] for c in chunks], vectors, cache)
    print("Gemini:", json.dumps(evaluate(bot, cases, store), ensure_ascii=False))
    e5 = bot._get_vector_store()
    if e5 is not None:
        print("e5 (canli yol):", json.dumps(evaluate(bot, cases, e5), ensure_ascii=False))
    print(f"Istek: {embedder.requests_sent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
