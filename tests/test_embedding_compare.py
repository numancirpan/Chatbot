"""Embedding karsilastirma duzenegi: istek bicimi, kota durmasi, kaldigi yerden devam (agsiz)."""

import json

import numpy as np
import pytest

from tests import embedding_compare as ec


class FakeResponse:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload


class FakePost:
    """Her metne uzunluguna gore vektor doner; istenen yanitlari sirayla verir."""

    def __init__(self, statuses=None):
        self.calls = []
        self.statuses = list(statuses or [])

    def __call__(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": json})
        status = self.statuses.pop(0) if self.statuses else 200
        if status == 429:
            return FakeResponse(429, text='{"error": {"details": [{"quotaId": "EmbedRequestsPerDay"}]}}')
        items = json["requests"]
        return FakeResponse(200, {"embeddings": [{"values": [len(i["content"]["parts"][0]["text"]), 1.0, 0.0]} for i in items]})


def embedder(post, model="gemini-embedding-001"):
    return ec.GeminiEmbedder(model, "anahtar", dimensions=3, per_minute=0, post=post, sleep=lambda s: None)


def test_request_shape_for_001_uses_task_type_and_header_key():
    post = FakePost()
    vectors = embedder(post).embed(["staj kaç gün"], "query")
    call = post.calls[0]
    assert call["url"].endswith("/models/gemini-embedding-001:batchEmbedContents")
    assert call["headers"]["x-goog-api-key"] == "anahtar" and "anahtar" not in call["url"]
    item = call["json"]["requests"][0]
    assert item["taskType"] == "RETRIEVAL_QUERY" and item["outputDimensionality"] == 3
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_embedding_2_uses_text_prefixes_instead_of_task_type():
    post = FakePost()
    embedder(post, "gemini-embedding-2").embed(["metin"], "document", ["Staj Yönergesi"])
    item = post.calls[0]["json"]["requests"][0]
    assert "taskType" not in item
    assert item["content"]["parts"][0]["text"] == "title: Staj Yönergesi | text: metin"


def test_daily_quota_stops_and_keeps_finished_vectors(tmp_path):
    cache = ec.VectorCache(tmp_path / "v.npz")
    post = FakePost(statuses=[200, 429])
    with pytest.raises(ec.QuotaStop):
        ec.fill(cache, embedder(post), ["a", "bb", "ccc"], "document", batch=2)
    assert len(ec.VectorCache(tmp_path / "v.npz").vectors) == 2

    post2 = FakePost()
    sent = ec.fill(ec.VectorCache(tmp_path / "v.npz"), embedder(post2), ["a", "bb", "ccc"], "document", batch=2)
    assert sent == 1 and len(post2.calls) == 1  # yalniz eksik olan istendi


def test_store_ranks_by_cosine_and_requires_cached_query(tmp_path):
    cache = ec.VectorCache(tmp_path / "v.npz")
    cache.add([ec.text_key("query:soru")], np.array([[1.0, 0.0]], dtype=np.float32))
    store = ec.CachedVectorStore(["c1", "c2"], np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32), cache)
    assert [d.metadata["chunk_id"] for d in store.similarity_search("soru", k=2)] == ["c2", "c1"]
    with pytest.raises(KeyError):
        store.similarity_search("baska soru")


def test_plan_counts_batches_without_network():
    chunks = [{"content": "x" * 300}] * 250
    info = ec.plan(chunks, ["soru"] * 10)
    assert info["istek_toplu"] == 3 + 1 and info["metin_sayisi"] == 260 and info["tahmini_token"] == (75000 + 40) // 3


def test_dry_run_is_default_and_sends_nothing(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("istek atilmamali")

    monkeypatch.setattr(ec, "build_bot", lambda: object())
    monkeypatch.setattr(ec, "search_queries", lambda bot, cases: ["soru"])
    monkeypatch.setattr("requests.post", boom)
    assert ec.main([]) == 0
    out = capsys.readouterr().out
    assert json.loads(out.splitlines()[0])["parca"] > 0 and "Istek atilmadi" in out
