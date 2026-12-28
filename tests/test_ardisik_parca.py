"""Ayni belgenin art arda gelen kanit parcalari metindeki sirasiyla tek kanitta birlesir."""

from core import settings
from core.chatbot import RAGChatbot


def _bot(chunks):
    bot = RAGChatbot.__new__(RAGChatbot)
    bot.chunks = chunks
    bot.chunk_index_by_id = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    return bot


def _chunk(cid, url, text, baglam=""):
    return {"chunk_id": cid, "source_url": url, "content": text, "baglam": baglam, "source_title": url}


CHUNKS = [
    _chunk("a0", "u/yon", "MADDE 5- (1) Birinci fikra tamam."),
    _chunk("a1", "u/yon", "(2) Ara sinavina veya yariyil sonu sinavina giremeyen ogrenciler; belgelerini veya"),
    _chunk("a2", "u/yon", "diger belgelerini teslim eder. Yariyil sonu icin ayrica sinav yapilmaz.", "Madde 5"),
    _chunk("b0", "u/baska", "Baska belgenin metni."),
    _chunk("a3", "u/yon", "MADDE 6- Baska madde."),
]


def test_ters_siradaki_ardisik_parcalar_birlesir_ve_ust_siradakinin_yerinde_durur():
    bot = _bot(CHUNKS)
    items = [dict(CHUNKS[2]), dict(CHUNKS[3]), dict(CHUNKS[1])]
    out = bot._join_consecutive_parts(items)
    assert [o.get("joined_chunk_ids", [o["chunk_id"]]) for o in out] == [["a1", "a2"], ["b0"]]
    # yarida kalan cumle boslukla devam eder, sira metindeki gibidir
    assert "belgelerini veya diger belgelerini teslim eder." in out[0]["content"]
    assert out[0]["chunk_id"] == "a1"


def test_ardisik_olmayan_ayni_belge_parcalari_ayri_kalir():
    bot = _bot(CHUNKS)
    items = [dict(CHUNKS[0]), dict(CHUNKS[2])]
    out = bot._join_consecutive_parts(items)
    assert [o["chunk_id"] for o in out] == ["a0", "a2"]
    assert all("joined_chunk_ids" not in o for o in out)


def test_cumle_bitmisse_yeni_satirla_devam_eder_ve_uc_parca_zinciri():
    bot = _bot(CHUNKS)
    items = [dict(CHUNKS[1]), dict(CHUNKS[0]), dict(CHUNKS[2])]
    out = bot._join_consecutive_parts(items)
    assert len(out) == 1 and out[0]["joined_chunk_ids"] == ["a0", "a1", "a2"]
    assert "Birinci fikra tamam.\n(2) Ara" in out[0]["content"]


def test_farkli_belgenin_komsu_parcasi_birlesmez():
    bot = _bot(CHUNKS)
    items = [dict(CHUNKS[3]), dict(CHUNKS[4])]  # indeks 3 ve 4 komsu ama adresleri farkli
    out = bot._join_consecutive_parts(items)
    assert [o["chunk_id"] for o in out] == ["b0", "a3"]


def test_ayni_parca_iki_kez_gelirse_kopya_dokunulmadan_kalir():
    bot = _bot(CHUNKS)
    items = [dict(CHUNKS[1]), dict(CHUNKS[2]), dict(CHUNKS[1])]
    out = bot._join_consecutive_parts(items)
    assert out[0]["joined_chunk_ids"] == ["a1", "a2"]
    assert len(out) == 2 and out[1]["chunk_id"] == "a1"


def test_ayar_kapaliysa_secim_degismez(monkeypatch):
    bot = _bot(CHUNKS)
    items = [dict(CHUNKS[2]), dict(CHUNKS[1])]
    monkeypatch.setattr(settings, "JOIN_CONSECUTIVE_PARTS", False)
    assert [o["chunk_id"] for o in bot._select_evidence_context("q", items)] == ["a2", "a1"]
    monkeypatch.setattr(settings, "JOIN_CONSECUTIVE_PARTS", True)
    assert [o["chunk_id"] for o in bot._select_evidence_context("q", items)] == ["a1"]
