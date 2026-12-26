"""Ön lisans / lisansüstü belgesi, soru o duzeyi anmiyorsa lisans parcalari bittikten sonra gelir (modelsiz).

K2 #9 (26 Ara): modele 20 parca gidince 94 sorunun 45'inde ön lisans ya da lisansüstü parcasi kanittaydi ve
11 cevap bunlara dayaniyordu; yalniz ceza (OTHER_LEVEL_PENALTY) bu parcalari ilk 20'den cikarmaya yetmiyordu.
"""

import pytest

import core.chatbot as chatbot
from core.intents import names_other_level


@pytest.fixture(scope="module")
def session():
    patch = pytest.MonkeyPatch()
    patch.setattr(chatbot, "ENABLE_RERANKER", False)
    patch.setattr(chatbot.RAGChatbot, "_read_vector_store_count", lambda self: 0)
    bot = chatbot.RAGChatbot()
    yield bot.new_session("bilgisayar_muhendisligi")
    patch.undo()


@pytest.mark.parametrize(
    "query",
    ["Devamsızlık sınırı nedir?", "AGNO nasıl hesaplanır?", "Ders kaydı ne zaman yapılır?", "Bütünleme sınavına kimler girebilir?"],
)
def test_lisans_sorusunda_baska_duzey_ilk_yirmide_yok(session, query):
    results = session.hybrid_search(query, k=20)
    other = [chunk["source_title"] for chunk in results if names_other_level(chunk, query)]
    assert results and not other, other


def test_soru_duzeyi_aninca_o_duzeyin_belgesi_gelir(session):
    query = "Ön lisans öğrencileri için devamsızlık sınırı nedir?"
    titles = [chunk["source_title"] for chunk in session.hybrid_search(query, k=20)]
    assert any("Ön Lisans" in title for title in titles), titles


def test_lisans_parcasi_yetmezse_baska_duzey_yine_gelir(monkeypatch):
    # Yalniz baska duzey belgesi eslesiyorsa elenmez, sona eklenir (bos kanit yerine).
    monkeypatch.setattr(chatbot, "ENABLE_RERANKER", False)
    monkeypatch.setattr(chatbot.RAGChatbot, "_read_vector_store_count", lambda self: 0)
    bot = chatbot.RAGChatbot()
    lisans = {"chunk_id": "l1", "content": "lisans kurali", "source_title": "D.Ü. Lisans Eğitim-Öğretim ve Sınav Yönetmeliği", "source_url": "u1"}
    onlisans = {"chunk_id": "o1", "content": "ön lisans kurali", "source_title": "D.Ü. Ön Lisans Eğitim Öğretim ve Sınav Yönetmeliği", "source_url": "u2"}
    bot.chunks = [onlisans, lisans]
    bot.chunk_index_by_id = {"o1": 0, "l1": 1}
    bot._source_chunk_indexes = {"u1": [1], "u2": [0]}

    class FakeBM25:
        def search(self, text, k=5, allowed_indexes=None):
            return [onlisans, lisans]  # ön lisans parcasi daha yuksek puanli

    bot.bm25_search = FakeBM25()
    results = bot.hybrid_search("Derse devam zorunlu mu?", k=5)
    assert [chunk["chunk_id"] for chunk in results] == ["l1", "o1"]
