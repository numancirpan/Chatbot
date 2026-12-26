"""Secilen bolum, canlidaki arama yoluyla (BM25 + hafif e5 vektoru, reranker kapali).

tests/test_program_scope.py modelsiz calisir, orada yalniz BM25 vardir. Bu dosyadaki test
gercek vektorleri ister; CI'da "Katman 1 - hafif arama (sunucudaki yol)" adiminda kosar.
"""

import pytest

BM = "bilgisayar_muhendisligi"

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def live_engine():
    import core.chatbot as chatbot

    if chatbot.choose_vector_backend() != "light":
        pytest.skip("canli yol (CHATBOT_VECTOR_BACKEND=light) degil")
    patch = pytest.MonkeyPatch()
    patch.setattr(chatbot, "ENABLE_RERANKER", False)
    engine = chatbot.RAGChatbot()
    engine.enable_reranker = False
    yield engine
    patch.undo()


def test_secilen_bolumun_staj_sayfasi_ilk_bes_sonucta(live_engine):
    results = live_engine.new_session(BM).hybrid_search("Zorunlu staj kaç iş günü?", k=5)
    titles = [chunk["source_title"] for chunk in results]
    assert any("Bilgisayar" in title and "Staj" in title for title in titles), titles
