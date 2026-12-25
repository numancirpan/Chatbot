"""Bolum secilmemisken tek bir fakultenin belgesinin geri plana alinmasi (modelsiz, yalniz BM25)."""

import pytest

from core.intents import names_unnamed_unit


@pytest.mark.parametrize(
    "title, query, expected",
    [
        ("Düzce Üniversitesi Orman Fakültesi Staj Uygulama Yönergesi", "Sağlık raporu devamsızlığı siler mi?", True),
        ("Düzce Üniversitesi Orman Fakültesi Staj Uygulama Yönergesi", "Orman Fakültesi stajı kaç gün?", False),
        ("D.Ü. Lisans Eğitim-Öğretim ve Sınav Yönetmeliği", "Sağlık raporu devamsızlığı siler mi?", False),
        ("Düzce Üniversitesi Yabancı Diller Yüksekokulu Hazırlık Yönergesi", "Hazırlıkta devamsızlık sınırı?", False),
    ],
)
def test_birim_adi_basliktan(title, query, expected):
    assert names_unnamed_unit({"source_title": title}, query) is expected


@pytest.fixture(scope="module")
def engine():
    import core.chatbot as chatbot

    patch = pytest.MonkeyPatch()
    patch.setattr(chatbot, "ENABLE_RERANKER", False)
    patch.setattr(chatbot.RAGChatbot, "_read_vector_store_count", lambda self: 0)
    yield chatbot.RAGChatbot()
    patch.undo()


def test_genel_soruda_orman_staj_yonergesi_ilk_beste_degil(engine):
    # K2 25 Ara devamsizlik_006: bu belge ilk siradaydi, cevap Orman Fakultesi kurali olarak yazildi.
    titles = [chunk["source_title"] for chunk in engine.new_session("").hybrid_search("Sağlık raporu devamsızlığı siler mi?")]
    assert not any("Orman Fakültesi" in title for title in titles)


def test_soruda_birim_varsa_belgesi_gelir(engine):
    titles = [chunk["source_title"] for chunk in engine.new_session("").hybrid_search("Orman Fakültesi staj süresi kaç gün?")]
    assert any("Orman Fakültesi" in title for title in titles)
