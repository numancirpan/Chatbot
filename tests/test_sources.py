"""Kaynak gosterimi: kaynaklar LLM'in [Kaynak n] atiflarindan gelir, kuralla siralanmaz."""

import json

import pytest

from core.chatbot import NO_ANSWER_TEXT, RAGChatbot, extract_cited_indexes


def test_extract_cited_indexes_order_and_dedup():
    raw = json.dumps({"alinti": ["Birinci cumle. [Kaynak 3]", "Ikinci cumle. [kaynak 1]"], "cevap": "x"})
    assert extract_cited_indexes(raw, "Cevap [Kaynak 1] ve [Kaynak 4].") == [3, 1, 4]


def test_extract_cited_indexes_without_json():
    assert extract_cited_indexes("bicimsiz [Kaynak 2]", "") == [2]
    assert extract_cited_indexes(json.dumps({"alinti": [], "cevap": "y"}), "atif yok") == []


def _evidence(n):
    return [
        {"source_url": f"https://ornek.edu.tr/belge-{i}", "kategori": "mevzuat", "content": f"icerik {i}", "source_title": f"Belge {i}"}
        for i in range(1, n + 1)
    ]


@pytest.fixture
def bot():
    # _format_sources yalnizca son atiflari ve kaynak basligini kullanir; tam motor kurmaya gerek yok.
    instance = RAGChatbot.__new__(RAGChatbot)
    instance.last_cited_indexes = []
    return instance


def test_sources_follow_citations(bot):
    evidence = _evidence(5)
    bot.last_cited_indexes = [4, 2, 9]  # 9 yok: yok sayilir
    sources = bot._format_sources(evidence, "Sayın öğrencimiz, cevap [Kaynak 4] [Kaynak 2].")
    assert [s["url"] for s in sources] == ["https://ornek.edu.tr/belge-4", "https://ornek.edu.tr/belge-2"]
    assert [s["kaynak_no"] for s in sources] == [4, 2]


def test_same_url_is_listed_once(bot):
    evidence = _evidence(3)
    evidence[2]["source_url"] = evidence[0]["source_url"] + "/"
    bot.last_cited_indexes = [1, 3, 2]
    assert [s["kaynak_no"] for s in bot._format_sources(evidence, "cevap")] == [1, 2]


def test_without_citations_top_evidence_is_shown(bot):
    sources = bot._format_sources(_evidence(7), "Şu anda dil modeline ulaşılamıyor.", limit=3)
    assert [s["kaynak_no"] for s in sources] == [1, 2, 3]


def test_no_answer_has_no_sources(bot):
    bot.last_cited_indexes = [1]
    assert bot._format_sources(_evidence(2), f"Sayın öğrencimiz,\n{NO_ANSWER_TEXT}") == []


def test_summary_keeps_citation_numbers(bot):
    sources = [{"baslik": "Staj Yönergesi", "kaynak_no": 4}, {"baslik": "Akademik Takvim", "kaynak_no": 2}]
    text = bot._attach_source_summary("Cevap [Kaynak 4].", sources)
    assert text.endswith("Dayanak: [Kaynak 4] Staj Yönergesi; [Kaynak 2] Akademik Takvim")


def test_chat_lists_only_cited_source(no_models, monkeypatch):
    import core.chatbot as chatbot
    from tests.conftest import RecordingProvider

    provider = RecordingProvider(answer={"alinti": ["Bir cumle. [Kaynak 2]"], "cevap": "Sayın öğrencimiz, kısa cevap [Kaynak 2]."})
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    bot = chatbot.RAGChatbot()
    result = bot.chat("Yaz okulunda en fazla kaç AKTS ders alınabilir?")
    assert len(result["kaynaklar"]) == 1
    assert result["kaynaklar"][0]["kaynak_no"] == 2
    # Kullaniciya belgenin guncel adresi gosterilir (eski cdn adresi content adresine cevrilir)
    from core.doc_urls import current_document_url

    assert result["kaynaklar"][0]["url"] == current_document_url(bot.last_answer_context[1]["source_url"])


def test_kaynak_adi_parcanin_kendi_basligi():
    from core.chatbot import RAGChatbot

    chunk = {
        "source_title": "Düzce Üniversitesi Çift Anadal Programı Yönergesi",
        "source_url": "https://content.duzce.edu.tr/file/x",
        "content": "Öğrenci transkriptinde çift anadal dersleri ayrıca gösterilir.",
        "kategori": "cap_yandal",
    }
    assert RAGChatbot._source_title(None, chunk) == "Düzce Üniversitesi Çift Anadal Programı Yönergesi"
    assert RAGChatbot._source_title(None, dict(chunk, source_title="")) == "Öğrenci Belgesi ve Transkript İşlemleri"
