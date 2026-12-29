"""Butun belge okuma: bulunan parcalar belge belge toplanir, hicbiri kaybolmaz, sinirlar asilmaz (modelsiz)."""

import re

import pytest

from core import settings
from core.whole_documents import GAP, DocumentIndex, build_documents, shorten_for_judge

QUESTION = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"


def chunk(url, madde, text, **extra):
    return {"source_url": url, "source_title": f"Belge {url}", "madde_no": madde, "content": text, **extra}


def build(chunks, hits, documents=6, per_document=1000, total=5000, **kwargs):
    return build_documents(DocumentIndex(chunks), hits, documents, per_document, total, **kwargs)


def test_short_document_is_whole_and_in_text_order():
    chunks = [chunk("a", "1", "MADDE 1 amaç"), chunk("a", "2", "MADDE 2 süre"), chunk("a", "3", "MADDE 3 istisna"), chunk("b", "1", "B metni")]
    items = build(chunks, [2, 3, 0])
    assert [item["source_url"] for item in items] == ["a", "b"]  # belgenin ilk goruldugu sira
    assert items[0]["content"] == "MADDE 1 amaç\nMADDE 2 süre\nMADDE 3 istisna"
    assert GAP not in items[0]["content"]


def test_long_document_gives_hit_madde_whole_with_neighbours():
    chunks = [chunk("a", str(n), f"MADDE {n} " + "x" * 90) for n in range(1, 21)]
    chunks[10:11] = [chunk("a", "11", "MADDE 11 ilk yarı"), chunk("a", "11", "ikinci yarı istisna", baglam="Madde 11 – Süre")]
    text = build(chunks, [11], per_document=400)[0]["content"]
    assert re.findall(r"MADDE (\d+)", text) == ["10", "11", "12"]
    assert "ilk yarı\nikinci yarı istisna" in text  # maddenin iki yarisi arka arkaya
    assert text.startswith(GAP) and text.endswith(GAP) and len(text) < 500


def test_part_after_a_gap_says_which_madde_it_belongs_to():
    chunks = [chunk("a", "5", "y" * 300), chunk("a", "5", "devam cümlesi", baglam="Madde 5 – Devam"), chunk("a", "6", "z" * 300)]
    text = build(chunks, [1], per_document=100)[0]["content"]
    assert text == f"{GAP}\nBölüm: Madde 5 – Devam\ndevam cümlesi\n{GAP}"


def test_limits_hold_and_no_found_chunk_is_lost():
    chunks = [chunk(f"d{d}", str(n), f"d{d}m{n} " + "x" * 100) for d in range(8) for n in range(1, 8)]
    hits = [d * 7 + 3 for d in range(8)]
    items = build(chunks, hits, documents=2, per_document=2000, total=2500)
    assert len(items) == 8
    for index, item in zip(hits, items):
        assert chunks[index]["content"].split()[0] in item["content"]
    assert [GAP in item["content"] for item in items] == [False, False] + [True] * 6
    assert sum(len(re.sub(r"\[\.\.\.\]|\n", "", item["content"])) for item in items) <= 2500


def test_parts_kept_in_another_copy_return_to_their_place():
    chunks = [
        chunk("a", "1", "MADDE 1"), chunk("a", "4", "MADDE 4"),
        chunk("b", "2", "MADDE 2", alt_urls=["a"]), chunk("b", "3", "MADDE 3", alt_urls=["a"]), chunk("b", "9", "MADDE 9 yalnız b"),
    ]
    item = build(chunks, [0])[0]
    assert item["content"] == "MADDE 1\nMADDE 2\nMADDE 3\nMADDE 4"
    assert "alt_urls" not in item  # "a" zaten kendi adresi


def test_hidden_part_is_not_added():
    chunks = [chunk("a", "1", "bir"), chunk("a", "2", "gizli", gizli=True)]
    assert "gizli" not in build(chunks, [0], hidden=lambda c: c.get("gizli", False))[0]["content"]


def test_judge_text_keeps_cited_documents_and_numbers():
    items = [{"source_url": str(n), "content": str(n) * 100} for n in range(1, 5)]
    assert shorten_for_judge(items, [3], 400) == items
    short = shorten_for_judge(items, [3], 220)
    assert [item["content"][:5] for item in short] == ["11111", GAP, "33333", GAP]


def _evidence(prompt):
    return prompt.split("KANITLAR:")[1].split("Öğrenci Sorusu:")[0]


@pytest.fixture
def ask(no_models, fake_llm, monkeypatch):
    import core.chatbot as chatbot

    def run(whole):
        monkeypatch.setattr(settings, "WHOLE_DOCUMENTS", whole)
        bot = chatbot.RAGChatbot("bilgisayar_muhendisligi")
        result = bot.chat(QUESTION)
        return bot, result, fake_llm[-1]["prompt"]

    return run


def test_off_by_default():
    assert settings.WHOLE_DOCUMENTS is False


def test_real_data_each_document_once_and_every_chunk_kept(ask):
    off_bot, _, off_prompt = ask(False)
    found = [" ".join(item["content"].split()) for item in off_bot.last_answer_context]
    assert "bir belgedir" not in off_prompt
    bot, result, prompt = ask(True)
    evidence = _evidence(prompt)
    assert "bir belgedir" in prompt
    urls = [item["source_url"] for item in bot.last_answer_context]
    assert len(urls) == len(set(urls)) < len(found)
    assert [int(n) for n in re.findall(r"^\[Kaynak (\d+)\]", evidence, flags=re.MULTILINE)] == list(range(1, len(urls) + 1))
    assert all(text in " ".join(evidence.split()) for text in found)
    assert len(evidence) <= settings.WHOLE_TOTAL_CHARS + 5000
    assert result["kaynaklar"][0]["url"] and result["kaynaklar"][0]["kaynak_no"] == 1


def test_every_model_request_is_counted(monkeypatch):
    from core import llm
    from tests import eval_answers

    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: "cevap")
    eval_answers.count_requests()
    eval_answers.count_requests()  # ikinci cagri iki kez saydirmaz
    before = eval_answers._sent["requests"]
    assert llm.requests.post("adres") == "cevap"
    assert eval_answers._sent["requests"] == before + 1
