"""tests/eval_answers.py: iki asamali calistirma (cevaplar bir yerde, hakem baska yerde).

Ag ve model yok: cevap modeli conftest'teki sahte saglayici, hakem sabit karar veren sahte.
Kontrol edilen: --answers-only + --judge-file sonucu, tek komutluk kosuyla ayni rapor.
"""

import json

import pytest

import tests.eval_answers as ev
from tests.conftest import RecordingProvider


class FakeJudge:
    """Her cevaba sabit karar verir; hangi istemleri aldigini kaydeder."""

    def __init__(self):
        self.prompts = []

    def generate_json(self, model, prompt, schema, *, options=None, timeout=None, chat=False):
        self.prompts.append(prompt)
        return json.dumps({"grounded": True, "answers_question": True, "behavior_ok": True, "unsupported": []})

    def unload(self, model):
        return None


@pytest.fixture
def fakes(no_models, monkeypatch):
    import core.chatbot as chatbot

    bot_llm = RecordingProvider()
    judge = FakeJudge()
    monkeypatch.setattr(chatbot, "get_provider", lambda: bot_llm)
    monkeypatch.setattr(ev, "get_provider", lambda: judge)
    return bot_llm, judge


def _comparable(report):
    rows = [{k: v for k, v in r.items() if k != "answer_seconds"} for r in report["rows"]]
    return report["summary"], rows


def test_two_stage_matches_single_run(fakes, tmp_path):
    single, staged = tmp_path / "tek", tmp_path / "iki"

    assert ev.main(["--limit", "3", "--out-dir", str(single)]) == 0
    assert ev.main(["--limit", "3", "--answers-only", "--out-dir", str(staged)]) == 0

    answers = json.loads((staged / "answer_answers.json").read_text(encoding="utf-8"))
    assert answers["report_name"] == "answer" and len(answers["rows"]) == 3
    assert all("grounded" not in r for r in answers["rows"])  # hakem calismadi
    assert not (staged / "answer_eval_latest.json").exists()

    assert ev.main(["--judge-file", str(staged / "answer_answers.json"), "--out-dir", str(staged)]) == 0

    one = json.loads((single / "answer_eval_latest.json").read_text(encoding="utf-8"))
    two = json.loads((staged / "answer_eval_latest.json").read_text(encoding="utf-8"))
    assert _comparable(one) == _comparable(two)
    assert two["summary"]["n"] == 3 and two["summary"]["double_verified_rate"] == 1.0


def test_judge_file_does_not_start_the_bot(fakes, tmp_path, monkeypatch):
    bot_llm, judge = fakes
    ev.main(["--limit", "2", "--answers-only", "--out-dir", str(tmp_path)])
    calls_after_answers = len(bot_llm.calls)

    def boom(*args, **kwargs):
        raise AssertionError("hakem asamasinda bot olusturulmamali")

    monkeypatch.setattr(ev, "RAGChatbot", boom)
    ev.main(["--judge-file", str(tmp_path / "answer_answers.json"), "--out-dir", str(tmp_path)])
    assert len(bot_llm.calls) == calls_after_answers
    assert len(judge.prompts) == 2
    assert "KANITLAR" in judge.prompts[0]


def test_answers_only_and_judge_file_are_exclusive(tmp_path):
    with pytest.raises(SystemExit):
        ev.main(["--answers-only", "--judge-file", str(tmp_path / "x.json")])


def test_english_words_are_not_format_errors_for_english_set():
    answer = "According to the regulation, the internship is 25 working days. Please check the official page."
    assert any(f.startswith("forbidden:") for f in ev.deterministic_flags(answer))
    assert not any(f.startswith("forbidden:") for f in ev.deterministic_flags(answer, allow_english=True))
    # Turkce kapanis Ingilizce sette de hata
    assert "forbidden:saygilarimla" in ev.deterministic_flags("Staj 25 is gunudur. Saygilarimla", allow_english=True)


def test_english_set_is_valid():
    data = json.loads((ev.ROOT / "data" / "english_questions.json").read_text(encoding="utf-8"))
    golden = {c["id"]: c for c in json.loads((ev.ROOT / "data" / "golden_questions.json").read_text(encoding="utf-8"))}
    assert len(data["cases"]) >= 30
    for case in data["cases"]:
        assert case["behavior"] in data["behaviors"]
        assert len(case["turns"]) == 1 and case["turns"][0].strip()
        assert golden[case["golden_id"]]["source_url"] == case["source_url"]
