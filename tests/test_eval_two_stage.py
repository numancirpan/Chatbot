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
    monkeypatch.setenv("CHATBOT_EVAL_PACE_SECONDS", "0")  # testte sorular arasi bekleme yok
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
    # Hangi arama yoluyla uretildigi dosyada yazar; hakem asamasi bunu rapora tasir.
    assert set(answers["search_setup"]) == {"vector_backend", "reranker"}
    assert answers["search_setup"]["vector_backend"] in {"light", "chroma"}
    assert not (staged / "answer_eval_latest.json").exists()

    assert ev.main(["--judge-file", str(staged / "answer_answers.json"), "--out-dir", str(staged)]) == 0

    one = json.loads((single / "answer_eval_latest.json").read_text(encoding="utf-8"))
    two = json.loads((staged / "answer_eval_latest.json").read_text(encoding="utf-8"))
    assert _comparable(one) == _comparable(two)
    assert two["summary"]["n"] == 3 and two["summary"]["double_verified_rate"] == 1.0
    assert two["summary"]["search_setup"] == answers["search_setup"]


def test_judge_takes_several_files_in_one_command(fakes, tmp_path):
    """Toplu olcum: her dosya kendi raporunu yazar; eksik dosya hakem baslamadan soylenir."""
    ev.main(["--limit", "2", "--answers-only", "--out-dir", str(tmp_path)])
    ev.main(["--limit", "1", "--answers-only", "--cases", "data/heldout_questions.json", "--out-dir", str(tmp_path)])
    files = [str(tmp_path / name) for name in ("answer_answers.json", "heldout_answers.json")]

    assert ev.main(["--judge-file", *files, "--out-dir", str(tmp_path)]) == 0
    counts = {
        name: json.loads((tmp_path / f"{name}_eval_latest.json").read_text(encoding="utf-8"))["summary"]["n"]
        for name in ("answer", "heldout")
    }
    assert counts == {"answer": 2, "heldout": 1}
    with pytest.raises(SystemExit):
        ev.main(["--judge-file", files[0], str(tmp_path / "yok.json"), "--out-dir", str(tmp_path)])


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


def test_unavailable_rows_are_retried_and_error_recorded(no_models, monkeypatch, tmp_path):
    import core.chatbot as chatbot
    from core.llm import LLMError

    failing = RecordingProvider(error=LLMError("3 deneme: kota ya da hiz siniri doldu (HTTP 429)"))
    working = RecordingProvider()
    current = {"provider": failing}
    monkeypatch.setattr(chatbot, "get_provider", lambda: current["provider"])
    monkeypatch.setattr(ev.time, "sleep", lambda seconds: current.update(provider=working) if seconds >= 30 else None)

    cases, _ = ev.load_eval_cases(None)
    cases = [c for c in cases if c["category"] == "devamsizlik"][:2]  # staj sorulari bolum sorusuyla LLM'e gitmeden biter
    rows = ev.collect_answers(chatbot.RAGChatbot(), cases, tmp_path / "p.jsonl", pace=0, retries=1, retry_wait=60)

    assert all("llm_unavailable" not in r["flags"] for r in rows)
    assert all(r.get("retried") == 1 for r in rows)
    assert "llm_error" not in rows[0]
    assert len((tmp_path / "p.jsonl").read_text(encoding="utf-8").splitlines()) == 2

    current["provider"] = failing
    row = ev.ask_case(chatbot.RAGChatbot(), cases[0])
    assert "HTTP 429" in row["llm_error"] and "llm_unavailable" in row["flags"]
    assert row["evidence_hit"] in (True, False)


def test_summary_counts_source_hits_over_answered_rows():
    base = {"grounded": True, "answers_question": True, "behavior_ok": True, "double_verified": True, "category": "x"}
    rows = [
        dict(base, flags=[], source_hit=True, evidence_hit=True),
        dict(base, flags=[], source_hit=False, evidence_hit=True),
        dict(base, flags=["no_answer"], source_hit=False, evidence_hit=False),
        dict(base, flags=["llm_unavailable"], source_hit=False, evidence_hit=True),
    ]
    summary = ev.summarize(rows, "bot", "judge")
    assert summary["source_hit_rate"] == 0.25
    assert summary["answered_with_text"] == 2 and summary["source_hit_rate_answered"] == 0.5
    assert summary["evidence_hit_rate"] == 0.75 and summary["llm_unavailable"] == 1


def test_summary_answered_and_verified_rate():
    # Ikinci hedef: cevaplandi VE ikili dogrulandi. Dogru "bilgiye ulasilamadi" cevabi burada sayilmaz.
    base = {"grounded": True, "behavior_ok": True, "category": "x", "flags": [], "source_hit": None}
    rows = [
        dict(base, answers_question=True, double_verified=True),
        dict(base, answers_question=False, double_verified=True),
        dict(base, answers_question=True, double_verified=False),
        dict(base, answers_question=True, double_verified=True),
    ]
    summary = ev.summarize(rows, "bot", "judge", "bilgisayar_muhendisligi")
    assert summary["answered_verified"] == 2 and summary["answered_verified_rate"] == 0.5
    assert summary["double_verified_rate"] == 0.75  # mevcut oran degismedi
    assert summary["program_scope"] == "bilgisayar_muhendisligi"


def test_summary_skips_questions_without_expected_source():
    """Pilotta tuzak sorunun beklenen kaynagi yok (source_hit None); 27 Ara'da ozet burada cokmustu."""
    base = {"grounded": True, "answers_question": True, "behavior_ok": True, "double_verified": True, "category": "x", "flags": []}
    hit = {"source_hit": True, "evidence_hit": True, "source_hit_copy": True, "evidence_hit_copy": True}
    miss = dict.fromkeys(hit, False)
    unknown = dict.fromkeys(hit)
    for rows in ([hit, miss, unknown], [unknown, hit, miss]):  # ilk satirin kaynaksiz olmasi olcumu gizlemez
        summary = ev.summarize([dict(base, **row) for row in rows], "bot", "judge")
        assert summary["n"] == 3 and summary["double_verified_rate"] == 1
        assert summary["source_hit_rate"] == summary["evidence_hit_rate"] == 0.5
        assert summary["source_hit_copy_rate_answered"] == summary["evidence_hit_copy_rate"] == 0.5
        assert summary["answered_with_text"] == 2
    assert "source_hit_rate" not in ev.summarize([dict(base, **unknown)], "bot", "judge")


def test_judge_results_are_saved_even_if_summary_fails(tmp_path, monkeypatch):
    answers = tmp_path / "pilot_answers.json"
    answers.write_text(json.dumps({"report_name": "pilot", "rows": [{"id": "mk01", "bot_model": "bot"}]}), encoding="utf-8")
    monkeypatch.setattr(ev, "judge_rows", lambda rows, model: [dict(row, double_verified=True) for row in rows])

    def broken(*args, **kwargs):
        raise TypeError("ozet")

    monkeypatch.setattr(ev, "summarize", broken)
    with pytest.raises(TypeError):
        ev.main(["--judge-file", str(answers), "--out-dir", str(tmp_path)])
    saved = json.loads((tmp_path / "pilot_eval_latest.json").read_text(encoding="utf-8"))
    assert saved["rows"][0]["double_verified"] is True
