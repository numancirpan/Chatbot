"""Kota hatasi (HTTP 429): turu dogru okunuyor mu, olcum bosuna denemeden duruyor mu (modelsiz)."""

import json

import pytest

from core.llm import LLMError, quota_kind
from tests import eval_answers
from tests.eval_answers import QuotaExhausted, collect_answers

DAILY_BODY = json.dumps([{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": [
    {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
     "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "35s"},
]}}])
MINUTE_BODY = DAILY_BODY.replace("PerDay", "PerMinute")


def test_quota_kind_reads_gemini_body():
    assert quota_kind(DAILY_BODY) == "gunluk"
    assert quota_kind(MINUTE_BODY) == "dakikalik"
    assert quota_kind({"code": 429, "details": [{"violations": [{"quotaId": "X-PerDay-Y"}]}]}) == "gunluk"
    assert quota_kind("Too Many Requests") == ""
    assert LLMError("x", quota=True, quota_kind="gunluk").quota_kind == "gunluk"


class _Bot:
    model_name = "test-model"


def _fake_ask(failures):
    """failures: soru kimligi -> kota turu; digerleri basariyla cevaplanir."""
    asked = []

    def ask(bot, case):
        asked.append(case["id"])
        row = {"id": case["id"], "flags": [], "answer_seconds": 0.0, "bot_model": bot.model_name}
        if case["id"] in failures:
            row["flags"] = ["llm_unavailable"]
            row["quota_kind"] = failures[case["id"]]
        return row

    return ask, asked


def _cases(n):
    return [{"id": f"q{i}"} for i in range(n)]


def test_stops_after_consecutive_quota_failures(tmp_path, monkeypatch):
    failures = {f"q{i}": "gunluk" for i in range(2, 20)}
    ask, asked = _fake_ask(failures)
    monkeypatch.setattr(eval_answers, "ask_case", ask)
    with pytest.raises(QuotaExhausted) as info:
        collect_answers(_Bot(), _cases(20), tmp_path / "p.jsonl", retries=2, retry_wait=0, stop_after_quota=5)
    assert info.value.kind == "gunluk"
    assert asked == [f"q{i}" for i in range(7)]  # 2 basarili + 5 kota hatasi, sonra durdu
    assert "GUNLUK" in str(info.value)
    assert len((tmp_path / "p.jsonl").read_text(encoding="utf-8").splitlines()) == 7  # kaldigi yer kayitli


def test_scattered_quota_failures_do_not_stop(tmp_path, monkeypatch):
    failures = {"q1": "dakikalik", "q3": "dakikalik", "q5": "dakikalik"}
    ask, asked = _fake_ask(failures)
    monkeypatch.setattr(eval_answers, "ask_case", ask)
    rows = collect_answers(_Bot(), _cases(8), tmp_path / "p.jsonl", retries=0, stop_after_quota=3)
    assert len(rows) == 8


def test_daily_quota_skips_retry_rounds(tmp_path, monkeypatch):
    failures = {"q2": "gunluk"}
    ask, asked = _fake_ask(failures)
    monkeypatch.setattr(eval_answers, "ask_case", ask)
    collect_answers(_Bot(), _cases(4), tmp_path / "p.jsonl", retries=2, retry_wait=0, stop_after_quota=5)
    assert asked == ["q0", "q1", "q2", "q3"]  # gunluk kotada yeniden deneme turu yok


def test_stop_disabled_with_zero(tmp_path, monkeypatch):
    failures = {f"q{i}": "gunluk" for i in range(10)}
    ask, asked = _fake_ask(failures)
    monkeypatch.setattr(eval_answers, "ask_case", ask)
    rows = collect_answers(_Bot(), _cases(10), tmp_path / "p.jsonl", retries=0, stop_after_quota=0)
    assert len(rows) == 10


def test_daily_quota_is_not_retried(monkeypatch):
    """Gunluk kota dolunca istemci ayni istekte yeniden denemez; hata turu tasinir."""
    import requests

    from core import llm
    from tests.test_llm import FakeResponse

    calls = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append(k) or FakeResponse({}, status=429, text=DAILY_BODY))
    with pytest.raises(llm.LLMError, match="gunluk kota") as info:
        llm.OpenAICompatibleProvider("https://api.test/v1", "k").generate_json("m", "istem", {})
    assert len(calls) == 1
    assert info.value.quota and info.value.quota_kind == "gunluk"


def test_resume_reasks_quota_failures(tmp_path, monkeypatch):
    """Kota dolunca durup ertesi gun ayni kayitla surdurulen kosu, kota hatasi alan sorulari yeniden sorar."""
    partial = tmp_path / "p.jsonl"
    failures = {f"q{i}": "gunluk" for i in range(2, 10)}
    ask, asked = _fake_ask(failures)
    monkeypatch.setattr(eval_answers, "ask_case", ask)
    with pytest.raises(QuotaExhausted):
        collect_answers(_Bot(), _cases(10), partial, retries=2, retry_wait=0, stop_after_quota=5)

    ask, asked = _fake_ask({})  # kota yenilendi
    monkeypatch.setattr(eval_answers, "ask_case", ask)
    rows = collect_answers(_Bot(), _cases(10), partial, retries=2, retry_wait=0, stop_after_quota=5)
    assert asked == [f"q{i}" for i in range(2, 10)]  # q0, q1 kayitli; kota alanlar yeniden soruldu
    assert len(rows) == 10 and not any(r["flags"] for r in rows)
