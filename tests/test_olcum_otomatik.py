"""Olcum dalina gonderimle baslayan k2-answers: tetikleyici, izinler ve gunluk sinir (agsiz)."""
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tests import olcum_kota

yaml = pytest.importorskip("yaml")
TEXT = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "k2-answers.yml").read_text(encoding="utf-8")
WORKFLOW = yaml.safe_load(TEXT)
TRIGGERS = WORKFLOW[True]  # YAML 1.1 "on" anahtarini True okur


def test_only_measurement_branches_and_manual_start():
    assert set(TRIGGERS) == {"push", "workflow_dispatch"}  # pull_request yok: fork PR'i anahtara ulasamaz
    assert TRIGGERS["push"] == {"branches": ["olcum/**"]}
    assert "contains(github.event.head_commit.message, '[olcum]')" in WORKFLOW["jobs"]["kontrol"]["if"]


def test_write_permission_and_key_never_meet():
    assert WORKFLOW["permissions"] == {"contents": "read"}
    jobs = WORKFLOW["jobs"]
    writers = [name for name, job in jobs.items() if "write" in str(job.get("permissions", ""))]
    assert writers == ["kaydet"]
    assert "secrets." not in str(jobs["kaydet"])
    assert "checkout" not in str([s.get("uses") for s in jobs["kaydet"]["steps"]])  # repodaki kodu calistirmaz


def test_push_defaults_are_the_live_settings():
    env = WORKFLOW["env"]
    assert env["CASES"].endswith("|| 'toplu' }}")
    assert env["MODEL"].endswith("|| 'gemini-3.5-flash-lite' }}")
    assert env["ARAMA"].endswith("|| 'canli' }}")
    assert env["PARCA"].endswith("|| '20' }}")
    assert env["LIMIT"].endswith("|| 0 }}")


@pytest.mark.parametrize("now,expected", [
    ("2026-12-28T08:05:00", "2026-12-28T08:00:00"),  # Istanbul 11.05: yeni kota gunu
    ("2026-12-28T07:55:00", "2026-12-27T08:00:00"),  # Istanbul 10.55: hala onceki gun
    ("2027-07-01T07:30:00", "2027-07-01T07:00:00"),  # yaz saati: Istanbul 10.00
])
def test_quota_day_starts_at_pacific_midnight(now, expected):
    start = olcum_kota.quota_day_start(datetime.fromisoformat(now).replace(tzinfo=timezone.utc))
    assert start == datetime.fromisoformat(expected).replace(tzinfo=timezone.utc)


def test_skipped_and_current_runs_do_not_count():
    jobs = {
        1: [{"name": "kontrol", "conclusion": "success"}, {"name": "answers", "conclusion": "success"}],
        2: [{"name": "answers", "conclusion": "failure"}],
        3: [{"name": "answers", "conclusion": None}],
        4: [{"name": "kontrol", "conclusion": "success"}, {"name": "answers", "conclusion": "skipped"}],
        5: [{"name": "kontrol", "conclusion": None}],
        9: [{"name": "answers", "conclusion": None}],
    }
    assert olcum_kota.count_runs([{"id": i} for i in jobs], jobs.get, current_id=9) == 3


def test_whole_documents_slow_down_for_the_token_limit():
    env = WORKFLOW["env"]
    assert "[butun-belge]" in env["BUTUN_BELGE"] and env["BUTUN_BELGE"].endswith("|| '0' }}")
    assert "[ingilizce]" in env["INGILIZCE_EKLE"] and env["INGILIZCE_EKLE"].endswith("|| '0' }}")
    step = next(s for s in WORKFLOW["jobs"]["answers"]["steps"] if s.get("name") == "Cevaplari uret (Gemini)")
    assert step["env"]["CHATBOT_WHOLE_DOCUMENTS"] == "${{ env.BUTUN_BELGE }}"
    assert step["env"]["CHATBOT_LLM_RPM"] == "${{ env.BUTUN_BELGE == '1' && '9' || '12' }}"
