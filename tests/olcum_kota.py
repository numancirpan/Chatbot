"""Otomatik olcumun gunluk siniri: ayni kota gununde kac k2-answers kosusu Gemini'ye soru sordu?

.github/workflows/k2-answers.yml icindeki "kontrol" isi calistirir. Gemini'nin gunluk hakki Pasifik
saatiyle gece yarisi yenilenir ve canli botla ortaktir; toplu kosu ~150, gunluk hak 500 istek.
Sinir yalniz olcum/** dalina gonderimle baslayan kosulari durdurur, elle baslatmayi durdurmaz;
ama elle baslatilanlar da sayilir.
"""
import json
import os
import urllib.request
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

QUOTA_ZONE = ZoneInfo("America/Los_Angeles")
ANSWER_JOB = "answers"


def quota_day_start(now: datetime) -> datetime:
    local = now.astimezone(QUOTA_ZONE)
    return local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)


def asked_questions(jobs: list) -> bool:
    """Cevap isi atlanmadiysa (suruyor, bitti ya da yarida kaldi) kota harcanmis sayilir."""
    return any(job["name"] == ANSWER_JOB and job.get("conclusion") != "skipped" for job in jobs)


def count_runs(runs: list, jobs_of, current_id: int) -> int:
    return sum(run["id"] != current_id and asked_questions(jobs_of(run["id"])) for run in runs)


def _get(path: str) -> dict:
    request = urllib.request.Request(
        f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/{path}",
        headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main() -> int:
    limit = int(os.environ.get("GUNLUK_SINIR", "2"))
    start = quota_day_start(datetime.now(timezone.utc))
    runs = _get(f"actions/workflows/k2-answers.yml/runs?per_page=50&created=%3E%3D{start:%Y-%m-%dT%H:%M:%SZ}")["workflow_runs"]
    used = count_runs(runs, lambda run_id: _get(f"actions/runs/{run_id}/jobs")["jobs"], int(os.environ["GITHUB_RUN_ID"]))
    allowed = used < limit
    message = f"Bu kota gununde {used} kosu yapildi (sinir {limit}). " + ("Kosu basliyor." if allowed else "Otomatik kosu atlandi; elle baslatilabilir.")
    print(message)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
        fh.write(f"izin={'true' if allowed else 'false'}\n")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
        fh.write(message + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
