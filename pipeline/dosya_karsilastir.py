"""Bilgisayardaki bekcinin (tests/hakem_bekci.py) dosya karsilastirma isi.

Neden: universitenin belge sunucusu (content.duzce.edu.tr) GitHub'dan acilmiyor. Bir dosya ayni adreste degisirse bunu
yalniz ev agindaki bilgisayar gorebilir. Pencere aciksa sinav ve ders programi dosyalari gunde bir, butun dosyalar
haftada bir yeniden okunur (final haftasinda programlar ogleden sonra bir kez daha); sonuc kaynak-dosya dalina konur, soruyu GitHub'daki tarama sorar.

Karsilastirmayi main'deki kod yapar (pipeline/kaynak_karsilastir.py, ayri klasorde); acik dal ve dosyalar degismez.
Bilgisayar kapanirsa is yarim sayilir ve sonraki acilista bastan yapilir.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict

from pipeline.sabah_istegi import round_start, second_round
from pipeline.veri_istegi import remove_folder

RESULT_BRANCH = "kaynak-dosya"
PROGRAM, ALL = "program", "dosya"
EVERY = {ALL: timedelta(days=7), PROGRAM: timedelta(hours=20)}  # her gun ayni saatte acilan bilgisayar da yetissin
RETRY = timedelta(hours=2)
TIME_LIMIT = {ALL: 90 * 60, PROGRAM: 15 * 60}
TIMES_FILE = "karsilastirma.json"


def _times(work_dir: Path) -> Dict[str, str]:
    path = work_dir / TIMES_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def due(work_dir: Path, now: datetime) -> str:
    """Sirasi gelen kapsam ("dosya", "program") ya da bos. Haftalik okuma gunlugu de kapsar."""
    times = _times(work_dir)
    if times.get("hata") and now - datetime.fromisoformat(times["hata"]) < RETRY:
        return ""
    for scope, every in EVERY.items():
        if scope not in times or now - datetime.fromisoformat(times[scope]) >= every:
            return scope
    if second_round(now) and datetime.fromisoformat(times[PROGRAM]).astimezone() < round_start(now):
        return PROGRAM
    return ""


def _save(work_dir: Path, changes: Dict[str, str]) -> None:
    times = {**_times(work_dir), **changes}
    (work_dir / TIMES_FILE).write_text(json.dumps(times), encoding="utf-8")


def run(scope: str, git, work_dir: Path, push_files, branch_exists: bool, now: datetime) -> Dict[str, int]:
    """Karsilastirir ve sonucu gonderir. git ve push_files bekcinin islevleridir. Donus: durum -> kaynak sayisi."""
    _save(work_dir, {"hata": now.isoformat()})  # basarinca silinir; hata olursa hemen yeniden denenmez
    folder = work_dir / "karsilastirma-klasoru"
    result = work_dir / f"karsilastirma-{scope}.json"
    git("fetch", "-q", "origin", "+refs/heads/main:refs/remotes/origin/main")
    remove_folder(folder, git)
    git("worktree", "add", "-q", "--force", "--detach", str(folder), "origin/main")
    try:
        log = work_dir / f"karsilastirma-{scope}.txt"
        with log.open("w", encoding="utf-8") as output:
            code = subprocess.run([sys.executable, "pipeline/kaynak_karsilastir.py", scope, str(result)], cwd=folder, stdout=output,
                                  stderr=subprocess.STDOUT, timeout=TIME_LIMIT[scope]).returncode
        if code:
            raise ValueError(f"dosyalar karsilastirilamadi; ayrinti {log.name} dosyasinda")
    finally:
        remove_folder(folder, git)
    text = result.read_text(encoding="utf-8")
    counts: Dict[str, int] = {}
    for item in json.loads(text)["sonuc"].values():
        counts[item["durum"]] = counts.get(item["durum"], 0) + 1
    if counts.get("acilamadi", 0) * 2 > sum(counts.values()):
        raise ValueError("dosyalarin cogu acilmadi, internet ya da universite sunucusu sorunlu; sonra yeniden denenecek")
    if branch_exists:
        git("fetch", "-q", "origin", f"+refs/heads/{RESULT_BRANCH}:refs/remotes/origin/{RESULT_BRANCH}")
    push_files(RESULT_BRANCH, f"origin/{RESULT_BRANCH}" if branch_exists else None, {f"{scope}.json": text}, f"Karsilastirma: {scope}\n")
    _save(work_dir, {"hata": "", scope: now.isoformat(), **({PROGRAM: now.isoformat()} if scope == ALL else {})})
    return counts
