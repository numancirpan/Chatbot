"""Bu sabahki duyuru taramasi baslamadiysa baslatir: sabah-taramasi dalina bugunun saatini yazan bir commit gonderir.

    python pipeline/sabah_istegi.py

Neden: GitHub'in zamanlanmis isleri saatlerce gecikebiliyor ya da hic baslamiyor (31 Aralik 2026 sabahi uc saatin
ucu de baslamadi). Dala gonderim ise hemen is baslatir (.github/workflows/sabah-baslat.yml). Acik duran hakem penceresi
bunu kendiliginden yapar (tests/hakem_bekci.py); tarama bu sabah zaten yapildiysa hicbir sey gondermez.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_BRANCH, START_BRANCH = "duyuru-verisi", "sabah-taramasi"
START_FILE = "son-istek.txt"
TURKEY = timezone(timedelta(hours=3))  # yaz saati yok; Windows'ta saat dilimi listesi bulunmayabilir
MORNING = 5  # bu saatten once yapilan okuma onceki gunun sayilir
GRACE = 7  # bu saate kadar GitHub'in kendi saatine firsat verilir
EARLY, DONE, SENT = "erken", "yapilmis", "gonderildi"


def this_morning(read: str, now: datetime) -> bool:
    """read (ISO) bugun saat 05.00'ten sonra mi? Gece yarisindaki okuma sabah taramasinin yerini tutmaz."""
    start = now.astimezone(TURKEY).replace(hour=MORNING, minute=0, second=0, microsecond=0)
    return bool(read) and datetime.fromisoformat(read) >= start


def request_scan(git, push_files, branches: Set[str], now: datetime) -> str:
    """Gerekliyse istegi gonderir. git ve push_files bekcinin islevleridir. Donus: EARLY, DONE ya da SENT."""
    now = now.astimezone(TURKEY)
    if now.hour < GRACE:
        return EARLY
    git("fetch", "-q", "origin", f"+refs/heads/{DATA_BRANCH}:refs/remotes/origin/{DATA_BRANCH}", "+refs/heads/main:refs/remotes/origin/main")
    sites = json.loads(git("show", f"origin/{DATA_BRANCH}:duyurular.json").decode("utf-8")).get("siteler", [])
    # Is calisip siteleri acamamis da olabilir; okunan site sayisina bakilir.
    if sum(this_morning(site.get("son_okuma", ""), now) for site in sites) * 2 > len(sites):
        return DONE
    base = "origin/main"
    if START_BRANCH in branches:
        git("fetch", "-q", "origin", f"+refs/heads/{START_BRANCH}:refs/remotes/origin/{START_BRANCH}")
        base = f"origin/{START_BRANCH}"
    push_files(START_BRANCH, base, {START_FILE: f"{now:%Y-%m-%d %H:%M}\n"}, f"Sabah taramasi istegi: {now:%d.%m.%Y %H.%M}\n")
    return SENT


def main() -> int:
    from tests import hakem_bekci

    hakem_bekci.WORK_DIR.mkdir(parents=True, exist_ok=True)
    result = request_scan(hakem_bekci.git, hakem_bekci.push_files, hakem_bekci.remote_branches(START_BRANCH), datetime.now(TURKEY))
    print({SENT: "Tarama istendi.", DONE: "Gerek yok, tarama bu sabah yapilmis.", EARLY: "Saat daha erken."}[result])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
