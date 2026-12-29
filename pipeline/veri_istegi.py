"""Bilgisayardaki bekcinin (tests/hakem_bekci.py) veri cekme isi: istek dalindaki listeyi ceker, sonucu gonderir.

Neden: universitenin belge sunucusu yalniz ev agindan aciliyor. Her bolum icin komut calistirmak gerekiyordu;
artik istek GitHub'a konur, acik duran bekci ceker ve veriyi ayri dala gonderir. main'e hicbir sey yazilmaz.

Istek: veri-istek/<ad> dalinda iki dosya
  data/veri_istegi.json      {"bolumler": ["endustri_muhendisligi", ...]}
  data/bolum_kaynaklari.json cekilecek kaynaklarin listesi
Sonuc: veri/<ad> dali. O dal varsa istek yapilmis sayilir.

Elle: python pipeline/veri_istegi.py bulundugu klasordeki listenin hepsini ceker ve veri/elle-<tarih> dalina yollar.

Her bolum ayri islem olarak cekilir: birinin hatasi ya da takilmasi otekileri durdurmaz. Elle calistirmada
sonuc her bolumden sonra gonderilir; bilgisayar kapanirsa o ana kadar cekilenler GitHub'da kalir.

Guvenlik: istekten yalniz bu iki dosya VERI olarak okunur. Calisan kod her zaman main'dekidir (Numan'in
birlestirdigi); istek dalindaki kod calismaz. Adresler pipeline/veri_guvenlik.py ile denetlenir: yalniz
duzce.edu.tr, robots.txt'ye uyarak. Cekme ayri bir klasorde yapilir, acik dal ve dosyalar degismez.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.bolum_cek import NOT_CHUNKED  # noqa: E402
from pipeline.veri_guvenlik import check_departments  # noqa: E402

REQUEST_PREFIX, RESULT_PREFIX = "veri-istek/", "veri/"
REQUEST_FILE, LIST_FILE = "data/veri_istegi.json", "data/bolum_kaynaklari.json"
RESULT_FILES = ("data/knowledge_base.json", "data/chunks.json", "data/belge_etiketleri.json", LIST_FILE)
UNIT_TIME_LIMIT = 30 * 60  # bir bolum icin; takilan dosya obur bolumleri bekletmesin
PUSH_ATTEMPTS, PUSH_WAIT = 3, 20
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{2,60}$")


def waiting(branches: set, done: set) -> List[str]:
    """Sonucu henuz gonderilmemis istek dallari; adi beklenen bicimde olmayan dal dikkate alinmaz."""
    names = {branch.removeprefix(REQUEST_PREFIX) for branch in branches if branch.startswith(REQUEST_PREFIX)}
    return [REQUEST_PREFIX + name for name in sorted(names) if _NAME.match(name) and RESULT_PREFIX + name not in done]


def read_request(request, listing) -> List[str]:
    """Istekteki bolumler; istek ya da liste kurallara uymuyorsa ValueError."""
    units = request.get("bolumler") if isinstance(request, dict) else None
    departments = all_lists(listing)
    problems = check_departments(departments)
    if problems:
        raise ValueError("; ".join(problems[:5]))
    if not isinstance(units, list) or not units or not all(isinstance(unit, str) and unit in departments for unit in units):
        raise ValueError("istenen bolum listede yok")
    return list(dict.fromkeys(units))


def all_lists(listing) -> Dict:
    """Bolumlerin ve universite geneli kaynaklarin ("genel") listesi bir arada; bicimi check_departments denetler."""
    if not isinstance(listing, dict) or not isinstance(listing.get("bolumler"), dict):
        return {}
    general = listing.get("genel", {})
    return {**listing["bolumler"], **general} if isinstance(general, dict) else {}


def fetch_units(units: List[str], folder: Path, output=None, after=None) -> Tuple[List[str], List[str]]:
    """Bolumleri tek tek, ayri islemlerde ceker. Donus: (alinanlar, alinamayanlar). after: her basarili bolumden sonra."""
    taken, failed = [], []
    for unit in units:
        try:
            code = subprocess.run([sys.executable, "pipeline/bolum_cek.py", unit], cwd=folder, stdout=output,
                                  stderr=subprocess.STDOUT if output else None, timeout=UNIT_TIME_LIMIT).returncode
        except subprocess.TimeoutExpired:
            code = "sure asimi"
        if code == NOT_CHUNKED:
            print(f"UYARI {unit}: belgeler alindi ama parcalar yenilenemedi (pipeline/smart_chunker.py).")
        elif code:
            print(f"UYARI {unit} cekilemedi ({code}); oteki bolumlerle devam.")
            failed.append(unit)
            continue
        taken.append(unit)
        if after:
            after(taken)
    return taken, failed


def run_request(branch: str, git, work_dir: Path, push_files) -> Dict[str, int]:
    """Istegi yapar. git ve push_files bekcinin islevleridir. Donus: bolum -> alinan kaynak sayisi."""
    name = branch.removeprefix(REQUEST_PREFIX)
    git("fetch", "-q", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}", "+refs/heads/main:refs/remotes/origin/main")
    texts = {path: git("show", f"origin/{branch}:{path}").decode("utf-8") for path in (REQUEST_FILE, LIST_FILE)}
    units = read_request(json.loads(texts[REQUEST_FILE]), json.loads(texts[LIST_FILE]))

    folder = work_dir / "veri-klasoru"
    remove_folder(folder, git)
    git("worktree", "add", "-q", "--force", "--detach", str(folder), "origin/main")
    try:
        (folder / LIST_FILE).write_text(texts[LIST_FILE], encoding="utf-8", newline="\n")
        log = work_dir / f"veri-{name}.txt"
        with log.open("w", encoding="utf-8") as output:
            taken, _ = fetch_units(units, folder, output)
        if not taken:
            raise ValueError(f"veri cekilemedi; ayrinti {log.name} dosyasinda")
        files = _results(folder, taken)
        push_files(RESULT_PREFIX + name, "origin/main", files, f"Veri: {', '.join(taken)}\n")
        return {unit: _taken(files.get(_report(unit), "")) for unit in units}
    finally:
        remove_folder(folder, git)


def fetch_here(folder: Path, git, work_dir: Path, push_files) -> Tuple[str, List[str]]:
    """Elle calistirma: bulundugu klasordeki listenin hepsini ceker, sonucu veri/elle-<tarih> dalina yollar.

    Hazirlik dali ayri bir klasore (git worktree) acilip oradan calistirilir; hakem penceresinin klasoru, acik
    dali ve index'i kullanilmaz. Cikti ekrana yazilir. Donus: (dal, alinamayan bolumler)."""
    listing = json.loads((folder / LIST_FILE).read_text(encoding="utf-8"))
    units = read_request({"bolumler": [*sorted(listing["bolumler"]), *sorted(listing.get("genel", {}))]}, listing)
    work_dir.mkdir(parents=True, exist_ok=True)
    branch = f"{RESULT_PREFIX}elle-{datetime.now():%Y%m%d-%H%M}"
    sent = {"base": git("rev-parse", "HEAD").decode().strip(), "units": 0}

    def send(taken: List[str]) -> None:
        """Dosyalar birikimlidir: bir gonderim olmazsa sonraki onu da tasir."""
        try:  # onceki gonderim GitHub'a ulasmissa onun ustune yazilir
            git("fetch", "-q", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}")
            sent["base"] = f"origin/{branch}"
        except (RuntimeError, OSError):
            pass
        try:
            push_files(branch, sent["base"], _results(folder, taken), f"Veri: {', '.join(taken)}\n")
        except (RuntimeError, OSError) as exc:
            print(f"UYARI gonderilemedi, yeniden denenecek: {str(exc)[:200]}")
            return
        sent["units"] = len(taken)
        print(f"GitHub'a gonderildi: {len(taken)}/{len(units)}")

    taken, failed = fetch_units(units, folder, after=send)
    if not taken:
        raise ValueError("veri cekilemedi, hicbir sey gonderilmedi")
    for _ in range(PUSH_ATTEMPTS):
        if sent["units"] == len(taken):
            return branch, failed
        time.sleep(PUSH_WAIT)
        send(taken)
    if sent["units"] == len(taken):
        return branch, failed
    raise ValueError(f"veri cekildi ama GitHub'a gonderilemedi; dosyalar {folder / 'data'} klasorunde duruyor")


def _report(unit: str) -> str:
    return f"data/reports/bolum_{unit}.md"


def _results(folder: Path, units: List[str]) -> Dict[str, str]:
    paths = (*RESULT_FILES, *map(_report, units))
    return {path: (folder / path).read_text(encoding="utf-8") for path in paths if (folder / path).exists()}


def _taken(report: str) -> int:
    match = re.search(r"alınan (\d+)", report)
    return int(match.group(1)) if match else 0


def remove_folder(folder: Path, git) -> None:
    """Yalniz bu isin actigi klasoru kaldirir (var/hakem/veri-klasoru)."""
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)
    git("worktree", "prune")


def main() -> int:
    from tests import hakem_bekci

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        branch, failed = fetch_here(ROOT, hakem_bekci.git, hakem_bekci.WORK_DIR, hakem_bekci.push_files)
    except (hakem_bekci.HakemError, ValueError, OSError) as exc:
        print(f"\nDURDU: {exc}")
        return 1
    print(f"\nBITTI. Veri gonderildi: {branch}")
    if failed:
        print(f"Alinamayan bolumler: {', '.join(failed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
