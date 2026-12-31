"""Sabah taramasi GitHub'in saatine bagli kalmasin: baslamadiysa bekci baslatir, yapildiysa dokunmaz."""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from pipeline import sabah_istegi
from pipeline.sabah_istegi import DONE, EARLY, SENT, TURKEY, request_scan, this_morning
from tests import hakem_bekci

NOW = datetime(2026, 12, 31, 8, 30, tzinfo=TURKEY)
WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def _run(reads, now=NOW, branches=frozenset()):
    pushed = []
    data = json.dumps({"siteler": [{"son_okuma": read} for read in reads]}).encode()
    result = request_scan(lambda *args, **_: data if args[0] == "show" else b"", lambda *args: pushed.append(args), set(branches), now)
    return result, pushed


def test_gece_yarisi_okumasi_sabah_taramasi_sayilmaz():
    assert not this_morning("2026-12-30T21:27:53+00:00", NOW)  # 00.27
    assert this_morning("2026-12-31T03:20:00+00:00", NOW) and not this_morning("", NOW)


def test_baslamayan_tarama_baslatilir():
    result, pushed = _run(["2026-12-30T21:27:53+00:00"] * 9)
    assert result == SENT and pushed[0][:2] == ("sabah-taramasi", "origin/main")
    assert pushed[0][2] == {"son-istek.txt": "2026-12-31 08:30\n"}
    assert _run([""] * 9, branches={"sabah-taramasi"})[1][0][1] == "origin/sabah-taramasi"  # dal varsa ustune eklenir


@pytest.mark.parametrize("reads, now, expected", [
    (["2026-12-31T03:20:00+00:00"] * 8 + [""], NOW, DONE),  # bir site acilmadi: saat basi denemelere kalir
    ([""] * 9, NOW.replace(hour=6), EARLY),
])
def test_gerek_yoksa_dokunulmaz(reads, now, expected):
    assert _run(reads, now) == (expected, [])


def test_bekci_ayni_gun_surekli_sormaz(monkeypatch):
    results = [SENT, DONE]
    monkeypatch.setattr(hakem_bekci, "remote_branches", lambda pattern: set())
    monkeypatch.setattr(sabah_istegi, "request_scan", lambda *args: results.pop(0))
    asked = {}
    hakem_bekci.start_morning_scan(asked)
    hakem_bekci.start_morning_scan(asked)  # bir saat dolmadi
    assert results == [DONE]
    asked["son"] -= timedelta(hours=2)
    hakem_bekci.start_morning_scan(asked)
    hakem_bekci.start_morning_scan(asked)  # bitti; liste bos olsa da sorulmaz
    assert not results


def test_yedek_dugme_main_deki_taramayi_baslatir():
    button = (WORKFLOWS / "sabah-baslat.yml").read_text(encoding="utf-8")
    scan = (WORKFLOWS / "duyuru-tarama.yml").read_text(encoding="utf-8")
    assert f"branches: [{sabah_istegi.START_BRANCH}]" in button and "duyuru-tarama.yml@main" in button
    assert "workflow_call:" in scan and "ref: main" in scan
