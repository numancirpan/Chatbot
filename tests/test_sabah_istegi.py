"""Sabah taramasi GitHub'in saatine bagli kalmasin: baslamadiysa bekci baslatir, yapildiysa dokunmaz."""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from pipeline import dosya_karsilastir, kaynak_bildir, sabah_istegi
from pipeline.duyuru_tara import _fresh
from pipeline.sabah_istegi import DONE, EARLY, SENT, TURKEY, read_this_round, request_scan
from tests import hakem_bekci

NOW = datetime(2026, 12, 31, 8, 30, tzinfo=TURKEY)
WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def _run(reads, now=NOW, branches=frozenset()):
    pushed = []
    data = json.dumps({"siteler": [{"son_okuma": read} for read in reads]}).encode()
    result = request_scan(lambda *args, **_: data if args[0] == "show" else b"", lambda *args: pushed.append(args), set(branches), now)
    return result, pushed


def test_gece_yarisi_okumasi_sabah_taramasi_sayilmaz():
    assert not read_this_round("2026-12-30T21:27:53+00:00", NOW)  # 00.27
    assert read_this_round("2026-12-31T03:20:00+00:00", NOW) and not read_this_round("", NOW)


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
    hakem_bekci.start_late_scan(asked)
    hakem_bekci.start_late_scan(asked)  # bir saat dolmadi
    assert results == [DONE]
    asked["son"] -= timedelta(hours=2)
    hakem_bekci.start_late_scan(asked)
    hakem_bekci.start_late_scan(asked)  # bitti; liste bos olsa da sorulmaz
    assert not results


def test_yedek_dugme_main_deki_taramayi_baslatir():
    button = (WORKFLOWS / "sabah-baslat.yml").read_text(encoding="utf-8")
    scan = (WORKFLOWS / "duyuru-tarama.yml").read_text(encoding="utf-8")
    assert f"branches: [{sabah_istegi.START_BRANCH}]" in button and "duyuru-tarama.yml@main" in button
    assert "workflow_call:" in scan and "ref: main" in scan


MORNING_READ = "2027-01-05T05:39:00+00:00"  # 08.39
FINALS_DAY = datetime(2027, 1, 5, 14, 20, tzinfo=TURKEY)


def test_final_haftasinda_ogleden_sonra_yeniden_okunur(tmp_path):
    state = tmp_path / "kaynaklar.json"
    state.write_text(json.dumps({"okuma": MORNING_READ}), encoding="utf-8")
    (tmp_path / dosya_karsilastir.TIMES_FILE).write_text(json.dumps({"dosya": MORNING_READ, "program": MORNING_READ}), encoding="utf-8")
    before, ordinary = FINALS_DAY.replace(hour=13), FINALS_DAY.replace(day=11)
    assert _fresh({"son_okuma": MORNING_READ}, before) and not _fresh({"son_okuma": MORNING_READ}, FINALS_DAY)
    assert _fresh({"son_okuma": FINALS_DAY.isoformat()}, FINALS_DAY + timedelta(hours=1))  # ikinci tur da bir kezdir
    assert kaynak_bildir.already_read(state, before) and not kaynak_bildir.already_read(state, FINALS_DAY)
    assert dosya_karsilastir.due(tmp_path, before) == "" and dosya_karsilastir.due(tmp_path, FINALS_DAY) == "program"
    for read in (state, tmp_path / dosya_karsilastir.TIMES_FILE):
        read.write_text(read.read_text(encoding="utf-8").replace("2027-01-05", "2027-01-11"), encoding="utf-8")
    assert _fresh({"son_okuma": "2027-01-11T05:39:00+00:00"}, ordinary)  # hafta bitti: gunde bir
    assert kaynak_bildir.already_read(state, ordinary) and dosya_karsilastir.due(tmp_path, ordinary) == ""


@pytest.mark.parametrize("now, reads, expected", [
    (FINALS_DAY, [MORNING_READ] * 9, EARLY),  # once GitHub'in 14.17, 15.17 denemeleri
    (FINALS_DAY.replace(hour=16), [MORNING_READ] * 9, SENT),
    (FINALS_DAY.replace(hour=16), ["2027-01-05T11:20:00+00:00"] * 9, DONE),
    (FINALS_DAY.replace(day=11, hour=16), ["2027-01-11T05:39:00+00:00"] * 9, DONE),
])
def test_ikinci_tur_baslamadiysa_yedek_yol_baslatir(now, reads, expected):
    assert _run(reads, now)[0] == expected


def test_bekci_sabah_bitse_de_ikinci_tura_bakar():
    asked = {"bitti": sabah_istegi.round_start(FINALS_DAY.replace(hour=9))}
    assert asked["bitti"] == sabah_istegi.round_start(FINALS_DAY.replace(hour=13))
    assert asked["bitti"] != sabah_istegi.round_start(FINALS_DAY)


def test_final_haftalari_takvimle_ve_saatlerle_ayni():
    root = WORKFLOWS.parents[1]
    calendar = next(record["icerik"] for record in json.loads((root / "data" / "knowledge_base.json").read_text(encoding="utf-8"))
                    if record.get("baslik") == "2026-2027 Eğitim-Öğretim Yılı Akademik Takvimi")
    scan = (WORKFLOWS / "duyuru-tarama.yml").read_text(encoding="utf-8")
    for first, last in sabah_istegi.FINALS:
        days = [f"{day.day}.{day.month:02}.{day.year}" for day in (first, last)]
        assert f"Başlangıç: {days[0]} | Bitiş: {days[1]} | Açıklama: Dönem Sonu Sınavları" in calendar
        assert f'cron: "17 12-13 {first.day}-{last.day} {first.month} *"' in scan
