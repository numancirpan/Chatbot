"""Arayuzde acik olan bolum veride de acik, kapali olan hazirlikta olmali: iki dosya ayri ayri degisince ayrismasin."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_arayuz_ve_kaynak_listesi_ayni_bolumleri_acar():
    departments = json.loads((ROOT / "data" / "bolum_kaynaklari.json").read_text(encoding="utf-8"))["bolumler"]
    text = (ROOT / "web/src/config/site.ts").read_text(encoding="utf-8")
    shown = {value: "closed: true" not in row for row, value in re.findall(r'(\{ value: "(\w+)", faculty[^\n]*)', text)}
    assert set(shown) == set(departments) | {"bilgisayar_muhendisligi"}
    for name, item in departments.items():
        assert shown[name] == (item["durum"] == "acik"), name
