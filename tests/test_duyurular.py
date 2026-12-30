"""Duyurularin sunucu tarafi (core/duyurular.py) ve GET /announcements. Ag ve model yok."""

import json
from datetime import datetime, timedelta, timezone

import pytest
import requests
from fastapi.testclient import TestClient

from core.duyurular import Announcements, check

NOW = datetime(2026, 12, 30, 9, 0, tzinfo=timezone.utc)


def item(code, day, updated=None, site="im.mf"):
    return {"kod": code, "adres": f"https://{site}.duzce.edu.tr/duyuru/{code}/x", "baslik": f"Duyuru {code}", "yayin": day,
            "guncelleme": updated or day, "metin": "Metin", "ekler": [{"ad": "Program", "adres": "https://docs.google.com/x"}],
            "ilk_gorulme": "", "son_degisme": ""}


def sample(read=NOW - timedelta(hours=3)):
    stamp = read.isoformat(timespec="seconds")
    return {"surum": 1, "tarama": stamp, "siteler": [
        {"site": "im.mf.duzce.edu.tr", "ad": "İnşaat Mühendisliği", "bolumler": ["insaat_muhendisligi"], "son_okuma": stamp,
         "hata": "", "duyurular": [item("a1", "2026-12-24", "2026-12-28"), item("b2", "2026-12-02")]},
        {"site": "mf.duzce.edu.tr", "ad": "Mühendislik Fakültesi", "bolumler": ["insaat_muhendisligi", "makine_muhendisligi"],
         "son_okuma": stamp, "hata": "", "duyurular": [item("c3", "2026-12-26", site="mf")]},
    ]}


class FakeGet:
    def __init__(self, *answers):
        self.answers, self.headers = list(answers), []

    def __call__(self, url, headers, timeout):
        self.headers.append(headers)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        response = requests.Response()
        response.status_code = 200 if isinstance(answer, (dict, bytes)) else answer
        response._content = json.dumps(answer).encode() if isinstance(answer, dict) else (answer if isinstance(answer, bytes) else b"")
        response.headers["ETag"] = '"v1"'
        return response


def store(tmp_path, *answers):
    get = FakeGet(*answers)
    return Announcements("https://ornek", tmp_path / "duyurular.json", get), get


def test_bolumun_ve_fakultesinin_duyurulari_guncellenen_once(tmp_path):
    announcements, _ = store(tmp_path, sample())
    assert announcements.refresh() is True
    result = announcements.for_program("insaat_muhendisligi", NOW)
    assert [(i["kimlik"], i["birim"], i["guncelleme"]) for i in result["duyurular"]] == [
        ("im.mf.duzce.edu.tr/a1", "İnşaat Mühendisliği", "2026-12-28"),
        ("mf.duzce.edu.tr/c3", "Mühendislik Fakültesi", None),
        ("im.mf.duzce.edu.tr/b2", "İnşaat Mühendisliği", None),
    ]
    assert result["durum"] == "guncel"
    assert result["sayfalar"][0] == {"ad": "İnşaat Mühendisliği", "adres": "https://im.mf.duzce.edu.tr/duyurular"}
    assert [i["kimlik"] for i in announcements.for_program("makine_muhendisligi", NOW)["duyurular"]] == ["mf.duzce.edu.tr/c3"]


def test_durumlar(tmp_path):
    announcements, _ = store(tmp_path, sample(NOW - timedelta(hours=31)))
    assert announcements.for_program("insaat_muhendisligi", NOW)["durum"] == "bekliyor"
    announcements.refresh()
    assert announcements.for_program("insaat_muhendisligi", NOW)["durum"] == "eski"
    assert announcements.for_program("orman_muhendisligi", NOW) == {"durum": "yok", "son_tarama": None, "sayfalar": [], "duyurular": []}


def test_bir_site_hic_okunamadiysa_bekliyor(tmp_path):
    data = sample()
    data["siteler"][0].update(son_okuma="", hata="ConnectTimeout", duyurular=[])
    announcements, _ = store(tmp_path, data)
    announcements.refresh()
    result = announcements.for_program("insaat_muhendisligi", NOW)
    assert result["durum"] == "bekliyor" and [i["birim"] for i in result["duyurular"]] == ["Mühendislik Fakültesi"]


def test_degismeyen_dosya_yeniden_inmez(tmp_path):
    announcements, get = store(tmp_path, sample(), 304)
    announcements.refresh()
    before = announcements.data
    assert announcements.refresh() is False
    assert get.headers == [{}, {"If-None-Match": '"v1"'}] and announcements.data is before


@pytest.mark.parametrize("answer", [requests.ConnectTimeout("yok"), 404, 500, b"<html>", b"[]", b'{"surum": 2, "siteler": []}'])
def test_hata_ya_da_bozuk_dosya_eldekini_silmez(tmp_path, answer):
    announcements, _ = store(tmp_path, sample(), answer)
    announcements.refresh()
    before = announcements.data
    assert announcements.refresh() is False
    assert announcements.data == before


def test_yeniden_baslayan_sunucu_son_dosyayla_acilir(tmp_path):
    first, _ = store(tmp_path, sample())
    first.refresh()
    second, _ = store(tmp_path, requests.ConnectTimeout("yok"))
    assert second.for_program("insaat_muhendisligi", NOW)["duyurular"]
    (tmp_path / "duyurular.json").write_text("{bozuk", encoding="utf-8")
    assert store(tmp_path)[0].data == {}


@pytest.mark.parametrize("change", [
    {"adres": "https://baska.site/duyuru/a1"}, {"adres": "http://im.mf.duzce.edu.tr/duyuru/a1"}, {"adres": "https://duzce.edu.tr.baska.site/a"},
    {"baslik": None}, {"ekler": [{"ad": "x", "adres": "javascript:alert(1)"}]},
])
def test_beklenmeyen_adres_ya_da_alan_reddedilir(change):
    data = sample()
    data["siteler"][0]["duyurular"][0].update(change)
    with pytest.raises(ValueError):
        check(data)


def test_tarayicinin_yazdigini_sunucu_okur():
    """Iki taraf ayri yerde calisir (GitHub, sunucu); alan adlari ayrisirsa burada gorunur."""
    from pipeline.duyuru_tara import scan
    from test_duyuru_tara import FakeSession, SITE, detail, listing

    pages = {"/duyurular": listing(("a1", "Program", "2026-12-20")), "/duyuru/a1/x": detail()}
    assert check(json.loads(json.dumps(scan([SITE], {}, FakeSession(pages), NOW))))


def test_uc_secili_bolumun_duyurularini_verir(tmp_path, monkeypatch):
    import api

    announcements, _ = store(tmp_path, sample())
    announcements.refresh()
    monkeypatch.setattr(api, "_announcements", announcements)
    body = TestClient(api.app).get("/announcements", params={"program": "insaat_muhendisligi"}).json()
    assert len(body["duyurular"]) == 3 and body["duyurular"][0]["ekler"][0]["ad"] == "Program"
