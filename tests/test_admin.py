"""Yonetim paneli uclari: giris, deneme siniri, geri bildirim listesi ve istatistik (modelsiz)."""

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from core import admin
from core.admin import AdminAuth

PASSWORD = "test-sifresi-123"


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def make_client(tmp_path, monkeypatch, no_models):
    import api

    def build(password=PASSWORD):
        clock = Clock()
        monkeypatch.setattr(api, "_feedback_store", None)
        monkeypatch.setattr(api, "_admin_auth", AdminAuth(password, clock))
        monkeypatch.setattr(api.settings, "FEEDBACK_DB_PATH", str(tmp_path / "feedback.db"))
        return TestClient(api.app), clock, api

    return build


def login(http, password=PASSWORD, **headers):
    return http.post("/admin/login", json={"password": password}, headers=headers)


def bearer(http):
    return {"Authorization": f"Bearer {login(http).json()['token']}"}


@pytest.mark.parametrize("password", ["", "kisa"])
def test_sifre_yoksa_ya_da_kisaysa_panel_kapali(make_client, password):
    http, _, _ = make_client(password)
    assert login(http, password or "x").status_code == 404
    for path in ("/admin/feedback", "/admin/stats"):
        assert http.get(path).status_code == 404


def test_sifre_ayardan_okunur(make_client, monkeypatch):
    http, _, api = make_client()
    monkeypatch.setattr(api, "_admin_auth", None)
    monkeypatch.setattr(api.settings, "ADMIN_PASSWORD", "baska-bir-sifre-1")
    assert login(http).status_code == 401
    assert login(http, "baska-bir-sifre-1").status_code == 200


@pytest.mark.parametrize("header", [None, "Bearer ", "Bearer uydurma", f"Basic {PASSWORD}", f"Bearer {PASSWORD}"])
def test_jetonsuz_istek_reddedilir(make_client, header):
    http, _, _ = make_client()
    headers = {"Authorization": header} if header else {}
    assert http.get("/admin/feedback", headers=headers).status_code == 401
    assert http.get("/admin/stats", headers=headers).status_code == 401
    assert http.post("/admin/logout", headers=headers).status_code == 401


def test_cikis_ve_sure_sonunda_jeton_gecersiz(make_client):
    http, clock, _ = make_client()
    first, second = bearer(http), bearer(http)
    assert http.get("/admin/feedback", headers=first).status_code == 200
    assert http.post("/admin/logout", headers=first).status_code == 200
    assert http.get("/admin/feedback", headers=first).status_code == 401
    assert http.get("/admin/feedback", headers=second).status_code == 200
    clock.now += admin.TOKEN_SECONDS
    assert http.get("/admin/feedback", headers=second).status_code == 401


def test_bes_yanlis_denemeden_sonra_beklenir(make_client):
    http, clock, _ = make_client()
    for _ in range(admin.MAX_FAILURES):
        assert login(http, "yanlis", **{"X-Forwarded-For": "10.0.0.1"}).status_code == 401
    # Dogru sifre de beklemede; basa eklenen uydurma adres sayaci atlatamaz.
    blocked = login(http, **{"X-Forwarded-For": "9.9.9.9, 10.0.0.1"})
    assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) > 0
    assert login(http, **{"X-Forwarded-For": "10.0.0.2"}).status_code == 200  # baska adres etkilenmez
    clock.now += admin.LOCK_SECONDS
    assert login(http, **{"X-Forwarded-For": "10.0.0.1"}).status_code == 200


def test_geri_bildirim_listesi_sayfalanir_ve_suzulur(make_client):
    http, _, api = make_client()
    store = api.get_feedback_store()
    for i in range(5):
        store.add(rating="down" if i % 2 else "up", query=f"soru {i}", answer="cevap", note=f"not {i}")
    headers = bearer(http)

    first = http.get("/admin/feedback?limit=2", headers=headers)
    assert first.headers["cache-control"] == "no-store"
    page = first.json()
    assert [row["query"] for row in page["items"]] == ["soru 4", "soru 3"]
    page = http.get(f"/admin/feedback?limit=3&before_id={page['next_before_id']}", headers=headers).json()
    assert [row["query"] for row in page["items"]] == ["soru 2", "soru 1", "soru 0"]
    assert page["next_before_id"] is None

    down = http.get("/admin/feedback?rating=down", headers=headers).json()["items"]
    assert [row["note"] for row in down] == ["not 3", "not 1"]
    assert http.get("/admin/feedback?limit=1000", headers=headers).status_code == 422

    store.add(rating="down", query="soru 5", answer="cevap", user_reason="eski")
    dated = http.get("/admin/feedback?rating=down&user_reason=eski", headers=headers).json()["items"]
    assert [(row["query"], row["user_reason"]) for row in dated] == [("soru 5", "eski")]
    assert len(http.get("/admin/feedback?rating=down&user_reason=", headers=headers).json()["items"]) == 2  # nedensizler
    assert http.get("/admin/feedback?user_reason=baska", headers=headers).status_code == 422
    assert "user_reason" in http.get("/admin/feedback.csv", headers=headers).text.splitlines()[0]


def test_istatistik(make_client):
    http, _, api = make_client()
    store = api.get_feedback_store()
    store.add(rating="up", query="a", answer="b")
    store.add(rating="down", query="a", answer="b", language="en")
    store.add(rating="down", query="eski", answer="b")
    with sqlite3.connect(store.path) as conn:
        # 40 gun once: 30 gunluk grafigin disinda, 90 gunluk saklama suresinin icinde.
        old = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat(timespec="seconds")
        conn.execute("UPDATE feedback SET created_at = ? WHERE query = 'eski'", (old,))
    stats = http.get("/admin/stats", headers=bearer(http)).json()

    assert stats["feedback"]["total"] == 3 and stats["feedback"]["down"] == 2
    assert stats["feedback"]["by_language"] == {"tr": 2, "en": 1}
    assert [(day["up"], day["down"]) for day in stats["feedback"]["daily"]] == [(1, 1)]  # 30 gunden eskisi yok
    assert stats["data"]["chunks"] >= stats["data"]["documents"] > 0
    assert stats["data"]["last_crawled"].startswith("20")


def test_eski_jetonlar_sinirsiz_birikmez():
    auth = AdminAuth(PASSWORD, Clock())
    tokens = [auth.login(PASSWORD, "a") for _ in range(admin.MAX_TOKENS + 1)]
    assert not auth.valid(tokens[0]) and auth.valid(tokens[-1])
    assert len(auth._tokens) == admin.MAX_TOKENS
