"""Koruma: kisi basina soru siniri, soru uzunlugu, disari ic ayrinti vermeyen hata. Model gerekmez."""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from core.limits import DAY, MAX_KEYS, Allowance, LimitExceeded, QuestionLimiter, network_of

QUESTION = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"
SECRET = "gizli-ic-ayrinti"


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def limiter(clock, browser=(5, 40), network=(20, 300)):
    return QuestionLimiter(Allowance(*browser), Allowance(*network), clock)


def refused(limits, **who):
    with pytest.raises(LimitExceeded) as caught:
        limits.take(**who)
    return caught.value.scope, caught.value.window, caught.value.retry_after


# --- Sayac ---


def test_dakikada_bes_soru_ve_kalan_sure():
    clock = Clock()
    limits = limiter(clock)
    for _ in range(5):
        limits.take(browser="a", address="1.1.1.1")
        clock.now += 4
    assert refused(limits, browser="a", address="1.1.1.1") == ("tarayici", "dakika", 40)  # ilk soru 20 sn once
    limits.take(browser="b", address="1.1.1.1")  # ayni agdaki baska ogrenci etkilenmez
    clock.now += 40
    limits.take(browser="a", address="1.1.1.1")


def test_gunde_kirk_soru_ve_reddedilen_hak_yemez():
    clock = Clock()
    limits = limiter(clock)
    for _ in range(40):
        limits.take(browser="a", address="1.1.1.1")
        clock.now += 60
    for _ in range(10):
        scope, window, wait = refused(limits, browser="a", address="1.1.1.1")
    assert (scope, window, wait) == ("tarayici", "gun", DAY - 40 * 60)
    clock.now += wait
    limits.take(browser="a", address="1.1.1.1")


def test_kimligini_degistiren_ag_sinirinda_durur():
    clock = Clock()
    limits = limiter(clock)
    for n in range(20):
        limits.take(browser=f"uydurma-{n}", address="1.1.1.1")
    assert refused(limits, browser="yeni", address="1.1.1.1") == ("ag", "dakika", 60)
    assert refused(limits, browser="", address="1.1.1.1")[0] == "ag"
    limits.take(browser="yeni", address="2.2.2.2")


def test_ag_siniri_gunluk_kotayi_tek_yere_birakmaz():
    clock = Clock()
    limits = limiter(clock)
    for n in range(300):
        limits.take(browser=f"b{n}", address="1.1.1.1")
        clock.now += 5
    assert refused(limits, browser="yeni", address="1.1.1.1")[:2] == ("ag", "gun")


def test_ipv6_de_ayni_ag_tek_sayilir():
    assert network_of("2a02:e0:1:2::aaaa") == network_of("2a02:e0:1:2:3:4:5:6") != network_of("2a02:e0:1:3::1")
    assert network_of("::ffff:1.2.3.4") == "1.2.3.4" == network_of("1.2.3.4")
    assert network_of("testclient") == "testclient"


def test_adres_ve_kimlik_bellekte_acik_durmaz_gun_gecince_silinir():
    clock = Clock()
    limits = limiter(clock)
    limits.take(browser="tarayici-kimligi", address="93.184.216.34")
    held = repr(limits._asked)
    assert len(limits._asked) == 2 and "93.184" not in held and "tarayici-kimligi" not in held
    # Ozet surece ozeldir: baska bir surec ayni adresten ayni ozeti uretmez.
    assert not limits._asked.keys() & {limiter(clock)._key("ag", "93.184.216.34")}
    clock.now += DAY
    limits.take(browser="", address="1.1.1.1")
    assert len(limits._asked) == 1


def test_sifir_sinir_kapali_demek_ve_bellek_buyumez():
    clock = Clock()
    limits = limiter(clock, browser=(0, 0), network=(0, 0))
    for _ in range(1000):
        limits.take(browser="a", address="1.1.1.1")
    assert not limits._asked


def test_anahtar_sayisi_sinirli():
    clock = Clock()
    limits = limiter(clock, network=(0, 0))
    for n in range(MAX_KEYS + 50):
        limits.take(browser=str(n), address="1.1.1.1")
    assert len(limits._asked) == MAX_KEYS


# --- API ---


@pytest.fixture
def client(no_models, fake_llm, monkeypatch):
    import api

    monkeypatch.setattr(api, "_engine", None)
    monkeypatch.setattr(api, "_sessions", type(api._sessions)())
    monkeypatch.setattr(api, "_question_limiter", limiter(Clock(), browser=(2, 40), network=(4, 300)))
    return TestClient(api.app), api


def post(http, path="/chat/stream", browser="ogrenci-1", address="93.184.216.34", **body):
    headers = {"X-Tarayici": browser, "X-Forwarded-For": f"10.0.0.1, {address}"}
    return http.post(path, json={"query": QUESTION, "session_id": "s", "deneme": True, **body}, headers=headers)


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_sinirda_429_kalan_sure_ve_neden(client, path):
    http, api = client
    assert [post(http, path).status_code for _ in range(2)] == [200, 200]
    response = post(http, path)
    assert response.status_code == 429 and response.headers["retry-after"] == "60"
    assert response.json()["detail"] == {"kod": "soru_siniri", "kapsam": "tarayici", "pencere": "dakika", "bekleme_sn": 60}
    assert len(api._sessions["s"].message_history.messages) == 4  # ucuncu soru sohbete ulasmadi
    assert post(http, path, browser="ogrenci-2").status_code == 200


def test_ag_siniri_x_forwarded_for_basini_uydurmakla_asilmaz(client):
    http, _ = client
    for n in range(4):
        assert post(http, browser=f"b{n}").status_code == 200
    headers = {"X-Tarayici": "b9", "X-Forwarded-For": "5.5.5.5, 93.184.216.34"}
    response = http.post("/chat", json={"query": QUESTION}, headers=headers)
    assert response.json()["detail"]["kapsam"] == "ag"


def test_kriz_mesaji_hicbir_sinira_takilmaz(client):
    http, _ = client
    for n in range(4):
        post(http, browser=f"b{n}")
    assert post(http).status_code == 429
    response = post(http, path="/chat", query="intihar etmek istiyorum")
    assert response.status_code == 200 and "112" in response.json()["cevap"]


def test_adres_kayit_dosyasina_yazilmaz(client):
    http, api = client
    post(http, deneme=False)
    store = api.get_question_log()
    assert len(store.recent()) == 1
    assert b"93.184.216.34" not in store.path.read_bytes() and b"ogrenci-1" not in store.path.read_bytes()
    columns = {row[1] for row in sqlite3.connect(store.path).execute("PRAGMA table_info(questions)")}
    assert not columns & {"ip", "address", "browser"}


def test_bin_karakterden_uzun_soru_modele_gitmez_ve_haktan_dusmez(client, fake_llm):
    http, _ = client
    assert post(http, query="a" * 1001).status_code == 422
    assert not fake_llm
    assert [post(http, query=QUESTION.ljust(1000, "?")).status_code for _ in range(2)] == [200, 200]


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_hata_ic_ayrinti_ve_soru_vermez(client, monkeypatch, capsys, path):
    import core.chatbot as chatbot

    def broken(self, query, *args, **kwargs):
        raise RuntimeError(f"{SECRET} /app/core/x.py: {query}")

    http, api = client
    monkeypatch.setattr(chatbot.RAGChatbot, "hybrid_search", broken)
    response = post(http, path)
    assert SECRET not in response.text and "/app/" not in response.text
    if path == "/chat":
        assert response.status_code == 500 and response.json() == {"detail": api.ANSWER_FAILED}
    else:
        assert f"event: error\ndata: {json.dumps({'detail': api.ANSWER_FAILED})}" in response.text
    printed = capsys.readouterr().out
    assert "RuntimeError" in printed and "broken" in printed  # nerede ciktigi gunlukte bulunur
    assert "AKTS" not in printed and SECRET not in printed  # sorunun metni bulunmaz


def test_bozuk_cevap_bicimi_de_ayrinti_vermez(client, monkeypatch):
    import core.chatbot as chatbot

    http, api = client
    monkeypatch.setattr(chatbot.RAGChatbot, "chat", lambda *args, **kwargs: {"cevap": SECRET})
    for path in ("/chat", "/chat/stream"):
        assert SECRET not in post(http, path).text


def test_arayuzun_karakter_siniri_sunucununkiyle_ayni():
    import re
    from pathlib import Path

    import api

    text = (Path(api.__file__).parent / "web/src/config/limits.ts").read_text(encoding="utf-8")
    assert int(re.search(r"MAX_QUESTION_CHARS = (\d+)", text)[1]) == api.MAX_QUESTION_CHARS
