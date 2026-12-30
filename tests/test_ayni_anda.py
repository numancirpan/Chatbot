"""Ayni anda gelen sorular: model beklemesi birlikte, arama ve bir sohbetin mesajlari sirayla. Model gerekmez."""

import asyncio
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from fastapi.testclient import TestClient

from core.question_log import QuestionLog
from tests.conftest import RecordingProvider

QUESTION = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"
WAIT = 20  # kilitlenen test sonsuza dek beklemesin


class Overlap:
    """Ayni anda icerideki cagri sayisinin en yuksek degerini tutar."""

    def __init__(self):
        self.lock, self.inside, self.peak = threading.Lock(), 0, 0

    def __enter__(self):
        with self.lock:
            self.inside += 1
            self.peak = max(self.peak, self.inside)

    def __exit__(self, *exc):
        with self.lock:
            self.inside -= 1


class SlowProvider(RecordingProvider):
    """Cevap yazarken `during()` cagrilir; o bitene kadar model "dusunuyor" sayilir."""

    def __init__(self, during=lambda: time.sleep(0.05)):
        super().__init__()
        self.during, self.overlap = during, Overlap()

    def generate_json(self, *args, **kwargs):
        with self.overlap:
            self.during()
            return super().generate_json(*args, **kwargs)


@pytest.fixture
def start(no_models, monkeypatch):
    """start(saglayici) -> (http, api); takip sorusunu acan ek model cagrisi kapali."""
    import api
    import core.chatbot as chatbot

    def start(provider):
        monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
        monkeypatch.setattr(chatbot.settings, "FOLLOW_UP_REWRITE", False)
        monkeypatch.setattr(api, "_engine", None)
        monkeypatch.setattr(api, "_sessions", type(api._sessions)())
        api.get_engine()  # veri yuklemesi olculen beklemeye karismasin
        return TestClient(api.app), api

    return start


def ask(http, session, query=QUESTION, path="/chat/stream", **extra):
    response = http.post(path, json={"query": query, "session_id": session, **extra})
    assert response.status_code == 200
    return response.text


def together(jobs):
    with ThreadPoolExecutor(len(jobs)) as pool:
        return [future.result(timeout=WAIT) for future in [pool.submit(job) for job in jobs]]


def test_on_kisi_modeli_birlikte_bekler_arama_sirayla_yapilir(start, monkeypatch):
    import core.chatbot as chatbot

    # Bariyer ancak 10 soru da ayni anda modeldeyken acilir; sirayla islenseydi zaman asimiyla test duserdi.
    everyone = threading.Barrier(10)
    http, _ = start(SlowProvider(during=lambda: everyone.wait(WAIT)))
    searches = Overlap()
    search = chatbot.RAGChatbot.hybrid_search

    def counted(self, *args, **kwargs):
        with searches:
            time.sleep(0.01)
            return search(self, *args, **kwargs)

    monkeypatch.setattr(chatbot.RAGChatbot, "hybrid_search", counted)
    answers = together([lambda n=n: ask(http, f"kisi-{n}") for n in range(10)])
    assert all('"durum": "yanit"' in answer for answer in answers)
    assert searches.peak == 1


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_ayni_sohbetin_iki_mesaji_sirayla_islenir(start, path):
    provider = SlowProvider()
    http, api = start(provider)
    together([lambda: ask(http, "tek", path=path), lambda: ask(http, "tek", path=path)])
    assert provider.overlap.peak == 1
    kinds = [message.type for message in api._sessions["tek"].message_history.messages]
    assert kinds == ["human", "ai", "human", "ai"]  # iki soru birbirine karismadi


def test_sifirlama_yalniz_kendi_sohbetini_bekler(start):
    asked, finish = threading.Event(), threading.Event()

    def during():
        asked.set()
        assert finish.wait(WAIT)

    http, api = start(SlowProvider(during))
    with ThreadPoolExecutor(2) as pool:
        answer = pool.submit(ask, http, "A")
        assert asked.wait(WAIT)
        assert http.post("/reset-memory", json={"session_id": "B"}).status_code == 200  # A yazilirken beklemez
        reset = pool.submit(http.post, "/reset-memory", json={"session_id": "A"})
        time.sleep(0.2)
        assert not reset.done()
        finish.set()
        answer.result(WAIT)
        assert reset.result(WAIT).status_code == 200
    assert not api._sessions["A"].message_history.messages


def test_yazilan_cevabin_bolumu_sonraki_mesajla_degismez(start):
    asked, finish = threading.Event(), threading.Event()

    def during():
        asked.set()
        assert finish.wait(WAIT)

    http, api = start(SlowProvider(during))
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(ask, http, "A", program_scope="bilgisayar_muhendisligi")
        assert asked.wait(WAIT)
        second = pool.submit(ask, http, "A", program_scope="makine_muhendisligi")
        time.sleep(0.2)
        finish.set()
        first.result(WAIT), second.result(WAIT)
    later, earlier = api.get_question_log().recent()
    assert (earlier["program"], later["program"]) == ("bilgisayar_muhendisligi", "makine_muhendisligi")


def test_bekleyen_akislar_saglik_kontrolunu_durdurmaz(start):
    """FastAPI'nin 40 is parcacigi var; 45 acik akis varken de /health hemen cevap verir."""
    finish = threading.Event()
    _, api = start(SlowProvider(during=lambda: finish.wait(WAIT)))

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(api.app), base_url="http://test", timeout=WAIT) as http:
            streams = [
                asyncio.create_task(http.post("/chat/stream", json={"query": QUESTION, "session_id": f"s{n}", "deneme": True}))
                for n in range(45)
            ]
            try:
                await asyncio.sleep(1)
                health = await asyncio.wait_for(http.get("/health"), 5)
            finally:
                finish.set()
            answers = await asyncio.gather(*streams)
            return health.status_code, {answer.status_code for answer in answers}

    assert asyncio.run(scenario()) == (200, {200})


# --- Ilk kelimeye kadar gecen sure ---


def test_ilk_kelime_suresi_akista_yazilir_akissizda_bos_kalir(start):
    http, api = start(SlowProvider(during=lambda: time.sleep(0.1)))
    ask(http, "A")
    ask(http, "B", path="/chat")
    ask(http, "C", query="Merhaba")  # sabit cevap: modele gitmez
    casual, plain, streamed = api.get_question_log().recent()
    assert 100 <= streamed["first_token_ms"] <= streamed["duration_ms"]
    assert plain["first_token_ms"] is None and plain["duration_ms"] >= 100
    assert casual["first_token_ms"] is None


def test_canlidaki_eski_dosyaya_sutun_eklenir_kayitlar_kalir(tmp_path):
    path = tmp_path / "kayit.db"
    QuestionLog(path).add(query="eski soru", status="yanit", duration_ms=3500)
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE questions DROP COLUMN first_token_ms")  # bugun canlida duran dosya
    log = QuestionLog(path)
    log.add(query="yeni soru", status="yanit", duration_ms=3500, first_token_ms=1200)
    QuestionLog(path)  # ikinci acilista yeniden eklemeye calismaz
    assert [(row["query"], row["duration_ms"], row["first_token_ms"]) for row in log.recent()] == [
        ("yeni soru", 3500, 1200),
        ("eski soru", 3500, None),
    ]


def test_ozet_on_sorudan_dokuzunun_suresini_verir(tmp_path):
    log = QuestionLog(tmp_path / "kayit.db")
    log.add(query="akissiz", status="yanit")
    assert log.summary()["first_token_p90_ms"] is None
    for tenth in range(1, 11):
        log.add(query="soru", status="yanit", first_token_ms=tenth * 1000)
    assert log.summary()["first_token_p90_ms"] == 9000


def test_yuk_betigi_akisi_okur_ve_p90_hesaplar(monkeypatch):
    from tests import yuk_olc

    lines = ["event: status", 'data: "x"', "", "event: token", 'data: "a"', "", "event: done", 'data: {"durum": "yanit"}', ""]
    sent = {}

    class Response(list):
        __enter__ = lambda self: self
        __exit__ = lambda self, *exc: False

    def urlopen(request, timeout):
        sent.update(json.loads(request.data))
        return Response(f"{line}\n".encode() for line in lines)

    monkeypatch.setattr(yuk_olc.urllib.request, "urlopen", urlopen)
    result = yuk_olc.ask("http://site.test/api/chat/stream", "Soru?", 5)
    assert result["durum"] == "yanit" and 0 <= result["ilk"] <= result["toplam"]
    assert sent["deneme"] is True  # olcum sorulari panele yazilmaz
    assert yuk_olc.percentile([float(n) for n in range(10, 0, -1)], 0.9) == 9.0
