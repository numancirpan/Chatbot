"""Soru kaydi: depo, /chat ve /chat/stream kaydi, panel uclari. Model ve Ollama gerekmez."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from core.admin import AdminAuth
from core.doc_urls import current_document_url
from core.feedback import FeedbackStore
from core.question_log import MAX_ANSWER_CHARS, MAX_QUERY_CHARS, QuestionLog, conversation_key
from core.sqlite_store import PURGE_SECONDS

PASSWORD = "test-sifresi-123"
QUESTION = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"
DAY = 24 * 60 * 60


class Clock:
    now = datetime(2026, 6, 1, 12, tzinfo=timezone.utc).timestamp()

    def __call__(self):
        return self.now


# --- Depo ---


def test_kayitta_ip_oturum_ve_tarayici_alani_yok(tmp_path):
    log = QuestionLog(tmp_path / "kayit.db")
    columns = {row[1] for row in sqlite3.connect(log.path).execute("PRAGMA table_info(questions)")}
    assert columns == {"id", "created_at", "query", "status", "program", "language", "duration_ms", "sources", "review", "admin_note", "reason", "answer", "conversation", "first_token_ms"}


def test_yazmadan_once_maskeler_ve_uzun_soruyu_keser(tmp_path):
    log = QuestionLog(tmp_path / "kayit.db")
    log.add(query="  05321234567 numaram, staj?  ", status="yanit", sources=["https://a", "", "https://a"])
    log.add(query="x" * (MAX_QUERY_CHARS - 3) + " 10000000146", status="yanit")
    long, first = log.recent()
    assert first["query"] == "[telefon] numaram, staj?"
    assert first["sources"] == ["https://a"]
    assert len(long["query"]) == MAX_QUERY_CHARS and not any(ch.isdigit() for ch in long["query"])
    assert b"05321234567" not in log.path.read_bytes()


def test_cevap_da_maskelenir_ve_kesilir(tmp_path):
    log = QuestionLog(tmp_path / "kayit.db")
    log.add(query="a", status="yanit", answer="Bölüm sekreteri: 05321234567, a@example.com")
    log.add(query="b", status="yanit", answer="x" * (MAX_ANSWER_CHARS - 3) + " 10000000146")
    long, first = log.recent()
    assert first["answer"] == "Bölüm sekreteri: [telefon], [e-posta]"
    assert len(long["answer"]) == MAX_ANSWER_CHARS and not any(ch.isdigit() for ch in long["answer"])
    assert b"05321234567" not in log.path.read_bytes()


def test_sohbet_ozeti_ayni_oturumda_ayni_kimlikten_farkli():
    key = conversation_key("oturum-1")
    assert key == conversation_key(" oturum-1 ") != conversation_key("oturum-2")
    assert "oturum-1" not in key and len(key) == 16
    assert conversation_key(None) == conversation_key("  ") == ""


def test_sohbetin_sorulari_birlikte_okunur(tmp_path):
    log = QuestionLog(tmp_path / "kayit.db")
    for query, status, conversation in [("çap?", "yanit", "s1"), ("staj?", "yanit", "s2"), ("peki yandal?", "kaynak_yok", "s1"), ("eski", "yanit", "")]:
        log.add(query=query, status=status, conversation=conversation)
    assert [row["query"] for row in log.recent(conversation="s1")] == ["peki yandal?", "çap?"]
    # Suzgec sohbetin yalniz bir sorusunu gosterse de sayi butun sohbetindir; kimliksiz kayitlar birlesmez.
    assert [row["conversation_size"] for row in log.recent(statuses=["kaynak_yok"])] == [2]
    assert {row["query"]: row["conversation_size"] for row in log.recent()} == {"çap?": 2, "peki yandal?": 2, "staj?": 1, "eski": 1}


def test_doksan_gunden_eski_kayit_silinir_ve_dosyada_kalmaz(tmp_path):
    clock = Clock()
    log = QuestionLog(tmp_path / "kayit.db", clock)
    log.add(query="eski-soru-izi", status="yanit", answer="eski-cevap-izi")
    clock.now += 89 * DAY
    log.add(query="yeni", status="yanit")
    assert [row["query"] for row in log.recent()] == ["yeni", "eski-soru-izi"]
    clock.now += 2 * DAY
    assert [row["query"] for row in log.recent()] == ["yeni"]
    raw = log.path.read_bytes()
    assert b"eski-soru-izi" not in raw and b"eski-cevap-izi" not in raw


def test_panel_acilmasa_da_acilista_ve_gunde_bir_yazarken_silinir(tmp_path):
    clock = Clock()
    path = tmp_path / "kayit.db"
    count = lambda: sqlite3.connect(path).execute("SELECT COUNT(*) FROM questions").fetchone()[0]
    log = QuestionLog(path, clock)
    log.add(query="eski", status="yanit")
    clock.now += 91 * DAY
    log.add(query="yeni", status="yanit")
    assert count() == 1

    clock.now += 91 * DAY
    QuestionLog(path, clock)  # sunucu yeniden basladi
    assert count() == 0
    assert PURGE_SECONDS <= DAY


def test_oran_sohbeti_ve_hizmet_hatalarini_katmaz(tmp_path):
    clock = Clock()
    log = QuestionLog(tmp_path / "kayit.db", clock)
    assert log.summary()["answer_rate"] is None
    log.add(query="31 gun once", status="kaynak_yok")
    clock.now += 31 * DAY
    for status in ["yanit"] * 3 + ["kaynak_yok", "bolum_gerekli", "sohbet", "kota", "kesinti", "hata"]:
        log.add(query="soru", status=status)
    summary = log.summary(30)
    assert (summary["answered"], summary["unanswered"], summary["answer_rate"]) == (3, 2, 0.6)
    assert summary["by_status"]["kota"] == 1 and summary["by_status"]["sohbet"] == 1


def test_suzgecler(tmp_path):
    clock = Clock()
    log = QuestionLog(tmp_path / "kayit.db", clock)
    log.add(query="a", status="yanit", program="isletme")
    clock.now += DAY
    log.add(query="b", status="kaynak_yok", language="en")
    clock.now += DAY
    log.add(query="c", status="bolum_gerekli", program="isletme")
    queries = lambda **filters: [row["query"] for row in log.recent(**filters)]
    assert queries(statuses=["kaynak_yok", "bolum_gerekli"]) == ["c", "b"]
    assert queries(program="isletme") == ["c", "a"]
    assert queries(program="") == ["b"]
    assert queries(language="en") == ["b"]
    day = datetime(2026, 6, 2, 12, tzinfo=timezone.utc)
    assert queries(since=day) == ["c", "b"]  # baslangic dahil
    assert queries(until=day) == ["a"]  # bitis haric
    # Turkiye saatiyle verilen an da dogru cevrilir.
    assert queries(since=day.astimezone(timezone(timedelta(hours=3)))) == ["c", "b"]


# --- Geri bildirim: ayni maske ve sure ---


def test_geri_bildirim_maskelenir_ve_doksan_gunde_silinir(tmp_path):
    clock = Clock()
    store = FeedbackStore(tmp_path / "kayit.db", clock)
    store.add(rating="down", query="tel 05321234567", answer="a@example.com yazın", note="no 2110205012")
    row = store.recent()[0]
    assert (row["query"], row["answer"], row["note"]) == ("tel [telefon]", "[e-posta] yazın", "no [numara]")
    clock.now += 91 * DAY
    assert store.recent() == [] and store.summary()["total"] == 0


def test_onceki_surumun_geri_bildirimleri_de_maskelenir(tmp_path):
    """Canlidaki dosya: tablo var, maske yok. Yeni surum acilinca kayit kalir, numara gider."""
    path = tmp_path / "kayit.db"
    with sqlite3.connect(path) as conn:
        conn.execute(FeedbackStore.SCHEMA)
        conn.execute(
            "INSERT INTO feedback (created_at, rating, query, answer, note) VALUES (?, 'up', 'tel 05321234567', 'b', 'n')",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),),
        )
    assert [row["query"] for row in FeedbackStore(path).recent()] == ["tel [telefon]"]
    assert b"05321234567" not in path.read_bytes()


# --- API ---


@pytest.fixture
def client(no_models, fake_llm, monkeypatch):
    import api

    monkeypatch.setattr(api, "_engine", None)
    monkeypatch.setattr(api, "_sessions", type(api._sessions)())
    monkeypatch.setattr(api, "_admin_auth", AdminAuth(PASSWORD))
    return TestClient(api.app), api


def bearer(http):
    return {"Authorization": f"Bearer {http.post('/admin/login', json={'password': PASSWORD}).json()['token']}"}


def last_event(response):
    event, data = response.text.strip().split("\n\n")[-1].split("\n")
    return event.removeprefix("event: "), json.loads(data.removeprefix("data: "))


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_iki_sohbet_yolu_da_kaydeder(client, path):
    http, api = client
    payload = {"query": QUESTION, "session_id": "gizli-oturum", "program_scope": "isletme", "language": "tr"}
    response = http.post(path, json=payload, headers={"User-Agent": "gizli-tarayici", "X-Forwarded-For": "10.9.8.7"})
    body = response.json() if path == "/chat" else last_event(response)[1]
    (row,) = api.get_question_log().recent()
    assert (row["query"], row["status"], row["program"], row["language"]) == (QUESTION, "yanit", "isletme", "tr")
    assert row["sources"] == [source["url"] for source in body["kaynaklar"]] != []
    assert row["duration_ms"] >= 0
    assert row["answer"] == body["cevap"] != ""
    assert row["conversation"] == conversation_key("gizli-oturum")
    raw = api.get_question_log().path.read_bytes()
    for secret in (b"gizli-oturum", b"gizli-tarayici", b"10.9.8.7"):
        assert secret not in raw


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
@pytest.mark.parametrize("quota, status", [("gunluk", "kota"), ("", "kesinti")])
def test_kota_ve_kesinti_metni_de_cevap_olarak_yazilir(client, monkeypatch, path, quota, status):
    import core.chatbot as chatbot
    from core.llm import LLMError
    from tests.conftest import RecordingProvider

    http, api = client
    error = LLMError("kota doldu", quota=True, quota_kind=quota) if quota else LLMError("baglanti reddedildi")
    monkeypatch.setattr(chatbot, "get_provider", lambda: RecordingProvider(error=error))
    response = http.post(path, json={"query": QUESTION, "session_id": "A"})
    body = response.json() if path == "/chat" else last_event(response)[1]
    (row,) = api.get_question_log().recent()
    assert (row["status"], row["answer"]) == (status, body["cevap"])
    assert row["answer"]


def test_takip_sorusu_ayni_sohbette_gorunur(client):
    http, api = client
    for session, query in [("A", QUESTION), ("B", "Staj kaç gün?"), ("A", "Peki güz döneminde?")]:
        assert http.post("/chat", json={"query": query, "session_id": session}).status_code == 200
    headers = bearer(http)
    latest = http.get("/admin/questions?limit=1", headers=headers).json()["items"][0]
    assert latest["conversation_size"] == 2
    same = http.get(f"/admin/questions?conversation={latest['conversation']}", headers=headers).json()["items"]
    assert [row["query"] for row in same] == ["Peki güz döneminde?", QUESTION]
    # Paneldeki deger sohbete giris vermez: kimlik diye gonderilirse yeni ve bos bir sohbet acilir.
    http.post("/chat", json={"query": "Merhaba", "session_id": latest["conversation"]})
    assert api._sessions[latest["conversation"]] is not api._sessions["A"]


def test_cevap_yoksa_modelin_inceledigi_belgeler_yazilir(client, monkeypatch):
    """core/chatbot.py ile api.py arasindaki bag: last_answer_context ve source_url adlari degisirse burasi kirilir."""
    import core.chatbot as chatbot
    from core.prompts import NO_ANSWER_TEXT
    from tests.conftest import RecordingProvider

    http, api = client
    monkeypatch.setattr(chatbot, "get_provider", lambda: RecordingProvider({"alinti": [], "cevap": NO_ANSWER_TEXT}))
    body = http.post("/chat", json={"query": QUESTION, "session_id": "A"}).json()
    assert body["durum"] == "kaynak_yok" and body["kaynaklar"] == []
    (row,) = api.get_question_log().recent()
    reviewed = [current_document_url(item["source_url"]) for item in api._sessions["A"].last_answer_context]
    assert row["status"] == "kaynak_yok"
    assert row["sources"] == list(dict.fromkeys(reviewed)) != []

    # Selamlamada onceki sorunun belgeleri yazilmaz.
    http.post("/chat", json={"query": "Merhaba", "session_id": "A"})
    latest = api.get_question_log().recent()[0]
    assert latest["status"] == "sohbet" and latest["sources"] == []


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_deneme_sorusu_cevaplanir_ama_kaydedilmez(client, path):
    http, api = client
    assert http.post(path, json={"query": QUESTION, "deneme": True}).status_code == 200
    assert api.get_question_log().recent() == []


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_kriz_mesaji_kaydedilmez(client, path):
    """Hassas saglik bilgisi: ogrenci yonlendirilir, yazdigi hicbir yerde saklanmaz."""
    http, api = client
    response = http.post(path, json={"query": "ölmek istiyorum", "language": "tr"})
    assert response.status_code == 200 and "112" in response.text
    assert api.get_question_log().recent() == []
    # Cevaba begendim/begenmedim denirse de mesaj ve not saklanmaz.
    rated = http.post("/feedback", json={"rating": "up", "query": "ölmek istiyorum", "answer": "x", "note": "y"})
    assert rated.status_code == 200
    assert api.get_feedback_store().recent() == []


def test_sunucu_hatasi_hata_olarak_kaydedilir(client, monkeypatch):
    http, api = client

    def broken(self, *args, **kwargs):
        raise RuntimeError("bozuk")

    monkeypatch.setattr(api.RAGChatbot, "chat", broken)
    assert http.post("/chat", json={"query": QUESTION}).status_code == 500
    assert last_event(http.post("/chat/stream", json={"query": QUESTION}))[0] == "error"
    assert [(row["status"], row["answer"]) for row in api.get_question_log().recent()] == [("hata", "")] * 2


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_kayit_bozulunca_sohbet_surer_ve_gunluge_soru_yazilmaz(client, monkeypatch, capsys, path):
    http, api = client

    def broken(self, **kwargs):
        assert kwargs["answer"]
        raise sqlite3.OperationalError("disk dolu")

    monkeypatch.setattr(QuestionLog, "add", broken)
    response = http.post(path, json={"query": QUESTION})
    body = response.json() if path == "/chat" else last_event(response)[1]
    assert response.status_code == 200 and body["durum"] == "yanit"
    out = capsys.readouterr().out
    assert "soru kaydedilemedi: disk dolu" in out and QUESTION not in out and body["cevap"] not in out


def test_panel_sorulari_suzer_ve_sayfalar(client):
    http, api = client
    log = api.get_question_log()
    for i, status in enumerate(["yanit", "kaynak_yok", "bolum_gerekli", "kaynak_yok"]):
        log.add(query=f"soru {i}", status=status)
    headers = bearer(http)
    get = lambda query: http.get(f"/admin/questions?{query}", headers=headers)

    page = get("status=kaynak_yok&status=bolum_gerekli&limit=2").json()
    assert [row["query"] for row in page["items"]] == ["soru 3", "soru 2"]
    page = get(f"status=kaynak_yok&status=bolum_gerekli&limit=2&before_id={page['next_before_id']}").json()
    assert [row["query"] for row in page["items"]] == ["soru 1"] and page["next_before_id"] is None
    assert get("since=2999-01-01T00:00:00.000Z").json()["items"] == []
    assert len(get("program=").json()["items"]) == 4
    for bad in ("status=uydurma", "language=de", "since=dun", "limit=1000"):
        assert get(bad).status_code == 422

    questions = http.get("/admin/stats", headers=headers).json()["questions"]
    assert questions["answer_rate"] == 0.25 and questions["days"] == 30


def test_butun_yonetim_adresleri_giris_ister(client):
    """Yeni bir /admin adresi giris kontrolu unutularak eklenirse burasi kirilir."""
    http, api = client
    checked = 0
    for path, methods in api.app.openapi()["paths"].items():
        if path.startswith("/admin/") and path != "/admin/login":
            for method in methods:
                checked += 1
                assert http.request(method.upper(), path).status_code == 401, (method, path)
    assert checked >= 4


def test_acilista_depolar_hazirlanir_bozuksa_api_yine_acilir(client, monkeypatch, tmp_path):
    http, api = client
    with http:
        assert api._question_log is not None and api._feedback_store is not None
    monkeypatch.setattr(api, "_feedback_store", None)
    (tmp_path / "dosya").write_text("klasor degil")
    monkeypatch.setattr(api.settings, "FEEDBACK_DB_PATH", str(tmp_path / "dosya" / "kayit.db"))
    with http:
        assert http.post("/chat", json={"query": "Merhaba"}).status_code == 200
