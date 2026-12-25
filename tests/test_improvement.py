"""Gelisim dongusu: soru gruplari, nedenler ve test adaylari. Model ve Ollama gerekmez."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core.admin import AdminAuth
from core.candidates import CandidateStore
from core.question_groups import group_similar, summarize
from core.question_log import QuestionLog

PASSWORD = "test-sifresi-123"
ROOT = Path(__file__).resolve().parents[1]


def records(*queries):
    start = datetime(2026, 6, 1, tzinfo=timezone.utc)
    return [
        {"id": i, "kind": "question", "query": query, "reason": "", "created_at": (start + timedelta(hours=i)).isoformat()}
        for i, query in enumerate(queries, 1)
    ]


def grouped(*queries):
    return [[item["query"] for item in group] for group in group_similar(records(*queries))]


# --- Gruplama ---


def test_benzer_sorular_ayni_grupta_en_kalabalik_ustte():
    assert grouped(
        "Yatay geçiş başvurusu ne zaman?",
        "Staj defterini nereye teslim edeceğim?",
        "staj defteri teslim nereye",
        "STAJ DEFTERİMİ TESLİM ETMEK İSTİYORUM",
    ) == [
        ["STAJ DEFTERİMİ TESLİM ETMEK İSTİYORUM", "staj defteri teslim nereye", "Staj defterini nereye teslim edeceğim?"],
        ["Yatay geçiş başvurusu ne zaman?"],
    ]


@pytest.mark.parametrize("a, b", [
    ("Zorunlu staj kaç gün?", "Çift anadal kaç AKTS?"),  # ortak olan yalniz soru kelimeleri
    ("Yaz okulu ücreti ne kadar?", "Yemekhane ücreti ne kadar?"),
    ("bitirme2025a teslimi", "bitirme2025b teslimi"),  # rakamli kelime kisaltilmaz
    ("[telefon] numaramı değiştir", "[telefon] yurt başvurusu"),  # maske etiketi benzerlik saymaz
])
def test_farkli_konular_ayri_kalir(a, b):
    assert len(grouped(a, b)) == 2


def test_yalniz_soru_kelimesi_ya_da_isaret_olan_sorular_da_cokmez():
    assert len(grouped("ne zaman?", "ne zaman", "???", "!!")) == 2


def test_yeni_soru_eski_gruplari_bozmaz():
    before = ["staj defteri teslim", "yatay geçiş başvurusu", "staj defteri teslim yeri"]
    old = {frozenset(group) for group in grouped(*before)}
    new = [set(group) for group in grouped(*before, "staj defteri yatay geçiş")]
    assert all(any(group <= other for other in new) for group in old)


def test_ozet_en_sik_yazilani_ve_son_secilen_nedeni_verir():
    group = list(reversed(records("staj defteri", "staj defteri", "staj defterim")))
    group[1]["reason"], group[2]["reason"] = "belge_yok", "kapsam_disi"
    summary = summarize(group, shown=2)
    assert (summary["query"], summary["count"], summary["reason"]) == ("staj defteri", 3, "belge_yok")
    assert summary["question_ids"] == [3, 2, 1] and summary["feedback_ids"] == []
    assert len(summary["records"]) == 2


def test_baslikta_maske_etiketi_olmayan_yazim_secilir():
    group = records("staj defteri [numara]", "staj defteri [numara]", "staj defteri")
    assert summarize(group)["query"] == "staj defteri"
    assert summarize(group[:2])["query"] == "staj defteri [numara]"  # baska yazim yoksa


# --- API ---


@pytest.fixture
def client(monkeypatch):
    import api

    monkeypatch.setattr(api, "_admin_auth", AdminAuth(PASSWORD))
    http = TestClient(api.app)
    http.headers["Authorization"] = f"Bearer {http.post('/admin/login', json={'password': PASSWORD}).json()['token']}"
    return http, api


def test_grup_cevapsizlari_ve_begenilmeyenleri_birlestirir_neden_hepsine_yazilir(client):
    http, api = client
    log, store = api.get_question_log(), api.get_feedback_store()
    log.add(query="Staj defteri nereye teslim?", status="kaynak_yok")
    log.add(query="staj defteri teslim", status="bolum_gerekli")
    log.add(query="staj defteri teslim", status="yanit")  # cevaplandi, gruba girmez
    log.add(query="staj defteri teslim", status="kota")  # hizmet sorunu, bilgi eksigi degil
    store.add(rating="down", query="staj defterini teslim", answer="yanlış cevap")
    store.add(rating="up", query="staj defterini teslim", answer="iyi")

    body = http.get("/admin/groups").json()
    (group,) = body["items"]
    assert (group["count"], group["question_ids"], group["feedback_ids"], body["total"]) == (3, [2, 1], [1], 1)
    ids = {"question_ids": group["question_ids"], "feedback_ids": group["feedback_ids"]}
    assert http.patch("/admin/groups", json={**ids, "reason": "arama_bulamadi"}).json() == {"changed": 3}
    assert http.get("/admin/groups").json()["items"][0]["reason"] == "arama_bulamadi"
    assert {row["reason"] for row in log.recent(statuses=["yanit", "kota"])} == {""}

    # Duzeltilen grup listeden cikar; ayni soru yeniden gelirse geri doner.
    assert http.patch("/admin/groups", json={**ids, "review": "duzeltildi"}).status_code == 200
    assert http.get("/admin/groups").json()["items"] == []
    log.add(query="staj defteri teslim", status="kaynak_yok")
    assert http.get("/admin/groups").json()["items"][0]["count"] == 1
    assert http.patch("/admin/groups", json={**ids, "reason": "uydurma"}).status_code == 422


CANDIDATE = {
    "query": "Staj defteri nereye teslim edilir?",
    "expected_answer": "Bölüm sekreterliğine.\nTel: 0380 000 00 00",
    "source_url": "https://ornek.edu.tr/staj",
    "no_personal_data": True,
}


def test_aday_onay_ve_temiz_soru_ister(client):
    http, _ = client
    post = lambda **change: http.post("/admin/candidates", json={**CANDIDATE, **change})
    assert post(no_personal_data=False).status_code == 422
    assert http.post("/admin/candidates", json={k: v for k, v in CANDIDATE.items() if k != "no_personal_data"}).status_code == 422
    assert post(query="Numaram 2110205012, staj?").status_code == 400
    assert post(query="[numara] numaralı öğrenciyim, staj?").status_code == 400  # maskeden kalan etiket
    assert post(expected_answer="").status_code == 422
    assert post(source_url="javascript:alert(1)").status_code == 422
    assert http.get("/admin/candidates").json()["items"] == []

    created = post()
    assert created.status_code == 201 and created.json()["expected_answer"] == CANDIDATE["expected_answer"]  # birim telefonu kalir
    assert post(query="STAJ DEFTERİ nereye teslim edilir").status_code == 409
    assert post(query="Belgesi olmayan soru", source_url="").status_code == 201


def test_aday_silinir(client):
    http, _ = client
    candidate = http.post("/admin/candidates", json=CANDIDATE).json()
    assert http.delete(f"/admin/candidates/{candidate['id']}").status_code == 200
    assert http.delete(f"/admin/candidates/{candidate['id']}").status_code == 404
    assert http.get("/admin/candidates").json()["items"] == []


def test_aday_doksan_gunluk_silmeye_girmez(tmp_path):
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    clock = lambda: now.timestamp()
    path = tmp_path / "kayit.db"
    CandidateStore(path, clock).add(query="Kalıcı aday", expected_answer="cevap")
    log = QuestionLog(path, clock)
    log.add(query="geçici soru", status="kaynak_yok")
    now += timedelta(days=400)
    assert QuestionLog(path, clock).recent() == []
    assert CandidateStore(path, clock).purge() == 0
    assert [row["query"] for row in CandidateStore(path, clock).all()] == ["Kalıcı aday"]


def test_inen_json_olcum_betigiyle_dogrudan_okunur(client, tmp_path):
    from tests.eval_answers import BEHAVIORS, load_eval_cases

    http, _ = client
    http.post("/admin/candidates", json=CANDIDATE)
    http.post("/admin/candidates", json={**CANDIDATE, "query": "Where do I hand in the logbook?", "language": "en"})
    response = http.get("/admin/candidates.json")
    assert response.headers["content-disposition"] == 'attachment; filename="test_candidates.json"'
    path = tmp_path / "test_candidates.json"
    path.write_bytes(response.content)
    known = dict(BEHAVIORS)
    try:
        cases, _ = load_eval_cases(str(path))
        assert [case["turns"] for case in cases] == [[CANDIDATE["query"]], ["Where do I hand in the logbook?"]]
        assert "Bölüm sekreterliğine." in BEHAVIORS[cases[0]["behavior"]]
        assert cases[1]["behavior"].endswith("_en")
        assert {"id", "category", "source_url"} <= set(cases[0])
    finally:
        BEHAVIORS.clear()
        BEHAVIORS.update(known)


def test_bot_aday_ve_kayitlari_okumaz():
    """Kullanici sorulari ve begeniler botun cevabini kendiliginden degistirmemeli."""
    names = ("core.candidates", "question_log", "question_groups", "core.feedback", "FEEDBACK_DB_PATH")
    for path in [*(ROOT / "core").glob("*.py"), *(ROOT / "pipeline").glob("*.py")]:
        if path.name in {"candidates.py", "question_log.py", "question_groups.py", "feedback.py", "sqlite_store.py", "settings.py", "privacy.py"}:
            continue
        text = path.read_text(encoding="utf-8")
        assert not [name for name in names if name in text], path.name
