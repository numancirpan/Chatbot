"""Cevaptan sonraki hazir sorular ve bolum iletisimi: secim kurallari, veri dosyalari ve API (modelsiz)."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core.intents import PROGRAM_SCOPE_LABELS, TOPIC_LABELS
from core.next_steps import contact, suggest

ROOT = Path(__file__).resolve().parents[1]
BM, MM = "bilgisayar_muhendisligi", "makine_muhendisligi"
QUESTIONS = json.loads((ROOT / "data/onerilen_sorular.json").read_text(encoding="utf-8"))["sorular"]
CONTACTS = json.loads((ROOT / "data/bolum_iletisim.json").read_text(encoding="utf-8"))


def test_ayni_konudan_ve_bolumun_kendi_sorulari():
    found = suggest("Zorunlu staj kaç gün?", BM, limit=3)
    assert len(found) == 3 and all("taj" in question for question in found)
    assert "Zorunlu staj kaç gün?" not in found  # sorulan soru yeniden onerilmez
    assert suggest("Zorunlu staj kaç gün?", MM, limit=3)[0] not in found  # Makine'nin sorulari ayri


def test_daha_once_sorulan_onerilmez():
    first = suggest("Yaz okulu ne zaman?", BM, limit=2)
    later = suggest("Yaz okulu ne zaman?", BM, limit=2, asked=first)
    assert first and later and not set(first) & set(later)


@pytest.mark.parametrize("question", ["Hava nasıl?", "Yemekhane saat kaçta açılıyor?", "Where can I get a parking permit?"])
def test_yakin_soru_yoksa_ilgisiz_soru_onerilmez(question):
    assert suggest(question, "", limit=3) == []


def test_baska_bolumun_staj_sorusu_gosterilmez():
    assert suggest("Zorunlu staj kaç gün?", "orman_muhendisligi", limit=3) == []


def test_ingilizce_soruya_ingilizce_oneri():
    found = suggest("What GPA do I need for a double major?", BM, "en", limit=2)
    assert "When can I apply for the double major program (ÇAP)?" in found


def test_konusuz_takip_sorusunda_cevabin_konusu_kullanilir():
    assert suggest("Peki ikiye bölebilir miyim?", BM, limit=2) == []
    assert len(suggest("Peki ikiye bölebilir miyim?", BM, limit=2, topic="staj")) == 2


def test_soru_dosyasi():
    golden = {case["id"]: case["query"] for case in json.loads((ROOT / "data/golden_questions.json").read_text(encoding="utf-8"))}
    pilots = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((ROOT / "data").glob("pilot_*_questions.json"))]
    measured = {**golden, **{case["id"]: case["turns"][0] for pilot in pilots for case in pilot["cases"]}}
    program_of = {case["id"]: pilot["program"] for pilot in pilots for case in pilot["cases"]}
    for item in QUESTIONS:
        assert item["konu"] in TOPIC_LABELS and item["en"]
        assert item.get("bolum") is None or item["bolum"] in PROGRAM_SCOPE_LABELS
        assert measured[item["olcum"]] == item["tr"]  # olculen soru neyse o gosterilir
        assert program_of.get(item["olcum"], item.get("bolum")) == item.get("bolum")  # bolumun sorusu baska bolumde cikmaz
    assert len({(item["tr"], item.get("bolum")) for item in QUESTIONS}) == len(QUESTIONS)


def test_genel_soru_bolum_sordurmaz():
    from core.chatbot import RAGChatbot

    bot = RAGChatbot.__new__(RAGChatbot)
    assert [q["tr"] for q in QUESTIONS if "bolum" not in q and bot._should_require_program_scope(q["tr"])] == []


def test_iletisim_dosyasi_yalniz_resmi_birim_bilgisi():
    units = [*CONTACTS["birimler"].values(), CONTACTS["varsayilan"]]
    for unit in units:
        assert re.fullmatch(r"https://(?:\w+\.)*duzce\.edu\.tr/\S+", unit["kaynak"])
        # Birim adresi: kisi adresleri (adsoyad@) yazilmaz.
        assert unit["eposta"] in {"mf@duzce.edu.tr", "if@duzce.edu.tr", "of@duzce.edu.tr", "stf@duzce.edu.tr", "ogrenciisleri@duzce.edu.tr"}
        assert re.fullmatch(r"0380 \d{3} \d{2} \d{2}", unit.get("telefon", "0380 000 00 00"))
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", CONTACTS["kontrol"])


def test_arayuzdeki_her_bolumun_iletisimi_var():
    site = (ROOT / "web/src/config/site.ts").read_text(encoding="utf-8")
    programs = [value for value in re.findall(r'\{ value: "(\w*)", label', site) if value]
    assert len(programs) >= 6 and all(program in CONTACTS["birimler"] for program in programs)


def test_iletisim_bolum_yoksa_ogrenci_isleri():
    assert contact(BM)["dahili"] == "4672" and contact(BM, "en")["birim"] == "Computer Engineering Department Office"
    assert contact("")["birim"] == contact("bilinmeyen")["birim"] == "Öğrenci İşleri Daire Başkanlığı"
    assert contact("")["telefon"] is None  # sayfada yazmiyor; uydurulmaz


def test_sunucu_imajina_veri_dosyalari_girer():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "data/onerilen_sorular.json" in dockerfile and "data/bolum_iletisim.json" in dockerfile


@pytest.fixture
def ask(no_models, monkeypatch):
    import api
    import core.chatbot as chatbot
    from tests.conftest import RecordingProvider

    provider = RecordingProvider()
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    monkeypatch.setattr(api, "_engine", None)
    monkeypatch.setattr(api, "_sessions", type(api._sessions)())
    http = TestClient(api.app)

    def run(query, program=BM, answer=None, error=None, **extra):
        provider.answer = answer or {"alinti": ["Test. [Kaynak 1]"], "cevap": "Bu bir test cevabıdır [Kaynak 1]."}
        provider.error = error
        return http.post("/chat", json={"query": query, "program_scope": program, "session_id": program or "genel", **extra}).json()

    run.http, run.provider = http, provider
    return run


def test_api_duruma_gore_oneri_ve_iletisim_verir(ask):
    from core.llm import LLMError

    question = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"
    answered = ask(question)
    assert answered["durum"] == "yanit" and len(answered["oneriler"]) == 2 and answered["iletisim"] is None
    assert len(ask.provider.calls) == 1  # oneri icin ayrica dil modeline gidilmez

    missing = ask(question, answer={"alinti": [], "cevap": "yok"})
    assert missing["durum"] == "kaynak_yok" and missing["oneriler"]
    assert missing["iletisim"]["eposta"] == "mf@duzce.edu.tr"

    english = ask("How many ECTS can I take in summer school?", language="en", answer={"alinti": [], "cevap": "none"})
    assert english["iletisim"]["birim"] == "Computer Engineering Department Office"

    for other in (
        ask("merhaba"),
        ask("yaşamak istemiyorum"),
        ask("Zorunlu staj kaç gün?", program=""),
        ask(question, error=LLMError("sinir", quota=True)),
        ask(question, error=LLMError("kapali")),
    ):
        assert other["durum"] not in {"yanit", "kaynak_yok"}
        assert other["oneriler"] == [] and other["iletisim"] is None


def test_oneri_hatasi_cevabi_bozmaz(ask, monkeypatch):
    import core.chatbot as chatbot

    def broken(*args, **kwargs):
        raise OSError("dosya yok")

    monkeypatch.setattr(chatbot, "suggest", broken)
    result = ask("Yaz okulunda en fazla kaç AKTS ders alınabilir?")
    assert result["durum"] == "yanit" and result["oneriler"] == []


def test_akista_son_olay_yeni_alanlari_tasir(ask):
    text = ask.http.post("/chat/stream", json={"query": "Yaz okulu ücreti nasıl hesaplanır?", "program_scope": BM}).text
    done = json.loads(re.search(r"event: done\ndata: (.*)", text)[1])
    assert done["oneriler"] and done["kaynaklar"][0]["dayanaklar"][0]["kaynak_no"] == 1


def test_ana_sayfadaki_ornek_soru_altinda_kendisi_onerilmez():
    """Ayni soru baska kelimeyle yazilinca da: "kaç iş günü" / "kaç gün", "compulsory" / "mandatory"."""
    for query, language, same in (
        ("Zorunlu staj kaç iş günü?", "tr", "Zorunlu staj kaç gün?"),
        ("Staj raporunu ne zamana kadar yüklemeliyim?", "tr", "Staj raporunu ne zaman teslim etmeliyim?"),
        ("How many working days is the compulsory internship?", "en", "How many days is the mandatory internship?"),
        ("When do I have to upload the internship report?", "en", "When do I have to submit my internship report?"),
    ):
        offered = suggest(query, BM, language, limit=2)
        assert len(offered) == 2 and same not in offered


def test_ingilizce_soruda_konu_kelimelerden_bulunur():
    offered = suggest("When do I have to complete my internship application?", BM, "en", limit=2)
    assert offered and all("internship" in question for question in offered)
