"""Belgelerin cdn.duzce.edu.tr'den content.duzce.edu.tr'ye tasinmasi (core/doc_urls.py ve kullananlar)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))

from core.doc_urls import current_document_url, document_guid, is_document_path, source_key  # noqa: E402

GUID = "e61c395b-bd05-4300-b312-0753ab748943"
OLD = f"https://cdn.duzce.edu.tr/File/GetFile/{GUID}"
NEW = f"https://content.duzce.edu.tr/file/{GUID}"  # Numan'in tarayicida actigi adres


def test_eski_adres_yeni_adrese_cevrilir():
    assert current_document_url(OLD) == NEW
    assert current_document_url(OLD + "#devam-zorunlulugu") == NEW + "#devam-zorunlulugu"
    assert current_document_url(NEW) == NEW
    # Kimligi olmayan elle yazilmis adres ve diger siteler degismez
    assert current_document_url("https://cdn.duzce.edu.tr/File/GetFile/yatay-gecis-yonergesi#x").endswith("yonergesi#x")
    assert current_document_url("https://bm.mf.duzce.edu.tr/sayfa/4a82/staj") == "https://bm.mf.duzce.edu.tr/sayfa/4a82/staj"


def test_ayni_belge_ayni_anahtar():
    assert document_guid(OLD) == document_guid(NEW) == GUID
    assert source_key(OLD) == source_key(NEW) == source_key(NEW.upper().replace("HTTPS", "https"))
    assert source_key(OLD + "#a") == source_key(NEW + "#a") != source_key(NEW)
    assert document_guid("https://panel.duzce.edu.tr//Dosya/GetFile/0bf859f9-969c-4171-b6ae-356555f8dd99")
    assert is_document_path(NEW) and not is_document_path("https://content.duzce.edu.tr/file/abc")


def test_crawler_yeni_adresi_belge_sayar():
    from test_crawler import _offline_crawler

    c = _offline_crawler()
    c.allowed_document_hosts.add("content.duzce.edu.tr")
    source = "https://www.duzce.edu.tr/sayfa/a7b8/universitemiz-mevzuati"
    assert c.is_document_url(NEW)
    assert c._link_decision(NEW, source) == (True, "belge")
    html = f'<a href="{OLD}">Lisans Yönetmeliği</a><a href="{NEW}">aynı belge</a>'
    assert c._links(html, source) == [NEW]  # eski adres yeniye cevrildi, tek baglanti kaldi


def test_eski_cdn_kaydi_yeni_tam_metinle_degisir_ve_tasinan_belge_denenir(monkeypatch):
    from test_crawler import _offline_crawler

    other_old = "https://cdn.duzce.edu.tr/File/GetFile/0a10d86d-7915-4164-b60b-2e4d3ac59f19"
    previous = {
        OLD: {"url": OLD, "icerik": "eski kesik metin", "kategori": "merkezi_mevzuat"},
        other_old: {"url": other_old, "icerik": "eski yaz okulu", "kategori": "merkezi_mevzuat"},
        OLD + "#devam-zorunlulugu": {"url": OLD + "#devam-zorunlulugu", "icerik": "ek kaynak"},
    }
    c = _offline_crawler(previous)
    c.results = [{"url": NEW, "icerik": "yeni tam metin"}]  # sayfadan yeni adresle bulundu
    fetched = []

    def fake_process(url, category):
        fetched.append(url)
        return {"url": url, "icerik": "yaz okulu tam metin", "kategori": category}

    monkeypatch.setattr(c, "process_url", fake_process)
    c.retry_moved_documents()
    # Hicbir sayfanin baglanti vermedigi eski belge yeni adresinden indirildi; #bolumlu ek kaynak indirilmedi
    assert fetched == ["https://content.duzce.edu.tr/file/0a10d86d-7915-4164-b60b-2e4d3ac59f19"]
    assert c.results[-1]["eski_url"] == other_old
    c.keep_previous_records()
    kept = [r["url"] for r in c.kept_records]
    assert OLD not in kept and other_old not in kept  # ikisi de yeni kayitla degisti, kopya yok
    assert kept == [OLD + "#devam-zorunlulugu"]


def test_ek_kaynak_yeni_adresli_kaydi_gunceller(tmp_path, monkeypatch):
    import merge_supplemental_sources as merge

    kb = tmp_path / "knowledge_base.json"
    sup = tmp_path / "supplemental_sources.json"
    kb.write_text(json.dumps([{"url": NEW, "icerik": "taranan metin", "kategori": "merkezi_mevzuat"}]), encoding="utf-8")
    sup.write_text(json.dumps([
        {"url": OLD, "icerik": "elle yazilmis metin", "kategori": "merkezi_mevzuat"},
        {"url": OLD + "#devam-zorunlulugu", "icerik": "devam bolumu", "kategori": "devamsizlik"},
    ]), encoding="utf-8")
    monkeypatch.setattr(merge, "KNOWLEDGE_BASE_PATH", kb)
    monkeypatch.setattr(merge, "SUPPLEMENTAL_PATH", sup)
    merge.main()
    records = json.loads(kb.read_text(encoding="utf-8"))
    assert len(records) == 2  # ayni belge guncellendi, #bolum ayri kayit olarak eklendi (eskisi gibi)
    assert records[0]["icerik"] == "elle yazilmis metin"


def test_kullaniciya_yeni_adres_gosterilir():
    from core.chatbot import RAGChatbot

    bot = RAGChatbot.__new__(RAGChatbot)
    bot.last_cited_indexes = []
    bot._answer_should_show_sources = lambda answer: True
    bot._source_title = lambda result: "Lisans Yönetmeliği"
    sources = bot._format_sources([{"source_url": OLD, "kategori": "yonetmelik"}, {"source_url": NEW, "kategori": "yonetmelik"}], "cevap")
    assert [s["url"] for s in sources] == [NEW]  # eski adres cevrildi, ayni belge iki kez listelenmedi


def test_golden_eski_adresle_de_olculur(monkeypatch, tmp_path):
    import tests.test_retrieval as retrieval

    golden = [g for g in json.loads((ROOT / "data" / "golden_questions.json").read_text(encoding="utf-8"))
              if "cdn.duzce.edu.tr" in g["source_url"]][:3]
    assert golden
    chunks = [{"source_url": current_document_url(g["source_url"]), "content": "x"} for g in golden]
    fake_root = tmp_path
    (fake_root / "data").mkdir()
    (fake_root / "data" / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    (fake_root / "data" / "golden_questions.json").write_text(json.dumps(golden), encoding="utf-8")
    monkeypatch.setattr(retrieval, "ROOT", fake_root)
    assert len(retrieval.load_cases()) == len(golden)


def test_guncel_akademik_takvim():
    from core.doc_urls import CURRENT_CALENDAR, resolve_source_url
    chunks = [
        {"source_title": "2026-2027 Eğitim-Öğretim Yılı Akademik Takvimi", "source_url": "https://x/2026"},
        {"source_title": "2027-2028 Eğitim-Öğretim Yılı Lisansüstü Akademik Takvimi", "source_url": "https://x/lu"},
        {"source_title": "2025-2026 Eğitim-Öğretim Yılı Tıp Fakültesi Akademik Takvimi", "source_url": "https://x/tip"},
    ]
    assert resolve_source_url(CURRENT_CALENDAR, chunks) == "https://x/2026"
    assert resolve_source_url("https://x/baska", chunks) == "https://x/baska"
    assert resolve_source_url(CURRENT_CALENDAR, []) == ""
