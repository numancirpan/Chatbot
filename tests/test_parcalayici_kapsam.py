"""Parcalayici belgelerin metnini sessizce kesmesin.

Eskiden trim_to_relevant_start her belgede "staj raporu" gibi bir ifadeden oncesini siliyordu:
staj yonergelerinin ilk maddeleri ve bolum staj sayfasindaki "25 is gunu" cumlesi veriye hic
girmiyordu. Bu testler hem kuralin kendisini hem de gercek veride kapsami denetler.
"""

import json
from pathlib import Path

import pytest

from pipeline import smart_chunker
from pipeline.smart_chunker import clean_text, looks_like_navigation, process_entry, should_skip_chunk, trim_to_relevant_start

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_BASE = ROOT / "data" / "knowledge_base.json"
MIN_DOCUMENT_COVERAGE = 0.8  # PDF/DOCX metninin en az bu kadari parcalara girmeli (olculen en dusuk: 0.88)

MENU = (
    "Başkanlığımız Hakkımızda Yönetim Organizasyon Şeması Kalite Kalite Komisyon Üyelerimiz Birim İç "
    "Değerlendirme Raporları Sayısal Bilgiler Kalite Komisyonu Toplantı Tutanakları 2026 Yılı Kalite "
    "Komisyonu Toplantı Tutanakları 2025 Yılı Stratejik Amaç ve Hedefler İletişim Duyurular Haberler "
) * 4
CONTENT = (
    "Bilgisayar Mühendisliği öğrencilerimizin 5. ve 7. yarıyıllarda 25 iş günü staj yapma zorunluluğu "
    "bulunmaktadır. Bu sebeple en geç 4. yarıyılın Bahar döneminde staj yeri aramaya başlayabilirsiniz. "
    "Yaz döneminde stajını yapan öğrencilerin stajı takip eden yarıyılda OBS'de staj dersini almaları "
    "gerekmektedir. Dekanlık tarafından belirlenen staj tarihlerini SBS sisteminden görebilirsiniz. "
) * 3
TAIL = "Staj raporu tüm sayfaları imzalı ve kaşeli olacak şekilde bir ay içinde SBS'ye yüklenir. " * 3


def test_navigation_detection():
    assert looks_like_navigation(MENU)
    assert not looks_like_navigation(CONTENT)
    links = "2024-2025 Eğitim-Öğretim Yılı Akademik Takvimi için tıklayınız. " * 10
    assert looks_like_navigation(links)  # baglanti listesi cumle sayilmaz


def test_html_menu_before_marker_is_trimmed():
    text = MENU + TAIL
    trimmed = trim_to_relevant_start(text, "https://example.edu.tr/duyuru/1/x", "html")
    assert trimmed.startswith("Staj raporu") or len(trimmed) < len(text) - 500


def test_html_content_before_marker_is_kept():
    text = CONTENT + TAIL
    assert trim_to_relevant_start(text, "https://example.edu.tr/sayfa/1/staj", "html") == text


def test_elle_secilmis_sayfanin_basi_atilmaz(monkeypatch):
    """Tarih satirlari menuye benzer (cumle degil); secilmis sayfada bilgi olarak kalir."""
    dates = ("İşletmede Mesleki Eğitim Başlangıç 08.02.2027\n\nİşletmede Mesleki Eğitim Bitiş 04.06.2027\n\n"
             "Başvuru Tarihleri 02.11.2026-15.01.2027\n\n") * 6
    entry = {"url": "https://ybs.if.duzce.edu.tr/sayfa/fff1/isletme", "icerik": dates + TAIL, "icerik_tipi": "html",
             "baslik": "Yönetim Bilişim Sistemleri - İşletmede Mesleki Eğitim"}
    monkeypatch.setattr(smart_chunker, "_listed_keys", frozenset)
    first = "İşletmede Mesleki Eğitim Başlangıç 08.02.2027"
    assert not process_entry(entry)[0]["content"].startswith(first)
    monkeypatch.setattr(smart_chunker, "_listed_keys", lambda: {smart_chunker.document_key(entry["url"])})
    assert process_entry(entry)[0]["content"].startswith(first)


def test_documents_are_never_trimmed():
    text = MENU + TAIL
    for content_type in ("pdf", "docx"):
        assert trim_to_relevant_start(text, "https://example.edu.tr/file/1", content_type) == text


@pytest.mark.skipif(not KNOWLEDGE_BASE.exists(), reason="knowledge_base.json yok")
def test_every_document_keeps_its_text():
    """Her PDF/DOCX belgesinde temizlenmis metnin en az %80'i parcalara girmeli."""
    entries = json.loads(KNOWLEDGE_BASE.read_text(encoding="utf-8"))
    short = []
    for entry in entries:
        raw = entry.get("icerik", "").strip()
        if entry.get("icerik_tipi") not in ("pdf", "docx") or len(raw) < 1000:
            continue
        chunks = process_entry(entry)
        if not chunks:
            continue  # ikili/bos belge ya da kaynak kuraliyla disarida
        total = len(" ".join(clean_text(raw).split()))
        kept = sum(len(" ".join(c["content"].split())) for c in chunks)
        if kept / total < MIN_DOCUMENT_COVERAGE:
            short.append((round(kept / total, 2), entry.get("baslik") or entry["url"]))
    assert not short, f"metni kesilen belgeler: {sorted(short)[:10]}"


def test_word_table_with_the_word_personel_is_not_menu_noise():
    """Menude "Akademik Personel | Idari Personel" gurultudur; Word tablosunda ayni kelime ogrencinin isidir."""
    text = "ONAY | Kayıt Görevlisi Personeli | Adı Soyadı\n" + "Öğrenci ders ücretini yatırdıktan sonra form onaylanır. " * 4
    assert not should_skip_chunk(text, {"icerik_tipi": "docx"})
    assert should_skip_chunk(text, {"icerik_tipi": "html"})
