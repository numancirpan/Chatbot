"""smart_chunker: site menusu temizligi ve basligin geri kazanilmasi. Ag ve model gerekmez."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT))

import smart_chunker as sc  # noqa: E402

MENU = "Öğrenci E-Posta Sorgulama ve Öğrenme Diploma Takip Harç Ücretleri Akademik Takvim"
ITEM = "İşletmede Mesleki Eğitim, Staj ve Uygulamalı Ders Hakkında Bilgilendirme"


def page(slug, body, extra=""):
    blocks = [MENU, ITEM, "Harç Ücretleri", body]
    if extra:
        blocks.append(extra)
    return {"url": f"https://ogrenciisleri.example.edu.tr/sayfa/ab12/{slug}", "icerik": "\n\n".join(blocks), "icerik_tipi": "html"}


def records():
    return [
        page("sletmede-mesleki-egitim-staj-ve-uygulamali-ders-hakkinda-bilgilendirme",
             "Staj 20-30 iş günü arasında yapılır ve akademik birimin yönergesine bağlıdır."),
        page("harc-ucretleri", "2025-2026 harç ücretleri için ilgili belgeye bakınız ve ödemenizi yapınız."),
        page("yaz-okulu-egitimi", "Yaz okulunda en fazla 24 AKTS ders alınabilir; kayıt tarihleri takvimdedir."),
        page("diploma-takip", "Diploma takibi öğrenci bilgi sisteminden yapılır, belge teslim süresi bildirilir."),
        {"url": "https://cdn.example.edu.tr/File/x.pdf", "icerik": MENU + "\n\nMADDE 1- Bu yönerge ...", "icerik_tipi": "pdf"},
    ]


def test_repeated_menu_blocks_are_removed_from_html_only():
    cleaned, removed = sc.strip_site_boilerplate(records())
    assert removed > 0
    for record in cleaned[:4]:
        assert MENU not in record["icerik"] and ITEM not in record["icerik"]
    assert "20-30 iş günü" in cleaned[0]["icerik"]
    assert MENU in cleaned[4]["icerik"]  # PDF'e dokunulmaz


def test_title_is_recovered_from_menu_item_matching_url():
    cleaned, _ = sc.strip_site_boilerplate(records())
    assert cleaned[0]["baslik"] == ITEM


def test_content_repeated_on_few_pages_is_kept():
    shared = "Sınavlarda uyulması gereken kurallar: sınav salonuna kimlikle girilir."
    data = records()
    data[0]["icerik"] += "\n\n" + shared
    data[1]["icerik"] += "\n\n" + shared  # 4 sayfanin yalnizca 2'sinde: menu degil
    cleaned, _ = sc.strip_site_boilerplate(data)
    assert shared in cleaned[0]["icerik"] and shared in cleaned[1]["icerik"]


def test_block_repeated_within_one_page_is_kept_once():
    data = records()
    data[2]["icerik"] += "\n\n" + data[2]["icerik"].split("\n\n")[3]
    cleaned, _ = sc.strip_site_boilerplate(data)
    assert cleaned[2]["icerik"].count("24 AKTS") == 1


def test_index_text_adds_title_once():
    from core.retrieval import index_text

    chunk = {"source_title": "Çift Anadal ve Yandal", "content": "b) İki programda ortak sayılan dersler..."}
    assert index_text(chunk) == "Çift Anadal ve Yandal\nb) İki programda ortak sayılan dersler..."
    already = {"source_title": "Yaz Okulu Yönergesi", "content": "Yaz Okulu Yönergesi MADDE 1- ..."}
    assert index_text(already) == already["content"]  # baslik zaten basta: tekrar eklenmez
    assert index_text({"content": "metin"}) == "metin"
