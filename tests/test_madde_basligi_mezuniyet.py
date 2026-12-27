"""Bolum basliginin altindaki madde basligi maddeye tasinir; "mezuniyet şartı" sorusu yonetmeligin
"mezun olmaya hak kazanmak" ifadesiyle de aranir (modelsiz)."""

import pytest

from core.intents import expand_search_terms
from pipeline.smart_chunker import _article_sections


def test_bolum_basligindan_sonraki_madde_basligi_maddeye_gecer():
    text = (
        "MADDE 35- (1) Sınav evrakı arşive kaldırılır.\n"
        "BEŞİNCİ BÖLÜM\nMezuniyet ve Diplomalar\nMezuniyet ve dereceye giren öğrenciler\n"
        "MADDE 36- (1) Mezun olmaya hak kazanmak için öğrencilerin derslerden başarılı olmaları gerekir.\n"
    )
    sections = [section.strip() for section in _article_sections(text) if section.strip()]
    assert sections[-1].startswith("Mezuniyet ve dereceye giren öğrenciler\nMADDE 36-")


def test_cumle_devami_baslik_sayilmaz():
    text = "MADDE 1- (1) Öğrenciler derslere\nkayıt yaptırır ve\nDers kaydı\nMADDE 2- (1) Ders kaydı yapılır.\n"
    sections = [section.strip() for section in _article_sections(text) if section.strip()]
    assert sections[-1].startswith("MADDE 2-")  # ustteki satir cumle gibi bitmiyor, bolum basligi da yok


@pytest.mark.parametrize(
    "query",
    ["Mezuniyet şartları nelerdir?", "mezun olmak için ne gerekir", "Mezun olabilmek için hangi koşullar var?"],
)
def test_mezuniyet_sarti_yonetmelik_ifadesiyle_aranir(query):
    assert expand_search_terms(query).endswith("mezun olmaya hak kazanmak")


@pytest.mark.parametrize("query", ["Geçici mezuniyet belgesi nereden alınır?", "Mezuniyet başvurusu nasıl yapılır?"])
def test_mezuniyet_belgesi_ve_basvurusu_genisletilmez(query):
    assert expand_search_terms(query) == query
