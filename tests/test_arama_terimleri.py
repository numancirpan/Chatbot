"""Ogrencinin kullandigi ama belgelerde gecmeyen terimler (core/intents.py, modelsiz)."""

import pytest

from core.intents import expand_search_terms


@pytest.mark.parametrize("query", ["Add-drop haftası ne zaman?", "add drop son gün", "ADD-DROP döneminde ders eklenir mi"])
def test_add_drop_belgedeki_karsiligiyla_aranir(query):
    assert expand_search_terms(query).endswith("ders ekleme silme")
    assert expand_search_terms(query).startswith(query)  # sorunun kendisi degismez


def test_terim_yoksa_soru_aynen_kalir():
    assert expand_search_terms("Yaz okulunda en fazla kaç AKTS alınabilir?") == "Yaz okulunda en fazla kaç AKTS alınabilir?"


@pytest.mark.parametrize("query", ["ÇAP başvuruları hangi tarihlerde yapılır?", "ÇAP'a kimler başvurabilir", "çap programı"])
def test_cap_kisaltmasi_cift_anadal_ile_aranir(query):
    assert expand_search_terms(query).endswith("çift anadal")


def test_kisaltma_kelime_icinde_eslesmez():
    assert expand_search_terms("Kaçap mahallesi nerede?") == "Kaçap mahallesi nerede?"
