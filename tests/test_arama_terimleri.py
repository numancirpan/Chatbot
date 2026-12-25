"""Ogrencinin kullandigi ama belgelerde gecmeyen terimler (core/intents.py, modelsiz)."""

import pytest

from core.intents import expand_search_terms


@pytest.mark.parametrize("query", ["Add-drop haftası ne zaman?", "add drop son gün", "ADD-DROP döneminde ders eklenir mi"])
def test_add_drop_belgedeki_karsiligiyla_aranir(query):
    assert expand_search_terms(query).endswith("ders ekleme silme")
    assert expand_search_terms(query).startswith(query)  # sorunun kendisi degismez


def test_terim_yoksa_soru_aynen_kalir():
    assert expand_search_terms("Yaz okulunda en fazla kaç AKTS alınabilir?") == "Yaz okulunda en fazla kaç AKTS alınabilir?"
