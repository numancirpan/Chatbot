"""Arayuz dili verilmediginde Ingilizce soru tanimasi (core/prompts.py looks_english)."""
import pytest

from core.prompts import looks_english, needs_turkish_search


@pytest.mark.parametrize("query", ["How do I apply for the double major program (ÇAP)?",
                                   "What is the address of Düzce University student affairs?",
                                   "Is the internship mandatory?"])
def test_ingilizce_soru_taninir(query):
    assert looks_english(query)
    assert needs_turkish_search(query, "en")


@pytest.mark.parametrize("query", ["Staj kaç gün?", "ÇAP için ortalama kaç olmalı?", "staj kac gun",
                                   "Erasmus için başvuru ne zaman?", "Can Hoca'nın dersi için devam zorunlu mu?"])
def test_turkce_soru_ingilizce_sanilmaz(query):
    assert not looks_english(query)
