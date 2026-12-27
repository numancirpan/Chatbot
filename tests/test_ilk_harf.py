"""Cevabin ilk harfi buyuk olur (core/text.py capitalize_first). Model gerekmez."""

import pytest

import core.chatbot as chatbot
from core.text import capitalize_first
from tests.conftest import RecordingProvider

QUESTION = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("evet, sorun olmaz [Kaynak 2].", "Evet, sorun olmaz [Kaynak 2]."),
        ("istediğiniz dönem", "İstediğiniz dönem"),
        ("ısrarla", "Israrla"),
        ("şartları", "Şartları"),
        ("**evet**, olur", "**Evet**, olur"),
        ("Hayır.", "Hayır."),
        # Degismeyenler
        ("24 AKTS alınabilir", "24 AKTS alınabilir"),
        ("[Kaynak 1] uyarınca", "[Kaynak 1] uyarınca"),
        ('"staj dersi" ifadesi', '"staj dersi" ifadesi'),
        ("e-Devlet üzerinden", "e-Devlet üzerinden"),
        ("obs.duzce.edu.tr adresinden", "obs.duzce.edu.tr adresinden"),
        ("", ""),
    ],
)
def test_ilk_harf(text, expected):
    assert capitalize_first(text) == expected


def test_ingilizcede_i_noktasiz_buyur():
    assert capitalize_first("in the fall term", "en") == "In the fall term"


@pytest.mark.parametrize("greeting", ["", "Sayın öğrencimiz, ", "Sayın öğrencimiz,\n"])
def test_cevap_ve_akis_buyuk_harfle_baslar(no_models, monkeypatch, greeting):
    provider = RecordingProvider(
        answer={"alinti": ["Test kanit cumlesi. [Kaynak 1]"], "cevap": f"{greeting}istediğiniz dönem alabilirsiniz [Kaynak 1]."}
    )
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    tokens = []
    result = chatbot.RAGChatbot().chat(QUESTION, on_event=lambda kind, data: kind == "token" and tokens.append(data))
    assert result["cevap"].startswith("Sayın öğrencimiz,\nİstediğiniz dönem alabilirsiniz [Kaynak 1].")
    assert "".join(tokens)[:1] in {"İ", "S"}
