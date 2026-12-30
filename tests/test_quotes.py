"""Kaynakta gosterilen madde ve alinti: yalniz belgede birebir gecen cumle cikar (modelsiz)."""

import json

import pytest

from core.chatbot import RAGChatbot
from core.quotes import MAX_CHARS, article_number, find_in_text, model_quotes, passages

TEXT = "Süre\nMADDE 5 – (1) Yaz okulunda toplam 24 AKTS kredisini aşmamak\n üzere ders alınabilir. (2) Öğrenci’nin kaydı silinir."


def raw(*quotes):
    return json.dumps({"alinti": list(quotes), "cevap": "cevap"}, ensure_ascii=False)


def chunk(content=TEXT, madde="5", **extra):
    return {"content": content, "madde_no": madde, "chunk_tipi": "yonetmelik_maddesi", "baglam": f"Madde {madde} – Süre", **extra}


def test_satir_sonu_ve_tirnak_bicimi_farki_sayilmaz():
    assert (
        find_in_text("Yaz okulunda toplam 24 AKTS kredisini aşmamak üzere ders alınabilir", TEXT)
        == "Yaz okulunda toplam 24 AKTS kredisini aşmamak üzere ders alınabilir."
    )
    assert find_in_text("(2) Öğrenci'nin kaydı silinir.", TEXT) == "(2) Öğrenci’nin kaydı silinir."  # belgenin yazimi


@pytest.mark.parametrize(
    "quote",
    [
        "Yaz okulunda toplam 30 AKTS kredisini aşmamak üzere ders alınabilir.",  # sayi degismis
        "Yaz okulunda 24 AKTS kredisini aşmamak üzere ders alınabilir.",  # kelime atlanmis
        "az okulunda toplam 24 AKTS kredisini aşmamak",  # kelimenin ortasindan
        "24 AKTS",  # her yerde gecebilecek kadar kisa
        "",
    ],
)
def test_birebir_gecmeyen_alinti_gosterilmez(quote):
    assert find_in_text(quote, TEXT) == ""


def test_kesilen_cumle_isaretlenir():
    text = "Sınava giremeyen öğrenci mazeret sınavına girebilir, ancak finalde bu hak yoktur."
    assert find_in_text("öğrenci mazeret sınavına girebilir", text) == "… öğrenci mazeret sınavına girebilir …"


def test_bir_ogede_iki_alinti_kendi_numarasiyla_ayrilir():
    assert model_quotes(raw("Birinci cümle. [Kaynak 2] İkinci cümle. [Kaynak 3]", "numarasız")) == [
        (2, "Birinci cümle."),
        (3, "İkinci cümle."),
    ]
    assert model_quotes("bozuk json") == [] and model_quotes('{"alinti": null}') == []


def test_madde_son_maddenin_ekine_yazilmaz():
    assert article_number(chunk()) == "5"
    assert article_number(chunk(madde="")) == ""
    assert article_number({**chunk(), "chunk_tipi": "tablo"}) == ""
    # Yurutme maddesinden sonra gelen ek tablo, veride o maddenin numarasini tasiyor.
    assert article_number(chunk("Tablo 1 Derslerin saat ücretleri", "20", baglam="Madde 20 – Yürütme")) == ""
    assert article_number(chunk("Bu yönergeyi Rektör yürütür.", "20", baglam="Madde 20 – Yürütme")) == "20"


def test_birlesik_kanitta_madde_alintinin_gectigi_parcadandir():
    first, second = chunk(), chunk("Ücret\nMADDE 6 – (1) Her ders için ayrıca ücret alınır.", "6")
    evidence = [{**first, "content": first["content"] + "\n" + second["content"]}]
    parts = lambda _: [first, second]  # noqa: E731
    found = passages(raw("Her ders için ayrıca ücret alınır. [Kaynak 1]"), evidence, [1], parts)
    assert found == {1: [{"madde": "6", "alinti": "Her ders için ayrıca ücret alınır."}]}
    # Alinti dogrulanamadi ve kanit iki maddeyi kapsiyor: hangisi oldugu bilinmedigi icin madde de yazilmaz.
    assert passages(raw("Belgede olmayan uzun bir cümle. [Kaynak 1]"), evidence, [1], parts) == {1: [{"madde": None, "alinti": None}]}


def test_dogrulanamayan_alintida_tek_madde_yine_yazilir():
    assert passages(raw("Belgede olmayan uzun bir cümle. [Kaynak 1]"), [chunk()], [1, 7], lambda item: [item]) == {
        1: [{"madde": "5", "alinti": None}]
    }


def test_uzun_alinti_kelime_sonunda_kisalir():
    text = "Uzun bir kural cümlesi " * 60
    [entry] = passages(raw(f"{text} [Kaynak 1]"), [chunk(text)], [1], lambda item: [item])[1]
    assert len(entry["alinti"]) <= MAX_CHARS + 2 and entry["alinti"].endswith(" …")


def test_ayni_belgenin_iki_maddesi_tek_kaynakta_toplanir():
    bot = RAGChatbot.__new__(RAGChatbot)
    bot.last_cited_indexes = [3, 1, 2]
    bot.last_passages = {1: [{"madde": "5", "alinti": "a"}], 3: [{"madde": "9", "alinti": None}]}
    evidence = [{"source_url": f"https://ornek.edu.tr/{name}", "source_title": name, "content": "x"} for name in ("yonerge", "takvim", "yonerge")]
    first, second = bot._format_sources(evidence, "cevap")
    assert (first["kaynak_no"], second["kaynak_no"]) == (3, 2)
    assert first["dayanaklar"] == [
        {"kaynak_no": 3, "madde": "9", "alinti": None},
        {"kaynak_no": 1, "madde": "5", "alinti": "a"},
    ]
    assert second["dayanaklar"] == []


def test_gercek_veriyle_uctan_uca(no_models, monkeypatch):
    """Model kanittan bir cumle kopyalayinca API'ye madde ve belgedeki cumle gider; cevap metni ve istem degismez."""
    import core.chatbot as chatbot
    from tests.conftest import RecordingProvider

    provider = RecordingProvider()
    monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
    bot = chatbot.RAGChatbot("bilgisayar_muhendisligi")
    question = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"
    before = bot.chat(question)
    assert before["kaynaklar"][0]["dayanaklar"][0]["alinti"] is None  # sahte modelin alintisi belgede yok

    number, item = next((n, e) for n, e in enumerate(bot.last_answer_context, 1) if "24 AKTS" in e["content"] and e.get("madde_no"))
    sentence = next(s for s in item["content"].replace("\n", " ").split(". ") if "24 AKTS" in s)
    provider.answer = {"alinti": [f"{sentence} [Kaynak {number}]"], "cevap": f"En fazla 24 AKTS alınabilir [Kaynak {number}]."}
    bot.clear_memory()
    result = bot.chat(question)
    [entry] = result["kaynaklar"][0]["dayanaklar"]
    assert entry["kaynak_no"] == number and entry["madde"].isdigit() and "24 AKTS" in entry["alinti"]
    assert "Madde" not in result["cevap"].split("Dayanak:")[0]
    assert provider.calls[0]["prompt"] == provider.calls[1]["prompt"]


def test_sira_sayisindaki_nokta_cumle_basi_sayilmaz():
    text = "Öğrenciler 5. ve 7. yarıyıllarda 25 iş günü staj yapar."
    assert find_in_text("yarıyıllarda 25 iş günü staj yapar.", text) == "… yarıyıllarda 25 iş günü staj yapar."
    assert find_in_text("Ücret her ders için alınır.", "Kayıt yapılır. Ücret her ders için alınır.") == "Ücret her ders için alınır."
