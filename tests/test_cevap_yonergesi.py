"""Cevap yonergesi (26 Ara): kanittaki bilgi tam yazilir, kismi cevap verilir, uydurma korumasi aynen kalir (modelsiz)."""

import pytest

from tests.conftest import RecordingProvider

QUESTION = "Yaz okulunda en fazla kaç AKTS ders alınabilir?"


@pytest.fixture
def ask(no_models, monkeypatch):
    import core.chatbot as chatbot

    def run(question=QUESTION, *, answer=None, language="tr"):
        provider = RecordingProvider(answer=answer)
        monkeypatch.setattr(chatbot, "get_provider", lambda: provider)
        result = chatbot.RAGChatbot().chat(question, language=language)
        return result, provider.calls[-1]["prompt"] if provider.calls else ""

    return run


def test_istem_kismi_cevabi_tarihi_ve_tum_kosullari_ister(ask):
    _, prompt = ask()
    assert "doğrudan ya da kısmen cevaplayan" in prompt
    assert "HEPSİNİ yaz" in prompt and "[Kaynak n] etiketini ekle" in prompt
    assert "bulduğun kısmı yaz" in prompt and "bu konuda belgelerde bilgi bulunmuyor" in prompt
    assert "tarihi cevapta aynen yaz" in prompt
    assert "aynı olduğunu iddia etme" in prompt
    # Uydurma korumasi duruyor.
    assert "Alıntıda olmayan sayı, tarih, süre veya koşul ekleme" in prompt
    assert '"alinti" boşsa' in prompt


def test_nerede_yayimlandigi_sorusunda_sayfanin_kendisi_cevaptir(ask):
    """30 Ara: 1. kanit Akademik Takvim sayfasiydi, bot "nerede yayınlandığına ulaşılamadı" dedi."""
    _, prompt = ask()
    assert "sayfanın adını ve URL'sini yaz" in prompt


@pytest.mark.parametrize("language", ["tr", "en"])
def test_ilk_cumle_sorulan_seyin_kendisidir(ask, language):
    """30 Ara, canlı: "Kaç AKTS ile mezun oluyorum" cevabı belgenin "emin olmanız gerekir" talimatıyla başladı, sayı sona kaldı."""
    _, prompt = ask(language=language)
    assert "ilk cümlesi sorulan şeyin kendisi olsun" in prompt
    assert "Koşulu, istisnayı ve ayrıntıyı sonraki cümlelerde yaz, atlama" in prompt


def test_ingilizce_istemde_de_ayni_kurallar(ask):
    _, prompt = ask(language="en")
    assert "İNGİLİZCE" in prompt and "HEPSİNİ yaz" in prompt and "[Kaynak n] etiketini ekle" in prompt
    # Eksik kisim cumlesi Ingilizce cevapta Ingilizce: Turkce sabit cumle Ingilizce cevaba girmesin.
    assert "the documents do not contain information on this part" in prompt
    assert "bu konuda belgelerde bilgi bulunmuyor" not in prompt


def test_alinti_yoksa_cevap_ne_derse_desin_bilgi_yok(ask):
    # Model alinti vermeden "cevap" uydurursa kod yine "bilgi yok" der; yeni yonerge bunu degistirmez.
    result, _ = ask(answer={"alinti": [], "cevap": "Yaz okulunda en fazla 20 AKTS alınır [Kaynak 1]."})
    assert result["durum"] == "kaynak_yok" and result["kaynaklar"] == []
    assert "20 AKTS" not in result["cevap"]


def test_cevap_icindeki_kaynak_numarasi_korunur_ve_kaynak_listesine_girer(ask):
    answer = {"alinti": ["Test kanit cumlesi. [Kaynak 2]"], "cevap": "Sayın öğrencimiz, test cevabı [Kaynak 2]."}
    result, _ = ask(answer=answer)
    assert "[Kaynak 2]" in result["cevap"]
    assert [s.get("kaynak_no") for s in result["kaynaklar"]] == [2]
