"""Gunluk dille sorulan soruda yonetmeligin dogru maddesi kanita girer (core/gunluk_dil.py; yalniz kelime aramasi, modelsiz).

Sorular bu is icin yazildi; golden, heldout ve pilot sorularindan alinmadi.
"""
import pytest

from core.gunluk_dil import _BRIDGES, heading_matches, regulation_phrases
from core.kanit_notlari import outdated_page_line, scholarship_note
from core.prompts import who_line

LISANS = "D.Ü. Lisans Eğitim-Öğretim ve Sınav Yönetmeliği"
YAZ = "D.Ü. Yaz Okulu Yönergesi"
YATAY = "D.Ü. Kurum İçi ve Kurumlar Arası Yatay Geçiş Esaslarına İlişkin Yönerge"
MUAFIYET = "D.Ü. Ders Muafiyeti ve İntibak İşlemleri Uygulama Esasları"

CASES = [
    ("Okul en geç kaç senede bitmeli?", LISANS, "Madde 26 "),
    ("Üniversiteyi en çok ne kadar sürede bitirebilirim?", LISANS, "Madde 26 "),
    ("Okul uzarsa en fazla kaç yıl okuyabilirim?", LISANS, "Madde 26 "),
    ("Eski okulumdaki derslerim sayılır mı?", MUAFIYET, "Madde 5 "),
    ("Başka okulda geçtiğim dersleri burada saydırabilir miyim?", MUAFIYET, "Madde 5 "),
    ("Yoklamadan kalmak için sınır ne?", LISANS, "Madde 15 "),
    ("Derslere hiç gitmesem sınava girebilir miyim?", LISANS, "Madde 15 "),
    ("Hoca notumu yanlış girmiş, ne yapmalıyım?", LISANS, "Madde 32 "),
    ("Hangi durumda okuldan atılırım?", LISANS, "Madde 40 "),
    ("Takdir belgesi almak için ortalama kaç olmalı?", LISANS, "Madde 31 "),
    ("Okul birincisi nasıl seçiliyor?", LISANS, "Madde 36 "),
    ("Aynı okulda bölüm değiştirmek istiyorum, şartları ne?", YATAY, "Madde 6 "),
    ("Başka üniversiteye geçmek için ortalama kaç olmalı?", YATAY, "Madde 11 "),
    ("Dersin ön şartını geçmeden devamını alabilir miyim?", LISANS, "Madde 12 "),
    ("Seçtiğim dersi sonradan değiştirebilir miyim?", LISANS, "Madde 8 "),
    ("Yaz okulunda ders kaç kişiyle açılıyor?", YAZ, "Madde 8 "),
    ("Raporluyken vizeyi kaçırdım ne yapmalıyım?", LISANS, "Madde 27 "),
]


@pytest.fixture(scope="module")
def bot():
    from tests.test_uluslararasi_hedef import _bm25_bot

    return _bm25_bot()


@pytest.mark.parametrize("query,title,madde", CASES)
def test_dogru_madde_kanitta(bot, query, title, madde):
    found = bot.hybrid_search(query, k=20)
    assert any(c["source_title"] == title and (c.get("baglam") or "").startswith(madde) for c in found), [
        (c["source_title"][:40], c.get("baglam")) for c in found
    ]


def test_listenin_basi_degismez(bot, monkeypatch):
    query = "Okul en geç kaç senede bitmeli?"
    after = [c["chunk_id"] for c in bot.hybrid_search(query, k=20)]
    monkeypatch.setattr("core.chatbot.regulation_phrases", lambda _: [])
    before = [c["chunk_id"] for c in bot.hybrid_search(query, k=20)]
    assert after[:15] == before[:15] and after != before


@pytest.mark.parametrize(
    "query",
    ["Staj kaç gün?", "Önce kime başvurmalıyım?", "Yemekhane nerede?", "Transkript nereden alınır?", "Bitirme projesi ne zaman teslim edilir?"],
)
def test_ilgisiz_soruda_kopru_kurulmaz(query):
    assert regulation_phrases(query) == []


def test_sozlukte_cevap_yok():
    assert not any(char.isdigit() for _, phrase in _BRIDGES for char in phrase)


def test_baslik_eslesmesi_maddenin_basligina_bakar():
    assert heading_matches({"baglam": "Madde 15 – Derse devam"}, "derse devam")
    assert not heading_matches({"baglam": "Madde 15"}, "derse devam")
    assert not heading_matches({"baglam": "Madde 7 – Kayıt"}, "derse devam")


def test_tek_bursu_anlatan_belgeye_not_dusulur():
    assert "yalnız Yemek Bursu" in scholarship_note("Düzce Üniversitesi - Ücretsiz Yemek Bursu Desteği", "Bursa nasıl başvururum?")
    assert "yalnız Türkiye Bursları" in scholarship_note("Türkiye Bursları Başarı Burs Programı", "Burs için ortalama kaç olmalı?")
    assert scholarship_note("Düzce Üniversitesi Yemek Bursu Yönergesi", "Yemek bursuna nasıl başvururum?") == ""
    assert scholarship_note("Düzce Üniversitesi Yemek Bursu Yönergesi", "Yemekhane ücreti ne kadar?") == ""
    assert scholarship_note("Burs ve Öğrenim Kredisi Soru-Cevap", "Burs başvurusu ne zaman?") == ""


class _Label:
    newer_rules = (("X Yönergesi", "1 Ağustos 2024"),)


def test_eskimis_sayfa_yonergesiyle_birlikteyse_sorunun_ustunde_hatirlatilir():
    old, new = {"source_title": "Eski Sayfa", "etiket": _Label()}, {"source_title": "X Yönergesi"}
    line = outdated_page_line([new, {"source_title": "Başka"}, old])
    assert line.startswith("[Kaynak 3] eskidir") and "[Kaynak 1] içindedir" in line
    assert outdated_page_line([old]) == "" and outdated_page_line([new]) == ""


def test_kimler_sorusunda_butun_durumlar_istenir():
    assert "ayrı cümlede" in who_line("Tek ders sınavına kimler girebilir?")
    assert who_line("Danışmanım kim?") == "" and who_line("Tek ders sınavı ne zaman?") == ""


def test_ayni_arama_metninin_vektoru_bir_kez_hesaplanir(tmp_path):
    import json

    import numpy as np

    from core.light_search import IDS_FILE, QUERY_CACHE, VECTORS_FILE, NumpyVectorStore

    class Encoder:
        calls = []

        def encode_query(self, text):
            self.calls.append(text)
            return np.array([1.0, 0.0])

    np.save(tmp_path / VECTORS_FILE, np.eye(2, dtype=np.float32))
    (tmp_path / IDS_FILE).write_text(json.dumps(["a", "b"]))
    store = NumpyVectorStore(encoder=Encoder(), vector_dir=str(tmp_path))
    for text in ("staj", "yaz okulu", "staj"):
        assert store.similarity_search(text, k=1)[0].metadata["chunk_id"] == "a"
    assert Encoder.calls == ["staj", "yaz okulu"]
    for n in range(QUERY_CACHE + 5):
        store.query_vector(str(n))
    assert len(store._query_vectors) == QUERY_CACHE  # bellek buyumez
