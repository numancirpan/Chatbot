"""Duyurularin aramaya katilmasi (core/duyuru_arama.py). Ag ve model yok; vektor yerine sahte kodlayici."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

from core.chatbot import RAGChatbot
from core.duyuru_arama import MAX_ANNOUNCEMENTS, AnnouncementSearch, _ranks, build_chunk

TODAY = date(2026, 12, 30)
BM, IM = "bilgisayar_muhendisligi", "insaat_muhendisligi"


def item(code, title, text="", day="2026-12-20", updated=None, files=()):
    return {"kod": code, "adres": f"https://bm.mf.duzce.edu.tr/duyuru/{code}/x", "baslik": title, "metin": text, "yayin": day,
            "guncelleme": updated or day, "ekler": [{"ad": name, "adres": "https://docs.google.com/x"} for name in files]}


def site(*items, units=(BM,), name="Bilgisayar Mühendisliği"):
    return {"site": "bm.mf.duzce.edu.tr", "ad": name, "bolumler": list(units), "duyurular": list(items)}


def search(*sites, encoder=None):
    built = AnnouncementSearch(SimpleNamespace(data={"siteler": list(sites)}), encoder, today=lambda: TODAY)
    built.update()
    return built


def codes(results):
    return [r["chunk_id"].rsplit("/", 1)[1] for r in results if "duyuru" in r]


_engine = []


@pytest.fixture
def bot(no_models):
    if not _engine:  # belgeler bir kez yuklenir; oturumlar arama nesnesini kendi kopyalarina baglar
        _engine.append(RAGChatbot())
    return _engine[0].new_session(BM)


DRONE = item("d1", "Zeplin yarışması başvuruları", "Zeplin yarışması başvuruları 5 Ocak 2027'de bitiyor.", updated="2026-12-28", files=["Başvuru formu", "TIKLAYINIZ"])
QUESTION = "Zeplin yarışması başvurusu ne zaman bitiyor?"


def test_duyuru_yokken_arama_birebir_aynidir(bot):
    questions = [QUESTION, "Staj kaç gün?", "Finaller ne zaman?"]
    before = [bot.hybrid_search(q, k=20) for q in questions]
    bot.announcement_search = search()
    assert [bot.hybrid_search(q, k=20) for q in questions] == before


def test_ilgili_duyuru_basa_gelir_belgelerin_sirasi_degismez(bot):
    before = bot.hybrid_search(QUESTION, k=20)
    bot.announcement_search = search(site(DRONE))
    after = bot.hybrid_search(QUESTION, k=20)
    assert codes(after[:1]) == ["d1"]
    assert after[1:] == before[:19]


def test_modele_giden_metinde_tarihler_ve_ek_adi_var(bot):
    bot.announcement_search = search(site(DRONE))
    first = bot.hybrid_search(QUESTION, k=5)[0]
    assert first["content"].startswith(
        "Bilgisayar Mühendisliği duyurusu, yayımlanma: 20.12.2026, son güncelleme: 28.12.2026 (bugün 30.12.2026)."
    )
    assert "5 Ocak 2027" in first["content"] and "Başvuru formu" in first["content"] and "TIKLAYINIZ" not in first["content"]


def test_ilgisiz_soruya_duyuru_girmez(bot):
    bot.announcement_search = search(site(DRONE))
    assert codes(bot.hybrid_search("Devamsızlık sınırı nedir?", k=5)) == []


def test_baska_bolumun_duyurusu_gelmez_soruda_anilinca_gelir(bot):
    bot.announcement_search = search(site(DRONE, units=[IM], name="İnşaat Mühendisliği"))
    assert codes(bot.hybrid_search(QUESTION, k=20)) == []
    assert codes(bot.hybrid_search(f"İnşaat mühendisliği {QUESTION}", k=20)) == ["d1"]


def test_bolum_belli_degilse_duyuru_girmez(bot):
    bot.announcement_search = search(site(DRONE))
    assert codes(bot.new_session("").hybrid_search(QUESTION, k=20)) == []


def test_eski_duyuru_ve_vefat_haberi_girmez(bot):
    old = dict(DRONE, yayin="2026-08-01", guncelleme="2026-08-01")
    bot.announcement_search = search(site(old))
    assert codes(bot.hybrid_search(QUESTION, k=20)) == []
    assert build_chunk(site(), item("v", "Vefat Haberi", "Acımız büyük")) is None


def test_lisansustu_duyurusu_yalniz_anilinca_gelir(bot):
    bot.announcement_search = search(site(dict(DRONE, baslik="Zeplin ABD yarışması başvuruları")))
    assert codes(bot.hybrid_search(QUESTION, k=20)) == []
    assert codes(bot.hybrid_search(f"Yüksek lisans {QUESTION}", k=20)) == ["d1"]


def test_en_cok_uc_duyuru_ve_toplam_k(bot):
    many = [item(f"z{i}", f"Zeplin yarışması {i}", "Zeplin yarışması başvurusu") for i in range(6)]
    bot.announcement_search = search(site(*many))
    results = bot.hybrid_search(QUESTION, k=20)
    assert len(codes(results)) == MAX_ANNOUNCEMENTS and len(results) == 20


def test_verideki_eski_kopya_yerine_bu_sabahki_hali_kalir(bot):
    page = next(c for c in bot.chunks if "bm.mf.duzce.edu.tr/duyuru/" in c["source_url"])
    fresh = dict(DRONE, adres=page["source_url"])
    results = search(site(fresh)).merge(
        [page], {page["chunk_id"]: 0.001}, [QUESTION], QUESTION, BM, 5, bot.bm25_search, None, lambda _: False, 60, 40
    )
    assert codes(results) == ["d1"] and len(results) == 1


def test_duyuru_aramasi_bozulursa_belgeler_yine_gelir(bot):
    before = bot.hybrid_search(QUESTION, k=5)
    bot.announcement_search = SimpleNamespace(merge=lambda *a: 1 / 0)
    assert bot.hybrid_search(QUESTION, k=5) == before


def test_cevapta_duyuru_kaynak_olur(bot, fake_llm):
    bot.announcement_search = search(site(DRONE))
    result = bot.chat(QUESTION)
    assert "Zeplin yarışması başvuruları 5 Ocak 2027" in fake_llm[-1]["prompt"]
    assert result["kaynaklar"][0]["url"] == DRONE["adres"]
    assert result["kaynaklar"][0]["baslik"] == "Bilgisayar Mühendisliği duyurusu: Zeplin yarışması başvuruları"


def test_yalniz_degisen_duyurunun_vektoru_hesaplanir():
    encoded = []

    def encode(texts, prefix):
        encoded.extend(texts)
        return np.ones((len(texts), 2), dtype=np.float32)

    source = SimpleNamespace(data={"siteler": [site(item("a", "A", "bir"), item("b", "B", "iki"))]})
    built = AnnouncementSearch(source, SimpleNamespace(encode=encode), today=lambda: TODAY)
    built.update()
    built.update()
    assert len(encoded) == 2
    source.data = {"siteler": [site(item("a", "A", "bir"), item("b", "B", "yeni metin"))]}
    built.update()
    assert len(encoded) == 3 and "yeni metin" in encoded[-1]
    assert [e.chunk["chunk_id"][-1] for e in built.entries] == ["a", "b"]


def test_sira_gorunen_belgelere_gore_sayilir():
    documents = np.array([9.0, 8.0, 7.0, 1.0])
    # 0. belge bu ogrenciden sakli: 7,5 puanli duyurunun onunde yalniz 1. belge var.
    assert _ranks(np.array([7.5, 0.0]), documents, lambda i: i == 0, pool=40) == [1, None]
    assert _ranks(np.array([0.5]), documents, lambda i: False, pool=3) == [None]
