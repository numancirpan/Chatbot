"""Tarih soran soruda guncel akademik takvimin ilgili satiri aday listesine girer (core/takvim.py)."""
import os

import pytest

from core.takvim import asks_date, calendar_query, newest_calendar_indexes, promote_calendar_rows
from tests.test_uluslararasi_hedef import ROOT, _bm25_bot


@pytest.mark.parametrize("query", ["Ders kaydı ne zaman başlar?", "Harç için son gün ne?", "Final sınavları hangi tarihte?",
                                   "When does registration start?"])
def test_tarih_sorusu_taninir(query):
    assert asks_date(query)


@pytest.mark.parametrize("query", ["Devamsızlık sınırı nedir?", "Transkript nereden alınır?", "Zamanında yatırmazsam ne olur"])
def test_tarih_sormayan_soru_taninmaz(query):
    assert not asks_date(query)


def test_harc_takvimde_ders_kaydi_olarak_aranir():
    text = calendar_query("Harç ne zaman yatırılır?")
    assert "harc" in text and "ders kayitlari" in text and "zaman" not in text


def test_en_yeni_takvim_secilir_fakulte_takvimi_secilmez():
    chunks = [{"source_title": "2025-2026 Eğitim-Öğretim Yılı Akademik Takvimi"},
              {"source_title": "2026-2027 Eğitim-Öğretim Yılı Akademik Takvimi"},
              {"source_title": "2027-2028 Eğitim-Öğretim Yılı Tıp Fakültesi Akademik Takvimi"},
              {"source_title": "Yönetmelik"}]
    assert newest_calendar_indexes(chunks) == [1]


class _Scores:
    def get_scores(self, tokens):
        return [1.0] * 6


def test_eksik_satir_ikinci_siradan_sonra_eklenir_digerleri_atilmaz():
    chunks = [{"content": f"metin {i}"} for i in range(4)] + [
        {"content": "GÜZ | Başlangıç: 7.09.2026 | Açıklama: Güz Yarıyılı Ders Kayıtları"},
        {"content": "GÜZ | Başlangıç: 3.01.2027 | Açıklama: Bütünleme Sınavları"}]
    ranked = [0, 1, 2, 3]
    out = promote_calendar_rows(ranked, chunks, "Ders kaydı ne zaman başlar?", _Scores(), k=3, calendar=[4, 5])
    assert out[:3] == [0, 1, 4] and set(out) == {0, 1, 2, 3, 4}
    assert promote_calendar_rows(ranked, chunks, "Ders kaydı nasıl yapılır?", _Scores(), k=3, calendar=[4, 5]) == ranked
    assert promote_calendar_rows(ranked, chunks, "Staj ne zaman yapılır?", _Scores(), k=3, calendar=[4, 5]) == ranked


@pytest.fixture(scope="module")
def session():
    if not os.path.exists(os.path.join(ROOT, "data", "chunks.json")):
        pytest.skip("chunks.json yok")
    return _bm25_bot()


@pytest.mark.parametrize("query,row", [("Harç ne zaman yatırılır?", "Ders Kayıtları"),
                                       ("Kayıt yenileme ne zaman?", "Ders Kayıtları"),
                                       ("Yaz okulu ne zaman başlıyor?", "Yaz Okulu")])
def test_gercek_veride_satir_ilk_onda(session, query, row):
    calendar = {session.chunks[i]["chunk_id"] for i in session._calendar_indexes()}
    top = session.hybrid_search(query, k=10)
    assert any(c["chunk_id"] in calendar and row in c["content"] for c in top)
