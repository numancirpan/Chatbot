"""Ayni tablonun fazla parcasi siranin sonuna gider; "final" aramaya takvimdeki karsiligini ekler (K2 #10, 27 Ara)."""
from core.chatbot import spread_table_chunks
from core.intents import expand_search_terms


def _tablo(url, baslik):
    return {"chunk_tipi": "tablo", "source_url": url, "baglam": baslik}


def test_ayni_tablonun_fazla_parcasi_sona_gider():
    chunks = [_tablo("a", "T1")] * 5 + [{"chunk_tipi": "paragraf", "source_url": "b", "baglam": ""}]
    ranked = [0, 1, 2, 3, 4, 5]
    assert spread_table_chunks(ranked, chunks, per_table=3) == [0, 1, 2, 5, 3, 4]


def test_farkli_tablolar_ayri_sayilir():
    chunks = [_tablo("a", "T1"), _tablo("a", "T1"), _tablo("a", "T2"), _tablo("a", "T2"), _tablo("c", "T1")]
    assert spread_table_chunks([0, 1, 2, 3, 4], chunks, per_table=1) == [0, 2, 4, 1, 3]


def test_tablo_disi_parcalara_dokunulmaz():
    chunks = [{"chunk_tipi": "yonetmelik_maddesi", "source_url": "y", "baglam": "Madde 1"}] * 6
    assert spread_table_chunks(list(range(6)), chunks, per_table=1) == list(range(6))


def test_hicbir_parca_atilmaz():
    chunks = [_tablo("a", "T1")] * 8
    assert sorted(spread_table_chunks(list(range(8)), chunks, per_table=2)) == list(range(8))


def test_final_takvimdeki_adiyla_aranir():
    assert "dönem sonu sınavları" in expand_search_terms("Final tarihleri nereden öğrenilir?")
    assert "dönem sonu sınavları" in expand_search_terms("finaller ne zaman başlıyor")


def test_final_gecmeyen_soru_degismez():
    assert expand_search_terms("Vize tarihleri ne zaman?") == "Vize tarihleri ne zaman?"
