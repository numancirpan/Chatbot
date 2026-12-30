"""Sinav gunu sorusunda bolumun kendi programi akademik takvimden once gelir (core/sinav_programi.py)."""
from datetime import date

import pytest

from core.sinav_programi import exam_kind, exam_program_index, exam_windows, first_exam_day, promote_exam_program
from tests.test_uluslararasi_hedef import _bm25_bot

TAKVIM = "GÜZ | Başlangıç: 3.01.2027 | Bitiş: 10.01.2027 | Açıklama: Dönem Sonu Sınavları\nGÜZ | Başlangıç: 3.01.2027 | Bitiş: 12.01.2027 | Açıklama: Dönem Sonu Notlarının Girilmesi"


@pytest.mark.parametrize("query", ["Finaller ne zaman başlıyor?", "Final sınavları hangi gün?", "Dönem sonu sınavları ne zaman?"])
def test_final_gunu_sorusu_taninir(query):
    assert "final" in exam_kind(query)


@pytest.mark.parametrize("query", ["Final notları ne zaman açıklanır?", "Finalde mazeret sınavı ne zaman?", "Bütünleme ne zaman?",
                                   "Final kaç almam lazım?", "Final haftasında staj dosyası ne zaman teslim edilir?",
                                   "Mukavemet I final sınavı ne zaman?", "MM301 finali hangi gün?"])
def test_baska_konu_sinav_gunu_sayilmaz(query):
    assert exam_kind(query) == ()


def test_en_erken_gun_bulunur_guncelleme_tarihi_sayilmaz():
    windows = exam_windows([TAKVIM], ("donem sonu sinav",))
    assert windows == [(date(2027, 1, 3), date(2027, 1, 10))]
    assert first_exam_day("Güncel 20.12.2026 14:00 | 6.01.2027 Kimya | 04.01.2027 Fizik", windows) == date(2027, 1, 4)
    assert first_exam_day("5 OCAK SALI | 09:00 Fizik I 4 OCAK PAZARTESİ | 10:30", windows) == date(2027, 1, 4)
    assert first_exam_day("Program için tıklayınız. Son güncelleme 06.10.2026", windows) is None


def test_program_basa_alinir_digerleri_atilmaz():
    assert promote_exam_program([3, 1, 2], 2) == [2, 3, 1]
    assert promote_exam_program([3, 1, 2], None) == [3, 1, 2]


class _Label:
    topic, units, title = "ders_sinav_programi", frozenset({"makine_muhendisligi"}), "Makine - 2026-2027 Güz Final Sınav Programı"


@pytest.mark.parametrize("text, found", [("4 OCAK PAZARTESİ | Fizik", 1), ("5 OCAK SALI | Fizik", None), ("okunamadı", None)])
def test_ilk_gunu_okunamayan_programa_guvenilmez(text, found):
    bahar = "\nBAHAR | Başlangıç: 7.06.2027 | Bitiş: 18.06.2027 | Açıklama: Dönem Sonu Sınavları"
    chunks = [{"content": TAKVIM + bahar}, {"content": text, "etiket": _Label()}]
    assert exam_program_index("Finaller ne zaman?", "makine_muhendisligi", chunks, [0]) == found
    assert exam_program_index("Finaller ne zaman?", "cevre_muhendisligi", chunks, [0]) is None


@pytest.fixture(scope="module")
def bot():
    return _bm25_bot()


def test_gercek_veride_makine_programi_ve_takvim_birlikte_gelir(bot):
    session = bot.new_session("makine_muhendisligi")
    top = session.hybrid_search("Finaller ne zaman başlıyor?", k=20)
    assert "Final Sınav Programı" in top[0]["source_title"] and "4 OCAK PAZARTESİ" in top[0]["content"]
    calendar = {session.chunks[i]["chunk_id"] for i in session._calendar_indexes()}
    assert any(chunk["chunk_id"] in calendar for chunk in top)
    assert "bölümün sınav programından" in session._scope_rule("Finaller ne zaman başlıyor?")


@pytest.mark.parametrize("scope", ["bilgisayar_muhendisligi", ""])
def test_programi_okunamayan_ya_da_secilmeyen_bolumde_degismez(bot, scope):
    session = bot.new_session(scope)
    assert session._exam_program_index("Finaller ne zaman başlıyor?") is None
    assert "sınav programından" not in session._scope_rule("Finaller ne zaman başlıyor?")


def test_istemde_arayuz_ifadesi_yok(bot):
    session = bot.new_session("biyomedikal_muhendisligi")
    for query in ("Staj kaç gün?", "Makine Mühendisliği stajı kaç gün?"):
        assert "arayüz" not in session._scope_rule(query)
