"""Sinav gunu sorusunda bolumun kendi programi akademik takvimden once gelir (core/sinav_programi.py)."""
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.sinav_programi import exam_kind, exam_program_index, exam_windows, first_exam_day, promote_exam_program
from tests.test_uluslararasi_hedef import _bm25_bot

EEM = "elektrik_elektronik_muhendisligi"
EEM_TABLE = "1Utx4RX0ASYSbXsZgr2-japo-ngK1CdqyVQhqniFn72U"  # 1 Ocak 2027'de veriye alindi


def write_chunks_without(source: str, path: Path) -> Path:
    """Bir kaynagi cikarilmis parca dosyasi: tablosu henuz veride olmayan bolum boyle denenir."""
    chunks = json.loads((Path(__file__).parents[1] / "data" / "chunks.json").read_text(encoding="utf-8"))
    kept = [chunk for chunk in chunks if source not in chunk["source_url"]]
    assert len(kept) < len(chunks)
    path.write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")
    return path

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


@pytest.fixture(scope="module")
def tableless(tmp_path_factory):
    """Elektrik-Elektronik'in tablosu veride olmasaydi; programin yayimlandigi sayfa veride durur."""
    return _bm25_bot(write_chunks_without(EEM_TABLE, tmp_path_factory.mktemp("veri") / "chunks.json"))


def test_gercek_veride_makine_programi_ve_takvim_birlikte_gelir(bot):
    session = bot.new_session("makine_muhendisligi")
    top = session.hybrid_search("Finaller ne zaman başlıyor?", k=20)
    assert "Final Sınav Programı" in top[0]["source_title"] and "4 OCAK PAZARTESİ" in top[0]["content"]
    calendar = {session.chunks[i]["chunk_id"] for i in session._calendar_indexes()}
    assert any(chunk["chunk_id"] in calendar for chunk in top)
    assert "bölümün sınav programından" in session._scope_rule("Finaller ne zaman başlıyor?")


@pytest.mark.parametrize("scope", [EEM, ""])
def test_programi_okunamayan_ya_da_secilmeyen_bolumde_degismez(tableless, scope):
    session = tableless.new_session(scope)
    assert session._exam_program_index("Finaller ne zaman başlıyor?") is None
    assert "sınav programından" not in session._scope_rule("Finaller ne zaman başlıyor?")


@pytest.mark.parametrize("query, expected", [
    ("Devre Teorisi final sınavı ne zaman?", True),
    ("Final sınav programı nerede?", True),
    ("Final notları ne zaman açıklanır?", False),
    ("Final mazeret sınavı ne zaman?", False),
    ("Staj ne zaman başlar?", False),
])
def test_tablosu_olmayan_bolumde_programin_sayfasi_kanita_girer(tableless, query, expected):
    """30 Ara: programi Google tablosunda olan bolumde "Devre Teorisi finali ne zaman?" sorusunda bolumun sayfasi hic gelmiyordu."""
    session = tableless.new_session(EEM)
    index = session._exam_page_index(query)
    assert (index is not None) == expected
    if expected:
        assert session.chunks[index]["source_title"] == "Elektrik-Elektronik Mühendisliği - 2026-2027 Güz Final Sınav Programı Duyurusu"  # gecen yilinki degil
        assert session.chunks[index]["chunk_id"] in [chunk["chunk_id"] for chunk in session.hybrid_search(query, k=20)[:5]]


def test_program_sayfasinin_bu_sabahki_duyurusu_da_basta_kalir(tableless):
    """Duyuru aramasi eski kopyanin yerine yenisini koyar; yeni kopya kendi puaniyla 15. siraya dusuyordu."""
    session = tableless.new_session(EEM)
    query = "Devre Teorisi final sınavı ne zaman?"
    page = session.chunks[session._exam_page_index(query)]
    fresh = dict(page, chunk_id="duyuru:bm/1", duyuru={})
    session.announcement_search = SimpleNamespace(
        mark_replaced=lambda results: results,
        merge=lambda results, *_: [r for r in results if r["chunk_id"] != page["chunk_id"]] + [fresh],
    )
    found = session.hybrid_search(query, k=20)
    assert found[0]["chunk_id"] == "duyuru:bm/1" and len({chunk["chunk_id"] for chunk in found}) == len(found)


def test_tablosu_olmayan_bolumde_istem_sayfaya_yonlendirir(bot, tableless):
    rule = tableless.new_session(EEM)._scope_rule("Devre Teorisi finali ne zaman?")
    assert "sayfadaki programa yönlendir" in rule and "Haftalık ders gününü" in rule
    assert "yönlendir" not in bot.new_session("makine_muhendisligi")._scope_rule("Mukavemet I finali ne zaman?")


def test_tablosu_verideki_bolumde_sayfa_one_alinmaz(bot):
    assert bot.new_session("makine_muhendisligi")._exam_page_index("Mukavemet I final sınavı ne zaman?") is None


def test_istemde_arayuz_ifadesi_yok(bot):
    session = bot.new_session("biyomedikal_muhendisligi")
    for query in ("Staj kaç gün?", "Makine Mühendisliği stajı kaç gün?"):
        assert "arayüz" not in session._scope_rule(query)
