"""Kosu 37'den (1 Ocak 2027) cikan genel duzeltmeler. Sorular pilotlardan alinmadi."""
import datetime

import pytest

from core.bolum_sayfasi import department_page_index
from core.bolum_yeri import own_unit_indexes, reserve_seats
from core.etiketler import UNIVERSITY
from core.kanit_notlari import academic_year_start, framework_note, past_period_note

OCAK = datetime.datetime(2027, 1, 1, 9, tzinfo=datetime.timezone.utc)


def test_eksik_bolum_parcasi_alttaki_genel_parcanin_yerine_girer():
    ranked = list(range(30))
    result = reserve_seats(ranked, [25, 3, 27], own={3, 18, 19, 25, 27}, k=20)
    assert result[:16] == ranked[:16]  # bas taraf degismez
    assert set(result[:20]) == set(range(16)) | {18, 19, 25, 27}  # bolumun kendi parcalari (18, 19) cikarilmaz
    assert sorted(result) == ranked  # hicbir parca kaybolmaz


def test_zaten_listedeyse_ve_kisa_listede_sira_ayni_kalir():
    ranked = list(range(30))
    assert reserve_seats(ranked, [1, 2], own={1, 2}, k=20) == ranked
    assert reserve_seats(ranked, [25], own={25}, k=5) == ranked


def test_liste_dolmadiysa_sona_eklenir():
    assert reserve_seats([1, 2, 3], [9], own={9}, k=20) == [1, 2, 3, 9]


@pytest.fixture(scope="module")
def bot():
    from tests.test_uluslararasi_hedef import _bm25_bot

    return _bm25_bot()


@pytest.fixture(scope="module")
def chunks(bot):
    return bot.chunks


def test_ayrilan_yer_yalniz_bolumun_ve_fakultesinin_belgelerinedir(chunks):
    own = own_unit_indexes("peyzaj_mimarligi", chunks)
    assert own
    for index in own:
        units = chunks[index]["etiket"].units
        assert UNIVERSITY not in units and units & {"peyzaj_mimarligi", "orman_fakultesi"}, units


def test_egitim_yili_eylulde_degisir():
    assert academic_year_start(OCAK) == 2026
    assert academic_year_start(datetime.datetime(2026, 9, 1, 9, tzinfo=datetime.timezone.utc)) == 2026
    assert academic_year_start(datetime.datetime(2026, 8, 31, 9, tzinfo=datetime.timezone.utc)) == 2025


@pytest.mark.parametrize("title", ["X Fakültesi - 2025-2026 Yaz Okulu Dersleri Duyurusu", "2025-2026 Eğitim-Öğretim Yılı Akademik Takvimi"])
def test_gecmis_donemin_belgesine_not_dusulur(title):
    assert "o dönem bitti" in past_period_note(title, OCAK)


@pytest.mark.parametrize(
    "title",
    ["2026-2027 Eğitim-Öğretim Yılı Akademik Takvimi", "Ders Planı 2021-2022 ve Sonrası Girişliler", "D.Ü. Yaz Okulu Yönergesi",
     "Çevre Mühendisliği - Lisans Ders Planı, 2024-2025 Müfredatı", ""],
)
def test_bu_yilin_belgesine_ve_eskimeyen_plana_not_dusulmez(title):
    assert past_period_note(title, OCAK) == ""


def test_cerceve_yonetmelik_fakulte_yonergesinin_arkasinda_kalir(chunks):
    frame = next(c for c in chunks if "Çerçeve Yönetmeliği" in (c.get("source_title") or ""))
    own = next(c for c in chunks if c.get("etiket") and UNIVERSITY not in c["etiket"].units and "Yönergesi" in c["source_title"])
    shared = next(c for c in chunks if c.get("etiket") and UNIVERSITY in c["etiket"].units and "Yönergesi" in c["source_title"])
    assert own["source_title"] in framework_note(frame, [frame, own])
    assert framework_note(frame, [frame, shared]) == ""
    assert framework_note(own, [frame, own]) == ""


def test_bolumu_anmayan_soruda_bolumun_kendi_sayfasi_kanita_girer(bot):
    session = bot.new_session("heykel")
    results = session.hybrid_search("Diplomamı aldıktan sonra hangi işleri yapabilirim, sanatçılık dışında ne var?", k=20)
    assert len(results) == 20
    own = own_unit_indexes("heykel", bot.chunks)
    ids = {bot.chunks[i]["chunk_id"] for i in own}
    assert sum(r["chunk_id"] in ids for r in results) >= 4


def test_bolumun_tanitim_sayfasi_kelimeler_tam_tutmasa_da_bulunur(bot):
    label = "Resim"
    index = department_page_index("Bölüm ilk öğrencisini hangi sene kabul etti?", label, bot.chunks, partial=True)
    assert index is not None and bot.chunks[index]["source_title"].startswith("Resim - ")
    assert department_page_index("Bölüm ilk öğrencisini hangi sene kabul etti?", label, bot.chunks) is None
