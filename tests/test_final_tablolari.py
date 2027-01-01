"""1 Ocak 2027'de eklenen iki final programi: Elektrik-Elektronik (Google tablosu) ve İnşaat (PDF izgarasi).

tests/veri/eem-final.csv tablonun kendisidir; bolum tabloyu degistirince sabah karsilastirmasi (pipeline/kaynak_bildir.py)
veriyle birlikte yeniler. İnşaat'in satirlari PDF'in goruntusuyle karsilastirildi.
"""
import csv
import json
from pathlib import Path

import pytest

from core.program_satirlari import split_rows
from core.sinav_programi import exam_row_index, live_table_note
from pipeline import google_tablo, kaynak_bildir
from pipeline.kaynak_karsilastir import CHANGED, judge, load_sources
from tests.test_uluslararasi_hedef import _bm25_bot

EEM, INS = "elektrik_elektronik_muhendisligi", "insaat_muhendisligi"
SHEET_ID = "1Utx4RX0ASYSbXsZgr2-japo-ngK1CdqyVQhqniFn72U"
SHEET = (Path(__file__).parent / "veri" / "eem-final.csv").read_text(encoding="utf-8")
DAYS = {"04.01.2027": "4 OCAK PAZARTESİ", "05.01.2027": "5 OCAK SALI", "06.01.2027": "6 OCAK ÇARŞAMBA",
        "07.01.2027": "7 OCAK PERŞEMBE", "08.01.2027": "8 OCAK CUMA"}


@pytest.fixture(scope="module")
def bot():
    return _bm25_bot()


@pytest.fixture(scope="module")
def sheet_source():
    (found,) = [source for source in load_sources() if SHEET_ID in source.url]
    return found


def _rows(bot, source):
    return [line for chunk in bot.chunks if source in chunk["source_url"] and chunk["chunk_tipi"] == "tablo"
            for line in chunk["content"].splitlines()]


# --- Elektrik-Elektronik ---

def test_tablonun_her_salonu_botun_satirlarinda(bot):
    lines = [line.split(" | ") for line in _rows(bot, SHEET_ID)]
    rooms = list(csv.DictReader(SHEET.splitlines()))
    assert len(rooms) > len(lines) > 50  # 1 Ocak: 137 salon, 82 sinav; bolum degistirirse sayi da degisir
    for row in rooms:
        (line,) = [line for line in lines if sorted(line[2].split()) in (sorted(f"{row['Ders Kodu']} {row['Dersin Adı']}".split()),
                                                                         sorted(f"{row['Ders Kodu'].removesuffix(' Lab')} {row['Dersin Adı']}".split()))]
        assert line[0] == DAYS[row["Sınav Tarihi"]] and line[1] == row["Sınav Saati"].replace(".", ":")
        (group,) = [part for part in line[-1].removeprefix("Salon: ").split("; ") if part.startswith(f"{row['Grup / Şube']}: {row['Sınav Binası']}")]
        assert row["Sınıf No"] in group.split(f"{row['Sınav Binası']} ", 1)[1].split(", ")
    assert _rows(bot, SHEET_ID) == google_tablo.course_rows(SHEET)  # fazladan satir ya da salon yok


def test_tablo_her_sabah_karsilastirilir(sheet_source):
    assert sheet_source.kind == "tablo" and not sheet_source.summary
    assert google_tablo.export_url(sheet_source.url).endswith(f"/{SHEET_ID}/export?format=csv")
    record = sheet_source.record["icerik"]
    assert google_tablo.update_record(record, SHEET) == record
    assert google_tablo.plain_csv(SHEET) == SHEET and kaynak_bildir.SHEET_TESTS[SHEET_ID].name == "eem-final.csv"


SMALL = """BÖLÜMÜN FİNAL PROGRAMI,,,,,,,,
04.01.2027 / PAZARTESİ,,,,,,,,
Sınav Tarihi,Sınav Saati,Ders Kodu,Dersin Adı,Dersin Sorumlusu,Grup / Şube,Sınav Binası,Sınıf No,Öğrenci Sayısı
04.01.2027,09.00-10.30,EEM433,Optoelektronik,Doç. Dr. Musa ÇADIRCI,N.Ö,AEKM,Z5,48
,,,,,,,,
05.01.2027,08.30-09.10,EEM371 (A) Lab,Güç Elektroniği Lab,Prof. Dr. Murat KALE,(A) Grubu,AEKM,Z6,66
05.01.2027,08.30-09.10,EEM371 (A) Lab,Güç Elektroniği Lab,Prof. Dr. Murat KALE,(A) Grubu,AEKM,Z1,11
"1. Tüm gruplu derslerde öğrenciler kendi salonunda sınava girer.",,,,,,,,
"""
SMALL_RECORD = """Açıklama.

[TABLO] Final programı
5 OCAK SALI | 08:30-09:10 | EEM371 Güç Elektroniği Lab (A) | Prof. Dr. Murat KALE | Salon: (A) Grubu: AEKM Z6, Z1
4 OCAK PAZARTESİ | 09:00-10:30 | EEM433 Optoelektronik | Doç. Dr. Musa ÇADIRCI | Salon: N.Ö: AEKM Z5
[/TABLO]"""


def test_salonu_degisen_sinav_tek_fark_olur():
    assert google_tablo.update_record(SMALL_RECORD, SMALL) == SMALL_RECORD
    state, changes = judge(SMALL_RECORD, google_tablo.update_record(SMALL_RECORD, SMALL.replace("AEKM,Z5", "AEKM,Z9")))
    assert state == CHANGED and len(changes) == 1 and changes[0][1].endswith("N.Ö: AEKM Z9")


@pytest.mark.parametrize("old, new", [
    ("Sınav Saati", "Saat"), ("09.00-10.30", "sabah"), ("09.00-10.30", "08.00-09.30"), ("04.01.2027,", "44.01.2027,"), ("AEKM,Z5", "AEKM,"),
])
def test_anlasilmayan_tablo_tahmin_edilmez(old, new):
    with pytest.raises(ValueError):
        google_tablo.update_record(SMALL_RECORD, SMALL.replace(old, new))


def test_cevapta_tablonun_hangi_gun_okundugu_soylenir(bot):
    chunk = next(chunk for chunk in bot.chunks if SHEET_ID in chunk["source_url"])
    assert "01.01.2027 tarihinde okundu" in live_table_note({"source_url": chunk["source_url"], "cekim_tarihi": "2027-01-01 17:30:00"})


# --- İnşaat ---

def test_insaat_sinavlari_programdaki_gibi(bot):
    lines = _rows(bot, "aa772d73")
    assert len(lines) == 36
    for line in (
        "4 OCAK PAZARTESİ | 12:00-13:30 | 2.SINIF | INS209 Akışkanlar Mekaniği | Arş. Gör. Dr. Rasim Cem SAKA | Salon: AEKM Bodrum Kat 1 Nolu Amfi",
        "5 OCAK SALI | 20:00-20:30 | 2.SINIF | US235 Sürdürülebilirlik | Doç. Dr. Emrah YILMAZ | Salon: AEKM Birinci Kat 1 Nolu Amfi",
        "6 OCAK ÇARŞAMBA | 18:00-19:00 | 2.SINIF | INS205 Olasılık ve İstatistik | Doç. Dr. Adil GÜLTEKİN | Salon: AEKM Zemin Kat 6 Nolu Amfi",
        "7 OCAK PERŞEMBE | 14:30-16:00 | 2.SINIF | INS203 Mukavemet I | Dr. Öğr. Üyesi Mustafa DAYI | Salon: AEKM 1.Kat 3 ve 1. Kat 4 Nolu Amfiler",
        "8 OCAK CUMA | 11:00-12:00 | 3.SINIF | INS347 İnşaat Mühendisliği Proje Yönetimi | Arş. Gör. Dr. Rasim Cem SAKA | Salon: M6 Blok 205 Nolu Derslik",
    ):
        assert line in lines


def test_izgara_karsilastirmada_elle_sayilir():
    listing = json.loads((Path(__file__).parents[1] / "data" / "bolum_kaynaklari.json").read_text(encoding="utf-8"))
    (source,) = [s for s in listing["bolumler"][INS]["kaynaklar"] if "aa772d73" in s["adres"]]
    assert source["elle"]


# --- arama ---

@pytest.mark.parametrize("unit, query, row", [
    (EEM, "Elektrik Devreleri I finali ne zaman?", "EEM261"),
    (EEM, "C Programlama finali ne zaman?", "EEM285 / EET101"),
    (EEM, "Bilgisayar Programlama II final sınavı nerede?", "EEM265 Bilgisayar Programlama II (A)"),
    (EEM, "EEM461 finali hangi gün?", "EEM461"),
    (INS, "Sayısal Analiz finali ne zaman?", "INS213"),
    (INS, "Mukavemet I final sınavı nerede?", "INS203"),
    (INS, "Proje Yönetimi finali ne zaman?", "INS347"),
])
def test_sorulan_dersin_satiri_basta(bot, unit, query, row):
    top = bot.new_session(unit).hybrid_search(query, k=20)[0]["content"]
    assert any(f"| {row} " in line for line in split_rows(top).splitlines())


@pytest.mark.parametrize("name", ["Elektrik Devreleri I", "Lojik Devreler", "Elektrik Makineleri I", "Fizik I", "Güç Elektroniği"])
def test_dersin_butun_gruplari_kanitta(bot, name):
    """Gruplarin gunu farkli: Elektrik Devreleri I'in D grubu 5 Ocak'ta, otekiler 8 Ocak'ta."""
    evidence = "\n".join(chunk["content"] for chunk in bot.new_session(EEM).hybrid_search(f"{name} finali ne zaman?", k=20))
    wanted = [line for line in google_tablo.course_rows(SHEET) if f" {name} (" in line]
    assert len(wanted) >= 3 and all(line in evidence for line in wanted)


@pytest.mark.parametrize("unit", [EEM, INS])
def test_finallerin_ilk_gunu_bolumun_programindan(bot, unit):
    session = bot.new_session(unit)
    top = session.hybrid_search("Finaller ne zaman başlıyor?", k=20)[0]
    assert "Final Sınav Programı" in top["source_title"] and "4 Ocak 2027 Pazartesi 09:00" in top["content"]
    assert "bölümün sınav programından" in session._scope_rule("Finaller ne zaman başlıyor?")


@pytest.mark.parametrize("query", ["Bitirme projesi teslimi final haftasında ne zaman?", "Final mazeret sınavı ne zaman?", "Final notları ne zaman açıklanır?"])
def test_proje_ve_mazeret_sorusu_ders_satiri_sayilmaz(bot, query):
    assert exam_row_index(query, INS, bot.chunks) is None
