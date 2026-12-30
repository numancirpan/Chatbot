"""Program tablosunun satirlari modele ayri ayri gider. 30 Aralik olcumunde Mukavemet I finali icin 5 Ocak yerine
yandaki satirlarin gunu (4 Ocak) yazildi: PDF'ten gelen satirlar tek satira akmisti."""
import json
from pathlib import Path

import pytest

from core.chatbot import RAGChatbot
from core.program_satirlari import split_rows

ROOT = Path(__file__).resolve().parent.parent

DATED = (
    "GÜZ DÖNEMİ FİNAL SINAV PROGRAMI 4 OCAK PAZARTESİ | 17:30-19:00 | 4.SINIF | MM478 HACİM KALIPÇILIĞI M6-215 "
    "5 OCAK SALI | 10:00-10:45 | 1.SINIF | TDB 121 Türk Dili I (10.00-10.45) 5 OCAK SALI | 14:00-15:30 | 3.SINIF | MM 303 Termodinamik II"
)
WEEKLY = (
    "DERS PROGRAMI PAZARTESİ | 13:50-16:10 | 1.SINIF | KIM 101 Genel Kimya SALI | 14:40-16:10 | 2.SINIF | MM221 Ölçme Tekniği "
    "ÇARŞAMBA | 08:30-10:00 | 3.SINIF | MM 301 Makine Elemanları I"
)
DAY_THEN_CODE = (
    "Final Sınav Programı Tarih Ders Adı 4 Ocak Pazartesi BMM341 Laboratuvar I 09:00-10:00 AEKM 5 Ocak Salı BMM411 Polimer "
    "Mühendisliği 11:30-13:00 M2-106 6 Ocak Çarşamba FIZ101/111 Fizik I 12:30-13:30"
)
CODE_THEN_DAY = (
    "Sınav Yeri Ders Sorumlusu MAT111 Matematik I 4 Ocak 2027 Pazartesi 10:30 90dk 1K3 ENM219/ENM211 Mesleki İngilizce I "
    "6 Ocak 2027 Çarşamba 12:30 60 dk 1K6 ENM215 Olasılık 5 Ocak 2027 Salı 15:30 75dk Z1-Z2"
)


@pytest.mark.parametrize("text, starts", [
    (DATED, ["GÜZ", "4 OCAK PAZARTESİ | 17:30", "5 OCAK SALI | 10:00", "5 OCAK SALI | 14:00"]),
    # Parcanin ilk satiri tarihle baslayabilir; son parcada yalniz iki uc satir kalabiliyor
    ("8 OCAK CUMA | 17:00-17:30 | 4.SINIF | US 201 Bilim Tarihi (Ödev) 8 OCAK CUMA | 17:30-18:00 | 4.SINIF | US227 Girişimcilik II",
     ["8 OCAK CUMA | 17:00", "8 OCAK CUMA | 17:30"]),
    (WEEKLY, ["DERS", "PAZARTESİ | 13:50", "SALI | 14:40", "ÇARŞAMBA | 08:30"]),
    (DAY_THEN_CODE, ["Final", "4 Ocak Pazartesi BMM341", "5 Ocak Salı BMM411", "6 Ocak Çarşamba FIZ101/111"]),
    (CODE_THEN_DAY, ["Sınav", "MAT111 Matematik I 4 Ocak", "ENM219/ENM211", "ENM215 Olasılık 5 Ocak"]),
])
def test_her_dizilis_satirlarina_ayrilir(text, starts):
    rows = split_rows(text).splitlines()
    assert len(rows) == len(starts)
    assert all(row.startswith(start) for row, start in zip(rows, starts))


@pytest.mark.parametrize("text", [
    "Finaller 4 Ocak Pazartesi başlar, 17 Ocak Pazar biter.",
    "Dersler 21 Eylül 2026 Pazartesi günü başlar. Staj defteri 6 Ekim Salı ve 7 Ekim Çarşamba günleri teslim alınır.",
    "BM399 stajı için form doldurulur; MAT111 ile FIZ111 dersleri önce geçilmelidir.",
    "",
])
def test_duz_metin_degismez(text):
    assert split_rows(text) == text


def test_veride_kelimeler_ve_sirasi_degismez():
    chunks = json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))
    changed = {c["source_title"] for c in chunks if split_rows(c["content"]) != c["content"]}
    assert all(split_rows(c["content"]).split() == c["content"].split() for c in chunks)
    # Yalniz ders ve sinav programlari degisir; yonerge, duyuru, form metni ayni kalir.
    assert changed and all("Programı" in title for title in changed)


def test_modele_giden_kanitta_dersin_gunu_kendi_satirinda():
    text = RAGChatbot._format_evidence_text(None, [{"source_title": "Final Sınav Programı", "source_url": "https://x", "content": DATED}])
    row = next(line for line in text.splitlines() if "MM 303" in line)
    assert row.startswith("5 OCAK SALI | 14:00-15:30")
    assert "4 OCAK" not in row


def test_makine_programinin_her_satiri_belgedeki_gibi():
    """Belgenin ham satirlari (bilgi tabani) ile modele giden satirlar bire bir ayni: gun, saat ve ders birbirinden kopmaz."""
    title = "Makine Mühendisliği - 2026-2027 Güz Final Sınav Programı"
    parts = [c for c in json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8")) if c["source_title"] == title]
    records = json.loads((ROOT / "data" / "knowledge_base.json").read_text(encoding="utf-8"))
    raw = next(r["icerik"] for r in records if r["url"] == parts[0]["source_url"])
    expected = [" ".join(line.split()) for line in raw.splitlines() if "OCAK" in line and " | " in line]
    # Parca siniri satirin ortasina gelebiliyor; parcalar bosluklarla birlestirilip oyle satirlanir.
    rows = split_rows(" ".join(c["content"] for c in parts)).splitlines()
    assert len(expected) == 54
    # Son satirin ardindan salon aciklamasi (*AEKM ...) geldigi icin satirin basi karsilastirilir.
    assert [line for line in expected if not any(row.startswith(line) for row in rows)] == []
