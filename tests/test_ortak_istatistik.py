"""Yeni bir bolumun belgeleri eklenince obur ogrencilerin gordugu siralama degismez (modelsiz)."""
import pytest

from core.etiketler import document_labels
from core.retrieval import BM25Search

COMMON = [
    {"chunk_id": f"o{i}", "source_title": title, "source_url": f"https://ogrenciisleri.duzce.edu.tr/sayfa/o{i}", "content": text}
    for i, (title, text) in enumerate([
        ("Staj Yönergesi", "Staj süresi otuz iş günüdür ve yaz aylarında yapılır."),
        ("Ders Kaydı", "Ders kaydı akademik takvimde ilan edilen günlerde yapılır."),
        ("Yatay Geçiş", "Yatay geçiş başvurusu öğrenci bilgi sistemi üzerinden alınır."),
        ("Harç", "Katkı payı ders kaydı haftasında yatırılır."),
        ("Mezuniyet", "Mezun olmak için bütün dersler ve staj tamamlanır."),
    ])
]


def _scores(chunks, query):
    search = BM25Search(chunks)
    return [search.bm25.get_scores(query.split())[i] for i in range(len(COMMON))]


def test_bolum_belgesi_ortak_belgelerin_puanini_degistirmez(monkeypatch):
    labels = document_labels()
    monkeypatch.setattr(type(labels), "only_when_chosen", lambda self, label: label == "bolum")
    department = [
        {"chunk_id": f"b{i}", "source_title": "Orman Mühendisliği Staj", "source_url": f"https://om.of.duzce.edu.tr/sayfa/b{i}",
         "content": f"Staj ders staj ders orman {i} " * 20, "etiket": "bolum"}
        for i in range(12)
    ]
    for query in ("staj ders", "kaydı ders", "yata geçi"):
        assert _scores(COMMON + department, query) == pytest.approx(_scores(COMMON, query))


def test_yalniz_bolumde_gecen_kelime_aranabilir_kalir(monkeypatch):
    labels = document_labels()
    monkeypatch.setattr(type(labels), "only_when_chosen", lambda self, label: label == "bolum")
    own = {"chunk_id": "b", "source_title": "Orman Mühendisliği", "source_url": "https://om.of.duzce.edu.tr/sayfa/b",
           "content": "Fidanlık uygulaması bahar yarıyılındadır.", "etiket": "bolum"}
    assert BM25Search(COMMON + [own]).search("Fidanlık ne zaman?", k=1)[0]["chunk_id"] == "b"
