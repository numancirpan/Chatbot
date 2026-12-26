"""Yenisi yayimlanmis yonergelerin eski surumleri veride yok, yenileri duruyor (modelsiz)."""

import json
from pathlib import Path

from pipeline.smart_chunker import is_excluded_url, load_url_exclusions, normalize_rule_url

ROOT = Path(__file__).resolve().parents[1]

# exclude_exact_urls'teki her eski surumun yerine kalan belge (sira ayni).
KEPT = [
    "0a10d86d-7915-4164-b60b-2e4d3ac59f19",  # Yaz Okulu Yonergesi (2025 degisiklikli)
    "0060a4d6-6dad-424e-baf6-0bed4c103d1b",  # Muhendislik ve Teknoloji Fak. Staj Yonergesi
    "2b51265c-b4f6-4ba4-b61d-7a8f4c6dd0ff",  # Diploma ve diger belgeler yonergesi (2024)
    "a40f9bfd-0852-44d9-ade0-1c543f4fee6b",  # Yabanci Dil Hazirlik (2016)
    "99f46013-2b31-4052-990e-1e09b80403ab",  # Uluslararasi Ogrenci Kabulu (2026)
    "5dd90349-b859-431b-9bb1-e912e2daac95",  # Egitim Koordinatorlugu (2025)
    "a771c727-6a6f-4522-aa5a-b441617eaf33",  # Orman Fak. Staj Uygulama (2021)
    "f6038381-4b32-4bc4-9872-f99025d52b6d",  # Tip Fak. Egitim-Ogretim ve Sinav
    "a0b545d4-a9a2-43a8-ab6e-eb60c7fa1311",  # Ders Disi Etkinlikler Bilisim Esaslari (2020)
]


def _chunks():
    return json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))


def test_url_rule_ignores_case_slash_and_section():
    rules = {normalize_rule_url("https://Content.duzce.edu.tr/file/abc/")}
    assert is_excluded_url("https://content.duzce.edu.tr/file/abc#madde-5", rules)
    assert not is_excluded_url("https://content.duzce.edu.tr/file/abcd", rules)


def test_excluded_old_versions_are_not_in_chunks():
    excluded = load_url_exclusions()
    assert len(excluded) >= 9
    for chunk in _chunks():
        for url in [chunk["source_url"], *chunk.get("alt_urls", [])]:
            assert not is_excluded_url(url, excluded), (chunk["source_title"], url)


def test_newer_versions_stay():
    urls = {u for c in _chunks() for u in [c["source_url"], *c.get("alt_urls", [])]}
    for doc_id in KEPT:
        assert any(doc_id in u for u in urls), doc_id
