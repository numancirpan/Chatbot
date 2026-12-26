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
    # Ikinci liste: eskisini kendi maddesiyle yururlukten kaldiran belgeler
    "aea77d95-a01c-4a92-9378-4127098a32a9",  # Isletme Fak. Uygulamali Egitim (2025), madde 28
    "0060a4d6-6dad-424e-baf6-0bed4c103d1b",  # Muhendislik ve Teknoloji Fak. Staj, madde 16 (Teknoloji Yaz Staji 2014)
    "1718c494-f6f9-4c55-8af8-3df4ab593267",  # Turizm Fak. Uygulamali Egitimler (2026), madde 37
    "e62b9dfd-5045-4dc2-8a63-6d8626379bc0",  # Muhendislik Fak. Isletmede Mesleki Egitim (2023), madde 22
    "3d303694-adc7-4872-b09f-aa9b2fbb8458",  # Formasyon Sertifika Usul ve Esaslari, madde 13
    "fd6967ab-903c-420e-bd04-d68621826705",  # DUMEYOK (2022), madde 15
    "f9346549-9425-41c2-9bc8-961bdd0785cd",  # Engelsiz Universite Koordinatorlugu (2023), madde 12
    "f8a8a65c-2ee5-41f9-9348-dcd023400823",  # Siyasal Bilgiler Fak. Staj (2026), madde 24
    # Ikinci liste: ayni belgenin degisiklikleri islenmis metni
    "edc958d8-7bc5-42e2-833c-e81d36e5e27a",  # Ogrenci Dekanligi (2025 degisiklikli)
    "269c7e6f-f93c-46f3-a28e-1ed323a721d1",  # Ders Muafiyeti ve Intibak (2026 degisiklikli)
    "3fde6de1-6503-4417-b064-65c06de89f1d",  # Azami Ogrenim Suresi (2025 degisiklikli)
    "74fd6378-f29f-4e62-a238-2040b05e3c27",  # Olcme ve Degerlendirme (2025 degisiklikli)
    "5f02abd3-26b9-499e-9719-bb7062f10337",  # Yatay Gecis (kurumlar arasi 65 ya da 2,30)
]


def _chunks():
    return json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))


def test_url_rule_ignores_case_slash_and_section():
    rules = {normalize_rule_url("https://Content.duzce.edu.tr/file/abc/")}
    assert is_excluded_url("https://content.duzce.edu.tr/file/abc#madde-5", rules)
    assert not is_excluded_url("https://content.duzce.edu.tr/file/abcd", rules)


def test_excluded_old_versions_are_not_in_chunks():
    excluded = load_url_exclusions()
    assert len(excluded) == len(KEPT)  # her eski belgenin yerine kalan bir belge yazili
    for chunk in _chunks():
        for url in [chunk["source_url"], *chunk.get("alt_urls", [])]:
            assert not is_excluded_url(url, excluded), (chunk["source_title"], url)


def test_newer_versions_stay():
    urls = {u for c in _chunks() for u in [c["source_url"], *c.get("alt_urls", [])]}
    for doc_id in KEPT:
        assert any(doc_id in u for u in urls), doc_id


def test_golden_sources_are_not_excluded():
    """Golden bir belgeyi bekliyorsa o belge haric tutulmaz; yoksa soru K1 olcumunden sessizce duser."""
    excluded = load_url_exclusions()
    ids = {url.rsplit("/", 1)[-1] for url in excluded}
    golden = json.loads((ROOT / "data" / "golden_questions.json").read_text(encoding="utf-8"))
    for case in golden:
        assert not any(doc_id in str(case.get("source_url", "")).lower() for doc_id in ids), case["id"]
