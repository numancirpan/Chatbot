"""Kaynak basligi cikarma ve chunk metadata zenginlestirme."""

import hashlib
import re
from typing import Dict

from core.etiketler import document_labels
from core.intents import infer_chunk_scope, infer_topic
from core.text import normalize_text, repair_text_encoding


GENERIC_SOURCE_TITLES = {
    "ogrenci isleri",
    "merkezi mevzuat",
    "fakulte bolum",
    "fakulte bolum sayfasi",
    "akademik takvim",
    "genel",
    "t c",
    "tc",
    "bitis",
    "baslangic",
    "aciklama",
    "akademik",
    "ek 7",
    "ek 12",
    "1 donem",
    "2 donem",
    "3 donem",
    "4 donem",
    "5 donem",
    "6 donem",
    "7 donem",
    "8 donem",
}


def _title_from_url_slug(url: str) -> str:
    parts = [part for part in url.split("/") if part]
    for part in reversed(parts):
        if re.fullmatch(r"[0-9a-f]{3,}", part.lower()):
            continue
        candidate = part.replace("-", " ").replace("_", " ").strip()
        if len(normalize_text(candidate)) >= 8:
            return candidate.title()
    return ""


def _canonical_title_from_signals(url: str, content: str = "") -> str:
    normalized_url = str(url).lower()
    normalized_content = normalize_text(str(content)[:1600])
    combined = f"{normalized_url} {normalized_content}"

    url_overrides = [
        ("bm.mf.duzce.edu.tr/sayfa/878b", "Bilgisayar Mühendisliği - Staj SSS"),
        ("bm.mf.duzce.edu.tr/sayfa/4a82", "Bilgisayar Mühendisliği - Staj"),
        ("bm.mf.duzce.edu.tr/sayfa/17ac", "Bilgisayar Mühendisliği - Yaz Okulu"),
        ("mf.duzce.edu.tr/sayfa/967a", "Mühendislik Fakültesi - Yaz Stajı"),
        ("tekcift-ders-sinavlari-hakkinda-sss", "Tek/Çift Ders Sınavları Hakkında SSS"),
        ("fakultemz-ogrenc-sler-letsm-blgler", "Öğrenci İşleri İletişim ve Belge İşlemleri"),
        ("2025-2026-egitim-ogretim-yili-bahar-yariyili-ders-kayit", "2025-2026 Bahar Ders Kayıt ve Kayıt Yenileme Duyurusu"),
        ("0cbab535-65f1-4dcb-8f93-84e9d7e57634", "Düzce Üniversitesi Çift Anadal Programı Yönergesi"),
        ("a44682bb-4437-4908-aaf0-c6020e1fc991", "2025-2026 Akademik Takvim"),
        ("add5581f-0544-454b-a009-c15d9f581faf", "Eczacılık Fakültesi Hizmet Standartları"),
    ]
    for marker, title in url_overrides:
        if marker in normalized_url:
            return title

    content_overrides = [
        ("final mazeret sinav basvurusu hakkinda", "Final Mazeret Sınavı Başvurusu Duyurusu"),
        ("azami ogrenim suresi sonunda yapilacak", "Azami Öğrenim Süresi Sonu Sınav Duyurusu"),
        ("ogrenci isleri sikca sorulan sorular", "Öğrenci İşleri Sıkça Sorulan Sorular"),
        ("tek cift ders sinavlari hakkinda sss", "Tek/Çift Ders Sınavları Hakkında SSS"),
        ("2025 2026 egitim ogretim yili bahar yariyili ders kayit", "2025-2026 Bahar Ders Kayıt ve Kayıt Yenileme Duyurusu"),
        ("ders kayit ve kayit yenileme", "Ders Kayıt ve Kayıt Yenileme"),
        ("danisman onaylari", "Ders Kayıt ve Kayıt Yenileme"),
        ("katki payi ogrenim ucreti", "Ders Kayıt ve Kayıt Yenileme"),
        ("duzce universitesi cift anadal programi yonergesi", "Düzce Üniversitesi Çift Anadal Programı Yönergesi"),
        ("diploma diploma defteri gecici mezuniyet belgesi", "Diploma ve Mezuniyet Belgeleri Yönergesi"),
        ("diploma ve mezuniyet belgeleri yonergesi", "Diploma ve Mezuniyet Belgeleri Yönergesi"),
        ("lisans egitim ogretim ve sinav yonetmeligi", "Lisans Eğitim-Öğretim ve Sınav Yönetmeliği"),
        ("on lisans egitim ogretim ve sinav yonetmeligi", "Ön Lisans Eğitim-Öğretim ve Sınav Yönetmeliği"),
        ("yaz okulu final haftasi dahil", "Mühendislik Fakültesi - Yaz Okulu Takvimi"),
        ("yaz okulu uygulama esaslari", "Yaz Okulu Yönergesi"),
        ("yaz okulu yonergesi", "Yaz Okulu Yönergesi"),
        ("muhendislik fakultesi ve teknoloji fakultesi staj yonergesi", "Düzce Üniversitesi Mühendislik ve Teknoloji Fakülteleri Staj Yönergesi"),
        ("stajlar hakkinda sikca sorulan sorular", "Bilgisayar Mühendisliği - Staj SSS"),
        ("ogrenci belgesi", "Öğrenci Belgesi ve Transkript İşlemleri"),
        ("transkript", "Öğrenci Belgesi ve Transkript İşlemleri"),
        ("akademik takvim", "Akademik Takvim"),
    ]
    for marker, title in content_overrides:
        if marker in combined:
            return title
    return ""


def _title_from_content_lines(content: str) -> str:
    lines = []
    for raw_line in str(content).splitlines():
        line = " ".join(raw_line.split()).strip(" -:|")
        if not line:
            continue
        normalized = normalize_text(line)
        if len(normalized) < 6 or len(line) > 140:
            continue
        lines.append(line)
        if len(lines) >= 8:
            break

    if not lines:
        return ""

    joined = normalize_text(" ".join(lines[:4]))
    if "yaz okulu yonergesi" in joined:
        return "Yaz Okulu Yonergesi"
    if "yaz okulu egitimi" in joined:
        return "Yaz Okulu Egitimi"
    if "stajlar hakkinda sikca sorulan sorular" in joined:
        return "Bilgisayar Muhendisligi - Staj SSS"
    if "bilgisayar muhendisligi" in joined and "staj" in joined:
        return "Bilgisayar Muhendisligi - Staj"
    if "yaz staji" in joined:
        return "Muhendislik Fakultesi - Yaz Staji"
    if "cift anadal" in joined or "yandal" in joined:
        return "CAP ve Yandal"
    if "diploma" in joined or "mezuniyet" in joined:
        return "Diploma ve Mezuniyet Belgeleri Yonergesi"
    if "akademik takvim" in joined:
        return "Akademik Takvim"
    if re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{4}", lines[0]):
        if "yaz okulu" in joined:
            return "2025-2026 Akademik Takvim"
        return "Akademik Takvim"

    return lines[0]


def _is_graduation_whitelisted_source(result: Dict) -> bool:
    source_title = normalize_text(str(result.get("source_title", "")))
    source_url = str(result.get("source_url", "")).lower()
    content = normalize_text(str(result.get("content", ""))[:1200])

    if any(marker in source_url for marker in ["cift-anadal", "yandal-program", "cap"]):
        return False
    if any(
        marker in source_title
        for marker in [
            "cap",
            "yandal",
            "akreditasyon",
            "yabanci uyruklu",
            "ek ",
            "ek-",
            "uluslararasi",
        ]
    ):
        return False
    if any(
        marker in source_title
        for marker in [
            "mezuniyet",
            "diploma",
            "lisans egitim",
            "sinav yonetmeligi",
            "stajlar hakkinda sikca sorulan sorular",
            "bilgisayar muhendisligi staj sss",
        ]
    ):
        return True
    if any(
        marker in content
        for marker in [
            "mezun olmaya hak kazanir",
            "butun calismalari tamamlamis",
            "gecici mezuniyet belgesi",
            "diploma defteri",
            "stajini tamamlamayan ogrenci",
        ]
    ):
        return True
    return False


def infer_source_title(chunk: Dict) -> str:
    explicit_title = str(chunk.get("source_title", "")).strip()
    url = chunk.get("source_url", "")
    kategori = chunk.get("kategori", "Genel")
    content = str(chunk.get("content", ""))

    canonical_title = _canonical_title_from_signals(url, content)
    if canonical_title:
        return canonical_title
    if explicit_title and normalize_text(explicit_title) not in GENERIC_SOURCE_TITLES:
        repaired_title = repair_text_encoding(explicit_title)
        canonical_explicit = _canonical_title_from_signals(url, repaired_title)
        if canonical_explicit:
            return canonical_explicit
        return repaired_title

    normalized_url = url.lower()
    normalized_content = normalize_text(content[:800])
    if "yaz okulu yonergesi" in normalized_content:
        return "Yaz Okulu Yönergesi"
    if "diploma diploma defteri gecici mezuniyet belgesi" in normalized_content:
        return "Diploma ve Mezuniyet Belgeleri Yönergesi"
    if "lisans egitim ogretim ve sinav yonetmeligi" in normalized_content:
        return "Lisans Eğitim-Öğretim ve Sınav Yönetmeliği"
    if "cift anadal" in normalized_content or "yandal" in normalized_content:
        return "ÇAP ve Yandal"
    if "yatay gecis" in normalized_content:
        return "Yatay Geçiş"
    if "muafiyet" in normalized_content and "intibak" in normalized_content:
        return "Muafiyet ve İntibak Esasları"
    if "akademik-takvim" in normalized_url or chunk.get("kategori") == "akademik_takvim":
        return "Akademik Takvim"
    extracted_title = _title_from_content_lines(content)
    if extracted_title:
        return extracted_title
    slug_title = _title_from_url_slug(url)
    if slug_title:
        return slug_title
    if "ogrenciisleri.duzce.edu.tr" in normalized_url:
        return "Öğrenci İşleri"
    if kategori == "fakulte_bolum":
        return "Fakülte/Bölüm Sayfası"
    if kategori == "merkezi_mevzuat":
        return "Merkezi Mevzuat"
    return kategori.replace("_", " ").title()


def extract_metadata_years(text: str) -> str:
    years = sorted(set(re.findall(r"\b20\d{2}(?:\s*-\s*20\d{2})?\b", text)))
    return ",".join(year.replace(" ", "") for year in years[:5])


def enrich_chunk_metadata(chunk: Dict) -> Dict:
    enriched = dict(chunk)
    enriched["etiket"] = document_labels().label_for_chunk(enriched)  # duzey, birim, konu; etiketsizse None
    enriched["program_scope"] = enriched.get("program_scope") or infer_chunk_scope(enriched)
    enriched["topic"] = enriched.get("topic") or infer_topic(enriched)
    enriched["source_title"] = enriched.get("source_title") or infer_source_title(enriched)
    enriched["years"] = enriched.get("years") or extract_metadata_years(
        f"{enriched.get('content', '')} {enriched.get('source_url', '')}"
    )
    if "chunk_id" not in enriched:
        content = enriched.get("content", "")
        source_url = enriched.get("source_url", "")
        enriched["chunk_id"] = hashlib.md5(f"{source_url}\n{content}".encode("utf-8")).hexdigest()
    return enriched
