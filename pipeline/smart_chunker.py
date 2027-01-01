"""
smart_chunker.py

knowledge_base.json -> chunks.json

- HTML/PDF iceriginden menu ve yan panel gurultusunu temizler
- Belge basligini icerikten cikarmaya calisir
- Yonetmelik/Yonerge metinlerini madde bazli boler
- Supheli ve anlamsiz chunk'lari olusmadan eler
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from functools import lru_cache
from typing import Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys  # noqa: E402

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from core.bolumler import listed_sources  # noqa: E402
from core.etiketler import document_key  # noqa: E402
from core.text import looks_binary  # noqa: E402
from pipeline.ders_katalogu import trim_course_catalog  # noqa: E402
from pipeline.pdf_tables import TABLE_START, split_tables  # noqa: E402

DATA_DIR = os.path.join(ROOT_DIR, "data")
INPUT_FILE = os.path.join(DATA_DIR, "knowledge_base.json")
RULES_FILE = os.path.join(ROOT_DIR, "source_rules.json")
OUTPUT_FILE = os.path.join(DATA_DIR, "chunks.json")

MIN_CHUNK = 120
MAX_CHUNK = 1200
CHUNK_OVERLAP = 120
MAX_TITLE_LENGTH = 140
# Ayni sitenin en az bu kadar sayfasinda birebir tekrar eden blok menu/yan panel sayilir.
BOILERPLATE_MIN_PAGES = 3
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

LINE_NOISE_PATTERNS = [
    r"^anasayfa$",
    r"^baskanligimiz hakkimizda$",
    r"^yonetim organizasyon semasi$",
    r"^kalite$",
    r"^kalite komisyon u(y|i)eleri(miz)?$",
    r"^birim ic degerlendirme raporlari$",
    r"^sayisal bilgiler.*$",
    r"^stratejik amac ve hedefler$",
    r"^personel$",
    r"^akademik personel$",
    r"^idari personel$",
    r"^bolum sekreterligi$",
    r"^bolum baskaninin mesaji$",
    r"^laboratuvarlar$",
    r"^misyon ve vizyon$",
    r"^tarihce$",
    r"^iletisim$",
    r"^formlar$",
    r"^akademik birim formlari$",
    r"^ogrenci formlari$",
    r"^ogretim programi degisikligi formlari$",
    r"^yonetim$",
    r"^dekanlik$",
    r"^fakulte kurulu kararlari$",
    r"^yonetim kurulu kararlari$",
    r"^kurumsal gorev tanimlari.*$",
    r"^is akis surecleri$",
    r"^hassas gorevler$",
    r"^faaliyet raporu$",
    r"^hizmet standartlari.*$",
    r"^ic kontrol$",
    r"^ogrenci temsilcilikleri konseyi$",
    r"^aday muhendis programi$",
    r"^acik kaynak kodlu yazilimlar$",
    r"^obs$",
    r"^unite101$",
    r"^sss$",
    r"^oneri istek sikayet$",
    r"^ogrenci isleri hakk.*$",
    r"^sinavlarda uygulanacak kurallar$",
    r"^duzce universitesi$",
]

BLOCK_NOISE_PATTERNS = [
    r"baskanligimiz hakkimizda.*?iletisim",
    r"kurumsal gorev tanimlari.*?hizmet standartlari",
    r"yonetim dekanlik.*?bolumler",
]

TOPIC_KEYWORDS = {
    "yaz_okulu": ["yaz okulu", "yaz okulunda", "yaz okulu yonergesi", "yaz okulu egitimi"],
    "staj": ["staj", "sbs", "staj yonergesi", "stajlar hakkinda sikca sorulan sorular", "yaz staji"],
    "cap_yandal": ["cift anadal", "cap", "yandal"],
    "mezuniyet": ["mezuniyet", "diploma", "gecici mezuniyet belgesi"],
    "muafiyet_intibak": ["muafiyet", "intibak", "ders saydirma"],
    "yatay_gecis": ["yatay gecis", "kurum ici", "kurumlararasi"],
    "harc_ucret": ["harc", "ogrenim ucreti", "katki payi"],
}
SKIP_URL_FRAGMENTS = [
    "/sayfa/b149/mevzuat",
    "/duyurular",
    "/sayfa/bd90/pasaport-slemleri",
]


def normalize_text(text: str) -> str:
    translation_table = str.maketrans(
        {
            "ç": "c",
            "ğ": "g",
            "ı": "i",
            "İ": "i",
            "ö": "o",
            "ş": "s",
            "ü": "u",
            "Ç": "c",
            "Ğ": "g",
            "Ö": "o",
            "Ş": "s",
            "Ü": "u",
        }
    )
    text = text.translate(translation_table).lower()
    text = re.sub(r"[^a-z0-9\s./:-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Tabloda not agirligi kendi satirinda durur ("% 40"). Normalize edilince "40" kaldigi icin sayfa numarasi sanilip
# siliniyordu; Isletme yonergesindeki %40, %30, %20, %10 agirliklari parcalara hic girmemisti (31 Ara).
PERCENT_LINE = re.compile(r"%\s?\d{1,3}(?:[.,]\d+)?|\d{1,3}(?:[.,]\d+)?\s?%")


def is_noise_line(line: str) -> bool:
    if PERCENT_LINE.fullmatch(line.strip()):
        return False
    normalized = normalize_text(line)
    if not normalized:
        return True
    if len(normalized) <= 2:
        return True
    if re.fullmatch(r"(pzt|sal|car|per|cum|cmt|paz)", normalized):
        return True
    if re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{4}", normalized):
        return True
    if re.fullmatch(r"\d+", normalized):
        return True
    if "copyright" in normalized:
        return True
    for pattern in LINE_NOISE_PATTERNS:
        if re.fullmatch(pattern, normalized):
            return True
    return False


def split_line_fragments(raw_line: str) -> List[str]:
    parts = re.split(r"\s{2,}|[•\u2022]+|\t+", raw_line)
    fragments = []
    for part in parts:
        piece = " ".join(part.split()).strip(" -:|")
        if piece:
            fragments.append(piece)
    return fragments or [" ".join(raw_line.split()).strip()]


def slug_candidates(url: str) -> List[str]:
    path = unquote(urlparse(url).path or "")
    bits = [bit for bit in path.split("/") if bit and bit != "sayfa"]
    candidates: List[str] = []
    for bit in bits:
        if re.fullmatch(r"[0-9a-f]{3,}", bit.lower()):
            continue
        phrase = bit.replace("-", " ").replace("_", " ").strip()
        if len(normalize_text(phrase)) >= 8:
            candidates.append(phrase)
    return candidates


# Adres adinda Turkce harfler yok; baslikta sik gecen kelimeler duzeltilir ("sikca" -> "sıkça").
_SLUG_TURKISH = {
    "sikca": "sıkça", "kayitlari": "kayıtları", "kayit": "kayıt", "esnasinda": "esnasında",
    "cevaplari": "cevapları", "ogrenci": "öğrenci", "islemleri": "işlemleri", "sinav": "sınav",
    "sinavlari": "sınavları", "gecis": "geçiş", "ucret": "ücret", "ucretleri": "ücretleri",
}


def slug_title(phrase: str) -> str:
    """Adresteki adi okunur basliga cevirir: "ders kayitlari ... sorular" -> "Ders kayıtları ... sorular"."""
    words = [_SLUG_TURKISH.get(word.lower(), word) for word in phrase.split()]
    text = " ".join(words)
    return text[:1].upper() + text[1:]


# Kirpilan bas kisimda 100 kelimede bundan az cumle varsa menu sayilir (baglanti listeleri, gezinme).
NAV_SENTENCE_DENSITY = 2.0
_SENTENCE_END = re.compile(r"[^.?!]*[a-zçğıöşü]{3,}[.?!](?=\s|$)")
_LINK_SENTENCE = re.compile(r"t[ıi]klay[ıi]n[ıi]z[.!]?$", re.IGNORECASE)


def looks_like_navigation(text: str) -> bool:
    """Metin menu ya da baglanti listesi gibi mi: cumle yogunlugu cok dusuk.

    "... icin tiklayiniz." satirlari cumle sayilmaz; bunlar baglanti listesidir.
    """
    words = len(text.split())
    if not words:
        return True
    sentences = [s for s in _SENTENCE_END.findall(text) if not _LINK_SENTENCE.search(s.strip())]
    return 100 * len(sentences) / words < NAV_SENTENCE_DENSITY


@lru_cache(maxsize=1)
def _listed_keys() -> frozenset:
    return frozenset(document_key(url) for url in listed_sources())


def page_text(text: str, url: str, content_type: str) -> str:
    """Sayfanin parcalanacak metni. Elle secilmis kaynagin (data/bolum_kaynaklari.json) basi atilmaz: sayfa cekilirken
    menusu zaten ayiklanir, geriye kalan kisa satirlar menu degil bilgidir. Yonetim Bilisim Sistemleri'nin Isletmede
    Mesleki Egitim sayfasinda basvuru, baslangic ve bitis tarihleri boyle siliniyordu."""
    return text if document_key(url) in _listed_keys() else trim_to_relevant_start(text, url, content_type)


def trim_to_relevant_start(text: str, url: str, content_type: str = "html") -> str:
    """Web sayfasinin basindaki menuyu atar; yalniz atilacak kisim gercekten menu ise.

    Eskiden bu kesim her belgeye uygulaniyordu: metinde "staj raporu" gibi bir ifade 600.
    karakterden sonra gecince oncesi siliniyordu. Staj yonergelerinin ilk maddeleri, bolum staj
    sayfasindaki "25 is gunu" cumlesi ve Staj SSS'nin ilk ~30 sorusu boyle kayboluyordu.
    Simdi PDF/DOCX gibi belgelere hic uygulanmaz; web sayfasinda da atilacak kisim cumle
    iceriyorsa (menu degilse) metin oldugu gibi kalir.
    """
    if content_type != "html":
        return text
    normalized_text = normalize_text(text)
    best_index = None

    url_lower = url.lower()
    special_markers = []
    if "bm.mf.duzce.edu.tr/sayfa/878b" in url_lower:
        special_markers = [
            "ulusal staj programi kapsaminda",
            "1 ogrenci staj dersine daha onceden",
            "staj dersi ders planinda yer alan donemden",
            "stajini tamamlamayan ogrenci mezuniyet",
            "sbs den doldurup cikarttigimiz belgeyi",
        ]
    elif "bm.mf.duzce.edu.tr/sayfa/17ac" in url_lower:
        special_markers = [
            "yaz ogretiminde esdeger ders degerlendirmesi",
            "bolumumuz tarafindan duyurulan",
        ]
    elif "mf.duzce.edu.tr/sayfa/967a" in url_lower:
        special_markers = [
            "yaz staji donemleri icin tiklayiniz",
            "devlet katkisi formlari",
        ]

    for marker in special_markers:
        idx = normalized_text.find(marker)
        if idx >= 300:
            best_index = idx
            break

    for candidate in slug_candidates(url):
        normalized_candidate = normalize_text(candidate)
        if len(normalized_candidate) < 8:
            continue
        for match in re.finditer(re.escape(normalized_candidate), normalized_text):
            if match.start() >= 600:
                best_index = match.start()
                break
        if best_index is not None:
            break

    if best_index is None:
        for marker in [
            "2026 2027 egitim ogretim yili",
            "2025 2026 egitim ogretim yili",
            "staj raporu",
            "staj kabul",
            "ulusal staj programi kapsaminda",
            "1 ogrenci staj dersine",
            "staj dersi ders planinda",
            "yaz okulu acan akademik birim sayisi",
            "devlet katkisi formlari",
            "mezun olmaya hak kazanir",
            "ogrencinin staj bitis tarihini takiben",
        ]:
            idx = normalized_text.find(marker)
            if idx >= 600:
                best_index = idx
                break

    if best_index is None:
        return text

    approx_ratio = best_index / max(len(normalized_text), 1)
    raw_start = max(0, int(len(text) * approx_ratio) - 120)
    if not looks_like_navigation(text[:raw_start]):
        return text
    return text[raw_start:].strip()


_DATE_LINE = re.compile(r"^\s*\d{1,2}\.\d{1,2}\.\d{4}\s*$")


def looks_like_academic_calendar(text: str) -> bool:
    """Akademik takvim PDF'i mi? Basinda "akademik takvim" gecer ve cok sayida yalniz-tarih satiri vardir."""
    date_lines = sum(1 for line in text.splitlines() if _DATE_LINE.match(line))
    return "akademik takvim" in normalize_text(text[:6000]) and date_lines >= 15


_CALENDAR_HEADERS = {"baslangic", "bitis", "aciklama"}
_WORD_DATE = re.compile(
    r"\b\d{1,2}\s+(?:ocak|subat|mart|nisan|mayis|haziran|temmuz|agustos|eylul|ekim|kasim|aralik)\b"
)


def _is_caps(line: str) -> bool:
    letters = [ch for ch in line if ch.isalpha()]
    return len(letters) >= 3 and all(ch.isupper() for ch in letters)


def _calendar_date_key(value: str) -> tuple:
    day, month, year = (int(part) for part in value.split("."))
    return year, month, day


def calendar_rows(text: str) -> str:
    """Takvim tablosunda tarih ve aciklama ayri satirlarda gelir; guvenle eslesen tarihler aciklamaya baglanir.

    PDF'ten cikan metinde "9.07.2026 / 21.07.2026 / Kurumlararasi Yatay Gecis Basvurulari" ayri
    satirlardir ve clean_text yalniz-tarih satirlarini gurultu sayip atiyordu: olaylar kaliyor,
    tarihleri kayboluyordu. Yanlis tarih hic tarihten kotudur, bu yuzden yalniz su durumlarda baglanir:

    - Iki tarih, ilki ikincisinden once ya da ayni gun: aralik ("9.07.2026 – 21.07.2026: ...").
    - Tek tarih, bolumun basligi "Baslangic / Bitis / Aciklama" ise o gunun tarihi
      ("22.09.2025: DERSLERIN BASLAMASI", lisansustu takvimi).
    - Tek tarih, baslik yalniz "Bitis / Aciklama" ise bitis tarihidir; baslangic sutunu PDF'te
      ayri bir blok olarak gelir ("son gun 18.09.2026: Guz Yariyili Ders Kayitlari"). Dogrulama:
      "Yaz Okulu 5 hafta" satirinin tarihi 13.08.2027, takvimin kendi yazdigi "YAZ OKULU
      (12 Temmuz-13 Agustos 2027)" bitisiyle ayni.

    Baglanmayanlar: baslik kelimeleri ("Baslangic"), kendi tarihini yaziyla yazan satirlar ("GUZ
    YARIYILI (21 Eylul 2026 - 02 Ocak 2027)"), tamami buyuk harf sutun etiketleri ("BAHAR", "GUZ
    DONEMI YATAY GECIS"; yalniz tam basliktaki tek tarihe baglanir), ters sirali iki tarih ve ikiden
    fazla ardisik tarih (baslangic sutununun toplu dokumu; hangi satira ait oldugu bilinmez).
    """
    rows, dates, recent = [], [], []
    layout = ""  # "tam": Baslangic/Bitis/Aciklama, "bitis": yalniz Bitis/Aciklama
    for raw_line in text.replace("\r\n", "\n").splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        if _DATE_LINE.match(line):
            dates.append(line)
            continue
        normalized = normalize_text(line)
        if normalized == "baslangic":
            layout = ""  # ya tam baslik basliyor ya da baslangic sutununun ayri dokumu
        elif normalized == "aciklama" and recent[-1:] == ["bitis"]:
            layout = "tam" if recent[-2:-1] == ["baslangic"] else "bitis"
        recent = (recent + [normalized])[-3:]
        attachable = normalized not in _CALENDAR_HEADERS and not _WORD_DATE.search(normalized)
        caps = _is_caps(line)
        if attachable and not caps and len(dates) == 2 and _calendar_date_key(dates[0]) <= _calendar_date_key(dates[1]):
            rows.append(f"{dates[0]} – {dates[1]}: {line}")
        elif attachable and len(dates) == 1 and layout == "tam":
            rows.append(f"{dates[0]}: {line}")
        elif attachable and not caps and len(dates) == 1 and layout == "bitis":
            rows.append(f"son gün {dates[0]}: {line}")
        else:
            if dates:
                rows.append(" ".join(dates))
            rows.append(line)
        dates = []
    if dates:
        rows.append(" ".join(dates))
    return "\n".join(rows)


def skip_calendar_chunk(text: str, meta: Dict) -> bool:
    """Akademik takvimin parcalari icin atma kurali: yalniz cok kisa parcalar atilir.

    Genel gurultu kurali (noise_score) cok tarih ve gun adi geceni "takvim izgarasi" sayip atiyor.
    Akademik takvimde bu metnin kendisidir: "GUZ YARIYILI (21 Eylul 2026 - 02 Ocak 2027)" satirini
    tasiyan telafi tablosu boyle kaybolmustu (PR #63 sonrasi).
    """
    return len(text.strip()) < MIN_CHUNK


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    kept_lines = []
    for raw_line in text.splitlines():
        for line in split_line_fragments(raw_line):
            if is_noise_line(line):
                continue
            kept_lines.append(line)

    cleaned = "\n".join(kept_lines)
    for pattern in BLOCK_NOISE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned)
    return cleaned.strip()


# Belge basliginin aranacagi bas kisim (karakter). Resmi Gazete ust bilgisi ve uzun
# basliklar buna sigar; metnin govdesindeki gecisler sigmaz.
TITLE_HEAD_CHARS = 400

# Basliktan once gelen ust bilgi satirlari: "T.C.", sayfa numarasi, Resmi Gazete tarihi ve
# sayisi, "YÖNETMELİK", "Düzce Üniversitesinden:", komisyon tutanagi, "EK-2".
HEADER_LINE_PATTERN = re.compile(
    r"^(?:t\.?\s*c\.?|\d{1,3}|ek\s*-?\s*\d+|yonetmelik|yonerge|resm\w? ?gazete.*|sayi\s*:?.*"
    r"|duzce universitesinden\s*:?|.*mevzuat komisyonu.*|.*toplanti tutanagi.*"
    r"|\d{1,2}\s+(?:ocak|subat|mart|nisan|mayis|haziran|temmuz|agustos|eylul|ekim|kasim|aralik)\s+\d{4}.*)$"
)
# Baslik blogunun bittigi yer: ilk bolum, "Amac" ya da ilk madde.
TITLE_STOP_PATTERN = re.compile(r"^(?:birinci bolum|bolum\s*1|amac\b.*|madde\s*\d+.*|genel hukumler)$")
# Bir belge basligini bitiren turler.
DOCUMENT_TYPE_PATTERN = re.compile(
    r"\b(?:yonetmeligi|yonergesi|esaslari|esaslar|ilkeleri|talimati|kilavuzu|proseduru|usulleri"
    r"|(?:hakkinda|iliskin|dair) (?:yonetmelik|yonerge))\b"
)
# Resmi belgelerin basligi uzun olabilir (pedagojik formasyon esaslari ~150 karakter).
MAX_FORMAL_TITLE_LENGTH = 200
SMALL_TITLE_WORDS = {"ve", "ile", "ilə", "icin", "için", "veya", "ya", "da", "de", "ki"}


def turkish_title_case(text: str) -> str:
    """BÜYÜK HARFLİ başlığı 'Lisans Eğitim-Öğretim ve Sınav Yönetmeliği' biçimine çevirir."""

    # Turkce harfi hic olmayan ("DUZCE UNIVERSITESI") metinde I harfi "ı" degil "i" okunur.
    turkish = any(ch in text for ch in "İŞĞÜÖÇışğüöç")

    def lower_tr(word: str) -> str:
        if turkish:
            word = word.replace("I", "ı").replace("İ", "i")
        return word.lower()

    def cap_tr(word: str) -> str:
        if not word:
            return word
        first = {"i": "İ", "ı": "I"}.get(word[0], word[0].upper()) if turkish else word[0].upper()
        return first + word[1:]

    words = []
    for index, word in enumerate(text.split()):
        lowered = lower_tr(word)
        if index and lowered in SMALL_TITLE_WORDS:
            words.append(lowered)
            continue
        # "EĞİTİM-ÖĞRETİM", "TEZİ/ÇALIŞMASI", "(MEYOK)" gibi parcalarin her biri buyuk harfle baslar
        words.append(re.sub(r"(^|[-/(])(\w)", lambda m: m.group(1) + cap_tr(m.group(2)), lowered))
    return " ".join(words)


def _mostly_upper(line: str) -> bool:
    letters = [ch for ch in line if ch.isalpha()]
    return bool(letters) and sum(ch.isupper() for ch in letters) / len(letters) >= 0.8


def formal_document_title(text: str, max_lines: int = 30) -> str:
    """Yonetmelik/yonerge gibi resmi belgelerin, bazen birkac satira bolunmus basligini bulur.

    Ornek: "11 Mayıs 2025 PAZAR / Resmî Gazete / ... / DÜZCE ÜNİVERSİTESİ LİSANS EĞİTİM-ÖĞRETİM VE /
    SINAV YÖNETMELİĞİ / BİRİNCİ BÖLÜM" -> "Düzce Üniversitesi Lisans Eğitim-Öğretim ve Sınav Yönetmeliği".
    Eskiden ilk satir alindigi icin bu belgenin basligi "11 Mayıs 2025 PAZAR" oluyordu.
    """
    # Bazi PDF'lerde Turkce harfler bozuk cikiyor: "EĞĠTĠM", "YURTDIġINDA".
    text = str(text).replace("Ġ", "İ").replace("ġ", "ş")
    lines: List[str] = []
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line:
            continue
        if TITLE_STOP_PATTERN.match(normalize_text(line)):
            break
        lines.append(line)
        if len(lines) >= max_lines:
            break

    end = None
    for index in range(len(lines) - 1, -1, -1):
        normalized = normalize_text(lines[index])
        if index and normalized in {"yonetmelik", "yonerge"}:
            # "... HAKKINDA" / "YÖNETMELİK" iki satira bolunmus olabilir
            normalized = f"{normalize_text(lines[index - 1])} {normalized}"  # "... İLİŞKİN" / "YÖNETMELİK"
        if DOCUMENT_TYPE_PATTERN.search(normalized) and _mostly_upper(lines[index]):
            end = index
            break
    if end is None:
        return ""

    block = [lines[end]]
    for index in range(end - 1, max(end - 4, -1), -1):
        line = lines[index]
        if HEADER_LINE_PATTERN.match(normalize_text(line)) or not _mostly_upper(line):
            break
        block.insert(0, line)

    title = ""
    for part in block:
        if title.endswith("-"):
            title += part  # "EĞİTİM-" + "ÖĞRETİM"
        else:
            title = f"{title} {part}".strip()
    words = title.split()
    half = len(words) // 2
    if len(words) % 2 == 0 and words[:half] == words[half:]:
        title = " ".join(words[:half])  # baslik iki kez yazilmis (kapak + ilk sayfa)
    title = re.sub(r"(\w)ÜNİVERSİTESİ", r"\1 ÜNİVERSİTESİ", title)  # "DÜZCEÜNİVERSİTESİ"
    title = re.sub(r"^T\.\s*C\.\s*", "", title)
    if normalize_text(title).startswith("icindekiler"):
        return ""
    title = turkish_title_case(title)
    if len(title) > MAX_FORMAL_TITLE_LENGTH or len(title.split()) < 2:
        return ""
    return title


def is_header_line(line: str) -> bool:
    return bool(HEADER_LINE_PATTERN.match(normalize_text(line)))


def canonical_title_from_signals(url: str, text: str) -> str:
    normalized_url = str(url).lower()
    # Icerik kurallari yalnizca belgenin basina bakar. Eskiden ilk 1800 karaktere bakiliyordu;
    # "transkript" ya da "Lisans ... Yonetmeligi" metnin icinde gecince belgeye yanlis baslik
    # veriliyordu (or. On Lisans Yonetmeligi -> "Ogrenci Belgesi ve Transkript Islemleri").
    normalized_text = normalize_text(str(text)[:TITLE_HEAD_CHARS])
    combined = f"{normalized_url} {normalized_text}"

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

    formal = formal_document_title(text)
    if formal:
        return formal

    content_overrides = [
        ("tek cift ders sinavlari hakkinda sss", "Tek/Çift Ders Sınavları Hakkında SSS"),
        ("2025 2026 egitim ogretim yili bahar yariyili ders kayit", "2025-2026 Bahar Ders Kayıt ve Kayıt Yenileme Duyurusu"),
        ("duzce universitesi cift anadal programi yonergesi", "Düzce Üniversitesi Çift Anadal Programı Yönergesi"),
        ("diploma diploma defteri gecici mezuniyet belgesi", "Diploma ve Mezuniyet Belgeleri Yönergesi"),
        ("diploma ve mezuniyet belgeleri yonergesi", "Diploma ve Mezuniyet Belgeleri Yönergesi"),
        ("lisans egitim ogretim ve sinav yonetmeligi", "Lisans Eğitim-Öğretim ve Sınav Yönetmeliği"),
        ("on lisans egitim ogretim ve sinav yonetmeligi", "Ön Lisans Eğitim-Öğretim ve Sınav Yönetmeliği"),
        ("yaz okulu uygulama esaslari", "Yaz Okulu Yönergesi"),
        ("yaz okulu yonergesi", "Yaz Okulu Yönergesi"),
        ("muhendislik fakultesi ve teknoloji fakultesi staj yonergesi", "Düzce Üniversitesi Mühendislik ve Teknoloji Fakülteleri Staj Yönergesi"),
        ("stajlar hakkinda sikca sorulan sorular", "Bilgisayar Mühendisliği - Staj SSS"),
    ]
    for marker, title in content_overrides:
        if marker in combined:
            return title
    # Konu kelimesi kurallari (belge adi degil, konu adi): yalniz belgenin ILK satirinda ya da adresinde
    # gecerse baslik olur. Eskiden belgenin ilk 400 karakterinin herhangi bir yerinde gecmesi yetiyordu:
    # "Unutanlar ... öğrenci belgesi alabilirler" cumlesi yuzunden iki sinav programi duyurusu, "transkriptinde
    # toplam 157 kredi" cumlesi yuzunden mezuniyet kurallari belgesi "Öğrenci Belgesi ve Transkript İşlemleri"
    # basligini aliyordu (veri sınıflandırması, 26 Ara).
    topic_overrides = [
        ("ogrenci belgesi", "Öğrenci Belgesi ve Transkript İşlemleri"),
        ("transkript", "Öğrenci Belgesi ve Transkript İşlemleri"),
        ("akademik takvim", "Akademik Takvim"),
    ]
    first_line = first_text_line(text)
    heading = f"{normalized_url} {normalize_text(first_line if len(first_line) <= MAX_TITLE_LENGTH else '')}"
    for marker, title in topic_overrides:
        if marker in heading:
            return title
    return ""


def _alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", normalize_text(text))


def first_text_line(text: str) -> str:
    """Belgenin bos olmayan ilk satiri (antet satirlari atlanir)."""
    for line in str(text).splitlines()[:25]:
        line = " ".join(line.split()).strip()
        if line and not is_letterhead_line(line):
            return line
    return ""


# Resmi yazilarin antet ve e-imza satirlari baslik degildir ("Bu belge, guvenli elektronik imza ile
# imzalanmistir.", "Evrak Tarih ve Sayisi", "DUZCE UNIVERSITESI REKTORLUGU"...). Baslik aranirken atlanir.
LETTERHEAD_PATTERNS = [
    re.compile(pattern)
    for pattern in [
        r"guvenli elektronik imza",
        r"^evrak tarih ve sayisi",
        r"^belge dogrulama",
        r"^belge takip",
        r"^bilgi icin\b",
        r"^unvani\b",
        r"^adres\b",
        r"^telefon\b",
        r"^e posta\b",
        r"^kep adresi",
        r"^sayi\b",
        r"^t c$",
        r"^duzce universitesi rektorlugu$",
        r"geregini bilgilerinize",
        r"^son guncelleme\b",
        r"^ek \d+$",
        r"arz ederim",
        r"^web\b",
        r"dekanligi(?: ?na)?$",
        r"baskanligi(?: ?na)?$",
        r"mudurlugu(?: ?ne)?$",
    ]
]
KONU_LINE = re.compile(r"^\s*konu\s*[|:]+\s*:?\s*(.+)$", re.IGNORECASE)


def is_letterhead_line(line: str) -> bool:
    normalized = normalize_text(line)
    return any(pattern.search(normalized) for pattern in LETTERHEAD_PATTERNS)


def strip_letterhead(text: str) -> str:
    """Baslik aramak icin: antet ve e-imza satirlari cikarilmis metin (parca metni degismez)."""
    return "\n".join(line for line in text.splitlines() if not is_letterhead_line(line))


def subject_line(text: str, max_lines: int = 60) -> str:
    """Resmi yazinin "Konu : ..." satiri (yoksa bos). Ust yazilarda belgenin asil adi budur.

    PDF tablosundan gelen metinde "Konu" ile degeri ayri satirlarda olabilir ("Konu" / ": Zorunlu Staj ...").
    """
    lines = [line.strip() for line in text.splitlines()[:max_lines]]
    for index, line in enumerate(lines):
        match = KONU_LINE.match(line)
        if not match and re.fullmatch(r"konu\s*[|:]*", line, re.IGNORECASE) and index + 1 < len(lines):
            match = re.match(r"^[|:\s]*(.+)$", lines[index + 1])
        if match:
            subject = " ".join(match.group(1).split()).strip(" .:|")
            if len(subject) >= 6:
                return subject[:MAX_TITLE_LENGTH]
    return ""


def extract_title(text: str, url: str, kategori: str, icerik_tipi: str) -> str:
    canonical_title = canonical_title_from_signals(url, text)
    if canonical_title:
        return canonical_title

    lines = [" ".join(line.split()).strip() for line in text.splitlines()]
    candidates = []
    for line in lines[:25]:
        if not line or is_noise_line(line) or is_header_line(line):
            continue
        if line.startswith("*") or "…" in line or "...." in line:
            continue  # form dipnotu ya da doldurulacak bos alan
        normalized = normalize_text(line)
        if len(normalized) < 4:
            continue
        if len(line) > MAX_TITLE_LENGTH:
            continue
        candidates.append(line)

    url_titles = slug_candidates(url)
    if "/duyuru/" in url and url_titles:
        # Duyurunun ilk satiri adresteki adla ayniysa o kullanilir: Turkce harfleri ve tireleri korur
        # ("2026 27 Guz Final Sinav Programi" yerine "2026-27 Güz Final Sınav Programı").
        if candidates and _alnum(candidates[0]) == _alnum(url_titles[0]) and candidates[0] != candidates[0].upper():
            return candidates[0]
        return url_titles[0].title()
    if not candidates:
        if url_titles:
            return url_titles[0].title()
        return kategori.replace("_", " ").title()

    joined = " ".join(candidates[:4] + url_titles[:2])
    normalized_joined = normalize_text(joined)
    normalized_url_titles = normalize_text(" ".join(url_titles))

    if any(marker in normalized_url_titles for marker in ["cift anadal", "yandal"]):
        return "CAP ve Yandal"
    if "yaz okulu" in normalized_url_titles and "bilgisayar muhendisligi" in normalized_joined:
        return "Bilgisayar Muhendisligi - Yaz Okulu"
    if "yaz okulu yonergesi" in normalized_joined:
        return "Yaz Okulu Yonergesi"
    if "yaz okulu egitimi" in normalized_joined:
        return "Yaz Okulu Egitimi"
    if "stajlar hakkinda sikca sorulan sorular" in normalized_joined:
        return "Bilgisayar Muhendisligi - Staj SSS"
    if "bilgisayar muhendisligi" in normalized_joined and "staj" in normalized_joined:
        return "Bilgisayar Muhendisligi - Staj"
    if "yaz staji" in normalized_joined:
        return "Muhendislik Fakultesi - Yaz Staji"
    # Yalniz ilk satir: ilk dort satirin birinde "diploma" gecmesi yetiyordu; form listesi ("... FR29 Diploma
    # Talep Formu") ve staj bilgilendirme sayfasi bu basligi aliyordu (veri sınıflandırması, 26 Ara).
    normalized_first = normalize_text(candidates[0])
    if "gecici mezuniyet belgesi" in normalized_first or "diploma" in normalized_first:
        return "Diploma ve Mezuniyet Belgeleri Yonergesi"
    if "cift anadal" in normalized_joined or "yandal" in normalized_joined:
        return "CAP ve Yandal"
    first = candidates[0]
    if icerik_tipi == "html" and first.lstrip("-•* ").endswith("?") and url_titles:
        # Sikca sorulan sorular sayfasinin ilk sorusu baslik olmaz ("Çakışan dersleri seçebilir miyim?"
        # sayfanin 9 parcasinin hepsine baslik oluyordu); sayfanin adresindeki adi kullanilir.
        return slug_title(url_titles[0])
    if "akademik takvim" in normalized_joined:
        return "Akademik Takvim"
    if re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{4}", first):
        if "yaz okulu" in normalized_joined or "2025 2026" in normalized_joined:
            return "2025-2026 Akademik Takvim"
        return "Akademik Takvim"
    if normalize_text(first) in GENERIC_SOURCE_TITLES and len(candidates) > 1:
        for candidate in candidates[1:]:
            if normalize_text(candidate) not in GENERIC_SOURCE_TITLES:
                return candidate
    if icerik_tipi == "html" and len(first.split()) <= 2 and len(candidates) > 1:
        return candidates[1]
    return first


def category_from_content(url: str, mevcut: str, title: str, text: str) -> str:
    ul = url.lower()
    normalized_text_content = normalize_text(f"{title} {text[:1200]} {ul}")

    if "bm.mf.duzce.edu.tr/sayfa/878b" in ul:
        return "staj"
    if "bm.mf.duzce.edu.tr/sayfa/17ac" in ul:
        return "yaz_okulu"
    if "mf.duzce.edu.tr/sayfa/967a" in ul:
        return "staj"
    if mevcut == "duyuru" or "/duyuru/" in ul:
        return "duyuru"
    if calendar_start_year(title) is not None:
        return "akademik_takvim"  # takvim metni her konudan soz eder; anahtar kelimeye birakilmaz

    for kategori, keywords in TOPIC_KEYWORDS.items():
        if any(keyword in normalized_text_content for keyword in keywords):
            return kategori

    if any(k in ul for k in ["yonetmelik", "yonerge", "mevzuat"]):
        return "yonetmelik"
    if any(k in ul for k in ["staj", "mesleki-egitim"]):
        return "staj"
    if any(k in ul for k in ["yaz-okulu", "yaz_okulu"]):
        return "yaz_okulu"
    if any(k in ul for k in ["duyuru", "haber"]):
        return "duyuru"
    if "takvim" in ul:
        return "akademik_takvim"
    if mevcut not in {"", "genel", "belgeler", "merkezi_mevzuat", "fakulte_bolum"}:
        return mevcut
    if "pdf" in ul or "getfile" in ul or "content.duzce.edu.tr/file/" in ul:
        return "belge_pdf"
    return mevcut or "genel"


def looks_like_calendar_grid(text: str) -> bool:
    normalized = normalize_text(text)
    weekday_hits = sum(day in normalized for day in ["pzt", "sal", "car", "per", "cum", "cmt", "paz"])
    period_hits = len(re.findall(r"\b\d+\. donem\b", normalized))
    date_hits = len(re.findall(r"\b\d{1,2}\.\d{1,2}\.\d{4}\b", text))
    return weekday_hits >= 5 and (period_hits >= 3 or date_hits >= 10)


def noise_score(text: str, source_title: str = "") -> int:
    normalized = normalize_text(text)
    score = 0
    if looks_like_calendar_grid(text):
        score += 8
    if "|" in text:
        score += 2
    if len(re.findall(r"\b(pzt|sal|car|per|cum|cmt|paz)\b", normalized)) >= 5:
        score += 4
    if any(
        marker in normalized
        for marker in ["baskanligimiz hakkimizda", "yonetim organizasyon", "kalite komisyon", "tanitim videosu"]
    ):
        score += 6
    if any(
        marker in normalized
        for marker in ["akademik personel", "idari personel", "bolum baskaninin mesaji", "personel"]
    ):
        score += 5
    if source_title and normalize_text(source_title) in {"fakulte bolum", "ogrenci isleri"} and len(normalized.split()) < 40:
        score += 3
    return score


def should_skip_chunk(text: str, meta: Dict) -> bool:
    normalized = normalize_text(text)
    if len(text.strip()) < MIN_CHUNK:
        return True
    # "|" sayfada menu ayracidir; Word ve Excel'de tablo hucresini ayirir (crawler.docx_text), gurultu sayilmaz.
    scored = text.replace("|", " ") if meta.get("icerik_tipi") in ("docx", "xlsx") else text
    if noise_score(scored, meta.get("source_title", "")) >= 7:
        return True
    if normalized.count("bolum") >= 6 and normalized.count("muhendisligi") >= 4 and len(normalized.split()) < 120:
        return True
    if normalized.startswith("pzt sal car per cum"):
        return True
    return False


# Parca sinirinda bir sonraki parcaya tasinan kisa satirlar: "C.", "1.", "a)" gibi siralama
# isaretleri ve noktalama ile bitmeyen kisa satirlar (baslik ya da PDF'te bolunmus cumle basi).
_ENUMERATOR = re.compile(r"^(?:[A-Za-zÇĞİÖŞÜçğıöşü]|\d{1,2}|[IVX]{1,4})[.)]$")
CARRY_MAX_CHARS = 150


def _leads_next(sentence: str) -> bool:
    if _ENUMERATOR.match(sentence):
        return True
    return len(sentence) <= 90 and not sentence.endswith((".", ":", ";", ",", "?", "!", ")"))


def split_sentences(text: str, max_length: int) -> List[str]:
    """Metni en fazla max_length karakterlik parcalara cumle sinirindan boler.

    Bir parcanin sonunda kalan baslik ve siralama isareti sonraki parcaya tasinir. Ornek (FR22
    staj sozlesmesi): "C. Duzce Universitesi Muhendislik Fakultesinin Sorumluluklari 1." bir
    parcanin sonunda kaliyordu; sonraki parcadaki "4. ... ogrencilerin sigorta islemlerini yapar"
    maddesi oznesiz kaliyor, model "kurum yapar" diye cevapliyordu.
    """
    if len(text) <= max_length:
        return [text]
    parts, buffer = [], []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        sentence = sentence.strip()
        if not sentence:
            continue
        size = sum(len(item) + 1 for item in buffer)
        if buffer and size + len(sentence) > max_length:
            carry = []
            while len(buffer) > 1 and _leads_next(buffer[-1]) and sum(len(i) + 1 for i in carry) + len(buffer[-1]) <= CARRY_MAX_CHARS:
                carry.insert(0, buffer.pop())
            parts.append(" ".join(buffer))
            buffer = carry + [sentence]
        else:
            buffer.append(sentence)
    if buffer:
        parts.append(" ".join(buffer))
    safe_parts = []
    for part in parts:
        if len(part) > max_length:
            safe_parts.extend(hard_split(part, max_length))
        else:
            safe_parts.append(part)
    return [part for part in safe_parts if len(part) >= MIN_CHUNK]


def hard_split(text: str, max_length: int) -> List[str]:
    if len(text) <= max_length:
        return [text]
    words = text.split()
    if not words:
        return []

    parts = []
    start = 0
    while start < len(words):
        length = 0
        end = start
        while end < len(words):
            extra = len(words[end]) + (1 if length else 0)
            if length + extra > max_length and end > start:
                break
            length += extra
            end += 1
        part = " ".join(words[start:end]).strip()
        if len(part) >= MIN_CHUNK:
            parts.append(part)
        if end >= len(words):
            break
        overlap = 0
        next_start = end
        while next_start > start:
            overlap += len(words[next_start - 1]) + 1
            if overlap >= CHUNK_OVERLAP:
                break
            next_start -= 1
        start = max(next_start, start + 1)
    return parts


_ARTICLE_START = re.compile(r"(?=^(?:MADDE|Madde)\s+\d+)", re.M)
_ARTICLE_NO = re.compile(r"^(?:MADDE|Madde)\s+(\d+)", re.M)
_PARAGRAPH_HEADING = re.compile(r"^\((\d+)\)\s+(.{3,100})$\n(?=[a-hçğ]\)\s|[A-ZÇĞİÖŞÜ])", re.M)
_PARAGRAPH_HEADING_MAX_WORDS = 9
_ITEM_HEAD = re.compile(r"^([a-hçğıöşü])\)\s+([^:\n]{3,90}):", re.M)


def _is_heading_line(line: str) -> bool:
    """Madde basligi mi? ("Kayit islemleri", "Disiplin amirleri"): kisa, cumle gibi bitmiyor."""
    line = line.strip()
    return (
        2 <= len(line) <= 80
        and len(line.split()) <= 8
        and not re.search(r"[.;:,)?!]$", line)
        and not _ARTICLE_NO.match(line)
        and not re.match(r"^\(?\d+\)|^[a-hçğıöşü]\)", line)
        and bool(re.match(r"[A-ZÇĞİÖŞÜ]", line))
        and bool(re.search(r"[A-Za-zÇĞİÖŞÜçğıöşü]{3}", line))
    )


_CHAPTER_LINE = re.compile(r"^[A-ZÇĞİÖŞÜ]+(?:\s[A-ZÇĞİÖŞÜ]+)?\s+B[ÖO]L[ÜU]M$")


def _after_chapter_heading(lines: List[str]) -> bool:
    """Madde basligindan once bolum basligi mi var? ("BEŞİNCİ BÖLÜM" / "Mezuniyet ve Diplomalar").

    Lisans Yonetmeligi'nde "Mezuniyet ve dereceye giren öğrenciler" basligi bolum basliginin hemen
    altinda duruyordu; ustundeki satir cumle gibi bitmedigi icin baslik maddeye tasinmiyor, Madde 36
    "mezuniyet" kelimesi olmadan aranıyordu (mezuniyet şartları sorusunda ilk 20'ye girmiyordu).
    """
    tail = [line.strip() for line in lines[-2:]]
    if tail and _CHAPTER_LINE.match(tail[-1]):
        return True
    return len(tail) == 2 and bool(_CHAPTER_LINE.match(tail[0])) and _is_heading_line(tail[1])


def _article_sections(text: str) -> List[str]:
    """Metni maddelere boler. Maddenin basligi PDF'te "MADDE n" satirinin hemen ustunde durur;
    duz bolmede onceki maddenin sonuna yapisiyordu ("... ertelenemez. Kayit islemleri").
    Baslik satiri ait oldugu maddeye tasinir."""
    sections = [section for section in _ARTICLE_START.split(text)]
    for i in range(len(sections) - 1):
        lines = sections[i].rstrip().split("\n")
        # Onceki satir cumle gibi bitmeli; bitmiyorsa son satir asagi kayan cumlenin devamidir.
        if (
            len(lines) >= 2
            and _is_heading_line(lines[-1])
            and (re.search(r"[.;:]$", lines[-2].strip()) or _after_chapter_heading(lines[:-1]))
            and _ARTICLE_NO.match(sections[i + 1].lstrip())
        ):
            sections[i] = "\n".join(lines[:-1])
            sections[i + 1] = f"{lines[-1].strip()}\n{sections[i + 1].lstrip()}"
    return sections


def _squash(text: str) -> str:
    return " ".join(text.split())


def _paragraph_headings(section: str) -> List[Tuple[int, str, str]]:
    """Uzun maddelerde fikra basliklari: "(1) Disiplin cezalari ve ... disiplin suclari" gibi
    kendi satirinda duran kisa basliklar. (konum, fikra no, baslik); konum _squash edilmis metinde."""
    squashed = _squash(section)
    headings = []
    for match in _PARAGRAPH_HEADING.finditer(section):
        title = match.group(2).strip()
        # Satira sigmayip asagi kayan cumle baslik sayilmaz: baslik noktalama ile bitmez, ardindan
        # bent ("a)") ya da buyuk harfle yeni satir gelir.
        if (
            re.search(r"[.;:,]$", title)
            or "," in title
            or title.startswith("(")
            or len(title.split()) > _PARAGRAPH_HEADING_MAX_WORDS
        ):
            continue
        position = squashed.find(_squash(f"({match.group(1)}) {match.group(2)}"))
        if position >= 0:
            headings.append((position, match.group(1), title))
    return headings


def regulation_chunks(text: str, meta: Dict) -> List[Dict]:
    """Yonetmelik/kanun metni: her madde ayri, uzun maddeler cumle sinirindan bolunur.

    Bolunen maddenin devam parcasi neyin devami oldugunu soylemiyordu: 2547 s. Kanun md. 54'te
    ceza turleri 5 parcaya yayiliyor ve "Disiplin cezasi turleri nelerdir?" sorusunda usul
    parcalari one cikiyordu (K2 24 Ara, disiplin_islemleri_001). Bu yuzden:
    - her parcaya "baglam" yazilir: madde no, madde basligi ve parcanin icinde bulundugu fikra basligi
      (aramada ve cevap isteminde kullanilir, parcanin metni degismez);
    - fikrada "a) Kinama: ..." gibi tanimli bentler varsa ve fikra birden fazla parcaya bolunduyse,
      bentlerin adlarini sirayla veren bir ozet parca eklenir (metin belgedeki ifadelerin aynisi).
    """
    # Yonetmelik satir basinda "MADDE n" ile baslar; metin icinde "(Ek Madde 1) uyarinca" gecen duyuru degil.
    if not _ARTICLE_START.search(text):
        return paragraph_chunks(text, meta)
    chunks = []
    for section in _article_sections(text):
        section = section.strip()
        if len(section) < MIN_CHUNK:
            continue
        match = _ARTICLE_NO.search(section)
        article_no = match.group(1) if match else ""
        first_line = section.split("\n", 1)[0].strip()
        article_title = first_line if match and not _ARTICLE_NO.match(first_line) and _is_heading_line(first_line) else ""
        article_label = " – ".join(part for part in [f"Madde {article_no}" if article_no else "", article_title] if part)
        headings = _paragraph_headings(section)
        squashed = _squash(section)
        subs = split_sentences(section, MAX_CHUNK)
        cursor = 0
        sub_paragraphs = []
        for sub in subs:
            start = squashed.find(_squash(sub)[:60], cursor)
            if start >= 0:
                cursor = start
            active = [h for h in headings if h[0] <= max(start, 0)]
            paragraph = active[-1] if active else None
            sub_paragraphs.append(paragraph)
            context = article_label
            if paragraph:
                context = f"{context}, ({paragraph[1]}) {paragraph[2]}" if context else f"({paragraph[1]}) {paragraph[2]}"
            chunk = {
                "content": sub,
                **meta,
                "madde_no": article_no,
                "chunk_tipi": "yonetmelik_maddesi",
                "baglam": context,
            }
            if not should_skip_chunk(sub, meta):
                chunks.append(chunk)
        for index, (position, number, title) in enumerate(headings):
            end = headings[index + 1][0] if index + 1 < len(headings) else len(squashed)
            parts = sum(1 for p in sub_paragraphs if p and p[0] == position)
            items = [m for m in _ITEM_HEAD.finditer(section) if position <= squashed.find(_squash(m.group(0))) < end]
            if parts < 2 or len(items) < 3:
                continue
            lines = [f"({number}) {title}"] + [f"{m.group(1)}) {m.group(2).strip()}" for m in items]
            chunks.append(
                {
                    "content": "\n".join(lines),
                    **meta,
                    "madde_no": article_no,
                    "chunk_tipi": "madde_ozeti",
                    "baglam": f"{article_label}, ({number}) {title}" if article_label else f"({number}) {title}",
                }
            )
    return chunks or paragraph_chunks(text, meta)


def question_answer_chunks(text: str, meta: Dict) -> List[Dict]:
    """"Soru: ... / Cevap: ..." derlemesi (data/supplemental_sources.json): soru cevabindan hic ayrilmaz.

    Uzunluga gore bolununce "Soru: ... staj yapabilir miyim? Cevap: Yalniz 8." bir parcada, kosulun geri kalani
    otekinde duruyordu. Burada bolme yalniz iki sorunun arasindan yapilir."""
    chunks, buffer = [], ""
    for pair in re.split(r"(?m)^(?=Soru: )", text):
        pair = pair.strip()
        if buffer and len(buffer) + len(pair) > MAX_CHUNK:
            chunks.append(buffer)
            buffer = ""
        buffer = f"{buffer}\n{pair}".strip()
    return [{"content": content, **meta, "chunk_tipi": "soru_cevap"} for content in [*chunks, buffer] if content]


def paragraph_chunks(text: str, meta: Dict, skip=None, sections: bool = True) -> List[Dict]:
    # Buyuk harfli bolum basliklari varsa her bolum ayri parcalanir (takvimde, skip verilince, bolme yok).
    if sections and skip is None:
        parts = heading_sections(text)
        if parts:
            return section_chunks(parts, meta, lambda body, m: paragraph_chunks(body, m, sections=False))
    skip = skip or should_skip_chunk
    chunks = []
    buffer = ""
    for paragraph in re.split(r"\n{2,}", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) > MAX_CHUNK:
            for sub in split_sentences(paragraph, MAX_CHUNK) or hard_split(paragraph, MAX_CHUNK):
                if not skip(sub, meta):
                    chunks.append({"content": sub, **meta, "chunk_tipi": "paragraf"})
            continue
        if buffer and len(buffer) + len(paragraph) > MAX_CHUNK:
            if len(buffer) >= MIN_CHUNK and not skip(buffer, meta):
                chunks.append({"content": buffer, **meta, "chunk_tipi": "paragraf"})
            buffer = paragraph
        else:
            buffer = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
    if len(buffer) >= MIN_CHUNK and not skip(buffer, meta):
        if len(buffer) > MAX_CHUNK:
            for sub in split_sentences(buffer, MAX_CHUNK) or hard_split(buffer, MAX_CHUNK):
                if not skip(sub, meta):
                    chunks.append({"content": sub, **meta, "chunk_tipi": "paragraf"})
        else:
            chunks.append({"content": buffer, **meta, "chunk_tipi": "paragraf"})
    return chunks


# Buyuk harfle yazilmis bolum basligi ("KURUMİÇİ YATAY GEÇİŞ BAŞVURULARI"): 1-3 satir, kucuk harf yok,
# altinda kucuk harfli metin. Daha uzun buyuk harfli satir dizileri tablo basligidir, bolum sayilmaz.
SECTION_HEADING_MAX_LINES = 3
SECTION_HEADING_MAX_LENGTH = 90
# Bolum metni bundan uzunsa ya da kelimelerinin dortte birinden fazlasi sayiysa baslik bolum basligi
# sayilmaz (tablo hucresi ya da kurum adi olabilir): baslik o kadar parcanin hepsine eklenmesin.
SECTION_MAX_LENGTH = MAX_CHUNK * 3
SECTION_MAX_NUMERIC = 0.25
SECTION_MIN_AVERAGE = MAX_CHUNK // 2
SECTION_MAX_COUNT = 8


def _is_caps_heading_line(line: str) -> bool:
    line = line.strip()
    letters = [ch for ch in line if ch.isalpha()]
    return (
        3 <= len(line) <= SECTION_HEADING_MAX_LENGTH
        and len(letters) >= 3
        and not any(ch.islower() for ch in letters)
        and not re.search(r"[.:;,]$", line)
        and not re.match(r"^(?:\d|[-•*]|\()", line)
        and not re.search(r"@|https?://|www\.|…|\.{3}", line, re.IGNORECASE)
        # En az iki gercek kelime: "NOT", "EKLER", ders kodu ("MTH101"), form kodu ("EF – KL - 001") baslik degil.
        and len(re.findall(r"(?<![\w.])[^\W\d_]{3,}(?![\w.])", line)) >= 2
    )


def heading_sections(text: str) -> List[Tuple[str, str]]:
    """Madde yapisi olmayan metni buyuk harfli bolum basliklarina gore boler: [(baslik, metin), ...].

    Ayni duyuruda birkac tur anlatiliyor (kurumlar arasi, kurum ici, Ek Madde 1 yatay gecis); duz bolmede
    bir turun "Gerekli Belgeler" listesi digerinin parcasina karisiyordu. En az iki baslik yoksa bos doner.
    Basliktan onceki metin basliksiz ilk bolumdur; MIN_CHUNK'tan kisa bolum sonrakine katilir."""
    lines = text.split("\n")
    starts = []  # (satir no, baslik satiri sayisi)
    i = 0
    while i < len(lines):
        run = 0
        while i + run < len(lines) and _is_caps_heading_line(lines[i + run]):
            run += 1
        if run:
            following = next((line for line in lines[i + run:] if line.strip()), "")
            if run <= SECTION_HEADING_MAX_LINES and any(ch.islower() for ch in following):
                starts.append((i, run))
            i += run
        else:
            i += 1
    # Ayni baslik birden cok kez geciyorsa tablo ya da sayfa basligidir ("KURUM İÇİ YATAY GEÇİŞ" sutunu).
    def heading_at(line_no: int, run: int) -> str:
        return " ".join(line.strip() for line in lines[line_no : line_no + run])

    counts = Counter(heading_at(line_no, run) for line_no, run in starts)
    starts = [(line_no, run) for line_no, run in starts if counts[heading_at(line_no, run)] == 1]
    if len(starts) < 2:
        return []
    sections = []
    head = "\n".join(lines[: starts[0][0]]).strip()
    if head:
        sections.append(("", head))
    for index, (line_no, run) in enumerate(starts):
        end = starts[index + 1][0] if index + 1 < len(starts) else len(lines)
        heading = heading_at(line_no, run)
        body = "\n".join(lines[line_no:end]).strip()
        tokens = body.split()
        numeric = sum(bool(re.search(r"\d", token)) for token in tokens) / max(1, len(tokens))
        # Uzun ya da sayi agirlikli bolum (ucret tablosunda fakulte adi) bolum sayilmaz.
        is_section = len(body) <= SECTION_MAX_LENGTH and numeric <= SECTION_MAX_NUMERIC
        sections.append((heading if is_section else "", body))
    merged: List[Tuple[str, str]] = []
    carry = ""
    for heading, body in sections:
        body = f"{carry}\n{body}".strip() if carry else body
        carry = ""
        if len(body) < MIN_CHUNK:
            carry = body
            continue
        merged.append((heading, body))
    if carry:
        if merged:
            merged[-1] = (merged[-1][0], f"{merged[-1][1]}\n{carry}")
        else:
            merged.append(("", carry))
    headed = [body for heading, body in merged if heading]
    # Kisa bolumlu metin (form, ders kurulu listesi) eskisi gibi kalir: her kisa bolum ayri
    # parca olunca parca sayisi ikiye katlaniyordu. Bolumler ortalama yarim parcadan uzun olmali.
    # Onlarca baslikli kitapcik ya da rapor da eskisi gibi kalir; kural birkac turu anlatan duyurular icin.
    if not 2 <= len(headed) <= SECTION_MAX_COUNT or sum(map(len, headed)) / len(headed) < SECTION_MIN_AVERAGE:
        return []
    return merged


def section_chunks(sections: List[Tuple[str, str]], meta: Dict, chunker) -> List[Dict]:
    """Her bolum kendi parcalarina bolunur; bolumun her parcasi basligiyla baslar ve "baglam"i basliktir."""
    chunks = []
    for heading, body in sections:
        for chunk in chunker(body, meta):
            if heading:
                chunk["baglam"] = heading
                if heading not in chunk["content"][: len(heading) + 40]:
                    chunk["content"] = f"{heading}\n{chunk['content']}"
            chunks.append(chunk)
    return chunks


def announcement_chunks(text: str, meta: Dict, sections: bool = True) -> List[Dict]:
    if sections:
        parts = heading_sections(text)
        if parts:
            return section_chunks(parts, meta, lambda body, m: announcement_chunks(body, m, sections=False))
    chunks = []
    for paragraph in split_sentences(text, MAX_CHUNK):
        if not should_skip_chunk(paragraph, meta):
            chunks.append({"content": paragraph, **meta, "chunk_tipi": "duyuru"})
    return chunks


def _block_key(block: str) -> str:
    return " ".join(block.split()).lower()


def _title_from_slug(url: str, blocks: List[str]) -> str:
    """Sayfanin basligini, menude de gecen kisa bloklar arasindan URL'deki kelimelere en cok
    benzeyenle bulur. Sitede sayfa basligi menudeki ogeyle ayni oldugu icin menu silinince
    baslik da gider; bu fonksiyon onu Turkce harfleriyle geri kazanir.
    Ornek: .../sletmede-mesleki-egitim-staj-ve-uygulamali-ders-hakkinda-bilgilendirme ->
    "Isletmede Mesleki Egitim, Staj ve Uygulamali Ders Hakkinda Bilgilendirme" (Turkce harflerle).
    """
    slug_tokens = [t for phrase in slug_candidates(url) for t in normalize_text(phrase).split() if len(t) > 2]
    if len(slug_tokens) < 2:
        return ""
    best, best_score = "", 0.0
    for block in blocks:
        text = " ".join(block.split())
        if not text or len(text) > MAX_TITLE_LENGTH:
            continue
        block_tokens = normalize_text(text).split()
        matched = sum(any(st in bt for bt in block_tokens) for st in slug_tokens)
        # Hem URL'nin kelimeleri blokta olmali hem de blok fazladan kelime tasimamali.
        score = matched / len(slug_tokens) * min(1.0, matched / max(1, len(block_tokens)) * 1.5)
        if score > best_score:
            best, best_score = text, score
    return best if best_score >= 0.6 else ""


def strip_site_boilerplate(records: List[Dict], min_pages: int = BOILERPLATE_MIN_PAGES) -> Tuple[List[Dict], int]:
    """HTML sayfalarindaki site menulerini ve yan panelleri siler.

    Crawler sayfayi bloklar halinde kaydeder (bos satirla ayrilmis). Ayni sitenin (host)
    sayfalarinin en az yarisinda (ve en az `min_pages` sayfada) birebir tekrar eden blok, sayfanin
    kendi icerigi degil menu ya da yan paneldir. Ornek: ogrenciisleri sitesinde 15 sayfada ayni
    "E-Posta Sorgulama ... Harc Ucretleri" menu satiri. Bu bloklar aramayi yaniltir (her sayfa her
    menu kelimesiyle eslesir) ve yanlis baslik cikarilmasina yol acar. Yalniz birkac sayfada tekrar
    eden gercek icerik (or. ayni sinav kurallari) "yarisi" sarti sayesinde korunur.
    Menuyle birlikte giden sayfa basligi, URL'ye en cok benzeyen menu ogesinden geri alinir
    ("baslik" alani, kayitta yoksa). PDF/DOCX belgelerine dokunulmaz.
    Donus: (temizlenmis kayitlar, silinen karakter sayisi).
    """
    counts: Counter = Counter()
    host_pages: Counter = Counter()
    for record in records:
        if record.get("icerik_tipi", "html") != "html":
            continue
        host = urlparse(record.get("url", "")).netloc.lower()
        host_pages[host] += 1
        keys = {_block_key(block) for block in record.get("icerik", "").split("\n\n") if block.strip()}
        for key in keys:
            counts[(host, key)] += 1

    cleaned: List[Dict] = []
    removed = 0
    for record in records:
        if record.get("icerik_tipi", "html") != "html":
            cleaned.append(record)
            continue
        host = urlparse(record.get("url", "")).netloc.lower()
        limit = max(min_pages, -(-host_pages[host] // 2))  # en az min_pages, en az sayfalarin yarisi
        kept, dropped, seen = [], [], set()
        for block in record.get("icerik", "").split("\n\n"):
            if not block.strip():
                continue
            key = _block_key(block)
            if key in seen:  # ayni sayfada ikinci kez gelen blok (sablon tekrari)
                removed += len(block)
                continue
            seen.add(key)
            if counts[(host, key)] >= limit:
                removed += len(block)
                dropped.append(block)
                continue
            kept.append(block)
        updated = {**record, "icerik": "\n\n".join(kept)}
        if dropped and not record.get("baslik"):
            title = _title_from_slug(record.get("url", ""), dropped)
            if title:
                updated["baslik"] = title
        cleaned.append(updated)
    return cleaned, removed


def table_chunks(tables, meta: Dict) -> List[Dict]:
    """PDF tablolarinin satirlari (pipeline/pdf_tables.py): her satir sutun adlariyla tek satir.

    Satirlar parca sinirinda bolunmez; bir parca birkac satir tasir. "Sütunlar:" satiri (uzun baslik ve
    dipnotlariyla) ayri bir parca olur: metin kaybolmaz, satirlar kisa kalir.
    """
    chunks = []
    for title, lines in tables:
        context = title or meta.get("source_title", "")
        buffer: List[str] = []
        for line in lines:
            if line.startswith("Sütunlar:"):
                chunks.append({"content": line, **meta, "chunk_tipi": "tablo", "baglam": context})
                continue
            if buffer and sum(len(item) + 1 for item in buffer) + len(line) > MAX_CHUNK:
                chunks.append({"content": "\n".join(buffer), **meta, "chunk_tipi": "tablo", "baglam": context})
                buffer = []
            buffer.append(line)
        if buffer:
            chunks.append({"content": "\n".join(buffer), **meta, "chunk_tipi": "tablo", "baglam": context})
    return chunks


def process_entry(entry: Dict) -> List[Dict]:
    raw_full = trim_course_catalog(entry.get("icerik", "").strip())
    # Tablolari satir satir okunmus PDF (crawler, pipeline/pdf_tables.py): tablo bloklari ayri parcalanir,
    # gerisi eskisi gibi. Eski kayitlarda blok yoktur, davranis degismez.
    raw, tables = split_tables(raw_full) if TABLE_START in raw_full else (raw_full, [])
    raw = raw.strip()
    url = entry.get("url", "")
    content_type = entry.get("icerik_tipi", "html")
    fetched_at = entry.get("cekim_tarihi", "")
    raw_category = entry.get("kategori", "genel")

    if any(fragment in url.lower() for fragment in SKIP_URL_FRAGMENTS):
        return []

    if tables and (not raw or len(raw) < MIN_CHUNK):
        raw = " ".join(title for title, _ in tables if title) or raw  # yalniz tablodan olusan belge
    if not tables and (not raw or len(raw) < MIN_CHUNK):
        return []
    if looks_binary(raw):
        return []  # ikili dosyanin baytlari (eski .doc/.xls, zip) ya da bozuk PDF metni

    cleaned = page_text(clean_text(raw), url, content_type)
    if not tables and (not cleaned or len(cleaned) < MIN_CHUNK):
        return []
    # Baslik ve kategori ozgun metinden bulunur; takvimde yalniz parcalarin metni satir satir
    # yeniden kurulur (calendar_rows). Yoksa baslik bir takvim satiri olup eski takvim filtresini atlatiyordu.
    calendar = looks_like_academic_calendar(raw)
    body = page_text(clean_text(calendar_rows(raw)), url, content_type) if calendar else cleaned

    # Crawler sayfa basligini (h1/title) ya da belgeye giden baglantinin metnini kaydettiyse o
    # kullanilir; yoksa baslik icerikten cikarilir.
    crawled_title = " ".join(str(entry.get("baslik", "")).split())
    usable_crawled = (
        crawled_title
        and normalize_text(crawled_title) not in GENERIC_SOURCE_TITLES
        and normalize_text(crawled_title) != "duzce universitesi"
        and len(crawled_title) <= MAX_TITLE_LENGTH
    )
    if usable_crawled and len(crawled_title.split()) >= 3:  # "Yonerge", "Duyuru" gibi tek kelimeler bilgi vermez
        source_title = crawled_title
    else:
        # Ust yazida "Konu" satiri, yoksa antet ve e-imza satirlari atlanarak metnin basi.
        source_title = subject_line(cleaned) or extract_title(strip_letterhead(cleaned), url, raw_category, content_type)
        fallback_titles = {normalize_text(t) for t in slug_candidates(url)} | {normalize_text(raw_category.replace("_", " "))}
        if usable_crawled and len(crawled_title.split()) == 2 and (
            is_letterhead_line(source_title) or normalize_text(source_title) in fallback_titles
        ):
            source_title = crawled_title  # "Mezuniyet Islemleri" gibi iki kelimelik baglanti metni
        elif (
            usable_crawled
            and content_type == "html"
            and len(first_text_line(cleaned)) > MAX_TITLE_LENGTH
            and _alnum(source_title) in {_alnum(line) for line in cleaned.splitlines()}
        ):
            # Sayfanin kendi basligi yok (metin uzun bir paragrafla basliyor): icerikten cikan baslik
            # sayfanin ortasindaki rastgele bir satir oluyordu ("Formlar" sayfasi "Form 30 - Kardeş İndirimi
            # Formu ..." adini aliyordu). Sayfanin kendi adi (h1/title) daha dogru.
            source_title = crawled_title
    source_title = source_title.rstrip(" ;:,")  # "... Hakkında Bilgilendirme;" gibi satir sonu isaretleri
    category = category_from_content(url, raw_category, source_title, cleaned)

    meta = {
        "source_url": url,
        "kategori": category,
        "source_title": source_title,
        "icerik_tipi": content_type,
        "cekim_tarihi": fetched_at,
    }

    rows = table_chunks(tables, meta)
    if len(cleaned) < MIN_CHUNK:
        return rows
    if calendar:
        return paragraph_chunks(body, meta, skip=skip_calendar_chunk) + rows  # "Ek Madde 1" madde sayilmaz; takvim gurultu sayilmaz
    if len(re.findall(r"(?m)^Soru: ", cleaned)) >= 3:
        return question_answer_chunks(cleaned, meta) + rows
    if re.search(r"(?:MADDE|Madde)\s+\d+", cleaned):
        return regulation_chunks(cleaned, meta) + rows
    if category == "duyuru" and len(cleaned) < MAX_CHUNK * 2:
        return announcement_chunks(cleaned, meta) + rows
    return paragraph_chunks(cleaned, meta) + rows


CALENDAR_TITLE = re.compile(r"\b(20\d\d)\s*-\s*20\d\d\b.*\bakademik takvim")


def calendar_start_year(title: str) -> Optional[int]:
    """'2024-2025 Egitim-Ogretim Yili Akademik Takvimi' -> 2024; takvim degilse None."""
    match = CALENDAR_TITLE.search(normalize_text(title or ""))
    return int(match.group(1)) if match else None


def calendar_year_of(title: str, raw: str) -> Optional[int]:
    """Takvimin baslangic yili: basliktan, baslikta yoksa (baslik bir tablo satirindan alinmissa)
    metindeki en erken tarihin yilindan. Takvim degilse None.

    Ornek: 2023-2024 takviminin basligi "Kurumlararasi ve Kurumici Yatay Gecis Basvurulari" olarak
    okunmustu ve eski takvim filtresini atlatip 2023 tarihlerini veriye sokuyordu.
    """
    year = calendar_start_year(title)
    if year is not None or not looks_like_academic_calendar(raw or ""):
        return year
    years = [int(line.strip().rsplit(".", 1)[1]) for line in raw.splitlines() if _DATE_LINE.match(line)]
    return min(years) if years else None


def load_calendar_min_year(path: str = RULES_FILE) -> int:
    """source_rules.json'daki 'calendar_min_start_year'; yoksa 0 (hepsi alinir)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(json.load(f).get("calendar_min_start_year", 0))
    except (FileNotFoundError, json.JSONDecodeError, ValueError):
        return 0


def load_title_exclusions(path: str = RULES_FILE) -> List[str]:
    """source_rules.json'daki 'exclude_title_contains' listesi (normalize edilmis ifadeler)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return [normalize_text(item) for item in json.load(f).get("exclude_title_contains", []) if item]
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def normalize_rule_url(url: str) -> str:
    """Kural karsilastirmasi icin adres: sondaki / ve #bolum atilir, kucuk harf (crawler ile ayni)."""
    return (url or "").split("#", 1)[0].rstrip("/").lower()


def load_url_exclusions(path: str = RULES_FILE) -> set:
    """source_rules.json'daki 'exclude_exact_urls'. Crawler bu adresleri cekmez; parcalayici da
    veride kalmis eski kayitlarini almaz (or. yenisi yayimlanmis bir yonergenin eski surumu)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return {normalize_rule_url(item) for item in json.load(f).get("exclude_exact_urls", []) if item}
    except (FileNotFoundError, json.JSONDecodeError):
        return set()


def is_excluded_url(url: str, exclusions: set) -> bool:
    return normalize_rule_url(url) in exclusions


def is_out_of_scope(title: str, exclusions: List[str]) -> bool:
    """Ogrenci sorulariyla ilgisi olmayan belge mi (personel, hastane, idari isleyis)?"""
    normalized = normalize_text(title)
    return any(item in normalized for item in exclusions)


def dedupe_chunks(chunks: List[Dict]) -> List[Dict]:
    seen = set()
    cleaned = []
    for chunk in chunks:
        normalized_source = chunk.get("source_url", "").strip().rstrip("/").lower()
        normalized_content = " ".join(chunk["content"].split())
        fingerprint = hashlib.md5(f"{normalized_source}\n{normalized_content}".encode("utf-8")).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        chunk["chunk_id"] = fingerprint
        chunk["source_hash"] = hashlib.md5(normalized_source.encode("utf-8")).hexdigest()
        cleaned.append(chunk)
    return cleaned


if __name__ == "__main__":
    print("=" * 55)
    print("AKILLI CHUNK'LAMA")
    print("=" * 55)

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        records = json.load(f)
    print(f"{len(records)} kayit yuklendi")
    records, boilerplate_chars = strip_site_boilerplate(records)
    print(f"Site menusu/yan panel: {boilerplate_chars} karakter silindi")

    all_chunks: List[Dict] = []
    category_counter: Dict[str, int] = {}
    exclusions = load_title_exclusions()
    url_exclusions = load_url_exclusions()
    calendar_min_year = load_calendar_min_year()
    out_of_scope: Counter = Counter()
    excluded_urls: Counter = Counter()
    old_calendars: Counter = Counter()
    for record in records:
        if is_excluded_url(record.get("url", ""), url_exclusions):
            excluded_urls[record.get("baslik") or record.get("url", "")] += 1
            continue
        produced = process_entry(record)
        if produced and is_out_of_scope(produced[0]["source_title"], exclusions):
            out_of_scope[produced[0]["source_title"]] += len(produced)
            continue
        year = calendar_year_of(produced[0]["source_title"], record.get("icerik", "")) if produced else None
        if year is not None and year < calendar_min_year:
            old_calendars[produced[0]["source_title"]] += len(produced)
            continue
        all_chunks.extend(produced)
        for chunk in produced:
            category_counter[chunk["kategori"]] = category_counter.get(chunk["kategori"], 0) + 1

    if out_of_scope:
        print(f"Kapsam disi (source_rules.json exclude_title_contains): {len(out_of_scope)} belge, "
              f"{sum(out_of_scope.values())} parca alinmadi")
    if excluded_urls:
        print(f"Adresi haric tutulan (source_rules.json exclude_exact_urls): {sum(excluded_urls.values())} kayit alinmadi")
    if old_calendars:
        print(f"Eski akademik takvim ({calendar_min_year} oncesi): {len(old_calendars)} takvim, "
              f"{sum(old_calendars.values())} parca alinmadi")
    before = len(all_chunks)
    all_chunks = dedupe_chunks(all_chunks)
    print(f"{before - len(all_chunks)} tekrar kaldirildi")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"{len(all_chunks)} chunk -> {OUTPUT_FILE}")
    print("\nKategori dagilimi:")
    for key, value in sorted(category_counter.items(), key=lambda item: -item[1]):
        print(f"   {key:<25} {value}")
