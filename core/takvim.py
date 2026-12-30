"""Tarih soran sorularda guncel akademik takvimin ilgili satirlarini aday listesine almak.

"Ders kaydı ne zaman başlar?" ve "Harç ne zaman yatırılır?" sorularinda cevap 2026-2027 akademik takviminin
"Güz/Bahar Yarıyılı Ders Kayıtları" satirinda duruyor, ama 28 Aralik olcumunde (kosu 21) bu satirlar kanita
hic girmedi: arama yonetmeligin "akademik takvimde belirtilen sure icinde" diyen maddesini getirdi, bot da
"belgelerde tarih yok" dedi. Takvim satirlari her satirda ayni yariyil basligini tekrar ettigi icin vektor
aramasinda geride kaliyor. Bu modul yalniz tarih soran sorularda, en yeni takvimin soruyla en iyi eslesen
satirlarini ilk siralara alir; baska bir belgeyi elemez, yalniz yerini kaydirir.
"""
import re
from typing import Dict, List

from core.text import normalize_text

# Tarih soran soru kaliplari (normalize_text sonrasi; kelime basi). Test sorularina bakilarak secilmedi.
DATE_MARKERS = (
    "ne zaman", "hangi tarih", "hangi gun", "tarihi", "tarihler", "tarih ne", "son gun", "son tarih", "kacinda", "ne vakit",
    "baslar", "basliyor", "bitiyor", "biter", "sona erer", "when", "deadline", "what date", "start date",
)
# Takvimde soru kelimesi gibi her satirda gecen ya da tarih sorma kelimeleri: satir secerken sayilmaz.
_DATE_WORDS = {"ne", "zaman", "hangi", "tarih", "tarihi", "tarihleri", "son", "gun", "gunu", "kacinda", "vakit",
               "baslar", "basliyor", "baslama", "bitiyor", "biter", "sona", "erer", "mi", "mu", "when", "date",
               "deadline", "what", "is", "the", "does", "start", "end",
               # Takvim satirinda gecmeyen genel fiiller: satir secimini yaniltmasin.
               "yapilir", "yapilacak", "yatirilir", "yatirilacak", "yatirmam", "alinir", "verilir", "olur", "olacak",
               "edilir", "gerekir", "lazim", "ben", "benim", "acaba", "icin"}
# Ogrencinin kelimesi takvimde baska adla geciyor: harc/katki payi ders kaydi ve kayit yenileme suresinde
# yatirilir (Lisans Yonetmeligi Madde 7, Harç Ücretleri duyurusu).
CALENDAR_SYNONYMS = {
    "harc": "ders kayitlari kayit yenileme",
    "katki payi": "ders kayitlari kayit yenileme",
    "ogrenim ucret": "ders kayitlari kayit yenileme",
    "kayit yenile": "ders kayitlari",
    "kaydi": "kayitlari",
    "kaydini": "kayitlari",
}
_CALENDAR_TITLE = re.compile(r"(\d{4})\s*-\s*(\d{4})\s+eğitim-öğretim yılı akademik takvimi", re.IGNORECASE)
# Kac takvim satiri one alinir ve hangi siradan itibaren yerlestirilir.
CALENDAR_ROWS = 2
CALENDAR_POSITION = 2
ROW_WORDS = 10


def asks_date(query: str) -> bool:
    padded = f" {normalize_text(query)}"
    return any(f" {marker}" in padded for marker in DATE_MARKERS)


def newest_calendar_indexes(chunks: List[Dict]) -> List[int]:
    """Universitenin en yeni akademik takviminin parcalari (fakulteye ozel takvimler, ör. Tıp, haric)."""
    years: Dict[int, List[int]] = {}
    for index, chunk in enumerate(chunks):
        title = " ".join(str(chunk.get("source_title", "")).split())
        match = _CALENDAR_TITLE.search(title)
        if not match or not title.lower().startswith(match.group(0).lower()):
            continue  # "2025-2026 Eğitim-Öğretim Yılı Tıp Fakültesi Akademik Takvimi" gibi basliklar eslesmez
        years.setdefault(int(match.group(1)), []).append(index)
    return years[max(years)] if years else []


def calendar_query(query: str) -> str:
    """Takvim satiri secmek icin sorgu: tarih kelimeleri atilir, takvimdeki adlar eklenir.

    Aramanin genel karsiliklari da eklenir (core/intents.py expand_search_terms): takvimde "final" yok,
    "Dönem Sonu Sınavları" var. 29 Ara olcumunde "Final tarihleri nereden öğrenilir?" sorusunda bu yuzden
    takvim satiri one alinmadi ve bot tarih yerine not sayfasinin adresini verdi.
    """
    from core.intents import expand_search_terms

    normalized = normalize_text(expand_search_terms(query))
    padded = f" {normalized} "
    words = [w for w in normalized.split() if w not in _DATE_WORDS]
    extra = [value for key, value in CALENDAR_SYNONYMS.items() if f" {key}" in padded]
    return " ".join(words + extra)


def promote_calendar_rows(ranked: List[int], chunks: List[Dict], query: str, bm25, k: int,
                          calendar: List[int] = None) -> List[int]:
    """Tarih soran soruda en yeni takvimin soruyla eslesen en iyi satirlarini ilk k'ya alir.

    bm25: rank_bm25 nesnesi (get_scores); yoksa (testlerdeki sahte arama) siralama degismez."""
    if bm25 is None or not asks_date(query):
        return ranked
    calendar = newest_calendar_indexes(chunks) if calendar is None else calendar
    text = calendar_query(query)
    if not calendar or not text.strip():
        return ranked
    from core.retrieval import query_search_tokens, search_tokens

    stems = set(query_search_tokens(text))
    if not stems:
        return ranked
    tie = bm25.get_scores(list(stems))

    def row_match(index: int) -> int:
        # Takvim parcasi bircok satir tasir; satir ~10 kelime. Soru koklerinden en cogunu ayni satirda
        # (10 kelimelik pencerede) bulunduran parca one alinir; uzun parcanin baska satirlari puani sisirmesin.
        tokens = search_tokens(chunks[index].get("content", ""))
        return max((len(stems & set(tokens[i:i + ROW_WORDS])) for i in range(max(1, len(tokens) - ROW_WORDS + 1))),
                   default=0)

    matched = {i: row_match(i) for i in calendar}
    best = sorted((i for i in calendar if matched[i] > 0), key=lambda i: (matched[i], tie[i]), reverse=True)
    if best:
        top_match = matched[best[0]]
        best = [i for i in best if matched[i] == top_match][:CALENDAR_ROWS]
    if not best:
        return ranked
    top = ranked[:k]
    missing = [i for i in best if i not in top]
    if not missing:
        return ranked
    rest = [i for i in ranked if i not in missing]
    position = min(CALENDAR_POSITION, len(rest))
    return rest[:position] + missing + rest[position:]
