"""Bolumun kendisini soran sorularda bolumun tanitim sayfasini aramanin disinda birakmamak.

"Bölümde kaç laboratuvar var?" gibi bir soruda "bölüm" ve "ders" kelimeleri yonetmeliklerin her maddesinde gectigi icin
cevabi tasiyan "Bölüm Hakkında" sayfasi ilk 20'ye girmiyordu (31 Ara). Sayfa yalniz sorunun butun konu kelimelerini
tasiyorsa ve listede yoksa eklenir; siradaki belgelerin hicbiri elenmez.
"""
import re
from typing import Dict, List, Optional

from core.text import normalize_text

_ABOUT_TITLE = re.compile(
    r"bolum hakkinda|bolum tanitimi|bolum genel bilgi|bolum tarihcesi|lisans programi genel bilgi|bolum(?:u)? sayfasi$"
)
_OWN_DEPARTMENT = re.compile(r"\b(?:bolum(?:de|un|u|umuz\w*|unuz\w*)?|bizim bolum\w*)\b")
# Konu tasimayan soru ve baglac kelimeleri (arama zaten "kac", "hangi" gibi soru kelimelerini atar).
_PLAIN = re.compile(
    r"\b(?:bolum\w*|bizim|bizde|bu|var|yok|mi|mu|midir|kac|tane|ne|neler|nedir|nelerdir|hangi|hangileri|kim|kimdir|zaman|nerede"
    r"|ve|ile|icin|bir|olan|olarak|acaba|peki|bulun\w*|muhendislig\w*)\b"
)
POSITION = 2


def department_page_index(query: str, scope_label: str, chunks: List[Dict], partial: bool = False) -> Optional[int]:
    """Sorunun butun konu kelimelerini tasiyan bolum tanitim parcasi; yoksa None.

    partial: konu kelimelerinden en cogunu tasiyan parca ("ne zaman öğrenci almaya başladı?" sorusunda
    sayfa "ilk öğrencilerini almıştır" der). Boyle bir parca one alinmaz, yalniz kanitta yer bulur (core/bolum_yeri.py).
    """
    from core.retrieval import search_tokens

    text = normalize_text(query)
    if not scope_label or not _OWN_DEPARTMENT.search(text):
        return None
    label = normalize_text(scope_label)
    subject = set(search_tokens(_PLAIN.sub(" ", re.sub(rf"\b{re.escape(label)}\b", " ", text))))
    if not subject:
        return None
    best, best_count = None, 0
    for index, chunk in enumerate(chunks):
        title = chunk.get("source_title") or ""
        if not title.startswith(f"{scope_label} - ") or not _ABOUT_TITLE.search(normalize_text(title)):
            continue
        words = set(search_tokens(chunk.get("content", "")))
        count = sum(any(_same_word(word, other) for other in words) for word in subject)
        if count == len(subject):
            return index
        if partial and count > best_count:
            best, best_count = index, count
    return best


def _same_word(a: str, b: str) -> bool:
    """Ek farki sayilmaz: "dallari" ile "dal", "laboratuvarlar" ile "laboratuvari" (kisa olan en az uc harf)."""
    short, long = sorted((a, b), key=len)
    return a == b or (len(short) >= 3 and not short.isdigit() and long.startswith(short))


def add_department_page(ranked: List[int], index: Optional[int], k: int) -> List[int]:
    if index is None or index in ranked[:k]:
        return ranked
    rest = [i for i in ranked if i != index]
    return rest[:POSITION] + [index] + rest[POSITION:]
