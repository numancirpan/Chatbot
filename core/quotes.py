"""Cevabin dayandigi cumleler: modelin alintisi belgeyle karsilastirilir, birebir gecen gosterilir.

Model her cevapta once "alinti" yazar (core/chatbot.py istemi), ama bu metin yalniz kanit var mi diye
okunup atiliyordu. Ogrenciye gosterebilmek icin alintinin gercekten belgede gecmesi gerekir: model bazen
cumleyi kisaltiyor ya da iki cumleyi birlestiriyor. Boyle bir alinti "belgede yazan cumle" diye gosterilmez.

Istem, arama ve cevap metni degismez; burada yalniz modelin zaten yazdigi metin okunur.
"""

from __future__ import annotations

import json
import re
from typing import Dict, Iterable, List, Optional, Tuple

from core.prompts import CITATION_PATTERN
from core.text import normalize_text

MIN_CHARS = 20  # "Evet." gibi parcalar her belgede gecer, dayanak gostermez
MAX_CHARS = 600  # ekranda ve tarayici gecmisinde yer kaplamasin; uzunu kelime sonunda kesilir
MAX_PER_SOURCE = 3

# Modelin duz yazdigi, belgede tipografik duran isaretler. Hepsi tek harfe tek harf: konumlar kaymaz.
_SAME = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'", "“": '"', "”": '"', "„": '"', "–": "-", "—": "-", "‑": "-"})

# Yonetmeligin son maddeleri tek cumledir. Ardindan gelen ek tablolar da veride bu maddenin numarasini tasiyor.
_CLOSING_ARTICLE = re.compile(r"\b(?:yurut|yururl)")


def _squeeze(text: str) -> Tuple[str, List[int]]:
    """Bosluklari teke indirir, isaretleri esitler; her harfin asil metindeki yerini de dondurur."""
    letters: List[str] = []
    positions: List[int] = []
    for position, char in enumerate(text):
        if char.isspace():
            if letters and letters[-1] != " ":
                letters.append(" ")
                positions.append(position)
        else:
            letters.append(char)
            positions.append(position)
    return "".join(letters).translate(_SAME), positions


def _locate(quote: str, text: str) -> Optional[Tuple[int, int]]:
    """Alintinin metindeki yeri (bas, son); birebir gecmiyorsa None."""
    wanted = _squeeze(quote)[0].strip(" \"'.,;:…")
    if len(wanted) < MIN_CHARS:
        return None
    haystack, positions = _squeeze(text)
    start = haystack.find(wanted)
    while start >= 0:
        end = start + len(wanted)
        # Kelimenin ortasindan baslayan ya da ortasinda biten parca sayilmaz ("5 iş günü" / "25 iş günü").
        cut_before = start > 0 and haystack[start - 1].isalnum() and wanted[0].isalnum()
        cut_after = end < len(haystack) and haystack[end].isalnum() and wanted[-1].isalnum()
        if not cut_before and not cut_after:
            if end < len(haystack) and haystack[end] in ".!?":
                end += 1
            return positions[start], positions[end - 1] + 1
        start = haystack.find(wanted, start + 1)
    return None


def find_in_text(quote: str, text: str) -> str:
    """Alinti metinde birebir geciyorsa (bosluk ve tirnak bicimi disinda) metnin KENDI yazimi, yoksa bos.

    Cumlenin yalniz bir kismi alinmissa kesilen yere "…" konur: "girebilir" ile "girebilir, ancak ..." ayni degil.
    """
    span = _locate(quote, text)
    if span is None:
        return ""
    start, end = span
    before, after = text[:start].rstrip(" \t"), text[end:].lstrip(" \t")
    # "7. yarıyıllarda ..." gibi: nokta var ama cumle basi degil, kucuk harfle suruyor.
    whole_start = not before or before[-1] in "\n:;)•" or (before[-1] in ".!?" and not text[start].islower())
    head = "" if whole_start else "… "
    tail = "" if not after or after[0] == "\n" or text[end - 1] in ".!?" or after[0] in ";:" else " …"
    return head + " ".join(text[start:end].split()) + tail


def _shorten(text: str) -> str:
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS].rsplit(" ", 1)[0].rstrip(" ,;:") + " …"


def model_quotes(raw: str) -> List[Tuple[int, str]]:
    """Modelin ciktisindaki alintilar: (kanit numarasi, metin). Numarasiz alinti atlanir."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    items = data.get("alinti") if isinstance(data, dict) else None
    quotes: List[Tuple[int, str]] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, str):
            continue
        start = 0
        # Bir ogede birden cok "cumle [Kaynak n]" olabilir; her cumle kendi numarasiyla alinir.
        for match in CITATION_PATTERN.finditer(item):
            text = item[start : match.start()].strip()
            if text:
                quotes.append((int(match.group(1)), text))
            start = match.end()
    return quotes


def article_number(chunk: Dict) -> str:
    """Parcanin madde numarasi ("5"); madde yoksa ya da numaraya guvenilemiyorsa bos."""
    number = str(chunk.get("madde_no") or "").strip()
    if not number or chunk.get("chunk_tipi") != "yonetmelik_maddesi":
        return ""
    content = normalize_text(chunk.get("content", ""))
    if _CLOSING_ARTICLE.search(normalize_text(chunk.get("baglam", ""))) and not _CLOSING_ARTICLE.search(content):
        return ""  # son maddenin ardindaki ek: numarasi o maddenin, metni degil
    return number


def _article_of(quote: str, chunks: Iterable[Dict]) -> str:
    """Alintinin gectigi parcanin maddesi. Birlesik kanitta (ardisik parcalar) alinti iki parcaya yayilabilir;
    o zaman basinin gectigi parca sayilir."""
    chunks = list(chunks)
    plain = quote.strip("… ")
    for text in (plain, plain[:60].rsplit(" ", 1)[0]):
        for chunk in chunks:
            if _locate(text, chunk.get("content", "")):
                return article_number(chunk)
    return ""


def passages(raw: str, evidence: List[Dict], cited: Iterable[int], parts_of) -> Dict[int, List[Dict[str, Optional[str]]]]:
    """Atif yapilan her kanit icin gosterilecek yerler: {kanit numarasi: [{"madde", "alinti"}, ...]}.

    parts_of(kanit): kaniti olusturan parcalar (birlesik kanitta birden cok).
    Alintisi dogrulanamayan kanitta alinti yazilmaz; butun parcalari ayni maddedense yalniz madde yazilir.
    """
    quotes = model_quotes(raw)
    result: Dict[int, List[Dict[str, Optional[str]]]] = {}
    for number in cited:
        if not 1 <= number <= len(evidence):
            continue
        item = evidence[number - 1]
        parts = parts_of(item) or [item]
        found: List[Dict[str, Optional[str]]] = []
        for index, quote in quotes:
            text = find_in_text(quote, item.get("content", "")) if index == number else ""
            if text and all(text not in known["alinti"] for known in found) and len(found) < MAX_PER_SOURCE:
                found.append({"madde": _article_of(text, parts) or None, "alinti": text})
        if not found:
            articles = {article_number(part) for part in parts}
            only = articles.pop() if len(articles) == 1 else ""
            found = [{"madde": only or None, "alinti": None}]
        result[number] = [{**entry, "alinti": _shorten(entry["alinti"]) if entry["alinti"] else None} for entry in found]
    return result
