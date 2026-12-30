"""Cevaptan sonra ogrencinin yapabilecegi: siradaki sorular ve bulunamayinca basvurulacak birim.

Sorular hazir listeden secilir (data/onerilen_sorular.json), dil modeli cagrilmaz: kota cevaplara kalir ve
cevap istemi, dolayisiyla olcumler degismez. Listede yalniz botun olcumde dogru cevapladigi sorular var;
onerilen soruya "bulunamadi" cevabi gelmesin.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional

from core.intents import TOPIC_HINTS, infer_query_topic
from core.prompts import needs_turkish_search
from core.retrieval import QUERY_STOPWORDS, search_tokens
from core.text import normalize_text, tokenize

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUESTIONS_FILE = os.path.join(ROOT_DIR, "data", "onerilen_sorular.json")
CONTACTS_FILE = os.path.join(ROOT_DIR, "data", "bolum_iletisim.json")

FOLLOW_UPS = 2  # cevabin altinda; telefonda cevabi asagi itmesin
NEARBY = 3  # cevap yokken

# Ortak kelimelerin butun kelimelere orani: bunun ustu ayni sorudur, yeniden onerilmez.
SAME_QUESTION = 0.6
# Konusu taninmayan soruda (Ingilizce, gundelik dil) bir oneriye "yakin" demek icin en az ortak kelime orani.
MIN_OVERLAP = 0.25

# Her konuda gectigi icin yakinlik gostermeyen kelimeler (normalize_text bicimi; ekli halleri de tutsun diye bas harfler).
_FILLER = re.compile(
    r"(?:zaman|basvur|yapi|yapa|yapm|gerek|olur|olmali|alin|alabil|alir|almak|tarih|icin|bir$|var$|yok$|bu$|ve$|ile$|ben|"
    r"can$|i$|a$|an$|is$|are$|do$|my$|me$|to$|in$|for$|on$|at$|get$|need|have$|there$|it$|and$|or$|with$|much$|many$|"
    r"appl|take$|if$|from$|s$|working$)"
)

# Ayni sorunun iki yazilisi yan yana gelmesin diye esit sayilan kelimeler (ilk 4 harfleriyle; "gün" ve "günü" ayri kalir).
_SAME_WORD = {"gunu": "gun", "yukl": "tesl", "comp": "mand", "uplo": "subm"}

# Bir konudan sonra akla gelen konular; ayni konuda yeterli soru yoksa buradan tamamlanir.
RELATED_TOPICS = {
    "ders_kaydi": ("add_drop", "harc_ucret"),
    "add_drop": ("ders_kaydi",),
    "devamsizlik": ("sinavlar",),
    "sinavlar": ("not_sistemi", "devamsizlik"),
    "not_sistemi": ("sinavlar", "mezuniyet"),
    "mezuniyet": ("not_sistemi",),
    "cap_yandal": ("yatay_gecis",),
    "yatay_gecis": ("muafiyet_intibak",),
    "muafiyet_intibak": ("yatay_gecis",),
    "harc_ucret": ("ders_kaydi",),
    "akademik_takvim_duyurular": ("ders_kaydi", "add_drop"),
    "ogrenci_belgesi_transkript": ("mezuniyet",),
}


@lru_cache(maxsize=1)
def _questions() -> List[Dict[str, Any]]:
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as handle:
        items = json.load(handle)["sorular"]
    return [{**item, "kelimeler": {lang: _words(item[lang]) for lang in ("tr", "en")}} for item in items]


@lru_cache(maxsize=1)
def _contacts() -> Dict[str, Any]:
    with open(CONTACTS_FILE, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _words(text: str) -> frozenset:
    """Sorunun konu kelimeleri, aramadaki gibi ilk 4 harfiyle ("stajım" ve "stajı" ayni)."""
    kept = [word for word in tokenize(text) if word not in QUERY_STOPWORDS and not _FILLER.match(word)]
    return frozenset(_SAME_WORD.get(word, word) for word in search_tokens(" ".join(kept)))


def _overlap(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def suggest(
    query: str, program: str = "", language: str = "tr", *, limit: int, topic: str = "", asked: Iterable[str] = ()
) -> List[str]:
    """Soruya en yakin hazir sorular; yakin soru yoksa bos (ilgisiz soru onerilmez).

    topic: sorunun kendisinden konu anlasilmazsa kullanilacak konu (or. cevabin dayandigi belgelerinki).
    asked: bu sohbette sorulmus sorular; yeniden onerilmez.
    """
    items = [item for item in _questions() if item.get("bolum", program) == program]
    words = _words(query)
    # Soru hangi dildeyse o dildeki karsiligiyla karsilastirilir ("transkript" ile "transfer" karismasin).
    written = "en" if needs_turkish_search(query, language) else "tr"
    overlap = {id(item): _overlap(words, item["kelimeler"][written]) for item in items}
    # Konu tahmini "başvuru ne zaman" gibi kaliplara da bakiyor ("Erasmus başvurusu ne zaman?" -> ders kaydi);
    # soruda konunun kendi sozu ya da o konudaki sorularla ortak bir kelime yoksa tahmine guvenilmez.
    # Ingilizce soruda tahmine hic bakilmaz, tahmin Turkce kelimelerle calisiyor.
    own = infer_query_topic(query) if written == "tr" else ""
    named = any(hint in normalize_text(query) for hint in TOPIC_HINTS.get(own, ()))
    if not named and not any(item["konu"] == own and overlap[id(item)] > 0 for item in items):
        best = max(items, key=lambda item: overlap[id(item)])
        own = best["konu"] if overlap[id(best)] >= MIN_OVERLAP else topic
    order = (own, *RELATED_TOPICS.get(own, ()))

    seen = [words, *map(_words, asked)]
    chosen: List[Dict[str, Any]] = []
    candidates = [item for item in items if item["konu"] in order or overlap[id(item)] >= MIN_OVERLAP]
    # Once ayni konu, sonra komsu konular; konu icinde kelimesi en cok tutan, esitlikte bolumun kendi sorusu.
    candidates.sort(
        key=lambda item: (
            order.index(item["konu"]) if item["konu"] in order else len(order),
            -overlap[id(item)],
            "bolum" not in item,
        )
    )
    for item in candidates:
        if len(chosen) == limit:
            break
        own_words = item["kelimeler"].values()
        if any(_overlap(past, mine) >= SAME_QUESTION for past in seen for mine in own_words):
            continue
        chosen.append(item)
        seen += own_words  # "Harç yatırmadan kayıt olur mu?" ile "Harç ödenmezse ders seçilir mi?" yan yana gelmesin
    return [item[language] for item in chosen]


def contact(program: str = "", language: str = "tr") -> Optional[Dict[str, Any]]:
    """Bolumun (yoksa fakultesinin) iletisim bilgisi; bolum secilmediyse Ogrenci Isleri Daire Baskanligi."""
    data = _contacts()
    unit = data["birimler"].get(program) or data["varsayilan"]
    return {
        "birim": unit[language],
        "telefon": unit.get("telefon"),
        "dahili": unit.get("dahili"),
        "eposta": unit.get("eposta"),
        "kaynak": unit["kaynak"],
        "kontrol": data["kontrol"],
    }
