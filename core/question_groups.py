"""Benzer cevapsiz sorulari gruplar: ayni eksigi soran sorular panelde tek is olarak gorunsun.

Basit kelime benzerligi yeter, dil modeli cagrilmaz (kota Gemini cevaplarina kalir). Kelimeler ilk
bes harfiyle karsilastirilir; Turkce ekler sonda oldugu icin "staji", "stajin", "stajlar" yakinlasir.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Sequence

from core.privacy import has_personal_data
from core.text import normalize_text

STEM_CHARS = 5
# Ortak kelimelerin butun kelimelere orani (Jaccard). 0.5: kelimelerin en az yarisi ortak olmali.
MIN_SIMILARITY = 0.5

# Hemen her soruda gectigi icin benzerlik gostermeyen kelimeler (normalize_text bicimiyle).
_STOPWORDS = frozenset(
    "acaba ama bana ben benim bir biz bu bunu cok da daha de diye en gibi hangi hakkinda icin ile ise istiyorum "
    "kac kadar ki kim lazim mi midir misin misiniz mu mudur nasil ne neden nedir nelerdir nerede nereden nereye "
    "olan olarak olur oluyor once peki sey sonra su ve veya var varmi ya yok zaman "
    "a an and are can do does for how i in is it many much my of on or the there to what when where which who "
    "aday telefon numara posta".split()
)


def _stems(text: str) -> frozenset[str]:
    words = normalize_text(text).split()
    # Ders kodu ve yil kisaltilmaz: "bm39901" ile "bm39902" ayri derslerdir.
    stems = (word if any(ch.isdigit() for ch in word) else word[:STEM_CHARS] for word in words if word not in _STOPWORDS)
    return frozenset(stems) or frozenset(words)


def _similarity(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def group_similar(records: Iterable[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Kayitlari 'query' alanina gore gruplar; en kalabalik grup, esitlikte en yeni soru once.

    Eskiden yeniye gidilir ve her soru, grubun ILK sorusuyla karsilastirilir. Boylece yeni gelen soru
    var olan gruplari bozmaz ve A~B, B~C zinciriyle ilgisiz sorular ayni gruba suruklenmez.
    """
    groups: list[tuple[frozenset[str], list[dict[str, Any]]]] = []
    for record in sorted(records, key=lambda item: (item["created_at"], item["id"])):
        stems = _stems(record["query"])
        score, best = max(((_similarity(stems, leader), i) for i, (leader, _) in enumerate(groups)), default=(0.0, -1))
        if score >= MIN_SIMILARITY:
            groups[best][1].append(record)
        else:
            groups.append((stems, [record]))
    members = [list(reversed(group)) for _, group in groups]  # grup icinde yeniden eskiye
    members.sort(key=lambda group: (len(group), group[0]["created_at"]), reverse=True)
    return members


def summarize(group: Sequence[dict[str, Any]], shown: int = 10) -> dict[str, Any]:
    """Panelin bir grup icin gosterdigi ozet. group yeniden eskiye siralidir; her kayitta 'kind' vardir."""
    queries = [item["query"] for item in group]
    # Baslik test adayina da ilk metin olur; maske etiketi olmayan bir yazim varsa o secilir.
    clean = [query for query in queries if not has_personal_data(query)]
    return {
        # En sik yazilan bicim; esitlikte en yenisi.
        "query": Counter(clean or queries).most_common(1)[0][0],
        "count": len(group),
        "last_at": group[0]["created_at"],
        # Neden kayitlarda durur; gruba yeni soru katilsa da en son secilen neden gorunur.
        "reason": next((item["reason"] for item in group if item["reason"]), ""),
        "question_ids": [item["id"] for item in group if item["kind"] == "question"],
        "feedback_ids": [item["id"] for item in group if item["kind"] == "feedback"],
        "records": list(group[:shown]),
    }
