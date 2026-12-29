"""Butun belge okuma: aramanin buldugu parcalar belgeye gore toplanir, model belgeyi butun okur.

Neden: modele 20 ayri parca giderken cevabin bir kismi (komsu fikradaki istisna, akisin son adimi, ayni
maddenin ikinci yarisi) ya hic gelmiyor ya da baska kaynak numarasiyla, sirasi bozuk geliyordu.

Kurallar:
- Arama degismez. Aramanin sectigi parcalarin HEPSI kanitta kalir; bu modul onlara yalniz metin ekler.
- Belgeler, aramada ilk gorundukleri siradadir. [Kaynak n] artik n. belgedir.
- Ilk MAX_DOCUMENTS belge butun verilir. DOCUMENT_CHARS'tan uzun belgede yalniz isabet alan maddeler
  butun halde ve komsulari verilir; atlanan yer "[...]" ile gosterilir.
- Toplam, TOTAL_CHARS'i gecmez.
- Baska adresteki kopyasiyla birlestirilmis parcalar (alt_urls) belgenin kendi yerine geri konur; yoksa
  "butun belge"nin ortasi bos kalirdi (or. Ders Muafiyeti Esaslari'nin 26 parcasinin 24'u kopyada duruyor).
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence, Set

GAP = "[...]"


def _length(chunks: Sequence[Dict], indexes) -> int:
    return sum(len(chunks[i].get("content", "")) for i in indexes)


def _madde_number(chunk: Dict) -> Optional[int]:
    match = re.match(r"\d+", str(chunk.get("madde_no") or ""))
    return int(match.group()) if match else None


class DocumentIndex:
    """Belge adresi -> o belgenin metin sirasindaki parcalari (kopyada duran parcalar dahil)."""

    def __init__(self, chunks: Sequence[Dict]):
        self.chunks = chunks
        self._own: Dict[str, List[int]] = {}
        self._elsewhere: Dict[str, List[int]] = {}
        for index, chunk in enumerate(chunks):
            self._own.setdefault(chunk.get("source_url", ""), []).append(index)
            for url in chunk.get("alt_urls") or []:
                self._elsewhere.setdefault(url, []).append(index)

    def parts(self, source_url: str) -> List[int]:
        own = self._own.get(source_url, [])
        borrowed = [i for i in self._elsewhere.get(source_url, []) if self.chunks[i].get("source_url", "") != source_url]
        if not borrowed or not source_url:
            return own
        if any(_madde_number(self.chunks[i]) is None for i in own + borrowed):
            return own  # madde numarasi yoksa kopyadaki parcanin belgedeki yeri bilinmiyor
        merged: List[int] = []
        rest = list(borrowed)
        for index in own:
            number = _madde_number(self.chunks[index])
            while rest and _madde_number(self.chunks[rest[0]]) < number:
                merged.append(rest.pop(0))
            merged.append(index)
        return merged + rest

    def sections(self, parts: Sequence[int]) -> List[List[int]]:
        """Belgeyi maddelere ayirir: art arda gelen, ayni madde numarali parcalar. Maddesiz parca tek basinadir."""
        groups: List[List[int]] = []
        for index in parts:
            number = str(self.chunks[index].get("madde_no") or "")
            if groups and number and number == str(self.chunks[groups[-1][-1]].get("madde_no") or ""):
                groups[-1].append(index)
            else:
                groups.append([index])
        return groups


def _additions(documents: DocumentIndex, parts: List[int], hits: List[int], section_chars: int) -> List[List[int]]:
    """Uzun belgede eklenecek parcalar, oncelik sirasiyla: once isabet alan maddelerin kalani, sonra komsulari."""
    chunks = documents.chunks
    sections = documents.sections(parts)
    where = {index: n for n, section in enumerate(sections) for index in section}
    whole, neighbours = [], []
    for hit in hits:
        n = where.get(hit)
        if n is None:
            continue
        if _length(chunks, sections[n]) <= section_chars:
            whole.append(sections[n])
        else:  # tek "madde" belgenin yarisini kapliyorsa yalniz yanindaki parcalar
            at = sections[n].index(hit)
            whole.append(sections[n][max(0, at - 1) : at + 2])
        for near in (n - 1, n + 1):
            if 0 <= near < len(sections) and _length(chunks, sections[near]) <= section_chars:
                neighbours.append(sections[near])
    return whole + neighbours


def build_documents(
    documents: DocumentIndex,
    hits: Sequence[int],
    max_documents: int,
    document_chars: int,
    total_chars: int,
    hidden: Callable[[Dict], bool] = lambda chunk: False,
) -> List[Dict]:
    """Aramanin sectigi parca sirasindan (hits) belge listesi kurar. Her ogede "content" belgenin metnidir."""
    chunks = documents.chunks
    by_document: Dict[str, List[int]] = {}
    for index in hits:
        # Adresi olmayan parca baska belgeyle birlesmesin
        by_document.setdefault(chunks[index].get("source_url") or f"#{index}", []).append(index)

    shown: Set[int] = set(hits)
    budget = total_chars - _length(chunks, shown)
    selected: Dict[str, List[int]] = {}
    for rank, (url, found) in enumerate(by_document.items()):
        parts = [i for i in documents.parts(url) if i in found or not hidden(chunks[i])]
        chosen = set(found)
        if rank < max_documents and parts:
            wanted = [parts] if _length(chunks, parts) <= document_chars else []
            wanted += _additions(documents, parts, found, document_chars // 2)
            for group in wanted:
                extra = [i for i in group if i not in shown]
                cost = _length(chunks, extra)
                if cost > budget or _length(chunks, chosen) + cost > document_chars:
                    continue
                chosen.update(extra)
                shown.update(extra)
                budget -= cost
        # parts icinde olmayan isabet kaybolmasin (kopya sirasi kurulamayan belge)
        selected[url] = [i for i in parts if i in chosen] + [i for i in found if i not in parts]

    return [_as_document(documents, url, selected[url], by_document[url][0]) for url in by_document]


def _as_document(documents: DocumentIndex, url: str, selected: List[int], first_hit: int) -> Dict:
    chunks = documents.chunks
    position = {index: n for n, index in enumerate(documents.parts(url))}
    blocks: List[str] = []
    previous: Optional[int] = None
    for index in selected:
        text = chunks[index].get("content", "").strip()
        at = position.get(index)
        follows = previous is not None and at is not None and at == previous + 1
        if not follows:
            if blocks or (at or 0) > 0:
                blocks.append(GAP)
            # Bir maddenin ortasindan baslayan parca hangi maddede oldugunu soylesin (smart_chunker "baglam")
            where = chunks[index].get("baglam", "")
            if where and where.lower() not in text[:200].lower():
                blocks.append(f"Bölüm: {where}")
        blocks.append(text)
        previous = at
    if previous is not None and previous + 1 < len(position):
        blocks.append(GAP)
    item = {key: value for key, value in chunks[first_hit].items() if key not in ("baglam", "madde_no", "alt_urls")}
    alt_urls = list(dict.fromkeys(u for i in selected for u in chunks[i].get("alt_urls") or [] if u != url))
    if alt_urls:
        item["alt_urls"] = alt_urls
    item["content"] = "\n".join(blocks)
    return item


def shorten_for_judge(items: Sequence[Dict], cited: Sequence[int], limit: int) -> List[Dict]:
    """Yerel hakemin baglamina sigmayan kaniti kisaltir; numaralar degismez.

    Hakem (tests/) 16 bin token okur, uzun istemin BASINI Ollama sessizce keser. Once cevabin atif yaptigi
    belgeler, sonra siradakiler butun kalir; sigmayanin yalniz basligi durur. Cevap ureten modele etkisi yoktur.
    """
    order = [n - 1 for n in cited if 1 <= n <= len(items)]
    order += [n for n in range(len(items)) if n not in order]
    if sum(len(item.get("content", "")) for item in items) <= limit:
        return list(items)
    result = [dict(item, content=GAP) for item in items]
    room = limit
    for n in order:
        size = len(items[n].get("content", ""))
        if size <= room:
            result[n] = items[n]
            room -= size
    return result
