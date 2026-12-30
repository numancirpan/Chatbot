"""Sabah taranan duyurulari (core/duyurular.py) botun aramasina katar; yayin ve yeniden kurulum gerekmez.

Belge parcalari imaj olusturulurken hazirlanir ve calisirken degismez. Duyurular ise her gun degisir; bu yuzden
ayri, kucuk bir dizinde durur. Yeni dosya gelince yalniz yeni ya da degisen duyurunun vektoru hesaplanir ve dizin
tek seferde yenisiyle degisir.

Bir duyurunun yeri, sanki belge parcalarinin arasindaymis gibi bulunur: BM25 ve vektor puani ayni olcekte
hesaplanir, kac belgenin onunde oldugu sayilir ve ayni RRF formuluyle puanlanir. Elle konmus benzerlik esigi yok.
Belgelerin kendi puani ve sirasi degismez; duyuru yoksa arama sonucu bugunkuyle birebir aynidir.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from threading import Lock
from typing import Any, Callable, Dict, List, NamedTuple, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from core.duyurular import Announcements
from core.doc_urls import document_guid
from core.etiketler import INTERNATIONAL, DocumentLabel, document_key, document_labels
from core.intents import GENERAL_SCOPE, names_other_level
from core.light_search import PASSAGE_PREFIX
from core.program_degisimi import GRADUATE, Change, program_changes
from core.retrieval import index_text, query_search_tokens, search_tokens
from core.text import normalize_text

# Yayimlanmasinin ya da son guncellenmesinin uzerinden bu kadar gun gecen duyuru aramaya girmez (yaklasik bir donem).
SEARCH_DAYS = 120
# Kanitlara en cok bu kadar duyuru girer; belgelerin yerini duyurular doldurmasin.
MAX_ANNOUNCEMENTS = 3
ISTANBUL = ZoneInfo("Europe/Istanbul")

ALL_LEVELS = frozenset({"on_lisans", "lisans", "lisansustu"})
# "Çevre Mühendisliği ABD Final Sınav Programı": anabilim dalinin duyurusu lisansustu ogrencileri icindir (GRADUATE).
_INTERNATIONAL = re.compile(r"\b(?:uluslararasi|yabanci uyruklu) ogrenci")
_NAMELESS = re.compile(r"\W*(?:t[ıi]klay[ıi]n[ıi]z|https?:|\W*$)", re.IGNORECASE)
_PERSONAL = re.compile(r"\b(?:vefat|taziye\w*|bassagligi|bas sagligi)\b")


class _Entry(NamedTuple):
    chunk: Dict[str, Any]
    day: date  # yayin ya da son guncelleme, hangisi yeniyse
    term_counts: Dict[str, int]
    length: int
    vector: np.ndarray | None


def _turkish_day(value: str) -> str:
    return ".".join(reversed(value[:10].split("-")))


def build_chunk(site: Dict[str, Any], item: Dict[str, Any]) -> Dict[str, Any] | None:
    """Duyurunun belge parcasi bicimi. Vefat ve taziye duyurulari aramaya girmez (None)."""
    title = normalize_text(item["baslik"])
    if _PERSONAL.search(title):
        return None
    units = site["bolumler"]
    # "TIKLAYINIZ" ya da ciplak adres ekin ne oldugunu soylemez.
    files = [link["ad"] for link in item["ekler"] if not _NAMELESS.match(link["ad"])]
    parts = [item["metin"]]  # baslik ayrica durur: aramaya index_text, isteme kanit basligi ekler
    if files:
        parts.append(f"Duyurunun ekleri (duyuru sayfasından açılır): {'; '.join(files)}")
    elif item["ekler"]:
        parts.append("Ayrıntılar duyuru sayfasındaki dosyada; dosyanın içi burada yok.")
    return {
        "chunk_id": f"duyuru:{site['site']}/{item['kod']}",
        "content": "\n".join(part for part in parts if part),
        "source_url": item["adres"],
        "source_title": f"{site['ad']} duyurusu: {item['baslik']}",
        "kategori": "Duyuru",
        "icerik_tipi": "duyuru",
        "program_scope": units[0] if len(units) == 1 else GENERAL_SCOPE,
        "duyuru": {"birim": site["ad"], "yayin": item["yayin"], "guncelleme": item["guncelleme"]},
        "etiket": DocumentLabel(
            title=item["baslik"],
            levels=frozenset({"lisansustu"}) if GRADUATE.search(title) else ALL_LEVELS,
            units=frozenset(units),
            topic="duyuru",
            reason="sabah taramasi",
            audience=INTERNATIONAL if _INTERNATIONAL.search(title) else "",
        ),
    }


def dated(chunk: Dict[str, Any], today: date) -> Dict[str, Any]:
    """Modele giden metin: basinda duyurunun ve bugunun tarihi. Istemde bugunun tarihi yok; gecmis bir basvuruyu
    acik sanmasin, iki duyurudan yenisini secebilsin diye burada yazilir."""
    info = chunk["duyuru"]
    head = f"{info['birim']} duyurusu, yayımlanma: {_turkish_day(info['yayin'])}"
    if info["guncelleme"] > info["yayin"]:
        head += f", son güncelleme: {_turkish_day(info['guncelleme'])}"
    return dict(chunk, content=f"{head} (bugün {_turkish_day(today.isoformat())}).\n{chunk['content']}")


def _replaced_note(change: Change) -> str:
    return (
        f"Uyarı: Bölüm bu programı {_turkish_day(change.day)} tarihinde başka bir dosyayla yeniden yayımladı; bu tablo eski "
        f"olabilir. Bu tablodan gün, saat ya da yer yazarsan aynı cümlede tablonun eski olabileceğini ve kesin "
        f"bilginin bölümün duyuru sayfasında olduğunu söyle: {change.url}"
    )


class AnnouncementSearch:
    """Butun sohbetler ayni nesneyi paylasir; entries tek seferde degistigi icin okuyan yarim dizin gormez."""

    def __init__(self, source: Announcements, encoder: Any = None, today: Callable[[], date] | None = None):
        self.source, self.encoder = source, encoder
        self.today = today or (lambda: datetime.now(ISTANBUL).date())
        self.entries: List[_Entry] = []
        self.replaced: Dict[str, Change] = {}  # bizdeki eski program dosyasinin kimligi -> bolumun yenisi
        self._built_from: Any = None
        self._lock = Lock()

    def update(self) -> None:
        """Duyuru dosyasi degistiyse dizini yeniler. Metni ayni kalan duyurunun vektoru yeniden hesaplanmaz."""
        with self._lock:
            data = self.source.data
            if data is self._built_from:
                return
            known = {index_text(entry.chunk): entry.vector for entry in self.entries}
            oldest = self.today() - timedelta(days=SEARCH_DAYS)
            entries = []
            for site in data.get("siteler", []):
                for item in site["duyurular"]:
                    day = date.fromisoformat(max(item["yayin"], item["guncelleme"])[:10])
                    chunk = build_chunk(site, item) if day >= oldest else None
                    if chunk is None:
                        continue
                    text = index_text(chunk)
                    tokens = search_tokens(text)
                    vector = known.get(text)
                    if vector is None and self.encoder is not None:
                        vector = self.encoder.encode([text], prefix=PASSAGE_PREFIX)[0]
                    counts: Dict[str, int] = {}
                    for token in tokens:
                        counts[token] = counts.get(token, 0) + 1
                    entries.append(_Entry(chunk, day, counts, len(tokens), vector))
            changes = [change for change in program_changes(data, document_labels(), self.today()) if not change.same_file]
            self.replaced = {guid: change for change in changes for guid in change.old}
            self.entries, self._built_from = entries, data

    def mark_replaced(self, results: List[Dict]) -> List[Dict]:
        """Bolumun yeniledigi programin bizdeki eski tablosuna uyari ekler ("uyari", kanit metninin basina yazilir)."""
        marked = []
        for result in results:
            change = self.replaced.get(document_guid(result.get("source_url", ""))) if self.replaced else None
            marked.append(dict(result, uyari=_replaced_note(change)) if change else result)
        return marked

    def merge(
        self,
        results: List[Dict],
        scores: Dict[str, float],
        texts: Sequence[str],
        query: str,
        scope: str,
        k: int,
        bm25: Any,
        vector_store: Any,
        hidden: Callable[[str], bool],
        rrf_c: int,
        pool: int,
    ) -> List[Dict]:
        """results'a (aramanin ilk k parcasi) giren duyurulari puaninin yerine koyar; toplam yine k.

        scores: parcanin aramadaki RRF puani (chunk_id ile). hidden(chunk_id): parca bu ogrenciden saklaniyor mu.
        """
        today, entries = self.today(), self.entries
        oldest = today - timedelta(days=SEARCH_DAYS)
        visible = [
            entry for entry in entries
            if entry.day >= oldest and scope in entry.chunk["etiket"].units and not names_other_level(entry.chunk, query)
        ]
        if not visible:
            return results
        totals = [0.0] * len(visible)
        for text in texts:
            rankings = [(*self._bm25_scores(visible, text, bm25.bm25), lambda i: bm25.chunks[i]["chunk_id"])]
            if vector_store is not None and all(entry.vector is not None for entry in visible):
                vector = vector_store.query_vector(text)
                own = np.stack([entry.vector for entry in visible]) @ vector
                rankings.append((own, vector_store.vectors @ vector, lambda i: vector_store.ids[i]))
            for own, documents, chunk_id in rankings:
                ranks = _ranks(own, documents, lambda i, name=chunk_id: hidden(name(i)), pool)
                for position, rank in enumerate(ranks):
                    if rank is not None:
                        totals[position] += 1.0 / (rrf_c + rank)
        order = sorted((i for i in range(len(visible)) if totals[i] > 0), key=lambda i: (-totals[i], -visible[i].day.toordinal()))
        merged, pages = list(results), []
        for i in order[:MAX_ANNOUNCEMENTS]:
            chunk = visible[i].chunk
            # Esitlikte duyuru onde: ayni sirayi almasi, o siradaki belgeden yuksek puan aldigi anlamina gelir.
            place = sum(scores.get(result.get("chunk_id"), 0.0) > totals[i] for result in results)
            place += len(pages)  # daha once giren, puani daha yuksek duyurular
            if place >= k:
                break
            merged.insert(place, dated(chunk, today))
            pages.append(document_key(chunk["source_url"]))
        # Ayni duyuru sayfasinin veride duran eski kopyasi yerine bu sabahki hali kalir.
        return [r for r in merged if "duyuru" in r or document_key(r.get("source_url", "")) not in pages][:k]

    @staticmethod
    def _bm25_scores(visible: List[_Entry], text: str, bm25: Any) -> tuple:
        """(duyurularin, belgelerin) BM25 puani. Kelime agirliklari belgelerden gelir (rank_bm25 BM25Okapi formulu)."""
        tokens = query_search_tokens(text)
        # Belgelerde hic gecmeyen kelime ("EDUVENTURE") en ayirt edici olandir: tek belgede gecmis gibi agirlik alir.
        unseen = float(np.log(bm25.corpus_size - 0.5) - np.log(1.5))
        own = np.zeros(len(visible))
        for i, entry in enumerate(visible):
            norm = bm25.k1 * (1 - bm25.b + bm25.b * entry.length / bm25.avgdl)
            for token in tokens:
                count = entry.term_counts.get(token, 0)
                own[i] += bm25.idf.get(token, unseen) * count * (bm25.k1 + 1) / (count + norm)
        return own, bm25.get_scores(tokens)


def _ranks(own: np.ndarray, documents: np.ndarray, hidden: Callable[[int], bool], pool: int) -> List[int | None]:
    """Her duyurunun belgeler ve oteki duyurular arasindaki sirasi (0 ilk). pool'un disinda kalan: None."""
    ahead: List[float] = []  # gorunen belgelerin puanlari, buyukten kucuge; pool kadari yeter
    lowest = min((float(value) for value in own if value > 0), default=0.0)
    for index in np.argsort(-documents):
        value = float(documents[index])
        if len(ahead) >= pool or value <= lowest:
            break
        if not hidden(int(index)):
            ahead.append(value)
    ranks: List[int | None] = []
    for value in own:
        rank = sum(other > value for other in ahead) + int((own > value).sum())
        ranks.append(rank if value > 0 and rank < pool else None)
    return ranks
