"""Botun elindeki kaynaklari bugunku halleriyle karsilastirir: sayfa, Google tablosu ve dosya, tek tek.

Neden: sabah taramasi yeni duyurulari goruyordu ama verideki bir sayfa ya da dosya yerinde degisince kimse bilmiyordu.
Ayni okuyucu (pipeline/crawler.py) ayni adresi yeniden okur ve metni verideki kayitla karsilastirir; boylece menu,
tarih kutusu gibi seyler fark sayilmaz.

    python pipeline/kaynak_karsilastir.py sayfa SONUC.json     # GitHub'da her sabah: sayfalar ve Google tablosu
    python pipeline/kaynak_karsilastir.py program SONUC.json   # bilgisayarda her gun: sinav ve ders programi dosyalari
    python pipeline/kaynak_karsilastir.py dosya SONUC.json     # bilgisayarda haftada bir: butun dosyalar

Dosyalarin sunucusu (content.duzce.edu.tr) yalniz ev agindan aciliyor. Hicbir veri dosyasini degistirmez; soruyu ve
yeni veriyi pipeline/kaynak_bildir.py hazirlar. Acilamayan kaynak "ayni" sayilmaz, ayri yazilir.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
from urllib.parse import unquote, urldefrag, urljoin, urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.doc_urls import current_document_url, document_guid  # noqa: E402
from core.etiketler import document_labels  # noqa: E402
from core.text import normalize_text  # noqa: E402
from pipeline.google_tablo import export_url, update_record  # noqa: E402
from pipeline.smart_chunker import strip_site_boilerplate  # noqa: E402
from pipeline.veri_guvenlik import UniversitySession, allowed_url  # noqa: E402

DATA = ROOT / "data"
VERSION = 1
TIMEOUT = 20
MAX_REDIRECTS = 5
WORKERS = 8
PAIR_RATIO = 0.5  # eski ve yeni blok bu kadar benziyorsa ayni yerin iki hali sayilir
CONTAINER_RATIO = 0.8
MAX_TRACE = 20_000
PROGRAM_TOPIC = "ders_sinav_programi"
GONE = (404, 410)

# Karsilastirma sonucu
SAME, CHANGED, FORMAT, MISSING, UNREAD = "ayni", "degisti", "bicim", "kalkmis", "acilamadi"

Change = Tuple[str, str]  # (eski blok, yeni blok); bos olan eklenmis ya da kalkmis demektir


class Source(NamedTuple):
    url: str
    title: str
    kind: str  # sayfa, tablo, dosya; elle: kendiliginden okunamaz; liste: baska tarama izler
    record: Dict[str, Any]
    summary: bool = False  # kayit elle yazilmis ya da duzenlenmis: kaynagin onceki okumasiyla karsilastirilir


def _read(name: str) -> Any:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def _address(url: str) -> str:
    """Okunacak adres: "#bolum" atilir, eski belge adresi yenisine, http https'ye cevrilir."""
    base = current_document_url(urldefrag(url)[0])
    return "https://" + base[len("http://"):] if base.startswith("http://") else base


def _name(url: str) -> str:
    """Basligi olmayan kaynak icin adresten okunur bir ad."""
    parsed = urlparse(url)
    return f"{unquote(parsed.path).rstrip('/').rsplit('/', 1)[-1].replace('-', ' ')} ({parsed.netloc})"


def _kind(url: str, record_type: str) -> str:
    if export_url(url):
        return "tablo"
    if document_guid(url):  # adres turu belirler; kaydin turu bossa da dosyadir
        return "dosya"
    if not allowed_url(url) or record_type != "html":
        return "elle"
    # Ana sayfa ve duyuru listesi her gun degisir; duyurulari pipeline/duyuru_tara.py izliyor.
    return "liste" if urlparse(url).path.rstrip("/").lower() in ("", "/duyurular") else "sayfa"


def sources_in_use(records: List[Dict], chunks: List[Dict], summaries: List[Dict], by_hand: frozenset = frozenset()) -> List[Source]:
    """Botun cevap verirken kullandigi kaynaklar, her adres bir kez. summaries: elle yazilmis kayitlar
    (data/supplemental_sources.json); "#bolum" tasiyan derlemeler asil belgenin adresiyle anilir. by_hand: kaynak
    listesinde "elle" isareti tasiyan adresler; metinleri elle duzenlendigi icin okuyucunun metniyle karsilastirilmaz."""
    used = {_address(url) for chunk in chunks for url in [chunk["source_url"], *chunk.get("alt_urls", [])]}
    titles = {_address(chunk["source_url"]): chunk["source_title"] for chunk in reversed(chunks) if chunk.get("source_title")}
    written = {_address(item["url"]) for item in summaries}
    by_url: Dict[str, Dict] = {}
    for record in records:  # belgenin kendi kaydi varsa derlemenin onune gecer
        url = _address(record["url"])
        if url in used and (url not in by_url or "#" in by_url[url]["url"]):
            by_url[url] = record
    found = []
    for url, record in by_url.items():
        kind = _kind(url, record.get("icerik_tipi", "html"))
        summary = "#" in record["url"] or url in by_hand or (url in written and kind != "tablo" and not _has_own_text(record, summaries))
        found.append(Source(url, record.get("baslik") or titles.get(url) or _name(url), kind, record, summary))
    return found


def _has_own_text(record: Dict, summaries: List[Dict]) -> bool:
    """Kayit, ek kaynaktaki elle yazilmis metni degil belgenin kendisini tasiyor."""
    return all(record["icerik"].strip() != item["icerik"].strip() for item in summaries if item["url"] == record["url"])


def load_sources() -> List[Source]:
    by_hand = frozenset(_address(source["adres"]) for source in _listed() if source.get("elle"))
    return sources_in_use(_read("knowledge_base"), _read("chunks"), _read("supplemental_sources"), by_hand)


def _listed() -> List[Dict]:
    listing = _read("bolum_kaynaklari")
    return [source for unit in [*listing["bolumler"].values(), *listing.get("genel", {}).values()] for source in unit["kaynaklar"]]


# --- karsilastirma ---

def _blocks(text: str) -> List[str]:
    return [" ".join(block.split()) for block in text.replace("\n\n", "\n").split("\n") if normalize_text(block)]


def text_changes(old: str, new: str) -> List[Change]:
    """Anlamli farklar. Yalniz yeri, satiri ya da bosluklari degisen metin fark sayilmaz."""
    before, after = _blocks(old), _blocks(new)
    old_all, new_all = (f" {' '.join(normalize_text(block) for block in blocks)} " for blocks in (before, after))
    old_set, new_set = ({normalize_text(block) for block in blocks} for blocks in (before, after))
    # Birebir karsiligi olmayan bloklar; bunlardan yazisi oteki metinde hic gecmeyenler gercek farktir.
    old_open = [block for block in before if normalize_text(block) not in new_set]
    new_open = [block for block in after if normalize_text(block) not in old_set]
    changes: List[Change] = []
    for block in [block for block in old_open if f" {normalize_text(block)} " not in new_all]:
        match = _closest(block, new_open)
        changes.append((block, match))
        old_open.remove(block)
        if match:
            new_open.remove(match)
    for block in [block for block in new_open if f" {normalize_text(block)} " not in old_all]:
        match = _closest(block, old_open)  # basina ya da sonuna yazi eklenmis blok
        changes.append((match, block))
        if match:
            old_open.remove(match)
    return changes


def _closest(block: str, others: List[str]) -> str:
    words = normalize_text(block).split()
    ratios = [difflib.SequenceMatcher(None, words, normalize_text(other).split(), autojunk=False).ratio() for other in others]
    best = max(ratios, default=0.0)
    return others[ratios.index(best)] if best >= PAIR_RATIO else ""


def without_repeats(old: str, new: str) -> str:
    """Okuyucunun ayni yaziyi ikinci kez verdigi bloklar cikar: tablo satiri ile icindeki paragraflar gibi.

    Yalniz kayitta olmayan bloklara bakilir; kayitta duran hicbir blok bu yuzden atilmaz."""
    known = {normalize_text(block) for block in old.split("\n\n")}
    blocks = [block for block in new.split("\n\n") if block.strip()]
    words = [f" {normalize_text(block)} " for block in blocks]
    rows = [text for text in words if text.strip() in known]
    kept = []
    for i, block in enumerate(blocks):
        if words[i].strip() not in known:
            if any(words[i] in row for row in rows):
                continue  # kayitta duran satirin parcasi
            inner = 0
            for part in words[i + 1:]:
                if part not in words[i]:
                    break
                inner += len(part) - 1
            if inner >= CONTAINER_RATIO * len(words[i]):
                continue  # ardindan gelen paragraflarin tek satirda tekrari
        kept.append(block)
    return "\n\n".join(kept)


def judge(old: str, new: str) -> Tuple[str, List[Change]]:
    if old == new:
        return SAME, []
    changes = text_changes(old, new)
    return (CHANGED, changes) if changes else (FORMAT, [])


# --- sayfalar ve Google tablosu (GitHub) ---

class Page(NamedTuple):
    status: str  # "" okundu
    reason: str = ""
    text: str = ""
    links: Dict[str, str] = {}
    sheet: str = ""  # Google tablosunun CSV hali


def _get(session: requests.Session, url: str) -> requests.Response:
    """Yonlendirmeleri kendisi izler: eski adreslerin http'ye giden yonlendirmesi https olarak denenir."""
    for _ in range(MAX_REDIRECTS):
        response = session.get(url, timeout=TIMEOUT, verify=False, allow_redirects=False)
        if not response.is_redirect:
            return response
        url = urljoin(url, response.headers["Location"])
        if url.startswith("http://"):
            url = "https://" + url[len("http://"):]
    raise requests.TooManyRedirects(f"{MAX_REDIRECTS} yonlendirme")


def _document_links(html: str, base: str) -> Dict[str, str]:
    from pipeline.crawler import page_root

    links: Dict[str, str] = {}
    for anchor in page_root(html).find_all("a", href=True):
        guid = document_guid(urljoin(base, anchor["href"].strip()))
        if guid:
            links.setdefault(guid, " ".join(anchor.get_text(" ").split())[:150])
    return links


def read_page(url: str, session: requests.Session) -> Page:
    from pipeline.crawler import html_text

    try:
        response = _get(session, url)
    except requests.RequestException as error:
        return Page(UNREAD, f"{type(error).__name__}: {str(error)[:150]}")
    if response.status_code in GONE:
        return Page(MISSING, f"sayfa yok ({response.status_code})")
    if response.status_code != 200:
        return Page(UNREAD, f"site {response.status_code} hatasi verdi")
    if urlparse(response.url).path.strip("/") == "" and urlparse(url).path.strip("/"):
        return Page(MISSING, "adres sitenin ana sayfasina yonleniyor")
    response.encoding = "utf-8"
    text = html_text(response.text)
    if len(text) < 20:
        return Page(UNREAD, "sayfada metin yok")
    return Page("", text=text, links=_document_links(response.text, response.url))


def read_sheet(source: Source) -> Page:
    """Kaydin tablodaki bugunku satirlarla hali. Yalniz verideki tablonun herkese acik CSV adresi okunur."""
    try:
        response = requests.get(export_url(source.url), timeout=TIMEOUT)
        response.raise_for_status()
        response.encoding = "utf-8"
        return Page("", text=update_record(source.record["icerik"], response.text), sheet=response.text)
    except requests.RequestException as error:
        return Page(UNREAD, f"{type(error).__name__}: {str(error)[:150]}")
    except ValueError as error:
        return Page(CHANGED, str(error))


def _own_text(source: Source, page: Page) -> str:
    return page.text if source.summary or source.kind == "tablo" else without_repeats(source.record["icerik"], page.text)


def compare_pages(sources: List[Source], records: List[Dict]) -> Dict[str, Dict]:
    """Sayfalari siteler halinde yan yana okur (bir sitenin istekleri aralikli gider), sonra birlikte karsilastirir."""
    groups: Dict[str, List[Source]] = {}
    for source in sources:
        groups.setdefault(urlparse(source.url).netloc, []).append(source)

    def read_group(group: List[Source]) -> Dict[str, Page]:
        session = UniversitySession()
        session.headers["User-Agent"] = "Mozilla/5.0"
        return {source.url: read_sheet(source) if source.kind == "tablo" else read_page(source.url, session) for source in group}

    pages: Dict[str, Page] = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for part in pool.map(read_group, groups.values()):
            pages.update(part)
    # Menu ve yan panel, ayni sitenin sayfalarina birlikte bakilarak ayiklanir (parcalayicinin yaptigi gibi).
    texts = {source.record["url"]: _own_text(source, pages[source.url]) for source in sources if pages[source.url].text}
    fresh = [{**record, "icerik": texts.get(record["url"], record["icerik"])} for record in records]
    clean_old, clean_new = ({r["url"]: r["icerik"] for r in strip_site_boilerplate(group)[0]} for group in (records, fresh))

    results = {}
    for source in sources:
        page, text = pages[source.url], texts.get(source.record["url"], "")
        if page.status:
            results[source.url] = {"durum": page.status, "neden": page.reason}
        elif source.summary:
            results[source.url] = {"durum": SAME, "iz": clean_new[source.record["url"]][:MAX_TRACE], "baglantilar": page.links}
        else:
            state, changes = judge(clean_old[source.record["url"]], clean_new[source.record["url"]])
            if state == SAME and source.record["icerik"] != text:
                state = FORMAT  # yalniz menu degismis
            results[source.url] = {"durum": state, "baglantilar": page.links}
            if state != SAME:
                results[source.url].update(metin=text, fark=changes, **({"tablo": page.sheet} if page.sheet else {}))
    return results


# --- dosyalar (bilgisayar) ---

def compare_files(sources: List[Source], crawler) -> Dict[str, Dict]:
    """crawler: pipeline/bolum_cek.make_crawler(). Kayit hangi okuma bicimiyle alindiysa (tablolu, tablosuz) o denenir."""
    listed = {source["adres"]: source.get("yan_yana", []) for source in _listed()}
    downloads: Dict[str, requests.Response] = {}
    fetch = crawler._get

    def once(url: str, timeout: int):  # ikinci okuma bicimi icin dosya yeniden indirilmez
        if url not in downloads:
            downloads.clear()
            downloads[url] = fetch(url, timeout)
        return downloads[url]

    crawler._get = once
    results = {}
    for number, source in enumerate(sources, 1):
        if number % 25 == 0:
            print(f"  {number}/{len(sources)}", flush=True)
        results[source.url] = _compare_file(source, crawler, listed, once)
    return results


def _compare_file(source: Source, crawler, listed: Dict[str, List[str]], get) -> Dict:
    try:
        response = get(source.url, 30)
    except requests.RequestException as error:
        return {"durum": UNREAD, "neden": f"{type(error).__name__}: {str(error)[:150]}"}
    if response.status_code in GONE:
        return {"durum": MISSING, "neden": f"dosya yok ({response.status_code})"}
    if response.status_code != 200:
        return {"durum": UNREAD, "neden": f"sunucu {response.status_code} hatasi verdi"}
    trace = {"iz": hashlib.sha256(response.content).hexdigest()}
    if source.summary or source.record.get("icerik_tipi") == "resim":
        return {"durum": SAME, **trace}
    crawler.side_names = tuple(listed.get(source.url, ()))
    best: Optional[Dict] = None
    for full in (source.url in listed, source.url not in listed):
        crawler.full_tables = full
        try:
            text, _ = crawler._sniffed_document_text(source.url)
        except Exception as error:  # tek bozuk dosya karsilastirmayi durdurmasin
            crawler.fetch_errors[source.url] = f"{type(error).__name__}: {error}"
            continue
        if len(text) < 20:
            continue
        state, changes = judge(source.record["icerik"], text)
        if state == SAME:
            return {"durum": SAME, **trace}
        found = {"durum": state, "metin": text, "fark": changes, **trace}
        if best is None or len(changes) < len(best["fark"]):
            best = found
    return best or {"durum": UNREAD, "neden": f"dosya okunamadi: {crawler.fetch_errors.get(source.url, 'metin yok')}"[:200], **trace}


def is_program(source: Source) -> bool:
    label = document_labels().label_for(source.url)
    return label is not None and label.topic == PROGRAM_TOPIC


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kapsam", choices=["sayfa", "program", "dosya"])
    parser.add_argument("sonuc", type=Path)
    args = parser.parse_args(argv)
    requests.packages.urllib3.disable_warnings()
    sources = load_sources()
    if args.kapsam == "sayfa":
        chosen = [source for source in sources if source.kind in ("sayfa", "tablo")]
        results = compare_pages(chosen, _read("knowledge_base"))
    else:
        from pipeline.bolum_cek import make_crawler

        chosen = [source for source in sources if source.kind == "dosya" and (args.kapsam == "dosya" or is_program(source))]
        results = compare_files(chosen, make_crawler())
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    args.sonuc.write_text(json.dumps({"surum": VERSION, "okuma": now, "kapsam": args.kapsam, "sonuc": results}, ensure_ascii=False) + "\n", encoding="utf-8")
    counts = {state: sum(result["durum"] == state for result in results.values()) for state in (SAME, CHANGED, FORMAT, MISSING, UNREAD)}
    print(f"{len(results)} kaynak: " + ", ".join(f"{state} {count}" for state, count in counts.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
