import requests
from bs4 import BeautifulSoup
import argparse
import json
import time
import logging
from datetime import datetime
from collections import Counter
from typing import List, Dict, Set, Tuple
import urllib3
import hashlib
import re
from urllib.parse import urljoin, urlparse, urldefrag
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from core.doc_urls import CONTENT_HOST, OLD_CDN_HOST, current_document_url, is_document_path, source_key  # noqa: E402
from core.text import looks_binary  # noqa: E402
from pipeline.pdf_tables import TABLE_END, TABLE_START, pdf_text_with_tables  # noqa: E402
from pipeline.pptx_metni import is_pptx, pptx_text  # noqa: E402
from pipeline.xlsx_tables import is_xlsx, xlsx_text  # noqa: E402

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

try:
    import fitz
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

try:
    from docx import Document
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False

DATA_DIR  = os.path.join(ROOT_DIR, "data")
LOGS_DIR  = os.path.join(ROOT_DIR, "logs")
CONFIG_FILE  = os.path.join(ROOT_DIR, "config.json")
RULES_FILE   = os.path.join(ROOT_DIR, "source_rules.json")
OUTPUT_FILE  = os.path.join(DATA_DIR, "knowledge_base.json")
# Taramanin ozeti: hangi baglantilar bulundu, hangileri neden atlandi, hangi belgeler alinamadi.
REPORT_FILE  = os.path.join(DATA_DIR, "reports", "tarama_raporu.md")

# Bir belgeden alinacak en fazla karakter. Eskiden 15.000'di ve uzun yonetmeliklerin sonraki
# maddeleri kesiliyordu (180 belgenin 44'u). Bu sinir yalnizca bozuk/dev dosyalara karsi.
MAX_TEXT_CHARS = 400_000
SAME_ROW = 250_000  # 0,7 cm (EMU): semada bu kadar yakin kutular yan yana sayilir
# Paragrafa bagli seklin sayfadaki yeri yaklasik bulunur: ust bosluk + onceki paragraflar (Word'un 11 punto varsayilani)
TOP_MARGIN, PARAGRAPH_HEIGHT = 900_000, 285_000
# Sitenin menu, yan panel, ust/alt bilgi kutulari (class/id adina gore); sayfa metnine katilmaz.
CHROME_PATTERN = re.compile(r"(menu|navbar|nav-|sidebar|side-bar|breadcrumb|dropdown|footer|header|topbar)", re.I)
# "Tiklayiniz" gibi baglanti metinleri baslik olamaz; bunlarda baglantinin cumlesi kullanilir.
GENERIC_LINK_TEXTS = {"tiklayiniz", "tiklayin", "buraya tiklayiniz", "buraya tiklayin", "indir", "link", "tikla", "detay", "devami"}

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOGS_DIR, 'crawler_log.txt'), encoding='utf-8'),
        logging.StreamHandler()
    ]
)


def _norm(text: str) -> str:
    table = str.maketrans("çğıİöşüÇĞÖŞÜ", "cgiiosucgosu")
    return " ".join(text.translate(table).lower().split())


def _remove_page_chrome(soup: BeautifulSoup) -> None:
    """Script/stil ve sitenin menu, yan panel, ust/alt bilgi alanlarini agactan cikarir."""
    for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside', 'noscript', 'form']):
        tag.decompose()
    for tag in list(soup.find_all(True)):
        if getattr(tag, "decomposed", False):  # ust ogesiyle birlikte zaten silindi
            continue
        attrs = tag.attrs or {}
        names = " ".join([attrs.get("id", "") or ""] + list(attrs.get("class", []) or []))
        if names and CHROME_PATTERN.search(names) and tag.name not in {"html", "body", "main", "article"}:
            tag.decompose()


def html_title(html: str) -> str:
    """Sayfanin basligi: icerik alanindaki ilk h1, yoksa <title> (site adi soneki atilarak)."""
    soup = BeautifulSoup(html, 'html.parser')
    root = soup.find('main') or soup.find('article') or soup.find(id=re.compile(r'(content|main|article)', re.I))
    for scope in (root, soup):
        if scope is None:
            continue
        h1 = scope.find('h1')
        if h1:
            text = ' '.join(h1.get_text(' ', strip=True).split())
            if 4 <= len(text) <= 140:
                return text
    if soup.title and soup.title.string:
        text = ' '.join(soup.title.string.split())
        text = re.split(r'\s+[|–-]\s+', text)[0].strip()
        if 4 <= len(text) <= 140:
            return text
    return ""


def page_root(html: str):
    """Sayfanin kendi icerigini tasiyan oge; menu ve yan paneller cikarilmistir."""
    soup = BeautifulSoup(html, 'html.parser')
    _remove_page_chrome(soup)
    return (
        soup.find('main')
        or soup.find('article')
        or soup.find(id=re.compile(r'(content|main|article)', re.I))
        or soup.body
        or soup
    )


def html_text(html: str) -> str:
    """Sayfanin kendi metni: menu/yan panel cikarilir, basliklar ve paragraflar bloklar halinde.

    Ic ice listelerde (alt menulu ogeler) yalnizca en icteki ogeler alinir; boylece bir ust menu
    ogesi butun alt ogeleri tek satirda tekrar etmez.
    """
    root = page_root(html)
    for br in root.find_all('br'):
        br.replace_with('\n')

    blocks = []
    for tag in root.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'li', 'tr']):
        if tag.name == 'li' and tag.find(['ul', 'ol']):
            continue
        text = ' '.join(tag.get_text(separator=' ', strip=True).split())
        if len(text) >= 20:
            blocks.append(text)
        elif text and blocks and blocks[-1].endswith("?"):
            blocks[-1] += f" {text}"  # sorunun kisa cevabi ("Giremez."); atilirsa soru cevapsiz kalir
    if blocks:
        return '\n\n'.join(blocks)
    return '\n\n'.join(
        line.strip() for line in root.get_text(separator='\n', strip=True).splitlines() if line.strip()
    )


def docx_text(document, tables: bool = False) -> str:
    """Word belgesinin metni. tables=True ise tablo satirlari ve sekil icindeki yazilar da yerlerinde gelir.

    Ders tablolari liste liste (pipeline/ders_tablolari.py), obur tablolar "hucre | hucre" biciminde yazilir.
    Varsayilan eskisi gibi yalniz paragraflar: butun sitenin yeniden taranmasi veriyi habersiz degistirmesin.
    """
    if not tables:
        return "\n".join(p.text for p in document.paragraphs)
    from pipeline.ders_tablolari import course_table_blocks, docx_rows, read_course_table

    lines, caption = [], ""
    for block in document.iter_inner_content():
        if not hasattr(block, "rows"):
            lines.append(block.text)
            caption = " ".join(block.text.split()) or caption
            continue
        rows = docx_rows(block)
        course = read_course_table(rows)
        if course:
            for title, items in course_table_blocks(course, caption):
                lines += [f"{TABLE_START} {title}", *items, TABLE_END]
            continue
        lines += [" | ".join(cell for cell in row if cell) for row in rows if any(row)]
    return "\n".join(lines + shape_lines(document))


def shape_lines(document) -> List[str]:
    """Is akis semasi gibi sekillerin icindeki yazilar, sayfadaki yerlerine gore yukaridan asagiya.

    Yan yana kutular (kararin "Evet" ve "Hayır" kollari) ayni satirda durur. Kutularin arasindaki oklar okunmaz.
    """
    word = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    order = {element: index for index, element in enumerate(document.element.body)}
    boxes = []
    for content in document.element.body.iter(f"{word}txbxContent"):
        parents = list(content.iterancestors())
        if any(parent.tag.endswith("}Fallback") for parent in parents):
            continue  # ayni kutunun eski Word surumleri icin yinelenen kopyasi
        text = " ".join(" ".join("".join(t.text or "" for t in p.iter(f"{word}t")).split()) for p in content.iter(f"{word}p"))
        x = y = 0.0
        for parent in parents:
            kind = parent.tag.rsplit("}", 1)[-1]
            if kind in {"wsp", "wgp", "grpSp"}:
                frame = parent.find("./{*}spPr/{*}xfrm" if kind == "wsp" else "./{*}grpSpPr/{*}xfrm")
                sizes = {} if frame is None else {child.tag.rsplit("}", 1)[-1]: child for child in frame}
                if "chOff" in sizes and "chExt" in sizes:  # grubun ici kendi olcegindedir
                    x = (x - int(sizes["chOff"].get("x"))) * int(sizes["ext"].get("cx")) / (int(sizes["chExt"].get("cx")) or 1)
                    y = (y - int(sizes["chOff"].get("y"))) * int(sizes["ext"].get("cy")) / (int(sizes["chExt"].get("cy")) or 1)
                if "off" in sizes:
                    x, y = x + int(sizes["off"].get("x")), y + int(sizes["off"].get("y"))
            elif kind == "anchor":
                x += int(parent.findtext("./{*}positionH/{*}posOffset") or 0)
                y += int(parent.findtext("./{*}positionV/{*}posOffset") or 0)
                vertical = parent.find("./{*}positionV")
                if vertical is not None and vertical.get("relativeFrom") in {"paragraph", "line"}:
                    y += TOP_MARGIN + PARAGRAPH_HEIGHT * order.get(parents[-3], 0)
        if text.strip():
            boxes.append((y, x, text.strip()))
    rows: List[List[Tuple[float, float, str]]] = []
    for box in sorted(boxes):
        if rows and box[0] - rows[-1][0][0] < SAME_ROW:
            rows[-1].append(box)
        else:
            rows.append([box])
    lines = [" | ".join(text for _, _, text in sorted(row, key=lambda box: box[1])) for row in rows]
    return ["Şemadaki kutular, yukarıdan aşağıya:", *lines] if len(lines) > 1 else lines


def link_title(tag) -> str:
    """Belgeye giden baglantinin metni; "tiklayiniz" gibi genelse baglantinin cumlesi."""
    text = ' '.join(tag.get_text(' ', strip=True).split())
    if _norm(text).strip(' .') in GENERIC_LINK_TEXTS or len(text) < 6:
        parent = tag.find_parent(['p', 'li', 'td', 'div'])
        if parent is None:
            return ""
        text = ' '.join(parent.get_text(' ', strip=True).split())
        text = re.sub(r'\s*(i[çc]in\s+)?(buraya\s+)?t[ıi]klay[ıi]n[ıi]z\.?\s*$', '', text, flags=re.I).strip()
    if 6 <= len(text) <= 140:
        return text
    return ""



# Izlenecek sayfa adreslerinde aranan kelimeler. Sitenin adresleri "İ" harfini atiyor ("Lisans Öğrenci
# İşlemleri ve İletişimi" -> ".../lsans-ogrenci-slemleri-ve-letisimi", "Öğrenci İşleri" -> "ogrenc-sler"),
# bu yuzden "ogrenci-islemleri" gibi bir kelime hic eslesmiyordu ve transkriptin nereden alindigini
# anlatan bolum sayfasi taranmadi (veri sınıflandırması, 26 Ara). Harfi dusmus bicimler de listede.
FOCUS_KEYWORDS = (
    "ogrenci-form", "ogrenci-bilgi", "ogrenci-degisim",
    "ogrenci-eposta", "staj", "yaz-okulu", "yaz_okulu",
    "mevzuat", "yonetmelik", "yonerge", "duyuru", "takvim",
    "cap", "cift-anadal", "cift_anadal", "yandal", "yatay",
    "muafiyet", "intibak", "ders-kay", "sinav", "kayit",
    "mezun", "diploma", "harc", "sss", "sikca-sorulan",
    "sikca_sorulan", "form", "pasaport", "onemli-basvuru",
    "ogrenci-isl", "ogrenci-slem", "ogrenc-sler", "ogrenc-isl", "transkript",
)


class AdvancedUniversityCrawler:
    def __init__(self):
        self.config = self._load_config()
        self.rules = self._load_rules()
        self.results = []
        self.failed_urls = []
        self.visited_urls: Set[str] = set()
        # Bulunan her baglanti icin karar: (kaynak sayfa, baglanti, karar, neden)
        self.link_log: List[Tuple[str, str, str, str]] = []
        # Alinamayan adresler ve hatanin tamami (eskiden 50 karakterde kesiliyordu)
        self.fetch_errors: Dict[str, str] = {}
        self.kept_records: List[Dict] = []
        # Belgeye (PDF/DOCX) giden baglantinin metni: belgenin basligi olarak kaydedilir.
        self.link_titles: Dict[str, str] = {}
        # Word tablolari da okunsun mu? Yalniz pipeline/bolum_cek.py acar (bkz. docx_text).
        self.full_tables = False
        # Yan yana iki liste tasiyan belgede listelerin adlari (eski ve yeni mufredat); bolum_cek kaynaga gore verir.
        self.side_names: Tuple[str, ...] = ()
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'Mozilla/5.0'})
        self.previous_data = self._load_previous_data()
        self.base_urls = self._extract_base_urls()
        self.seed_urls = self._extract_seed_urls()
        self.seed_hosts = self._extract_seed_hosts()
        self.allowed_document_hosts = {
            "cdn.duzce.edu.tr",
            "content.duzce.edu.tr",  # Aralik 2026'dan beri belgeler burada (core/doc_urls.py)
            "panel.duzce.edu.tr",
            "w3.api.duzce.edu.tr",
        }
        self.focus_keywords = list(FOCUS_KEYWORDS)
        self.exclude_keywords = [
            "kalite", "komisyon", "toplanti", "organizasyon",
            "stratejik-plan", "faaliyet-raporu", "hakkimizda",
            "personel", "akreditasyon", "lab", "laboratuvar",
            "gallery", "galeri", "news-detail", "haber-detay",
            "yonetim", "gorev", "iletisim", "faydali-baglanti",
            "ic-kontrol", "degerlendirme-raporu", "derslik-kapasiteleri",
            "yks-sonuc-raporlari", "hassas-gorev",
        ]

    def _load_config(self) -> Dict:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _load_rules(self) -> Dict:
        try:
            with open(RULES_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return {
                "exclude_exact_urls": [],
                "exclude_url_contains": [],
                "exclude_host_path_contains": {}
            }

    def _load_previous_data(self) -> Dict:
        try:
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                return {e['url']: e for e in json.load(f) if 'url' in e}
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _extract_base_urls(self) -> List[str]:
        seen = []
        for urls in self.config.values():
            for url in urls:
                base = url.split('/sayfa/')[0].split('/tr/Sayfa/')[0]
                if base not in seen:
                    seen.append(base)
        return seen

    def _extract_seed_urls(self) -> Set[str]:
        seed_urls: Set[str] = set()
        for urls in self.config.values():
            for url in urls:
                seed_urls.add(url.rstrip('/'))
        return seed_urls

    def _extract_seed_hosts(self) -> Set[str]:
        hosts: Set[str] = set()
        for url in self.seed_urls:
            host = urlparse(url).netloc.lower()
            if host:
                hosts.add(host)
        return hosts

    def _hash(self, text: str) -> str:
        return hashlib.md5(text.encode('utf-8')).hexdigest()

    def _is_excluded_by_rules(self, url: str, path_text: str) -> bool:
        normalized_url = url.rstrip('/').lower()
        if normalized_url in {
            item.rstrip('/').lower()
            for item in self.rules.get("exclude_exact_urls", [])
        }:
            return True

        if any(token.lower() in normalized_url for token in self.rules.get("exclude_url_contains", [])):
            return True

        host = urlparse(url).netloc.lower()
        host_rules = self.rules.get("exclude_host_path_contains", {}).get(host, [])
        if any(token.lower() in path_text for token in host_rules):
            return True

        return False

    def _get(self, url: str, timeout: int):
        """GET; baglanti hatasinda (zaman asimi, kopma) bir kez daha, daha uzun sureyle dener."""
        try:
            return self.session.get(url, timeout=timeout, verify=False, allow_redirects=True)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(2)
            return self.session.get(url, timeout=timeout * 2, verify=False, allow_redirects=True)

    def _record_error(self, url: str, kind: str, error: Exception) -> None:
        message = f"{kind}: {type(error).__name__}: {str(error)[:300]}"
        self.fetch_errors[url] = message
        logging.warning(f"{kind} hatası: {url} - {str(error)[:200]}")

    def _fetch(self, url: str) -> str:
        try:
            r = self._get(url, timeout=15)
            r.raise_for_status()
            return r.text
        except Exception as e:
            self._record_error(url, "Fetch", e)
            return ""

    def _links(self, html: str, base_url: str) -> List[str]:
        soup = BeautifulSoup(html, 'html.parser')
        links = []
        for tag in soup.find_all('a', href=True):
            href = tag['href']
            full = href if href.startswith('http') else urljoin(base_url, href)
            # Eski cdn belge adresi yeni content adresine cevrilir (ayni kimlik)
            full = current_document_url(urldefrag(full)[0].rstrip('/'))
            allowed, reason = self._link_decision(full, base_url)
            self.link_log.append((base_url, full, "alindi" if allowed else "atlandi", reason))
            if allowed:
                links.append(full)
                title = link_title(tag)
                if title and full not in self.link_titles:
                    self.link_titles[full] = title
        return list(set(links))

    @staticmethod
    def is_document_url(url: str) -> bool:
        lower_url = url.rstrip('/').lower()
        return lower_url.endswith(('.pdf', '.doc', '.docx')) or 'getfile' in lower_url or is_document_path(url)

    def _is_allowed_link(self, url: str, source_url: str) -> bool:
        return self._link_decision(url, source_url)[0]

    def _link_decision(self, url: str, source_url: str) -> Tuple[bool, str]:
        """Baglanti izlenecek mi, izlenmeyecekse neden. Neden tarama raporuna yazilir."""
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return False, "http_degil"

        normalized_url = url.rstrip('/')
        host = parsed.netloc.lower()
        searchable_text = f"{parsed.path}?{parsed.query}".lower()
        if normalized_url in self.seed_urls:
            return True, "baslangic_adresi"

        if self._is_excluded_by_rules(normalized_url, searchable_text):
            return False, "kural_disi (source_rules.json)"

        if any(keyword in searchable_text for keyword in self.exclude_keywords):
            return False, "dislanan_kelime"

        if self.is_document_url(url):
            if host in self.seed_hosts or host in self.allowed_document_hosts:
                return True, "belge"
            return False, "belge_sunucusu_izinli_degil"

        if host not in self.seed_hosts and host not in self.allowed_document_hosts:
            return False, "site_izinli_degil"

        if any(keyword in searchable_text for keyword in self.focus_keywords):
            return True, "odak_kelime"
        return False, "odak_kelime_yok"

    def _html_text(self, html: str) -> str:
        return html_text(html)

    def _html_title(self, html: str) -> str:
        return html_title(html)

    def _pdf_text(self, url: str) -> str:
        if not PDF_SUPPORT:
            return ""
        try:
            r = self._get(url, timeout=30)
            r.raise_for_status()
            doc = fitz.open(stream=r.content, filetype="pdf")
            return pdf_text_with_tables(doc, self.full_tables, self.side_names)[:MAX_TEXT_CHARS]
        except Exception as e:
            self._record_error(url, "PDF", e)
            return ""

    def _docx_text(self, url: str) -> str:
        if not DOCX_SUPPORT:
            return ""
        try:
            import io
            r = self._get(url, timeout=30)
            r.raise_for_status()
            doc = Document(io.BytesIO(r.content))
            return docx_text(doc, self.full_tables)[:MAX_TEXT_CHARS]
        except Exception as e:
            self._record_error(url, "DOCX", e)
            return ""

    def _sniffed_document_text(self, url: str) -> Tuple[str, str]:
        """Uzantisi olmayan belge adresi: PDF (%PDF), DOCX (PK) ya da sayfa olarak okunur."""
        try:
            r = self._get(url, timeout=30)
            r.raise_for_status()
        except Exception as e:
            self._record_error(url, "Belge", e)
            return "", "pdf"
        content = r.content
        if content[:4] == b"\xd0\xcf\x11\xe0":
            # Eski Office bicimi (.doc/.xls): okuyacak kutuphane yok; baytlar metin diye kaydedilmez
            self.fetch_errors[url] = "okunamayan_dosya: eski Office bicimi (.doc/.xls)"
            return "", "pdf"
        if content[:4] in (b"\x89PNG", b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe1"):
            self.fetch_errors[url] = "okunamayan_dosya: resim (PNG/JPEG)"
            return "", "resim"
        try:
            if content[:4] == b"%PDF" and PDF_SUPPORT:
                doc = fitz.open(stream=content, filetype="pdf")
                return pdf_text_with_tables(doc, self.full_tables, self.side_names)[:MAX_TEXT_CHARS], "pdf"
            if is_xlsx(content):
                if not self.full_tables:
                    self.fetch_errors[url] = "okunamayan_dosya: Excel (.xlsx), yalniz bolum_cek okur"
                    return "", "xlsx"
                text = xlsx_text(content)[:MAX_TEXT_CHARS]
                if not text:
                    self.fetch_errors[url] = "metin_yok: Excel dosyasinda hucre yok, icinde yalniz resim var"
                return text, "xlsx"
            if is_pptx(content):
                if not self.full_tables:
                    self.fetch_errors[url] = "okunamayan_dosya: PowerPoint (.pptx), yalniz bolum_cek okur"
                    return "", "pptx"
                return pptx_text(content)[:MAX_TEXT_CHARS], "pptx"
            if content[:2] == b"PK" and DOCX_SUPPORT:
                import io
                doc = Document(io.BytesIO(content))
                return docx_text(doc, self.full_tables)[:MAX_TEXT_CHARS], "docx"
        except Exception as e:
            self._record_error(url, "Belge", e)
            return "", "pdf"
        return self._html_text(r.text), "html"

    def process_url(self, url: str, category: str):
        url = current_document_url(urldefrag(url)[0].rstrip('/'))
        searchable_text = f"{urlparse(url).path}?{urlparse(url).query}".lower()
        if self._is_excluded_by_rules(url, searchable_text):
            return None
        if url in self.visited_urls:
            return None
        self.visited_urls.add(url)
        logging.info(f"İşleniyor: {url}")

        ct = ""
        try:
            ct = self.session.head(url, timeout=10, verify=False, allow_redirects=True)\
                     .headers.get('Content-Type', '').lower()
        except Exception:
            pass

        ul = url.lower()
        title = ""
        if 'application/pdf' in ct or ul.endswith('.pdf'):
            text, ctype = self._pdf_text(url), "pdf"
            title = self.link_titles.get(url, "")
        elif 'word' in ct or ul.endswith(('.doc', '.docx')):
            text, ctype = self._docx_text(url), "docx"
            title = self.link_titles.get(url, "")
        elif self.is_document_url(url) and 'text/html' not in ct:
            # content.duzce.edu.tr/file/<kimlik> gibi uzantisiz adres: tur dosyanin ilk baytlarindan
            text, ctype = self._sniffed_document_text(url)
            title = self.link_titles.get(url, "")
        else:
            html = self._fetch(url)
            if not html:
                self.failed_urls.append(url)
                return None
            text, ctype = self._html_text(html), "html"
            title = self._html_title(html)

        if not text or len(text) < 20:
            self.failed_urls.append(url)
            self.fetch_errors.setdefault(url, f"metin_yok: {ctype} dosyasindan metin cikmadi")
            return None
        if looks_binary(text):
            # Ikili dosyanin baytlari ya da yazi tipi bozuk PDF: bilgi tabanina girmez
            self.failed_urls.append(url)
            self.fetch_errors[url] = f"okunamayan_dosya: {ctype} olarak okunan metin anlamsiz karakterlerden olusuyor"
            return None

        h = self._hash(text)
        prev = self.previous_data.get(url)
        return {
            "url": url,
            "kategori": category,
            "icerik": text[:MAX_TEXT_CHARS],
            "baslik": title,
            "icerik_hash": h,
            "cekim_tarihi": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "durum": "basarili",
            "degisiklik": prev.get('icerik_hash') != h if prev else False,
            "icerik_tipi": ctype
        }

    def _crawl(self, url: str, category: str, depth: int, max_depth: int):
        if depth > max_depth:
            return
        result = self.process_url(url, category)
        if result:
            self.results.append(result)
        if not result or result.get('icerik_tipi') == 'html':
            html = self._fetch(url)
            if html:
                for link in self._links(html, url):
                    if link in self.visited_urls:
                        continue
                    if depth < max_depth:
                        time.sleep(0.2)
                        self._crawl(link, category, depth + 1, max_depth)
                    elif self.is_document_url(link):
                        # Son katmandaki sayfanin belgeleri de alinir (belgeden yeni baglanti cikmaz).
                        # Eskiden atlaniyordu: mevzuat listesi son katmana dusunce PDF'leri hic alinmiyordu.
                        time.sleep(0.2)
                        document = self.process_url(link, category)
                        if document:
                            self.results.append(document)
                    else:
                        self.link_log.append((url, link, "atlandi", "derinlik_siniri"))

    def crawl_all(self, max_depth: int = 2):
        logging.info(f"🚀 Crawler başlatıldı. Derinlik: {max_depth}")
        for category, urls in self.config.items():
            for url in urls:
                self._crawl(url, category, 0, max_depth)

    def retry_moved_documents(self) -> None:
        """Hicbir sayfanin artik baglanti vermedigi eski cdn belgelerini yeni content adresinden dener.

        Belgeler cdn.duzce.edu.tr'den content.duzce.edu.tr'ye ayni kimlikle tasindi. Eski kayitlarin
        bir kismina yeni sayfalardan ulasilamayabilir; adresleri cevrilerek dogrudan indirilir.
        "#bolum" iceren adresler elle yazilmis ek kaynaklardir (supplemental_sources.json), indirilmez.
        """
        fresh = {source_key(record["url"]) for record in self.results}
        for url, previous in self.previous_data.items():
            if "#" in url or urlparse(url).netloc.lower() != OLD_CDN_HOST or source_key(url) in fresh:
                continue
            new_url = current_document_url(url)
            if new_url == url or new_url in self.visited_urls:
                continue
            time.sleep(0.2)
            record = self.process_url(new_url, previous.get("kategori", "merkezi_mevzuat"))
            if record:
                record["eski_url"] = url
                self.results.append(record)
                fresh.add(source_key(new_url))
            elif new_url in self.fetch_errors:
                self.fetch_errors[url] = f"yeni adres de alinamadi ({new_url}): {self.fetch_errors[new_url]}"

    def keep_previous_records(self) -> None:
        """Bu taramada alinamayan ya da artik bulunamayan eski kayitlari korur.

        Eskiden bir belge alinamayinca (sunucu cevap vermedi, adres degisti) bilgi tabanindan
        sessizce dusuyordu: 23 Aralik'taki taramada 180 kayit 69'a indi. Artik eski kayit
        "durum": "onceki_kayit" ve nedeniyle birlikte kalir; tarama raporunda listelenir.
        """
        # Eski cdn ve yeni content adresi ayni kimligi tasiyorsa ayni belgedir: eski kayit
        # tutulmaz, yeni tam metin yerini alir.
        fresh = {source_key(record["url"]) for record in self.results}
        for url, previous in self.previous_data.items():
            if source_key(url) in fresh:
                continue
            record = dict(previous)
            record["durum"] = "onceki_kayit"
            record["korunma_nedeni"] = self.fetch_errors.get(url) or (
                "alinamadi" if url in self.visited_urls else "bulunamadi: bu taramada hicbir sayfa bu adrese baglanti vermedi"
            )
            self.kept_records.append(record)

    def save(self, keep_missing: bool = True):
        self.retry_moved_documents()
        if keep_missing:
            self.keep_previous_records()
        records = self.results + self.kept_records
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        logging.info(f"✅ {len(records)} kayıt ({len(self.results)} yeni, {len(self.kept_records)} önceki) → {OUTPUT_FILE}")
        self.write_report()

    def report_markdown(self) -> str:
        lines = ["# Tarama raporu", "", f"Tarih: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ""]
        stats = self.stats()
        lines += [
            "| | sayi |", "|---|---|",
            f"| Onceki tarama | {len(self.previous_data)} |",
            f"| Bu taramada alinan | {stats['toplam']} (PDF {stats['pdf']}) |",
            f"| Alinamadigi ya da bulunamadigi icin onceki haliyle korunan | {stats['korunan']} |",
            f"| Alinamayan adres | {len(self.fetch_errors)} |", "",
        ]
        decisions = Counter((urlparse(link).netloc.lower(), decision, reason) for _, link, decision, reason in self.link_log)
        lines += ["## Bulunan baglantilar (site, karar, neden)", "", "| site | karar | neden | sayi |", "|---|---|---|---|"]
        for (host, decision, reason), count in sorted(decisions.items(), key=lambda item: (-item[1], item[0])):
            lines.append(f"| {host} | {decision} | {reason} | {count} |")
        skipped_documents = sorted({(link, reason, source) for source, link, decision, reason in self.link_log
                                    if decision == "atlandi" and self.is_document_url(link)})
        lines += ["", f"## Atlanan belge baglantilari ({len(skipped_documents)})", ""]
        lines += [f"- {link} ({reason}; bulundugu sayfa: {source})" for link, reason, source in skipped_documents[:200]]
        lines += ["", f"## Alinamayan adresler ({len(self.fetch_errors)})", ""]
        lines += [f"- {url}: {error}" for url, error in sorted(self.fetch_errors.items())]
        by_reason = Counter(record["korunma_nedeni"].split(":")[0] for record in self.kept_records)
        lines += ["", f"## Onceki haliyle korunan kayitlar ({len(self.kept_records)})", ""]
        lines += [f"- {reason}: {count}" for reason, count in by_reason.most_common()]
        lines += [f"- {record['url']} ({record['korunma_nedeni'][:120]})" for record in self.kept_records[:300]]
        return "\n".join(lines) + "\n"

    def write_report(self) -> None:
        os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
        with open(REPORT_FILE, 'w', encoding='utf-8') as f:
            f.write(self.report_markdown())
        logging.info(f"Tarama raporu → {REPORT_FILE}")

    def stats(self) -> Dict:
        return {
            "toplam": len(self.results),
            "basarisiz": len(self.failed_urls),
            "pdf": len([r for r in self.results if r.get('icerik_tipi') == 'pdf']),
            "degisen": len([r for r in self.results if r.get('degisiklik')]),
            "korunan": len(self.kept_records),
            "onceki": len(self.previous_data),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--drop-missing", action="store_true",
                        help="alinamayan/bulunamayan eski kayitlari koruma (varsayilan: korunur)")
    args = parser.parse_args()

    c = AdvancedUniversityCrawler()
    c.crawl_all(max_depth=args.max_depth)
    c.save(keep_missing=not args.drop_missing)
    print(json.dumps(c.stats(), ensure_ascii=False))
