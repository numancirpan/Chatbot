"""Gecici deneme (main'e birlesmez): bolum sitelerine bu makineden ulasiliyor mu?

Yalniz okur. Alan adi ve robots.txt denetimi pipeline/veri_guvenlik.py'den gelir, istekler arasi en az 1 sn.
Sonuc: sonuc/ozet.json ve duyuru listelerinin <main> bolumu (kisi listesi tasiyabilecek duyuru metni yazilmaz).
"""
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import urllib3
from bs4 import BeautifulSoup

from pipeline.veri_guvenlik import UniversitySession

urllib3.disable_warnings()
OUT = Path("sonuc")
OUT.mkdir(exist_ok=True)
SITES = ["mf", "bm.mf", "mm.mf", "endustri.mf", "eem.mf", "mekatronik.mf", "im.mf", "biyomedikal.mf", "cevre.mf", "ogrenciisleri"]
FILES = [
    "https://content.duzce.edu.tr/file/d41a03a0-d89e-443b-a674-d8fd2d379b49",
    "https://content.duzce.edu.tr/file/c65d148e-6eb1-44f8-8d90-cbc0f7f34fc6",
]
LIMIT = 400_000
session = UniversitySession()
session.headers.update({"User-Agent": "Mozilla/5.0", "Accept-Language": "tr-TR,tr;q=0.9"})
rows = []


def get(url):
    row = {"adres": url}
    start = time.monotonic()
    body = b""
    try:
        with session.get(url, timeout=(10, 20), verify=False, stream=True) as r:
            row["ilk_yanit_sn"] = round(time.monotonic() - start, 2)
            for part in r.iter_content(16_384):
                body += part
                if len(body) >= LIMIT:
                    row["kesildi"] = True
                    break
            row.update(kod=r.status_code, son_adres=r.url, tur=r.headers.get("Content-Type"), bayt=len(body),
                       etag=r.headers.get("ETag"), degisme=r.headers.get("Last-Modified"),
                       onbellek=r.headers.get("Cache-Control"), sunucu=r.headers.get("Server"))
    except Exception as exc:
        row["hata"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    row["toplam_sn"] = round(time.monotonic() - start, 2)
    rows.append(row)
    print(json.dumps(row, ensure_ascii=False))
    return body if row.get("kod") == 200 else b""


for site in SITES:
    base = f"https://{site}.duzce.edu.tr"
    html = get(f"{base}/duyurular")
    if not html:
        continue
    main = BeautifulSoup(html, "html.parser").find("main")
    (OUT / f"liste-{site}.html").write_text(str(main), encoding="utf-8")
    links = list(dict.fromkeys(urljoin(base, a["href"]) for a in (main or []) and main.find_all("a", href=re.compile("/duyuru/"))))
    rows[-1]["duyuru_sayisi"] = len(links)
    if links:
        page = get(links[0])
        article = BeautifulSoup(page, "html.parser").find("article")
        if article:
            rows[-1].update(
                zaman=[t.get("datetime") or t.get_text(strip=True) for t in article.find_all("time")],
                metin_uzunlugu=len(article.get_text(" ", strip=True)),
                resim=len(article.find_all("img")),
                baglanti_siteleri=sorted({urlparse(urljoin(base, a["href"])).netloc for a in article.find_all("a", href=True)}),
            )
for url in FILES:
    get(url)
(OUT / "ozet.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
