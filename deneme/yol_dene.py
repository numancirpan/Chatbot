"""Gecici deneme 2 (main'e birlesmez): 1 Kasim 2026'dan sonraki duyurularin yapisi. Yalniz okur.

Duyuru metni ve kisi adi KAYDEDILMEZ; yalniz sayilar, tarihler ve baglanti turleri yazilir. robots.txt'ye uyulur.
"""
import json
import re
import sys
from pathlib import Path
from urllib.parse import urljoin, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import urllib3
from bs4 import BeautifulSoup

from pipeline.veri_guvenlik import UniversitySession

urllib3.disable_warnings()
OUT = Path("sonuc")
OUT.mkdir(exist_ok=True)
SITES = ["mf", "bm.mf", "mm.mf", "endustri.mf", "eem.mf", "mekatronik.mf", "im.mf", "biyomedikal.mf", "cevre.mf"]
SINCE = "2026-11-01"
EXTRA = ["https://im.mf.duzce.edu.tr/duyuru/bd7d/x", "https://mf.duzce.edu.tr/duyuru/51d6/x", "https://bm.mf.duzce.edu.tr/duyuru/0c11/x",
         "https://cevre.mf.duzce.edu.tr/duyuru/bea3/x", "https://cevre.mf.duzce.edu.tr/duyuru/0000/yok"]
NAME = re.compile(r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]+(?: [A-ZÇĞİÖŞÜ][a-zçğıöşü]+)? [A-ZÇĞİÖŞÜ]{2,}\b|\b[A-ZÇĞİÖŞÜ]{3,} [A-ZÇĞİÖŞÜ*]{3,}\b")
session = UniversitySession()
# pipeline/crawler.py'nin gonderdigi ad; ikinci denemede unutulunca (python-requests) hicbir site acilmadi
session.headers.update({"User-Agent": "Mozilla/5.0", "Accept-Language": "tr-TR,tr;q=0.9"})
rows = []


def fetch(url):
    try:
        return session.get(url, timeout=(10, 20), verify=False)
    except Exception as exc:
        rows.append({"adres": url, "hata": f"{type(exc).__name__}: {str(exc)[:160]}"})


def look(url, title="", listed=""):
    r = fetch(url)
    if r is None:
        return
    row = {"adres": url, "kod": r.status_code, "baslik": title, "liste_tarihi": listed}
    art = BeautifulSoup(r.text, "html.parser").find("article")
    if art is not None:
        text = art.get_text("\n", strip=True)
        cells = [c.get_text(" ", strip=True) for c in art.find_all(["td", "li", "p"])]
        row.update(
            sayfa_tarihi=[t.get("datetime") for t in art.find_all("time")][:1], karakter=len(text), tablo=len(art.find_all("table")),
            ogrenci_no=len(re.findall(r"(?<!\d)\d{9,12}(?!\d)", text)), ad_gibi_hucre=sum(bool(NAME.fullmatch(c)) for c in cells),
            resim=len(art.find_all("img")),
            ek=[urlparse(urljoin(url, a["href"])).netloc for a in art.find_all("a", href=True)][:8])
    rows.append(row)


for site in SITES:
    base = f"https://{site}.duzce.edu.tr"
    r = fetch(f"{base}/duyurular")
    if r is None:
        continue
    seen = {}
    for li in BeautifulSoup(r.text, "html.parser").select("main li"):
        a, t = li.find("a", href=re.compile("^/duyuru/")), li.find("time")
        if a and t and t.get("datetime", "") >= SINCE:
            seen[a["href"]] = (a.get_text(" ", strip=True), t["datetime"])
    for href, (title, listed) in seen.items():
        look(base + href, title, listed)
for url in EXTRA:
    look(url)
import requests  # noqa: E402
try:  # tani: ayni makineden, adini belirtmeyen istekle robots.txt
    r = requests.get("https://cevre.mf.duzce.edu.tr/robots.txt", timeout=15, verify=False)
    rows.append({"adres": "tani: varsayilan ad", "kod": r.status_code, "uzunluk": len(r.text)})
except Exception as exc:
    rows.append({"adres": "tani: varsayilan ad", "hata": f"{type(exc).__name__}: {str(exc)[:160]}"})
(OUT / "ozet.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
