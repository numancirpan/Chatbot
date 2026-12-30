"""Deneme (main'e birlesmez): bir fakultenin ve bolumlerinin sitelerindeki ogrenci sayfalarini listeler.

    python deneme/dokum.py if sonuc/if.json

Yalniz HTML sayfalari okunur, dosyalarin icine bakilmaz (adi ve adresi yazilir). robots.txt'ye uyulur, istekler
arasinda en az bir saniye beklenir (pipeline/veri_guvenlik.py). Kisi listesi tasiyan sayfanin metni ve ekleri yazilmaz.
"""
import json, re, sys, time
from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import requests
from bs4 import BeautifulSoup
from core.text import normalize_text
from pipeline.crawler import html_text, html_title
from pipeline.duyuru_tara import PageChanged, _clean, parse_listing, person_list
from pipeline.veri_guvenlik import UniversitySession, allowed_url

requests.packages.urllib3.disable_warnings()
SKIP = re.compile(
    r"kalite|misyon|vizyon|deger|toplumsal|kultur|tarih-ve|kurul|komisyon|organizasyon|gorev-tanim|gorevlendir|personel|mesaj|"
    r"rapor(u|lari)?$|anket|c-kontrol|hassas|hizmet-stand|envanter|risk|surec-kart|kimlik|37-m|isbirli|sbirli|bulten|"
    r"stratejik|akreditasyon|paydas|lisansustu|yuksek-lisans|doktora|faaliyet|laboratuvar|dekan|foto|galeri|sergi|"
    r"baskan|gorusme-gun|ofis-saat|kararlari|surdurul|degisim-yonetim|tanitim-film|^cevre$|^saglik$|^egitim$")
WANT = re.compile(
    r"staj|meslek|uygulama|final|butunleme|sinav|ders|bitirme|mezun|yaz okul|muafiyet|azami|kayit|cap\b|cift|yandal|"
    r"formasyon|danisman|harc|intibak|secmeli|proje|isyeri|hazirlik|intorn|akademik takvim")
DROP = re.compile(r"sonuc|kabul edilen|listesi|listeleri|kalanlar|sertifika|gerceklestir|toren|soylesi|gezi|kutla|asil|yedek|juri")
SINCE = "2026-05-15"
MAX_PAGES = 90
session = UniversitySession()
session.headers.update({"User-Agent": "Mozilla/5.0", "Accept-Language": "tr-TR,tr;q=0.9"})


def get(url):
    for attempt in range(2):
        try:
            r = session.get(url, timeout=(10, 25), verify=False)
            r.raise_for_status()
            r.encoding = "utf-8"
            return r.text
        except requests.RequestException as exc:
            error = f"{type(exc).__name__}: {str(exc)[:150]}"
            if "izin" in error or "404" in error:
                break
            time.sleep(3)
    return error, None


def norm(base, href):
    url = urldefrag(urljoin(base, (href or "").strip()))[0]
    return re.sub(r"^http://(?=[^/]*duzce\.edu\.tr)", "https://", url)


def key(url):
    p = urlparse(url)
    m = re.match(r"^/(sayfa|duyuru)/([0-9a-zA-Z]+)", p.path)
    return (p.netloc, m.group(1), m.group(2).lower()) if m else (p.netloc, p.path)


def anchors(node, base):
    seen, out = set(), []
    for a in node.find_all("a", href=True):
        url = norm(base, a["href"])
        if urlparse(url).scheme == "https" and url not in seen:
            seen.add(url)
            out.append([_clean(a.get_text(" "))[:200], url])
    return out


def slug(url):
    return urlparse(url).path.rstrip("/").rsplit("/", 1)[-1].lower()


def page(url):
    html = get(url)
    if isinstance(html, tuple):
        return {"url": url, "hata": html[0]}
    soup = BeautifulSoup(html, "html.parser")
    art = soup.find("article") or soup.find("main") or soup
    day = art.find("time")
    text = html_text(html)
    lines = [l for l in (_clean(x) for x in art.get_text("\n").splitlines()) if l]
    if person_list(lines):
        return {"url": url, "baslik": html_title(html), "kisi_listesi": True}
    tables = [[[_clean(c.get_text(" ")) for c in tr.find_all(["td", "th"])] for tr in t.find_all("tr")] for t in art.find_all("table")]
    return {"url": url, "baslik": html_title(html), "guncelleme": (day.get("datetime") or _clean(day.get_text())) if day else "",
            "metin": text[:40000], "ekler": anchors(art, url), **({"tablolar": tables} if tables else {})}


def site(host):
    base = f"https://{host}"
    home = get(base + "/")
    if isinstance(home, tuple):
        return {"site": host, "hata": home[0]}, []
    menu = anchors(BeautifulSoup(home, "html.parser"), base + "/")
    result = {"site": host, "baslik": html_title(home), "menu": menu, "sayfalar": [], "duyurular": []}
    queue = [(u, n) for n, u in menu if urlparse(u).netloc == host and "/sayfa/" in u]
    done = set()
    while queue and len(result["sayfalar"]) < MAX_PAGES:
        url, name = queue.pop(0)
        if key(url) in done or SKIP.search(slug(url)):
            continue
        done.add(key(url))
        record = page(url)
        record["menu_adi"] = name
        result["sayfalar"].append(record)
        for n, u in record.get("ekler", []):  # sayfanin baglandigi ic sayfa
            if urlparse(u).netloc == host and "/sayfa/" in u and key(u) not in done:
                queue.append((u, n))
    items = []
    for no in (1, 2, 3):
        html = get(f"{base}/duyurular" + (f"?sayfa={no}" if no > 1 else ""))
        if isinstance(html, tuple):
            break
        try:
            rows = parse_listing(html, base)
        except PageChanged:
            break
        new = [r for r in rows if r["kod"] not in {i["kod"] for i in items}]
        items += new
        if not new or min(r["yayin"] for r in rows) < SINCE:
            break
    for item in items:
        t = normalize_text(item["baslik"])
        item["alindi"] = item["yayin"] >= SINCE and bool(WANT.search(t)) and not DROP.search(t)
        if item["alindi"]:
            item.update({k: v for k, v in page(item["adres"]).items() if k != "url"})
    result["duyurular"] = items
    return result, menu


def main():
    code, out = sys.argv[1], Path(sys.argv[2])
    faculty = f"{code}.duzce.edu.tr"
    first, menu = site(faculty)
    hosts = []
    pool = menu + [e for s in first.get("sayfalar", []) for e in s.get("ekler", [])]
    for _, u in pool:
        h = urlparse(u).netloc.lower()
        if h.endswith("." + faculty) and h not in hosts and allowed_url(f"https://{h}/"):
            hosts.append(h)
    data = {"fakulte": faculty, "siteler": [first]}
    for h in hosts:
        data["siteler"].append(site(h)[0])
        print(h, len(data["siteler"][-1].get("sayfalar", [])), data["siteler"][-1].get("hata", ""), flush=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
