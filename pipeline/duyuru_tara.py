"""Bolum sitelerinin duyurularini okur ve tek bir JSON dosyasinda guncel tutar (her sabah, GitHub Actions).

    python pipeline/duyuru_tara.py duyurular.json

Tek tarayici butun siteleri gezer (data/duyuru_siteleri.json); siteler ayni sayfa kalibini kullanir. Sonuc
"duyuru-verisi" dalina yazilir (.github/workflows/duyuru-tarama.yml), sunucu oradan alir (core/duyurular.py):
yeni duyuru icin imaj derlemek ya da yayin yapmak gerekmez. Dil modeli kullanilmaz.

Neye bakar:
- Yeni duyuru: listede olup dosyada olmayan. Kimlik site + koddur (/duyuru/7c69/...); adresin geri kalani
  basliktan uretildigi icin baslik degisince degisir ("Revize 28.12.2026" gibi).
- Guncellenen duyuru: listedeki tarih yayin tarihidir ve guncellemede DEGISMEZ; guncelleme tarihi duyurunun
  kendi sayfasindadir. 30 Aralik 2026'da 45 duyurunun 14'u, 16 sinav programinin 10'u sonradan degismisti.
  Bu yuzden son REREAD_DAYS gunun duyurulari her sabah yeniden acilir.
- Kaldirilan duyuru: listenin kapsadigi tarihlerde olup listede artik gorunmeyen. Dosyadan cikar.

Neyi almaz:
- Ekteki dosyalarin icini: belge sunucusu (content.duzce.edu.tr) GitHub'dan acilmiyor. Dosyanin yalniz adi ve
  baglantisi gelir; yanlis okunan bir sinav tablosu da boylece kendiliginden canliya cikamaz.
- Kisi listesi tasiyan metni (person_list): o duyurunun basligi ve baglantisi gorunur, metni hic yazilmaz.

Site acilmazsa o sitenin eski duyurulari durur ve hata dosyaya yazilir; oteki siteler etkilenmez.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.sabah_istegi import read_this_round, second_round  # noqa: E402
from pipeline.veri_guvenlik import UniversitySession, allowed_url  # noqa: E402

SITES_FILE = ROOT / "data" / "duyuru_siteleri.json"
VERSION = 1
KEEP_DAYS = 180  # bundan eski duyuru tutulmaz
REREAD_DAYS = 60  # bundan yeni duyurular her taramada yeniden acilir (guncellenmis olabilir)
FRESH_HOURS = 6  # bu kadar once basariyla okunmus site yeniden okunmaz (ayni turun ikinci denemesi)
MAX_TEXT = 8_000
MAX_LINKS = 10
TIMEOUT = (10, 20)

_CODE = re.compile(r"^/duyuru/([0-9a-z]+)(?:/|$)")
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NEW_TAB = re.compile(r"\s*\(yeni sekmede açılır\)")
_STUDENT_NUMBER = re.compile(r"(?<!\d)\d{9,12}(?!\d)")
# "Ayşe YILMAZ", "AYŞE NUR YILMAZ", "A*** Y***": satirin tamami bir ad ise kisi listesi satiridir
_NAME_LINE = re.compile(
    r"^(?:\d{1,3}[.)\s-]+)?(?:[A-ZÇĞİÖŞÜ][a-zçğıöşü*]+|[A-ZÇĞİÖŞÜ][A-ZÇĞİÖŞÜ*]+)"
    r"(?: (?:[A-ZÇĞİÖŞÜ][a-zçğıöşü*]+|[A-ZÇĞİÖŞÜ][A-ZÇĞİÖŞÜ*]+))? [A-ZÇĞİÖŞÜ][A-ZÇĞİÖŞÜ*]+$"
)
PERSON_ROWS = 5  # bu kadar ad satiri ya da ogrenci numarasi varsa metin kisi listesi sayilir


class PageChanged(ValueError):
    """Sayfa beklenen kalipta degil: site tasarimi degismis olabilir. Bos liste "duyuru yok" sayilmaz."""


def load_sites(path: Path = SITES_FILE) -> List[Dict]:
    return json.loads(path.read_text(encoding="utf-8"))["siteler"]


def _clean(text: str) -> str:
    return " ".join(text.replace("\ufeff", " ").split())


def parse_listing(html: str, base: str) -> List[Dict]:
    """/duyurular sayfasindaki duyurular: kod, adres, baslik, yayin tarihi. Ustteki uc kart listede de vardir."""
    main = BeautifulSoup(html, "html.parser").find("main")
    found: Dict[str, Dict] = {}
    for item in main.find_all("li") if main else []:
        link, day = item.find("a", href=_CODE), item.find("time")
        if not link or not day or not _DAY.match(day.get("datetime") or ""):
            continue
        for hidden in link.find_all(class_="sr-only"):  # ekran okuyucu icin yazilan "24 Aralık 2026: "
            hidden.decompose()
        code, title = _CODE.match(link["href"]).group(1), _clean(link.get_text(" "))
        # Kartta uzun baslik "…" ile kesilir; listedeki tam hali sonra gelir ve onun yerine gecer.
        if title and (code not in found or found[code]["baslik"].endswith("…")):
            found[code] = {"kod": code, "adres": urljoin(base, link["href"]), "baslik": title, "yayin": day["datetime"]}
    if not found:
        raise PageChanged("duyuru listesi bulunamadi; sayfanin kalibi degismis olabilir")
    return list(found.values())


def person_list(lines: List[str]) -> bool:
    """Metin ogrenci listesi mi (not, grup, sonuc listesi)? Tek tek gecen hoca adlari liste sayilmaz."""
    names = sum(bool(_NAME_LINE.match(line)) for line in lines)
    return max(names, len(_STUDENT_NUMBER.findall("\n".join(lines)))) >= PERSON_ROWS


def parse_detail(html: str, url: str) -> Dict:
    """Duyurunun kendi sayfasi: guncelleme tarihi, metin, ekler."""
    article = BeautifulSoup(html, "html.parser").find("article")
    if article is None:
        raise PageChanged("duyuru metni bulunamadi")
    # Site, baglantilarin icine ekran okuyucu icin gizli "(yeni sekmede açılır)" yazar; metnin parcasi degildir.
    for hidden in article.find_all(class_="sr-only"):
        hidden.decompose()
    for text in article.find_all(string=_NEW_TAB):
        text.replace_with(_NEW_TAB.sub("", text))
    day = article.find("time")
    updated = (day.get("datetime") or "") if day else ""
    heading = article.find(["h1", "h2"])
    title = _clean(heading.get_text(" ")) if heading else ""
    links = []
    for anchor in article.find_all("a", href=True):
        target = urljoin(url, anchor["href"].strip())
        if urlparse(target).scheme == "https" and target not in {link["adres"] for link in links}:
            links.append({"ad": _clean(anchor.get_text(" "))[:200] or "Bağlantı", "adres": target})
    for used in (day, heading):
        if used:
            used.decompose()
    for br in article.find_all("br"):
        br.replace_with("\n")
    for block in article.find_all(["p", "li", "td", "th", "div", "h3", "h4"]):
        block.append("\n")
    lines = [line for line in (_clean(raw) for raw in article.get_text("").splitlines()) if line]
    private = person_list(lines)
    return {
        "baslik": title,
        "guncelleme": updated if _DAY.match(updated) else "",
        "metin": "" if private else "\n".join(lines)[:MAX_TEXT],
        "ekler": links[:MAX_LINKS],
        **({"kisi_listesi": True} if private else {}),
    }


def _get(session: requests.Session, url: str) -> requests.Response:
    # Sertifika zinciri eksik siteler var; pipeline/crawler.py de dogrulamadan okur. Gonderilen gizli bir sey yok.
    response = session.get(url, timeout=TIMEOUT, verify=False)
    response.raise_for_status()
    response.encoding = "utf-8"
    return response


def _with_detail(item: Dict, session: requests.Session, old: Optional[Dict], now: str) -> Dict:
    """Listedeki duyuruya sayfasinin bilgilerini ekler. Sayfa okunamazsa eldeki eski hali, o da yoksa baslik kalir."""
    try:
        detail = parse_detail(_get(session, item["adres"]).text, item["adres"])
    except (requests.RequestException, PageChanged) as exc:
        print(f"  UYARI sayfasi okunamadi: {item['adres']} ({type(exc).__name__})")
        kept = {key: old[key] for key in ("metin", "ekler", "guncelleme", "kisi_listesi") if key in old} if old else {}
        return {"metin": "", "ekler": [], "guncelleme": item["yayin"], **kept, **item}
    title = detail.pop("baslik") or item["baslik"]
    return {**item, **detail, "baslik": title, "guncelleme": max(detail["guncelleme"], item["yayin"])}


def scan_site(site: Dict, known: List[Dict], session: requests.Session, now: datetime) -> List[Dict]:
    """Bir sitenin guncel duyurulari. known: ayni sitenin onceki taramadaki duyurulari."""
    base, stamp = f"https://{site['site']}", now.isoformat(timespec="seconds")
    oldest_kept = (now.date() - timedelta(days=KEEP_DAYS)).isoformat()
    reread_from = (now.date() - timedelta(days=REREAD_DAYS)).isoformat()
    listed = parse_listing(_get(session, f"{base}/duyurular").text, base)
    before = {item["kod"]: item for item in known}
    # Yalniz ilk sayfa okunur. Sabitlenen eski duyuru (Mekatronik'te 2022 tarihli) sayfanin en eski gununu
    # oldugundan eski gosterir; bu yuzden son satirlardan degil, tutulan tarih araligindan bakilir.
    recent = [item for item in listed if item["yayin"] >= oldest_kept]
    result = []
    for item in recent:
        old = before.get(item["kod"])
        if old and item["yayin"] < reread_from and max(old["guncelleme"], old["yayin"]) < reread_from:
            result.append({**old, **item, "baslik": old["baslik"]})
            continue
        new = _with_detail(item, session, old, stamp)
        changed = old is None or any(new.get(key) != old.get(key) for key in ("baslik", "metin", "ekler", "guncelleme"))
        new["ilk_gorulme"] = old["ilk_gorulme"] if old else stamp
        new["son_degisme"] = stamp if changed else old["son_degisme"]
        result.append(new)
    # Ikinci sayfaya dusmus eskiler durur; listenin kapsadigi gunlerde olup listede olmayan kaldirilmistir.
    if recent:
        codes, first_day = {item["kod"] for item in recent}, min(item["yayin"] for item in recent)
        result += [item for item in known if item["kod"] not in codes and oldest_kept <= item["yayin"] <= first_day]
    return sorted(result, key=lambda item: (item["yayin"], item["guncelleme"]), reverse=True)


def _fresh(state: Dict, now: datetime) -> bool:
    read = state.get("son_okuma")
    if second_round(now) and not read_this_round(read or "", now):
        return False  # final haftasinda sabah okunan site ogleden sonra yeniden okunur
    return bool(read) and now - datetime.fromisoformat(read) < timedelta(hours=FRESH_HOURS)


def scan(sites: List[Dict], previous: Dict, session: requests.Session, now: datetime, force: bool = False) -> Dict:
    """Butun siteler. Donus: yeni dosyanin icerigi; siteler[i]["hata"] doluysa o site bu taramada okunamadi."""
    old_states = {state["site"]: state for state in previous.get("siteler", [])}
    states = []
    for site in sites:
        old = old_states.get(site["site"], {})
        state = {**site, "son_okuma": old.get("son_okuma", ""), "hata": "", "duyurular": old.get("duyurular", [])}
        states.append(state)
        if not force and not old.get("hata") and _fresh(old, now):
            print(f"{site['ad']}: az once okundu, atlandi")
            continue
        try:
            state["duyurular"] = scan_site(site, state["duyurular"], session, now)
            state["son_okuma"] = now.isoformat(timespec="seconds")
        except (requests.RequestException, PageChanged) as exc:
            state["hata"] = f"{type(exc).__name__}: {exc}"[:300]
        print(f"{site['ad']}: {len(state['duyurular'])} duyuru {state['hata']}")
    return {"surum": VERSION, "tarama": now.isoformat(timespec="seconds"), "siteler": states}


def report(previous: Dict, current: Dict) -> str:
    """Taramanin ozeti (Actions ozet sayfasi): yeni, guncellenen, kaldirilan duyurular ve okunamayan siteler."""
    def by_key(data: Dict) -> Dict:
        return {(s["site"], i["kod"]): (s["ad"], i) for s in data.get("siteler", []) for i in s["duyurular"]}

    old, new = by_key(previous), by_key(current)
    groups = {
        "Yeni": [new[key] for key in new if key not in old],
        "Güncellenen": [new[key] for key in new if key in old and new[key][1].get("son_degisme") != old[key][1].get("son_degisme")],
        "Listeden çıkan": [old[key] for key in old if key not in new],
    }
    lines = ["## Duyuru taraması", ""]
    lines += [f"- **Okunamadı:** {s['ad']} ({s['hata']})" for s in current["siteler"] if s["hata"]]
    for name, items in groups.items():
        lines += ["", f"### {name}: {len(items)}", ""]
        lines += [f"- {unit}: [{item['baslik'].replace('[', '(').replace(']', ')')}]({item['adres']})" for unit, item in items]
    return "\n".join(lines) + "\n"


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dosya", type=Path, help="guncellenecek JSON dosyasi (yoksa olusturulur)")
    parser.add_argument("--ozet", type=Path, help="degisikliklerin eklenecegi Markdown dosyasi")
    parser.add_argument("--hepsi", action="store_true", help="az once okunmus siteleri de yeniden oku")
    args = parser.parse_args(argv)
    sites = load_sites()
    closed = [site["site"] for site in sites if not allowed_url(f"https://{site['site']}/duyurular")]
    if closed:
        print(f"DURDU: izinli olmayan site: {', '.join(closed)}")
        return 2
    previous = json.loads(args.dosya.read_text(encoding="utf-8")) if args.dosya.exists() else {}
    session = UniversitySession()
    session.headers.update({"User-Agent": "Mozilla/5.0", "Accept-Language": "tr-TR,tr;q=0.9"})
    requests.packages.urllib3.disable_warnings()
    current = scan(sites, previous, session, datetime.now(timezone.utc), force=args.hepsi)
    args.dosya.write_text(json.dumps(current, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    if args.ozet:
        with args.ozet.open("a", encoding="utf-8") as output:
            output.write(report(previous, current))
    # 1: en az bir site okunamadi. Dosya yine yazildi; is akisi bir saat sonra yeniden dener.
    return 1 if any(site["hata"] for site in current["siteler"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
