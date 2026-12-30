"""Bolum kaynagi cekerken iki sinir: yalniz universitenin herkese acik sayfalari ve robots.txt.

Kaynak listesi GitHub'dan geldigi ve cekme isi kendiliginden calisabildigi icin (tests/hakem_bekci.py) listeye
guvenilmez: adresler hem listede (check_departments) hem her istekte (UniversitySession, yonlendirmeler dahil)
denetlenir. Liste yalniz veridir; icinden komut, dosya yolu ya da baska site calistirilamaz.
"""

from __future__ import annotations

import re
import time
from typing import Callable, Dict, List, Optional
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

UNIVERSITY_HOST = "duzce.edu.tr"
# Ders bilgi sistemi robots.txt ile kapali; otekiler giris isteyen sistemler.
CLOSED_HOSTS = {f"{name}.{UNIVERSITY_HOST}" for name in ("ebs", "bbs", "obs", "ebys", "uzem", "eposta", "mail")}
ROBOT_NAME = "Mozilla/5.0"  # pipeline/crawler.py'nin gonderdigi ad
DELAY = 1.0  # iki istek arasi en az saniye
MAX_DEPARTMENTS = 100  # 14 fakultenin bolumleri ve fakultelerin ortak belgeleri; sinir bozuk listeye karsidir
MAX_SOURCES = 200

_UNIT = re.compile(r"^[a-z][a-z_]{2,60}$")
_PLAIN = re.compile(r"^[^\x00-\x1f<>`|]{1,200}$")
_DEPARTMENT_FIELDS = {"ad", "fakulte", "site", "ders_kodlari", "soruda", "durum", "kaynaklar"}
_SOURCE_FIELDS = {"adres", "baslik", "konu", "donem", "yan_yana", "bekliyor", "elle"}


def allowed_url(url: str) -> bool:
    """https, universitenin alan adi, kullanici adi ve port yok, kapali sistem degil."""
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    return (
        parsed.scheme == "https"
        and (host == UNIVERSITY_HOST or host.endswith(f".{UNIVERSITY_HOST}"))
        and host not in CLOSED_HOSTS
        and port in (None, 443)
        and parsed.username is None
        and parsed.password is None
        and not re.search(r"[\s\\]", url)
    )


def _plain_texts(value) -> bool:
    values = value if isinstance(value, list) else [value]
    return all(isinstance(item, str) and _PLAIN.match(item) for item in values)


def check_departments(departments) -> List[str]:
    """Kaynak listesindeki sorunlar; bos liste = cekilebilir."""
    if not isinstance(departments, dict) or not departments or len(departments) > MAX_DEPARTMENTS:
        return ["bolum listesi bos, bozuk ya da cok uzun"]
    problems = []
    for unit, info in departments.items():
        if not isinstance(unit, str) or not _UNIT.match(unit) or not isinstance(info, dict):
            problems.append(f"gecersiz bolum adi: {str(unit)[:60]!r}")
            continue
        sources = info.get("kaynaklar")
        if set(info) - _DEPARTMENT_FIELDS or not _plain_texts([v for k, v in info.items() if k != "kaynaklar" and isinstance(v, str)]):
            problems.append(f"{unit}: taninmayan alan ya da gecersiz metin")
        if not isinstance(sources, list) or len(sources) > MAX_SOURCES:
            problems.append(f"{unit}: kaynak listesi bozuk ya da cok uzun")
            continue
        for number, source in enumerate(sources, 1):
            if not isinstance(source, dict) or set(source) - _SOURCE_FIELDS or not {"adres", "baslik", "konu"} <= set(source):
                problems.append(f"{unit}, kaynak {number}: alanlari yanlis")
            elif not all(_plain_texts(value) for value in source.values()):
                problems.append(f"{unit}, kaynak {number}: gecersiz metin")
            elif not allowed_url(source["adres"]):
                problems.append(f"{unit}, kaynak {number}: adres izinli degil")
    return problems


class BlockedAddress(requests.RequestException):
    """Izinli olmayan adres ya da robots.txt engeli; tarayici bunu alinamayan kaynak olarak yazar."""


class UniversitySession(requests.Session):
    """Her istegi (yonlendirmeler dahil) alan adina ve robots.txt'ye gore denetler, istekler arasinda bekler."""

    def __init__(self, delay: float = DELAY, sleep: Callable[[float], None] = time.sleep):
        super().__init__()
        self.delay, self._sleep = delay, sleep
        self._robots: Dict[str, Optional[RobotFileParser]] = {}
        self._last = 0.0

    def _wait(self) -> None:
        self._sleep(max(0.0, self._last + self.delay - time.monotonic()))
        self._last = time.monotonic()

    def _rules(self, host: str, timeout) -> Optional[RobotFileParser]:
        """robots.txt yoksa (4xx) her sey serbest; okunamiyorsa (5xx, ag) None: o siteden bir sey alinmaz."""
        if host not in self._robots:
            rules: Optional[RobotFileParser] = RobotFileParser()
            request = self.prepare_request(requests.Request("GET", f"https://{host}/robots.txt"))
            self._wait()
            try:
                response = super().send(request, timeout=timeout or 15, verify=False, allow_redirects=False)
                if response.status_code >= 500:
                    rules = None
                else:
                    text = response.text if response.status_code == 200 else ""
                    # Olmayan adreste ana sayfayi gosteren site: HTML robots.txt sayilmaz
                    rules.parse([] if text.lstrip().startswith("<") else text.splitlines())
            except requests.RequestException:
                rules = None
            if rules is None:
                return None  # gecici olabilir; sonraki istekte yeniden denenir
            self.delay = max(self.delay, float(rules.crawl_delay(ROBOT_NAME) or 0))
            self._robots[host] = rules
        return self._robots[host]

    def send(self, request, **kwargs):  # requests her yonlendirme adimini da buradan gecirir
        if not allowed_url(request.url):
            raise BlockedAddress(f"izinli olmayan adres: {urlparse(request.url).hostname}")
        rules = self._rules(urlparse(request.url).hostname.lower(), kwargs.get("timeout"))
        if rules is None:
            raise BlockedAddress("robots.txt okunamadi, siteye girilmedi")
        if not rules.can_fetch(ROBOT_NAME, request.url):
            raise BlockedAddress("robots.txt izin vermiyor")
        self._wait()
        return super().send(request, **kwargs)
