"""Bolum duyurulari: sabah taramasinin sonucunu (pipeline/duyuru_tara.py) sunucuda guncel tutar.

Tarama GitHub'da calisir ve sonucu "duyuru-verisi" dalina yazar. Sunucu o dosyayi REFRESH_SECONDS'ta bir sorar;
degismemisse GitHub 304 doner ve hicbir sey inmez. Yeni duyuru boylece yayin yapilmadan gelir, sunucuda ayar
ya da zamanlanmis is gerekmez.

Son iyi dosya kalici klasorde (var/) de durur: sunucu yeniden baslayip GitHub'a ulasamasa bile sekme bos kalmaz.
Inen dosya beklenen bicimde degilse (check) eldeki korunur.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List
from urllib.parse import urlparse

import requests

VERSION = 1
UNIVERSITY = ".duzce.edu.tr"
REFRESH_SECONDS = 15 * 60
MAX_BYTES = 5_000_000
TIMEOUT = 20
# Tarama gunde bir; bir sabah atlanirsa ertesi sabaha kadar uyarilir.
STALE_HOURS = 30

_ITEM_TEXTS = ("kod", "adres", "baslik", "yayin", "guncelleme", "metin")


def _https(url: Any, host_suffix: str = "") -> bool:
    if not isinstance(url, str):
        return False
    parsed = urlparse(url)
    return parsed.scheme == "https" and (parsed.hostname or "").endswith(host_suffix or "")


def check(data: Any) -> Dict[str, Any]:
    """Dosya beklenen bicimde mi? Degilse ValueError; bozuk dosya eldekinin yerine gecmez."""
    try:
        if data["surum"] != VERSION or not data["siteler"]:
            raise ValueError("surum ya da site listesi beklenen gibi degil")
        for site in data["siteler"]:
            if not all(isinstance(site[key], str) for key in ("site", "ad", "son_okuma", "hata")):
                raise ValueError("site alanlari eksik")
            if not all(isinstance(unit, str) for unit in site["bolumler"]):
                raise ValueError("bolum listesi bozuk")
            for item in site["duyurular"]:
                if not all(isinstance(item[key], str) for key in _ITEM_TEXTS):
                    raise ValueError("duyuru alanlari eksik")
                if not _https(item["adres"], UNIVERSITY):
                    raise ValueError("duyuru adresi universitenin degil")
                if not all(isinstance(link["ad"], str) and _https(link["adres"]) for link in item["ekler"]):
                    raise ValueError("ek baglantisi gecersiz")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"duyuru dosyasi eksik: {exc!r}") from exc
    return data


class Announcements:
    """Duyurularin bellekteki hali. data tek seferde degisir; okuyan istek yarim dosya gormez."""

    def __init__(self, url: str, path: str | Path, get: Callable[..., requests.Response] = requests.get):
        self.url, self.path, self._get = url, Path(path), get
        self._etag = ""
        self.data: Dict[str, Any] = {}
        # Duyuru aramasi (core/duyuru_arama.py); her yenilemeden sonra cagrilir.
        self.after_refresh: Callable[[], None] | None = None
        try:
            self.data = check(json.loads(self.path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            pass
        except (ValueError, OSError) as exc:
            print(f"UYARI: kayitli duyuru dosyasi okunamadi: {exc}")

    def refresh(self) -> bool:
        """Yeni dosya geldiyse True. Ag ya da bicim hatasinda eldeki kalir."""
        try:
            headers = {"If-None-Match": self._etag} if self._etag and self.data else {}
            response = self._get(self.url, headers=headers, timeout=TIMEOUT)
            if response.status_code == 304:
                return False
            response.raise_for_status()
            if len(response.content) > MAX_BYTES:
                raise ValueError("dosya beklenenden buyuk")
            data = check(json.loads(response.content.decode("utf-8")))
        except (requests.RequestException, ValueError) as exc:
            print(f"UYARI: duyurular yenilenemedi: {type(exc).__name__}: {str(exc)[:200]}")
            return False
        self._etag = response.headers.get("ETag", "")
        changed = data != self.data
        self.data = data
        if changed:
            self._save(response.content)
        return changed

    def _save(self, content: bytes) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".yeni")
            temporary.write_bytes(content)
            os.replace(temporary, self.path)
        except OSError as exc:  # diske yazilamasa da bellekteki yeni
            print(f"UYARI: duyurular diske yazilamadi: {exc}")

    def start(self) -> None:
        """Arka planda duzenli yeniler. Surec kapaninca kendiliginden biter."""
        def loop() -> None:
            while True:
                self.refresh()
                self.notify()
                threading.Event().wait(REFRESH_SECONDS)

        threading.Thread(target=loop, name="duyurular", daemon=True).start()

    def notify(self) -> None:
        if self.after_refresh is None:
            return
        try:
            self.after_refresh()
        except Exception as exc:  # yenileme dongusu durmasin
            print(f"UYARI: duyurular aramaya eklenemedi: {type(exc).__name__}: {exc}")

    def for_program(self, program: str, now: datetime | None = None) -> Dict[str, Any]:
        """Secili bolumun ve fakultesinin duyurulari, en yeniden eskiye (guncellenen one gecer)."""
        now = now or datetime.now(timezone.utc)
        sites = [site for site in self.data.get("siteler", []) if program in site["bolumler"]]
        items: List[Dict[str, Any]] = [
            {
                "kimlik": f"{site['site']}/{item['kod']}",
                "baslik": item["baslik"],
                "adres": item["adres"],
                "birim": site["ad"],
                "yayin": item["yayin"],
                "guncelleme": item["guncelleme"] if item["guncelleme"] > item["yayin"] else None,
                "metin": item["metin"],
                "ekler": item["ekler"],
            }
            for site in sites
            for item in site["duyurular"]
        ]
        items.sort(key=lambda item: (item["guncelleme"] or item["yayin"], item["yayin"]), reverse=True)
        read = [site["son_okuma"] for site in sites]
        oldest = min(read) if read and all(read) else ""
        return {
            # yok: bu bolum taranmiyor. bekliyor: taraniyor ama ilk sonuc gelmedi. eski: son tarama gecikti.
            "durum": self._status(sites, oldest, now),
            "son_tarama": oldest or None,
            "sayfalar": [{"ad": site["ad"], "adres": f"https://{site['site']}/duyurular"} for site in sites],
            "duyurular": items,
        }

    def _status(self, sites: List[Dict[str, Any]], oldest: str, now: datetime) -> str:
        if not self.data:
            return "bekliyor"
        if not sites:
            return "yok"
        if not oldest:
            return "bekliyor"
        return "eski" if now - datetime.fromisoformat(oldest) > timedelta(hours=STALE_HOURS) else "guncel"
