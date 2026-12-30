"""Soru siniri: bir kisi botu ve Gemini'nin gunluk kotasini tek basina tuketmesin.

Iki sinir birlikte uygulanir (degerler core/settings.py'de):
  tarayici  dakikada 5, 24 saatte 40 soru. Kimligi arayuz uretir ve X-Tarayici basliginda gonderir.
  ag        ayni internet adresinden dakikada 20, 24 saatte 300 soru. Kampus Wi-Fi'inda yuzlerce ogrenci tek
            adresten gorunebilir, bu yuzden cok daha genistir. Tarayici kimligini silen ya da uyduran burada durur.

Adres ve kimlik hicbir yere yazilmaz. Sayac yalniz bellekte, surec acilirken uretilen gizli anahtarla alinmis
ozetlerini tutar: ozetten adrese donulemez, sunucu yeniden baslayinca hepsi silinir. Suresi (24 saat) dolan
sayimlar bir sonraki soruda atilir.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import math
import secrets
import time
from threading import Lock
from typing import Callable, NamedTuple

MINUTE = 60
DAY = 24 * 60 * 60
MAX_KEYS = 10_000  # 1 GB'lik sunucuda sayac sinirsiz buyumesin; asilirsa en eski anahtar unutulur


class Allowance(NamedTuple):
    """Bir anahtarin dakikalik ve gunluk hakki; 0 = o pencerede sinir yok."""

    per_minute: int
    per_day: int


class LimitExceeded(Exception):
    """scope: "tarayici" ya da "ag"; window: "dakika" ya da "gun"; retry_after: yeni sorunun kabul edilecegi saniye."""

    def __init__(self, scope: str, window: str, retry_after: int):
        super().__init__(f"{scope} siniri ({window}), {retry_after} sn")
        self.scope, self.window, self.retry_after = scope, window, retry_after


def network_of(address: str) -> str:
    """IPv6'da bir ev ya da telefon /64'luk agin tamamini alir; adres degistirmek yeni hak vermesin diye ag sayilir."""
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return address
    if parsed.version == 6 and parsed.ipv4_mapped:
        return str(parsed.ipv4_mapped)
    return str(ipaddress.ip_network((parsed, 64), strict=False)) if parsed.version == 6 else str(parsed)


class QuestionLimiter:
    def __init__(self, browser: Allowance, network: Allowance, clock: Callable[[], float] = time.monotonic):
        self._allowances = {"tarayici": browser, "ag": network}
        self._clock = clock
        self._secret = secrets.token_bytes(32)
        self._lock = Lock()
        self._asked: dict[bytes, list[float]] = {}  # ozet -> son 24 saatin soru zamanlari, eskiden yeniye

    def _key(self, scope: str, value: str) -> bytes:
        return hmac.new(self._secret, f"{scope}:{value}".encode("utf-8"), hashlib.sha256).digest()

    def take(self, *, browser: str, address: str) -> None:
        """Hak varsa bir soru duser, yoksa LimitExceeded. Reddedilen soru hicbir haktan dusmez.

        Kimlik gondermeyen istemci (eski sekme, betik) yalniz ag sinirina tabidir: kimligi zorunlu tutmak onu
        uyduranlari durdurmazdi, yalniz sayfasi eski kalmis ogrenciyi durdururdu.
        """
        values = {"ag": network_of(address), "tarayici": browser}
        keys = {scope: self._key(scope, value) for scope, value in values.items() if value and any(self._allowances[scope])}
        with self._lock:
            now = self._clock()
            self._forget_old(now)
            refusals = [
                (wait, scope, window)
                for scope, key in keys.items()
                for wait, window in self._waits(self._asked.get(key, []), self._allowances[scope], now)
            ]
            if refusals:
                wait, scope, window = max(refusals)  # en uzunu: daha kisasini soylemek bosuna bekletir
                raise LimitExceeded(scope, window, math.ceil(wait))
            for key in keys.values():
                # Yeniden eklenir ki sozluk son soruya gore sirali kalsin: _forget_old bastan siler.
                self._asked[key] = [*(moment for moment in self._asked.pop(key, []) if moment > now - DAY), now]
            while len(self._asked) > MAX_KEYS:
                self._asked.pop(next(iter(self._asked)))

    @staticmethod
    def _waits(asked: list[float], allowance: Allowance, now: float) -> list[tuple[float, str]]:
        """Dolu pencereler icin (yer acilana kadar kalan saniye, pencere adi)."""
        waits = []
        for count, seconds, window in ((allowance.per_minute, MINUTE, "dakika"), (allowance.per_day, DAY, "gun")):
            recent = [moment for moment in asked if moment > now - seconds]
            if 0 < count <= len(recent):
                waits.append((recent[-count] + seconds - now, window))
        return waits

    def _forget_old(self, now: float) -> None:
        while self._asked:
            key = next(iter(self._asked))
            if self._asked[key][-1] > now - DAY:
                return
            del self._asked[key]
