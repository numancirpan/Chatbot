"""Yonetim paneli girisi: tek sifre, sureli jeton, deneme siniri.

Sifre yalniz sunucudaki .env dosyasinda durur (CHATBOT_ADMIN_PASSWORD). Yazilmamissa ya da
MIN_PASSWORD_LENGTH'ten kisaysa panel kapalidir ve /admin adresleri 404 doner.

Jeton rastgeledir ve yalniz bellekte (ozeti) durur: sunucu yeniden baslayinca ya da sure
dolunca yeniden giris gerekir. Yanlis deneme sayaci icin IP adresi en fazla LOCK_SECONDS kadar
bellekte tutulur, diske ya da kayitlara yazilmaz.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from threading import Lock
from typing import Callable

MIN_PASSWORD_LENGTH = 12
TOKEN_SECONDS = 8 * 60 * 60
MAX_TOKENS = 20
MAX_FAILURES = 5
LOCK_SECONDS = 15 * 60


class TooManyAttempts(Exception):
    def __init__(self, retry_after: int):
        super().__init__(f"{retry_after} saniye sonra yeniden denenebilir")
        self.retry_after = retry_after


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


class AdminAuth:
    def __init__(self, password: str, clock: Callable[[], float] = time.monotonic):
        self.enabled = len(password) >= MIN_PASSWORD_LENGTH
        self._password = _digest(password)
        self._clock = clock
        self._lock = Lock()
        self._tokens: dict[bytes, float] = {}  # jeton ozeti -> bitis zamani
        self._failures: dict[str, list[float]] = {}  # istemci -> yanlis deneme zamanlari

    def login(self, password: str, client: str) -> str | None:
        """Dogru sifrede yeni jeton, yanlista None. Cok denemede TooManyAttempts."""
        now = self._clock()
        with self._lock:
            self._failures = {
                key: recent
                for key, times in self._failures.items()
                if (recent := [t for t in times if now - t < LOCK_SECONDS])
            }
            failures = self._failures.get(client, [])
            if len(failures) >= MAX_FAILURES:
                raise TooManyAttempts(int(LOCK_SECONDS - (now - failures[0])) + 1)
            # Ozetler karsilastirilir: sure, sifrenin uzunlugu ya da ilk harfleri hakkinda bilgi vermez.
            if not (self.enabled and hmac.compare_digest(_digest(password), self._password)):
                self._failures.setdefault(client, []).append(now)
                return None
            self._failures.pop(client, None)
            self._tokens = {key: end for key, end in self._tokens.items() if end > now}
            while len(self._tokens) >= MAX_TOKENS:
                self._tokens.pop(next(iter(self._tokens)))
            token = secrets.token_urlsafe(32)
            self._tokens[_digest(token)] = now + TOKEN_SECONDS
            return token

    def valid(self, token: str) -> bool:
        with self._lock:
            return self._tokens.get(_digest(token), 0.0) > self._clock()

    def logout(self, token: str) -> None:
        with self._lock:
            self._tokens.pop(_digest(token), None)
