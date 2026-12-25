"""Suresi dolan kayitlari kendisi silen, tek dosyalik SQLite deposu.

FeedbackStore ve QuestionLog bunu paylasir; ikisi de ayni dosyada (settings.FEEDBACK_DB_PATH) ayri
tablo kullanir. Sunucuda 1 GB bellek oldugu icin silme ayri bir surec ya da zamanlayici degildir:
depo acilirken, gunde bir yazarken ve panel her okudugunda calisir.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Callable

from core.privacy import RETENTION_DAYS

PURGE_SECONDS = 24 * 60 * 60


class SqliteStore:
    """Her islem kendi baglantisini acar; yazmalar kilitle siralanir. Alt sinif TABLE ve SCHEMA verir."""

    TABLE = ""
    SCHEMA = ""
    BUSY_SECONDS = 10.0  # dosya baska bir yazma yuzunden kilitliyse en fazla bu kadar beklenir

    def __init__(self, path: str | Path, clock: Callable[[], float] = time.time):
        self.path = Path(path)
        self._clock = clock
        self._lock = Lock()
        self._purged_at = 0.0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.execute(self.SCHEMA)
        self.purge()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=self.BUSY_SECONDS)
        conn.row_factory = sqlite3.Row
        # Silinen satirin icerigi dosyada bos alan olarak kalmasin, uzerine sifir yazilsin.
        conn.execute("PRAGMA secure_delete = ON")
        return conn

    def _timestamp(self, days_ago: float = 0) -> str:
        """created_at bicimi (UTC, saniye). Hep ayni bicim oldugu icin metin olarak karsilastirilabilir."""
        moment = datetime.fromtimestamp(self._clock(), timezone.utc) - timedelta(days=days_ago)
        return moment.isoformat(timespec="seconds")

    def purge(self) -> int:
        """RETENTION_DAYS'ten eski kayitlari siler, silinen sayiyi doner."""
        with self._lock, self._connect() as conn:
            deleted = conn.execute(
                f"DELETE FROM {self.TABLE} WHERE created_at < ?", (self._timestamp(RETENTION_DAYS),)
            ).rowcount
        self._purged_at = self._clock()
        return deleted

    def _purge_daily(self) -> None:
        if self._clock() - self._purged_at >= PURGE_SECONDS:
            self.purge()
