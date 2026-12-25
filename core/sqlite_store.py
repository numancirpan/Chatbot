"""Suresi dolan kayitlari kendisi silen, tek dosyalik SQLite deposu ve kayitlarin is takibi.

FeedbackStore ve QuestionLog bunu paylasir; ikisi de ayni dosyada (settings.FEEDBACK_DB_PATH) ayri
tablo kullanir. Sunucuda 1 GB bellek oldugu icin silme ayri bir surec ya da zamanlayici degildir:
depo acilirken, gunde bir yazarken ve panel her okudugunda calisir.

Is takibi: yonetici her kayda bir durum (yeni / incelendi / duzeltildi), bir neden ve kisa bir not
verebilir. Not da maskelenir ve kayitla birlikte silinir.
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterator, Sequence

from core.privacy import RETENTION_DAYS, mask
from core.text import normalize_text

PURGE_SECONDS = 24 * 60 * 60

REVIEWS = ("yeni", "incelendi", "duzeltildi")
# Botun soruda neden yetersiz kaldigi; yonetici secer. "" = henuz secilmedi.
REASONS = ("", "belge_yok", "arama_bulamadi", "model_kacindi", "cevap_yanlis", "kapsam_disi")
# Tablo olusturulduktan sonra eklenir: yeni dosya da canlidaki eski dosya da ayni yoldan gecer.
_TRACKING_COLUMNS = {
    "review": "TEXT NOT NULL DEFAULT 'yeni'",
    "admin_note": "TEXT NOT NULL DEFAULT ''",
    "reason": "TEXT NOT NULL DEFAULT ''",
}


class SqliteStore:
    """Her islem kendi baglantisini acar; yazmalar kilitle siralanir. Alt sinif TABLE, SCHEMA ve SEARCH_COLUMNS verir."""

    TABLE = ""
    SCHEMA = ""
    SEARCH_COLUMNS: Sequence[str] = ()  # metin aramasinin baktigi sutunlar
    EXTRA_COLUMNS = _TRACKING_COLUMNS
    KEEP_DAYS: int | None = RETENTION_DAYS  # None: kendiliginden silinmez
    BUSY_SECONDS = 10.0  # dosya baska bir yazma yuzunden kilitliyse en fazla bu kadar beklenir

    def __init__(self, path: str | Path, clock: Callable[[], float] = time.time):
        self.path = Path(path)
        self._clock = clock
        self._lock = Lock()
        self._purged_at = 0.0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.execute(self.SCHEMA)
            present = {row["name"] for row in conn.execute(f"PRAGMA table_info({self.TABLE})")}
            for column, definition in self.EXTRA_COLUMNS.items():
                if column not in present:
                    conn.execute(f"ALTER TABLE {self.TABLE} ADD COLUMN {column} {definition}")
        self.purge()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=self.BUSY_SECONDS)
        conn.row_factory = sqlite3.Row
        # Silinen satirin icerigi dosyada bos alan olarak kalmasin, uzerine sifir yazilsin.
        conn.execute("PRAGMA secure_delete = ON")
        # SQLite'in LIKE'i I/ı, Ş/ş gibi harfleri eslestirmez; aramada metin Python'da sadelestirilir.
        conn.create_function("sade", 1, normalize_text, deterministic=True)
        return conn

    def _timestamp(self, days_ago: float = 0) -> str:
        """created_at bicimi (UTC, saniye). Hep ayni bicim oldugu icin metin olarak karsilastirilabilir."""
        moment = datetime.fromtimestamp(self._clock(), timezone.utc) - timedelta(days=days_ago)
        return moment.isoformat(timespec="seconds")

    def purge(self) -> int:
        """KEEP_DAYS'ten eski kayitlari siler, silinen sayiyi doner."""
        if self.KEEP_DAYS is None:
            return 0
        with self._lock, self._connect() as conn:
            deleted = conn.execute(
                f"DELETE FROM {self.TABLE} WHERE created_at < ?", (self._timestamp(self.KEEP_DAYS),)
            ).rowcount
        self._purged_at = self._clock()
        return deleted

    def _purge_daily(self) -> None:
        if self._clock() - self._purged_at >= PURGE_SECONDS:
            self.purge()

    # --- Yonetim paneli ---

    def _select(self, where: Sequence[tuple[str, Any]], *, review: str | None, text: str, limit: int) -> list[dict[str, Any]]:
        """Kosullara uyan kayitlar, en yeniden eskiye. text icindeki her kelime kayitta gecmelidir."""
        conditions = [*where]
        if review is not None:
            conditions.append(("review = ?", review))
        searched = " || ' ' || ".join(self.SEARCH_COLUMNS)
        conditions += [(f"instr(sade({searched}), ?) > 0", word) for word in normalize_text(text).split()]
        clause = " AND ".join(sql for sql, _ in conditions) or "1 = 1"
        self.purge()
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM {self.TABLE} WHERE {clause} ORDER BY id DESC LIMIT ?",
                [*(value for _, value in conditions), limit],
            ).fetchall()
        return [_to_dict(row) for row in rows]

    def recent(self, limit: int = 50, *, before_id: int | None = None, **filters: Any) -> list[dict[str, Any]]:
        raise NotImplementedError

    def every(self, batch: int = 500, **filters: Any) -> Iterator[dict[str, Any]]:
        """Suzgece uyan butun kayitlar; parca parca okunur (CSV)."""
        before_id = None
        while rows := self.recent(batch, before_id=before_id, **filters):
            yield from rows
            before_id = rows[-1]["id"]

    def track(self, record_id: int, **change: str | None) -> dict[str, Any] | None:
        """Verilen alanlari degistirir ve kaydin son halini doner; kayit yoksa None."""
        rows = self.track_many([record_id], **change)
        return rows[0] if rows else None

    def track_many(
        self, record_ids: Sequence[int], *, review: str | None = None, admin_note: str | None = None, reason: str | None = None
    ) -> list[dict[str, Any]]:
        if review is not None and review not in REVIEWS:
            raise ValueError(f"review {REVIEWS} icinden olmali: {review!r}")
        if reason is not None and reason not in REASONS:
            raise ValueError(f"reason {REASONS} icinden olmali: {reason!r}")
        ids = json.dumps(list(record_ids))
        with self._lock, self._connect() as conn:
            conn.execute(
                f"UPDATE {self.TABLE} SET review = COALESCE(?, review), admin_note = COALESCE(?, admin_note),"
                " reason = COALESCE(?, reason) WHERE id IN (SELECT value FROM json_each(?))",
                (review, None if admin_note is None else mask(admin_note.strip()), reason, ids),
            )
            rows = conn.execute(
                f"SELECT * FROM {self.TABLE} WHERE id IN (SELECT value FROM json_each(?)) ORDER BY id DESC", (ids,)
            ).fetchall()
        return [_to_dict(row) for row in rows]


def _to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {**dict(row), "sources": json.loads(row["sources"] or "[]")}
