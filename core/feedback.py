"""Kullanici geri bildirimi: begendim / begenmedim ve istege bagli kisa not.

Kayitlar tek bir SQLite dosyasinda durur (varsayilan: var/feedback.db, CHATBOT_FEEDBACK_DB ile
degisir). KVKK geregi en az veri: IP adresi, tarayici bilgisi ya da oturum kimligi saklanmaz;
yalnizca soru, cevap, puan, begenmeme nedeni, not, cevaptaki kaynak adresleri, arayuz dili ve cevabi ureten model.
Soru, cevap ve not maskelenir (core/privacy.py); kayitlar 90 gun sonra silinir (core/sqlite_store.py).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from core.privacy import mask
from core.sqlite_store import SqliteStore

RATINGS = ("up", "down")
# Ogrencinin begenmeme nedeni ("" = secmedi). "reason" sutunu bundan ayridir: o, yoneticinin teshisi.
USER_REASONS = ("", "yanlis", "eksik", "eski")

# Dosyanin PRAGMA user_version degeri: 1 = maskelemeden onceki kayitlar da maskelendi.
MASKED_VERSION = 1


class FeedbackStore(SqliteStore):
    TABLE = "feedback"
    SEARCH_COLUMNS = ("query", "answer", "note", "admin_note")
    # Canlidaki tabloya acilista eklenir (core/sqlite_store.py); eski kayitlar kalir, nedenleri bostur.
    EXTRA_COLUMNS = {**SqliteStore.EXTRA_COLUMNS, "user_reason": "TEXT NOT NULL DEFAULT ''"}
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        rating TEXT NOT NULL CHECK (rating IN ('up', 'down')),
        query TEXT NOT NULL,
        answer TEXT NOT NULL,
        note TEXT NOT NULL DEFAULT '',
        sources TEXT NOT NULL DEFAULT '[]',
        language TEXT NOT NULL DEFAULT 'tr',
        model TEXT NOT NULL DEFAULT ''
    )
    """

    def __init__(self, path: str | Path, clock: Callable[[], float] = time.time):
        super().__init__(path, clock)
        self._mask_old_rows()

    def _mask_old_rows(self) -> None:
        """Maskeleme gelmeden once yazilmis kayitlari bir kez maskeler."""
        with self._lock, self._connect() as conn:
            if conn.execute("PRAGMA user_version").fetchone()[0] >= MASKED_VERSION:
                return
            for row in conn.execute("SELECT id, query, answer, note FROM feedback").fetchall():
                conn.execute(
                    "UPDATE feedback SET query = ?, answer = ?, note = ? WHERE id = ?",
                    (mask(row["query"]), mask(row["answer"]), mask(row["note"]), row["id"]),
                )
            conn.execute(f"PRAGMA user_version = {MASKED_VERSION}")

    def add(
        self,
        *,
        rating: str,
        query: str,
        answer: str,
        note: str = "",
        user_reason: str = "",
        sources: list[str] | None = None,
        language: str = "tr",
        model: str = "",
    ) -> int:
        if rating not in RATINGS:
            raise ValueError(f"rating 'up' ya da 'down' olmali: {rating!r}")
        if user_reason not in USER_REASONS:
            raise ValueError(f"user_reason {USER_REASONS} icinden olmali: {user_reason!r}")
        self._purge_daily()
        row = (
            self._timestamp(),
            rating,
            mask(query.strip()),
            mask(answer.strip()),
            mask(note.strip()),
            user_reason if rating == "down" else "",
            json.dumps(sources or [], ensure_ascii=False),
            language,
            model,
        )
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO feedback (created_at, rating, query, answer, note, user_reason, sources, language, model)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )
            return int(cursor.lastrowid)

    def summary(self) -> dict[str, int]:
        self.purge()
        with self._connect() as conn:
            counts = dict(conn.execute("SELECT rating, COUNT(*) FROM feedback GROUP BY rating").fetchall())
        up, down = counts.get("up", 0), counts.get("down", 0)
        return {"total": up + down, "up": up, "down": down}

    def daily(self, days: int = 30) -> list[dict[str, Any]]:
        """Son `days` gunun begeni sayilari (UTC gunu); kayit olmayan gun listede yer almaz."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT substr(created_at, 1, 10) AS day, SUM(rating = 'up') AS up, SUM(rating = 'down') AS down"
                " FROM feedback WHERE substr(created_at, 1, 10) > date('now', ?) GROUP BY day ORDER BY day",
                (f"-{int(days)} days",),
            ).fetchall()
        return [dict(row) for row in rows]

    def by_language(self) -> dict[str, int]:
        with self._connect() as conn:
            return dict(conn.execute("SELECT language, COUNT(*) FROM feedback GROUP BY language").fetchall())

    def recent(
        self,
        limit: int = 50,
        rating: str | None = None,
        before_id: int | None = None,
        *,
        review: str | None = None,
        user_reason: str | None = None,
        text: str = "",
    ) -> list[dict[str, Any]]:
        """En yeniden eskiye. before_id: bu numaradan onceki kayitlar (sonraki sayfa). user_reason "": nedensizler."""
        where = [("rating = ?", rating), ("id < ?", before_id), ("user_reason = ?", user_reason)]
        return self._select([(sql, value) for sql, value in where if value is not None], review=review, text=text, limit=limit)
