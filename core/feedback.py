"""Kullanici geri bildirimi: begendim / begenmedim ve istege bagli kisa not.

Kayitlar tek bir SQLite dosyasinda durur (varsayilan: var/feedback.db, CHATBOT_FEEDBACK_DB ile
degisir). KVKK geregi en az veri: IP adresi, tarayici bilgisi ya da oturum kimligi saklanmaz;
yalnizca soru, cevap, puan, not, cevaptaki kaynak adresleri, arayuz dili ve cevabi ureten model.
Bu kayitlar kalite olcumunde yanlis cevaplari bulmak icin okunur (yonetim paneli, Faz 3).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

RATINGS = ("up", "down")

_SCHEMA = """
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


class FeedbackStore:
    """Tek dosyalik SQLite deposu. Her islem kendi baglantisini acar; yazmalar kilitle siralanir."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def add(
        self,
        *,
        rating: str,
        query: str,
        answer: str,
        note: str = "",
        sources: list[str] | None = None,
        language: str = "tr",
        model: str = "",
    ) -> int:
        if rating not in RATINGS:
            raise ValueError(f"rating 'up' ya da 'down' olmali: {rating!r}")
        row = (
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            rating,
            query.strip(),
            answer.strip(),
            note.strip(),
            json.dumps(sources or [], ensure_ascii=False),
            language,
            model,
        )
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO feedback (created_at, rating, query, answer, note, sources, language, model)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )
            return int(cursor.lastrowid)

    def summary(self) -> dict[str, int]:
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

    def recent(self, limit: int = 50, rating: str | None = None, before_id: int | None = None) -> list[dict[str, Any]]:
        """En yeniden eskiye. before_id: bu numaradan onceki kayitlar (sonraki sayfa)."""
        sql = "SELECT * FROM feedback WHERE 1 = 1"
        params: list[Any] = []
        if rating:
            sql += " AND rating = ?"
            params.append(rating)
        if before_id is not None:
            sql += " AND id < ?"
            params.append(before_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["sources"] = json.loads(item["sources"] or "[]")
            result.append(item)
        return result
