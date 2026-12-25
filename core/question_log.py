"""Soru kaydi: botun hangi soruda yetersiz kaldigini gormek icin (yonetim paneli, Sorular sekmesi).

KVKK geregi en az veri: maskelenmis soru, cevabin durumu, bolum, dil, sure, belge adresleri ve tarih.
IP adresi, oturum kimligi, tarayici bilgisi ve cevap metni saklanmaz. Kayitlar 90 gun sonra silinir.
Geri bildirimle ayni dosyada, ayri tabloda durur.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Sequence

from core.privacy import mask
from core.sqlite_store import SqliteStore

# api.py bir istisna yakaladiginda yazilir; digerleri core/chatbot.py last_status degerleridir.
ERROR = "hata"
# Bot belge bulamadi ya da bolumu sormak zorunda kaldi.
UNANSWERED = ("kaynak_yok", "bolum_gerekli")

MAX_QUERY_CHARS = 2000  # arayuzun siniri; API'yi dogrudan kullanan daha uzununu gonderebilir


class QuestionLog(SqliteStore):
    TABLE = "questions"
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        query TEXT NOT NULL,
        status TEXT NOT NULL,
        program TEXT NOT NULL DEFAULT '',
        language TEXT NOT NULL DEFAULT 'tr',
        duration_ms INTEGER NOT NULL DEFAULT 0,
        sources TEXT NOT NULL DEFAULT '[]'
    )
    """
    BUSY_SECONDS = 2.0  # ogrencinin cevabi kayit icin uzun beklemesin

    def add(
        self,
        *,
        query: str,
        status: str,
        program: str = "",
        language: str = "tr",
        duration_ms: int = 0,
        sources: Sequence[str] = (),
    ) -> int:
        self._purge_daily()
        row = (
            self._timestamp(),
            # Once maskele, sonra kes: sinira denk gelen numara yarim kalip maskeden kacmasin.
            mask(query[: 2 * MAX_QUERY_CHARS].strip())[:MAX_QUERY_CHARS],
            status,
            mask(program)[:100],
            language,
            int(duration_ms),
            json.dumps(list(dict.fromkeys(url for url in sources if url)), ensure_ascii=False),
        )
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO questions (created_at, query, status, program, language, duration_ms, sources)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                row,
            )
            return int(cursor.lastrowid)

    def summary(self, days: int = 30) -> dict[str, Any]:
        """Son `days` gunun durum sayilari ve cevaplanma orani.

        Oran = yanit / (yanit + kaynak_yok + bolum_gerekli); ROADMAP'teki G1b ile ayni payda. Sohbet
        (selamlama) soru degildir; kota, kesinti ve hata ise botun bilgisini degil hizmeti olcer.
        Oran cevabin dogrulugunu gostermez.
        """
        self.purge()
        with self._connect() as conn:
            counts = dict(
                conn.execute(
                    "SELECT status, COUNT(*) FROM questions WHERE created_at >= ? GROUP BY status",
                    (self._timestamp(days),),
                ).fetchall()
            )
        answered = counts.get("yanit", 0)
        unanswered = sum(counts.get(status, 0) for status in UNANSWERED)
        rated = answered + unanswered
        return {
            "days": days,
            "by_status": counts,
            "answered": answered,
            "unanswered": unanswered,
            "answer_rate": answered / rated if rated else None,
        }

    def recent(
        self,
        limit: int = 50,
        *,
        statuses: Sequence[str] = (),
        program: str | None = None,
        language: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        before_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """En yeniden eskiye. since dahil, until haric; program='' bolum secilmeden sorulanlardir."""
        where, params = ["1 = 1"], []
        if statuses:
            where.append(f"status IN ({', '.join('?' * len(statuses))})")
            params.extend(statuses)
        for column, value in (("program = ?", program), ("language = ?", language), ("id < ?", before_id)):
            if value is not None:
                where.append(column)
                params.append(value)
        for column, moment in (("created_at >= ?", since), ("created_at < ?", until)):
            if moment is not None:
                where.append(column)
                params.append(_utc_text(moment))
        self.purge()
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM questions WHERE {' AND '.join(where)} ORDER BY id DESC LIMIT ?", (*params, limit)
            ).fetchall()
        return [{**dict(row), "sources": json.loads(row["sources"])} for row in rows]


def _utc_text(moment: datetime) -> str:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")
