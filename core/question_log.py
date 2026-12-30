"""Soru kaydi: sorulan her soru ve botun cevabi (yonetim paneli, Sorular sekmesi).

Demoyu deneyenlerden ekran goruntusu istemeden ne sorduklari ve ne cevap aldiklari buradan okunur.
Saklananlar: maskelenmis soru ve cevap, cevabin durumu, bolum, dil, ilk kelimeye kadar gecen ve toplam
sure, belge adresleri, tarih ve sohbetin ozeti (conversation_key). IP adresi, oturum kimliginin kendisi ve tarayici bilgisi saklanmaz.
Kayitlar 90 gun sonra silinir. Geri bildirimle ayni dosyada, ayri tabloda durur.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any, Sequence

from core.privacy import mask
from core.sqlite_store import SqliteStore

# api.py bir istisna yakaladiginda yazilir; digerleri core/chatbot.py last_status degerleridir.
ERROR = "hata"
# Bot belge bulamadi ya da bolumu sormak zorunda kaldi.
UNANSWERED = ("kaynak_yok", "bolum_gerekli")

MAX_QUERY_CHARS = 2000  # arayuzun siniri; API'yi dogrudan kullanan daha uzununu gonderebilir
MAX_ANSWER_CHARS = 8000  # geri bildirimdeki cevap siniriyla ayni


def conversation_key(session_id: str | None) -> str:
    """Ayni sohbetin sorularini birlestiren ozet; kimlik verilmediyse bos.

    Oturum kimligini bilen o sohbete soru yazabilir. Ozetten kimlige donulemedigi icin panelde ya da
    indirilen dosyada gorunen deger sohbete erisim vermez.
    """
    session_id = (session_id or "").strip()
    return hashlib.sha256(f"sohbet:{session_id}".encode()).hexdigest()[:16] if session_id else ""


class QuestionLog(SqliteStore):
    TABLE = "questions"
    SEARCH_COLUMNS = ("query", "answer", "admin_note")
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
    # Canlidaki tabloya sonradan eklendi; eski kayitlarda bos kalir. first_token_ms: ogrencinin ilk kelimeyi
    # gordugu ana kadar gecen sure. Akissiz /chat'te ve modele gitmeyen sabit cevaplarda NULL'dir (0 degil).
    EXTRA_COLUMNS = {
        **SqliteStore.EXTRA_COLUMNS,
        "answer": "TEXT NOT NULL DEFAULT ''",
        "conversation": "TEXT NOT NULL DEFAULT ''",
        "first_token_ms": "INTEGER",
    }
    BUSY_SECONDS = 2.0  # ogrencinin cevabi kayit icin uzun beklemesin

    def add(
        self,
        *,
        query: str,
        status: str,
        answer: str = "",
        conversation: str = "",
        program: str = "",
        language: str = "tr",
        duration_ms: int = 0,
        first_token_ms: int | None = None,
        sources: Sequence[str] = (),
    ) -> int:
        self._purge_daily()
        row = (
            self._timestamp(),
            _masked(query, MAX_QUERY_CHARS),
            status,
            _masked(answer, MAX_ANSWER_CHARS),
            conversation,
            mask(program)[:100],
            language,
            int(duration_ms),
            first_token_ms,
            json.dumps(list(dict.fromkeys(url for url in sources if url)), ensure_ascii=False),
        )
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO questions (created_at, query, status, answer, conversation, program, language, duration_ms,"
                " first_token_ms, sources) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )
            return int(cursor.lastrowid)

    def summary(self, days: int = 30) -> dict[str, Any]:
        """Son `days` gunun durum sayilari ve cevaplanma orani.

        Oran = yanit / (yanit + kaynak_yok + bolum_gerekli); ROADMAP'teki G1b ile ayni payda. Sohbet
        (selamlama) soru degildir; kota, kesinti ve hata ise botun bilgisini degil hizmeti olcer.
        Oran cevabin dogrulugunu gostermez.

        first_token_p90_ms: ilk kelime 10 sorudan 9'unda en gec bu surede geldi (ROADMAP G6); olcum yoksa None.
        """
        self.purge()
        with self._connect() as conn:
            counts = dict(
                conn.execute(
                    "SELECT status, COUNT(*) FROM questions WHERE created_at >= ? GROUP BY status",
                    (self._timestamp(days),),
                ).fetchall()
            )
            waits = [
                row[0]
                for row in conn.execute(
                    "SELECT first_token_ms FROM questions WHERE created_at >= ? AND first_token_ms IS NOT NULL"
                    " ORDER BY first_token_ms",
                    (self._timestamp(days),),
                )
            ]
        answered = counts.get("yanit", 0)
        unanswered = sum(counts.get(status, 0) for status in UNANSWERED)
        rated = answered + unanswered
        return {
            "days": days,
            "by_status": counts,
            "answered": answered,
            "unanswered": unanswered,
            "answer_rate": answered / rated if rated else None,
            "first_token_p90_ms": waits[math.ceil(len(waits) * 0.9) - 1] if waits else None,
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
        review: str | None = None,
        conversation: str | None = None,
        text: str = "",
    ) -> list[dict[str, Any]]:
        """En yeniden eskiye. since dahil, until haric; program='' bolum secilmeden sorulanlardir.

        conversation_size, kaydin sohbetindeki toplam soru sayisidir (suzgece uymayanlar da sayilir).
        """
        where = [
            ("program = ?", program),
            ("language = ?", language),
            ("conversation = ?", conversation),
            ("id < ?", before_id),
            ("created_at >= ?", since and _utc_text(since)),
            ("created_at < ?", until and _utc_text(until)),
        ]
        if statuses:
            # Tek parametre: liste JSON olarak gider, soru isareti sayisi degismez.
            where.append(("status IN (SELECT value FROM json_each(?))", json.dumps(list(statuses))))
        given = [(sql, value) for sql, value in where if value is not None]
        rows = self._select(given, review=review, text=text, limit=limit)
        sizes = self._conversation_sizes({row["conversation"] for row in rows} - {""})
        return [{**row, "conversation_size": sizes.get(row["conversation"], 1)} for row in rows]

    def _conversation_sizes(self, keys: set[str]) -> dict[str, int]:
        if not keys:
            return {}
        with self._connect() as conn:
            return dict(
                conn.execute(
                    "SELECT conversation, COUNT(*) FROM questions"
                    " WHERE conversation IN (SELECT value FROM json_each(?)) GROUP BY conversation",
                    (json.dumps(sorted(keys)),),
                ).fetchall()
            )


def _masked(text: str, limit: int) -> str:
    # Once maskele, sonra kes: sinira denk gelen numara yarim kalip maskeden kacmasin.
    return mask(text[: 2 * limit].strip())[:limit]


def _utc_text(moment: datetime) -> str:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")
