"""Test adaylari: yoneticinin duzenleyip onayladigi, olcum setine girebilecek sorular.

Kullanicinin yazdigi kayit degil yoneticinin yazdigi metin oldugu icin 90 gunluk silmeye girmez;
panelden elle silinir. Aday hicbir yere kendiliginden eklenmez: bot bu tabloyu okumaz, golden ve
heldout dosyalari degismez. JSON olarak indirilir; repoya koyup koymamak Numan'in karari.
"""

from __future__ import annotations

from typing import Any

from core.privacy import has_personal_data
from core.sqlite_store import SqliteStore


class PersonalDataError(ValueError):
    """Soruda hala kisisel bilgi ya da maske etiketi var."""


class DuplicateCandidate(ValueError):
    """Ayni soru zaten aday."""


class CandidateStore(SqliteStore):
    TABLE = "test_candidates"
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS test_candidates (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        query TEXT NOT NULL,
        expected_answer TEXT NOT NULL,
        source_url TEXT NOT NULL DEFAULT '',
        program TEXT NOT NULL DEFAULT '',
        language TEXT NOT NULL DEFAULT 'tr',
        reason TEXT NOT NULL DEFAULT ''
    )
    """
    KEEP_DAYS = None
    EXTRA_COLUMNS = {}

    def add(
        self, *, query: str, expected_answer: str, source_url: str = "", program: str = "", language: str = "tr", reason: str = ""
    ) -> dict[str, Any]:
        query = query.strip()
        # Yonetici onaylasa da numara ve e-posta denetlenir. Beklenen cevap denetlenmez: orada bir
        # birimin telefonu ya da e-postasi gecebilir.
        if has_personal_data(query):
            raise PersonalDataError(query)
        with self._lock, self._connect() as conn:
            if conn.execute("SELECT 1 FROM test_candidates WHERE sade(query) = sade(?)", (query,)).fetchone():
                raise DuplicateCandidate(query)
            row = conn.execute(
                "INSERT INTO test_candidates (created_at, query, expected_answer, source_url, program, language, reason)"
                " VALUES (?, ?, ?, ?, ?, ?, ?) RETURNING *",
                (self._timestamp(), query, expected_answer.strip(), source_url.strip(), program, language, reason),
            ).fetchone()
        return dict(row)

    def all(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM test_candidates ORDER BY id DESC").fetchall()]

    def delete(self, candidate_id: int) -> bool:
        with self._lock, self._connect() as conn:
            return conn.execute("DELETE FROM test_candidates WHERE id = ?", (candidate_id,)).rowcount > 0

    def export(self) -> dict[str, Any]:
        """`python tests/eval_answers.py --cases <dosya>` komutunun okudugu bicim.

        Beklenen cevap hakeme "beklenen davranis" olarak gider; boylece aday, golden'a eklenmeden de
        olculur. query, topic ve source_url alanlari golden_questions.json ile ayni adi tasir.
        """
        cases, behaviors = [], {}
        for row in reversed(self.all()):
            name = f"aday_{row['id']:03d}"
            # Olcum, adi _en ile biten davranista Ingilizce cevabi hata saymaz.
            behavior = f"{name}_en" if row["language"] == "en" else name
            behaviors[behavior] = f"Cevap su bilgiyi verir ve onunla celismez: {row['expected_answer']}"
            cases.append(
                {
                    "id": name,
                    "category": row["reason"] or "aday",
                    "behavior": behavior,
                    "turns": [row["query"]],
                    "source_url": row["source_url"],
                    "topic": "aday",
                    "query": row["query"],
                    "expected_answer": row["expected_answer"],
                    "program": row["program"],
                    "language": row["language"],
                }
            )
        description = "Yonetim panelinden indirilen test adaylari. Repoya koyma karari Numan'in; repo herkese acik."
        return {"description": description, "behaviors": behaviors, "cases": cases}
