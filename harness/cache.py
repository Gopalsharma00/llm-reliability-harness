"""Selective SQLite response cache.

Only responses whose reliability score is at or above ``CACHE_THRESHOLD``
(0.80) are stored. Entries are keyed by a SHA-256 hash of the task prompt
plus its validator config, so the same prompt under different validation
rules never collides. Lookups return the stored response, its score, and
the measured lookup latency.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

CACHE_THRESHOLD = 0.80


def cache_key(prompt: str, validator_config: dict | list) -> str:
    config_text = json.dumps(validator_config, sort_keys=True)
    digest = hashlib.sha256()
    digest.update(prompt.encode("utf-8"))
    digest.update(b"\n")
    digest.update(config_text.encode("utf-8"))
    return digest.hexdigest()


class ResponseCache:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache_entries (
                key TEXT PRIMARY KEY,
                response TEXT NOT NULL,
                score REAL NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def get(
        self, prompt: str, validator_config: dict | list
    ) -> tuple[str, float, float] | None:
        """Return (response, score, lookup_latency_ms) or None on a miss."""
        key = cache_key(prompt, validator_config)
        start = time.perf_counter()
        row = self._conn.execute(
            "SELECT response, score FROM cache_entries WHERE key = ?", (key,)
        ).fetchone()
        latency_ms = (time.perf_counter() - start) * 1000.0
        if row is None:
            return None
        return row[0], float(row[1]), latency_ms

    def put(
        self,
        prompt: str,
        validator_config: dict | list,
        response: str,
        score: float,
    ) -> bool:
        """Store a response only when its score clears the threshold.

        Returns True when the entry was stored, False when it was rejected
        for scoring below ``CACHE_THRESHOLD``.
        """
        if score < CACHE_THRESHOLD:
            return False
        key = cache_key(prompt, validator_config)
        self._conn.execute(
            "INSERT OR REPLACE INTO cache_entries (key, response, score, created_at)"
            " VALUES (?, ?, ?, ?)",
            (key, response, score, time.time()),
        )
        self._conn.commit()
        return True

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()
        return int(row[0])

    def clear(self) -> None:
        self._conn.execute("DELETE FROM cache_entries")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
