"""Evidence cache: verified results keyed by the normalised query, kept across runs.

Default location ~/.dsh_py/evidence_cache.sqlite (override: DSH_EVIDENCE_CACHE).
Only `verified` results are stored, so the cache never replays a non-answer.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path.home() / ".dsh_py" / "evidence_cache.sqlite"
MAX_AGE_DAYS = 180


def cache_key(query: dict[str, Any]) -> str:
    norm = {"signals": sorted(s.strip().lower() for s in query["signals"]),
            "outcome": query["outcome"].strip().lower(),
            "population": query.get("population", "adults").strip().lower()}
    return hashlib.sha256(json.dumps(norm, sort_keys=True).encode()).hexdigest()


class EvidenceCache:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or os.environ.get("DSH_EVIDENCE_CACHE") or DEFAULT_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._run("CREATE TABLE IF NOT EXISTS evidence "
                  "(key TEXT PRIMARY KEY, query TEXT NOT NULL, result TEXT NOT NULL, created REAL NOT NULL)")

    def _run(self, sql: str, params: tuple = ()) -> tuple | None:
        db = sqlite3.connect(self.path)
        try:
            with db:                       # commits on success
                return db.execute(sql, params).fetchone()
        finally:
            db.close()                     # always release the file (Windows locks it otherwise)

    def get(self, query: dict[str, Any], max_age_days: float = MAX_AGE_DAYS) -> dict[str, Any] | None:
        row = self._run("SELECT result, created FROM evidence WHERE key = ?", (cache_key(query),))
        if row is None or time.time() - row[1] > max_age_days * 86400:
            return None
        return json.loads(row[0])

    def put(self, query: dict[str, Any], result: dict[str, Any]) -> None:
        if result.get("status") != "verified":
            return
        self._run("INSERT OR REPLACE INTO evidence VALUES (?, ?, ?, ?)",
                  (cache_key(query), json.dumps(query), json.dumps(result, ensure_ascii=False), time.time()))
