"""Optional cross-run response reuse, independent of all run checkpoints."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from types import TracebackType
from typing import Any

from .domain import Generation, canonical_json


class ResponseCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        self._db = sqlite3.connect(path, timeout=10)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("""CREATE TABLE IF NOT EXISTS responses (
                key TEXT PRIMARY KEY,
                endpoint TEXT NOT NULL,
                model TEXT NOT NULL,
                stored_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                generation TEXT NOT NULL
            )""")
        except BaseException:
            self._db.close()
            raise

    def __enter__(self) -> ResponseCache:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._db.close()

    def get(self, key: str) -> Generation | None:
        row = self._db.execute("SELECT generation FROM responses WHERE key = ?", (key,)).fetchone()
        return Generation(**json.loads(row["generation"])) if row is not None else None

    def put(self, key: str, endpoint: str, model: str, generation: Generation) -> None:
        with self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO responses (key, endpoint, model, generation) VALUES (?, ?, ?, ?)",
                (key, endpoint, model, canonical_json(asdict(generation))),
            )

    def info(self) -> dict[str, int]:
        row = self._db.execute("""SELECT COUNT(*) AS entries,
            COALESCE(SUM(length(CAST(generation AS BLOB))), 0) AS payload_bytes FROM responses
        """).fetchone()
        return dict(row)

    def list(self, *, limit: int) -> list[dict[str, Any]]:
        return [dict(row) for row in self._db.execute("""SELECT key, endpoint, model, stored_at,
            length(CAST(generation AS BLOB)) AS payload_bytes FROM responses
            ORDER BY stored_at DESC, key LIMIT ?
        """, (limit,))]

    def clear(self, *, model: str | None) -> int:
        with self._db:
            if model is None:
                return self._db.execute("DELETE FROM responses").rowcount
            return self._db.execute("DELETE FROM responses WHERE model = ?", (model,)).rowcount


def credential_scope(api_key: str | None) -> str | None:
    return hashlib.sha256(api_key.encode()).hexdigest() if api_key is not None else None


def response_key(
    endpoint: str,
    body: dict[str, Any],
    *,
    namespace: str,
    credential: str | None,
) -> str:
    fingerprint = canonical_json({
        "format": 1,
        "endpoint": endpoint,
        "body": body,
        "namespace": namespace,
        "credential": credential,
    })
    return hashlib.sha256(fingerprint.encode()).hexdigest()
