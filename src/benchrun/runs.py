"""Durable per-run plans, an exclusive writer lease, and item checkpoints."""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
import sqlite3
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .config import RunConfig
from .domain import BenchmarkPlan, Generation, Item, Score, canonical_json
from .omniscience import BENCHMARK as OMNISCIENCE, validate_judge

_RUN_ID = re.compile(r"[0-9a-f]{32}")
_SCHEMA_VERSION = 4
_SCHEMA = """
CREATE TABLE run (
    run_id TEXT PRIMARY KEY,
    tool_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ready', 'running', 'interrupted', 'failed', 'completed')),
    config TEXT NOT NULL,
    plan_sha256 TEXT NOT NULL,
    error TEXT
);
CREATE TABLE benchmarks (
    position INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    revision TEXT NOT NULL,
    dataset_sha256 TEXT NOT NULL,
    grader_revision TEXT NOT NULL,
    max_tokens INTEGER CHECK (max_tokens > 0)
);
CREATE TABLE items (
    ordinal INTEGER PRIMARY KEY,
    bench TEXT NOT NULL REFERENCES benchmarks (name),
    item_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    target TEXT NOT NULL,
    category TEXT,
    generation TEXT,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    judge_generation TEXT,
    verdict TEXT CHECK (verdict IN ('correct', 'incorrect', 'partial_answer', 'not_attempted', 'invalid')),
    reason TEXT,
    prediction TEXT,
    error TEXT,
    UNIQUE (bench, item_id)
);
CREATE INDEX pending_items ON items (bench, ordinal) WHERE verdict IS NULL;
"""


@dataclass(frozen=True, slots=True)
class BenchmarkState:
    name: str
    revision: str
    dataset_sha256: str
    grader_revision: str
    max_tokens: int | None


@dataclass(frozen=True, slots=True)
class Work:
    ordinal: int
    item: Item
    generation: Generation | None


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _run_dir(home: Path, run_id: str) -> Path:
    if _RUN_ID.fullmatch(run_id) is None:
        raise ValueError("invalid run ID; use an ID from `benchrun runs list`")
    directory = home / "runs" / run_id
    if not (directory / "run.sqlite3").is_file():
        raise ValueError(f"run not found: {run_id}")
    return directory


@contextmanager
def run_lease(home: Path, run_id: str) -> Iterator[None]:
    """The OS releases the lease on process exit, even after an unhandled interruption."""
    directory = _run_dir(home, run_id)
    with (directory / "run.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"run {run_id} is already active") from exc
        yield


def _is_active(directory: Path) -> bool:
    try:
        with (directory / "run.lock").open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


def _plan_digest(db: sqlite3.Connection) -> str:
    digest = hashlib.sha256()
    for sql in (
        "SELECT tool_version, config FROM run",
        "SELECT * FROM benchmarks ORDER BY position",
        "SELECT ordinal, bench, item_id, prompt, target, category FROM items ORDER BY ordinal",
    ):
        for row in db.execute(sql):
            digest.update(canonical_json(tuple(row)).encode() + b"\n")
    return digest.hexdigest()


def create_run(home: Path, config: RunConfig, plans: list[BenchmarkPlan]) -> str:
    """Publish a run directory only after its entire plan is committed."""
    if not plans or any(not plan.items for plan in plans):
        raise ValueError("a run must plan at least one item for each selected benchmark")
    validate_judge(config, required=any(plan.name == OMNISCIENCE for plan in plans))
    run_id = uuid.uuid4().hex
    root = home / "runs"
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    now = _utc()
    with tempfile.TemporaryDirectory(prefix=".creating-", dir=root) as temp:
        stage = Path(temp)
        with closing(sqlite3.connect(stage / "run.sqlite3")) as db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(_SCHEMA)
            db.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            with db:
                db.execute("INSERT INTO run VALUES (?, ?, ?, ?, 'ready', ?, '', NULL)",
                           (run_id, __version__, now, now, canonical_json(asdict(config))))
                for position, plan in enumerate(plans):
                    db.execute("INSERT INTO benchmarks VALUES (?, ?, ?, ?, ?, ?)", (
                        position, plan.name, plan.revision, plan.dataset_sha256,
                        plan.grader_revision, config.max_tokens,
                    ))
                    db.executemany("""INSERT INTO items (bench, item_id, prompt, target, category)
                        VALUES (?, ?, ?, ?, ?)""", (
                        (plan.name, item.id, item.prompt, canonical_json(item.target), item.category)
                        for item in plan.items
                    ))
                db.execute("UPDATE run SET plan_sha256 = ?", (_plan_digest(db),))
        stage.rename(root / run_id)
    return run_id


class RunStore:
    def __init__(self, directory: Path, db: sqlite3.Connection) -> None:
        self.directory = directory
        self._db = db

    def metadata(self) -> dict[str, Any]:
        record = self._db.execute("SELECT * FROM run").fetchone()
        if record is None or record["run_id"] != self.directory.name:
            raise ValueError(f"invalid checkpoint for run {self.directory.name}")
        result = dict(record)
        result["config"] = json.loads(result["config"])
        if result["status"] == "running" and not _is_active(self.directory):
            result["status"] = "interrupted"
        return result

    def benchmarks(self) -> list[BenchmarkState]:
        return [BenchmarkState(*row) for row in self._db.execute("""SELECT name, revision,
            dataset_sha256, grader_revision, max_tokens FROM benchmarks ORDER BY position
        """)]

    def counts(self) -> dict[str, tuple[int, int]]:
        return {bench: (total, done) for bench, total, done in self._db.execute("""SELECT bench,
            COUNT(*), COUNT(verdict) FROM items GROUP BY bench
        """)}

    def pending(self, bench: str) -> list[int]:
        return [row[0] for row in self._db.execute("""SELECT ordinal FROM items
            WHERE bench = ? AND verdict IS NULL ORDER BY ordinal""", (bench,))]

    def needs_generation(self) -> bool:
        return self._db.execute("""SELECT EXISTS (SELECT 1 FROM items
            WHERE verdict IS NULL AND generation IS NULL)""").fetchone()[0] == 1

    def item(self, ordinal: int) -> Work:
        row = self._db.execute("""SELECT item_id, prompt, target, category, generation FROM items
            WHERE ordinal = ? AND verdict IS NULL""", (ordinal,)).fetchone()
        if row is None:
            raise RuntimeError(f"item {ordinal} is not pending")
        item = Item(row["item_id"], row["prompt"], json.loads(row["target"]), row["category"])
        generation = Generation(**json.loads(row["generation"])) if row["generation"] else None
        return Work(ordinal, item, generation)

    def set_status(self, status: str, *, error: str | None = None) -> None:
        with self._db:
            self._db.execute("UPDATE run SET status = ?, updated_at = ?, error = ?",
                             (status, _utc(), error))

    def save_generation(self, ordinal: int, generation: Generation, *, cache_hit: bool) -> None:
        with self._db:
            updated = self._db.execute("""UPDATE items SET generation = ?, cache_hit = ?, attempts = ?
                WHERE ordinal = ? AND generation IS NULL AND verdict IS NULL""", (
                canonical_json(asdict(generation)), int(cache_hit),
                0 if cache_hit else generation.attempts, ordinal,
            )).rowcount
            if updated != 1:
                raise RuntimeError(f"generation for item {ordinal} was already committed")

    def save_score(
        self, ordinal: int, score: Score, *, error: str | None = None, attempts: int | None = None,
        judge_generation: Generation | None = None,
    ) -> None:
        # Previous checkpoint schemas have no judge_generation column. Their
        # deterministic scores use the original update, with no migration needed.
        judge_set = ", judge_generation = ?" if judge_generation is not None else ""
        params = [score.verdict, score.reason, score.prediction, error, attempts]
        if judge_generation is not None:
            params.append(canonical_json(asdict(judge_generation)))
        with self._db:
            updated = self._db.execute(f"""UPDATE items SET verdict = ?, reason = ?, prediction = ?,
                error = ?, attempts = COALESCE(?, attempts){judge_set} WHERE ordinal = ? AND verdict IS NULL
            """, (*params, ordinal)).rowcount
            if updated != 1:
                raise RuntimeError(f"score for item {ordinal} was already committed")

    def scored_rows(self) -> Iterator[sqlite3.Row]:
        yield from self._db.execute("""SELECT bench, verdict, reason, generation, cache_hit, attempts,
            CASE WHEN bench = 'supergpqa' THEN target END AS supergpqa_target
            FROM items WHERE verdict IS NOT NULL ORDER BY ordinal
        """)

    def export_rows(self) -> Iterator[dict[str, Any]]:
        for row in self._db.execute("SELECT * FROM items ORDER BY ordinal"):
            item = dict(row)
            item["target"] = json.loads(item["target"])
            if item["generation"] is not None:
                item["generation"] = json.loads(item["generation"])
            if item.get("judge_generation") is not None:
                item["judge_generation"] = json.loads(item["judge_generation"])
            item["cache_hit"] = bool(item["cache_hit"])
            yield item

    def verify(self) -> None:
        result = [row[0] for row in self._db.execute("PRAGMA integrity_check")]
        if result != ["ok"] or self._db.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("checkpoint database failed its integrity check")
        meta = self.metadata()
        if _plan_digest(self._db) != meta["plan_sha256"]:
            raise ValueError("checkpoint plan does not match its recorded SHA-256")
        if meta["status"] == "completed" and any(done != total for total, done in self.counts().values()):
            raise ValueError("completed run still has pending items")


@contextmanager
def open_run(home: Path, run_id: str, *, writable: bool = False) -> Iterator[RunStore]:
    directory = _run_dir(home, run_id)
    mode = "rw" if writable else "ro"
    url = (directory / "run.sqlite3").resolve().as_uri() + f"?mode={mode}"
    with closing(sqlite3.connect(url, uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        if writable:
            db.execute("PRAGMA synchronous = FULL")
        if db.execute("PRAGMA user_version").fetchone()[0] not in (1, 2, 3, _SCHEMA_VERSION):
            raise ValueError(f"unsupported checkpoint schema for run {run_id}")
        if not writable:
            db.execute("BEGIN")  # One consistent view while a runner is committing items.
        yield RunStore(directory, db)


def list_runs(home: Path) -> list[dict[str, Any]]:
    root = home / "runs"
    if not root.is_dir():
        return []
    rows = []
    for directory in root.iterdir():
        if not _RUN_ID.fullmatch(directory.name) or not (directory / "run.sqlite3").is_file():
            continue
        with open_run(home, directory.name) as store:
            meta = store.metadata()
            counts = store.counts().values()
            rows.append({
                "run_id": meta["run_id"], "status": meta["status"], "model": meta["config"]["model"],
                "created_at": meta["created_at"], "planned": sum(total for total, _ in counts),
                "completed": sum(done for _, done in counts),
            })
    return sorted(rows, key=lambda row: (row["created_at"], row["run_id"]), reverse=True)
