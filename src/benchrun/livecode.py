"""Opt-in LiveCodeBench lite, with host inference and container-only execution."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import re
import sqlite3
from contextlib import AsyncExitStack, closing, contextmanager
from pathlib import Path
from uuid import uuid4

from ._lcb_data import PACKS, REVISION, fetch_lcb, lcb_catalog, problems, selected, test_cases
from ._lcb_sandbox import IMAGE, grade, prepare_image, require_image
from .config import RunConfig
from .domain import canonical_json
from .provider import ChatClient, normalize_base_url
from .serving import BACKENDS, resolve_local_model, serve_local

__all__ = ["register_lcb", "run_lcb", "lcb_catalog", "fetch_lcb"]
_GRADER = "benchrun-lcb-python-v1"
_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}\Z")
_FENCE = re.compile(r"^```(?:python(?:3)?|py)?[ \t]*\r?\n(.*?)^```[ \t]*\r?$", re.I | re.M | re.S)


def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def register_lcb(subparsers) -> None:
    parser = subparsers.add_parser("lcb", help="optional LiveCodeBench Python execution pack")
    parser.set_defaults(handler=run_lcb)
    subs = parser.add_subparsers(dest="lcb_action", required=True)
    subs.add_parser("list", help="list download sizes, filenames and local availability (no network)")
    fetch = subs.add_parser("fetch", help="download and verify only the selected shards")
    run = subs.add_parser("run", help="generate one Python answer per problem and run public + private tests")
    for sub in (fetch, run):
        sub.add_argument("packs", nargs="+", choices=PACKS, help="deltaN = one shard; release_v6 = all six")
    subs.add_parser("prepare", help="explicitly pull the one pinned Python sandbox image")
    endpoint = run.add_mutually_exclusive_group(required=True)
    endpoint.add_argument("--base-url", help="OpenAI-compatible chat API base URL, including /v1 if needed")
    endpoint.add_argument("--model-path", type=Path, help="serve local model weights on loopback")
    run.add_argument("--backend", choices=BACKENDS, default="auto", help="launcher for --model-path")
    run.add_argument("--model", help="required with --base-url")
    run.add_argument("--api-key-env", help="name of the environment variable holding the endpoint token")
    run.add_argument("--run-id", help="optional checkpoint name; defaults to a fresh UUID")
    run.add_argument("--limit", type=_positive, help="first N matching problems in shard/file order (default: all)")
    run.add_argument("--question-id", action="append", default=[], help="select [platform/]question_id; repeatable")
    run.add_argument("--max-tokens", type=_positive, help="optional output token limit")
    run.add_argument("--token-field", choices=("max_tokens", "max_completion_tokens"), default="max_tokens")
    run.add_argument("--case-timeout", type=_positive, default=10, help="wall seconds per test including docker exec")
    run.add_argument("--timeout", type=_positive, default=120, help="model request timeout in seconds")
    run.add_argument("--startup-timeout", type=_positive, default=300, help="local model startup timeout in seconds")
    for action in ("resume", "status"):
        subs.add_parser(action, help=f"{action} a named LCB checkpoint").add_argument("run_id")


def _config(args) -> dict:
    if args.model_path is not None:
        if args.model is not None or args.api_key_env is not None:
            raise ValueError("--model and --api-key-env apply only to --base-url")
        managed = resolve_local_model(args.model_path, args.backend)
        model, base = managed.request_model, None
    else:
        if args.backend != "auto" or not args.model or not args.model.strip():
            raise ValueError("--base-url requires --model; --backend is only for --model-path")
        if args.api_key_env is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", args.api_key_env):
            raise ValueError("--api-key-env must be an environment variable name, not a credential")
        managed = None
        model, base = args.model.strip(), normalize_base_url(args.base_url)
    return {"dataset": REVISION, "grader": _GRADER, "image": IMAGE, "shards": selected(args.packs),
            "model": model, "base_url": base, "api_key_env": args.api_key_env, "limit": args.limit,
            "question_ids": sorted(set(args.question_id)), "max_tokens": args.max_tokens,
            "token_field": args.token_field, "case_timeout": args.case_timeout,
            "timeout": args.timeout, "startup_timeout": args.startup_timeout,
            "model_path": str(managed.path) if managed else None,
            "backend": managed.backend if managed else None,
            "fingerprint": managed.fingerprint if managed else None}


def _directory(home: Path, run_id: str) -> Path:
    if not _ID.fullmatch(run_id):
        raise ValueError("LCB run ID must be 1–80 alphanumeric/dash/underscore/dot characters, starting alphanumeric")
    return home / "lcb-runs" / run_id


@contextmanager
def _checkpoint(directory: Path, config: dict | None):
    if config is None and not (directory / "run.sqlite3").is_file():
        raise ValueError(f"LCB run not found: {directory.name}")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"LCB run is already active: {directory.name}") from exc
        with closing(sqlite3.connect(directory / "run.sqlite3")) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS run(config TEXT NOT NULL, complete INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS items(id TEXT PRIMARY KEY, shard TEXT NOT NULL,
                    answer TEXT NOT NULL, usage TEXT NOT NULL, result TEXT);
            """)
            saved = db.execute("SELECT config FROM run").fetchone()
            if saved is None:
                if config is None:
                    raise ValueError("incomplete run initialization; repeat the original run command")
                with db:
                    db.execute("INSERT INTO run VALUES (?,0)", (canonical_json(config),))
            else:
                if config is not None and saved[0] != canonical_json(config):
                    raise ValueError("LCB checkpoint configuration differs; choose another --run-id or use lcb resume")
                config = json.loads(saved[0])
            yield db, config


def _summary(db: sqlite3.Connection, run_id: str) -> dict:
    done = bool(db.execute("SELECT complete FROM run").fetchone()[0])
    counts = {}
    for (value,) in db.execute("SELECT result FROM items WHERE result IS NOT NULL"):
        verdict = json.loads(value)["verdict"]
        counts[verdict] = counts.get(verdict, 0) + 1
    evaluated = sum(counts.values())
    return {"run_id": run_id, "complete": done, "generated": db.execute("SELECT count(*) FROM items").fetchone()[0],
            "evaluated": evaluated, "verdicts": counts,
            "pass@1": counts.get("pass", 0) / evaluated if done and evaluated else None}


def _prompt(row: dict, function: str | None) -> str:
    request = (f"Implement the supplied Python signature for `{function}`. Return the result; do not read stdin.\n"
               + row['starter_code'] if function else "Write a complete program that reads stdin and writes stdout.")
    return f"{row['question_content']}\n\n{request}\nUse Python 3 with standard-library imports. Return only your code."


def _source(answer: str) -> str:
    matches = _FENCE.findall(answer)
    return matches[-1].strip() if matches else answer.strip()


async def _evaluate(home: Path, directory: Path, db: sqlite3.Connection, cfg: dict) -> None:
    if (cfg['dataset'], cfg['grader'], cfg['image']) != (REVISION, _GRADER, IMAGE):
        raise ValueError("checkpoint uses a different dataset, grader, or image")
    require_image()
    managed = resolve_local_model(Path(cfg['model_path']), cfg['backend']) if cfg['model_path'] else None
    if managed and managed.fingerprint != cfg['fingerprint']:
        raise ValueError("local model changed since this LCB run was created")
    wanted = set(cfg['question_ids'])
    found = set()
    seen = set()
    counts = {r["name"]: r["rows"] for r in lcb_catalog(home)}
    shard_counts = [counts[f"lcb:{s}"] for s in cfg["shards"]]
    total = sum(shard_counts) if all(n is not None for n in shard_counts) else None
    if wanted:
        # A bare ID may match different platforms. Don't claim an exact
        # denominator until the selection has been resolved.
        total = len(wanted) if all("/" in k for k in wanted) else None
    if total is not None and cfg["limit"]:
        total = min(total, cfg["limit"])
    async with AsyncExitStack() as stack:
        client = None
        for shard, row in problems(home, cfg['shards']):
            qid = str(row['question_id'])
            identifier = f"{row['platform']}/{qid}"
            match = {identifier, qid} & wanted
            if wanted and not match:
                continue
            found.update(match)
            if identifier in seen:
                raise ValueError(f"duplicate dataset identifier: {identifier}")
            seen.add(identifier)
            existing = db.execute("SELECT answer,result FROM items WHERE id=?", (identifier,)).fetchone()
            if existing is None or existing[1] is None:
                function, cases = test_cases(row)
                if existing is None:
                    if client is None:
                        base = cfg['base_url']
                        if managed:
                            base = await stack.enter_async_context(serve_local(
                                managed, log_path=directory / 'launcher.log', startup_timeout=cfg['startup_timeout']))
                        credential = RunConfig(base, cfg['model'], api_key_env=cfg['api_key_env']).api_key()
                        client = await stack.enter_async_context(ChatClient(
                            base, api_key=credential, timeout=cfg['timeout'], trust_env=managed is None))
                    payload = {"model": cfg['model'], "messages": [{"role": "user", "content": _prompt(row, function)}]}
                    if cfg['max_tokens'] is not None:
                        payload[cfg['token_field']] = cfg['max_tokens']
                    generation = await client.generate(payload)
                    answer = generation.text
                    with db:
                        db.execute("INSERT INTO items VALUES (?,?,?,?,NULL)",
                                   (identifier, shard, answer, canonical_json(generation.usage)))
                else:
                    answer = existing[0]
                result = await grade(_source(answer), cases, function, cfg['case_timeout'])
                with db:
                    db.execute("UPDATE items SET result=? WHERE id=?", (canonical_json(result), identifier))
                progress = f"{len(seen)}/{total} ({len(seen) / total:.1%})" if total else f"{len(seen)} graded"
                print(f"{progress} {identifier}: {result['verdict']} ({result['passed']}/{result['cases']})",
                      flush=True)
                del cases
            if cfg['limit'] and len(seen) >= cfg['limit']:
                break
        if not seen:
            raise ValueError("no LCB items matched the requested selection")
        if wanted - found and (not cfg['limit'] or len(seen) < cfg['limit']):
            raise ValueError(f"unknown question IDs: {', '.join(sorted(wanted - found))}")
        with db:
            db.execute("UPDATE run SET complete=1")


def run_lcb(args: argparse.Namespace, home: Path) -> int:
    action = args.lcb_action
    if action == "list":
        print(json.dumps(lcb_catalog(home), indent=2))
    elif action == "fetch":
        print(json.dumps(fetch_lcb(args.packs, home), indent=2))
    elif action == "prepare":
        prepare_image()
        print(f"Ready: {IMAGE}")
    else:
        run_id = args.run_id if args.run_id is not None else uuid4().hex
        directory = _directory(home, run_id)
        if action == "status":
            path = directory / "run.sqlite3"
            if not path.is_file():
                raise ValueError(f"LCB run not found: {run_id}")
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                print(json.dumps(_summary(db, run_id), indent=2))
        else:
            with _checkpoint(directory, _config(args) if action == "run" else None) as (db, cfg):
                print(f"LCB run {run_id}; resume with: benchrun lcb resume {run_id}", flush=True)
                if not db.execute("SELECT complete FROM run").fetchone()[0]:
                    asyncio.run(_evaluate(home, directory, db, cfg))
                print(json.dumps(_summary(db, run_id), indent=2))
    return 0
