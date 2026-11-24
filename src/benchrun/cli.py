"""Command-line interface for benchmarks, runs, and local cache management."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import signal
import sqlite3
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .benchmarks import catalog, fetch_dataset, import_dataset, prepare
from .cache import ResponseCache
from .config import RunConfig, state_home
from .domain import BenchmarkPlan
from .engine import execute, progress_fraction
from .livecode import fetch_lcb, lcb_catalog, register_lcb
from .omniscience import validate_judge
from .planning import build_plan
from .provider import ProviderError, normalize_base_url
from .report import summarize
from .runs import RunStore, create_run, list_runs, open_run, run_lease
from .serving import BACKENDS, ServingError, resolve_local_model
from .swe import fetch_swe, register_swe, swe_catalog

_CACHE = "response-cache.sqlite3"


def _show_json(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2%}"


def _show_report(report: dict[str, Any]) -> None:
    meta = report["run"]
    print(f"{meta['run_id']}  {meta['status']}  model={meta['config']['model']}")
    if meta["error"]:
        print(f"  error: {meta['error']}")
    if report["scoring"] == "regraded":
        print("  Offline re-score (saved results are unchanged)")
    elif report["scoring"] == "mixed":
        print("  Offline re-score; AA-Omniscience uses its saved judge decisions")
    for stats in [*report["benchmarks"], report["overall"]]:
        name = stats.get("name", "overall")
        done = progress_fraction(stats["completed"], stats["planned"])
        usage = stats["observed_provider_usage"]
        counts = " ".join(f"{label}={usage[key]}" for key, label in (
            ("prompt_tokens", "input"), ("completion_tokens", "output"),
            ("reasoning_tokens", "reasoning"),
        ) if key in usage)
        print(f"  {name:20} {done:22} strict={_percent(stats['accuracy_strict'])} "
              f"valid={_percent(stats['accuracy_valid'])} invalid={stats['invalid']} "
              f"cached={stats['cache_hits']}" + (f"  tokens: {counts}" if counts else ""))
        if (metric := stats.get("omniscience")) is not None:
            index = metric["index"]
            print(f"    AA-Omniscience Public index: {index if index is not None else 'n/a'}"
                  f"  correct={metric['correct']} incorrect={metric['incorrect']}"
                  f" partial={metric['partial_answer']} abstained={metric['not_attempted']}"
                  f" invalid={metric['invalid']}")


async def _execute_until_stopped(store: RunStore, cache: Path, *, quiet: bool) -> None:
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    if task is not None:
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        await execute(store, cache, progress_stream=None if quiet else sys.stderr)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def _execute(home: Path, run_id: str, *, quiet: bool, resume: bool) -> int:
    with run_lease(home, run_id), open_run(home, run_id, writable=True) as store:
        if resume:
            store.verify()
        try:
            asyncio.run(_execute_until_stopped(store, home / _CACHE, quiet=quiet))
        except (KeyboardInterrupt, asyncio.CancelledError) as exc:
            print(f"Interrupted. Resume run {run_id} with `benchrun resume {run_id}` "
                  "using the same state directory.", file=sys.stderr)
            return 130 if isinstance(exc, KeyboardInterrupt) else 143
        _show_report(summarize(store))
    return 0


def _run_inputs(
    args: argparse.Namespace, home: Path, *, validate_credential: bool,
) -> tuple[RunConfig, list[BenchmarkPlan]]:
    names = [name.strip() for group in args.bench for name in group.split(",")]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("--bench expects nonempty, distinct benchmark names")
    for name in names:
        group, sep, _ = name.partition(":")
        if sep and group in {"swe", "lcb"}:
            raise ValueError(f"{name} uses the isolated runner; see `benchrun {group} run --help`")
    has_judged_benchmark = "aa_omniscience_public" in names
    if not has_judged_benchmark and any((args.judge_base_url, args.judge_model, args.judge_api_key_env,
                                         args.judge_omit_effort)):
        raise ValueError("judge options apply only to aa_omniscience_public")
    if args.model_path is not None:
        if args.model is not None or args.api_key_env is not None:
            raise ValueError("--model and --api-key-env apply to --base-url, not --model-path")
        managed = resolve_local_model(args.model_path, args.backend)
        base_url, model = None, managed.path.name
    else:
        if args.backend != "auto":
            raise ValueError("--backend requires --model-path")
        if not args.model or not args.model.strip():
            raise ValueError("--base-url requires a nonempty --model")
        base_url, model = normalize_base_url(args.base_url), args.model.strip()
        managed = None
    if args.api_key_env is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", args.api_key_env):
        raise ValueError("--api-key-env expects an environment variable name, not a token")
    config = RunConfig(
        base_url=base_url, model=model, api_key_env=args.api_key_env,
        concurrency=args.concurrency, timeout=args.timeout, max_attempts=args.max_attempts,
        samples=args.samples, sample_seed=args.sample_seed, max_tokens=args.max_tokens,
        token_field=args.token_field, temperature=args.temperature, request_seed=args.request_seed,
        reasoning_effort=args.reasoning_effort, use_cache=not args.no_cache,
        cache_namespace=args.cache_namespace,
        model_path=str(managed.path) if managed else None,
        backend=managed.backend if managed else None,
        model_fingerprint=managed.fingerprint if managed else None,
        startup_timeout=args.startup_timeout,
        judge_base_url=normalize_base_url(args.judge_base_url) if args.judge_base_url else None,
        judge_model=args.judge_model, judge_api_key_env=args.judge_api_key_env,
        judge_send_effort=not args.judge_omit_effort,
    )
    validate_judge(config, required=validate_credential and has_judged_benchmark)
    if validate_credential:
        config.api_key()
    local_files = {}
    for value in args.dataset:
        name, marker, path = value.partition("=")
        if not marker or not path or name not in names or name in local_files:
            raise ValueError("--dataset expects one BENCHMARK=PATH per selected benchmark")
        local_files[name] = Path(path).expanduser()
    plans = [prepare(name, home / "datasets", samples=config.samples, seed=config.sample_seed,
                     source=local_files.get(name)) for name in names]
    return config, plans


def _plan(args: argparse.Namespace, home: Path) -> int:
    config, plans = _run_inputs(args, home, validate_credential=False)
    preview = build_plan(home, config, plans)
    if args.json:
        _show_json(preview)
        return 0
    endpoint = f"{config.backend}: {config.model_path}" if config.model_path else config.base_url
    print(f"{config.model} @ {endpoint}")
    limit = preview["output_token_limit"]
    print(f"Output limit: {config.token_field}={limit}" if limit is not None
          else "Output limit: not sent; gateway policy applies")
    if limit is None and config.backend == "mlx":
        print("  MLX-LM normally defaults to 512 output tokens when no limit is sent.")
    for bench in preview["benchmarks"]:
        print(f"  {bench['name']}: {bench['planned']} items; {bench['expected_response']}")
        print(f"    Longest prompt: {bench['longest_prompt_chars']:,} characters (not tokens)")
        observed = bench["observations"]
        if observed is None:
            print("    No comparable measurements; use a small uncapped run with --no-cache.")
            continue
        p95, completion_max, prompt_max = (
            observed[key] if observed[key] is not None else "n/a"
            for key in ("completion_p95", "completion_max", "prompt_max")
        )
        print(f"    Measured in {observed['run_id']}: completion p95={p95}, "
              f"max={completion_max} tokens (n={observed['completion_samples']}); "
              f"prompt max={prompt_max}; truncated={observed['truncated']}; "
              f"missing completion usage={observed['missing_completion_usage']}")
        recommendation = bench["recommended_max_tokens"]
        if recommendation is None:
            print("    No limit recommended: incomplete or truncated usage.")
        else:
            print(f"    Suggested optional limit: {recommendation} tokens "
                  "(covers observed responses only; not applied)")
    return 0


def _run(args: argparse.Namespace, home: Path) -> int:
    config, plans = _run_inputs(args, home, validate_credential=True)
    run_id = create_run(home, config, plans)
    print(f"Run ID: {run_id}", flush=True)
    return _execute(home, run_id, quiet=args.quiet, resume=False)


def _resume(args: argparse.Namespace, home: Path) -> int:
    return _execute(home, args.run_id, quiet=args.quiet, resume=True)


def _size_text(size: int | None) -> str:
    if size is None:
        return "-"
    if size >= 1_000_000:
        return f"{size / 1_000_000:.2f} MB"
    if size >= 1_000:
        return f"{size / 1_000:.1f} kB"
    return f"{size} B"


def _benchmarks(args: argparse.Namespace, home: Path) -> int:
    entries = [*catalog(home / "datasets"), *lcb_catalog(home), *swe_catalog(home)]
    if args.json:
        _show_json(entries)
    else:
        print(f"{'BENCHMARK':22} {'SOURCE':9} {'READY':5} {'ROWS':>7} {'SIZE':>10}  LICENSE")
        for row in entries:
            count = row.get("rows")
            print(f"{row['name']:22} {row['availability']:9} {'yes' if row['ready'] else 'no':5}"
                  f" {count if count is not None else '?':>7} {_size_text(row.get('data_bytes')):>10}"
                  f"  {row['license']}")
    return 0


def _dataset_fetch(args: argparse.Namespace, home: Path) -> int:
    directory = home / "datasets"
    group, sep, pack = args.name.partition(":")
    if sep and group == "lcb":
        _show_json(fetch_lcb([pack], home))
        return 0
    if sep and group == "swe":
        _show_json(fetch_swe(pack, home))
        return 0
    entry = next((row for row in catalog(directory) if row["name"] == args.name), None)
    if entry is not None and "-NC-" in entry["license"] and not args.accept_terms:
        raise ValueError(f"{args.name} is {entry['license']}; pass --accept-terms if you agree")
    _show_json(fetch_dataset(args.name, directory))
    return 0


def _dataset_import(args: argparse.Namespace, home: Path) -> int:
    _show_json(import_dataset(args.name, args.file, home / "datasets"))
    return 0


def _runs_list(args: argparse.Namespace, home: Path) -> int:
    rows = list_runs(home)
    if args.json:
        _show_json(rows)
    elif not rows:
        print("No runs.")
    else:
        for row in rows[:args.limit]:
            done = progress_fraction(row["completed"], row["planned"])
            print(f"{row['run_id']}  {row['status']:11} {done:20} {row['model']}")
    return 0


def _runs_status(args: argparse.Namespace, home: Path) -> int:
    with open_run(home, args.run_id) as store:
        data = summarize(store, rescore=args.rescore)
    _show_json(data) if args.json else _show_report(data)
    return 0


def _runs_verify(args: argparse.Namespace, home: Path) -> int:
    with open_run(home, args.run_id) as store:
        store.verify()
        counts = store.counts().values()
        done = progress_fraction(sum(n for _, n in counts), sum(n for n, _ in counts))
    print(f"Verified {args.run_id}: {done}")
    return 0


def _runs_export(args: argparse.Namespace, home: Path) -> int:
    with open_run(home, args.run_id) as store:
        if args.format == "jsonl":
            for row in store.export_rows():
                print(json.dumps({"run_id": args.run_id, **row}, ensure_ascii=False, allow_nan=False))
        else:
            _show_json(summarize(store))
    return 0


def _cache_info(args: argparse.Namespace, home: Path) -> int:
    path = home / _CACHE
    if path.exists():
        with ResponseCache(path) as cache:
            info = cache.info()
    else:
        info = {"entries": 0, "payload_bytes": 0}
    _show_json({"path": str(path), **info})
    return 0


def _cache_list(args: argparse.Namespace, home: Path) -> int:
    path = home / _CACHE
    rows = []
    if path.exists():
        with ResponseCache(path) as cache:
            rows = cache.list(limit=args.limit)
    _show_json(rows)
    return 0


def _cache_clear(args: argparse.Namespace, home: Path) -> int:
    if not args.yes:
        raise ValueError("cache clear requires --yes; run checkpoints are never deleted")
    path = home / _CACHE
    count = 0
    if path.exists():
        with ResponseCache(path) as cache:
            count = cache.clear(model=args.model)
    print(f"Removed {count} cached responses. Run checkpoints unchanged.")
    return 0


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or greater")
    return number


def _timeout(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than 0")
    return number


def _temperature(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 2:
        raise argparse.ArgumentTypeError("must be between 0 and 2")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchrun", description="BenchFetch: resumable LLM benchmarks.",
    )
    parser.add_argument("--home", metavar="DIR", help="state directory (override BENCHRUN_HOME)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    register_lcb(commands)
    register_swe(commands)

    settings = argparse.ArgumentParser(add_help=False)
    endpoint = settings.add_mutually_exclusive_group(required=True)
    endpoint.add_argument("--base-url", help="OpenAI-compatible API base, including /v1 if required")
    endpoint.add_argument("--model-path", type=Path, help="start a local server for this model file or directory")
    settings.add_argument("--model", help="served model ID (required with --base-url)")
    settings.add_argument("--backend", choices=BACKENDS, default="auto",
                          help="override automatic local backend detection")
    settings.add_argument("--startup-timeout", type=_timeout, default=300.0,
                          help="seconds to wait for an auto-started server")
    settings.add_argument("--bench", action="append", required=True, help="benchmark name(s), comma-separated or repeated")
    settings.add_argument("--dataset", action="append", default=[], metavar="BENCHMARK=PATH",
                          help="use a local file or directory for a selected benchmark")
    settings.add_argument("--api-key-env", metavar="VAR", help="explicit environment variable for the bearer token")
    settings.add_argument("--judge-base-url", help="independent grading endpoint for AA-Omniscience Public")
    settings.add_argument("--judge-model", help="served model ID used for AA grading")
    settings.add_argument("--judge-api-key-env", metavar="VAR", help="variable containing the judge credential")
    settings.add_argument("--judge-omit-effort", action="store_true",
                          help="omit reasoning_effort for graders that reject it (non-reference protocol)")
    settings.add_argument("--samples", type=_nonnegative, default=50, help="items per benchmark; 0 = all (default: 50)")
    settings.add_argument("--sample-seed", type=int, default=42)
    settings.add_argument("--concurrency", type=_positive, default=4)
    settings.add_argument("--timeout", type=_timeout, default=120.0, help="per-attempt HTTP timeout in seconds")
    settings.add_argument("--max-attempts", type=_positive, default=3)
    settings.add_argument("--max-tokens", type=_positive, help="explicit output limit (omitted by default)")
    settings.add_argument("--token-field", choices=("max_tokens", "max_completion_tokens"), default="max_tokens")
    settings.add_argument("--temperature", type=_temperature, help="omit to use the gateway's default")
    settings.add_argument("--request-seed", type=int, help="send seed to the gateway; independent of --sample-seed")
    settings.add_argument("--reasoning-effort", help="send only when supported by the gateway")
    settings.add_argument("--no-cache", action="store_true", help="disable response reuse, not checkpointing")
    settings.add_argument("--cache-namespace", default="", help="separate server revisions/configurations with the same URL and model")

    plan = commands.add_parser("plan", parents=[settings],
                               help="preview expected answers and measured token usage without calling the gateway")
    plan.add_argument("--json", action="store_true")
    plan.set_defaults(handler=_plan)

    run = commands.add_parser("run", parents=[settings], help="create a new run and assign a run ID")
    run.add_argument("--quiet", action="store_true", help="hide live progress")
    run.set_defaults(handler=_run)

    resume = commands.add_parser("resume", help="continue a run's unfinished items by run ID")
    resume.add_argument("run_id")
    resume.add_argument("--quiet", action="store_true")
    resume.set_defaults(handler=_resume)

    benches = commands.add_parser("benchmarks", help="list available benchmark datasets and versions")
    benches.add_argument("--json", action="store_true")
    benches.set_defaults(handler=_benchmarks)

    datasets = commands.add_parser("datasets", help="fetch pinned data or import local datasets")
    data_commands = datasets.add_subparsers(dest="data_command", required=True)
    fetch = data_commands.add_parser("fetch", help="download and verify a catalog dataset")
    fetch.add_argument("name")
    fetch.add_argument("--accept-terms", action="store_true", help="accept the dataset's noncommercial terms")
    fetch.set_defaults(handler=_dataset_fetch)
    load = data_commands.add_parser("import", help="install a gated dataset or a local:NAME JSONL")
    load.add_argument("name")
    load.add_argument("file", type=Path)
    load.set_defaults(handler=_dataset_import)

    runs = commands.add_parser("runs", help="inspect, verify, export, or re-score runs")
    run_commands = runs.add_subparsers(dest="runs_command", required=True)
    listing = run_commands.add_parser("list", help="show run IDs and progress")
    listing.add_argument("--limit", type=_positive, default=20)
    listing.add_argument("--json", action="store_true")
    listing.set_defaults(handler=_runs_list)
    for name, regrade in (("status", False), ("rescore", True)):
        status = run_commands.add_parser(name, help="grade saved responses again" if regrade else "inspect a run")
        status.add_argument("run_id")
        status.add_argument("--json", action="store_true")
        status.set_defaults(handler=_runs_status, rescore=regrade)
    verify = run_commands.add_parser("verify", help="check SQLite integrity and the frozen plan hash")
    verify.add_argument("run_id")
    verify.set_defaults(handler=_runs_verify)
    export = run_commands.add_parser("export", help="write the report or per-item records to stdout")
    export.add_argument("run_id")
    export.add_argument("--format", choices=("json", "jsonl"), default="json")
    export.set_defaults(handler=_runs_export)

    cache = commands.add_parser("cache", help="manage the separate cross-run response cache")
    cache_commands = cache.add_subparsers(dest="cache_command", required=True)
    cache_commands.add_parser("info", help="show cache size and entry count").set_defaults(handler=_cache_info)
    entries = cache_commands.add_parser("list", help="list entry metadata (not response bodies)")
    entries.add_argument("--limit", type=_positive, default=50)
    entries.set_defaults(handler=_cache_list)
    clear = cache_commands.add_parser("clear", help="delete cached responses (requires --yes)")
    clear.add_argument("--model", help="delete only responses for this model")
    clear.add_argument("--yes", action="store_true")
    clear.set_defaults(handler=_cache_clear)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.handler(args, state_home(args.home))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except (OSError, ValueError, ProviderError, ServingError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
