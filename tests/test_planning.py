from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from benchrun.config import RunConfig
from benchrun.domain import BenchmarkPlan, Generation, Item, Score
from benchrun.planning import build_plan
from benchrun.runs import create_run, open_run

_CONFIG = RunConfig("http://127.0.0.1:1/v1", "test-model", api_key_env="UNSET_TEST_CREDENTIAL")


def _plan(name: str = "choices", count: int = 1) -> BenchmarkPlan:
    return BenchmarkPlan(name, "r1", "fixture_sha", "g1", [
        Item(str(i), "Réponds" * (i + 1), {"kind": "choice", "labels": "AB" if not i else "ABC"})
        for i in range(count)
    ])


def _record_run(
    home: Path,
    config: RunConfig,
    plan: BenchmarkPlan,
    *responses: tuple[Generation, bool],
    newer: bool = False,
    legacy_cap: int | None = None,
    status: str = "completed",
) -> str:
    run_id = create_run(home, config, [plan])
    with open_run(home, run_id, writable=True) as store:
        for ordinal, (generation, cache_hit) in zip(store.pending(plan.name), responses, strict=True):
            store.save_generation(ordinal, generation, cache_hit=cache_hit)
            store.save_score(ordinal, Score("incorrect", "fixture verdict does not determine usage"))
        store.set_status(status)
    with closing(sqlite3.connect(home / "runs" / run_id / "run.sqlite3")) as db, db:
        db.execute("UPDATE run SET created_at = ?", (f"2026-01-0{2 if newer else 1}T00:00:00Z",))
        if legacy_cap is not None:
            db.execute("PRAGMA user_version = 1")
            db.execute("UPDATE benchmarks SET max_tokens = ?", (legacy_cap,))
    return run_id


def _preview(home: Path, config: RunConfig, plan: BenchmarkPlan) -> dict[str, Any]:
    return build_plan(home, config, [plan])["benchmarks"][0]


def test_describes_actual_formats_without_estimates_or_state_creation(tmp_path: Path) -> None:
    home = tmp_path / "untouched"
    choices = _plan(count=2)
    other = [
        replace(choices, name=kind, items=[Item(kind, "Prompt", {"kind": kind})])
        for kind in ("number", "integer", "ifbench")
    ]
    config = replace(_CONFIG, max_tokens=411)
    result = build_plan(home, config, [choices, *other])
    assert not home.exists()
    assert result["base_url"] == config.base_url
    assert result["model"] == config.model
    assert result["output_token_limit"] == 411
    assert [row["expected_response"] for row in result["benchmarks"]] == [
        "a single choice letter (A, B, C)",
        "a final number as `#### <answer>`",
        "a final integer as `#### <answer>`",
        "a response satisfying the individual prompt's instructions",
    ]
    assert result["benchmarks"][0]["planned"] == 2
    assert result["benchmarks"][0]["longest_prompt_chars"] == 14
    assert all(row["observations"] is None and row["recommended_max_tokens"] is None
               for row in result["benchmarks"])


def test_replayed_and_ineligible_rows_do_not_mask_live_measurements(tmp_path: Path) -> None:
    plan = _plan(count=4)
    replay = Generation("", "length", {"completion_tokens": 900, "prompt_tokens": 800}, 1.0, 1)
    live = Generation("B", "stop", {"completion_tokens": 23, "prompt_tokens": 45,
                                     "reasoning_tokens": 22}, 1.0, 1)
    unobserved = Generation("", "end_turn", {}, 1.0, 1)
    filtered = Generation("not an answer", "content_filter", {}, 1.0, 1)
    run_id = _record_run(tmp_path, _CONFIG, plan, (replay, True), (live, False),
                         (unobserved, False), (filtered, False))
    _record_run(tmp_path, _CONFIG, _plan(), (live, True), newer=True)

    # Sampling and execution settings do not enter the request being measured.
    config = replace(_CONFIG, samples=1, concurrency=1, timeout=1.0, sample_seed=9,
                     use_cache=False, max_tokens=9, token_field="max_completion_tokens")
    result = _preview(tmp_path, config, _plan())
    assert result["observations"] == {
        "run_id": run_id,
        "completion_samples": 1,
        "completion_p95": 23,
        "completion_max": 23,
        "prompt_max": 45,
        "truncated": 0,
        "missing_completion_usage": 0,
    }
    assert result["recommended_max_tokens"] == 23


@pytest.mark.parametrize(("config_changes", "plan_changes", "legacy_cap", "status"), [
    ({"base_url": "http://127.0.0.1:2/v1"}, {}, None, "completed"),
    ({"model": "another-model"}, {}, None, "completed"),
    ({"temperature": 0.0}, {}, None, "completed"),
    ({"request_seed": 123}, {}, None, "completed"),
    ({"reasoning_effort": "low"}, {}, None, "completed"),
    ({"api_key_env": "OTHER_KEY"}, {}, None, "completed"),
    ({"cache_namespace": "other"}, {}, None, "completed"),
    ({"max_tokens": 9}, {}, None, "completed"),
    ({}, {"revision": "r2"}, None, "completed"),
    ({}, {"dataset_sha256": "other_sha"}, None, "completed"),
    ({}, {"grader_revision": "g2"}, None, "completed"),
    ({}, {}, 9, "completed"),
    ({}, {}, None, "failed"),
])
def test_incompatible_references_do_not_mask_comparable_usage(
    tmp_path: Path, config_changes: dict[str, Any], plan_changes: dict[str, Any],
    legacy_cap: int | None, status: str,
) -> None:
    plan = _plan()
    live = Generation("A", None, {"completion_tokens": 7}, 1.0, 1)
    run_id = _record_run(tmp_path, _CONFIG, plan, (live, False))
    _record_run(tmp_path, replace(_CONFIG, **config_changes), replace(plan, **plan_changes),
                (live, False), newer=True, legacy_cap=legacy_cap, status=status)
    result = _preview(tmp_path, replace(_CONFIG, max_tokens=9), plan)
    assert result["observations"]["run_id"] == run_id
    assert result["recommended_max_tokens"] == 7


@pytest.mark.parametrize(("finish", "text", "usage", "truncated", "missing"), [
    ("length", "", {"completion_tokens": 45}, 1, 0),
    ("max_tokens", "", {}, 1, 1),
    ("stop", "A", {"reasoning_tokens": 90, "total_tokens": 99}, 0, 1),
])
def test_withholds_cap_for_truncation_or_unknown_usage(
    tmp_path: Path, finish: str, text: str, usage: dict[str, int], truncated: int, missing: int,
) -> None:
    plan = _plan(count=2)
    measured = Generation("B", "stop_sequence", {"completion_tokens": 20}, 1.0, 1)
    _record_run(tmp_path, _CONFIG, _plan(), (measured, False))
    run_id = _record_run(tmp_path, _CONFIG, plan, (measured, False),
                         (Generation(text, finish, usage, 1.0, 1), False), newer=True)
    result = _preview(tmp_path, _CONFIG, plan)
    observed = result["observations"]
    assert observed["run_id"] == run_id
    assert observed["completion_max"] == max(20, usage.get("completion_tokens", 0))
    assert observed["completion_samples"] == 2 - missing
    assert observed["prompt_max"] is None
    assert observed["truncated"] == truncated
    assert observed["missing_completion_usage"] == missing
    assert result["recommended_max_tokens"] is None


def test_newest_run_with_only_unreported_usage_is_still_evidence(tmp_path: Path) -> None:
    plan = _plan()
    _record_run(tmp_path, _CONFIG, plan,
                (Generation("A", "stop", {"completion_tokens": 20}, 1.0, 1), False))
    run_id = _record_run(tmp_path, _CONFIG, plan,
                         (Generation("B", "completed", {"prompt_tokens": 50}, 1.0, 1), False),
                         newer=True)
    result = _preview(tmp_path, _CONFIG, plan)
    assert result["observations"] == {
        "run_id": run_id,
        "completion_samples": 0,
        "completion_p95": None,
        "completion_max": None,
        "prompt_max": 50,
        "truncated": 0,
        "missing_completion_usage": 1,
    }
    assert result["recommended_max_tokens"] is None


def test_recommends_measured_maximum_not_percentile_per_benchmark(tmp_path: Path) -> None:
    first, second = _plan(count=20), _plan("other")
    ordinary = Generation("A", "eos", {"completion_tokens": 3}, 1.0, 1)
    long = Generation("B", "end_turn", {"completion_tokens": 99}, 1.0, 1)
    first_id = _record_run(tmp_path, _CONFIG, first, *((ordinary, False),) * 19, (long, False))
    second_id = _record_run(tmp_path, _CONFIG, second, (ordinary, False), newer=True)

    preview = build_plan(tmp_path, _CONFIG, [first, second])
    assert preview["output_token_limit"] is None
    first_row, second_row = preview["benchmarks"]
    assert first_row["observations"]["run_id"] == first_id
    assert first_row["observations"]["completion_p95"] == 3
    assert first_row["recommended_max_tokens"] == 99
    assert second_row["observations"]["run_id"] == second_id
    assert second_row["recommended_max_tokens"] == 3
