from __future__ import annotations

from io import StringIO
from pathlib import Path

from benchrun.benchmarks import prepare
from benchrun.config import RunConfig
from benchrun.domain import Generation
from benchrun.engine import execute
from benchrun.report import summarize
from benchrun.runs import create_run, open_run, run_lease


async def test_commit_response_before_grading_can_be_recovered(tmp_path: Path) -> None:
    plan = prepare("arc_challenge", tmp_path / "datasets", samples=1, seed=13)
    # If resume needs the provider, the missing explicit credential fails before any request.
    config = RunConfig("http://127.0.0.1:1/v1", "test-model", api_key_env="BENCHRUN_TEST_MISSING_KEY")
    run_id = create_run(tmp_path, config, [plan])
    with run_lease(tmp_path, run_id), open_run(tmp_path, run_id, writable=True) as store:
        ordinal, = store.pending("arc_challenge")
        store.save_generation(ordinal, Generation("no final answer", "length", {}, 125.0, 1),
                              cache_hit=False)
        store.set_status("running")  # Simulate exit after the generation commit, before grading.

    with open_run(tmp_path, run_id) as store:
        assert store.metadata()["status"] == "interrupted"
        assert summarize(store)["overall"]["completed"] == 0

    with run_lease(tmp_path, run_id), open_run(tmp_path, run_id, writable=True) as store:
        await execute(store, tmp_path / "cache.sqlite3", progress_stream=StringIO())
        result = summarize(store)
    assert result["run"]["status"] == "completed"
    assert result["overall"]["incorrect"] == 1
    assert result["overall"]["invalid"] == 0
    assert result["overall"]["recorded_attempts"] == 1
    assert not (tmp_path / "cache.sqlite3").exists()
