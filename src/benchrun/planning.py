"""Preview response formats and compare measured usage from prior uncapped runs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import RunConfig
from .domain import BenchmarkPlan
from .runs import list_runs, open_run

_NORMAL_FINISHES = {None, "stop", "end_turn", "stop_sequence", "eos", "completed"}
_TRUNCATED_FINISHES = {"length", "max_tokens"}


def _expected_response(plan: BenchmarkPlan) -> str:
    kinds = {item.target["kind"] for item in plan.items}
    formats = []
    if "choice" in kinds:
        labels = {
            label for item in plan.items if item.target["kind"] == "choice"
            for label in item.target["labels"]
        }
        formats.append(f"a single choice letter ({', '.join(sorted(labels))})")
    if "number" in kinds:
        formats.append("a final number as `#### <answer>`")
    if "integer" in kinds:
        formats.append("a final integer as `#### <answer>`")
    if "math500" in kinds:
        formats.append(r"a final mathematical expression in \boxed{...}")
    if "arc_grid" in kinds:
        formats.append("JSON output grids for the test inputs")
    if "bbh" in kinds:
        formats.append("a task-specific final answer")
    if "text" in kinds:
        formats.append("a short exact text answer")
    if "omniscience" in kinds:
        formats.append("just the answer, or an explicit abstention if unsure")
    if kinds & {"ifeval", "ifbench"}:
        formats.append("a response satisfying the individual prompt's instructions")
    return "; ".join(formats) or "no responses planned"


def _compatible(saved: dict[str, Any], config: RunConfig) -> bool:
    return (
        saved.get("max_tokens") is None
        and (saved.get("base_url") or "").rstrip("/") == (config.base_url or "").rstrip("/")
        and saved.get("model_path") == config.model_path
        and saved.get("backend") == config.backend
        and saved.get("model_fingerprint") == config.model_fingerprint
        and saved["model"] == config.model
        and saved.get("temperature") == config.temperature
        and saved.get("request_seed") == config.request_seed
        and saved.get("reasoning_effort") == config.reasoning_effort
        and saved.get("api_key_env") == config.api_key_env
        and saved.get("cache_namespace", "") == config.cache_namespace
    )


@dataclass(slots=True)
class _Usage:
    completion: list[int] = field(default_factory=list)
    prompt_max: int | None = None
    truncated: int = 0
    missing_completion_usage: int = 0

    def record(self, generation: dict[str, Any]) -> None:
        finish = generation["finish_reason"]
        if finish in _TRUNCATED_FINISHES:
            self.truncated += 1
        elif finish not in _NORMAL_FINISHES or not generation["text"].strip():
            return

        usage = generation["usage"]
        # Reported completion usage already includes reasoning on OpenAI.
        if "completion_tokens" in usage:
            self.completion.append(usage["completion_tokens"])
        else:
            self.missing_completion_usage += 1
        prompt = usage.get("prompt_tokens")
        if prompt is not None and (self.prompt_max is None or prompt > self.prompt_max):
            self.prompt_max = prompt

    def observation(self, run_id: str) -> dict[str, Any] | None:
        count = len(self.completion)
        if not (count or self.truncated or self.missing_completion_usage):
            return None
        self.completion.sort()
        return {
            "run_id": run_id,
            "completion_samples": count,
            # Nearest-rank p95 is an observed integer token count.
            "completion_p95": self.completion[(95 * count + 99) // 100 - 1] if count else None,
            "completion_max": self.completion[-1] if count else None,
            "prompt_max": self.prompt_max,
            "truncated": self.truncated,
            "missing_completion_usage": self.missing_completion_usage,
        }


def _observations(
    home: Path, config: RunConfig, plans: list[BenchmarkPlan],
) -> dict[str, dict[str, Any]]:
    pending = {plan.name: (plan.revision, plan.dataset_sha256, plan.grader_revision) for plan in plans}
    observed = {}
    if not pending:
        return observed
    for run in list_runs(home):  # Newest first.
        if run["status"] != "completed" or run["model"] != config.model:
            continue
        run_id = run["run_id"]
        with open_run(home, run_id) as store:
            metadata = store.metadata()
            if metadata["status"] != "completed" or not _compatible(metadata["config"], config):
                continue
            usage = {
                bench.name: _Usage() for bench in store.benchmarks()
                if bench.max_tokens is None and pending.get(bench.name) == (
                    bench.revision, bench.dataset_sha256, bench.grader_revision,
                )
            }
            if not usage:
                continue
            for row in store.scored_rows():
                bench_usage = usage.get(row["bench"])
                if bench_usage is not None and not row["cache_hit"] and row["generation"] is not None:
                    bench_usage.record(json.loads(row["generation"]))
            for name, bench_usage in usage.items():
                observation = bench_usage.observation(run_id)
                if observation is not None:
                    observed[name] = observation
                    del pending[name]
        if not pending:
            break
    return observed


def build_plan(home: Path, config: RunConfig, plans: list[BenchmarkPlan]) -> dict[str, Any]:
    """Describe the selected prompts and report evidence without setting a token cap."""
    observations = _observations(home, config, plans)
    benchmarks = []
    for plan in plans:
        observed = observations.get(plan.name)
        recommendation = None
        if observed and not (observed["truncated"] or observed["missing_completion_usage"]):
            recommendation = observed["completion_max"] or None
        benchmarks.append({
            "name": plan.name,
            "planned": len(plan.items),
            "expected_response": _expected_response(plan),
            "longest_prompt_chars": max((len(item.prompt) for item in plan.items), default=0),
            "observations": observed,
            "recommended_max_tokens": recommendation,
        })
    return {
        "base_url": config.base_url,
        "model": config.model,
        "model_path": config.model_path,
        "backend": config.backend,
        "output_token_limit": config.max_tokens,
        "benchmarks": benchmarks,
    }
