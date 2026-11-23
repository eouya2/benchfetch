"""Aggregate or rescore saved results without contacting a model."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

from .benchmarks import grader_revision, score
from .domain import Generation, Item
from .runs import RunStore


def _wilson(correct: int, count: int) -> list[float] | None:
    if not count:
        return None
    z = 1.96
    p = correct / count
    den = 1 + z * z / count
    center = (p + z * z / (2 * count)) / den
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def _percentile(sorted_values: list[float], fraction: float) -> float | None:
    if not sorted_values:
        return None
    rank = fraction * (len(sorted_values) - 1)
    low, high = math.floor(rank), math.ceil(rank)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (rank - low)


@dataclass(slots=True)
class _Stats:
    planned: int
    verdicts: Counter[str] = field(default_factory=Counter)
    reasons: Counter[str] = field(default_factory=Counter)
    observed_usage: Counter[str] = field(default_factory=Counter)
    response_usage: Counter[str] = field(default_factory=Counter)
    latencies: list[float] = field(default_factory=list)
    cache_hits: int = 0
    attempts: int = 0

    def record(self, row: Any, generation: dict[str, Any] | None) -> None:
        self.verdicts[row["verdict"]] += 1
        self.reasons[row["reason"]] += 1
        self.cache_hits += row["cache_hit"]
        self.attempts += row["attempts"]
        if generation is not None:
            self.response_usage.update(generation["usage"])
            if not row["cache_hit"]:
                self.observed_usage.update(generation["usage"])
                self.latencies.append(generation["latency_ms"])

    def result(self) -> dict[str, Any]:
        correct = self.verdicts["correct"]
        invalid = self.verdicts["invalid"]
        done = sum(self.verdicts.values())
        valid = done - invalid
        self.latencies.sort()
        return {
            "planned": self.planned,
            "completed": done,
            "pending": self.planned - done,
            "completion_pct": 100 * done / self.planned if self.planned else 0,
            "correct": correct,
            "incorrect": self.verdicts["incorrect"],
            "invalid": invalid,
            "accuracy_strict": correct / done if done else None,
            "accuracy_valid": correct / valid if valid else None,
            "accuracy_valid_ci95": _wilson(correct, valid),
            "valid_coverage": valid / done if done else None,
            "reasons": dict(sorted(self.reasons.items())),
            "cache_hits": self.cache_hits,
            "recorded_attempts": self.attempts,
            "response_usage": dict(self.response_usage),
            "observed_provider_usage": dict(self.observed_usage),
            "latency_ms": {"p50": _percentile(self.latencies, 0.5),
                           "p95": _percentile(self.latencies, 0.95)},
        }


def _rescore_rows(store: RunStore) -> Iterator[tuple[dict[str, Any], dict[str, Any] | None]]:
    for row in store.export_rows():
        if row["verdict"] is None:
            continue
        generation = row["generation"]
        if generation is not None:
            item = Item(row["item_id"], row["prompt"], row["target"], row["category"])
            scored = score(item, Generation(**generation))
            row["verdict"], row["reason"] = scored.verdict, scored.reason
        yield row, generation


def summarize(store: RunStore, *, rescore: bool = False) -> dict[str, Any]:
    benches = store.benchmarks()
    stats = {name: _Stats(total) for name, (total, _) in store.counts().items()}
    total = _Stats(sum(stat.planned for stat in stats.values()))
    rows = _rescore_rows(store) if rescore else (
        (row, json.loads(row["generation"]) if row["generation"] is not None else None)
        for row in store.scored_rows()
    )
    for row, generation in rows:
        stats[row["bench"]].record(row, generation)
        total.record(row, generation)
    result = {
        "run": store.metadata(),
        "scoring": "regraded" if rescore else "recorded",
        "overall": total.result(),
        "benchmarks": [asdict(bench) | stats[bench.name].result() for bench in benches],
    }
    if rescore:
        for bench_row in result["benchmarks"]:
            bench_row["regraded_with"] = grader_revision(bench_row["name"])
    return result
