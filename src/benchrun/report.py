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
from .omniscience import BENCHMARK as OMNISCIENCE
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
            "partial_answer": self.verdicts["partial_answer"],
            "not_attempted": self.verdicts["not_attempted"],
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
        if generation is not None and row["target"]["kind"] != "omniscience":
            item = Item(row["item_id"], row["prompt"], row["target"], row["category"])
            scored = score(item, Generation(**generation))
            row["verdict"], row["reason"] = scored.verdict, scored.reason
        yield row, generation


def summarize(store: RunStore, *, rescore: bool = False) -> dict[str, Any]:
    benches = store.benchmarks()
    stats = {name: _Stats(total) for name, (total, _) in store.counts().items()}
    total = _Stats(sum(stat.planned for stat in stats.values()))
    groups: dict[str, dict[tuple[str, ...], list[int]]] = {
        level: {} for level in ("discipline", "field", "subfield")
    }
    rows = _rescore_rows(store) if rescore else (
        (row, json.loads(row["generation"]) if row["generation"] is not None else None)
        for row in store.scored_rows()
    )
    for row, generation in rows:
        stats[row["bench"]].record(row, generation)
        total.record(row, generation)
        if row["bench"] == "supergpqa":
            target = row["target"] if rescore else json.loads(row["supergpqa_target"])
            meta = target["metadata"]
            path = ()
            for level, buckets in groups.items():
                path += (meta[level],)
                counts = buckets.setdefault(path, [0, 0])
                counts[0] += row["verdict"] == "correct"
                counts[1] += 1
    result = {
        "run": store.metadata(),
        "scoring": "regraded" if rescore else "recorded",
        "overall": total.result(),
        "benchmarks": [asdict(bench) | stats[bench.name].result() for bench in benches],
    }
    for bench_row in result["benchmarks"]:
        if bench_row["name"] == "supergpqa":
            bench_row["macro_accuracy"] = {
                level: {"groups": len(buckets), "accuracy": (
                    sum(right / total for right, total in buckets.values()) / len(buckets)
                    if buckets else None
                )} for level, buckets in groups.items()
            }
        if bench_row["name"] == OMNISCIENCE:
            counts = {k: bench_row[k] for k in (
                "correct", "incorrect", "partial_answer", "not_attempted", "invalid",
            )}
            graded = bench_row["completed"] - counts["invalid"]
            index = 100 * (counts["correct"] - counts["incorrect"]) / graded if graded else None
            # An invalid or pending call has no public rubric category. Don't
            # silently score it as an abstention or publish an incomplete index.
            bench_row["omniscience"] = {
                **counts, "graded": graded, "index_on_graded": index,
                "index": index if graded == bench_row["planned"] else None,
            }
            if rescore:
                bench_row["scoring"] = "recorded"
                result["scoring"] = "recorded" if len(benches) == 1 else "mixed"
        elif rescore:
            bench_row["regraded_with"] = grader_revision(bench_row["name"])
    return result
