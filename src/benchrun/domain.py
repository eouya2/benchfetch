"""Provider-independent records shared by the runner and benchmarks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class Item:
    """A fully rendered prompt and the data needed to grade its response."""

    id: str
    prompt: str
    target: dict[str, Any]
    category: str | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkPlan:
    name: str
    revision: str
    dataset_sha256: str
    grader_revision: str
    items: list[Item]


@dataclass(frozen=True, slots=True)
class Generation:
    text: str
    finish_reason: str | None
    usage: dict[str, int]
    latency_ms: float
    attempts: int
    reasoning: str = ""


@dataclass(frozen=True, slots=True)
class Score:
    verdict: Literal["correct", "incorrect", "partial_answer", "not_attempted", "invalid"]
    reason: str
    prediction: str | None = None


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
