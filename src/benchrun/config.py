"""Frozen, credential-free settings recorded with each run."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .domain import Item


def state_home(path: str | None) -> Path:
    configured = path or os.environ.get("BENCHRUN_HOME")
    if configured:
        return Path(configured).expanduser().resolve()
    xdg = Path(os.environ.get("XDG_STATE_HOME") or "~/.local/state").expanduser()
    return (xdg / "benchrun").resolve()


def read_api_key(name: str | None) -> str | None:
    if name is None:
        return None
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"environment variable {name} is unset or empty")
    if not value.isascii() or any(not 33 <= ord(char) <= 126 for char in value):
        raise ValueError(f"environment variable {name} is not a valid bearer token")
    return value


@dataclass(frozen=True, slots=True)
class RunConfig:
    base_url: str | None
    model: str
    api_key_env: str | None = None
    concurrency: int = 4
    timeout: float = 120.0
    max_attempts: int = 3
    samples: int = 50
    sample_seed: int = 42
    max_tokens: int | None = None
    token_field: str = "max_tokens"
    temperature: float | None = None
    request_seed: int | None = None
    reasoning_effort: str | None = None
    use_cache: bool = True
    cache_namespace: str = ""
    model_path: str | None = None
    backend: str | None = None
    model_fingerprint: str | None = None
    startup_timeout: float = 300.0
    judge_base_url: str | None = None
    judge_model: str | None = None
    judge_api_key_env: str | None = None
    judge_send_effort: bool = True

    def api_key(self) -> str | None:
        return read_api_key(self.api_key_env)

    def payload(self, item: Item, benchmark_max_tokens: int | None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": item.prompt}],
        }
        # The stored benchmark limit is non-null for legacy runs with an implicit cap.
        limit = self.max_tokens if self.max_tokens is not None else benchmark_max_tokens
        if limit is not None:
            body[self.token_field] = limit
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.request_seed is not None:
            body["seed"] = self.request_seed
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        return body
