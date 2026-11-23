"""Async transport for OpenAI-compatible Chat Completions gateways."""

from __future__ import annotations

import asyncio
import re
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import httpx

from .domain import Generation


class ProviderError(Exception):
    def __init__(self, kind: str, *, fatal: bool, attempts: int, status: int | None = None):
        self.kind = kind
        self.fatal = fatal
        self.attempts = attempts
        message = kind if status is None else f"{kind} (HTTP {status})"
        super().__init__(message)


def normalize_base_url(base_url: str) -> str:
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in base_url) or any(
        c in base_url for c in "?#\\"
    ):
        raise ValueError("expected an absolute HTTP(S) base URL without credentials, query or fragment")
    try:
        parts = urlsplit(base_url)
        port = parts.port
        if (
            parts.scheme in {"http", "https"}
            and parts.hostname
            and "@" not in parts.netloc
            and not parts.netloc.endswith(":")
            and (port is None or port > 0)
            and httpx.URL(base_url).host
        ):
            return base_url.rstrip("/")
    except (ValueError, httpx.InvalidURL):
        pass
    raise ValueError("expected an absolute HTTP(S) base URL without credentials, query or fragment")


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    cap = 30.0
    if retry_after:
        try:
            seconds = float(retry_after)
        except ValueError:
            try:
                deadline = parsedate_to_datetime(retry_after)
                if deadline.tzinfo is None:
                    deadline = deadline.replace(tzinfo=UTC)
                seconds = (deadline - datetime.now(UTC)).total_seconds()
            except (ValueError, TypeError, OverflowError):
                seconds = -1
        if seconds >= 0:
            return min(seconds, cap)
    return min(0.5 * 2 ** min(attempt - 1, 6), cap)


def _usage(value: object) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    prompt = value.get("prompt_tokens_details")
    completion = value.get("completion_tokens_details")
    candidates = {
        "prompt_tokens": (value.get("prompt_tokens"),),
        "completion_tokens": (value.get("completion_tokens"),),
        "total_tokens": (value.get("total_tokens"),),
        "reasoning_tokens": (
            completion.get("reasoning_tokens") if isinstance(completion, dict) else None,
            value.get("reasoning_tokens"),
        ),
        "cached_prompt_tokens": (
            prompt.get("cached_tokens") if isinstance(prompt, dict) else None,
            value.get("cached_prompt_tokens"),
            value.get("prompt_cache_hit_tokens"),
        ),
    }
    result = {}
    for key, counts in candidates.items():
        for count in counts:
            if type(count) is int and count >= 0:
                result[key] = count
                break
    return result


_THINK_TAG = re.compile(r"</?think>", re.IGNORECASE)


def _split_thoughts(content: str) -> tuple[str, str]:
    visible = []
    hidden = []
    start = 0
    depth = 0
    for tag in _THINK_TAG.finditer(content):
        (hidden if depth else visible).append(content[start:tag.start()])
        if tag[0][1] == "/":
            depth = max(0, depth - 1)
        else:
            depth += 1
        start = tag.end()
    (hidden if depth else visible).append(content[start:])
    return "".join(visible), "".join(hidden)


def _generation(response: httpx.Response, latency_ms: float, attempts: int) -> Generation:
    try:
        data = response.json()
        choice = data["choices"][0] if isinstance(data["choices"], list) else None
        message = choice["message"]
        if not isinstance(message, dict) or not any(
            key in message for key in ("content", "refusal", "reasoning_content", "reasoning")
        ):
            raise ValueError
        finish = choice.get("finish_reason")
        content = message.get("content")
        refusal = message.get("refusal")
        reasoning = message.get("reasoning_content")
        alternate_reasoning = message.get("reasoning")
        if any(
            value is not None and not isinstance(value, str)
            for value in (finish, content, refusal, reasoning, alternate_reasoning)
        ):
            raise ValueError
        text, inline_reasoning = _split_thoughts(content or "")
        separate = reasoning or alternate_reasoning or ""
        if inline_reasoning and inline_reasoning != separate:
            separate = "\n".join(filter(None, (separate, inline_reasoning)))
        return Generation(text, finish, _usage(data.get("usage")), latency_ms, attempts, separate)
    except (ValueError, KeyError, IndexError, TypeError, RecursionError):
        pass
    raise ProviderError("malformed_response", fatal=False, attempts=attempts)


class ChatClient:
    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_attempts: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
        trust_env: bool = True,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self._url = normalize_base_url(base_url) + "/chat/completions"
        self._max_attempts = max_attempts
        if api_key is not None and (
            not api_key or not api_key.isascii() or any(not 33 <= ord(c) < 127 for c in api_key)
        ):
            raise ValueError("invalid API key format")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key is not None else None
        self._client = httpx.AsyncClient(
            headers=headers, timeout=timeout, transport=transport, follow_redirects=False,
            trust_env=trust_env,
        )

    @property
    def url(self) -> str:
        return self._url

    async def __aenter__(self) -> ChatClient:
        await self._client.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self._client.__aexit__(exc_type, exc_value, traceback)

    async def generate(self, payload: dict) -> Generation:
        started = time.monotonic()
        for attempt in range(1, self._max_attempts + 1):
            retry_after = None
            try:
                async with self._client.stream("POST", self._url, json=payload) as response:
                    status = response.status_code
                    if 200 <= status < 300:
                        await response.aread()
                        return _generation(response, (time.monotonic() - started) * 1000, attempt)
                    retry_after = response.headers.get("Retry-After")
            except httpx.TransportError:
                error = ProviderError("transport_error", fatal=False, attempts=attempt)
            except httpx.DecodingError:
                error = ProviderError("malformed_response", fatal=False, attempts=attempt)
                break
            else:
                retryable = status in {408, 429} or 500 <= status < 600
                error = ProviderError(
                    "http_error", fatal=400 <= status < 500 and not retryable, attempts=attempt,
                    status=status,
                )
                if not retryable:
                    break
            if attempt < self._max_attempts:
                await asyncio.sleep(_retry_delay(attempt, retry_after))
        raise error
