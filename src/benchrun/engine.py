"""Bounded async generation with a checkpoint before grading each reply."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable, Iterator
from contextlib import AsyncExitStack, nullcontext
from pathlib import Path
from typing import TextIO

from . import omniscience
from .benchmarks import grader_revision, score
from .cache import ResponseCache, credential_scope, response_key
from .config import RunConfig
from .domain import Score
from .provider import ChatClient, ProviderError
from .runs import BenchmarkState, RunStore
from .serving import resolve_local_model, serve_local


def progress_fraction(done: int, total: int) -> str:
    percent = 100 * done / total if total else 0.0
    return f"{done}/{total} ({percent:.1f}%)"


class Progress:
    def __init__(self, counts: dict[str, tuple[int, int]], stream: TextIO | None) -> None:
        self._counts = counts.copy()
        self._total = sum(total for total, _ in counts.values())
        self._done = sum(done for _, done in counts.values())
        self._stream = stream
        self._tty = stream is not None and stream.isatty()
        self._last_percent: tuple[str, int] | None = None
        self._width = 0

    def advance(self, bench: str) -> None:
        total, done = self._counts[bench]
        self._counts[bench] = total, done + 1
        self._done += 1
        self.show(bench)

    def show(self, bench: str, *, force: bool = False) -> None:
        if self._stream is None:
            return
        total, done = self._counts[bench]
        update = bench, 100 * done // total
        if not force and update == self._last_percent:
            return
        self._last_percent = update
        current = f"{bench} {progress_fraction(done, total)}"
        overall = f"overall {progress_fraction(self._done, self._total)}"
        if self._tty:
            try:
                columns = os.get_terminal_size(self._stream.fileno()).columns or 80
            except (OSError, ValueError):
                columns = 80
            # Leave the last column empty so the terminal does not wrap on repaint.
            space = max(1, columns - 1)
            label = f"{current} | {overall}" if len(self._counts) > 1 else current
            if len(label) + 7 > space:
                label = overall if len(self._counts) > 1 else progress_fraction(done, total)
            width = min(24, space - len(label) - 3)
            line = label[:space]
            if width >= 4:
                filled = width * self._done // self._total
                line = f"{line} [{'#' * filled}{'-' * (width - filled)}]"
            print("\r" + line.ljust(min(self._width, space)), end="", file=self._stream, flush=True)
            self._width = len(line)
        else:
            print(f"{current} | {overall}", file=self._stream, flush=True)

    def close(self) -> None:
        if self._tty and self._width:
            print(file=self._stream, flush=True)
            self._width = 0


async def _work_bench(
    store: RunStore,
    bench: BenchmarkState,
    pending: list[int],
    config: RunConfig,
    get_client: Callable[[], Awaitable[ChatClient]],
    endpoint_key: str,
    request_model: str,
    cache: ResponseCache | None,
    credential: str | None,
    progress: Progress,
    judge: ChatClient | None,
) -> None:
    queued: Iterator[int] = iter(pending)
    progress.show(bench.name, force=True)

    async def worker() -> None:
        for ordinal in queued:
            work = store.item(ordinal)
            generation = work.generation
            if generation is None:
                body = config.payload(work.item, bench.max_tokens)
                body["model"] = request_model
                key = response_key(endpoint_key, body, namespace=config.cache_namespace,
                                   credential=credential) if cache is not None else None
                generation = cache.get(key) if cache is not None and key is not None else None
                hit = generation is not None
                if generation is None:
                    try:
                        client = await get_client()
                        generation = await client.generate(body)
                    except ProviderError as exc:
                        if exc.fatal or (config.model_path and exc.kind == "transport_error"):
                            raise
                        store.save_score(ordinal, Score("invalid", exc.kind), error=str(exc),
                                         attempts=exc.attempts)
                        progress.advance(bench.name)
                        continue
                store.save_generation(ordinal, generation, cache_hit=hit)
                if (cache is not None and key is not None and not hit and generation.text.strip()
                        and generation.finish_reason in (None, "stop")):
                    cache.put(key, endpoint_key, config.model, generation)
            if work.item.target["kind"] == "omniscience":
                if judge is None or not config.judge_model:
                    raise ValueError("AA-Omniscience requires a configured judge")
                graded, judge_reply = await omniscience.grade(
                    work.item, generation, judge, config.judge_model, send_effort=config.judge_send_effort,
                )
                store.save_score(ordinal, graded, judge_generation=judge_reply)
            else:
                store.save_score(ordinal, score(work.item, generation))
            progress.advance(bench.name)
            # Cached or previously checkpointed replies may have no other await.
            await asyncio.sleep(0)

    workers = [asyncio.create_task(worker()) for _ in range(min(config.concurrency, len(pending)))]
    try:
        await asyncio.gather(*workers)
    finally:
        for worker_task in workers:
            if not worker_task.done():
                worker_task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        progress.close()


async def execute(
    store: RunStore,
    cache_path: Path,
    *,
    progress_stream: TextIO | None,
) -> None:
    """Execute a locked run without consulting current dataset files."""
    metadata = store.metadata()
    config = RunConfig(**metadata["config"])
    counts = store.counts()
    outstanding = [b for b in store.benchmarks() if counts[b.name][0] != counts[b.name][1]]
    if not outstanding:
        if metadata["status"] != "completed":
            store.set_status("completed")
        return

    store.set_status("running")
    progress = Progress(counts, progress_stream)
    try:
        for bench in outstanding:
            if grader_revision(bench.name) != bench.grader_revision:
                raise ValueError(f"grader revision differs for {bench.name}; use the original grader to resume")
        needs_generation = store.needs_generation()
        api_key = config.api_key() if needs_generation else None
        managed = None
        if needs_generation and config.model_path is not None:
            managed = resolve_local_model(Path(config.model_path), config.backend or "auto")
            if managed.fingerprint != config.model_fingerprint:
                raise ValueError("Local model files changed; start a new run to use the changed model")
        if managed is not None:
            endpoint_key = f"local:{managed.backend}:{managed.path}:{managed.fingerprint}"
            request_model = managed.request_model
        else:
            endpoint_key = (config.base_url or "") + "/chat/completions"
            request_model = config.model
        cache_context = (
            ResponseCache(cache_path) if config.use_cache and needs_generation else nullcontext()
        )
        async with AsyncExitStack() as stack:
            cache = stack.enter_context(cache_context)
            credential = credential_scope(api_key) if cache is not None else None
            startup: asyncio.Task[ChatClient] | None = None

            async def start_client() -> ChatClient:
                url = config.base_url
                if managed is not None:
                    log_path = store.directory / "server.log"
                    if progress_stream is not None:
                        progress.close()
                        print(f"Starting {managed.backend}: {managed.path} (log: {log_path})",
                              file=progress_stream, flush=True)
                    url = await stack.enter_async_context(serve_local(
                        managed, log_path=log_path, startup_timeout=config.startup_timeout,
                    ))
                if url is None:
                    raise ValueError("Run lacks a valid endpoint")
                return await stack.enter_async_context(ChatClient(
                    url, api_key=api_key, timeout=config.timeout,
                    max_attempts=config.max_attempts, trust_env=managed is None,
                ))

            async def get_client() -> ChatClient:
                nonlocal startup
                if startup is None:
                    startup = asyncio.create_task(start_client())
                return await startup

            judge = None
            if any(bench.name == omniscience.BENCHMARK for bench in outstanding):
                omniscience.validate_judge(config, required=True)
                assert config.judge_base_url is not None
                judge = await stack.enter_async_context(ChatClient(
                    config.judge_base_url, api_key=omniscience.judge_api_key(config),
                    timeout=config.timeout, max_attempts=config.max_attempts,
                ))
            for bench in outstanding:
                await _work_bench(store, bench, store.pending(bench.name), config, get_client,
                                  endpoint_key, request_model, cache, credential, progress, judge)
        store.set_status("completed")
    except (asyncio.CancelledError, KeyboardInterrupt):
        store.set_status("interrupted")
        raise
    except Exception as exc:
        store.set_status("failed", error=str(exc))
        raise
    finally:
        progress.close()
