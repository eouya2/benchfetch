"""Keep the local model on the host while the SWE harness runs synchronously."""
from __future__ import annotations

import argparse
import asyncio
import signal
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from uuid import uuid4

from .serving import resolve_local_model, serve_local


def run_swe_endpoint(args: argparse.Namespace, home: Path) -> int:
    from .swe import run_swe

    if args.model_path is None:
        if not args.model or not args.model.strip():
            raise ValueError("--base-url requires --model")
        if args.backend != "auto":
            raise ValueError("--backend requires --model-path")
        return run_swe(args, home)
    if args.model is not None or args.api_key_env is not None:
        raise ValueError("--model and --api-key-env apply to --base-url, not --model-path")
    model = resolve_local_model(args.model_path, args.backend)
    log_path = home / "swe-logs" / f"server-{uuid4().hex}.log"
    print(f"Starting {model.backend}: {model.path} (log: {log_path})", file=sys.stderr, flush=True)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        # Keep mini-swe-agent on the main thread with its normal synchronous
        # signal semantics. The managed server is a separate process group.
        with asyncio.Runner() as runner:
            stack = AsyncExitStack()
            try:
                base_url = runner.run(stack.enter_async_context(serve_local(
                    model, log_path=log_path, startup_timeout=args.startup_timeout,
                )))
                settings = vars(args) | {"base_url": base_url, "model": model.request_model,
                                         "model_fingerprint": model.fingerprint}
                return run_swe(argparse.Namespace(**settings), home)
            finally:
                runner.run(stack.aclose())
    finally:
        signal.signal(signal.SIGTERM, previous)
