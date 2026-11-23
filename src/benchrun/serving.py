"""Resolve local model layouts and own one loopback-only launcher process group.

The supported upstream launchers are mlx-lm's server (eager --model load,
/health and /v1/models), llama.cpp's llama-server (load-aware /health and
--alias), and vLLM serve (engine-aware /health and --served-model-name):
https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server.py
https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
https://docs.vllm.ai/en/latest/cli/serve/

The model and installed launcher are local filesystem inputs; this is process
management, not a sandbox for an untrusted launcher or other local API clients.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx


class ServingError(RuntimeError):
    """A managed backend could not launch or report ready."""


BACKENDS = ("auto", "mlx", "llama.cpp", "vllm")
_LAUNCHERS = {"mlx": "mlx_lm.server", "llama.cpp": "llama-server", "vllm": "vllm"}
_LOOPBACK = "127.0.0.1"
_MAX_ENTRIES = 4096
_MAX_METADATA = 16 * 1024 * 1024
_SHARD = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf\Z")
_PROJECTOR = re.compile(r"(?:^|[._-])mmproj(?:[._-]|$)", re.IGNORECASE)
_MODEL_SUFFIXES = {
    ".json", ".jsonl", ".safetensors", ".model", ".tiktoken", ".vocab", ".merges",
    ".txt", ".jinja", ".spm",
}
# Keep normal filesystem, locale and accelerator discovery settings, but do not
# inherit launcher configuration, Python import overrides, proxies or credentials.
_CHILD_ENV = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TMP", "TEMP", "TMPDIR",
    "SYSTEMROOT", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH",
    "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_RUNTIME_DIR",
    "CUDA_HOME", "CUDA_PATH", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
    "ROCM_PATH", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
    "ONEAPI_DEVICE_SELECTOR", "ZE_AFFINITY_MASK", "OMP_NUM_THREADS",
})


@dataclass(frozen=True, slots=True)
class LocalModel:
    """Canonical model input and metadata-based identity for the managed server."""

    path: Path
    backend: str
    fingerprint: str
    _gguf_file: Path | None = field(default=None, repr=False)

    @property
    def request_model(self) -> str:
        # MLX maps the exact --model argument to its already-loaded default. A
        # guessed basename or Hub repo ID could instead request another model.
        return str(self.path) if self.backend == "mlx" else f"benchrun-{self.fingerprint}"


def _entries(directory: Path) -> list[Path]:
    with os.scandir(directory) as entries:
        paths = []
        for entry in entries:
            if len(paths) == _MAX_ENTRIES:
                raise ValueError(
                    f"Too many entries in model directory {directory}; use a model-only path"
                )
            paths.append(directory / entry.name)
    return sorted(paths)


def _gguf_magic(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(4) == b"GGUF"


def _gguf_shards(path: Path, match: re.Match[str]) -> tuple[Path, ...]:
    prefix, part, count = match.groups()
    total = int(count)
    if not 1 <= int(part) <= total <= _MAX_ENTRIES:
        raise ValueError(f"Invalid GGUF shard name: {path}")
    files = tuple(path.with_name(f"{prefix}-{i:05d}-of-{count}.gguf") for i in range(1, total + 1))
    for shard in files:
        if not _gguf_magic(shard):
            raise ValueError(f"Missing or invalid GGUF shard: {shard}")
    return files


def _gguf_choices(entries: list[Path]) -> tuple[list[tuple[Path, ...]], str | None]:
    groups = set()
    choices = []
    incomplete = None
    for path in entries:
        if path.suffix.lower() != ".gguf" or _PROJECTOR.search(path.name):
            continue
        if not _gguf_magic(path):
            continue
        if match := _SHARD.fullmatch(path.name):
            group = (match[1], match[3])
            if group in groups:
                continue
            groups.add(group)
            try:
                choices.append(_gguf_shards(path, match))
            except ValueError as exc:
                incomplete = str(exc)
        else:
            choices.append((path,))
    return choices, incomplete


def _json_object(raw: bytes, path: Path) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid model metadata JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in model metadata: {path}")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Expected a regular model metadata file: {path}")
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > _MAX_METADATA:
            raise ValueError(f"Model metadata exceeds {_MAX_METADATA} bytes: {path}")
        raw = stream.read(size + 1)
    if len(raw) > _MAX_METADATA:
        raise ValueError(f"Model metadata exceeds {_MAX_METADATA} bytes: {path}")
    return _json_object(raw, path)


def _safetensors_format(path: Path, *, inspect: bool) -> str | None:
    with path.open("rb") as stream:
        prefix = stream.read(9)
        size = int.from_bytes(prefix[:8], "little")
        if prefix[8:] != b"{" or not 2 <= size <= os.fstat(stream.fileno()).st_size - 8:
            raise ValueError(f"Invalid safetensors header: {path}")
        if not inspect or size > _MAX_METADATA:
            return None
        header = _json_object(prefix[8:] + stream.read(size - 1), path)
    metadata = header.get("__metadata__")
    value = metadata.get("format") if isinstance(metadata, dict) else None
    return value if isinstance(value, str) else ""


def _is_mlx_quantization(value: object) -> bool:
    return (
        isinstance(value, dict)
        and type(value.get("bits")) is int and value["bits"] > 0
        and type(value.get("group_size")) is int and value["group_size"] > 0
        and value.get("quant_method") in (None, "mlx")
    )


def _safetensors_model(
    path: Path, entries: list[Path], weights: list[Path], backend: str,
) -> LocalModel:
    config = _read_json(path / "config.json")
    if config.get("model_file") is not None:
        # mlx-lm imports this file even without --trust-remote-code.
        raise ValueError(f"Model {path} declares custom model_file code; use a built-in architecture")
    for name in (
        "config.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json",
    ):
        metadata = path / name
        if name == "config.json":
            settings = config
        elif metadata.exists():
            settings = _read_json(metadata)
        else:
            continue
        if settings.get("auto_map"):
            raise ValueError(f"{metadata} declares custom auto_map code; use built-in classes")

    # Both loaders use a flat model layout; never let an index request an
    # arbitrary filename (including another serialization format) or a missing shard.
    name_set = {weight.name for weight in weights}
    index = path / "model.safetensors.index.json"
    if index.exists():
        weight_map = _read_json(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Missing safetensors weight_map in {index}")
        if any(not isinstance(value, str) or value not in name_set for value in weight_map.values()):
            raise ValueError(f"{index} names missing or non-local safetensors shards")

    signature = None
    representative = next((p for p in weights if p.name.startswith("model")), weights[0])
    for weight in weights:
        # Check every shard's prefix, but read at most one full tensor header.
        inspect = backend == "auto" and weight == representative
        weight_format = _safetensors_format(weight, inspect=inspect)
        if inspect:
            signature = weight_format
    if backend == "auto":
        mlx_format = signature == "mlx" or any(
            _is_mlx_quantization(config.get(key)) for key in ("quantization", "quantization_config")
        )
        if not mlx_format and signature is None:
            raise ValueError(f"{representative} header is too large to inspect; select --backend")
        system = platform.system()
        machine = platform.machine().lower()
        if mlx_format and system == "Darwin" and machine in {"arm64", "aarch64"}:
            backend = "mlx"
        elif not mlx_format and system == "Linux":
            backend = "vllm"
        else:
            raise ValueError(
                f"Cannot auto-select a backend for {path} on {system}; "
                "use --backend mlx or --backend vllm for a compatible installation"
            )
    if backend == "mlx" and not any(weight.name.startswith("model") for weight in weights):
        raise ValueError(f"mlx_lm.server expects model*.safetensors in {path}")

    files = [p for p in entries if p.suffix.lower() in _MODEL_SUFFIXES and p.is_file()]
    templates = path / "chat_templates"
    if templates.is_dir():
        files.extend(p for p in _entries(templates) if p.suffix == ".jinja" and p.is_file())
    return LocalModel(path, backend, _fingerprint(path, backend, files))


def _fingerprint(root: Path, backend: str, files: Iterable[Path], *, base: Path | None = None) -> str:
    """Hash metadata, not tensors. Atime and unrelated directory entries do not count."""
    base = base if base is not None else root
    digest = hashlib.sha256(json.dumps([backend, str(root)]).encode("ascii"))
    for path in sorted(files):
        info = path.stat()
        record = [
            str(path.relative_to(base)), info.st_dev, info.st_ino,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns,
        ]
        digest.update(json.dumps(record).encode("ascii"))
    return digest.hexdigest()


def _gguf_model(path: Path, files: tuple[Path, ...]) -> LocalModel:
    first = files[0]
    fingerprint = _fingerprint(first, "llama.cpp", files, base=first.parent)
    return LocalModel(path, "llama.cpp", fingerprint, first)


def resolve_local_model(path: Path, backend: str = "auto") -> LocalModel:
    """Inspect local headers and metadata only. No engine is imported or launched.

    GGUF directories must have a single complete, non-projector GGUF (or split
    family). Passing any named shard selects its first shard for loading. For
    sharded snapshots linked to blobs, pass the directory so names are retained.
    """
    if backend not in BACKENDS:
        raise ValueError(f"Unknown local backend {backend!r}; choose from {', '.join(BACKENDS)}")
    original = path.expanduser()
    try:
        canonical = original.resolve(strict=True)
        if canonical.is_file():
            if backend not in {"auto", "llama.cpp"}:
                raise ValueError(f"{backend} requires a model directory with config.json and safetensors")
            if _PROJECTOR.search(original.name) or not _gguf_magic(canonical):
                raise ValueError(f"Expected a GGUF language-model file with GGUF magic: {canonical}")
            if _SHARD.fullmatch(original.name) and original.name != canonical.name:
                raise ValueError("For GGUF shards linked to differently named blobs, pass their directory")
            match = _SHARD.fullmatch(canonical.name)
            files = _gguf_shards(canonical, match) if match else (canonical,)
            return _gguf_model(canonical, files)
        if not canonical.is_dir():
            raise ValueError(f"Expected a regular local model file or directory: {canonical}")

        entries = _entries(canonical)
        weights = [p for p in entries if p.suffix == ".safetensors" and p.is_file()]
        has_safetensors = bool(weights) and (canonical / "config.json").is_file()
        if backend in {"auto", "llama.cpp"}:
            ggufs, incomplete = _gguf_choices(entries)
            if backend == "auto" and ggufs and has_safetensors:
                raise ValueError("Model directory contains GGUF and safetensors; select --backend explicitly")
            if len(ggufs) > 1:
                raise ValueError(f"Multiple GGUF models in {canonical}; pass the specific GGUF file")
            if ggufs:
                return _gguf_model(canonical, ggufs[0])
            if incomplete and (backend == "llama.cpp" or not has_safetensors):
                raise ValueError(incomplete)
            if backend == "llama.cpp":
                raise ValueError(f"No compatible GGUF model with GGUF magic in {canonical}")
        if has_safetensors:
            return _safetensors_model(canonical, entries, weights, backend)
        raise ValueError(
            f"No compatible local model in {canonical}; expected GGUF or config.json with safetensors"
        )
    except OSError as exc:
        raise ValueError(f"Cannot read local model path {original}: {exc.strerror or exc}") from exc


def _launcher_argv(model: LocalModel, port: int) -> list[str]:
    executable = _LAUNCHERS[model.backend]
    binary = None
    if model.backend == "mlx":
        binary = shutil.which(str(Path(sys.executable).with_name(executable)))
    if binary is None:
        binary = shutil.which(executable)
    if binary is None and model.backend == "mlx":
        binary = shutil.which("/opt/homebrew/bin/mlx_lm.server")
    if binary is None:
        hint = "; install the benchrun[mlx] extra" if model.backend == "mlx" else "; install it before running"
        raise ServingError(f"{executable} is not installed or not on PATH{hint}")
    http = ["--host", _LOOPBACK, "--port", str(port)]
    if model.backend == "mlx":
        # Retain upstream defaults, including its default maximum of 512 tokens.
        return [binary, "--model", str(model.path), *http]
    if model.backend == "llama.cpp":
        return [
            binary, "--model", str(model._gguf_file or model.path),
            "--alias", model.request_model, *http,
        ]
    return [
        binary, "serve", str(model.path), "--served-model-name", model.request_model,
        "--load-format", "safetensors", *http,
    ]


def _launcher_env(hub_cache: str) -> dict[str, str]:
    env = {key: val for key, val in os.environ.items() if key in _CHILD_ENV or key.startswith("LC_")}
    env.update(
        HF_HUB_CACHE=hub_cache,
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        PYTHONUNBUFFERED="1",
    )
    return env


def _free_port() -> int:
    # None of the three launchers support inheriting the same prebound socket.
    # Reserve an ephemeral port briefly, then let the launcher bind it itself.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((_LOOPBACK, 0))
        return sock.getsockname()[1]


async def _wait_ready(
    process: asyncio.subprocess.Process, origin: str, model: LocalModel, log_path: Path,
) -> None:
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=1.0) as client:
        while process.returncode is None:
            try:
                if (await client.get(f"{origin}/health")).status_code == 200:
                    response = await client.get(f"{origin}/v1/models")
                    if response.status_code == 200:
                        catalog = response.json()
                        models = catalog.get("data") if isinstance(catalog, dict) else None
                        if isinstance(models, list) and any(
                            isinstance(entry, dict) and entry.get("id") == model.request_model
                            for entry in models
                        ) and process.returncode is None:
                            return
            except (httpx.RequestError, ValueError):
                pass  # Binding, loading, or a transient/incompatible response.
            await asyncio.sleep(0.1)
    raise ServingError(
        f"{model.backend} exited with status {process.returncode}; see server log: {log_path}"
    )


def _signal_group(pid: int, sig: signal.Signals) -> None:
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


async def _stop_after_launch(launch: asyncio.Task[asyncio.subprocess.Process]) -> None:
    try:
        process = await launch
    except Exception:
        return  # The launch error is reported by the context manager.
    _signal_group(process.pid, signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), timeout=5.0)
    except TimeoutError:
        pass
    finally:
        # The launcher may have exited before its children, including if it
        # crashed during startup. Always signal the original private group.
        _signal_group(process.pid, signal.SIGKILL)
    await process.wait()


@asynccontextmanager
async def serve_local(
    model: LocalModel, *, log_path: Path, startup_timeout: float,
) -> AsyncIterator[str]:
    """Yield the /v1 base URL only after the launcher reports the intended model.

    Use request_model for each chat and bypass proxies in the caller's HTTP
    client too. Launcher stdout/stderr append to log_path, including on resume.
    Requires POSIX process groups (macOS and Linux); no shell or interactive stdin.
    """
    if not math.isfinite(startup_timeout) or startup_timeout <= 0:
        raise ValueError("startup_timeout must be finite and positive")
    if os.name != "posix":
        raise ServingError("Managed local serving requires a POSIX host (macOS or Linux)")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab", buffering=0) as log, TemporaryDirectory(prefix="benchrun-hub-") as cache:
        port = _free_port()
        try:
            argv = _launcher_argv(model, port)
        except ServingError as exc:
            raise ServingError(f"{exc}; server log: {log_path}") from exc
        origin = f"http://{_LOOPBACK}:{port}"
        # MLX lists locally cached Hub models before its explicit path. Give it
        # an existing empty cache so readiness works without a user Hub cache.
        launch = asyncio.create_task(asyncio.create_subprocess_exec(
            *argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            env=_launcher_env(cache), start_new_session=True,
        ))
        try:
            try:
                async with asyncio.timeout(startup_timeout):
                    process = await asyncio.shield(launch)
                    await _wait_ready(process, origin, model, log_path)
            except TimeoutError as exc:
                raise ServingError(
                    f"{model.backend} did not become ready within {startup_timeout:g}s; "
                    f"see server log: {log_path}"
                ) from exc
            except OSError as exc:
                raise ServingError(
                    f"Cannot launch {model.backend}: {exc}; see server log: {log_path}"
                ) from exc
            yield f"{origin}/v1"
        finally:
            # Cancellation may arrive before spawn returns a Process or during
            # teardown. Retain ownership until the group has been terminated.
            cleanup = asyncio.create_task(_stop_after_launch(launch))
            cancelled = False
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    cancelled = True
            cleanup.result()
            if cancelled:
                raise asyncio.CancelledError
