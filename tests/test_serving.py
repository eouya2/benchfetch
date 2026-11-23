import asyncio
import json
import os
import signal
import socket
import sys
from pathlib import Path

import pytest

from benchrun import serving
from benchrun.serving import BACKENDS, resolve_local_model, serve_local


def _gguf(path):
    path.write_bytes(b"GGUF\x03\0\0\0")
    return path


def _safetensors(path, *, config=None, format="pt"):
    path.mkdir(exist_ok=True)
    (path / "config.json").write_text(json.dumps(config or {"model_type": "llama"}))
    header = json.dumps({
        "__metadata__": {"format": format},
        "x": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
    }).encode()
    (path / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"x")
    return path


def _platform(monkeypatch, system, machine):
    monkeypatch.setattr(serving.platform, "system", lambda: system)
    monkeypatch.setattr(serving.platform, "machine", lambda: machine)


def test_gguf_magic_canonical_path_and_directory_ambiguity(tmp_path):
    assert BACKENDS == ("auto", "mlx", "llama.cpp", "vllm")
    weights = _gguf(tmp_path / "candidate.gguf")
    _gguf(tmp_path / "candidate-mmproj-F16.gguf")
    (tmp_path / "not-weights.gguf").write_text("not a model")
    model = resolve_local_model(tmp_path)
    assert model.backend == "llama.cpp"
    assert model.path == tmp_path.resolve()
    alias = tmp_path / "link-without-extension"
    alias.symlink_to(weights)
    assert resolve_local_model(alias).path == weights.resolve()
    assert resolve_local_model(alias).fingerprint == model.fingerprint
    _gguf(tmp_path / "alternative.gguf")
    with pytest.raises(ValueError, match="pass the specific GGUF"):
        resolve_local_model(tmp_path)
    with pytest.raises(ValueError, match="GGUF magic"):
        resolve_local_model(tmp_path / "not-weights.gguf")


def test_sharded_gguf_uses_first_and_includes_all_shards(tmp_path, monkeypatch):
    first = _gguf(tmp_path / "model-Q4-00001-of-00002.gguf")
    second = _gguf(tmp_path / "model-Q4-00002-of-00002.gguf")
    model = resolve_local_model(second)
    monkeypatch.setattr(serving.shutil, "which", lambda executable: f"/tools/{executable}")
    assert serving._launcher_argv(model, 43210) == [
        "/tools/llama-server", "--model", str(first.resolve()), "--alias", model.request_model,
        "--host", "127.0.0.1", "--port", "43210",
    ]
    assert model.fingerprint == resolve_local_model(tmp_path).fingerprint
    second.write_bytes(second.read_bytes() + b"edited")
    assert model.fingerprint != resolve_local_model(tmp_path).fingerprint
    second.unlink()
    with pytest.raises(ValueError, match="Missing or invalid GGUF shard"):
        resolve_local_model(tmp_path)


def test_sharded_snapshot_directory_keeps_names_of_linked_blobs(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    first = snapshot / "model-00001-of-00002.gguf"
    first.symlink_to(_gguf(tmp_path / "hash-one"))
    (snapshot / "model-00002-of-00002.gguf").symlink_to(_gguf(tmp_path / "hash-two"))
    model = resolve_local_model(snapshot)
    monkeypatch.setattr(serving.shutil, "which", lambda executable: f"/tools/{executable}")
    assert model.path == snapshot.resolve()
    assert Path(serving._launcher_argv(model, 43210)[2]) == model.path / first.name
    with pytest.raises(ValueError, match="pass their directory"):
        resolve_local_model(first)


@pytest.mark.parametrize("signature", ["header", "quantization"])
def test_recognizes_mlx_and_leaves_generation_defaults(tmp_path, monkeypatch, signature):
    _platform(monkeypatch, "Darwin", "arm64")
    cfg = {"model_type": "llama"}
    if signature == "quantization":
        cfg["quantization"] = {"bits": 4, "group_size": 64}
    path = _safetensors(tmp_path, config=cfg, format="mlx" if signature == "header" else "pt")
    model = resolve_local_model(path)
    assert model.backend == "mlx"
    assert model.request_model == str(path.resolve())
    venv_server = str(Path(serving.sys.executable).with_name("mlx_lm.server"))
    monkeypatch.setattr(serving.shutil, "which", lambda executable: executable if executable == venv_server else None)
    assert serving._launcher_argv(model, 43210)[0] == venv_server
    monkeypatch.setattr(
        serving.shutil, "which",
        lambda executable: executable if executable == "/opt/homebrew/bin/mlx_lm.server" else None,
    )
    assert serving._launcher_argv(model, 43210) == [
        "/opt/homebrew/bin/mlx_lm.server", "--model", model.request_model,
        "--host", "127.0.0.1", "--port", "43210",
    ]
    _platform(monkeypatch, "Linux", "x86_64")
    with pytest.raises(ValueError, match="Cannot auto-select"):
        resolve_local_model(path)


def test_transformers_selection_and_explicit_overrides(tmp_path, monkeypatch):
    _platform(monkeypatch, "Linux", "x86_64")
    path = _safetensors(tmp_path, config={
        "model_type": "llama",
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    })
    model = resolve_local_model(path)
    assert model.backend == "vllm"
    monkeypatch.setattr(serving.shutil, "which", lambda executable: f"/tools/{executable}")
    assert serving._launcher_argv(model, 43210) == [
        "/tools/vllm", "serve", str(path.resolve()), "--served-model-name", model.request_model,
        "--load-format", "safetensors", "--host", "127.0.0.1", "--port", "43210",
    ]
    _platform(monkeypatch, "Darwin", "arm64")
    with pytest.raises(ValueError, match="use --backend"):
        resolve_local_model(path)
    assert resolve_local_model(path, "mlx").backend == "mlx"
    _gguf(path / "model.gguf")
    with pytest.raises(ValueError, match="contains GGUF and safetensors"):
        resolve_local_model(path)
    assert resolve_local_model(path, "llama.cpp").backend == "llama.cpp"
    assert resolve_local_model(path, "vllm") == model


def test_fingerprint_covers_tokenizer_and_model_replacements(tmp_path):
    path = _safetensors(tmp_path)
    tokenizer = path / "tokenizer.json"
    tokenizer.write_text("{}")
    model = resolve_local_model(path, "vllm")
    assert model.fingerprint == resolve_local_model(path, "vllm").fingerprint
    tokenizer.write_text('{"added_tokens": []}')
    changed = resolve_local_model(path, "vllm")
    assert model.fingerprint != changed.fingerprint
    weights = path / "model.safetensors"
    replacement = weights.with_suffix(".replacement")
    replacement.write_bytes(weights.read_bytes())
    stats = weights.stat()
    os.utime(replacement, ns=(stats.st_atime_ns, stats.st_mtime_ns))
    replacement.replace(weights)
    assert changed.fingerprint != resolve_local_model(path, "vllm").fingerprint


@pytest.mark.parametrize("bad_config", [
    {"model_file": "custom.py"},
    {"auto_map": {"AutoModel": "custom.Model"}},
])
def test_rejects_model_code_declarations_even_with_override(tmp_path, bad_config):
    path = _safetensors(tmp_path, config={"model_type": "llama", **bad_config})
    with pytest.raises(ValueError, match="custom .* code"):
        resolve_local_model(path, "mlx")


def test_bad_model_layouts_fail_without_launching(tmp_path):
    with pytest.raises(ValueError, match="Unknown local backend"):
        resolve_local_model(tmp_path, "other")
    with pytest.raises(ValueError, match="Cannot read local model path"):
        resolve_local_model(tmp_path / "not-here")
    path = _safetensors(tmp_path)
    index = path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"x": "../outside.safetensors"}}))
    with pytest.raises(ValueError, match="non-local safetensors shards"):
        resolve_local_model(path, "vllm")
    index.unlink()
    (path / "model.safetensors").write_bytes(b"bogus")
    with pytest.raises(ValueError, match="Invalid safetensors header"):
        resolve_local_model(path, "vllm")


_SERVER = '''
import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

mode, host, port, model_id = sys.argv[1:]
assert sys.stdin.read(1) == "", "launcher stdin must be closed"
assert os.getpgrp() == os.getpid(), "launcher should own its process group"
assert os.environ["HF_HUB_OFFLINE"] == "1"
assert not os.listdir(os.environ["HF_HUB_CACHE"])
assert os.environ["CUDA_VISIBLE_DEVICES"] == "7"
for key in ("HTTP_PROXY", "HF_TOKEN", "VLLM_MODEL_REDIRECT_PATH", "LLAMA_ARG_HF_REPO", "PYTHONPATH"):
    assert key not in os.environ, key
print("pid", os.getpid(), flush=True)
print("launcher stderr", file=sys.stderr, flush=True)

# Descendant ignores graceful shutdown. Prove the actual socket closes, not just
# that the launcher was terminated (a dead worker may still be a zombie).
worker = subprocess.Popen([sys.executable, "-c", """
import signal, socket
signal.signal(signal.SIGTERM, signal.SIG_IGN)
sock = socket.socket()
sock.bind(('127.0.0.1', 0))
sock.listen()
print(sock.getsockname()[1], flush=True)
while True:
    client, _ = sock.accept()
    client.close()
"""], stdout=subprocess.PIPE, text=True)
print("worker-port", int(worker.stdout.readline()), flush=True)
if mode == "fail":
    raise SystemExit(27)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            status = 200
            body = {"status": "ok"}
        elif self.path == "/v1/models":
            status = 200
            body = {"data": [{"id": "not-the-model" if mode == "wrong-model" else model_id}]}
        else:
            status = 404
            body = {}
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

ThreadingHTTPServer((host, int(port)), Handler).serve_forever()
'''


def _logged_number(log_path, label):
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            if line.startswith(label + " "):
                return int(line.split()[1])
    return None


@pytest.fixture
def process_launcher(tmp_path, monkeypatch):
    for key in ("HTTP_PROXY", "HF_TOKEN", "VLLM_MODEL_REDIRECT_PATH", "LLAMA_ARG_HF_REPO", "PYTHONPATH"):
        monkeypatch.setenv(key, "http://127.0.0.1:1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    server = tmp_path / "test-server.py"
    server.write_text(_SERVER)
    model = resolve_local_model(_gguf(tmp_path / "test.gguf"))
    log_path = tmp_path / "run" / "server.log"

    def install(mode):
        monkeypatch.setattr(serving, "_launcher_argv", lambda model, port: [
            sys.executable, str(server), mode, "127.0.0.1", str(port), model.request_model,
        ])
        return model, log_path

    yield install
    pid = _logged_number(log_path, "pid")
    if pid is not None:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _can_connect(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


async def _assert_worker_stopped(log_path):
    port = _logged_number(log_path, "worker-port")
    assert port is not None
    async with asyncio.timeout(2):
        while _can_connect(port):
            await asyncio.sleep(0.02)
    assert "launcher stderr" in log_path.read_text()


@pytest.mark.skipif(os.name != "posix", reason="managed launchers need POSIX process groups")
@pytest.mark.parametrize(("mode", "error", "timeout"), [
    ("fail", "exited with status 27", 5),
    ("wrong-model", "did not become ready", 2),
])
async def test_failed_start_reports_log_and_terminates_group(process_launcher, mode, error, timeout):
    model, log_path = process_launcher(mode)
    with pytest.raises(RuntimeError, match=error) as exc:
        async with serve_local(model, log_path=log_path, startup_timeout=timeout):
            pytest.fail("must not yield a server that did not load the selected model")
    assert str(log_path) in str(exc.value)
    await _assert_worker_stopped(log_path)


@pytest.mark.skipif(os.name != "posix", reason="managed launchers need POSIX process groups")
@pytest.mark.parametrize("cancel", [False, True])
async def test_ready_context_owns_process_group_until_exit(process_launcher, cancel):
    model, log_path = process_launcher("ready")
    ready = asyncio.Event()
    finish = asyncio.Event()

    async def run():
        async with serve_local(model, log_path=log_path, startup_timeout=5) as url:
            assert url.startswith("http://127.0.0.1:") and url.endswith("/v1")
            ready.set()
            await finish.wait()

    task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(ready.wait(), timeout=6)
        port = _logged_number(log_path, "worker-port")
        assert port is not None and _can_connect(port)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            finish.set()
            await task
        await _assert_worker_stopped(log_path)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.skipif(os.name != "posix", reason="managed launchers need POSIX process groups")
async def test_cancellation_during_spawn_still_reaps_launcher(process_launcher, monkeypatch):
    model, log_path = process_launcher("ready")
    original_spawn = asyncio.create_subprocess_exec
    spawned = asyncio.Event()
    release = asyncio.Event()
    process = None

    async def delayed_spawn(*args, **kwargs):
        nonlocal process
        process = await original_spawn(*args, **kwargs)
        spawned.set()
        await release.wait()
        return process

    monkeypatch.setattr(serving.asyncio, "create_subprocess_exec", delayed_spawn)

    async def run():
        async with serve_local(model, log_path=log_path, startup_timeout=5):
            pytest.fail("cancellation before subprocess creation returns must not yield a server")

    task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(spawned.wait(), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()
    assert process is not None and process.returncode is not None
