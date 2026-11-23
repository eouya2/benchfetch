"""Exercise the installed CLI, real SIGINT, and HTTP with a loopback gateway."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def gateway():
    requests: list[dict[str, Any]] = []
    paused = threading.Event()
    release = threading.Event()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/gateway/v1/chat/completions":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                requests.append(body)
                count = len(requests)
            if count == 5:
                paused.set()
                release.wait(timeout=30)
            reply = json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": "A"}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 7, "total_tokens": 22,
                          "completion_tokens_details": {"reasoning_tokens": 6}},
            }).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)
            except (BrokenPipeError, ConnectionResetError):
                pass  # The intentionally interrupted in-flight request.

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/gateway/v1", requests, paused, release
        finally:
            release.set()
            server.shutdown()
            worker.join(timeout=5)


def test_interrupt_keeps_checkpoints_independent_of_cache(tmp_path: Path, gateway) -> None:
    url, requests, paused, release = gateway
    cmd = [sys.executable, "-m", "benchrun", "--home", str(tmp_path)]
    env = os.environ | {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}

    def call(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run([*cmd, *args], capture_output=True, text=True,
                              check=check, timeout=20, env=env)

    config = ["run", "--base-url", url, "--model", "test-model",
              "--bench", "arc_challenge,gsm8k", "--samples", "3", "--concurrency", "1"]
    with subprocess.Popen([*cmd, *config], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, env=env) as process:
        try:
            assert paused.wait(timeout=15), "runner did not reach the fifth request"
            runs = json.loads(call("runs", "list", "--json").stdout)
            assert len(runs) == 1 and runs[0]["status"] == "running"
            run_id = runs[0]["run_id"]
            duplicate = call("resume", run_id, check=False)
            assert duplicate.returncode == 2 and "already active" in duplicate.stderr
            process.send_signal(signal.SIGINT)
            stdout, stderr = process.communicate(timeout=15)
            assert process.returncode == 130, (stdout, stderr)
            assert re.search(rf"^Run ID: {run_id}$", stdout, re.M)
            assert "overall 4/6 (66.7%)" in stderr
        finally:
            if process.poll() is None:
                process.kill()
            release.set()

    def status() -> dict:
        return json.loads(call("runs", "status", run_id, "--json").stdout)

    partial = status()
    assert partial["run"]["status"] == "interrupted"
    assert [b["completed"] for b in partial["benchmarks"]] == [3, 1]
    assert json.loads(call("cache", "info").stdout)["entries"] == 4
    assert call("cache", "clear", check=False).returncode == 2
    call("cache", "clear", "--yes", "--model", "test-model")
    assert json.loads(call("cache", "list").stdout) == []
    assert status()["overall"]["completed"] == 4

    resumed = call("resume", run_id)
    assert "gsm8k 1/3 (33.3%) | overall 4/6 (66.7%)" in resumed.stderr
    assert "overall 6/6 (100.0%)" in resumed.stderr
    assert len(requests) == 7
    assert requests[4] == requests[5]  # Only the uncommitted request is retried.
    first_four = {request["messages"][0]["content"] for request in requests[:4]}
    assert not any(request["messages"][0]["content"] in first_four for request in requests[5:])
    final = status()
    assert final["run"]["status"] == "completed"
    assert final["overall"]["completed"] == 6
    assert final["overall"]["invalid"] == 0
    assert final["overall"]["observed_provider_usage"]["prompt_tokens"] == 90
    call("runs", "verify", run_id)
    call("resume", run_id)
    assert len(requests) == 7

    another = call(*config)
    new_id = next(line.split(": ", 1)[1] for line in another.stdout.splitlines()
                  if line.startswith("Run ID: "))
    assert new_id != run_id
    second = json.loads(call("runs", "status", new_id, "--json").stdout)
    assert second["overall"]["cache_hits"] == 2
    assert second["overall"]["observed_provider_usage"]["prompt_tokens"] == 60
    assert len(requests) == 11  # The two cache entries created on resume are reused.
    assert [b["dataset_sha256"] for b in partial["benchmarks"]] == [
        b["dataset_sha256"] for b in final["benchmarks"]
    ]


def test_output_cap_is_explicit_and_plan_uses_real_usage(tmp_path: Path, gateway) -> None:
    url, requests, _, _ = gateway
    cmd = [sys.executable, "-m", "benchrun", "--home", str(tmp_path)]
    args = ["--base-url", url, "--model", "test-model", "--bench", "arc_challenge", "--samples", "2"]
    env = os.environ | {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}

    def call(command: str, *flags: str) -> str:
        return subprocess.run([*cmd, command, *args, *flags], capture_output=True, text=True,
                              check=True, timeout=20, env=env).stdout

    cold = json.loads(call("plan", "--json"))
    assert cold["output_token_limit"] is None
    assert "letter" in cold["benchmarks"][0]["expected_response"].lower()
    assert cold["benchmarks"][0]["recommended_max_tokens"] is None
    assert not requests and not (tmp_path / "runs").exists()

    report = call("run", "--no-cache")
    assert len(requests) == 2
    assert all(not ({"max_tokens", "max_completion_tokens"} & body.keys()) for body in requests)
    assert "tokens: input=30 output=14 reasoning=12" in report
    run_id = re.search(r"^Run ID: (.+)$", report, re.M)[1]
    measured = json.loads(call("plan", "--json"))["benchmarks"][0]
    assert measured["observations"]["run_id"] == run_id
    assert measured["observations"]["completion_samples"] == 2
    assert measured["recommended_max_tokens"] == 7  # Reported total, not 1 visible + guessed overhead.
    assert len(requests) == 2

    call("run", "--samples", "1", "--max-tokens", "61", "--token-field", "max_completion_tokens")
    assert len(requests) == 3
    assert requests[-1]["max_completion_tokens"] == 61 and "max_tokens" not in requests[-1]


def test_custom_and_official_local_datasets_run_together(tmp_path: Path, gateway) -> None:
    url, requests, _, _ = gateway
    state = tmp_path / "state"
    official = tmp_path / "official sample.jsonl"
    official.write_text(json.dumps({
        "id": "custom-arc-row", "question": "An alternative locally selected ARC question",
        "choices": ["first", "second"], "answer": "A",
    }), encoding="utf-8")
    custom = tmp_path / "own.jsonl"
    custom.write_text(json.dumps({
        "id": "q1", "prompt": "A locally registered question", "answer": "A",
    }), encoding="utf-8")
    command = [sys.executable, "-m", "benchrun", "--home", str(state)]
    env = os.environ | {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}

    def call(*flags: str) -> str:
        return subprocess.run([*command, *flags], capture_output=True, text=True,
                              check=True, timeout=20, env=env).stdout

    assert json.loads(call("datasets", "import", "local:mine", str(custom)))["rows"] == 1
    custom.unlink()  # The installed copy, not the original filename, is used.
    catalog = {row["name"]: row for row in json.loads(call("benchmarks", "--json"))}
    assert catalog["local:mine"]["ready"] and catalog["local:mine"]["rows"] == 1
    assert catalog["longbench_v2"]["download_bytes"] == 161548248
    args = ["--base-url", url, "--model", "test-model", "--bench", "arc_challenge,local:mine",
            "--dataset", f"arc_challenge={official}", "--samples", "0"]
    preview = json.loads(call("plan", *args, "--json"))
    assert [bench["planned"] for bench in preview["benchmarks"]] == [1, 1]
    assert not requests

    output = call("run", *args, "--no-cache")
    run_id = re.search(r"^Run ID: (.+)$", output, re.M)[1]
    assert requests[1]["messages"][0]["content"] == "A locally registered question"
    assert "An alternative locally selected ARC question" in requests[0]["messages"][0]["content"]
    report = json.loads(call("runs", "status", run_id, "--json"))
    assert report["overall"]["completed"] == report["overall"]["correct"] == 2
    assert report["benchmarks"][0]["revision"].startswith("local/")
