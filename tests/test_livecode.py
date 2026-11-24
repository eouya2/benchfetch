import argparse
import base64
import hashlib
import io
import json
import os
import pickle
import sqlite3
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from benchrun import _lcb_data as data
from benchrun import _lcb_sandbox as sandbox
from benchrun import livecode as lcb


def arguments(*args):
    parser = argparse.ArgumentParser()
    lcb.register_lcb(parser.add_subparsers(required=True))
    return parser.parse_args(["lcb", *args])


def packed(raw):
    return base64.b64encode(zlib.compress(raw)).decode()


def row(function=False):
    def case(i, o):
        return {"input": i, "output": o, "testtype": "functional" if function else "stdin"}

    return {"platform": "leetcode" if function else "atcoder", "question_id": "sum" if function else "echo",
            "question_content": "Add two numbers" if function else "Echo the input",
            "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:" if function else "",
            "metadata": json.dumps({"func_name": "add"} if function else {}),
            "public_test_cases": json.dumps([case("1\n2", "3")] if function else [case("42\n", "42")]),
            "private_test_cases": packed(pickle.dumps(json.dumps([
                case("9\n7", "16") if function else case("12345", "12345\n")]))) }


def mini_shard(tmp_path, monkeypatch, *, install=False):
    raw = b"".join(json.dumps(row(f)).encode() + b"\n" for f in (False, True))
    shard = data.Shard("test6.jsonl", len(raw), hashlib.sha256(raw).hexdigest())
    monkeypatch.setitem(data.SHARDS, "delta6", shard)
    monkeypatch.setattr(data, "urlopen", lambda *a, **k: io.BytesIO(raw))
    if install:
        data.fetch_lcb(["delta6"], tmp_path)
    return shard, raw


def test_verified_fetch_is_explicit_atomic_and_idempotent(tmp_path, monkeypatch):
    shard, raw = mini_shard(tmp_path, monkeypatch)
    assert data.selected(["delta6", "delta3", "delta6"]) == ["delta3", "delta6"]
    assert data.selected(["release_v6"]) == list(data.SHARDS)
    with pytest.raises(ValueError, match="missing delta6"):
        list(data.problems(tmp_path, ["delta6"]))
    monkeypatch.setattr(data, "urlopen", lambda *a, **k: io.BytesIO(raw[:-1]))
    with pytest.raises(ValueError, match="failed verification"):
        data.fetch_lcb(["delta6"], tmp_path)
    cache = tmp_path / "datasets" / "lcb" / data.REVISION / shard.filename
    assert not cache.exists()
    monkeypatch.setattr(data, "urlopen", lambda *a, **k: io.BytesIO(raw))
    assert data.fetch_lcb(["delta6"], tmp_path)[0]["rows"] == 2
    monkeypatch.setattr(data, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    assert data.fetch_lcb(["delta6"], tmp_path)[0]["sha256"] == shard.sha256
    catalog = {r["name"]: r for r in data.lcb_catalog(tmp_path)}
    assert catalog["lcb:delta6"]["ready"] and catalog["lcb:delta6"]["rows"] == 2
    assert not catalog["lcb:release_v6"]["ready"]
    cache.write_bytes(b"x" + raw[1:])
    with pytest.raises(ValueError, match="failed verification"):
        next(data.problems(tmp_path, ["delta6"]))


def test_hidden_cases_are_data_not_executable():
    fn, cases = data.test_cases(row(True))
    assert fn == "add" and len(cases) == 2
    assert "9\n7" not in lcb._prompt(row(True), fn)
    r = row()
    r["private_test_cases"] = packed(b"cbuiltins\nstr\n.")
    with pytest.raises(ValueError, match="unsupported private-case opcode"):
        data.test_cases(r)
    r["private_test_cases"] = r["public_test_cases"]
    assert data.test_cases(r)[1][0]["output"] == "42"


def test_sandbox_policy_and_comparators():
    flags = sandbox._start_args("unique", 60)
    assert {"--pull=never", "--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
            "--pids-limit=32", "--security-opt=no-new-privileges", "--memory=512m", "--cpus=1"} <= set(flags)
    assert not {"--volume", "-v", "--mount", "--privileged"}.intersection(flags)
    assert sandbox._matches(b"  1.000  2\nYES \n", "1 2.0\nYES", False)
    assert not sandbox._matches(b"50000000000000000", "50000000000000001", False)
    assert sandbox._matches(b"[1,2]", "[1, 2]", True)
    assert not sandbox._matches(b"not json", "2", True)
    assert lcb._source("Notes\n```python\nprint(1)\n```") == "print(1)"


def test_resume_reuses_saved_completion(tmp_path, monkeypatch):
    mini_shard(tmp_path, monkeypatch, install=True)
    args = arguments("run", "delta6", "--base-url", "http://127.0.0.1:1234/v1", "--model", "fixture",
                     "--limit", "1", "--run-id", "resume-test")
    cfg = lcb._config(args)
    directory = lcb._directory(tmp_path, args.run_id)
    with lcb._checkpoint(directory, cfg) as (db, _):
        with db:
            db.execute("INSERT INTO items VALUES ('atcoder/echo','delta6','print(input())','{}',NULL)")
    seen = []
    async def grade(source, cases, fn, timeout):
        seen.append(source)
        return {"verdict": "pass", "passed": 2, "cases": 2}
    monkeypatch.setattr(lcb, "grade", grade)
    monkeypatch.setattr(lcb, "require_image", lambda: None)
    monkeypatch.setattr(lcb, "ChatClient", lambda *a, **k: pytest.fail("must not regenerate"))
    assert lcb.run_lcb(arguments("resume", "resume-test"), tmp_path) == 0
    assert lcb.run_lcb(arguments("resume", "resume-test"), tmp_path) == 0
    assert seen == ["print(input())"]
    with lcb._checkpoint(directory, None) as (db, _):
        assert lcb._summary(db, args.run_id)["pass@1"] == 1
    with pytest.raises(ValueError, match="configuration differs"):
        with lcb._checkpoint(directory, dict(cfg, model="other")):
            pass


@pytest.mark.skipif(os.getenv("BENCHRUN_LCB_DOCKER_TEST") != "1", reason="opt in with a prepared Docker daemon/image")
def test_docker_with_chat_endpoint_and_both_problem_styles(tmp_path, monkeypatch):
    mini_shard(tmp_path, monkeypatch, install=True)
    requests = []
    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            content = req["messages"][0]["content"]
            requests.append((self.path, content))
            if "Add two numbers" in content:
                source = "class Solution:\n    def add(self, a, b): return a+b"
            else:
                source = "print(input())"
            body = json.dumps({"choices": [{"message": {"content": source}, "finish_reason": "stop"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1"
            args = arguments("run", "delta6", "--base-url", url, "--model", "fixture", "--run-id", "docker-test")
            assert lcb.run_lcb(args, tmp_path) == 0
        finally:
            server.shutdown()
            thread.join()
    assert [p for p, _ in requests] == ["/v1/chat/completions"] * 2
    assert all("12345" not in prompt for _, prompt in requests)
    with sqlite3.connect(tmp_path / "lcb-runs" / "docker-test" / "run.sqlite3") as db:
        assert lcb._summary(db, "docker-test")["verdicts"] == {"pass": 2}
