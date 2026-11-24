"""Execute submitted programs only in an offline Docker container. Score on the host."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
from decimal import Decimal, InvalidOperation
from uuid import uuid4

IMAGE = "python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df"
_MAX_OUTPUT = 16 * 1024 * 1024
_PYTHON = "/usr/local/bin/python"
_PATH = "PATH=/usr/local/bin:/usr/bin:/bin"
# Only source, the method name and ONE input are delivered to the container.
# Redirect incidental print()s from functional solutions away from the result.
_FUNCTION = """\
import contextlib, json, os, runpy, sys, typing
args = [json.loads(line) for line in sys.stdin.read().splitlines()]
with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
    ns = runpy.run_path('/tmp/solution.py', init_globals=vars(typing).copy())
    name = sys.argv[1]
    fn = getattr(ns['Solution'](), name) if 'Solution' in ns else ns[name]
    result = fn(*args)
print(json.dumps(result, allow_nan=False))
"""


def _control(*args: str, data: bytes | None = None, timeout: int = 60) -> None:
    # Output here belongs to trusted Docker setup commands, never submissions.
    try:
        result = subprocess.run(["docker", *args], input=data, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"Docker {args[0]} timed out; check the selected Docker daemon") from exc
    if result.returncode:
        raise ValueError(f"Docker {args[0]} failed: {result.stderr.decode(errors='replace').strip()}")


def prepare_image() -> None:
    _control("pull", IMAGE, timeout=600)


def require_image() -> None:
    try:
        _control("image", "inspect", "--format", "{{.Id}}", IMAGE)
    except (ValueError, FileNotFoundError) as exc:
        raise ValueError(f"LCB needs Docker and the pinned Python image. Run `benchrun lcb prepare`: {exc}") from exc


def _start_args(name: str, lifetime: int) -> list[str]:
    # Docker may add proxies from the CLI config even without --env; explicitly
    # erase all proxy names. env -i also gives the PID 1 and candidate clean envs.
    proxies = ("http_proxy", "https_proxy", "no_proxy", "all_proxy", "ftp_proxy")
    return ["run", "--detach", "--rm", "--pull=never", "--name", name,
            "--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--pids-limit=32", "--cpus=1",
            "--memory=512m", "--memory-swap=512m", "--ulimit", "nofile=64:64",
            "--ulimit", "core=0:0", "--log-driver=none", "--workdir=/tmp",
            "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777",
            *(f"--env={key}=" for key in (*proxies, *(v.upper() for v in proxies))),
            "--entrypoint=/usr/bin/env", IMAGE, "-i", _PATH, "sleep", str(lifetime)]


class _OutputLimit(Exception):
    pass


async def _execute(name: str, fn: str | None, data: str, timeout: int) -> tuple[int, bytes]:
    command = ["-c", _FUNCTION, fn] if fn is not None else ["/tmp/solution.py"]
    proc = await asyncio.create_subprocess_exec(
        "docker", "exec", "-i", name, "/usr/bin/env", "-i", _PATH, _PYTHON, "-I", "-B", *command,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )
    assert proc.stdin is not None and proc.stdout is not None
    stdin, stdout = proc.stdin, proc.stdout

    async def feed() -> None:
        try:
            view = memoryview(data.encode())
            for offset in range(0, len(view), 65536):
                stdin.write(view[offset:offset + 65536])
                await stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            stdin.close()

    feeder = asyncio.create_task(feed())
    try:
        async with asyncio.timeout(timeout):
            output = bytearray()
            while chunk := await stdout.read(65536):
                if len(output) + len(chunk) > _MAX_OUTPUT:
                    raise _OutputLimit
                output.extend(chunk)
            await feeder
            return await proc.wait(), bytes(output)
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        feeder.cancel()
        await asyncio.gather(feeder, return_exceptions=True)
        # Drain the CLI's pipe after killing it; wait() alone can hang on a full pipe.
        while await stdout.read(65536):
            pass
        await proc.wait()


def _matches(output: bytes, expected: str, functional: bool) -> bool:
    try:
        actual = output.decode()
        if functional:
            return json.loads(actual) == json.loads(expected)
        actual_lines = actual.strip().split("\n")
        expected_lines = expected.strip().split("\n")
        if len(actual_lines) != len(expected_lines):
            return False
        for a, e in zip(actual_lines, expected_lines):
            if a.strip() != e.strip() and list(map(Decimal, a.split())) != list(map(Decimal, e.split())):
                return False
        return True
    except (ValueError, InvalidOperation, RecursionError):
        return False


async def grade(source: str, cases: list[dict], function: str | None, timeout: int) -> dict:
    if not cases:
        raise ValueError("dataset item has no tests")
    if not source.strip():
        return {"verdict": "no_code", "passed": 0, "cases": len(cases)}
    name = f"benchrun-lcb-{uuid4().hex}"
    # A finite PID 1 lifetime bounds orphaned containers even after a host SIGKILL.
    try:
        _control(*_start_args(name, 120 + (timeout + 5) * len(cases)))
        _control("exec", "-i", name, "/bin/sh", "-c", "umask 077; cat >/tmp/solution.py", data=source.encode())
        passed = 0
        verdict = "pass"
        for case in cases:
            try:
                status, output = await _execute(name, function, case['input'], timeout)
            except TimeoutError:
                verdict = "timeout"
            except _OutputLimit:
                verdict = "output_limit"
            else:
                if status:
                    # A disconnected daemon must not turn into a wrong answer.
                    _control("info", "--format", "{{.ServerVersion}}")
                    verdict = "runtime_error"
                elif not _matches(output, case['output'], function is not None):
                    verdict = "wrong_answer"
                else:
                    passed += 1
                    continue
            break
        return {"verdict": verdict, "passed": passed, "cases": len(cases)}
    finally:
        # This also kills any surviving exec descendants; the next problem starts clean.
        try:
            result = subprocess.run(["docker", "rm", "--force", name], stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE, timeout=30)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"Docker cleanup timed out: remove {name}") from exc
        if result.returncode and b"No such container" not in result.stderr:
            raise ValueError(f"Docker cleanup failed for {name}: {os.fsdecode(result.stderr).strip()}")
