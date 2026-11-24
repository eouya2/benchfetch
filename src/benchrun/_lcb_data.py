"""Pinned LiveCodeBench v6 shards; the upstream Python dataset loader is not executed."""
from __future__ import annotations

import base64
import hashlib
import json
import pickletools
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator
from urllib.request import urlopen

REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
ROOT_URL = f"https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/{REVISION}"


@dataclass(frozen=True)
class Shard:
    filename: str
    size: int
    sha256: str


SHARDS = {
    "delta1": Shard("test.jsonl", 1252609773, "2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f"),
    "delta2": Shard("test2.jsonl", 713377060, "095df7c5daf15f882c51a9deb84085cff1e073495a5dbcf95015a564d485f3a3"),
    "delta3": Shard("test3.jsonl", 623360766, "28ed26cc83363ce3f1fe2d5fad9f8393077beb1907b167a31bd3b32f80801b79"),
    "delta4": Shard("test4.jsonl", 1204644685, "d711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da"),
    "delta5": Shard("test5.jsonl", 557699297, "7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214"),
    "delta6": Shard("test6.jsonl", 134303240, "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"),
}
PACKS = (*SHARDS, "release_v6")
# Counts of the non-overlapping temporal additions to the pinned release.
_COUNTS = dict(zip(SHARDS, (400, 111, 101, 101, 167, 175), strict=True))


def selected(packs: list[str]) -> list[str]:
    if not packs or set(packs).difference(PACKS):
        raise ValueError(f"choose one or more LCB packs: {', '.join(PACKS)}")
    return [k for k in SHARDS if k in packs or "release_v6" in packs]


def _path(home: Path, shard: Shard) -> Path:
    return home / "datasets" / "lcb" / REVISION / shard.filename


def lcb_catalog(home: Path) -> list[dict]:
    rows = []
    for pack in PACKS:
        names = selected([pack])
        shards = [SHARDS[k] for k in names]
        paths = [_path(home, shard) for shard in shards]
        ready = all(p.is_file() and p.stat().st_size == s.size for p, s in zip(paths, shards))
        count = sum(_COUNTS[name] for name in names)
        if ready:
            try:
                count = sum(int(p.with_suffix(".rows").read_text()) for p in paths)
            except (OSError, ValueError):
                pass
        size = sum(s.size for s in shards)
        rows.append({"name": f"lcb:{pack}", "availability": "optional", "ready": ready,
                     "rows": count, "data_bytes": size, "download_bytes": size,
                     "source": "https://huggingface.co/datasets/livecodebench/code_generation_lite",
                     "license": "cc (upstream card; contest-platform content)", "revision": REVISION,
                     "files": [s.filename for s in shards]})
    return rows


def _verify(stream: BinaryIO, shard: Shard, sink: BinaryIO | None = None) -> int:
    digest = hashlib.sha256()
    size = rows = 0
    final_newline = True
    while block := stream.read(1024 * 1024):
        size += len(block)
        if size > shard.size:
            raise ValueError(f"{shard.filename} exceeds its pinned byte size")
        digest.update(block)
        rows += block.count(b"\n")
        final_newline = block.endswith(b"\n")
        if sink is not None:
            sink.write(block)
    if size != shard.size or digest.hexdigest() != shard.sha256:
        raise ValueError(f"{shard.filename} failed verification (expected {shard.size} bytes, SHA-256 {shard.sha256})")
    return rows + int(not final_newline)


def fetch_lcb(packs: list[str], home: Path) -> list[dict]:
    result = []
    for name in selected(packs):
        shard = SHARDS[name]
        path = _path(home, shard)
        path.parent.mkdir(parents=True, exist_ok=True)
        count = None
        if path.is_file() and path.stat().st_size == shard.size:
            with path.open("rb") as stream:
                try:
                    count = _verify(stream, shard)
                except ValueError:
                    pass  # Explicit fetch repairs a corrupt existing cache atomically.
        if count is None:
            with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
                stage = Path(temporary) / shard.filename
                with urlopen(f"{ROOT_URL}/{shard.filename}?download=true", timeout=120) as remote, stage.open("wb") as out:
                    count = _verify(remote, shard, out)
                stage.replace(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
            out.write(str(count))
        Path(out.name).replace(path.with_suffix(".rows"))
        result.append({"shard": name, "path": str(path), "sha256": shard.sha256,
                       "bytes": shard.size, "rows": count})
    return result


def problems(home: Path, packs: list[str]) -> Iterator[tuple[str, dict]]:
    names = selected(packs)
    for name in names:
        if not _path(home, SHARDS[name]).is_file():
            raise ValueError(f"missing {name}; run `benchrun lcb fetch {name}` first")
    for name in names:
        shard = SHARDS[name]
        with _path(home, shard).open("rb") as stream:
            _verify(stream, shard)
            stream.seek(0)
            for line in stream:
                yield name, json.loads(line)


def _private_cases(value: str) -> list[dict]:
    if value.lstrip().startswith("["):
        return json.loads(value)
    # The producer pickled a single JSON string, not Python objects. Inspect only
    # primitive string opcodes; never instantiate an Unpickler or execute REDUCE.
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(base64.b64decode(value, validate=True), 1024**3)
        if not decoder.eof or decoder.unused_data:
            raise ValueError("oversized or invalid private-case envelope")
        literal = None
        for op, arg, offset in pickletools.genops(raw):
            if op.name in {"PROTO", "FRAME", "MEMOIZE", "BINPUT", "LONG_BINPUT"}:
                continue
            if op.name in {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"} and literal is None:
                literal = arg
            elif op.name == "STOP" and literal is not None and offset == len(raw) - 1:
                return json.loads(literal)
            else:
                raise ValueError(f"unsupported private-case opcode: {op.name}")
    except zlib.error as exc:
        raise ValueError("invalid compressed private cases") from exc
    raise ValueError("invalid private-case envelope")


def test_cases(row: dict) -> tuple[str | None, list[dict]]:
    public = json.loads(row["public_test_cases"])
    private = _private_cases(row["private_test_cases"])
    if not isinstance(public, list) or not isinstance(private, list):
        raise ValueError("expected two test lists")
    function = json.loads(row["metadata"]).get("func_name")
    if function is not None and (not isinstance(function, str) or not function.isidentifier()):
        raise ValueError("invalid functional entry point")
    cases = public + private
    for case in cases:
        if (not isinstance(case, dict) or case.get("testtype") != ("functional" if function else "stdin")
                or not isinstance(case.get("input"), str) or not isinstance(case.get("output"), str)):
            raise ValueError("invalid LCB test or mismatched entry point")
    if not cases:
        raise ValueError("LCB item contains no test cases")
    return function, cases
