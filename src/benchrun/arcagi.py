"""Local ARC-AGI-2 public evaluation with exact task-level grid scoring."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from .domain import Item, Score, canonical_json

_ID = re.compile(r"[0-9a-f]{8}")
_ZIP_TASK = re.compile(r"(ARC-AGI-2-[^/]+)/data/evaluation/([0-9a-f]{8})\.json")
_MAX_TASKS = 120
_MAX_TASK_BYTES = 128 * 1024
_MAX_SOURCE_BYTES = 16 * 1024 * 1024


def _grid(value: object) -> bool:
    if not isinstance(value, list) or not 1 <= len(value) <= 30:
        return False
    first = value[0]
    if not isinstance(first, list) or not 1 <= len(first) <= 30:
        return False
    width = len(first)
    return all(
        isinstance(row, list) and len(row) == width
        and all(type(cell) is int and 0 <= cell <= 9 for cell in row)
        for row in value
    )


def _pairs(value: object) -> list[dict]:
    if not isinstance(value, list) or not value:
        raise ValueError("ARC task must have nonempty train and test pairs")
    for pair in value:
        if not isinstance(pair, dict) or pair.keys() != {"input", "output"}:
            raise ValueError("ARC pair must have exactly input and output grids")
        if not _grid(pair["input"]) or not _grid(pair["output"]):
            raise ValueError("ARC grids must be 1–30 rows by 1–30 columns with integer cells 0–9")
    return value


def load_rows(data: bytes) -> Iterator[Item]:
    """Load normalized JSONL with one {id, train, test} object per task."""
    for line in BytesIO(data):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or row.keys() != {"id", "train", "test"}:
            raise ValueError("ARC JSONL rows must have exactly id, train, and test")
        task_id = row["id"]
        if not isinstance(task_id, str) or not _ID.fullmatch(task_id):
            raise ValueError("ARC task ID must contain eight lowercase hex digits")
        train, test = _pairs(row["train"]), _pairs(row["test"])
        inputs = [pair["input"] for pair in test]
        prompt = (
            "Infer the rule from the demonstration input/output pairs and apply it to every test input. "
            "A grid is a rectangular array of rows with integer cells from 0 to 9.\n"
            'Reply with only one JSON object, with the key "predictions". Its value is a list with one '
            "entry per test input, in the given order. Each entry is a list of one or two candidate output "
            "grids for that input. For a single test input, a single 1×1 all-zero guess would be "
            '{"predictions":[[[[0]]]]}. Do not include Markdown or commentary.\n\n'
            f"Demonstration pairs: {canonical_json(train)}\n"
            f"Test inputs (in order, {len(inputs)} total): {canonical_json(inputs)}"
        )
        yield Item(task_id, prompt, {"kind": "arc_grid", "outputs": [pair["output"] for pair in test]})


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return result


def score_text(item: Item, text: str) -> Score:
    """A task is correct only if every test output matches one of its two guesses."""
    try:
        reply = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return Score("invalid", "Expected one valid JSON object")
    if not isinstance(reply, dict) or reply.keys() != {"predictions"}:
        return Score("invalid", 'Expected a JSON object with only a "predictions" key')
    predictions = reply["predictions"]
    expected = item.target["outputs"]
    if not isinstance(predictions, list) or len(predictions) != len(expected):
        return Score("invalid", f"Expected one prediction entry for each of {len(expected)} test inputs")
    if any(not isinstance(guesses, list) or not 1 <= len(guesses) <= 2
           or not all(_grid(grid) for grid in guesses) for guesses in predictions):
        return Score("invalid", "Expected one or two valid grids in each prediction entry")
    matched = sum(grid in guesses for grid, guesses in zip(expected, predictions))
    return Score("correct" if matched == len(expected) else "incorrect",
                 f"Matched {matched} of {len(expected)} test outputs", canonical_json(predictions))


def _normalize(tasks: Iterable[tuple[str, bytes]]) -> bytes:
    result = BytesIO()
    for task_id, raw in tasks:
        task = json.loads(raw)
        if not isinstance(task, dict) or task.keys() != {"train", "test"}:
            raise ValueError(f"Expected train and test pairs in ARC task {task_id}")
        result.write(canonical_json({"id": task_id, **task}).encode() + b"\n")
    return result.getvalue()


def _read_file(path: Path, limit: int) -> bytes:
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"ARC source file exceeds {limit} bytes: {path}")
    return data


def _zip_tasks(archive: ZipFile, tasks: list[tuple[str, ZipInfo]]) -> Iterator[tuple[str, bytes]]:
    for task_id, member in sorted(tasks):
        if member.file_size > _MAX_TASK_BYTES:
            raise ValueError(f"ARC task ZIP member is too large: {member.filename}")
        if member.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
            raise ValueError(f"Unsupported compression for ARC ZIP member: {member.filename}")
        with archive.open(member) as file:
            yield task_id, file.read(_MAX_TASK_BYTES + 1)


def _source_zip(source: Path) -> bytes:
    if source.stat().st_size > _MAX_SOURCE_BYTES:
        raise ValueError("ARC repository ZIP exceeds 16 MiB")
    try:
        with ZipFile(source) as archive:
            tasks = []
            roots = set()
            for member in archive.infolist():
                if match := _ZIP_TASK.fullmatch(member.filename):
                    root, task_id = match.groups()
                    roots.add(root)
                    tasks.append((task_id, member))
            if (len(roots) != 1 or not 1 <= len(tasks) <= _MAX_TASKS
                    or len({task_id for task_id, _ in tasks}) != len(tasks)):
                raise ValueError("Expected a GitHub ARC-AGI-2 ZIP with one copy of the evaluation files")
            return _normalize(_zip_tasks(archive, tasks))
    except (BadZipFile, RuntimeError) as exc:
        raise ValueError(f"Could not read ARC repository ZIP: {exc}") from exc


def source_bytes(source: Path) -> bytes:
    """Read a normalized .jsonl, public evaluation directory, repo root, or GitHub repo ZIP."""
    if source.is_dir():
        evaluation = source / "data" / "evaluation"
        directory = evaluation if evaluation.is_dir() else source
        paths = sorted(path for path in directory.glob("*.json") if _ID.fullmatch(path.stem))
        if not 1 <= len(paths) <= _MAX_TASKS:
            raise ValueError("Expected 1–120 ARC public evaluation files named as eight hex digits plus .json")
        return _normalize((path.stem, _read_file(path, _MAX_TASK_BYTES)) for path in paths)
    if source.suffix.lower() == ".jsonl":
        return _read_file(source, _MAX_SOURCE_BYTES)
    if source.suffix.lower() == ".zip":
        return _source_zip(source)
    raise ValueError("Expected ARC normalized .jsonl, public evaluation directory, repo root, or GitHub repo ZIP")
