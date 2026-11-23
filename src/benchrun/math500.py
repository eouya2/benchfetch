"""MATH-500 with Math-Verify symbolic comparison of the final answer."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from functools import cache
from io import BytesIO

from .domain import Item, Score

_RESPONSE_TAIL = 65_536
_MAX_ANSWER = 2_048
_BOX = re.compile(r"(?<!\\)\\(?:boxed|fbox)\s*\{")
_BRACE = re.compile(r"\\[{}\\]|[{}]")
_FINAL = re.compile(r"\b(?:final\s+)?answer(?:[ \t]+is\b[ \t]*:?|[ \t]*:)", re.I)
_DISPLAYS = ((r"\[", r"\]"), ("$$", "$$"))
_LITERAL = re.compile(r"[A-Za-z]+(?:[ -][A-Za-z]+)*|\([A-Za-z]\)")
_TEXT = re.compile(r"\\text\{([^{}]+)\}")


@cache
def _verifier():
    try:
        from math_verify import LatexExtractionConfig, parse, verify
    except ImportError as exc:
        raise ValueError(
            "MATH-500 requires its symbolic verifier; from the checkout run: "
            "uv pip install -e '.[math]'"
        ) from exc
    return parse, verify, (LatexExtractionConfig(boxed_match_priority=-1),)


def check_ready() -> None:
    _verifier()


def load_rows(data: bytes) -> Iterator[Item]:
    for line_number, line in enumerate(BytesIO(data), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            item_id = row["unique_id"]
            problem = row["problem"]
            answer = row["answer"]
            subject = row.get("subject")
            if (
                not all(isinstance(value, str) and value.strip()
                        for value in (item_id, problem, answer))
                or len(answer) > _MAX_ANSWER
                or (subject is not None and not isinstance(subject, str))
            ):
                raise ValueError("expected unique_id, problem and a short answer")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid MATH-500 row at line {line_number}: {exc}") from exc
        prompt = problem + "\n\nGive your final answer in \\boxed{...}."
        yield Item(item_id, prompt, {"kind": "math500", "answer": answer}, subject)


def _box_contents(tail: str, start: int) -> str | None:
    depth = 1
    for brace in _BRACE.finditer(tail, start, start + _MAX_ANSWER + 1):
        match brace[0]:
            case "{":
                depth += 1
            case "}":
                depth -= 1
                if not depth:
                    return tail[start:brace.start()]
    return None


def _unwrap(answer: str) -> str:
    answer = answer.strip().removesuffix(".").strip()
    for start, end in (("**", "**"), *_DISPLAYS, (r"\(", r"\)"), ("$", "$")):
        if answer.startswith(start) and answer.endswith(end) and len(answer) > len(start + end):
            answer = answer[len(start):-len(end)].strip()
    return answer


def _final_answer(response: str) -> str | None:
    tail = response[-_RESPONSE_TAIL:].strip()
    box = final = None
    for marker in _BOX.finditer(tail):
        box = marker
    for marker in _FINAL.finditer(tail):
        final = marker
    if box is not None and (final is None or box.start() > final.start()):
        return _box_contents(tail, box.end())
    if final is not None:
        rest = tail[final.end():].strip()
        # Also accepts a bold label, e.g. **Final answer:** 1/2.
        if rest.startswith("**") and "**" not in rest[2:]:
            rest = rest[2:].lstrip()
        if rest.endswith("**") and not rest.startswith("**"):
            rest = rest[:-2].rstrip()
        for start, end in _DISPLAYS:
            if rest.startswith(start):
                stop = rest.find(end, len(start))
                return rest[:stop + len(end)] if stop >= 0 else None
        return rest.partition("\n")[0]

    # If no marker is present, consider only the final line or display block.
    tail = tail.removesuffix(".").rstrip()
    for start, end in _DISPLAYS:
        if tail.endswith(end):
            opening = tail.rfind(start, 0, len(tail) - len(end))
            if opening >= 0:
                return tail[opening:]
    return tail.rpartition("\n")[2]


def _literal(answer: str) -> str | None:
    wrapped = _TEXT.fullmatch(answer)
    if wrapped:
        answer = wrapped[1].strip()
    return answer.strip("()").casefold() if _LITERAL.fullmatch(answer) else None


def score_text(item: Item, text: str) -> Score:
    parse, verify, config = _verifier()
    extracted = _final_answer(text)
    if extracted is None or len(extracted) > _MAX_ANSWER or not extracted.strip():
        return Score("invalid", "No bounded final answer found")
    answer = _unwrap(extracted)
    reference = _unwrap(item.target["answer"])
    # A small number of official gold answers are named entities or choices.
    if _TEXT.fullmatch(reference) and (literal := _literal(reference)) is not None:
        if _literal(answer) == literal:
            return Score("correct", "Final answer matches the reference text", answer)
        return Score("incorrect", "Final answer differs from the reference text", answer)

    def parse_latex(value: str):
        # Restrict extraction to one LaTeX expression: never use SymPy's
        # Python-expression parser, and never extract numbers from the reasoning.
        if not value or re.search(r"(?<!\\)\$|\\\[|\\\]", value):
            return []
        return parse(
            rf"\[{value}\]", extraction_config=config, fallback_mode="no_fallback",
            extraction_mode="first_match", parsing_timeout=2,
        )

    gold = parse_latex(reference)
    if not gold:
        return Score("invalid", "Reference answer is not parseable as math", answer)
    prediction = parse_latex(answer)
    if not prediction:
        return Score("invalid", "Final answer is not parseable as math", answer)
    if verify(gold, prediction, timeout_seconds=2):
        return Score("correct", "Final answer is symbolically equivalent", answer)
    return Score("incorrect", "Final answer differs from the reference", answer)
