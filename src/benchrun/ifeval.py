"""Google IFEval, using official strict prompt-level accuracy (all checks pass)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import cache
from io import BytesIO

from .domain import Item, Score


@cache
def _registry():
    try:
        import langdetect

        from ._ifeval import instructions_registry, instructions_util
    except ImportError as exc:
        raise ValueError(
            "IFEval requires verifier dependencies; from the checkout run: "
            "uv pip install -e '.[instructions]'"
        ) from exc

    try:
        # NLTK 3.9.2 loads English punkt_tab for both the upstream legacy pickle
        # name and word_tokenize. Do not download anything from the scorer.
        instructions_util.nltk.tokenize.sent_tokenize("Ready.")
    except (LookupError, OSError) as exc:
        raise ValueError(
            "IFEval requires the NLTK sentence tokenizer; run python -m nltk.downloader punkt_tab."
        ) from exc

    # langdetect otherwise samples nondeterministically on short or mixed text.
    langdetect.DetectorFactory.seed = 0
    try:
        langdetect.detect("This English sentence verifies that language profiles are installed.")
    except (langdetect.LangDetectException, OSError) as exc:
        raise ValueError("IFEval requires langdetect profiles; reinstall langdetect==1.0.9.") from exc
    return instructions_registry.INSTRUCTION_DICT


def check_ready() -> None:
    _registry()


def load_rows(data: bytes) -> Iterator[Item]:
    for line_number, line in enumerate(BytesIO(data), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            key = row["key"]
            prompt = row["prompt"]
            instruction_ids = row["instruction_id_list"]
            kwargs = row["kwargs"]
            if (
                type(key) is not int
                or not isinstance(prompt, str)
                or not prompt.strip()
                or not isinstance(instruction_ids, list)
                or not instruction_ids
                or not all(isinstance(value, str) and value for value in instruction_ids)
                or not isinstance(kwargs, list)
                or len(kwargs) != len(instruction_ids)
                or not all(isinstance(value, dict) for value in kwargs)
            ):
                raise ValueError("expected key, prompt, instruction IDs and matching kwargs")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid IFEval row at line {line_number}: {exc}") from exc
        yield Item(str(key), prompt, {
            "kind": "ifeval",
            "instruction_id_list": instruction_ids,
            "kwargs": kwargs,
        })


def score_text(item: Item, text: str) -> Score:
    registry = _registry()
    if not text.strip():
        return Score("incorrect", "IFEval requires a nonblank response")

    failed = []
    # Mirrors evaluation_lib.test_instruction_following_strict: build each
    # instruction, rebind a prompt argument when requested, and check raw text.
    for instruction_id, kwargs in zip(
        item.target["instruction_id_list"], item.target["kwargs"], strict=True
    ):
        try:
            instruction = registry[instruction_id](instruction_id)
            if kwargs.keys() != set(instruction.get_instruction_args_keys()):
                raise ValueError("provide the full official instruction arguments")
            instruction.build_description(**kwargs)
            args = instruction.get_instruction_args()
            if args and "prompt" in args:
                instruction.build_description(prompt=item.prompt)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid IFEval check {instruction_id!r} for item {item.id}: {exc}"
            ) from exc
        if not instruction.check_following(text):
            failed.append(instruction_id)

    if failed:
        return Score("incorrect", "IFEval strict checks failed: " + ", ".join(failed))
    return Score("correct", "All IFEval strict checks passed")
