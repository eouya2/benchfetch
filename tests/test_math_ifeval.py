import hashlib
import json
from importlib.resources import files

import pytest

from benchrun import ifeval, math500


@pytest.mark.parametrize(
    ("loader", "name", "count", "sha256"),
    [
        (math500, "math500", 500, "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"),
        (ifeval, "ifeval", 541, "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49"),
    ],
)
def test_original_fixture_shape(loader, name, count, sha256):
    data = files("benchrun").joinpath("data", f"{name}.jsonl").read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha256
    items = list(loader.load_rows(data))
    assert len(items) == len({item.id for item in items}) == count
    assert all(item.target["kind"] == name for item in items)
    raw = json.loads(data.splitlines()[0])
    if loader is math500:
        assert items[0].id == raw["unique_id"]
        assert items[0].category == raw["subject"]
        assert items[0].prompt.startswith(raw["problem"])
        assert items[0].target["answer"] == raw["answer"]
    else:
        assert items[0].id == str(raw["key"])
        assert items[0].prompt == raw["prompt"]
        assert items[0].target["instruction_id_list"] == raw["instruction_id_list"]
        assert items[0].target["kwargs"] == raw["kwargs"]


def _math_item(answer):
    data = json.dumps({"unique_id": "local", "problem": "Compute.", "answer": answer}).encode()
    return next(math500.load_rows(data))


@pytest.fixture
def math_verifier():
    pytest.importorskip("math_verify")
    math500.check_ready()


@pytest.mark.parametrize(
    ("gold", "response", "prediction"),
    [
        (r"\frac{1}{2}", "We reduce the expression.\n**Final answer:** 0.5", "0.5"),
        (r"\sqrt{2}", r"First an intermediate \boxed{0}; then \boxed{\frac{\sqrt{8}}{2}}.",
         r"\frac{\sqrt{8}}{2}"),
        (r"\{1,2\}", "Final answer:\n\\[\n\\{2,1\\}\n\\]", r"\{2,1\}"),
        (r"\text{(C)}", "Final answer: C", "C"),
    ],
)
def test_math_final_equivalence(math_verifier, gold, response, prediction):
    score = math500.score_text(_math_item(gold), response)
    assert score.verdict == "correct"
    assert score.prediction == prediction


def test_math_does_not_credit_intermediate_or_incomplete_answer(math_verifier):
    item = _math_item("42")
    assert math500.score_text(item, "We found $42$ in a calculation.\nFinal answer: 12").verdict == "incorrect"
    assert math500.score_text(item, r"\boxed{42}, later \boxed{12").verdict == "invalid"
    assert math500.score_text(item, "Answer: " + "1" * 2049).verdict == "invalid"
    assert math500.score_text(item, "42\n").verdict == "correct"


@pytest.fixture
def ifeval_verifier():
    for dependency in ("absl", "immutabledict", "langdetect", "nltk"):
        pytest.importorskip(dependency)
    try:
        ifeval.check_ready()
    except ValueError as exc:
        if isinstance(exc.__cause__, LookupError):
            pytest.skip(str(exc))
        raise


def _ifeval_item(ids, kwargs):
    data = json.dumps({
        "key": 1, "prompt": "User prompt\n", "instruction_id_list": ids, "kwargs": kwargs,
    }).encode()
    return next(ifeval.load_rows(data))


def test_ifeval_requires_all_instructions_on_raw_response(ifeval_verifier):
    item = _ifeval_item(["startend:quotation", "punctuation:no_comma"], [{}, {}])
    assert item.prompt == "User prompt\n"
    assert ifeval.score_text(item, '"Hello world"').verdict == "correct"
    assert ifeval.score_text(item, '\n"Hello, world"').reason.endswith("punctuation:no_comma")
    # Official loose scoring strips asterisks; strict scoring does not.
    assert ifeval.score_text(item, '*"Hello world"*').reason.endswith("startend:quotation")
    assert ifeval.score_text(item, " \n").verdict == "incorrect"


def test_ifeval_sentence_count_and_language_are_deterministic(ifeval_verifier):
    item = _ifeval_item(
        ["length_constraints:number_sentences", "language:response_language"],
        [{"num_sentences": 2, "relation": "at least"}, {"language": "en"}],
    )
    text = "This is the first sentence in English. Here is one more English sentence."
    scores = [ifeval.score_text(item, text) for _ in range(3)]
    assert all(score == scores[0] for score in scores)
    assert scores[0].verdict == "correct"
    assert ifeval.score_text(item, "This is only one sentence in English.").verdict == "incorrect"


def test_ifeval_readiness_reports_missing_resource(monkeypatch):
    nltk = pytest.importorskip("nltk")
    for dependency in ("absl", "immutabledict", "langdetect"):
        pytest.importorskip(dependency)

    def missing(_text):
        raise LookupError("missing punkt_tab")

    ifeval._registry.cache_clear()
    monkeypatch.setattr(nltk.tokenize, "sent_tokenize", missing)
    with pytest.raises(ValueError, match=r"nltk\.downloader punkt_tab"):
        ifeval.check_ready()


@pytest.mark.parametrize("loader", [math500, ifeval])
def test_local_rows_report_line_numbers(loader):
    with pytest.raises(ValueError, match="at line 2"):
        list(loader.load_rows(b"\n{}\n"))
