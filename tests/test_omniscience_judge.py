"""Exercise both Chat Completions endpoints and SQLite without opening a socket."""

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from benchrun import engine, omniscience
from benchrun.config import RunConfig
from benchrun.domain import BenchmarkPlan, Item
from benchrun.provider import ChatClient
from benchrun.report import summarize
from benchrun.runs import create_run, open_run


def plan(count: int) -> BenchmarkPlan:
    items = [Item(str(i), f"Answer question {i}", {
        "kind": "omniscience", "question": f"Question {i}?", "answer": f"Secret reference {i}",
    }) for i in range(count)]
    return BenchmarkPlan(omniscience.BENCHMARK, "test-fixture", "test-digest", omniscience.PROTOCOL, items)


CONFIG = RunConfig("https://answer.invalid/v1", "candidate", api_key_env="TEST_ANSWER_KEY",
                   judge_base_url="https://judge.invalid/v1", judge_model="evaluator",
                   judge_api_key_env="TEST_JUDGE_KEY", concurrency=1, max_attempts=1, use_cache=False)


def wire(monkeypatch, handler):
    def client(url, **kwargs):
        return ChatClient(url, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(engine, "ChatClient", client)
    monkeypatch.setenv("TEST_ANSWER_KEY", "answer-only-secret")
    monkeypatch.setenv("TEST_JUDGE_KEY", "judge-only-secret")


def response(text: str, finish: str = "stop") -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"finish_reason": finish, "message": {"content": text}}]})


async def test_public_index_and_four_way_judge(tmp_path: Path, monkeypatch):
    answers = iter(["first", "second", "wrong", "partial", ""])
    letters = iter("AABCD")
    judge_prompts = []

    def gateway(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        if request.url.host == "answer.invalid":
            assert request.headers["Authorization"] == "Bearer answer-only-secret"
            assert body["model"] == "candidate"
            assert "Secret reference" not in body["messages"][0]["content"]
            return response(next(answers))
        assert request.url.host == "judge.invalid"
        assert request.headers["Authorization"] == "Bearer judge-only-secret"
        assert body["model"] == "evaluator" and body["reasoning_effort"] == "medium"
        judge_prompts.append(body["messages"][0]["content"])
        return response(next(letters))

    wire(monkeypatch, gateway)
    run = create_run(tmp_path, CONFIG, [plan(5)])
    with open_run(tmp_path, run, writable=True) as store:
        await engine.execute(store, tmp_path / "cache", progress_stream=None)
        rows = list(store.export_rows())
        report = summarize(store)
        offline = summarize(store, rescore=True)

    assert [r["verdict"] for r in rows] == ["correct", "correct", "incorrect", "partial_answer", "not_attempted"]
    assert [r["judge_generation"]["text"] for r in rows] == list("AABCD")
    assert len(judge_prompts) == 5
    assert "Question: Question 0?\nGold target: Secret reference 0\nPredicted answer: first" in judge_prompts[0]
    assert "Example 7 - CORRECT:" in judge_prompts[0]
    assert "Predicted answer: \n\nGrade the predicted answer" in judge_prompts[-1]
    assert report["benchmarks"][0]["omniscience"] == {
        "correct": 2, "incorrect": 1, "partial_answer": 1, "not_attempted": 1,
        "invalid": 0, "graded": 5, "index_on_graded": 20, "index": 20,
    }
    assert report["benchmarks"][0]["grader_revision"] == omniscience.PROTOCOL
    assert report["run"]["config"]["judge_model"] == "evaluator"
    assert report["run"]["config"]["judge_api_key_env"] == "TEST_JUDGE_KEY"
    assert "-only-secret" not in json.dumps([report, rows])
    assert offline["scoring"] == offline["benchmarks"][0]["scoring"] == "recorded"
    assert offline["benchmarks"][0]["omniscience"] == report["benchmarks"][0]["omniscience"]


@pytest.mark.parametrize("failed_judgment", ["server", "explanation", "truncated"])
async def test_retry_only_judge_after_failure(tmp_path: Path, monkeypatch, failed_judgment: str):
    calls = []

    def gateway(request):
        calls.append(request.url.host)
        if len(calls) == 1:
            return response("I don't know")
        if len(calls) == 2:
            if failed_judgment == "server":
                return httpx.Response(503)
            return response("A or D" if failed_judgment == "explanation" else "A",
                            "length" if failed_judgment == "truncated" else "stop")
        return response("D")

    wire(monkeypatch, gateway)
    run = create_run(tmp_path, CONFIG, [plan(1)])
    with open_run(tmp_path, run, writable=True) as store:
        with pytest.raises(ValueError, match="judge.*resume to retry"):
            await engine.execute(store, tmp_path / "cache", progress_stream=None)
        row, = store.export_rows()
        assert row["generation"]["text"] == "I don't know" and row["verdict"] is None
        assert row["judge_generation"] is None and store.metadata()["status"] == "failed"
        assert summarize(store, rescore=True)["benchmarks"][0]["omniscience"]["index"] is None
    monkeypatch.delenv("TEST_ANSWER_KEY")
    with open_run(tmp_path, run, writable=True) as store:
        await engine.execute(store, tmp_path / "cache", progress_stream=None)
        score = summarize(store)["benchmarks"][0]["omniscience"]
        assert score["index"] == score["invalid"] == 0 and score["not_attempted"] == 1
        assert calls == ["answer.invalid", "judge.invalid", "judge.invalid"]


async def test_nonreasoning_local_judge_can_omit_effort(tmp_path, monkeypatch):
    def gateway(request):
        if request.url.host == "answer.invalid":
            return response("I don't know")
        if "reasoning_effort" in json.loads(request.content):
            return httpx.Response(400)
        return response("D")

    wire(monkeypatch, gateway)
    run = create_run(tmp_path, replace(CONFIG, judge_send_effort=False), [plan(1)])
    with open_run(tmp_path, run, writable=True) as store:
        await engine.execute(store, tmp_path / "cache", progress_stream=None)
        result = summarize(store)
        assert result["run"]["config"]["judge_send_effort"] is False
        assert result["benchmarks"][0]["omniscience"]["not_attempted"] == 1


async def test_invalid_generation_is_not_an_abstention(tmp_path: Path, monkeypatch):
    def gateway(request):
        assert request.url.host == "answer.invalid"
        return response("", "content_filter")

    wire(monkeypatch, gateway)
    run = create_run(tmp_path, CONFIG, [plan(1)])
    with open_run(tmp_path, run, writable=True) as store:
        await engine.execute(store, tmp_path / "cache", progress_stream=None)
        result = summarize(store)["benchmarks"][0]["omniscience"]
    assert result["invalid"] == 1 and result["graded"] == result["not_attempted"] == 0
    assert result["index"] is result["index_on_graded"] is None


def test_no_implicit_judge_or_persisted_token(tmp_path: Path):
    for config in (
        replace(CONFIG, judge_base_url=None), replace(CONFIG, judge_model=None),
        replace(CONFIG, judge_base_url="https://secret@judge.invalid/v1"),
        replace(CONFIG, judge_api_key_env="sk-not-an-environment-name"),
    ):
        with pytest.raises(ValueError):
            create_run(tmp_path, config, [plan(1)])
    assert not (tmp_path / "runs").exists()


async def test_new_run_reuses_only_answer_cache(tmp_path: Path, monkeypatch):
    calls = []

    def gateway(request):
        model = json.loads(request.content)["model"]
        calls.append(model)
        return response({"candidate": "unchanged answer", "judge-one": "A", "judge-two": "B"}[model])

    wire(monkeypatch, gateway)
    for judge, wanted in (("judge-one", 100), ("judge-two", -100)):
        config = replace(CONFIG, use_cache=True, judge_model=judge)
        run = create_run(tmp_path, config, [plan(1)])
        with open_run(tmp_path, run, writable=True) as store:
            await engine.execute(store, tmp_path / "cache", progress_stream=None)
            bench, = summarize(store)["benchmarks"]
            assert bench["omniscience"]["index"] == wanted
            assert bench["cache_hits"] == int(judge == "judge-two")
    assert calls == ["candidate", "judge-one", "judge-two"]
