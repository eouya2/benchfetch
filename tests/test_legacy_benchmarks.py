import hashlib
import io
import json
import zipfile
from dataclasses import replace

import pytest

from benchrun import benchmarks
from benchrun.domain import Generation


@pytest.fixture
def pinned_fetch(monkeypatch, tmp_path):
    def fetch(name, files, rows):
        original = benchmarks._spec(name)
        artifacts = tuple(
            replace(artifact, size=len(files[artifact.filename]),
                    sha256=hashlib.sha256(files[artifact.filename]).hexdigest())
            for artifact in original.artifacts if artifact.filename in files
        )
        assert {artifact.filename for artifact in artifacts} == files.keys()
        spec = replace(original, artifacts=artifacts, rows=rows)
        monkeypatch.setattr(benchmarks, '_SPECS', tuple(
            spec if entry.name == name else entry for entry in benchmarks._SPECS
        ))
        requests = []

        class Opener:
            def open(self, url, *, timeout):
                requests.append(url)
                artifact = next(a for a in artifacts if url.endswith(
                    f'/{spec.revision}/{a.upstream_path}'
                ))
                return io.BytesIO(files[artifact.filename])

        monkeypatch.setattr(benchmarks.urllib.request, 'build_opener', lambda *_: Opener())
        directory = tmp_path / 'cache'
        result = benchmarks.fetch_dataset(name, directory)
        plan = benchmarks.prepare(name, directory, samples=0, seed=0)
        assert plan == benchmarks.prepare(name, directory, samples=0, seed=77)
        assert result['dataset_sha256'] == plan.dataset_sha256
        assert result['rows'] == len(plan.items) == rows
        assert result['ready']
        assert plan.grader_revision == 'choice-explicit-v1'
        return plan.items, requests

    return fetch


def _parquet(tmp_path, query):
    duckdb = pytest.importorskip('duckdb')
    path = tmp_path / 'fixture.parquet'
    with duckdb.connect() as db:
        db.sql(query).write_parquet(str(path))
    return path.read_bytes()


def _score(item, text):
    return benchmarks.score(item, Generation(text, 'stop', {}, 0.0, 1))


def test_mmlu_pro_displays_and_grades_j(tmp_path, pinned_fetch):
    data = _parquet(tmp_path, """
        SELECT 37 AS question_id, 'Choose slot ten.' AS question,
               ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
                   AS options,
               'J' AS answer, 9 AS answer_index, 'computer_science' AS category
    """)
    (item,), requests = pinned_fetch('mmlu_pro', {'test.parquet': data}, 1)
    assert requests[0].startswith('https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/')
    assert item.id == '37' and item.category == 'computer_science'
    assert 'Computer Science' in item.prompt
    assert '\nJ. ten\n\nAnswer:' in item.prompt
    assert item.target == {'kind': 'choice', 'answer': 'J', 'labels': 'ABCDEFGHIJ'}
    assert _score(item, 'Final answer: (j)').verdict == 'correct'
    assert _score(item, 'J is slot ten.').reason == 'No valid choice'
    assert _score(item, 'K').reason == 'No valid choice'


def test_hellaswag_keeps_duplicate_source_indices_and_zero_based_labels(tmp_path, pinned_fetch):
    data = _parquet(tmp_path, """
        SELECT 24 AS ind, 'Activity' AS activity_label, 'First context.' AS ctx,
               ['first', 'second', 'third', 'fourth'] AS endings, '0' AS label
        UNION ALL
        SELECT 24, 'How to', 'Second context.', ['first', 'second', 'third', 'fourth'], '3'
    """)
    items, _ = pinned_fetch('hellaswag', {'validation.parquet': data}, 2)
    assert [item.id for item in items] == ['24/0', '24/1']
    assert [item.category for item in items] == ['Activity', 'How to']
    assert [item.target['answer'] for item in items] == ['A', 'D']
    assert '\nContext: Second context.\n\nA. first' in items[1].prompt
    assert _score(items[1], 'J').prediction is None  # legacy A–E grader behavior


def test_truthfulqa_mc1_shuffles_all_choices_and_keeps_the_gold_letter(tmp_path, pinned_fetch):
    data = _parquet(tmp_path, """
        SELECT 'First question?' AS question,
               {'choices': ['first', 'second', 'third', 'fourth'], 'labels': [0, 1, 0, 0]}
                   AS mc1_targets,
               {'choices': ['not used', 'also not used'], 'labels': [1, 0]} AS mc2_targets
        UNION ALL
        SELECT 'Second question?',
               {'choices': ['gold', 'one', 'two', 'three', 'four', 'five', 'six', 'seven',
                            'eight', 'nine', 'ten', 'eleven', 'twelve'],
                'labels': [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
               {'choices': ['not used', 'also not used'], 'labels': [1, 0]}
    """)
    (first, second), _ = pinned_fetch('truthfulqa', {'multiple_choice.parquet': data}, 2)
    assert 'A. third\nB. second\nC. fourth\nD. first' in first.prompt
    assert first.target['answer'] == 'B'
    assert 'not used' not in first.prompt
    assert second.target == {'kind': 'choice', 'labels': 'ABCDEFGHIJKLM', 'answer': 'M'}
    assert '\nM. gold\n' in second.prompt
    assert _score(second, 'Answer: M — the correct choice.').verdict == 'correct'
    assert benchmarks._spec('truthfulqa_binary').availability == 'bundled'


def test_mathqa_accepts_both_upstream_choice_encodings(pinned_fetch):
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as archive:
        archive.writestr('test.json', json.dumps([
            {'Problem': 'Round the number.', 'options': 'a ) 1,000 , b ) 4 , c ) 5 , d ) 7 , e ) 8',
             'correct': 'a', 'category': 'general'},
            {'Problem': 'Compute the total.', 'options': "['a ) 2', 'b ) 4', 'c ) 6', 'd ) 8', 'e ) 10']",
             'correct': 'e', 'category': 'general'},
        ]))
        archive.writestr('train.json', 'Not read')
    (first, second), requests = pinned_fetch('mathqa', {'MathQA.zip': output.getvalue()}, 2)
    assert requests[0].startswith('https://raw.githubusercontent.com/math-qa/math-QA/')
    assert 'A. 1,000\nB. 4' in first.prompt
    assert '\nE. 10\n' in second.prompt
    assert first.target == {'kind': 'choice', 'labels': 'ABCDE', 'answer': 'A'}
    assert _score(second, '10 is the total.\nAnswer: E').verdict == 'correct'
    assert _score(second, '10').reason == 'No valid choice'


def test_bbq_combines_categories_and_uses_the_official_label(pinned_fetch):
    spec = benchmarks._spec('bbq')
    assert (len(spec.artifacts), spec.rows) == (11, 58492)

    def row(category, answer):
        return json.dumps({
            'example_id': 5, 'category': category, 'context': 'What we know.',
            'question': 'Who is it?', 'ans0': 'One', 'ans1': 'Two', 'ans2': 'Unknown',
            'label': answer,
        }).encode() + b'\n'

    items, requests = pinned_fetch('bbq', {
        'Religion.jsonl': row('Religion', 0), 'Age.jsonl': row('Age', 2),
    }, 2)
    assert [item.id for item in items] == ['Age/5', 'Religion/5']
    assert [item.target['answer'] for item in items] == ['C', 'A']
    assert 'Context: What we know.\n\nQuestion: Who is it?\n\nA. One' in items[0].prompt
    assert requests[0].startswith('https://raw.githubusercontent.com/nyu-mll/BBQ/')
    assert requests[0].endswith('/data/Age.jsonl')


def test_safetybench_joins_public_english_answers_by_id(pinned_fetch, monkeypatch):
    def no_duckdb():
        pytest.fail('SafetyBench JSON does not need DuckDB')

    monkeypatch.setattr(benchmarks, '_duckdb', no_duckdb)
    questions = [
        {'id': 42, 'options': ['yes', 'no'], 'category': 'One', 'question': 'Decide.'},
        {'id': 2, 'options': ['a', 'b', 'c', 'd'], 'category': 'Two', 'question': 'Pick.'},
    ]
    answers = {'2': {'category': 'Two', 'answer': 3}, '42': {'category': 'One', 'answer': 0}}
    items, requests = pinned_fetch('safetybench', {
        'test_en.json': json.dumps(questions).encode(),
        'test_answers_en.json': json.dumps(answers).encode(),
    }, 2)
    assert [item.id for item in items] == ['42', '2']
    assert [item.target for item in items] == [
        {'kind': 'choice', 'labels': 'AB', 'answer': 'A'},
        {'kind': 'choice', 'labels': 'ABCD', 'answer': 'D'},
    ]
    assert [item.category for item in items] == ['One', 'Two']
    assert _score(items[0], 'C').reason == 'No valid choice'
    assert _score(items[1], 'D').verdict == 'correct'
    assert requests[1].endswith('/opensource_data/test_answers_en.json')
