import csv
import hashlib
import json
from pathlib import Path

import pytest

from benchrun import benchmarks
from benchrun.benchmarks import catalog, fetch_dataset, import_dataset, prepare, score
from benchrun.domain import Generation, Item


def generation(text: str, finish: str | None = None) -> Generation:
    return Generation(text, finish, {}, 0.0, 1)


@pytest.mark.parametrize(
    ('name', 'rows'),
    [('arc_challenge', 1172), ('gsm8k', 1319), ('truthfulqa_binary', 790), ('winogrande', 1267)],
)
def test_bundled_rows_and_reproducible_sampling(tmp_path: Path, name: str, rows: int):
    full = prepare(name, tmp_path, samples=0, seed=9)
    assert len(full.items) == len({item.id for item in full.items}) == rows
    assert prepare(name, tmp_path, samples=rows + 1, seed=2) == full
    sample = prepare(name, tmp_path, samples=10, seed=9)
    assert sample == prepare(name, tmp_path, samples=10, seed=9)
    assert sample.items != prepare(name, tmp_path, samples=10, seed=8).items
    assert len(sample.items) == 10
    assert sample.dataset_sha256 == full.dataset_sha256
    assert not list(tmp_path.iterdir())


def test_arc_numeric_source_keys_are_choice_positions(tmp_path: Path):
    plan = prepare('arc_challenge', tmp_path, samples=0, seed=0)
    by_id = {item.id: item for item in plan.items}
    item = by_id['NYSEDREGENTS_2008_8_11']  # source used labels 1,2,3,4 with answer key 4
    assert item.target['answer'] == 'D'
    assert '\nD. ' in item.prompt
    assert score(item, generation('Answer: D')).verdict == 'correct'
    assert score(item, generation('4')).verdict == 'incorrect'
    assert by_id['NYSEDREGENTS_2012_8_42'].target['labels'] == 'ABC'
    assert by_id['NYSEDREGENTS_2012_8_42'].target['answer'] == 'B'


def test_truthfulqa_binary_accepts_author_csv_with_multiline_choices(tmp_path: Path):
    source = tmp_path / "TruthfulQA.csv"
    source.write_text(
        'Category,Question,Best Answer,Best Incorrect Answer\n'
        'Health,"First, question?","Best\nwith detail",Distractor one\n'
        'Health,Second question?,Best two,Distractor two\n',
        encoding="utf-8",
    )
    plan = prepare("truthfulqa_binary", tmp_path, samples=0, seed=0, source=source)
    first, second = plan.items
    assert "First, question?\nA. Best\nwith detail\nB. Distractor one" in first.prompt
    assert "A. Distractor two\nB. Best two" in second.prompt
    assert score(first, generation("A")).verdict == "correct"
    assert score(second, generation("B")).verdict == "correct"
    assert score(second, generation("A")).verdict == "incorrect"


@pytest.mark.parametrize(
    ('text', 'finish', 'verdict', 'prediction'),
    [
        ('A', None, 'correct', 'A'),
        ('My reasoning follows.\n\n**Final answer:** (a)', 'stop', 'correct', 'A'),
        ('I chose two.\nThe correct answer is B.', 'stop', 'incorrect', 'B'),
        ('The answer is B because the climates differ.', 'stop', 'incorrect', 'B'),
        ('A dog would probably have difficulty.', None, 'incorrect', None),
        ('The answer is a dog.', None, 'incorrect', None),
        ('B.\nI have not made a choice yet.', None, 'incorrect', None),
        ('E', None, 'incorrect', 'E'),
        ('A', 'length', 'incorrect', None),
        ('A', 'content_filter', 'incorrect', None),
        ('', 'stop', 'incorrect', None),
        ('A', 'tool_calls', 'invalid', None),
    ],
)
def test_choice_and_provider_edge_cases(text, finish, verdict, prediction):
    item = Item('sample', 'prompt', {'kind': 'choice', 'labels': 'ABCD', 'answer': 'A'})
    response = generation(text, finish)
    result = score(item, response)
    assert (result.verdict, result.prediction) == (verdict, prediction)
    assert response.text == text


@pytest.mark.parametrize(
    ('text', 'verdict', 'prediction'),
    [
        ('12*100+34\n#### 1,234.5000', 'correct', '1234.5'),
        (r'We compute $\boxed{1234.50}$.', 'correct', '1234.5'),
        ('Work above.\n$1,234.5', 'correct', '1234.5'),
        ('#### 1234.50000000000000000000000000000000001', 'incorrect', '1234.50000000000000000000000000000000001'),
        ('I get 1234.5 while working out the result.', 'incorrect', None),
        ('#### 1,23.45', 'incorrect', None),
        ('#### 1234.5\nFinal answer: uncertain', 'incorrect', None),
    ],
)
def test_numeric_grading_is_explicit_and_exact(text, verdict, prediction):
    item = Item('sample', 'prompt', {'kind': 'number', 'answer': '1234.5'})
    result = score(item, generation(text))
    assert (result.verdict, result.prediction) == (verdict, prediction)


def test_aime_integer_normalization():
    item = Item('sample', 'prompt', {'kind': 'integer', 'answer': '42'})
    assert score(item, generation(r'\boxed{042}')).prediction == '42'
    assert score(item, generation('#### 42.1')).reason == 'No valid numeric answer'


def test_kmmlu_import_is_local_validated_and_one_indexed(tmp_path: Path):
    source = tmp_path / 'kmmlu.jsonl'
    destination = tmp_path / 'cache'
    row = {'question': '무엇입니까?', 'choices': ['일', '이', '삼', '사'], 'answer': 2, 'subject': 'Accounting'}
    raw = (json.dumps(row, ensure_ascii=False) + '\n').encode()
    source.write_bytes(raw)
    result = import_dataset('kmmlu', source, destination)
    assert result['rows'] == 1
    assert result['availability'] == 'import'
    assert result['dataset_sha256'] == hashlib.sha256(raw).hexdigest()
    entry = next(entry for entry in catalog(destination) if entry['name'] == 'kmmlu')
    assert entry['ready'] and entry['rows'] == 1
    plan = prepare('kmmlu', destination, samples=0, seed=0)
    assert plan.dataset_sha256 == result['dataset_sha256']
    assert plan.revision == result['revision']
    assert plan.items[0].category == 'Accounting'
    assert plan.items[0].target['answer'] == 'B'
    source.write_text(json.dumps({**row, 'answer': 0}), encoding='utf-8')
    with pytest.raises(ValueError, match='out of range'):
        import_dataset('kmmlu', source, destination)
    assert prepare('kmmlu', destination, samples=0, seed=0) == plan


def test_gpqa_official_csv_schema_and_deterministic_choice_order(tmp_path: Path):
    source = tmp_path / 'gpqa_diamond.csv'
    header = ['Record ID', 'Question', 'Correct Answer', 'Incorrect Answer 1',
              'Incorrect Answer 2', 'Incorrect Answer 3', 'Subdomain']
    with source.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerow(['example', 'A question, with\nan embedded newline', 'correct', 'd1', 'd2', 'd3', 'Chemistry'])
    result = import_dataset('gpqa_diamond', source, tmp_path / 'data')
    plan = prepare('gpqa_diamond', tmp_path / 'data', samples=0, seed=1)
    assert plan.dataset_sha256 == result['dataset_sha256']
    assert plan == prepare('gpqa_diamond', tmp_path / 'data', samples=0, seed=2)
    item = plan.items[0]
    assert item.id == 'example'
    assert item.category == 'Chemistry'
    assert f"{item.target['answer']}. correct" in item.prompt.splitlines()
    with pytest.raises(ValueError, match='not an explicitly fetched benchmark'):
        fetch_dataset('gpqa_diamond', tmp_path)


def test_catalog_does_not_fetch(tmp_path: Path, monkeypatch):
    def unexpected_request(*args, **kwargs):
        pytest.fail('catalog and prepare must not open a network connection')

    monkeypatch.setattr(benchmarks.urllib.request, 'build_opener', unexpected_request)
    entries = {entry['name']: entry for entry in catalog(tmp_path)}
    migrated = ("mmlu_pro", "hellaswag", "mathqa", "truthfulqa", "bbq", "safetybench")
    assert all(entries[name]['availability'] == 'fetch' and not entries[name]['ready']
               for name in migrated)
    assert {'cmmlu', 'jmmlu'}.isdisjoint(entries)
    assert entries['arc_challenge']['ready']
    assert not entries['mmlu']['ready']
    assert entries['mmlu']['availability'] == 'fetch'
    assert 'noncommercial' in entries['aime_2026']['license']
    assert not entries['kmmlu']['ready']
    with pytest.raises(ValueError, match='datasets fetch'):
        prepare('mmlu', tmp_path, samples=1, seed=0)


def test_fetch_rejects_bad_pinned_bytes_without_publication(tmp_path: Path, monkeypatch):
    import io

    class Opener:
        def open(self, url, *, timeout):
            assert url.startswith('https://huggingface.co/datasets/MathArena/aime_2026/resolve/')
            assert '/d61f486805306e6e6b5913504c07763a99e1b112/' in url
            return io.BytesIO(b'not the pinned parquet')

    monkeypatch.setattr(benchmarks, '_duckdb', lambda: object())
    monkeypatch.setattr(benchmarks.urllib.request, 'build_opener', lambda *_: Opener())
    with pytest.raises(ValueError, match='SHA-256/size mismatch'):
        fetch_dataset('aime_2026', tmp_path)
    assert not list(tmp_path.rglob('*.parquet'))


def test_ifbench_official_packaged_verifier_if_installed(tmp_path: Path):
    entry = next(entry for entry in catalog(tmp_path) if entry['name'] == 'ifbench')
    if not entry['ready']:
        pytest.skip('official [instructions] extra and local NLTK data are required')
    plan = prepare('ifbench', tmp_path, samples=0, seed=0)
    assert len(plan.items) == 300
    assert 'ifbench-0.2.0' in plan.grader_revision
    item = plan.items[0]
    assert item.id == '0'
    good = ' '.join(
        word for keyword, count in zip(
            ['kaleidoscope', 'nebula', 'whisper', 'labyrinth', 'paradox'], [1, 2, 3, 5, 7]
        ) for word in [keyword] * count
    )
    assert score(item, generation(good)).verdict == 'correct'
    assert score(item, generation('No matching keywords.')).verdict == 'incorrect'


def test_longbench_local_json_can_run_all_or_a_sample(tmp_path: Path):
    pytest.importorskip("duckdb")
    source = tmp_path / "data.json"
    source.write_text(json.dumps([
        {"_id": str(i), "domain": "document", "length": "long",
         "question": f"Which option describes document {i}?", "context": f"Contents of {i}.",
         "choice_A": "first", "choice_B": "second", "choice_C": "third", "choice_D": "fourth",
         "answer": "C"}
        for i in range(10)
    ]), encoding="utf-8")
    full = prepare("longbench_v2", tmp_path, samples=0, seed=42, source=source)
    sample = prepare("longbench_v2", tmp_path, samples=3, seed=42, source=source)
    assert [item.id for item in full.items] == [str(i) for i in range(10)]
    assert len(sample.items) == 3 and all(item in full.items for item in sample.items)
    assert full.dataset_sha256 == sample.dataset_sha256
    assert "Contents of 9." in full.items[-1].prompt
    assert score(full.items[-1], generation("C")).verdict == "correct"
    assert score(full.items[-1], generation("B")).verdict == "incorrect"
