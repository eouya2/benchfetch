import json

import pytest

from benchrun import benchmarks
from benchrun.domain import Generation


@pytest.mark.parametrize(('name', 'rows'), [('supergpqa', 26529), ('hmmt_nov_2025', 30),
                                           ('aa_omniscience_public', 300)])
def test_requires_explicit_pinned_fetch(tmp_path, name, rows):
    spec = benchmarks._spec(name)
    assert spec.rows == rows and spec.license and len(spec.revision) == 40
    with pytest.raises(ValueError, match='Fetch'):
        benchmarks.prepare(name, tmp_path, samples=1, seed=0)
    artifact, = spec.artifacts
    destination = tmp_path / name / spec.revision / artifact.filename
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b'x')
    with pytest.raises(ValueError, match='SHA-256/size mismatch'):
        benchmarks.prepare(name, tmp_path, samples=1, seed=0)


def test_supergpqa_preserves_option_order_and_metadata(tmp_path):
    source = tmp_path / 'source.jsonl'
    row = dict(uuid='id', question='Which letter?', options=list('jihgfedcba'), answer='a',
               answer_letter='J', discipline='Letters', field='Alphabet', subfield='Latin',
               difficulty='middle', is_calculation=False)
    source.write_text(json.dumps(row) + '\n')
    plan = benchmarks.prepare('supergpqa', tmp_path, samples=1, seed=0, source=source)
    item, = plan.items
    assert item.id == 'id' and item.category == 'Alphabet' and 'J. a' in item.prompt
    assert item.target['metadata']['is_calculation'] is False
    assert benchmarks.score(item, Generation('J', 'stop', {}, 0, 1)).verdict == 'correct'
    row['answer'] = 'j'
    source.write_text(json.dumps(row))
    with pytest.raises(ValueError, match='disagree'):
        benchmarks.prepare('supergpqa', tmp_path, samples=1, seed=0, source=source)


def test_hmmt_symbolic_reference(tmp_path):
    duckdb = pytest.importorskip('duckdb')
    source = tmp_path / 'source.parquet'
    with duckdb.connect() as db:
        db.sql(r"SELECT 7 AS problem_idx, 'Area?' AS problem, '\frac{3}{2}' AS answer").write_parquet(str(source))
    spec = benchmarks._spec('hmmt_nov_2025')
    item, = benchmarks._fetch_items(spec, {'train.parquet': source}, local=True)
    assert item.id == '7' and item.prompt.startswith('Area?')
    assert item.target == {'kind': 'math500', 'answer': r'\frac{3}{2}'}


def test_omniscience_published_instructions_and_isolated_gold(tmp_path):
    source = tmp_path / 'source.csv'
    source.write_text('domain,subtopic,question_id,question,answer\n'
                      'Science,Physics,42,"First line,\nsecond line?",gold key\n')
    item, = benchmarks.prepare('aa_omniscience_public', tmp_path, samples=1, seed=0, source=source).items
    assert item.id == '42' and item.category == 'Science'
    assert 'Science, and in particular Physics.' in item.prompt and 'better that you say this' in item.prompt
    assert item.prompt.endswith('First line,\nsecond line?') and 'gold key' not in item.prompt
    assert item.target == {'kind': 'omniscience', 'domain': 'Science', 'subtopic': 'Physics',
                           'question': 'First line,\nsecond line?', 'answer': 'gold key'}
    with pytest.raises(ValueError, match='requires a judge'):
        benchmarks.score(item, Generation('', 'length', {}, 0, 1))
