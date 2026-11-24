from benchrun.benchmarks import grader_revision
from benchrun.config import RunConfig
from benchrun.domain import BenchmarkPlan, Generation, Item, Score
from benchrun.report import summarize
from benchrun.runs import create_run, open_run


def test_macro_uses_full_hierarchy_and_does_not_weight_large_fields(tmp_path):
    # The same field/subfield names can occur under different disciplines.
    items = [Item(str(i), 'Choose A.', {'kind': 'choice', 'labels': 'AB', 'answer': 'A',
                  'metadata': {'discipline': d, 'field': 'Theory', 'subfield': 'Methods'}})
             for i, d in enumerate(['Science', 'Science', 'Education'])]
    plan = BenchmarkPlan('supergpqa', 'fixture', 'sha', grader_revision('supergpqa'), items)
    run = create_run(tmp_path, RunConfig('http://localhost:8000/v1', 'model'), [plan])
    with open_run(tmp_path, run, writable=True) as store:
        for i, answer in enumerate(['A', 'A', 'B'], start=1):
            gen = Generation(answer, 'stop', {}, 0, 1)
            store.save_generation(i, gen, cache_hit=False)
            store.save_score(i, Score('correct' if answer == 'A' else 'incorrect', 'choice', answer))
        for rescore in (False, True):
            result = summarize(store, rescore=rescore)['benchmarks'][0]
            assert result['accuracy_strict'] == 2 / 3
            assert result['macro_accuracy'] == {k: {'groups': 2, 'accuracy': 0.5}
                                                 for k in ('discipline', 'field', 'subfield')}
