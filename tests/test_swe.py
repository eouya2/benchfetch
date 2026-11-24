import argparse
import json
import tarfile
from types import SimpleNamespace

import pytest

from benchrun import _swe_data as data
from benchrun import swe
from benchrun._swe_agent import sandbox_flags


def _args(*args):
    parser = argparse.ArgumentParser()
    swe.register_swe(parser.add_subparsers())
    return parser.parse_args(['swe', 'run', 'verified', '--base-url', 'http://127.0.0.1:1/v1',
                              '--model', 'qwen2.5:3b', '--job', 'case', '--retries', '0', *args])


def test_catalog_is_offline_and_subsets_share_pin(tmp_path):
    rows = {r['name']: r for r in swe.swe_catalog(tmp_path)}
    assert {k: r['rows'] for k, r in rows.items()} == {
        'swe:verified': 500, 'swe:pro-v2': 642, 'swe:pro-v2-hard': 51, 'swe:deepswe-1.1': 113}
    assert not any(r['ready'] for r in rows.values())
    assert rows['swe:pro-v2-hard']['revision'] == rows['swe:pro-v2']['revision']
    assert not list(tmp_path.iterdir())


def test_extract_rejects_links_even_for_allowed_names(tmp_path):
    archive = tmp_path / 'tasks.tar.gz'
    with tarfile.open(archive, 'w:gz') as tf:
        member = tarfile.TarInfo('repo/tasks/one/tests/test.sh')
        member.type = tarfile.SYMTYPE
        member.linkname = '../../../outside'
        tf.addfile(member)
    with pytest.raises(ValueError, match='Unexpected SWE task'):
        data._extract(archive, tmp_path / 'stage', False)
    assert not (tmp_path / 'outside').exists()


def test_changed_source_never_published(tmp_path, monkeypatch):
    def corrupted(url, path):
        path.write_bytes(b'incorrect archive')
        return '0' * 64

    monkeypatch.setattr(data, '_download', corrupted)
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        data.fetch_swe('swe:pro-v2-hard', tmp_path)
    assert not data.pack_dir(tmp_path, 'pro-v2').exists()


def test_frame_is_offline_no_mounts_ports_or_proxies():
    flags = sandbox_flags(4096, 2)
    assert '--network=none' in flags
    assert '--security-opt=no-new-privileges' in flags
    assert not any(f.startswith(('--mount', '--privileged', '-p=', '-v=', '--publish')) for f in flags)
    for proxy in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY', 'FTP_PROXY'):
        assert f'--env={proxy}=' in flags and f'--env={proxy.lower()}=' in flags


def test_selection_cannot_add_arbitrary_tasks():
    tasks = {k: k for k in ['b', 'c', 'a']}
    assert swe._select(tasks, ['c', 'a'], 1) == ['a']
    with pytest.raises(ValueError, match='Unknown task'):
        swe._select(tasks, ['../other'], None)
    with pytest.raises(ValueError, match='Repeated'):
        swe._select(tasks, ['b', 'b'], None)


def test_local_connection_uses_no_ambient_key(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'not-for-local-model')
    args = SimpleNamespace(base_url='http://127.0.0.1:1234/v1', api_key_env=None)
    assert swe._key_and_endpoint(args) == (args.base_url, 'benchrun-no-key')
    args.base_url, args.api_key_env = 'http://example.com/v1', 'OPENAI_API_KEY'
    with pytest.raises(ValueError, match='HTTPS'):
        swe._key_and_endpoint(args)
    args.base_url = 'https://example.com/v1'
    assert swe._key_and_endpoint(args) == (args.base_url, 'not-for-local-model')


def test_checkpoint_resume_keeps_model_errors_out_of_scores(tmp_path, monkeypatch):
    args = _args()
    tasks = [SimpleNamespace(id='a'), SimpleNamespace(id='b')]
    monkeypatch.setattr(swe, '_deps', lambda pack: None)
    attempts = []

    def trial(task, folder, config, key):
        attempts.append(task.id)
        if task.id == 'b' and attempts.count('b') == 1:
            raise ValueError('no valid verifier result')
        return {'resolved': task.id == 'a'}

    monkeypatch.setattr(swe, '_trial', trial)
    assert swe._run(args, tmp_path, tasks) == 1
    job = tmp_path / 'swe-jobs/case'
    summary = json.loads((job / 'summary.json').read_text())
    assert (summary['graded'], summary['resolved_rate']) == (1, None)
    assert not (job / 'b/score.json').exists()
    assert swe._run(args, tmp_path, tasks) == 0
    assert attempts == ['a', 'b', 'b']
    assert json.loads((job / 'summary.json').read_text())['resolved_rate'] == 0.5
    args.model = 'different-model'
    with pytest.raises(ValueError, match='different plan'):
        swe._run(args, tmp_path, tasks)


def test_checkpoint_does_not_grade_a_modified_patch(tmp_path):
    (tmp_path / 'model.patch').write_bytes(b'different patch')
    (tmp_path / 'inference.json').write_text(json.dumps({'patch_sha256': '0' * 64}))
    with pytest.raises(ValueError, match='inference checkpoint'):
        swe._trial(SimpleNamespace(id='x'), tmp_path, {}, 'no-key')
