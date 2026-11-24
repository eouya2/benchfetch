"""Replay exactly the saved diff in a fresh, offline copy of the inference image."""
from __future__ import annotations

import json
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path

from ._swe_agent import check_memory, repository, sandbox_flags
from ._swe_data import Task


def resolve_image(task: Task, pack: str) -> str:
    prefix = ('swebench/sweb.eval.x86_64.' if pack == 'verified' else
              'public.ecr.aws/' if pack == 'deepswe-1.1' else 'ghcr.io/scaleapi/swe-bench_pro-v2:')
    if not task.image.startswith(prefix) or not re.fullmatch(r'[a-zA-Z0-9/_.:-]+', task.image):
        raise ValueError(f'Unexpected image name in task {task.id}: {task.image}')
    inspect = ['docker', 'image', 'inspect', '--format', '{{.Os}}/{{.Architecture}} {{.Id}}', task.image]
    result = subprocess.run(inspect, capture_output=True, text=True, timeout=30)
    if result.returncode or not result.stdout.startswith('linux/amd64 '):
        subprocess.run(['docker', 'pull', '--platform=linux/amd64', task.image], check=True)
        output = subprocess.check_output(inspect, text=True, timeout=30)
    else:
        output = result.stdout
    match = re.fullmatch(r'linux/amd64 (sha256:[0-9a-f]{64})', output.strip())
    if not match:
        raise ValueError(f'Expected a linux/amd64 image, got {output.strip()}')
    return match[1]


@contextmanager
def _sandbox(task, image):
    cid = subprocess.check_output(['docker', 'run', '-d', *sandbox_flags(task.memory_mb, task.cpus),
                                   image, 'sleep', f'{task.grader_seconds + 300}s'],
                                  text=True, timeout=60).strip()
    if not re.fullmatch('[0-9a-f]{64}', cid):
        raise ValueError('Docker returned an invalid container ID')
    try:
        yield cid
    finally:
        subprocess.run(['docker', 'rm', '-f', cid], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=45)


def _inside(cid, *args, **kwargs):
    return subprocess.run(['docker', 'exec', cid, *args], check=kwargs.pop('check', True),
                          timeout=kwargs.pop('timeout', 60), **kwargs)


def _get(cid, path, dest):
    # Never unpack an archive supplied by an untrusted container on the host.
    with dest.open('wb') as out:
        _inside(cid, 'cat', path, stdout=out)


def _copy(path, cid, target):
    subprocess.run(['docker', 'cp', str(path), f'{cid}:{target}'], check=True, timeout=60)


def _apply(cid, repo, patch):
    if not patch.stat().st_size:
        return True
    _copy(patch, cid, '/tmp/benchrun.patch')
    # Direct checkout from the same image, so the captured binary git diff should
    # apply exactly. Never apply (or even parse as a shell command) on the host.
    applied = _inside(cid, 'git', '-C', repo, 'apply', '--binary', '/tmp/benchrun.patch', check=False)
    if applied.returncode not in {0, 1, 128}:
        raise ValueError(f'Docker/git patch application exited {applied.returncode}')
    return applied.returncode == 0


def grade(task: Task, pack: str, image: str, trial: Path) -> dict:
    patch = trial / 'model.patch'
    with _sandbox(task, image) as cid:
        repo = repository(cid)
        if pack != 'deepswe-1.1' and not _apply(cid, repo, patch):
            check_memory(cid)
            return {'resolved': False, 'reason': 'model patch did not apply'}
        if pack == 'verified':
            from swebench.harness.grading import get_eval_report
            from swebench.harness.utils import make_test_spec

            spec = make_test_spec(task.verified_row)
            script = trial / 'eval.sh'
            script.write_text(spec.eval_script)
            _copy(script, cid, '/eval.sh')
            log = trial / 'test-output.log'
            with log.open('wb') as out:
                _inside(cid, '/bin/bash', '/eval.sh', stdout=out, stderr=subprocess.STDOUT,
                        check=False, timeout=task.grader_seconds)
            check_memory(cid)
            pred = {'instance_id': task.id, 'model_patch': patch.read_text()}
            report = get_eval_report(spec, pred, str(log), include_tests_status=True)[task.id]
            if report.get('infra_failure') or not report.get('patch_successfully_applied'):
                raise ValueError(f'No valid SWE-bench test result; inspect {log}')
            return report

        _inside(cid, 'mkdir', '-p', '/tests', '/logs/verifier', '/logs/artifacts')
        _copy(str(task.directory / 'tests') + '/.', cid, '/tests')
        if pack == 'deepswe-1.1':
            _copy(patch, cid, '/logs/artifacts/model.patch')
        log = trial / 'test-output.log'
        with log.open('wb') as out:
            result = _inside(cid, '/bin/bash', '/tests/test.sh', stdout=out, stderr=subprocess.STDOUT,
                             check=False, timeout=task.grader_seconds)
        check_memory(cid)
        if pack == 'deepswe-1.1':
            if result.returncode:
                raise ValueError(f'DeepSWE verifier failed to run; inspect {log}')
            path = trial / 'reward.json'
            _get(cid, '/logs/verifier/reward.json', path)
            detail = json.loads(path.read_text())
            if detail['reward'] not in {0, 1} or not detail.get('f2p_total'):
                raise ValueError(f'Invalid DeepSWE verifier result: {path}')
            if not detail.get('apply_failed'):
                ctrf = trial / 'ctrf.json'
                _get(cid, '/logs/verifier/ctrf.json', ctrf)
                tests = json.loads(ctrf.read_text())['results']['tests']
                missing = 'missing from report (test did not run or produced no result)'
                if not tests or all(t.get('message') == missing for t in tests):
                    raise ValueError(f'No DeepSWE tests ran; inspect {ctrf}')
            return {'resolved': bool(detail['reward']), 'reward': detail}
        path = trial / 'reward.txt'
        _get(cid, '/logs/verifier/reward.txt', path)
        score = path.read_text().strip()
        report = trial / 'output.json'
        _get(cid, '/tmp/output.json', report)
        if not json.loads(report.read_text()).get('tests'):
            raise ValueError(f'No parsed Pro V2 test results; inspect {log}')
        if (result.returncode, score) not in {(0, '1'), (1, '0')}:
            raise ValueError(f'Pro V2 verifier failed to produce a consistent result; inspect {log}')
        marker = b'RESULT: PASSED' if score == '1' else b'RESULT: FAILED'
        with log.open('rb') as output:
            if not any(line.strip() == marker for line in output):
                raise ValueError(f'Pro V2 did not finish comparing required tests; inspect {log}')
        if score == '0':
            stderr = trial / 'run-script-stderr.txt'
            _get(cid, '/logs/verifier/run-script-stderr.txt', stderr)
            offline = re.compile(rb'could not resolve host|temporary failure in name resolution|'
                                 rb'network is unreachable|dial (?:udp|tcp).*no such host', re.I)
            with stderr.open('rb') as output:
                if any(offline.search(line) for line in output):
                    raise ValueError(f'The Pro V2 verifier needed a network dependency; inspect {stderr}')
        return {'resolved': score == '1', 'reward': int(score)}
