"""CLI and checkpoints for model-driven, offline software-maintenance benchmarks."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import ipaddress
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit

from ._swe_data import PACKS, Task, fetch_swe, load_tasks, swe_catalog
from ._swe_grade import grade, resolve_image
from .serving import BACKENDS

__all__ = ['fetch_swe', 'swe_catalog', 'register_swe', 'run_swe']


def _positive(value: str) -> int:
    if int(value) < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return int(value)


def _seconds(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('must be positive and finite')
    return number


def register_swe(subparsers) -> None:
    from .swe_endpoint import run_swe_endpoint

    parser = subparsers.add_parser('swe', help='prepare or run pinned SWE benchmarks in Docker')
    parser.set_defaults(handler=run_swe)
    commands = parser.add_subparsers(dest='swe_command', required=True)
    fetch = commands.add_parser('fetch', aliases=['prepare'], help='download verified task data, not images')
    select = commands.add_parser('select', help='list selected task IDs and prompts without running code')
    run = commands.add_parser('run', help='run mini-SWE-agent and grade in fresh offline containers')
    for sub in (fetch, select, run):
        sub.add_argument('pack', choices=PACKS)
    for sub in (select, run):
        sub.add_argument('--id', action='append', default=[], help='exact task ID (repeatable)')
        sub.add_argument('--limit', type=_positive, help='first N selected IDs, sorted by ID')
    select.add_argument('--prompts', action='store_true', help='include complete task instructions')
    endpoint = run.add_mutually_exclusive_group(required=True)
    endpoint.add_argument('--base-url', help='host-side OpenAI-compatible /v1 endpoint')
    endpoint.add_argument('--model-path', type=Path, help='serve this local model on loopback')
    run.add_argument('--backend', choices=BACKENDS, default='auto')
    run.add_argument('--startup-timeout', type=_seconds, default=300)
    run.add_argument('--model', help='model ID for --base-url')
    run.add_argument('--api-key-env', help='read host model credential from this variable only')
    run.add_argument('--job', help='job name; repeat the identical invocation to resume')
    run.add_argument('--steps', '--step-limit', type=_positive, default=250)
    run.add_argument('--timeout', type=_positive, help='shorter per-task agent time limit, seconds')
    run.add_argument('--actions', choices=('text', 'tools'), default='text')
    run.add_argument('--retries', type=int, default=1, choices=range(0, 6),
                     help='additional infrastructure attempts per task (mini also retries API calls)')
    run.set_defaults(handler=run_swe_endpoint)


def _select(tasks: dict[str, Task], ids: list[str], limit: int | None) -> list[Task]:
    missing = set(ids) - tasks.keys()
    if missing:
        raise ValueError(f'Unknown task IDs: {", ".join(sorted(missing))}')
    if len(set(ids)) != len(ids):
        raise ValueError('Repeated --id')
    return [tasks[k] for k in sorted(ids or tasks)[:limit]]


def _json(path, value):
    tmp = path.with_suffix('.partial.json')
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def _key_and_endpoint(args):
    raw = args.base_url.rstrip('/')
    url = urlsplit(raw)
    if (not url.hostname or url.scheme not in {'https', 'http'} or url.username is not None
            or url.password is not None or url.query or url.fragment):
        raise ValueError('--base-url must be an HTTP(S) endpoint without embedded credentials')
    try:
        loopback = ipaddress.ip_address(url.hostname).is_loopback
    except ValueError:
        loopback = url.hostname.lower() == 'localhost'
    if url.scheme != 'https' and not loopback and args.api_key_env:
        raise ValueError('A credentialed non-loopback endpoint must use HTTPS')
    if args.api_key_env and not os.environ.get(args.api_key_env):
        raise ValueError(f'Credential variable is unset or empty: {args.api_key_env}')
    return raw, os.environ[args.api_key_env] if args.api_key_env else 'benchrun-no-key'


def _deps(pack):
    packages = {'mini-swe-agent': '2.4.6'}
    if pack == 'verified':
        packages['swebench'] = '5.0.2'
    for name, version in packages.items():
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            found = 'not installed'
        if found != version:
            raise ValueError(f'Install benchfetch[swe]: {name}=={version} required ({found})')
    if not shutil.which('docker'):
        raise ValueError('Docker CLI and a running Linux container engine are required')


def _infer(config, trial, key, seconds):
    env = {k: v for k, v in os.environ.items() if k in {
        'PATH', 'HOME', 'LANG', 'TMPDIR', 'SYSTEMROOT', 'DOCKER_CONTEXT', 'DOCKER_CONFIG',
        'DOCKER_HOST', 'DOCKER_TLS_VERIFY', 'DOCKER_CERT_PATH', 'XDG_RUNTIME_DIR', 'SSH_AUTH_SOCK',
        'SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE',
    }}
    # Avoid user-level .env files and tracing callbacks; keep the key out of
    # arguments, the job manifest, trajectories, and all sandbox environments.
    with tempfile.TemporaryDirectory() as settings:
        env.update(OPENAI_API_KEY=key, MSWEA_GLOBAL_CONFIG_DIR=settings, MSWEA_SILENT_STARTUP='1',
                   MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT='3', LITELLM_LOCAL_MODEL_COST_MAP='True')
        cidfile = trial / 'container.id'
        cidfile.unlink(missing_ok=True)
        try:
            with (trial / 'agent.log').open('wb') as log:
                proc = subprocess.run([sys.executable, '-m', 'benchrun._swe_agent'], env=env, cwd=trial,
                                      input=json.dumps(config).encode(), stdout=log, stderr=log,
                                      timeout=seconds + 240)
            if proc.returncode:
                raise ValueError(f'Model worker failed (exit {proc.returncode}); see {trial / "agent.log"}')
        finally:
            if cidfile.exists():
                cid = cidfile.read_text().strip()
                if re.fullmatch('[0-9a-f]{64}', cid):
                    subprocess.run(['docker', 'rm', '-f', cid], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=45)
                cidfile.unlink(missing_ok=True)


def _trial(task, trial, config, key):
    patch = trial / 'model.patch'
    if not patch.exists():
        image = resolve_image(task, config['pack'])
        _infer(config | {'id': task.id, 'image_id': image}, trial, key,
               min(config['timeout'] or task.seconds, task.seconds))
    meta = json.loads((trial / 'inference.json').read_text())
    with patch.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != meta.get('patch_sha256'):
        raise ValueError('Saved patch does not match the inference checkpoint')
    image = meta['image_id']
    if not re.fullmatch('sha256:[0-9a-f]{64}', image):
        raise ValueError('Invalid inference image checkpoint')
    # A resumed grade must not silently switch to a different :latest image.
    if subprocess.run(['docker', 'image', 'inspect', image], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL, timeout=30).returncode:
        if resolve_image(task, config['pack']) != image:
            raise ValueError('The original inference image is unavailable for re-grading')
    result = grade(task, config['pack'], image, trial)
    return result | {'id': task.id, 'image': task.image, 'image_id': image,
                     'patch_sha256': digest,
                     'agent_exit': meta['exit_status']}


def _run(args, home, tasks):
    if not args.model:
        raise ValueError('--model is required with --base-url')
    _deps(args.pack)
    endpoint, key = _key_and_endpoint(args)
    config = dict(pack=args.pack, revision=PACKS[args.pack][0], model=args.model, actions=args.actions,
                  steps=args.steps, timeout=args.timeout, endpoint=endpoint, home=str(home.resolve()))
    identity = {k: v for k, v in config.items() if k not in {'home', 'endpoint'}}
    identity.update(endpoint=getattr(args, 'model_fingerprint', None) or endpoint,
                    ids=[t.id for t in tasks], protocol='offline-mini-2.4.6-v1')
    job = args.job or uuid.uuid4().hex
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,100}', job):
        raise ValueError('Invalid --job name')
    folder = (home / 'swe-jobs' / job).resolve()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    print(f'SWE job: {job} ({folder})', file=sys.stderr, flush=True)
    with (folder / 'job.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f'Job is already running: {job}') from exc
        manifest = folder / 'plan.json'
        if manifest.exists() and json.loads(manifest.read_text()) != identity:
            raise ValueError(f'Job {job} already exists with a different plan')
        _json(manifest, identity)
        scores, errors = [], {}
        for index, task in enumerate(tasks, 1):
            trial = folder / task.id
            trial.mkdir(exist_ok=True)
            checkpoint = trial / 'score.json'
            if not checkpoint.exists():
                for attempt in range(args.retries + 1):
                    try:
                        _json(checkpoint, _trial(task, trial, config, key))
                    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                        errors[task.id] = str(exc)
                        _json(trial / 'error.json', {'error': str(exc), 'attempt': attempt + 1})
                        print(f'{task.id}: {exc}', file=sys.stderr, flush=True)
                    else:
                        errors.pop(task.id, None)
                        (trial / 'error.json').unlink(missing_ok=True)
                        break
            if checkpoint.exists():
                scores.append(json.loads(checkpoint.read_text())['resolved'])
            state = ('error' if task.id in errors else 'resolved' if scores[-1] else 'unresolved')
            print(f'{task.id}: {state} [{index}/{len(tasks)} tasks, {len(scores)} graded, '
                  f'{index / len(tasks):.0%} processed]', file=sys.stderr, flush=True)
        resolved = sum(scores)
        summary = dict(job=job, pack=args.pack, selected=len(tasks), graded=len(scores),
                       resolved=resolved, resolved_rate=resolved / len(tasks) if not errors else None,
                       infrastructure_errors=errors, directory=str(folder))
        _json(folder / 'summary.json', summary)
        print(json.dumps(summary, indent=2))
        return 1 if errors else 0


def run_swe(args, home: Path) -> int:
    if args.swe_command in {'fetch', 'prepare'}:
        print(json.dumps(fetch_swe(args.pack, home), indent=2))
        return 0
    tasks = _select(load_tasks(home, args.pack), args.id, args.limit)
    if args.swe_command == 'select':
        for t in tasks:
            row = {'id': t.id, 'image': t.image, 'time_limit': t.seconds}
            if args.prompts:
                row['prompt'] = t.prompt
            print(json.dumps(row, ensure_ascii=False))
        return 0
    return _run(args, home, tasks)
