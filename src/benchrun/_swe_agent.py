"""Private host-side mini-SWE-agent worker. Its only inputs are pinned benchmark tasks."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from ._swe_data import load_tasks


def sandbox_flags(memory_mb: int, cpus: float) -> list[str]:
    return ['--rm', '--platform=linux/amd64', '--network=none', '--security-opt=no-new-privileges',
            '--cap-drop=NET_RAW', '--pids-limit=1024', f'--memory={memory_mb}m',
            f'--cpus={cpus}', '--entrypoint=/usr/bin/env',
            # Docker CLI otherwise injects ~/.docker/config.json proxy settings,
            # including proxy credentials, even into otherwise offline containers.
            *(f'--env={name}=' for name in (
                'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY', 'FTP_PROXY',
                'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy', 'ftp_proxy',
            ))]


def repository(container: str) -> str:
    path = subprocess.check_output(['docker', 'exec', container, 'sh', '-c',
        'for d in /app /testbed; do [ ! -e "$d/.git" ] || { echo "$d"; exit 0; }; done; exit 1'],
        text=True, timeout=30).strip()
    if path not in {'/app', '/testbed'}:
        raise ValueError('Task image has no recognized repository')
    return path


def check_memory(cid: str) -> None:
    # PID 1 is a sleeper: inspect.State.OOMKilled alone misses exec children.
    command = ('if [ -r /sys/fs/cgroup/memory.events ]; then cat /sys/fs/cgroup/memory.events; '
               'elif [ -r /sys/fs/cgroup/memory/memory.oom_control ]; then '
               'cat /sys/fs/cgroup/memory/memory.oom_control; fi')
    events = subprocess.check_output(['docker', 'exec', cid, 'sh', '-c', command],
                                     text=True, timeout=30)
    if re.search(r'^oom_kill [1-9]\d*$', events, re.M):
        raise ValueError('Docker killed a task process for lack of memory')


def infer(config: dict, trial: Path) -> None:
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.config import builtin_config_dir, get_config_from_spec
    from minisweagent.environments.docker import DockerEnvironment
    from minisweagent.models import get_model

    task = load_tasks(Path(config['home']), config['pack'])[config['id']]
    cfg = get_config_from_spec(builtin_config_dir / (
        'mini_textbased.yaml' if config['actions'] == 'text' else 'mini.yaml'))
    # Only the host model client gets the key (via its process environment). Never
    # put it in model_kwargs: the upstream trajectory serializer records those.
    cfg['model'].update(model_class='litellm_textbased' if config['actions'] == 'text' else 'litellm',
                        cost_tracking='ignore_errors')
    cfg['model']['model_kwargs'].update(api_base=config['endpoint'], timeout=120)
    model = get_model('openai/' + config['model'], cfg['model'])
    seconds = min(task.seconds, config['timeout'] or task.seconds)
    flags = sandbox_flags(task.memory_mb, task.cpus) + ['--cidfile', str(trial / 'container.id')]
    env = DockerEnvironment(image=config['image_id'], executable='docker', cwd='/',
                            run_args=flags, forward_env=[], env=cfg['environment']['env'],
                            container_timeout=f'{seconds + 240}s', interpreter=['bash', '-c'])
    try:
        repo = repository(env.container_id)
        env.config.cwd = repo
        if config['pack'] == 'verified':
            env.config.env['BASH_ENV'] = '/root/.bashrc'
        head = subprocess.check_output(['docker', 'exec', '-w', repo, env.container_id, 'git',
                                        'rev-parse', 'HEAD'], text=True, timeout=30).strip()
        if not re.fullmatch('[a-f0-9]{40}', head):
            raise ValueError('Expected a SHA-1 checkout in the task image')
        agent = DefaultAgent(model, env, **(cfg['agent'] | {
            'output_path': trial / 'trajectory.json', 'step_limit': config['steps'],
            'wall_time_limit_seconds': seconds,
        }))
        instruction = task.prompt
        if config['pack'] == 'deepswe-1.1':
            instruction += '\n\nThe verifier grades committed changes only. Commit your work before submitting.'
        result = agent.run(instruction)
        # A formatting failure is a real model attempt, unlike a failed API
        # call. Do not checkpoint/grade unexpected upstream exits as zeroes.
        valid_exits = {'Submitted', 'LimitsExceeded', 'TimeExceeded', 'RepeatedFormatError'}
        if result.get('exit_status') not in valid_exits or not agent.n_calls:
            raise ValueError(f'No completed model attempt: {result.get("exit_status")}')
        check_memory(env.container_id)
        # DeepSWE v1.1 intentionally grades only commits, even on a time limit.
        if config['pack'] == 'deepswe-1.1':
            head = json.loads((task.directory / 'tests/config.json').read_text())['base_commit']
            if not re.fullmatch('[a-f0-9]{40}', head):
                raise ValueError('Invalid DeepSWE collection base')
            collect = ['git', 'diff', '--binary', head, 'HEAD']
        else:
            collect = ['sh', '-ec', f'git add -A && git diff --cached --binary {head}']
        tmp = trial / 'patch.partial'
        with tmp.open('wb') as patch:
            subprocess.run(['docker', 'exec', '-w', repo, env.container_id, *collect],
                           stdout=patch, check=True, timeout=120)
        with tmp.open('rb') as patch:
            digest = hashlib.file_digest(patch, 'sha256').hexdigest()
        (trial / 'inference.json').write_text(json.dumps({
            'exit_status': result['exit_status'], 'calls': agent.n_calls, 'base_commit': head,
            'image_id': config['image_id'], 'agent': 'mini-swe-agent==2.4.6',
            'patch_sha256': digest,
        }))
        tmp.replace(trial / 'model.patch')
    finally:
        # Do not depend on the upstream asynchronous __del__ for normal cleanup.
        if env.container_id:
            subprocess.run(['docker', 'rm', '-f', env.container_id], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=45)
            env.container_id = None


if __name__ == '__main__':
    infer(json.load(sys.stdin), Path.cwd())
