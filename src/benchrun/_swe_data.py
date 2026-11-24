"""Immutable sources for the four SWE selections. Never import code from a task."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import tarfile
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import httpx

PRO = '66f92766bba642462d4bbe5479e83f91f9211862'
DEEP = '0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea'
ARCHIVE_SHA256 = {
    'pro': 'a459a929729c95d15cb7b4c5c599d36ea4e9a067bedc9d018cee6032b577e6cc',
    'deep': '2c3178146ae5d5e4dce988691e90e79c608fcc9d2ea0c9f20ac96e137f73b94b',
}
# SHA-256 over the sorted (relative path, Git blob ID) map of the retained
# files, derived from the publishers' pinned Git trees independently of codeload.
TREE_SHA256 = {
    'pro': '7ae4386082ed2f4fea57b69d9ddf7bf796f07f87d453e4e97979996ee4bbcf73',
    'deep': 'b3fa46e9899307a00458be76b7ee1269e8e289b0dc898392ec42a3eba322c5a9',
}
VERIFIED = '78f471bf655a3137b2e8a75af1501690ec009ec3'
VERIFIED_SHA256 = '030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25'
VERIFIED_URL = (f'https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/resolve/{VERIFIED}'
                '/data/test-00000-of-00001.parquet')
PRO_URL = f'https://codeload.github.com/scaleapi/SWE-bench_Pro-os/tar.gz/{PRO}'
DEEP_URL = f'https://codeload.github.com/datacurve-ai/deep-swe/tar.gz/{DEEP}'
PACKS = {
    'verified': (VERIFIED, 500, VERIFIED_URL, 'MIT harness; upstream repository licenses'),
    'pro-v2': (PRO, 642, PRO_URL, 'MIT harness; upstream repository licenses'),
    'pro-v2-hard': (PRO, 51, PRO_URL, 'MIT harness; upstream repository licenses'),
    'deepswe-1.1': (DEEP, 113, DEEP_URL, 'Apache-2.0; upstream repository licenses'),
}
SIZES = {VERIFIED: (6_304_616, 6_304_616), PRO: (21_807_251, 16_271_243),
         DEEP: (26_845_386, 3_824_406)}
SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,239}')
PRO_FILES = {'tests/config.json', 'tests/parser.py', 'tests/run_script.sh', 'tests/test.sh',
             'tests/test_patch.patch'}
DEEP_FILES = {'tests/config.json', 'tests/grader.py', 'tests/test.patch', 'tests/test.sh'}


@dataclass(frozen=True)
class Task:
    id: str
    image: str
    prompt: str
    seconds: int
    grader_seconds: int
    memory_mb: int
    cpus: float
    directory: Path | None = None
    verified_row: dict | None = None


def _name(name: str) -> str:
    name = name.removeprefix('swe:')
    if name not in PACKS:
        raise ValueError(f'Unknown SWE pack: {name}')
    return name


def pack_dir(home: Path, name: str) -> Path:
    return home / 'datasets' / 'swe' / PACKS[name][0]


def _catalog_row(home: Path, name: str) -> dict:
    revision, rows, url, license = PACKS[name]
    directory = pack_dir(home, name)
    marker = directory / 'source.json'
    size, download = SIZES[revision]
    return dict(name='swe:' + name, availability='fetch', ready=marker.is_file(), rows=rows,
                data_bytes=size, download_bytes=download, revision=revision, source=url,
                license=license, extra='swe')


def swe_catalog(home: Path) -> list[dict]:
    return [_catalog_row(home, name) for name in PACKS]


def _download(url: str, dest: Path) -> str:
    digest = hashlib.sha256()
    total = 0
    with httpx.stream('GET', url, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        with dest.open('xb') as out:
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > 150_000_000:
                    raise ValueError('SWE source exceeds download size limit')
                digest.update(chunk)
                out.write(chunk)
    return digest.hexdigest()


def _extract(source: Path, dest: Path, pro: bool) -> None:
    prefix = ('v2', 'tasks') if pro else ('tasks',)
    allow = (PRO_FILES if pro else DEEP_FILES) | {'task.toml', 'instruction.md'}
    total = 0
    with tarfile.open(source, mode='r|gz') as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts[1:]
            if pro and parts == ('v2', 'hard51_ids.txt'):
                target = dest / 'hard51_ids.txt'
            elif (parts[:len(prefix)] == prefix and len(parts) >= len(prefix) + 2
                  and SAFE_ID.fullmatch(parts[len(prefix)])
                  and '/'.join(parts[len(prefix) + 1:]) in allow):
                target = dest.joinpath('tasks', *parts[len(prefix):])
            else:
                continue
            total += member.size
            if not member.isfile() or member.size > 8_000_000 or total > 100_000_000:
                raise ValueError(f'Unexpected SWE task archive entry: {member.name}')
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as inp, target.open('xb') as out:
                shutil.copyfileobj(inp, out)
    dirs = sorted((dest / 'tasks').iterdir())
    if len(dirs) != (642 if pro else 113) or any(
        not (task / f).is_file() for task in dirs for f in allow
    ):
        raise ValueError('Incomplete SWE task source')
    if pro:
        hard = (dest / 'hard51_ids.txt').read_text().splitlines()
        if len(set(hard)) != 51 or not set(hard).issubset(t.name for t in dirs):
            raise ValueError('Invalid official HARD-51 subset')


def _check_tree(directory: Path, pro: bool) -> None:
    files = [p for p in (directory / 'tasks').rglob('*') if not p.is_dir() or p.is_symlink()]
    if pro:
        files.append(directory / 'hard51_ids.txt')
    blobs = {}
    for path in files:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 8_000_000:
            raise ValueError(f'Unexpected file in SWE source: {path}')
        data = path.read_bytes()
        blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data, usedforsecurity=False)
        blobs[path.relative_to(directory).as_posix()] = blob.hexdigest()
    root = json.dumps(blobs, sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(root).hexdigest() != TREE_SHA256['pro' if pro else 'deep']:
        raise ValueError(f'Pinned SWE task tree checksum mismatch: {directory}')


def fetch_swe(name: str, home: Path) -> dict:
    name = _name(name)
    final = pack_dir(home, name)
    if not (final / 'source.json').is_file():
        final.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=final.parent) as tmp:
            stage = Path(tmp) / 'dataset'
            stage.mkdir()
            verified = name == 'verified'
            artifact = stage / 'test.parquet' if verified else Path(tmp) / 'tasks.tar.gz'
            try:
                digest = _download(PACKS[name][2], artifact)
            except httpx.HTTPError as exc:
                raise ValueError(f'Could not fetch {name}: {exc}') from exc
            pro = name.startswith('pro-')
            expected = VERIFIED_SHA256 if verified else ARCHIVE_SHA256['pro' if pro else 'deep']
            if digest != expected:
                raise ValueError(f'{name} source archive SHA-256 mismatch')
            if not verified:
                _extract(artifact, stage, pro)
                _check_tree(stage, pro)
            size = sum(p.stat().st_size for p in stage.rglob('*') if p.is_file())
            (stage / 'source.json').write_text(json.dumps({'data_bytes': size, 'sha256': digest}))
            try:
                stage.rename(final)
            except OSError:
                if not (final / 'source.json').is_file():
                    raise
    return _catalog_row(home, name)


def _verified_tasks(directory: Path) -> dict[str, Task]:
    path = directory / 'test.parquet'
    if hashlib.sha256(path.read_bytes()).hexdigest() != VERIFIED_SHA256:
        raise ValueError('SWE-bench Verified dataset SHA-256 mismatch')
    try:
        import pyarrow.parquet as parquet
    except ImportError:
        try:
            import duckdb
        except ImportError as exc:
            raise ValueError('Install benchfetch[datasets] or benchfetch[swe] to read Verified') from exc
        with duckdb.connect() as conn:
            result = conn.execute('SELECT * FROM read_parquet(?)', [str(path)])
            fields = [d[0] for d in result.description]
            rows = [dict(zip(fields, row, strict=True)) for row in result.fetchall()]
    else:
        rows = parquet.read_table(path).to_pylist()
    tasks = {r['instance_id']: Task(r['instance_id'], r['image'], r['problem_statement'],
                                    3000, 1800, 8192, 2, verified_row=r) for r in rows}
    if len(tasks) != 500 or not all(SAFE_ID.fullmatch(k) for k in tasks):
        raise ValueError('Invalid Verified task IDs')
    return tasks


def load_tasks(home: Path, name: str) -> dict[str, Task]:
    directory = pack_dir(home, name)
    if not (directory / 'source.json').is_file():
        raise ValueError(f'Fetch this pack first: benchrun swe fetch {name}')
    if name == 'verified':
        return _verified_tasks(directory)
    hard = (set((directory / 'hard51_ids.txt').read_text().splitlines())
            if name == 'pro-v2-hard' else None)
    tasks = {}
    _check_tree(directory, name.startswith('pro-'))
    for d in sorted((directory / 'tasks').iterdir()):
        if hard is not None and d.name not in hard:
            continue
        if not SAFE_ID.fullmatch(d.name):
            raise ValueError('Invalid SWE task ID')
        cfg = tomllib.loads((d / 'task.toml').read_text())
        env = cfg['environment']
        tasks[d.name] = Task(d.name, env['docker_image'], (d / 'instruction.md').read_text(),
                             int(cfg['agent']['timeout_sec']), int(cfg['verifier']['timeout_sec']),
                             int(env['memory_mb']), float(env['cpus']), directory=d)
    if len(tasks) != PACKS[name][1]:
        raise ValueError('Incomplete pinned task set')
    return tasks
