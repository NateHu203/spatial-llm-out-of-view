"""Execution identity (review v0.6 C1), release resolution, run directories, locks and immutable export."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from team_fixtures import REPO
from agent.team import artifacts as A

INV = json.loads((REPO / A.INVENTORY).read_text(encoding='utf-8'))


def _copy_repo(dst):
    for rel in INV['include'] + ['configs/team/owners.json']:
        src = REPO / rel
        if src.is_dir():
            shutil.copytree(src, dst / rel, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        elif src.exists():
            (dst / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy(src, dst / rel)
    return dst


def test_inventory_covers_every_team_file_and_lazy_tools():
    files, missing = A.inventory_files(str(REPO), 'windows')
    for f in ('agent/team/tools/chart_table.py', 'agent/team/tools/crop.py', 'agent/team/tools/timeline.py',
              'agent/team/tools/spatial.py', 'agent/team/runner.py', 'tools/team_run.py', 'configs/team/protocol_v1.json'):
        assert f in files, f
    assert 'configs/team/owners.json' not in files and 'configs/team/identities.local.json' not in files
    assert not [f for f in files if '__pycache__' in f]
    assert A.unlisted_repo_imports(str(REPO), files) == []           # every repository import is inventoried


def test_digest_changes_with_runtime_inputs_only(tmp_path):
    r = _copy_repo(tmp_path / 'r')
    d0 = A.execution_digest(str(r), 'windows')
    assert d0['missing'] == ['requirements/locks/team-windows.txt']   # the lock is part of identity (missing is visible)
    (r / 'configs/team/identities.local.json').write_text('{"nate": "x"}')
    (r / 'results').mkdir(); (r / 'results' / 'x.json').write_text('{}')
    assert A.execution_digest(str(r), 'windows')['digest'] == d0['digest']        # local identities/results: no change
    (r / 'configs/team/owners.json').write_text((r / 'configs/team/owners.json').read_text() + ' ')
    d1 = A.execution_digest(str(r), 'windows')
    assert d1['digest'] == d0['digest'] and d1['policy_sha256'] != d0['policy_sha256']   # policy hashed separately
    for rel in ('agent/team/tools/chart_table.py', 'configs/team/d3_chartqa.json', 'agent/__init__.py'):
        p = r / rel; old = p.read_bytes(); p.write_bytes(old + b'\n# edit\n')
        assert A.execution_digest(str(r), 'windows')['digest'] != d0['digest'], rel
        p.write_bytes(old)
    (r / 'requirements/locks').mkdir(parents=True); (r / 'requirements/locks/team-windows.txt').write_text('torch==1\n')
    d2 = A.execution_digest(str(r), 'windows')
    assert d2['digest'] != d0['digest'] and not d2['missing']
    p = r / 'agent/team/helper.py'; p.write_bytes(p.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))
    assert A.execution_digest(str(r), 'windows')['digest'] == d2['digest']         # CRLF vs LF checkout: same identity


def test_ast_check_finds_an_uninventoried_import(tmp_path):
    r = _copy_repo(tmp_path / 'r')
    (r / 'agent/cost.py').write_text('x = 1\n')
    p = r / 'agent/team/helper.py'; p.write_text(p.read_text(encoding='utf-8') + '\nfrom agent import cost  # noqa\n', encoding='utf-8')
    files, _ = A.inventory_files(str(r), 'windows')
    assert ('agent/team/helper.py', 'agent/cost.py') in A.unlisted_repo_imports(str(r), files)


@pytest.mark.skipif(shutil.which('git') is None, reason='git not installed')
def test_release_requires_exact_executable_checkout(tmp_path):
    r = _copy_repo(tmp_path / 'r')
    (r / 'requirements/locks').mkdir(parents=True); (r / 'requirements/locks/team-windows.txt').write_text('torch==1\n')
    env = dict(os.environ, GIT_AUTHOR_NAME='t', GIT_AUTHOR_EMAIL='t@x', GIT_COMMITTER_NAME='t', GIT_COMMITTER_EMAIL='t@x')
    g = lambda *a: subprocess.run(['git', '-C', str(r), *a], capture_output=True, text=True, env=env, check=True).stdout.strip()  # noqa: E731
    g('init', '-q'); g('config', 'core.autocrlf', 'false'); g('add', '-A'); g('commit', '-q', '-m', 'exec')
    exe = g('rev-parse', 'HEAD')
    dig = A.execution_digest(str(r), 'windows')['digest']
    (r / 'docs/team/releases').mkdir(parents=True)
    (r / 'docs/team/releases/team-v1.json').write_text(json.dumps(dict(executable_commit=exe, execution_digest={'windows': dig},
                                                                       readiness={'d3': {'vlm_readout': 'production'}})))
    g('add', '-A'); g('commit', '-q', '-m', 'descriptor'); g('tag', 'team-v1-descriptor')
    with pytest.raises(A.ReleaseError, match='not the executable commit'):
        A.resolve_release(str(r), 'team-v1', 'windows')                         # on the descriptor commit
    g('switch', '-q', '--detach', exe)
    desc, dsha, ex = A.resolve_release(str(r), 'team-v1', 'windows')
    assert desc['executable_commit'] == exe and ex['digest'] == dig and len(dsha) == 64
    (r / 'agent/team/tools/crop.py').write_text('# edited\n')
    with pytest.raises(A.ReleaseError):
        A.resolve_release(str(r), 'team-v1', 'windows')                         # edited tool -> refused


def test_rundir_exclusive_lock_resume_and_stale_unlock(tmp_path):
    spec = dict(a=1, b=[1, 2])
    run = A.RunDir.create(str(tmp_path), 'r1', dict(spec=spec, spec_id=A.spec_digest(spec)))
    with pytest.raises(A.RunDirError):
        A.RunDir.create(str(tmp_path), 'r1', {})
    run.check_resume(spec)
    with pytest.raises(A.RunDirError, match=r"\['b'\]"):
        run.check_resume(dict(a=1, b=[1, 3]))
    run.lock()
    with pytest.raises(A.RunDirError):
        run.lock()
    with pytest.raises(A.RunDirError, match='still running'):
        run.unlock_stale()                                                     # our own pid is alive
    run.release_lock()
    p = subprocess.Popen([sys.executable, '-c', 'pass']); p.wait()
    lk = Path(run.path, 'lock.json')
    lk.write_text(json.dumps(dict(pid=p.pid, host=__import__('socket').gethostname(), started='x')))
    assert run.unlock_stale() == 'cleared' and not lk.exists()
    lk.write_text(json.dumps(dict(pid=p.pid, host='another-host', started='x')))
    with pytest.raises(A.RunDirError, match='another host'):
        run.unlock_stale()


def test_atomic_rows_ignore_interrupted_writes(tmp_path):
    run = A.RunDir.create(str(tmp_path), 'r', dict(spec={}, spec_id=A.spec_digest({})))
    run.put('rows', ('r', 'i', 'focused', 'note_skip'), dict(x=1))
    Path(run.path, 'rows', 'half.json.tmp-123').write_text('{"x": 2')      # an interrupted write
    assert [r['x'] for r in run.all('rows')] == [1]
    run.put('rows', ('r', 'i', 'focused', 'note_skip'), dict(x=3))         # same key overwrites, never duplicates
    assert [r['x'] for r in run.all('rows')] == [3]


def test_export_is_all_or_nothing_and_idempotent(tmp_path):
    def build(content):
        def f(d):
            for name in A.EXPORT_FILES:
                if name != 'artifact_manifest.json':
                    Path(d, name).write_text(content)
        return f
    dest = str(tmp_path / 'res' / 'elaine' / 'd3' / 'run1')
    assert A.publish_export(build('a'), dest) == 'exported'
    assert A.publish_export(build('a'), dest) == 'already exported'
    with pytest.raises(A.RunDirError, match='different content'):
        A.publish_export(build('b'), dest)

    def broken(d):
        Path(d, 'README.md').write_text('x')
    with pytest.raises(A.RunDirError, match='incomplete'):
        A.publish_export(broken, str(tmp_path / 'res' / 'elaine' / 'd3' / 'run2'))
    assert not os.path.exists(tmp_path / 'res' / 'elaine' / 'd3' / 'run2')
    assert not [x for x in os.listdir(tmp_path / 'res' / 'elaine' / 'd3') if '.tmp-' in x]
    Path(dest, 'metrics.json').write_text('tampered')
    with pytest.raises(A.RunDirError):
        A.publish_export(build('a'), dest)                                    # a corrupt destination never passes
