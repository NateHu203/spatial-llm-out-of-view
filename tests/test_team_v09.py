"""Regression tests for review v0.9 (doc/2026_12_07/Review/revision_v0.9.md), one per reproduced failure."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from team_fixtures import REPO, make_bundle, release_fixture, scientific_meta, write_approval
from agent.team import artifacts, submission

ROWS = [dict(evidence='deployable')]


def _cli(*args):
    from tools import team_run
    try:
        return team_run.main(list(args))
    except SystemExit as e:
        return e.code


def _last(capsys):
    return json.loads([x for x in capsys.readouterr().out.strip().splitlines() if x.startswith('{')][-1])


# ------------------------------------------------------------------------------------------------ S1
def test_s1_reviewer_probe_inconsistent_provenance_is_ineligible():
    ctx, mk = release_fixture()
    sci = scientific_meta()
    assert submission.eligibility(mk(), sci, ROWS, ctx)['eligible'] is True
    probes = {                                                   # every manifest re-hashes correctly
        'placeholder descriptor': mk(descriptor_sha256='d' * 64),
        'zero resolved digest': mk(resolved_sha256='0' * 64),
        'zero execution digest': mk(execution_digest='0' * 64),
        'environment mismatch': mk(environment=dict(lock_sha256=artifacts.sha256_bytes(b'torch==1.0\n'),
                                                    mismatches=['torch differs from released lock'])),
        'other lock': mk(environment=dict(lock_sha256='1' * 64, mismatches=[])),
        'empty model map': mk(models={}),
        'unpinned helper': mk(models=dict(mk()['models'], helper=dict(mk()['models']['helper'], revision='0' * 40))),
        'readiness contradicts descriptor': mk(readiness={'deplot': 'production'}),
        'platform not released': mk(platform='linux'),
    }
    for name, M in probes.items():
        r = submission.eligibility(M, sci, ROWS, ctx)
        assert r['eligible'] is False and r['reasons'], name


def test_s1_unknown_or_unavailable_release_is_unverified():
    ctx, mk = release_fixture()
    r = submission.eligibility(mk(), scientific_meta(), ROWS, None)
    assert r['eligible'] is False and any('unverified' in x for x in r['reasons'])
    other, _ = release_fixture(name='team-v2')
    assert submission.eligibility(mk(), scientific_meta(), ROWS, other)['eligible'] is False


def test_s1_verdict_uses_the_runs_release_not_the_working_checkout():
    ctx, mk = release_fixture()
    M, sci = mk(), scientific_meta()
    assert submission.eligibility(M, sci, ROWS, ctx)['eligible'] is True
    later = json.loads((REPO / 'configs/team/protocol_v1.json').read_text())
    later['historical_exclusions'] = {'d3': ['9' * 64]}          # a later protocol with another registry
    ctx2, _ = release_fixture(protocol=later)
    assert submission.eligibility(M, sci, ROWS, ctx2)['eligible'] is False   # judged by a DIFFERENT release's rules...
    assert submission.eligibility(M, sci, ROWS, ctx)['eligible'] is True     # ...while its own release still says yes


@pytest.fixture
def short_tmp():
    """A SHORT temporary folder: Git on Windows can fail with 'Filename too long' under deep pytest paths (v1.0 sec. 2)."""
    import tempfile
    d = tempfile.mkdtemp(prefix='tr')
    yield Path(d)
    shutil.rmtree(d, ignore_errors=True)


@pytest.mark.skipif(shutil.which('git') is None, reason='git not installed')
def test_s1_release_context_from_git_is_stable_when_checkout_advances(short_tmp):
    r = short_tmp / 'r'
    for rel in ('configs/team/d3_chartqa.json', 'configs/team/protocol_v1.json', 'configs/team/runtime_inventory.json'):
        (r / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy(REPO / rel, r / rel)
    (r / 'requirements/locks').mkdir(parents=True); (r / 'requirements/locks/team-windows.txt').write_bytes(b'torch==1.0\n')
    env = dict(os.environ, GIT_AUTHOR_NAME='t', GIT_AUTHOR_EMAIL='t@x', GIT_COMMITTER_NAME='t', GIT_COMMITTER_EMAIL='t@x')
    g = lambda *a: subprocess.run(['git', '-C', str(r), *a], capture_output=True, text=True, env=env, check=True).stdout.strip()  # noqa: E731
    g('init', '-q'); g('config', 'core.autocrlf', 'false'); g('config', 'core.longpaths', 'true'); g('add', '-A'); g('commit', '-q', '-m', 'exec')
    exe = g('rev-parse', 'HEAD')
    ready = {'deplot': {'note_forced_tool': 'production', 'note_selective': 'candidate'}}
    (r / 'docs/team/releases').mkdir(parents=True)
    (r / 'docs/team/releases/team-v1.json').write_text(json.dumps(dict(executable_commit=exe, execution_digest={'windows': 'x' * 64},
                                                                       readiness={'d3': ready})))
    g('add', '-A'); g('commit', '-q', '-m', 'descriptor'); g('tag', 'team-v1-descriptor')
    ctx = submission.load_release_context(str(r), 'team-v1')
    _, mk = release_fixture()
    M = mk(descriptor_sha256=ctx.descriptor_sha256)
    sci = scientific_meta()
    assert submission.eligibility(M, sci, ROWS, ctx)['eligible'] is True
    p = json.loads((r / 'configs/team/protocol_v1.json').read_text())     # the working checkout advances
    p['historical_exclusions'] = {'d3': ['9' * 64]}
    (r / 'configs/team/protocol_v1.json').write_text(json.dumps(p)); g('commit', '-qam', 'later protocol')
    ctx_again = submission.load_release_context(str(r), 'team-v1')
    assert submission.eligibility(M, sci, ROWS, ctx_again)['eligible'] is True
    from agent.team.artifacts import ReleaseError
    with pytest.raises(ReleaseError):
        submission.load_release_context(str(r), 'team-v9')                 # unknown descriptor


# ------------------------------------------------------------------------------------------------ S2
def _incomplete_attempt(tmp_path, capsys):
    b = make_bundle(tmp_path / 'b', n_groups=4)
    base = ['--config', 'configs/team/d3_chartqa.json', '--bundle', b, '--member', 'elaine', '--work', str(tmp_path / 'w'),
            '--hb-interval', '0.5', '--candidate', '--fake', '--backend', 'vlm_readout', '--limit', '4', '--arms', 'no_tool',
            '--fake-params', json.dumps(dict(slow_on='answer', slow_s=0.3))]
    assert _cli('pilot', *base, '--dry-run') == 0
    spec_id = _last(capsys)['spec_id']
    appr = write_approval(tmp_path / 'ap', spec_id, 's2', minutes=1.0 / 60)
    assert _cli('pilot', *base, '--approval', appr) == 3
    out = _last(capsys)
    appr2 = write_approval(tmp_path / 'ap2', spec_id, 's2b', minutes=10)
    return out, appr2


def test_s2_export_refuses_a_live_attempt(tmp_path, capsys):
    out, _ = _incomplete_attempt(tmp_path, capsys)
    run = artifacts.RunDir(out['RUN_PATH'])
    run.lock()                                                   # a run/resume holds the attempt
    try:
        assert _cli('export', '--run', out['RUN_PATH'], '--results', str(tmp_path / 'res')) == 2
        assert 'in use' in _last(capsys)['error']
        assert not any(Path(out['RUN_PATH'], m).exists() for m in ('finalizing.json', 'exported.json'))
    finally:
        run.release_lock()
    assert _cli('export', '--run', out['RUN_PATH'], '--results', str(tmp_path / 'res')) == 0   # after it finishes


def test_s2_export_that_wins_makes_a_waiting_resume_refuse(tmp_path, capsys, monkeypatch):
    out, appr2 = _incomplete_attempt(tmp_path, capsys)
    status = Path(out['RUN_PATH'], 'status.json').read_bytes()
    ledger = Path(out['RUN_PATH'], 'ledger.json').read_bytes()
    real_check = artifacts.RunDir.check_resume

    def export_in_between(self, spec):                           # export runs after resume's precheck, before its lock
        real_check(self, spec)
        assert _cli('export', '--run', out['RUN_PATH'], '--results', str(tmp_path / 'res')) == 0
    monkeypatch.setattr(artifacts.RunDir, 'check_resume', export_in_between)
    assert _cli('resume', '--run', out['RUN_PATH'], '--approval', appr2) == 2
    assert 'final' in _last(capsys)['error']
    assert Path(out['RUN_PATH'], 'status.json').read_bytes() == status          # no work after finalization
    assert Path(out['RUN_PATH'], 'ledger.json').read_bytes() == ledger
    assert not Path(out['RUN_PATH'], 'lock.json').exists()


def test_s2_crash_between_publication_and_marker_is_recoverable(tmp_path, capsys):
    out, appr2 = _incomplete_attempt(tmp_path, capsys)
    res = str(tmp_path / 'res')
    assert _cli('export', '--run', out['RUN_PATH'], '--results', res) == 0
    first = _last(capsys)
    os.remove(os.path.join(out['RUN_PATH'], 'exported.json'))  # simulated crash after publication
    assert _cli('resume', '--run', out['RUN_PATH'], '--approval', appr2) == 2   # finalizing.json still blocks resume
    _last(capsys)
    assert _cli('export', '--run', out['RUN_PATH'], '--results', res) == 0
    again = _last(capsys)
    assert again['result'] == 'already exported' and again['predictions_sha256'] == first['predictions_sha256']
    assert Path(out['RUN_PATH'], 'exported.json').exists()
    fin = Path(out['RUN_PATH'], 'finalizing.json')
    fin.write_text(json.dumps(dict(json.loads(fin.read_text()), predictions_sha256='0' * 64)))
    assert _cli('export', '--run', out['RUN_PATH'], '--results', res) == 2       # a different snapshot is refused


# ------------------------------------------------------------------------------------------------ S5
def test_s5_missing_or_empty_results_root_is_never_authoritative(tmp_path):
    from tools import team_merge
    missing = str(tmp_path / 'typo')
    probs, runs = team_merge.validate(missing)
    assert probs and not runs
    with pytest.raises(SystemExit):
        team_merge.summarize(missing, str(tmp_path / 'c1'))
    empty = tmp_path / 'empty'; empty.mkdir()
    with pytest.raises(SystemExit):
        team_merge.summarize(str(empty), str(tmp_path / 'c2'))
    s = team_merge.summarize(str(empty), str(tmp_path / 'c3'), partial=True)
    assert s['kind'] == 'partial' and s['included'] == [] and any('no submissions' in p for p in s['problems'])
    assert team_merge.main(['validate', '--root', missing]) == 1
