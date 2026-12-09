"""Executor, killable worker, runner (resume, budgets, applicable arms; v0.6 C2/C3), CLI and merger, on fake models."""
import json
import os
import shutil
import time
from pathlib import Path

import pytest

from team_fixtures import REPO, make_bundle, write_approval
from agent.team import artifacts, runner, worker
from agent.team.data import load_bundle
from agent.team.executor import call_tool_once, parse_action
from agent.team.fake_model import FakeHost

CFG3 = json.loads((REPO / 'configs/team/d3_chartqa.json').read_text())
CFG1 = json.loads((REPO / 'configs/team/d1_video.json').read_text())
PROTO = json.loads((REPO / 'configs/team/protocol_v1.json').read_text())


# ------------------------------------------------------------------------------------------------ executor
def test_parse_action():
    assert parse_action('{"action": "skip"}', 'chart_table') == (dict(action='skip', arguments={}), '')
    assert parse_action('sure: {"action": "chart_table", "arguments": {}} done', 'chart_table')[0]['action'] == 'chart_table'
    for bad in ('{"action": "chart_table", "argum', 'no json', '{"action": "rm -rf"}', '[1, 2]',
                '{"action": "chart_table", "arguments": [1]}', None):
        assert parse_action(bad, 'chart_table')[0] is None


def test_tool_exception_becomes_failed_observation(tmp_path):
    b = make_bundle(tmp_path / 'b')
    it = load_bundle(b).items['dev'][0]
    from agent.team.schema import project
    obs = call_tool_once('chart_table', 'deplot', {}, project(it, b), FakeHost(dict(crash_on='deplot_table')), {}, it.item_id)
    assert obs.status == 'failed' and 'fake crash' in obs.reason


# ------------------------------------------------------------------------------------------------ worker
def test_worker_roundtrip_error_and_kill():
    w = worker.WorkerClient(dict(kind='fake', params=dict(hang_on='generate', hang_s=60)), hb_interval=0.5, hb_timeout=30)
    try:
        assert w.call('ping', deadline_s=30)['pid'] != os.getpid()
        with pytest.raises(RuntimeError, match='unknown op'):
            w.call('nope', deadline_s=30)                              # an error does not kill the worker
        t0 = time.time()
        with pytest.raises(worker.WorkerAborted, match='limit'):
            w.call('generate', deadline_s=2, role='helper', images=[], prompt='x', max_new=4)
        assert time.time() - t0 < 30 and not w.proc.is_alive()        # killed, GPU memory would be freed
        with pytest.raises(worker.WorkerAborted):
            w.call('ping')
    finally:
        w.close()


# ------------------------------------------------------------------------------------------------ runner
def _runner(tmp_path, cfg, items, arms, host=None, minutes=1000, backend='vlm_readout', b=None, run_id='r1'):
    spec = dict(x=run_id)
    run = artifacts.RunDir.create(str(tmp_path / 'runs'), run_id, dict(spec=spec, spec_id=artifacts.spec_digest(spec)))
    ledger = dict(gpu_seconds=0.0, max_gpu_minutes=minutes, approvals=['t'])
    return runner.Runner(run, run_id, items, arms, cfg, PROTO, worker.InlineHost(host or FakeHost()), ledger, backend, b,
                         runner.donor_map(items), str(tmp_path / 'scratch'), 'development'), run


def test_resolve_arms_per_domain():
    arms, unav = runner.resolve_arms(CFG3, 'all', 'vlm_readout', {'vlm_readout': 'candidate'})
    assert arms == ['3b_direct', '7b_direct', 'note_skip', 'note_shuffled', 'note_forced_tool', 'note_selective']
    arms, unav = runner.resolve_arms(CFG3, 'all', 'deplot', {})
    assert 'note_forced_tool' in unav and arms == ['3b_direct', '7b_direct', 'note_skip', 'note_shuffled']
    with pytest.raises(ValueError):
        runner.resolve_arms(CFG3, ['d1_7b_facts_then_7b_answer'], 'deplot', {})   # not applicable to D3
    arms, unav = runner.resolve_arms(CFG1, 'all', 'fixture', {})                 # D1 runs without a timeline backend
    assert 'd1_7b_facts_then_7b_answer' in arms and set(unav) == {'note_forced_tool', 'note_selective'}


def test_runner_complete_resume_and_donors(tmp_path):
    b = make_bundle(tmp_path / 'b')
    items = load_bundle(b).items['dev']
    arms = ['3b_direct', '7b_direct', 'note_skip', 'note_shuffled', 'note_forced_tool', 'note_selective']
    R, run = _runner(tmp_path, CFG3, items, arms, b=b)
    assert R.execute() == 'complete'
    rows = R.build_rows()
    assert len(rows) == len(items) * len(arms) and all(r['status'] == 'ok' for r in rows)
    forced = [r for r in rows if r['arm'] == 'note_forced_tool']
    assert all(r['tool_used'] and r['tool_status'] == 'ok' for r in forced)
    n_stage = len(os.listdir(os.path.join(run.path, 'stage')))
    host = FakeHost(); R2 = runner.Runner(run, 'r1', items, arms, CFG3, PROTO, worker.InlineHost(host), R.ledger, 'vlm_readout', b,
                                          R.donors, str(tmp_path / 'scratch'), 'development')
    assert R2.execute() == 'complete' and host.calls == []                    # resume: nothing recomputed
    assert len(os.listdir(os.path.join(run.path, 'stage'))) == n_stage
    groups = {it.item_id: it.group_id for it in items}
    assert all(groups[d] != groups[i] for i, d in R.donors.items())


def test_runner_residency_order(tmp_path):
    b = make_bundle(tmp_path / 'b')
    items = load_bundle(b).items['dev']
    host = FakeHost()
    R, _ = _runner(tmp_path, CFG3, items, ['3b_direct', 'note_skip', 'note_forced_tool'], host=host, b=b)
    R.execute()
    switches = [c for c in host.calls if c in ('generate', 'answer')]
    first_answer = switches.index('answer')
    assert all(c == 'answer' for c in switches[first_answer:])                # all 3B work after all 7B notes
    assert host.resident == 'student'


def test_failed_ops_stay_in_denominator_and_budget_stops(tmp_path):
    b = make_bundle(tmp_path / 'b')
    items = load_bundle(b).items['dev']
    R, _ = _runner(tmp_path / 'a', CFG3, items, ['note_skip'], host=FakeHost(dict(crash_on='generate')), b=b)
    assert R.execute() == 'complete'
    assert all(r['status'] == 'failed' and r['pred'] is None for r in R.build_rows())
    R, _ = _runner(tmp_path / 'c', CFG3, items, ['3b_direct', 'note_skip'], minutes=1e-9, b=b)
    with pytest.raises(runner.Stop, match='budget'):
        R.execute()
    assert all(r['status'] == 'aborted' for r in R.build_rows())


# ------------------------------------------------------------------------------------------------ CLI end to end
def _cli(*args):
    from tools import team_run
    try:
        return team_run.main(list(args))
    except SystemExit as e:
        return e.code


def _last_json(capsys):
    lines = [x for x in capsys.readouterr().out.strip().splitlines() if x.startswith('{')]
    return json.loads(lines[-1])


@pytest.fixture
def bundle(tmp_path):
    return make_bundle(tmp_path / 'd3bundle', n_groups=6, q_per_group=2)


def test_cli_checks_before_any_worker(tmp_path, bundle, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError('worker started')
    monkeypatch.setattr(worker, 'WorkerClient', boom)
    # the model-file preflight reads the local Hugging Face cache; CI has no weights, and this test is about the checks
    # that come before any worker, so the preflight answers with fixed identities here
    from tools import team_run
    monkeypatch.setattr(team_run, 'preflight_models', lambda a, cfg, arms: {'helper': dict(role='helper', files={'x': '0' * 64})})
    base = ['--config', 'configs/team/d3_chartqa.json', '--bundle', bundle, '--member', 'elaine', '--work', str(tmp_path / 'w')]
    assert _cli('smoke', *base, '--candidate', '--n', '0') == 2
    assert _cli('smoke', *base, '--candidate', '--n', '11') == 2
    assert _cli('pilot', *base, '--candidate', '--limit', '51') == 2
    assert _cli('run', *base, '--candidate', '--limit', '5') == 2
    assert _cli('pilot', *base, '--candidate', '--limit', '4') == 2                       # no approval record
    assert _cli('pilot', *base, '--limit', '4') == 2                                       # neither --release nor --candidate
    assert _cli('pilot', *base[:-4], '--work', str(tmp_path / 'w'), '--candidate', '--limit', '4', '--member', 'nate') == 2   # nate does not submit d3
    assert _cli('collect', *base) == 2                                                     # R1 unavailable
    assert _cli('pilot', *base, '--candidate', '--limit', '4', '--dry-run') == 0
    assert _last_json(capsys)['runtime'] == 'unknown until pilot'
    capsys.readouterr()
    spec_wrong = write_approval(tmp_path / 'approvals', 'not-this-job')
    assert _cli('pilot', *base, '--candidate', '--limit', '4', '--approval', spec_wrong) == 2


def test_cli_end_to_end_repeat_resume_export_merge(tmp_path, bundle, capsys):
    res = tmp_path / 'results'
    base = ['--config', 'configs/team/d3_chartqa.json', '--bundle', bundle, '--member', 'elaine', '--work', str(tmp_path / 'w'),
            '--fake', '--backend', 'vlm_readout', '--hb-interval', '0.5']
    assert _cli('pilot', *base, '--limit', '8') == 0
    out1 = _last_json(capsys)
    assert _cli('pilot', *base, '--limit', '8') == 0
    out2 = _last_json(capsys)
    assert out1['run_id'] != out2['run_id'] and out1['status'] == 'complete'            # run twice = two attempts (C2)
    assert _cli('resume', '--run', out1['RUN_PATH'], '--work', str(tmp_path / 'w')) == 2    # complete: nothing to resume (v0.8 N4)
    assert 'already complete' in _last_json(capsys)['error']
    assert _cli('export', '--run', out1['RUN_PATH'], '--results', str(res)) == 0
    sub = _last_json(capsys)['SUBMISSION']
    assert _cli('export', '--run', out1['RUN_PATH'], '--results', str(res)) == 0
    assert _last_json(capsys)['result'] == 'already exported'
    assert _cli('validate-submission', '--path', sub) == 0
    m = json.load(open(os.path.join(sub, 'metrics.json')))
    assert set(m['accuracy']) == {'3b_direct', '7b_direct', 'note_skip', 'note_shuffled', 'note_forced_tool', 'note_selective'}
    rows = [json.loads(x) for x in open(os.path.join(sub, 'per_item_metrics.jsonl'))]
    assert rows and all('pred' not in r and 'note' not in r for r in rows)                # redacted export
    from tools import team_merge
    probs, runs = team_merge.validate(str(res))
    assert probs == [] and len(runs) == 1
    # merger rejections: wrong owner folder, tampered file, missing arm rows
    bad = res / 'nate' / 'd3' / out1['run_id']; shutil.copytree(sub, bad)
    probs, _ = team_merge.validate(str(res))
    assert any('disagrees' in p for p in probs) and any('duplicate row' in p for p in probs)
    shutil.rmtree(res / 'nate')
    Path(sub, 'methods.md').write_text('edited')
    assert any('hash mismatch' in p for p in team_merge.validate(str(res))[0])


def test_cli_resume_refuses_changed_inputs(tmp_path, bundle, capsys):
    base = ['--config', 'configs/team/d3_chartqa.json', '--bundle', bundle, '--member', 'elaine', '--work', str(tmp_path / 'w'),
            '--fake', '--backend', 'vlm_readout', '--hb-interval', '0.5', '--arms', 'no_tool']
    assert _cli('smoke', *base, '--n', '3') == 0
    out = _last_json(capsys)
    M = json.load(open(os.path.join(out['RUN_PATH'], 'manifest.json')))
    assert M['spec']['arms'] == ['3b_direct', '7b_direct', 'note_skip', 'note_shuffled']   # subset snapshot (C3)
    shutil.copytree(bundle, str(tmp_path / 'b2'))
    Path(tmp_path / 'b2' / 'media' / 'dev-g0.png').write_bytes(b'changed')
    man = Path(out['RUN_PATH'], 'manifest.json'); mm = json.loads(man.read_text()); mm['bundle_root'] = str(tmp_path / 'b2')
    man.write_text(json.dumps(mm))
    assert _cli('resume', '--run', out['RUN_PATH']) == 2                                   # bundle no longer verifies
