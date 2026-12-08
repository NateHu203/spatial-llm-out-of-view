"""Regression tests for review v0.7 (doc/2026_12_07/Review/revision_v0.7.md): one test per reproduced failure."""
import json
import os
import shutil
import threading
from pathlib import Path

import pytest

from team_fixtures import REPO, make_bundle, write_approval
from agent.team import approvals, artifacts, data, runner, submission, worker
from agent.team.data import load_bundle
from agent.team.fake_model import FakeHost

PROTO = json.loads((REPO / 'configs/team/protocol_v1.json').read_text())
CFG3 = json.loads((REPO / 'configs/team/d3_chartqa.json').read_text())
CFG4 = json.loads((REPO / 'configs/team/d4_detail.json').read_text())
CFG1 = json.loads((REPO / 'configs/team/d1_video.json').read_text())


def _cli(*args):
    from tools import team_run
    try:
        return team_run.main(list(args))
    except SystemExit as e:
        return e.code


def _last(capsys):
    return json.loads([x for x in capsys.readouterr().out.strip().splitlines() if x.startswith('{')][-1])


def _base(tmp_path, bundle, *extra):
    return ['--config', 'configs/team/d3_chartqa.json', '--bundle', bundle, '--member', 'elaine', '--work',
            str(tmp_path / 'w'), '--hb-interval', '0.5', *extra]


@pytest.fixture
def bundle(tmp_path):
    return make_bundle(tmp_path / 'd3', n_groups=6, q_per_group=2)


def _export(tmp_path, bundle, capsys, *extra):
    assert _cli('pilot', *_base(tmp_path, bundle, '--fake', '--backend', 'vlm_readout', '--limit', '6', *extra)) == 0
    out = _last(capsys)
    assert _cli('export', '--run', out['RUN_PATH'], '--results', str(tmp_path / 'res')) == 0
    return out, _last(capsys)['SUBMISSION']


def _rewrite(sub, name, fn):
    """Edit one file of a submission and re-hash it, so only the semantic check can catch the edit."""
    p = Path(sub, name)
    if name.endswith('.jsonl'):
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        p.write_text(''.join(json.dumps(r) + '\n' for r in fn(rows)))
    else:
        p.write_text(json.dumps(fn(json.loads(p.read_text()))))
    m = json.loads(Path(sub, 'artifact_manifest.json').read_text())
    m['files'][name] = artifacts.file_digest(str(p))
    Path(sub, 'artifact_manifest.json').write_text(json.dumps(m))


# ------------------------------------------------------------------------------------------------ R01
def test_r01_strict_validation_and_central_rescoring(tmp_path, bundle, capsys):
    out, sub = _export(tmp_path, bundle, capsys)
    owners = json.loads((REPO / 'configs/team/owners.json').read_text())
    assert submission.validate(sub, owners)[0] == []
    M = json.loads(Path(sub, 'run_manifest.json').read_text())
    pred = os.path.join(out['RUN_PATH'], M['predictions_file'])
    P, scores, canon, _ = submission.rescore(sub, pred, bundle)
    assert P == [] and len(scores) == 6 * 6 and len(canon) == 6                  # centrally rescored
    cases = {
        'drop one item from all arms': ('per_item_metrics.jsonl', lambda rows: [r for r in rows if r['item_id'] != rows[0]['item_id']]),
        'empty rows': ('per_item_metrics.jsonl', lambda rows: []),
        'wrong split': ('per_item_metrics.jsonl', lambda rows: [dict(rows[0], split='train')] + rows[1:]),
        'unrequested arm': ('per_item_metrics.jsonl', lambda rows: [dict(rows[0], arm='crop_gold')] + rows[1:]),
        'failed row with a nonzero score': ('per_item_metrics.jsonl', lambda rows: [dict(rows[0], status='failed', score=1)] + rows[1:]),
        'manifest n_items': ('run_manifest.json', lambda m: dict(m, n_items=m['n_items'] + 1)),
    }
    for name, (f, fn) in cases.items():
        s2 = str(tmp_path / 'case' / name.replace(' ', '_') / 'elaine' / 'd3' / out['run_id'])
        shutil.copytree(sub, s2)
        _rewrite(s2, f, fn)
        assert submission.validate(s2, owners)[0], name
    s3 = str(tmp_path / 'c3' / 'elaine' / 'd3' / out['run_id']); shutil.copytree(sub, s3)
    m = json.loads(Path(s3, 'artifact_manifest.json').read_text()); m['files'].pop('methods.md')
    Path(s3, 'artifact_manifest.json').write_text(json.dumps(m))
    assert submission.validate(s3, owners)[0]                                    # incomplete hash map
    s4 = str(tmp_path / 'c4' / 'elaine' / 'd3' / out['run_id']); shutil.copytree(sub, s4)
    _rewrite(s4, 'per_item_metrics.jsonl', lambda rows: [dict(r, score=1) if r['status'] == 'ok' else r for r in rows])
    P = submission.rescore(s4, pred, bundle)[0]
    assert any('central score' in p for p in P)                                  # inflated scores caught by rescoring


def test_r01_changed_labels_after_run_block_export_and_rescore(tmp_path, bundle, capsys):
    assert _cli('pilot', *_base(tmp_path, bundle, '--fake', '--backend', 'vlm_readout', '--limit', '4')) == 0
    run_path = _last(capsys)['RUN_PATH']
    p = Path(bundle, 'labels_dev.jsonl'); p.write_text(p.read_text().replace('"answer": "0"', '"answer": "999"'))
    import hashlib
    ck = Path(bundle, 'checksums.sha256')
    ck.write_text(''.join((f'{hashlib.sha256(p.read_bytes()).hexdigest()}  labels_dev.jsonl\n' if x.endswith('labels_dev.jsonl') else x + '\n')
                          for x in ck.read_text().splitlines()))
    assert _cli('export', '--run', run_path, '--results', str(tmp_path / 'res')) == 2


def test_r01_merge_summaries_require_rescoring(tmp_path, bundle, capsys):
    from tools import team_merge
    out, sub = _export(tmp_path, bundle, capsys)
    res = str(tmp_path / 'res')
    with pytest.raises(SystemExit):
        team_merge.summarize(res, str(tmp_path / 'central'))                         # unverifiable run: refused (v0.8 N5)
    s = team_merge.summarize(res, str(tmp_path / 'central'), partial=True)
    assert s['kind'] == 'partial' and s['runs'] == {} and s['excluded']               # labelled, no numbers
    M = json.loads(Path(sub, 'run_manifest.json').read_text())
    priv = tmp_path / 'private' / out['run_id']; priv.mkdir(parents=True)
    shutil.copy(os.path.join(out['RUN_PATH'], M['predictions_file']), priv / M['predictions_file'])
    bdir = tmp_path / 'bundles'; shutil.copytree(bundle, bdir / data.load_bundle(bundle).meta['bundle_id'])
    s = team_merge.summarize(res, str(tmp_path / 'central'), str(tmp_path / 'private'), str(bdir))
    assert s['kind'] == 'authoritative'
    assert s['runs'][out['run_id']]['centrally_rescored'] and s['runs'][out['run_id']]['eligible_for_claims'] is False
    os.makedirs(os.path.join(res, 'comparisons'))
    json.dump(dict(domain='d3', runs=[out['run_id']], required_arms=['note_skip', 'note_forced_tool', 'crop_gold']),
              open(os.path.join(res, 'comparisons', 'c.json'), 'w'))
    probs, _ = team_merge.validate(res)
    assert any('required_arms' in p for p in probs)
    with pytest.raises(SystemExit):
        team_merge.summarize(res, str(tmp_path / 'central'))                          # refused while invalid


# ------------------------------------------------------------------------------------------------ R02
def test_r02_table_fidelity_uses_attempts_budget_and_dry_run(tmp_path, bundle, capsys, monkeypatch):
    base = _base(tmp_path, bundle, '--fake', '--backend', 'vlm_readout', '--n', '3')
    assert _cli('table-fidelity', *base) == 0
    a1 = _last(capsys)
    assert _cli('table-fidelity', *base) == 0
    a2 = _last(capsys)
    assert a1['run_id'] != a2['run_id'] and a1['RUN_PATH'] != a2['RUN_PATH']          # repeat = new attempt
    fid = json.load(open(os.path.join(a1['RUN_PATH'], 'fidelity.json')))
    assert fid['summary']['charts'] == 3 and len({c['group_id'] for c in fid['charts']}) == 3   # unique charts
    assert os.path.exists(os.path.join(a1['RUN_PATH'], 'ledger.json'))
    slow = json.dumps(dict(slow_on='generate', slow_s=0.4))
    spec_probe = _base(tmp_path, bundle, '--candidate', '--backend', 'vlm_readout', '--n', '3', '--fake', '--fake-params', slow)
    assert _cli('table-fidelity', *spec_probe, '--dry-run') == 0
    spec_id = _last(capsys)['spec_id']
    appr = write_approval(tmp_path / 'approvals', spec_id, 'tf1', minutes=0.5 / 60)
    assert _cli('table-fidelity', *spec_probe, '--approval', appr) == 3                 # budget runs out: non-zero
    out = _last(capsys)
    assert out['status'] == 'incomplete' and ('budget' in out['reason'] or 'limit' in out['reason'])   # hard cap
    led = json.load(open(os.path.join(out['RUN_PATH'], 'ledger.json')))
    assert led['gpu_seconds'] > 0 and 'inflight' not in led

    def boom(*a, **k):
        raise AssertionError('worker started')
    monkeypatch.setattr(worker, 'WorkerClient', boom)
    assert _cli('table-fidelity', *base, '--dry-run') == 0                              # dry run: no worker, no approval


# ------------------------------------------------------------------------------------------------ R03
def _runner(tmp_path, cfg, items, arms, host, minutes=1000, backend='vlm_readout', b=None, run_id='r'):
    spec = dict(x=run_id)
    run = artifacts.RunDir.create(str(tmp_path / 'runs'), run_id, dict(spec=spec, spec_id=artifacts.spec_digest(spec)))
    ledger = dict(gpu_seconds=0.0, max_gpu_minutes=minutes, approvals=['t'])
    R = runner.Runner(run, run_id, items, arms, cfg, PROTO, worker.InlineHost(host), ledger, backend, b,
                      runner.donor_map(items), str(tmp_path / 'scratch'), 'development')
    return R, run


def test_r03_interrupted_call_is_charged_on_resume(tmp_path, bundle):
    items = load_bundle(bundle).items['dev'][:2]
    R, run = _runner(tmp_path, CFG3, items, ['note_skip'], FakeHost(dict(slow_on='generate', slow_s=0.3, interrupt_on='generate')), b=bundle)
    with pytest.raises(KeyboardInterrupt):
        R.execute()
    led = run.ledger()
    assert led['gpu_seconds'] >= 0.3 and 'inflight' not in led                         # interrupt: charged on the way out
    # a HARD kill (no cleanup runs) leaves the in-flight marker; resume charges it conservatively
    approvals.begin_inflight(led, 'generate'); approvals.tick_inflight(led, 7.0); run.save_ledger(led)
    spent = led['gpu_seconds']
    led = approvals.reconcile(run.ledger(), tick_s=5.0)
    assert 'inflight' not in led and abs(led['gpu_seconds'] - (spent + 12.0)) < 1e-6


def test_r03_worker_abort_inside_a_tool_ends_the_attempt_without_fallback(tmp_path, bundle):
    items = load_bundle(bundle).items['dev'][:2]
    w = worker.WorkerClient(dict(kind='fake', params=dict(hang_on='deplot_table', hang_s=60)), hb_interval=0.5, hb_timeout=30)
    spec = dict(x=1)
    run = artifacts.RunDir.create(str(tmp_path / 'runs'), 'r', dict(spec=spec, spec_id=artifacts.spec_digest(spec)))
    ledger = dict(gpu_seconds=0.0, max_gpu_minutes=1000, approvals=['t'])
    R = runner.Runner(run, 'r', items, ['note_forced_tool'], CFG3, PROTO, w, ledger, 'deplot', bundle, {}, str(tmp_path / 's'),
                      'development', per_call_s=2.0)
    try:
        with pytest.raises(runner.Stop, match='aborted'):
            R.execute()
    finally:
        w.close()
    first = items[0].item_id
    assert run.get('stage', (first, 'note_forced_tool', 'T'))['status'] == 'aborted'
    assert run.get('stage', (first, 'note_forced_tool', 'H2')) is None               # no fallback note after the abort
    assert run.ledger()['gpu_seconds'] >= 2.0


def test_r03_second_call_in_a_stage_cannot_reuse_spent_budget(tmp_path):
    b = make_bundle(tmp_path / 'd1', domain='d1', kind='mc')
    items = load_bundle(b).items['dev'][:1]
    host = FakeHost(dict(slow_on='generate', slow_s=0.5))
    R, run = _runner(tmp_path, CFG1, items, ['d1_7b_facts_then_7b_answer'], host, minutes=0.3 / 60, backend='fixture', b=b)
    with pytest.raises(runner.Stop, match='budget'):
        R.execute()                                                                    # facts (0.5 s) exhausts 0.3 s
    assert host.calls.count('answer') == 0                                              # the answer call was refused
    assert R.build_rows()[0]['status'] == 'aborted'
    assert approvals.remaining_seconds(run.ledger()) == 0


def test_r03_one_approval_cannot_be_consumed_by_two_attempts_concurrently(tmp_path):
    rec = approvals.load_record(write_approval(tmp_path / 'ap', 'J', 'once'))
    results = []

    def go(att):
        try:
            approvals.bind(rec, 'J', att, dict(gpu_seconds=0.0, approvals=[])); results.append(att)
        except approvals.ApprovalError:
            results.append('refused')
    ts = [threading.Thread(target=go, args=(f'att{i}',)) for i in range(6)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert sum(r != 'refused' for r in results) == 1


def test_approval_numbers_are_finite_and_whole(tmp_path):
    for k, v in (('max_gpu_minutes', float('nan')), ('max_gpu_minutes', float('inf')), ('max_items', 2.5)):
        p = write_approval(tmp_path / 'ap', 'J', f'x{k}{v}')
        r = json.load(open(p)); r[k] = v; open(p, 'w').write(json.dumps(r))
        with pytest.raises(approvals.ApprovalError):
            approvals.load_record(p)


# ------------------------------------------------------------------------------------------------ R04
def test_r04_only_released_configs_and_resolved_content_is_bound(tmp_path, monkeypatch):
    from tools import team_run
    ext = tmp_path / 'my_cfg.json'; shutil.copy(REPO / 'configs/team/d3_chartqa.json', ext)
    with pytest.raises(SystemExit):
        team_run.load_cfg(str(ext))                                                   # outside the release
    cfg, proto, rel, sha0 = team_run.load_cfg('configs/team/d3_chartqa.json')
    real = team_run.jload

    def changed(p):
        d = real(p)
        if p.replace('\\', '/').endswith('protocol_v1.json'):
            d['prompts']['note_skip'] = d['prompts']['note_skip'] + ' (edited)'
        return d
    monkeypatch.setattr(team_run, 'jload', changed)
    assert team_run.load_cfg('configs/team/d3_chartqa.json')[3] != sha0               # prompt edit -> new job identity


# ------------------------------------------------------------------------------------------------ R05
def test_r05_readiness_is_strict():
    with pytest.raises(ValueError, match='unknown readiness'):
        runner.resolve_arms(CFG3, 'all', 'deplot', {'deplot': 'ready-ish'})
    arms, unav = runner.resolve_arms(CFG3, 'all', 'deplot', {'deplot': 'fixture_only'}, 'candidate')
    assert 'note_forced_tool' in unav                                                  # fixtures never run as candidate
    arms, unav = runner.resolve_arms(CFG3, 'all', 'deplot', {'deplot': 'candidate'}, 'production')
    assert 'note_forced_tool' in unav                                                  # production needs 'production'
    with pytest.raises(ValueError, match='no runnable'):
        runner.resolve_arms(CFG3, 'tool', 'deplot', {'deplot': 'failed'}, 'candidate')    # empty request refused


def test_r05_model_assets_verified_offline(tmp_path):
    from agent.team.models import ModelAssetError, roles_for, verify_role
    d = tmp_path / 'models' / 'deplot'; d.mkdir(parents=True); (d / 'model.safetensors').write_bytes(b'not the weights')
    with pytest.raises(ModelAssetError, match='required files missing'):
        verify_role(PROTO, 'chart_table', str(tmp_path))                              # config/processor absent (v0.8 N2)
    for f in ('config.json', 'preprocessor_config.json', 'tokenizer_config.json'):
        (d / f).write_text('{}')
    with pytest.raises(ModelAssetError, match='sha256'):
        verify_role(PROTO, 'chart_table', str(tmp_path))
    with pytest.raises(ModelAssetError, match='fetch'):
        verify_role(PROTO, 'detector', str(tmp_path))
    p = json.loads(json.dumps(PROTO)); p['models']['helper']['revision'] = '0' * 40
    with pytest.raises(ModelAssetError, match='not in the local cache'):
        verify_role(p, 'helper', str(tmp_path))
    assert roles_for(CFG3, ['3b_direct'], 'deplot') == ['student']
    assert roles_for(CFG3, ['note_forced_tool'], 'deplot') == ['chart_table', 'helper', 'student']
    assert 'detector' in roles_for(json.loads((REPO / 'configs/team/d2_vsr.json').read_text()), ['note_selective'], 'grounding_dino')


def test_r05_environment_attestation(tmp_path, monkeypatch):
    from tools import team_run
    lock = tmp_path / 'lock.txt'; lock.write_text('pytest==0.0.1\nnumpy==' + __import__('numpy').__version__ + '\n')
    env = team_run.environment_attestation(str(lock))                                  # absolute path
    assert env['pinned'] == 2 and any('pytest' in m for m in env['mismatches'])
    assert any('required runtime package torch' in m for m in env['mismatches'])     # coverage (v0.8 N7)
    assert team_run.environment_attestation(str(tmp_path / 'missing.txt'))['mismatches'] == ['lock file missing']


# ------------------------------------------------------------------------------------------------ R06
def test_r06_identical_images_across_splits_are_rejected(tmp_path):
    b = make_bundle(tmp_path / 'b', splits=('train', 'dev'))
    import hashlib
    src, dst = Path(b, 'media', 'train-g0.png'), Path(b, 'media', 'dev-g0.png')
    shutil.copy(src, dst)                                                              # same picture, new name
    h = hashlib.sha256(dst.read_bytes()).hexdigest()
    rows = [json.loads(x) for x in Path(b, 'items_dev.jsonl').read_text().splitlines()]
    for r in rows:
        if r['group_id'] == 'dev-g0':
            r['media'][0]['sha256'] = h
    body = ''.join(json.dumps(r) + '\n' for r in rows).encode(); Path(b, 'items_dev.jsonl').write_bytes(body)
    ck = Path(b, 'checksums.sha256').read_text().splitlines()
    fix = {'media/dev-g0.png': h, 'items_dev.jsonl': hashlib.sha256(body).hexdigest()}
    Path(b, 'checksums.sha256').write_text(''.join(f'{fix.get(x.split("  ", 1)[1], x.split("  ", 1)[0])}  {x.split("  ", 1)[1]}\n' for x in ck))
    assert any('appears in splits' in p for p in data.verify_bundle(b))


# ------------------------------------------------------------------------------------------------ R07 / R09
def test_r07_crop_artifacts_are_per_arm_and_immutable(tmp_path):
    b = make_bundle(tmp_path / 'd4', domain='d4')
    items = load_bundle(b).items['dev'][:1]
    host = FakeHost(dict(select_tool_rate=1.0, tool_args={'crop': {'bbox_2d': [0, 0, 20, 20]}},
                         tool_args_forced={'crop': {'bbox_2d': [30, 10, 60, 40]}}))
    R, run = _runner(tmp_path, CFG4, items, ['note_forced_tool', 'note_selective'], host, backend='predicted_box', b=b)
    R.execute()
    obs = {a: run.get('stage', (items[0].item_id, a, 'T'))['observation'] for a in ('note_forced_tool', 'note_selective')}
    pf, ps = obs['note_forced_tool']['evidence'], obs['note_selective']['evidence']
    assert pf['crop_path'] != ps['crop_path'] and pf['box_original'] != ps['box_original']   # separate per-arm artifacts
    import hashlib
    for e in (pf, ps):
        assert hashlib.sha256(Path(e['crop_path']).read_bytes()).hexdigest() == e['crop_sha256']
    assert all(r['status'] == 'ok' and r['tool_status'] == 'ok' for r in R.build_rows())
    Path(pf['crop_path']).write_bytes(b'tampered')                                     # resume must not use a changed file
    run2_items = items
    R2, run2 = _runner(tmp_path / 'again', CFG4, run2_items, ['note_forced_tool'], host, backend='predicted_box', b=b)
    run2.put('stage', (items[0].item_id, 'note_forced_tool', 'H1'), run.get('stage', (items[0].item_id, 'note_forced_tool', 'H1')))
    run2.put('stage', (items[0].item_id, 'note_forced_tool', 'T'), run.get('stage', (items[0].item_id, 'note_forced_tool', 'T')))
    R2.execute()
    assert run2.get('stage', (items[0].item_id, 'note_forced_tool', 'H2'))['status'] == 'failed'


def test_r09_forced_arm_is_dispatched_or_recorded_as_a_failure(tmp_path, bundle):
    items = load_bundle(bundle).items['dev'][:2]
    host = FakeHost(dict(action_text='{"action": "chart_tab'))                        # every action is malformed
    R, _ = _runner(tmp_path / 'd3', CFG3, items, ['note_forced_tool', 'note_selective'], host, b=bundle)
    R.execute()
    rows = {(r['item_id'], r['arm']): r for r in R.build_rows()}
    f = rows[(items[0].item_id, 'note_forced_tool')]
    assert f['forced_dispatched'] and f['tool_used'] and f['tool_status'] == 'ok'     # D3: no arguments needed
    s = rows[(items[0].item_id, 'note_selective')]
    assert s['action_valid'] is False and s['fallback_used'] and s['tool_status'] == 'invalid_action'
    b4 = make_bundle(tmp_path / 'd4b', domain='d4')
    R4, _ = _runner(tmp_path / 'd4', CFG4, load_bundle(b4).items['dev'][:1], ['note_forced_tool'], host, backend='predicted_box', b=b4)
    R4.execute()
    r4 = R4.build_rows()[0]
    assert r4['action_valid'] is False and r4['fallback_used'] and not r4['tool_used'] and r4['tool_status'] == 'invalid_action'


# ------------------------------------------------------------------------------------------------ R08 / R11
def test_r08_cost_components_separate_load_from_inference(tmp_path, bundle):
    items = load_bundle(bundle).items['dev'][:3]
    R, _ = _runner(tmp_path, CFG3, items, ['3b_direct', 'note_skip', 'note_shuffled'], FakeHost(dict(load_ms=1000.0)), b=bundle)
    R.execute()
    rows = R.build_rows()
    loads = [r['cost_components']['load_ms'] for r in rows]
    assert sum(1 for x in loads if x > 0) == 2                                         # one load each for 7B and 3B
    sh = [r for r in rows if r['arm'] == 'note_shuffled']
    assert all('H2' not in [s for s in r['cost_components']] for r in sh) and all(r['fallback_used'] is False for r in sh)


def test_r11_export_reports_the_selected_population(tmp_path, bundle, capsys):
    out, sub = _export(tmp_path, bundle, capsys)
    m = json.load(open(os.path.join(sub, 'metrics.json')))
    assert m['n_items'] == 6 and m['bundle_items_in_split'] == 12 and m['groups'] <= 6
