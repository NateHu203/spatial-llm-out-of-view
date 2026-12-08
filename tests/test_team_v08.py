"""Regression tests for review v0.8 (doc/2026_12_07/Review/revision_v0.8.md), one per reproduced failure."""
import _thread
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from team_fixtures import REPO, make_bundle, write_approval
from agent.team import approvals, artifacts, data, errors, runner, submission, worker
from agent.team.data import load_bundle

PROTO = json.loads((REPO / 'configs/team/protocol_v1.json').read_text())
CFG3 = json.loads((REPO / 'configs/team/d3_chartqa.json').read_text())


def _cli(*args):
    from tools import team_run
    try:
        return team_run.main(list(args))
    except SystemExit as e:
        return e.code


def _last(capsys):
    return json.loads([x for x in capsys.readouterr().out.strip().splitlines() if x.startswith('{')][-1])


def _run(tmp_path, bundle, capsys, split='dev', limit='6', *extra):
    base = ['--config', 'configs/team/d3_chartqa.json', '--bundle', bundle, '--member', 'elaine', '--work', str(tmp_path / 'w'),
            '--hb-interval', '0.5', '--fake', '--backend', 'vlm_readout', '--split', split, '--limit', limit, *extra]
    code = _cli('pilot', *base)
    return code, _last(capsys)


def _export(tmp_path, run_path, capsys, res='res'):
    code = _cli('export', '--run', run_path, '--results', str(tmp_path / res))
    return code, _last(capsys)


def _rehash(sub, name):
    m = json.loads(Path(sub, 'artifact_manifest.json').read_text())
    m['files'][name] = artifacts.file_digest(str(Path(sub, name)))
    Path(sub, 'artifact_manifest.json').write_text(json.dumps(m))


def _edit_rows(sub, fn):
    p = Path(sub, 'per_item_metrics.jsonl')
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    p.write_text(''.join(json.dumps(r) + '\n' for r in fn(rows)))
    _rehash(sub, 'per_item_metrics.jsonl')


# ------------------------------------------------------------------------------------------------ N1
def test_n1_group_and_media_come_from_the_verified_bundle(tmp_path, capsys):
    b = make_bundle(tmp_path / 'b', n_groups=3, q_per_group=2)
    code, out = _run(tmp_path, b, capsys)
    assert code == 0
    code, ex = _export(tmp_path, out['RUN_PATH'], capsys)
    sub = ex['SUBMISSION']; pred = ex['PRIVATE_PREDICTIONS']
    P, scores, canon, _ = submission.rescore(sub, pred, b)
    assert P == [] and len({c['group'] for c in canon.values()}) == 3                  # canonical groups = bundle's
    s1 = str(tmp_path / 'a' / 'elaine' / 'd3' / out['run_id']); shutil.copytree(sub, s1)
    _edit_rows(s1, lambda rows: [dict(r, group_id='all-one-chart') for r in rows])
    assert submission.validate(s1)[0] == []                                           # structurally consistent...
    assert any('differ from the bundle' in p for p in submission.rescore(s1, pred, b)[0])   # ...but caught centrally
    s2 = str(tmp_path / 'b2' / 'elaine' / 'd3' / out['run_id']); shutil.copytree(sub, s2)
    _edit_rows(s2, lambda rows: [dict(r, media_sha256=[]) for r in rows])
    assert submission.validate(s2)[0]                                                 # empty image list rejected
    s3 = str(tmp_path / 'c' / 'elaine' / 'd3' / out['run_id']); shutil.copytree(sub, s3)
    _edit_rows(s3, lambda rows: [dict(r, group_id='x') if r['arm'] == 'note_skip' else r for r in rows])
    assert any('disagree on group' in p for p in submission.validate(s3)[0])          # arms disagree


def test_n1_identical_image_across_separate_bundles_and_splits_is_refused(tmp_path, capsys):
    from tools import team_merge
    a = make_bundle(tmp_path / 'bundleA', n_groups=3, splits=('dev',))
    bb = make_bundle(tmp_path / 'bundleB', n_groups=3, splits=('train',))               # same pixels, other names
    subs = []
    for bun, split in ((a, 'dev'), (bb, 'train')):
        code, out = _run(tmp_path, bun, capsys, split, '4')
        assert code == 0
        code, ex = _export(tmp_path, out['RUN_PATH'], capsys)
        priv = tmp_path / 'private' / out['run_id']; priv.mkdir(parents=True)
        shutil.copy(ex['PRIVATE_PREDICTIONS'], priv)
        subs.append(out['run_id'])
    bdir = tmp_path / 'bundles'
    for bun in (a, bb):
        shutil.copytree(bun, bdir / data.load_bundle(bun).meta['bundle_id'])
    with pytest.raises(SystemExit):
        team_merge.summarize(str(tmp_path / 'res'), str(tmp_path / 'central'), str(tmp_path / 'private'), str(bdir))
    s = team_merge.summarize(str(tmp_path / 'res'), str(tmp_path / 'central'), str(tmp_path / 'private'), str(bdir), partial=True)
    assert s['kind'] == 'partial' and any('is in split' in p for p in s['problems'])


def test_n1_duplicate_private_prediction_keys(tmp_path, capsys):
    b = make_bundle(tmp_path / 'b', n_groups=3)
    code, out = _run(tmp_path, b, capsys, 'dev', '3')
    code, ex = _export(tmp_path, out['RUN_PATH'], capsys)
    M = json.loads(Path(ex['SUBMISSION'], 'run_manifest.json').read_text())
    raw = Path(ex['PRIVATE_PREDICTIONS']).read_text()
    dup = tmp_path / 'dup.jsonl'; dup.write_text(raw + raw.splitlines()[0] + '\n')
    m2 = dict(M, predictions_sha256=artifacts.file_digest(str(dup)))
    s2 = str(tmp_path / 'x' / 'elaine' / 'd3' / out['run_id']); shutil.copytree(ex['SUBMISSION'], s2)
    Path(s2, 'run_manifest.json').write_text(json.dumps(m2)); _rehash(s2, 'run_manifest.json')
    assert any('duplicate keys' in p for p in submission.rescore(s2, str(dup), b)[0])


# ------------------------------------------------------------------------------------------------ N2
def _local_model(d):
    d.mkdir(parents=True)
    for f, body in (('config.json', '{"a": 1}'), ('preprocessor_config.json', '{}'), ('tokenizer_config.json', '{}')):
        (d / f).write_text(body)
    (d / 'model.safetensors').write_bytes(b'WEIGHTS1')


def test_n2_complete_content_identity_for_local_and_cached_models(tmp_path, monkeypatch):
    from agent.team.models import ModelAssetError, verify_role
    root = tmp_path / 'data'; d = root / 'models' / 'm'; _local_model(d)
    import hashlib
    p = json.loads(json.dumps(PROTO))
    p['models']['chart_table'] = dict(repo='x/m', revision='r', local_dir='models/m',
                                      sha256={'model.safetensors': hashlib.sha256(b'WEIGHTS1').hexdigest()})
    i0 = verify_role(p, 'chart_table', str(root))
    assert set(i0['files']) == {'config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'model.safetensors'}
    time.sleep(0.02); (d / 'config.json').write_text('{"a": 2}')                     # same size, different content
    assert verify_role(p, 'chart_table', str(root))['files']['config.json'] != i0['files']['config.json']
    (d / 'preprocessor_config.json').unlink()
    with pytest.raises(ModelAssetError, match='required'):
        verify_role(p, 'chart_table', str(root))
    # cached Hub snapshot: every file by content, so same-size edits to a shard or the tokenizer are caught
    snap = tmp_path / 'hub' / 'snap'; snap.mkdir(parents=True)
    for f in ('config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'generation_config.json'):
        (snap / f).write_text('{}')
    (snap / 'tokenizer.json').write_text('tok1')
    (snap / 'model.safetensors.index.json').write_text(json.dumps(dict(weight_map={'a': 'model-1.safetensors'})))
    (snap / 'model-1.safetensors').write_bytes(b'AAAA')
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, 'try_to_load_from_cache', lambda repo, f, revision=None: str(snap / f))
    h0 = verify_role(PROTO, 'helper', str(root))
    time.sleep(0.02); (snap / 'model-1.safetensors').write_bytes(b'BBBB'); (snap / 'tokenizer.json').write_text('tok2')
    h1 = verify_role(PROTO, 'helper', str(root))
    assert h1['files']['model-1.safetensors'] != h0['files']['model-1.safetensors']
    assert h1['files']['tokenizer.json'] != h0['files']['tokenizer.json']
    (snap / 'model-1.safetensors').unlink()
    with pytest.raises(ModelAssetError, match='lacks'):
        verify_role(PROTO, 'helper', str(root))


def test_n2_asset_drift_is_terminal_through_worker_and_tool(tmp_path):
    b = make_bundle(tmp_path / 'b', n_groups=2)
    items = load_bundle(b).items['dev'][:2]
    w = worker.WorkerClient(dict(kind='fake', params=dict(provenance_on='deplot_table')), hb_interval=0.5, hb_timeout=30)
    try:
        with pytest.raises(errors.ProvenanceError):
            w.call('deplot_table', image='x', prompt='p', max_new=4)            # class survives the process boundary
        run = artifacts.RunDir.create(str(tmp_path / 'runs'), 'r', dict(spec={}, spec_id=artifacts.spec_digest({})))
        R = runner.Runner(run, 'r', items, ['note_forced_tool'], CFG3, PROTO, w, dict(gpu_seconds=0.0, max_gpu_minutes=100,
                          approvals=['t']), 'deplot', b, {}, str(tmp_path / 's'), 'development')
        with pytest.raises(runner.Stop, match='provenance'):
            R.execute()
        assert run.get('stage', (items[0].item_id, 'note_forced_tool', 'T'))['status'] == 'aborted'
        assert run.get('stage', (items[0].item_id, 'note_forced_tool', 'H2')) is None    # no fallback after drift
    finally:
        w.close()


# ------------------------------------------------------------------------------------------------ N3
def test_n3_interrupt_kills_the_worker_before_charging(tmp_path):
    b = make_bundle(tmp_path / 'b', n_groups=2)
    items = load_bundle(b).items['dev'][:1]
    w = worker.WorkerClient(dict(kind='fake', params=dict(slow_on='generate', slow_s=30)), hb_interval=0.5, hb_timeout=60)
    run = artifacts.RunDir.create(str(tmp_path / 'runs'), 'r', dict(spec={}, spec_id=artifacts.spec_digest({})))
    R = runner.Runner(run, 'r', items, ['note_skip'], CFG3, PROTO, w, dict(gpu_seconds=0.0, max_gpu_minutes=100, approvals=['t']),
                      'vlm_readout', b, {}, str(tmp_path / 's'), 'development')
    threading.Timer(1.0, _thread.interrupt_main).start()
    t0 = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            R.execute()
        stopped = time.monotonic() - t0
        assert not w.proc.is_alive()                                                   # the live call was stopped...
        led = run.ledger()
        assert 'inflight' not in led and led['gpu_seconds'] >= stopped - 0.25          # ...and charged up to its stop
    finally:
        w.close()


CHILD_SCRIPT = r'''
import sys
if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
    from agent.team import worker
    w = worker.WorkerClient(dict(kind="fake", params=dict(slow_on="generate", slow_s=120)), hb_interval=0.5, hb_timeout=300)
    open(sys.argv[2], "w").write(str(w.proc.pid))
    w.call("generate", deadline_s=300, role="helper", images=[], prompt="x", max_new=4)
'''


def test_n3_parent_loss_stops_the_child(tmp_path):
    script = tmp_path / 'parent.py'; script.write_text(CHILD_SCRIPT)
    pidf = tmp_path / 'child.pid'
    p = subprocess.Popen([sys.executable, str(script), str(REPO), str(pidf)])
    t0 = time.monotonic()
    while not pidf.exists() and time.monotonic() - t0 < 60:
        time.sleep(0.1)
    child = int(pidf.read_text())
    time.sleep(1.0)
    assert artifacts._pid_alive(child)
    p.kill(); p.wait()                                                                   # hard parent loss
    t1 = time.monotonic()
    while artifacts._pid_alive(child) and time.monotonic() - t1 < 10:
        time.sleep(0.1)
    assert not artifacts._pid_alive(child), 'child kept computing after the parent died'
    assert time.monotonic() - t1 < 10                                                    # within the declared tail


def test_n3_startup_cancellation_leaves_no_worker(tmp_path):
    with pytest.raises(worker.WorkerAborted):
        worker.WorkerClient(dict(kind='fake', params=dict(init_sleep=30)), hb_interval=0.5, hb_timeout=60, start_timeout=1.0)
    led = approvals.begin_inflight(dict(gpu_seconds=0.0), 'generate', tail_s=10.5)
    approvals.tick_inflight(led, 3.0)
    assert abs(approvals.reconcile(led, tick_s=5.0)['gpu_seconds'] - 18.5) < 1e-9       # last + tick + declared tail


# ------------------------------------------------------------------------------------------------ N4
def test_n4_export_is_final_and_preserves_private_evidence(tmp_path, capsys):
    b = make_bundle(tmp_path / 'b', n_groups=4)
    base = ['--config', 'configs/team/d3_chartqa.json', '--bundle', b, '--member', 'elaine', '--work', str(tmp_path / 'w'),
            '--hb-interval', '0.5', '--candidate', '--fake', '--backend', 'vlm_readout', '--limit', '4', '--arms', 'no_tool',
            '--fake-params', json.dumps(dict(slow_on='answer', slow_s=0.3))]
    assert _cli('pilot', *base, '--dry-run') == 0
    spec_id = _last(capsys)['spec_id']
    appr = write_approval(tmp_path / 'ap', spec_id, 'n4', minutes=1.0 / 60)
    assert _cli('pilot', *base, '--approval', appr) == 3                                 # incomplete attempt
    out = _last(capsys)
    code, ex = _export(tmp_path, out['RUN_PATH'], capsys)
    assert code == 0
    pred1 = Path(ex['PRIVATE_PREDICTIONS']); h1 = artifacts.file_digest(str(pred1))
    assert _cli('resume', '--run', out['RUN_PATH'], '--approval', appr) == 2              # exported: final
    assert 'final' in _last(capsys)['error']
    assert artifacts.file_digest(str(pred1)) == h1
    assert submission.rescore(ex['SUBMISSION'], str(pred1), b)[0] == []                  # first export still verifiable
    code, ex2 = _export(tmp_path, out['RUN_PATH'], capsys)
    assert code == 0 and ex2['result'] == 'already exported'


def test_n4_completed_attempt_resume_changes_nothing(tmp_path, capsys):
    b = make_bundle(tmp_path / 'b', n_groups=3)
    code, out = _run(tmp_path, b, capsys, 'dev', '3')
    st = Path(out['RUN_PATH'], 'status.json'); before = (st.read_bytes(), st.stat().st_mtime_ns)
    led = Path(out['RUN_PATH'], 'ledger.json').read_bytes()
    assert _cli('resume', '--run', out['RUN_PATH']) == 2
    assert (st.read_bytes(), st.stat().st_mtime_ns) == before and Path(out['RUN_PATH'], 'ledger.json').read_bytes() == led


# ------------------------------------------------------------------------------------------------ N6
def test_n6_one_eligibility_decision():
    from team_fixtures import release_fixture, scientific_meta
    ctx, mk = release_fixture()                                  # release-bound since review v0.9 S1
    sci, rows = scientific_meta(), [dict(evidence='deployable')]
    M = mk()
    assert submission.eligibility(M, sci, rows, ctx) == dict(eligible=True, reasons=[])
    bad = {                                                      # each one re-hashed, so only the named defect differs
        'code_status only flipped': mk(code_status='candidate'),
        'fake host': mk(host='fake'),
        'candidate release': mk(release='candidate:abc'),
        'selective arm only candidate-ready': mk(arms=M['arms'] + ['note_selective']),
    }
    for name, m in bad.items():
        assert submission.eligibility(m, sci, rows, ctx)['eligible'] is False, name
    assert submission.eligibility(dict(M, status=dict(state='incomplete')), sci, rows, ctx)['eligible'] is False
    assert submission.eligibility(M, sci, rows + [dict(evidence='oracle')], ctx)['eligible'] is False
    assert submission.eligibility(M, dict(historical_exclusion='NONE (non-scientific bundle)'), rows, ctx)['eligible'] is False
    assert submission.eligibility(M, dict(sci, exclusion_manifest_sha256='0' * 64), rows, ctx)['eligible'] is False


def test_n6_fake_export_relabelled_production_is_not_eligible(tmp_path, capsys):
    b = make_bundle(tmp_path / 'b', n_groups=3)
    code, out = _run(tmp_path, b, capsys, 'dev', '3')
    code, ex = _export(tmp_path, out['RUN_PATH'], capsys)
    M = json.loads(Path(ex['SUBMISSION'], 'run_manifest.json').read_text())
    M['code_status'] = 'production'
    r = submission.eligibility(M, data.load_bundle(b).meta, [dict(evidence='deployable')])
    assert r['eligible'] is False and any('re-hash' in x for x in r['reasons']) and any('host' in x for x in r['reasons'])


def test_n6_per_arm_readiness():
    arms, unav = runner.resolve_arms(CFG3, 'tool', 'deplot', {'deplot': {'note_forced_tool': 'production'}}, 'production')
    assert arms == ['note_forced_tool'] and 'note_selective' in unav                    # one smoked arm promotes only itself


# ------------------------------------------------------------------------------------------------ N7
def test_n7_lock_must_be_complete_and_supported(tmp_path, monkeypatch):
    # controlled package metadata (review v0.9 S3): the parser test must not depend on what the machine has installed
    import importlib.metadata as md
    fake = {p: '1.0.' + str(i) for i, p in enumerate(PROTO['required_pins'])}

    def version(name):
        if name not in fake:
            raise md.PackageNotFoundError(name)
        return fake[name]
    monkeypatch.setattr(md, 'version', version)
    from tools import team_run
    cases = {'empty': '', 'comments': '# nothing' + chr(10), 'editable': '-e git+https://x/y.git#egg=y' + chr(10),
             'direct': 'pkg @ https://x/pkg.whl' + chr(10), 'range': 'numpy>=1' + chr(10)}
    for name, body in cases.items():
        f = tmp_path / f'{name}.txt'; f.write_text(body)
        env = team_run.environment_attestation(str(f))
        assert env['mismatches'], name
    good = tmp_path / 'good.txt'
    good.write_text(''.join(f'{p}=={v}' + chr(10) for p, v in fake.items()))
    assert team_run.environment_attestation(str(good))['mismatches'] == []
    del fake['accelerate']                                        # a required package that is not installed
    assert any('accelerate: installed None' in m for m in team_run.environment_attestation(str(good))['mismatches'])
