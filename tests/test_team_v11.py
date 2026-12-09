"""Regression tests for review v1.1 (doc/2026_12_07/Review/revision_v1.1.md), one group per finding (U1-U5)."""
import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from team_fixtures import REPO, make_bundle, write_approval
from agent.team import artifacts, data, runner, scoring, worker
from agent.team.data import load_bundle
from agent.team.errors import ProvenanceError
from agent.team.fake_model import FakeHost

PROTO = json.loads((REPO / 'configs/team/protocol_v1.json').read_text())
CFG3 = json.loads((REPO / 'configs/team/d3_chartqa.json').read_text())
D3_PX = PROTO['budgets']['max_pixels']['d3']
NL = chr(10)


def _cli(*args):
    from tools import team_run
    try:
        return team_run.main(list(args))
    except SystemExit as e:
        return e.code


def _last(capsys):
    return json.loads([x for x in capsys.readouterr().out.strip().splitlines() if x.startswith('{')][-1])


class Spy(FakeHost):
    """FakeHost that records every call and can raise on chosen calls (by op and prompt text)."""

    def __init__(self, params=None, raise_on=None):
        super().__init__(params)
        self.log, self.raise_on = [], raise_on or []

    def call(self, op, **kw):
        self.log.append((op, kw))
        for want_op, needle, exc in self.raise_on:
            if op == want_op and needle in str(kw.get('prompt', '')):
                raise exc
        return super().call(op, **kw)


def _runner(tmp_path, items, arms, host, b, run_id='r', fidelity=False):
    spec = dict(x=run_id)
    run = artifacts.RunDir.create(str(tmp_path / 'runs'), run_id, dict(spec=spec, spec_id=artifacts.spec_digest(spec)))
    ledger = dict(gpu_seconds=0.0, max_gpu_minutes=1000, approvals=['t'])
    if fidelity:
        R = runner.FidelityRunner(run, run_id, items, CFG3, PROTO, worker.InlineHost(host), ledger, 'vlm_readout', b,
                                  str(tmp_path / 'scratch'), 'development')
    else:
        R = runner.Runner(run, run_id, items, arms, CFG3, PROTO, worker.InlineHost(host), ledger, 'vlm_readout', b,
                          runner.donor_map(items), str(tmp_path / 'scratch'), 'development')
    return R, run


def _readout_calls(spy):
    return [kw for op, kw in spy.log if op == 'generate' and 'Transcribe the data table' in kw['prompt']]


# ------------------------------------------------------------------------------------------------ U1
def test_u1_readout_gets_the_d3_pixel_budget_in_forced_selective_and_fidelity_runs(tmp_path):
    b = make_bundle(tmp_path / 'b', n_groups=3, q_per_group=1)
    items = load_bundle(b).items['dev']
    spy = Spy(dict(select_tool_rate=1.0))
    R, run = _runner(tmp_path, items, ['note_forced_tool', 'note_selective'], spy, b)
    R.execute()
    adoption = _readout_calls(spy)
    assert len(adoption) == 2 * len(items)                                   # forced + selective both read tables
    assert all(kw['max_pixels'] == D3_PX for kw in adoption)
    # every helper/student call of the run also carries it (the readout is no longer the exception)
    assert all(kw.get('max_pixels') == D3_PX for op, kw in spy.log if op in ('generate', 'answer'))
    # the stage records keep what the model host reported receiving
    t = run.get('stage', (items[0].item_id, 'note_forced_tool', 'T'))
    assert [o['max_pixels'] for o in t['ops']] == [D3_PX]

    spy2 = Spy()
    F, _ = _runner(tmp_path / 'f', items, [], spy2, b, fidelity=True)
    F.execute()
    fid = _readout_calls(spy2)
    assert len(fid) == len(items) and all(kw['max_pixels'] == D3_PX for kw in fid)
    # same image/backend/protocol -> identical transcription settings in fidelity and adoption runs
    strip = lambda kw: {k: v for k, v in kw.items() if k != 'images'}
    assert strip(fid[0]) == strip(adoption[0]) and fid[0]['images'] == adoption[0]['images']
    assert F.table_budget() == R.table_budget() == dict(model_max_pixels=D3_PX, table_max_new=PROTO['generation']['table_max_new'])


def test_u1_readout_without_a_stated_budget_is_an_error(tmp_path):
    from agent.team.schema import ToolRequest
    from agent.team.tools import chart_table as ct
    b = make_bundle(tmp_path / 'b', n_groups=1, q_per_group=1)
    it = load_bundle(b).items['dev'][0]
    from agent.team.schema import project
    with pytest.raises(ValueError, match='model_max_pixels'):
        ct.run(ToolRequest(it.item_id, 'chart_table', ct.VERSION, {}, dict(backend='vlm_readout')), project(it, b), FakeHost())


def _qwen_processor():
    pytest.importorskip('transformers')
    from huggingface_hub import try_to_load_from_cache
    s = PROTO['models']['helper']
    if not isinstance(try_to_load_from_cache(s['repo'], 'preprocessor_config.json', revision=s['revision']), str):
        pytest.skip('pinned helper processor not in the local cache')
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(s['repo'], revision=s['revision'], local_files_only=True)


def test_u1_real_processor_enforces_the_cap_on_large_small_and_non_square_images(tmp_path):
    from PIL import Image
    from agent.team.models import RealHost, encode_inputs, visual_input
    proc = _qwen_processor()
    seen = {}
    for name, wh in dict(large=(2400, 1600), small=(320, 200), wide=(3000, 420), tall=(500, 2900), odd=(1131, 709)).items():
        p = tmp_path / f'{name}.png'; Image.new('RGB', wh, 'white').save(p)
        ims = RealHost._images([str(p)], D3_PX)                               # the host's own pre-resize + processor cap
        v = visual_input(encode_inputs(proc, ims, 'Transcribe.', max_pixels=D3_PX))
        assert 0 < v['processed_pixels'] <= D3_PX, (name, v)
        assert v['visual_tokens'] == v['processed_pixels'] // (28 * 28)
        seen[name] = v
    assert seen['large']['visual_grid'] == [[1, 52, 78]] and seen['large']['visual_tokens'] == 1014   # the reviewer's case
    # without a cap the same image gets the processor default (the U1 defect)
    big = RealHost._images([str(tmp_path / 'large.png')], None)
    assert visual_input(encode_inputs(proc, big, 'Transcribe.'))['visual_tokens'] == 4902


def test_u1_processor_cap_catches_upward_rounding_that_the_pil_resize_misses():
    """A pre-resized image just under the cap whose sides round UP to multiples of 28 would exceed it without the
    processor-level cap."""
    from agent.team.models import encode_inputs, visual_input
    from agent.team.tools.crop import smart_resize
    from PIL import Image
    proc = _qwen_processor()
    w, h = 1106, 725                                     # 801,850 px <= cap; rounds to 1120 x 728 = 815,360 px > cap
    assert w * h <= D3_PX
    rh, rw = smart_resize(h, w, max_pixels=10 ** 9)
    assert rh * rw > D3_PX                               # what the default-cap processor would produce
    v = visual_input(encode_inputs(proc, [Image.new('RGB', (w, h), 'white')], 'x', max_pixels=D3_PX))
    assert v['processed_pixels'] <= D3_PX


def test_u1_a_tool_budget_change_changes_the_job_identity():
    from copy import deepcopy
    base = dict(config_path='configs/team/d3_chartqa.json', config=CFG3, protocol=PROTO)
    p2 = deepcopy(PROTO); p2['budgets']['max_pixels']['d3'] = 2 * D3_PX
    assert artifacts.spec_digest(dict(base, protocol=p2)) != artifacts.spec_digest(base)


# ------------------------------------------------------------------------------------------------ U2
ACTION = ('generate', 'Reply with JSON only', RuntimeError('fake action error'))
TABLE = ('generate', 'Transcribe the data table', RuntimeError('fake table error'))


ARM = 'note_selective'     # the forced chart-table arm is dispatched without generating an action (NEEDS_ARGUMENTS False)


def _one_row(tmp_path, b, host):
    items = load_bundle(b).items['dev'][:1]
    host.select_tool_rate = 1.0
    R, run = _runner(tmp_path, items, [ARM], host, b)
    R.execute()
    return R.build_rows()[0], run, items[0]


def test_u2_recovered_errors_keep_the_fallback_answer_wherever_they_happen(tmp_path):
    b = make_bundle(tmp_path / 'b', n_groups=1, q_per_group=1)
    lab = load_bundle(b, with_labels=True)
    cases = dict(
        action_error=Spy(dict(), raise_on=[ACTION]),
        malformed=Spy(dict(action_text='{not json')),
        tool_error=Spy(dict(), raise_on=[TABLE]),
    )
    rows = {k: _one_row(tmp_path / k, b, h) for k, h in cases.items()}
    preds = {k: r['pred'] for k, (r, _, _) in rows.items()}
    for k, (r, run, it) in rows.items():
        assert r['status'] == 'ok' and r['pred'] is not None and r['fallback_used'] is True, (k, r)
        # the score is the one the fallback answer earns, the same in all three cases
        assert scoring.score_row(r, it, lab.labels[it.item_id]) == scoring.score_row(rows['malformed'][0], it, lab.labels[it.item_id])
        h2_ops = run.get('stage', (it.item_id, ARM, 'H2'))['ops']
        assert len(h2_ops) == 1                                              # exactly one charged fallback
    assert len(set(map(str, preds.values()))) == 1
    r = rows['action_error'][0]
    assert r['action_valid'] is False and r['action_reason'].startswith('action error: fake action error')
    assert r['tool_status'] == 'action_error' and [e['stage'] for e in r['recovered_errors']] == ['H1']
    assert rows['malformed'][0]['recovered_errors'] == [] and rows['tool_error'][0]['tool_status'] == 'failed'
    from agent.team.artifacts import redact_row
    assert redact_row(r)['recovered_errors'] and redact_row(r)['action_reason']     # survive export


class NoteFail(Spy):
    def call(self, op, **kw):
        if op == 'generate' and 'Reply with JSON only' not in kw['prompt'] and 'Transcribe' not in kw['prompt']:
            raise RuntimeError('fake note error')
        return super().call(op, **kw)


class StudentFail(Spy):
    def call(self, op, **kw):
        if op == 'answer' and kw.get('role') == 'student':
            raise RuntimeError('fake student error')
        return super().call(op, **kw)


def test_u2_a_failed_final_answer_still_scores_zero(tmp_path):
    b = make_bundle(tmp_path / 'b', n_groups=1, q_per_group=1)
    for k, h in dict(note=NoteFail(), student=StudentFail()).items():
        r, _, _ = _one_row(tmp_path / k, b, h)
        assert r['status'] == 'failed' and r['pred'] is None, (k, r)
        assert scoring.score_row(r, None, None) == 0


def test_u2_terminal_errors_still_stop_without_fallback(tmp_path):
    b = make_bundle(tmp_path / 'b', n_groups=1, q_per_group=1)
    items = load_bundle(b).items['dev'][:1]
    R, run = _runner(tmp_path, items, [ARM], Spy(raise_on=[('generate', 'Reply with JSON only', ProvenanceError('assets changed'))]), b)
    with pytest.raises(runner.Stop, match='provenance'):
        R.execute()
    assert run.get('stage', (items[0].item_id, ARM, 'H2')) is None
    assert R.build_rows()[0]['status'] == 'aborted'


# ------------------------------------------------------------------------------------------------ U3
def _rewrite_bundle(root, name, body):
    """Change one bundle file and regenerate checksums, so the bundle is self-consistent (the reviewer's probe)."""
    root = Path(root)
    if body is None:
        (root / name).unlink()
    else:
        (root / name).write_bytes(body.encode())
    lines = []
    for p in sorted(root.rglob('*')):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and rel != 'checksums.sha256':
            lines.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}\n')
    (root / 'checksums.sha256').write_text(''.join(lines), encoding='utf-8')


def _labels(root, split='dev'):
    return [json.loads(x) for x in (Path(root) / f'labels_{split}.jsonl').read_text().splitlines() if x.strip()]


def _dump(rows):
    return ''.join(json.dumps(r) + NL for r in rows)


@pytest.mark.parametrize('case', ['missing_file', 'missing_one', 'duplicate', 'extra', 'mc_range', 'yn_range', 'bool', 'empty_open'])
def test_u3_malformed_labels_fail_validation(tmp_path, case, capsys):
    kind = {'mc_range': 'mc', 'yn_range': 'yn', 'bool': 'yn'}.get(case, 'open')
    b = make_bundle(tmp_path / 'b', n_groups=3, q_per_group=1, kind='mc' if kind == 'yn' else kind)
    if kind == 'yn':                                       # make a yes/no bundle from the mc fixture
        rows = [dict(json.loads(x), kind='yn', options=[]) for x in (Path(b) / 'items_dev.jsonl').read_text().splitlines() if x.strip()]
        _rewrite_bundle(b, 'items_dev.jsonl', _dump(rows))
    assert data.verify_bundle(b) == []                      # the fixture itself is valid
    L = _labels(b)
    body = dict(missing_file=None, missing_one=_dump(L[1:]), duplicate=_dump(L + L[:1]),
                extra=_dump(L + [dict(item_id='dev-g99-q0', answer='1')]),
                mc_range=_dump([dict(L[0], answer=3)] + L[1:]), yn_range=_dump([dict(L[0], answer=2)] + L[1:]),
                bool=_dump([dict(L[0], answer=True)] + L[1:]), empty_open=_dump([dict(L[0], answer=' ')] + L[1:]))[case]
    _rewrite_bundle(b, 'labels_dev.jsonl', body)
    probs = data.verify_bundle(b)
    assert probs and all('labels_dev.jsonl' in p for p in probs), probs
    assert _cli('validate-data', '--config', 'configs/team/d3_chartqa.json', '--bundle', b) == 1
    assert _last(capsys)['valid'] is False


def test_u3_reviewer_probe_fails_before_the_worker_starts(tmp_path, capsys):
    b = make_bundle(tmp_path / 'b', n_groups=3, q_per_group=1)
    _rewrite_bundle(b, 'labels_dev.jsonl', None)          # dev labels removed, checksums regenerated to match
    code = _cli('smoke', '--config', 'configs/team/d3_chartqa.json', '--bundle', b, '--member', 'elaine',
                '--work', str(tmp_path / 'w'), '--candidate', '--fake', '--n', '2', '--dry-run')
    assert code == 2 and 'labels_dev.jsonl missing' in _last(capsys)['error']
    assert not (tmp_path / 'w').exists() or not any((tmp_path / 'w').rglob('manifest.json'))


def test_u3_duplicate_labels_are_never_silently_overwritten(tmp_path):
    from agent.team.schema import SchemaError
    b = make_bundle(tmp_path / 'b', n_groups=2, q_per_group=1)
    L = _labels(b)
    _rewrite_bundle(b, 'labels_dev.jsonl', _dump(L + [dict(L[0], answer='other')]))
    with pytest.raises(SchemaError, match='duplicate label'):
        load_bundle(b, with_labels=True)


def test_u3_label_free_member_confirmation_stays_valid_and_central_needs_labels(tmp_path):
    m = make_bundle(tmp_path / 'm', n_groups=2, q_per_group=1, splits=('dev', 'confirm'), role='member')
    assert not (Path(m) / 'labels_confirm.jsonl').exists() and data.verify_bundle(m) == []
    c = make_bundle(tmp_path / 'c', n_groups=2, q_per_group=1, splits=('dev', 'confirm'), role='central')
    assert data.verify_bundle(c) == []
    _rewrite_bundle(c, 'labels_confirm.jsonl', None)
    assert any('labels_confirm.jsonl missing' in p for p in data.verify_bundle(c))


def test_u3_fidelity_refuses_charts_without_a_gold_table_before_any_model_time(tmp_path, capsys):
    b = make_bundle(tmp_path / 'b', n_groups=3, q_per_group=1, gold_table=False)
    code = _cli('table-fidelity', '--config', 'configs/team/d3_chartqa.json', '--bundle', b, '--member', 'elaine',
                '--work', str(tmp_path / 'w'), '--candidate', '--fake', '--backend', 'vlm_readout', '--n', '3', '--dry-run')
    assert code == 2 and 'no gold table' in _last(capsys)['error']


# ------------------------------------------------------------------------------------------------ U4
def _pilot(tmp_path, capsys):
    b = make_bundle(tmp_path / 'b', n_groups=6, q_per_group=2)
    base = ['--config', 'configs/team/d3_chartqa.json', '--bundle', b, '--member', 'elaine', '--work', str(tmp_path / 'w'),
            '--hb-interval', '0.5', '--candidate', '--fake', '--backend', 'vlm_readout', '--limit', '12']
    assert _cli('pilot', *base, '--dry-run') == 0
    appr = write_approval(tmp_path / 'ap', _last(capsys)['spec_id'], 'p1')
    assert _cli('pilot', *base, '--approval', appr) == 0
    return _last(capsys)['RUN_PATH'], b


def test_u4_run_audit_export_validate_rescore_workflow(tmp_path, capsys):
    from agent.team import submission
    rp, b = _pilot(tmp_path, capsys)
    assert _cli('audit-sample', '--run', rp, '--arm', 'note_forced_tool', '--n', '5') == 0
    out = _last(capsys)
    sample, tpl = Path(out['PRIVATE_SAMPLE']), Path(out['AUDIT_TEMPLATE'])
    assert sample.is_relative_to(Path(rp)) and '- gold:' in sample.read_text(encoding='utf-8')     # private, in the run folder
    A = json.loads(tpl.read_text())
    assert A['sample_ids'] and set(A['labels']) == set(A['sample_ids'])
    # an unfilled audit is refused BEFORE anything is final
    assert _cli('export', '--run', rp, '--results', str(tmp_path / 'res'), '--audit', str(tpl)) == 2
    assert 'not done' in _last(capsys)['error'] and not (Path(rp) / 'finalizing.json').exists()
    cats = ['read', 'arithmetic', 'question', 'format', 'other']
    A['labels'] = {i: cats[k % 5] for k, i in enumerate(A['sample_ids'])}
    tpl.write_text(json.dumps(A))
    methods = tmp_path / 'methods.md'; methods.write_text('# Methods' + NL + NL + 'VLM readout under the D3 pixel budget.' + NL)
    assert _cli('export', '--run', rp, '--results', str(tmp_path / 'res'), '--audit', str(tpl), '--methods', str(methods)) == 0
    sub = _last(capsys)['SUBMISSION']
    fc = Path(sub, 'failure_cases.md').read_text(encoding='utf-8')
    assert '## Failure audit: note_forced_tool' in fc and '| read |' in fc
    assert Path(sub, 'methods.md').read_text(encoding='utf-8') == methods.read_text()
    public = ''.join(p.read_text(encoding='utf-8', errors='replace') for p in Path(sub).iterdir())
    assert 'fake fact' not in public and '- gold:' not in public                 # no private note/label text leaks
    owners = json.loads((REPO / 'configs/team/owners.json').read_text())
    assert submission.validate(sub, owners)[0] == []
    assert _cli('validate-submission', '--path', sub) == 0
    # idempotent retry with the same inputs; a changed audit after finalization is refused
    assert _cli('export', '--run', rp, '--results', str(tmp_path / 'res'), '--audit', str(tpl), '--methods', str(methods)) == 0
    A['labels'][A['sample_ids'][0]] = 'format' if A['labels'][A['sample_ids'][0]] != 'format' else 'read'
    tpl.write_text(json.dumps(A))
    assert _cli('export', '--run', rp, '--results', str(tmp_path / 'res'), '--audit', str(tpl)) == 2
    assert 'finalized' in _last(capsys)['error']
    assert _cli('audit-sample', '--run', rp) == 2                                 # no audit after finalization
    # a hand edit of the public file is still caught
    Path(sub, 'failure_cases.md').write_text(fc + 'read: 99' + NL, encoding='utf-8')
    assert any('failure_cases.md' in p for p in submission.validate(sub, owners)[0])


def test_u4_audit_must_be_the_fixed_sample_and_methods_cannot_quote_private_text(tmp_path, capsys):
    rp, b = _pilot(tmp_path, capsys)
    assert _cli('audit-sample', '--run', rp, '--n', '4') == 0
    tpl = Path(_last(capsys)['AUDIT_TEMPLATE'])
    A = json.loads(tpl.read_text())
    A['labels'] = {i: 'read' for i in A['sample_ids']}
    cherry = dict(A, sample_ids=A['sample_ids'][:-1], labels={i: 'read' for i in A['sample_ids'][:-1]})
    tpl.write_text(json.dumps(cherry))
    assert _cli('export', '--run', rp, '--results', str(tmp_path / 'res'), '--audit', str(tpl)) == 2
    assert 'fixed audit sample' in _last(capsys)['error']
    tpl.write_text(json.dumps(dict(A, notes='free text')))
    assert _cli('export', '--run', rp, '--results', str(tmp_path / 'res'), '--audit', str(tpl)) == 2
    # methods quoting a generated note verbatim is refused (fake notes are short, so plant a realistic one)
    note = 'Fact: the 2020 bar for series B reads 25, above 2019.'
    artifacts.RunDir(rp).put('stage', ('planted', 'note_skip', 'H2'), dict(status='ok', note=note))
    m = tmp_path / 'm.md'; m.write_text('# Methods' + NL + 'We saw notes like: ' + note + NL)
    assert _cli('export', '--run', rp, '--results', str(tmp_path / 'res'), '--methods', str(m)) == 2
    assert 'private run text' in _last(capsys)['error'] and not (Path(rp) / 'finalizing.json').exists()


# ------------------------------------------------------------------------------------------------ U5
RUNBOOK = REPO / 'doc/2026_12_07/GitHub_workflow_Elaine_v2.md'


@pytest.mark.skipif(not RUNBOOK.exists(), reason='runbook is a local document (doc/ is not tracked)')
def test_u5_runbook_run_commands_choose_an_identity():
    cmds = [ln for ln in RUNBOOK.read_text(encoding='utf-8').splitlines()
            if re.search(r'tools\.team_run (table-fidelity|smoke|pilot|run) ', ln)]
    assert cmds
    for ln in cmds:
        assert ('--release ' in ln) != ('--candidate' in ln), ln
