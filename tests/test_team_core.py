"""Team R0 pure core: schema, scoring parity with src/e6a.py, bundles, approvals, latency, router reader."""
import ast
import datetime as dt
import json
import os
import string
from pathlib import Path

import numpy as np
import pytest

from team_fixtures import REPO, make_bundle, write_approval
from agent.team import approvals, data, latency, router, schema, scoring


# ------------------------------------------------------------------------------------------------ schema / blindness
def test_items_cannot_carry_labels_and_policy_input_is_projected(tmp_path):
    b = make_bundle(tmp_path / 'b')
    row = json.loads(open(os.path.join(b, 'items_dev.jsonl')).readline())
    for k in ('label', 'answer', 'gold_box', 'gold_table', 'bbox', 'table', 'reference'):
        with pytest.raises(schema.SchemaError):
            schema.Item.from_row(dict(row, **{k: 'x'}))
    it = schema.Item.from_row(row)
    pin = schema.project(it, b)
    assert set(pin.__dataclass_fields__) == {'item_id', 'domain', 'kind', 'question', 'options', 'media_paths', 'cutoff_ms'}
    with pytest.raises(schema.SchemaError):
        schema.project(row, b)                                     # raw rows are never projected


def test_media_paths_are_contained(tmp_path):
    (tmp_path / 'b').mkdir()
    for bad in ('/etc/passwd', 'C:/x.png', '../x.png', 'media/../../x.png'):
        with pytest.raises(schema.SchemaError):
            schema.safe_relpath(str(tmp_path / 'b'), bad)
    try:
        os.symlink(str(tmp_path), str(tmp_path / 'b' / 'link'))
    except (OSError, NotImplementedError):
        return
    with pytest.raises(schema.SchemaError):
        schema.safe_relpath(str(tmp_path / 'b'), 'link/escape.png')


def test_cutoff_removes_future_frames(tmp_path):
    (tmp_path / 'm').mkdir()
    media = [dict(id=f'f{i}', path=f'm/f{i}.png', sha256='0' * 64, timestamp_ms=100.0 * i) for i in range(5)]
    it = schema.Item.from_row(dict(item_id='v', group_id='g', domain='d1', split='dev', kind='mc', question='q?',
                                   options=['a', 'b'], media=media, cutoff_ms=250.0))
    assert [os.path.basename(p) for p in schema.project(it, str(tmp_path)).media_paths] == ['f0.png', 'f1.png', 'f2.png']


def test_rows_and_tool_observations_validate():
    r = dict(run_id='r', item_id='i', group_id='g', split='dev', route='focused', arm='note_skip', status='ok', pred='1',
             evidence='deployable')
    schema.validate_row(r)
    with pytest.raises(schema.SchemaError):
        schema.validate_row(dict(r, arm='table_note_gold'))        # oracle arm must say evidence=oracle
    with pytest.raises(schema.SchemaError):
        schema.validate_row(dict(r, ms=float('nan')))
    with pytest.raises(schema.SchemaError):
        schema.ToolObservation(status='insufficient_evidence', evidence={})   # no fifth status
    with pytest.raises(schema.SchemaError):
        schema.ToolObservation(status='unknown', evidence={})                 # non-ok needs a reason


# ------------------------------------------------------------------------------------------------ scoring parity
def _e6a_functions():
    src = (REPO / 'src' / 'e6a.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('_norm', '_num', 'correct', 'boot')]
    ns = dict(string=string, np=np)
    exec(compile(ast.Module(body=keep, type_ignores=[]), 'e6a_subset', 'exec'), ns)
    return ns


CASES = [('d3', 'open', '12', '12.5'), ('d3', 'open', '100', '104.9'), ('d3', 'open', '100', '106'), ('d3', 'open', '0', '0'),
         ('d3', 'open', '0', '0.01'), ('d3', 'open', 'Yes', 'yes.'), ('d3', 'open', '45%', '45'), ('d3', 'open', '1,200', '1200'),
         ('d4', 'open', 'the red car', 'Red car'), ('d4', 'open', 'blue', 'navy'), ('d2', 'yn', 1, 1), ('d2', 'yn', 1, 0),
         ('d1', 'mc', 2, 2), ('d1', 'mc', 2, 1), ('d3', 'open', '-3', '-3.1'), ('d3', 'open', 'Germany', 'germany ')]


def test_scoring_matches_e6a():
    ns = _e6a_functions()
    for d, kind, label, pred in CASES:
        it = dict(kind=kind, label=label)
        assert scoring.correct(d, kind, label, pred) == ns['correct'](d, it, pred), (d, label, pred)
    rng = np.random.default_rng(3)
    dg = {f'g{k}': list(rng.integers(-1, 2, size=rng.integers(1, 4))) for k in range(40)}
    m, ci = scoring.boot(dg)
    m0, ci0 = ns['boot'](dg)
    assert round(m, 1) == m0 and [round(x, 1) for x in ci] == ci0


def test_failed_rows_count_as_wrong_and_pairing_is_strict():
    it = schema.Item.from_row(dict(item_id='i', group_id='g', domain='d3', split='dev', kind='open', question='q?',
                                   media=[dict(id='m', path='m.png', sha256='0' * 64)]))
    lab = schema.Label('i', '5')
    assert scoring.score_row(dict(status='ok', pred='5'), it, lab) == 1
    assert scoring.score_row(dict(status='failed', pred='5'), it, lab) == 0
    assert scoring.score_row(dict(status='aborted', pred=None), it, lab) == 0
    with pytest.raises(ValueError):
        scoring.paired({'a': 1}, {'b': 1}, {'a': 'g', 'b': 'g'})
    r = scoring.paired({'a': 1, 'b': 0, 'c': 1}, {'a': 0, 'b': 0, 'c': 1}, {'a': 'g1', 'b': 'g1', 'c': 'g2'})
    assert (r['fixes'], r['breaks'], r['n'], r['groups']) == (1, 0, 3, 2)
    assert scoring.macro({'d1': 50.0, 'd2': None, 'd3': 70.0}) == (60.0, ['d1', 'd3'])


# ------------------------------------------------------------------------------------------------ bundles
def test_bundle_verify_and_tamper(tmp_path):
    b = make_bundle(tmp_path / 'b', splits=('train', 'dev'))
    assert data.verify_bundle(b) == []
    d0 = data.bundle_digest(b)
    Path(b, 'media', 'dev-g0.png').write_bytes(b'tampered')
    assert any('hash mismatch' in p for p in data.verify_bundle(b))
    Path(b, 'extra.txt').write_text('x')
    assert any('unlisted file' in p for p in data.verify_bundle(b))
    b2 = make_bundle(tmp_path / 'b2', splits=('train', 'dev'), n_groups=3)
    assert data.bundle_digest(b2) != d0


def test_group_in_two_splits_and_member_confirm_labels(tmp_path):
    b = make_bundle(tmp_path / 'b', splits=('train', 'dev'))
    rows = [json.loads(x) for x in open(os.path.join(b, 'items_dev.jsonl'))]
    rows[0]['group_id'] = 'train-g0'
    body = ''.join(json.dumps(x) + '\n' for x in rows).encode()
    Path(b, 'items_dev.jsonl').write_bytes(body)
    import hashlib
    ck = Path(b, 'checksums.sha256').read_text().splitlines()
    ck = [f'{hashlib.sha256(body).hexdigest()}  items_dev.jsonl' if x.endswith('  items_dev.jsonl') else x for x in ck]
    Path(b, 'checksums.sha256').write_text('\n'.join(ck) + '\n')
    assert any('two splits' in p for p in data.verify_bundle(b))
    c = make_bundle(tmp_path / 'c', splits=('dev', 'confirm'), role='member')
    assert not os.path.exists(os.path.join(c, 'labels_confirm.jsonl'))
    assert data.load_bundle(c, with_labels=True).labels.keys() == {it.item_id for it in data.load_bundle(c).items['dev']}


# ------------------------------------------------------------------------------------------------ approvals (C2, R10)
def test_approval_binding_budget_and_expiry(tmp_path):
    d = tmp_path / 'approvals'
    rec = approvals.load_record(write_approval(d, 'J1', 'a1', minutes=1))
    L = approvals.bind(rec, 'J1', 'att1', dict(gpu_seconds=0.0, approvals=[]))
    with pytest.raises(approvals.ApprovalError):
        approvals.bind(rec, 'J2', 'att1', dict(gpu_seconds=0.0, approvals=[]))           # other job
    with pytest.raises(approvals.ApprovalError):
        approvals.bind(rec, 'J1', 'att2', dict(gpu_seconds=0.0, approvals=[]))           # bound to another attempt
    approvals.charge(L, 50)
    assert 9.9 < approvals.remaining_seconds(L) < 10.1
    rec2 = approvals.load_record(write_approval(d, 'J1', 'a2', minutes=2))
    with pytest.raises(approvals.ApprovalError):
        approvals.bind(rec2, 'J1', 'att1', L)                                             # replacement must name the attempt
    rec3 = approvals.load_record(write_approval(d, 'J1', 'a3', minutes=2, attempt_id='att1'))
    L = approvals.bind(rec3, 'J1', 'att1', L)
    assert L['gpu_seconds'] == 50 and 69.9 < approvals.remaining_seconds(L) < 70.1        # ledger carries over
    approvals.charge(L, 100)
    assert approvals.can_continue(L) == (False, 'GPU budget exhausted')
    old = approvals.load_record(write_approval(d, 'J1', 'a4', expires='2020-01-01T00:00:00+00:00'))
    with pytest.raises(approvals.ApprovalError):
        approvals.bind(old, 'J1', 'att9', dict(gpu_seconds=0.0, approvals=[]))
    bad = write_approval(d, 'J1', 'a5'); r = json.load(open(bad)); r['note'] = ' '; json.dump(r, open(bad, 'w'))
    with pytest.raises(approvals.ApprovalError):
        approvals.load_record(bad)                                                        # must quote the chat approval


# ------------------------------------------------------------------------------------------------ latency / router
def test_latency_with_mocked_clock():
    t = iter([0.0, 0.5, 1.0, 3.0])
    T = latency.StageTimer(clock=lambda: next(t))
    with T.stage('switch', item_id='a'):
        pass
    with T.stage('note', item_id='a'):
        pass
    assert T.by_stage() == {'switch': 500.0, 'note': 2000.0} and T.total_ms('a') == 2500.0
    s = latency.summarize([10, 20, 30, 40, 100])
    assert s['p50'] == 30 and abs(s['p95'] - 88.0) < 1e-9
    with pytest.raises(ValueError):
        T.add('gpu-magic', 1)


def test_router_reader_rejects_leaky_rows_and_keeps_failures():
    rows = [dict(run_id='r', item_id='a', group_id='g1', split='dev', arm='note_skip', status='ok', score=1, ms_total=10, evidence='deployable'),
            dict(run_id='r', item_id='a', group_id='g1', split='dev', arm='3b_direct', status='failed', score=1, ms_total=5, evidence='deployable'),
            dict(run_id='r', item_id='b', group_id='g2', split='dev', arm='note_skip', status='ok', score=0, ms_total=12, evidence='deployable'),
            dict(run_id='r', item_id='c', group_id='g2', split='confirm', arm='note_skip', status='ok', score=1, ms_total=1, evidence='deployable'),
            dict(run_id='other', item_id='a', group_id='g1', split='dev', arm='note_skip', status='ok', score=0, ms_total=1, evidence='deployable')]
    T, rep = router.outcome_table(rows, ['note_skip', '3b_direct'], cohort=['r'])
    assert T['a']['3b_direct'][0] == 0 and 'c' not in T and rep['missing_arms'] == {'3b_direct': 1}
    with pytest.raises(ValueError, match='duplicate'):
        router.outcome_table(rows, ['note_skip'], cohort=['r', 'other'])          # two attempts for one arm: refused
    with pytest.raises(ValueError):
        router.outcome_table([dict(rows[0], pred='1')], ['note_skip'], cohort=['r'])
    f = router.group_folds(rep['groups'])
    assert f['b'] == router.group_folds({'b': 'g2'})['b']
    assert router.policy_value(T, lambda i: 'note_skip') == dict(n=2, acc=0.5, ms=11.0, missing=0)
    v = router.policy_value(T, lambda i: '3b_direct')                              # b has no 3b_direct outcome
    assert v['n'] == 2 and v['missing'] == 1 and v['acc'] == 0.0                   # missing = failure, not dropped
