"""Regression tests for review v1.0 (doc/2026_12_07/Review/revision_v1.0.md), one per reproduced failure."""
import json
import os
import random
from pathlib import Path

import pytest

from team_fixtures import make_bundle, write_approval
from agent.team import artifacts, submission
from agent.team.tools.chart_table import fidelity, max_matching

NL = chr(10)


def _cli(*args):
    from tools import team_run
    try:
        return team_run.main(list(args))
    except SystemExit as e:
        return e.code


def _last(capsys):
    return json.loads([x for x in capsys.readouterr().out.strip().splitlines() if x.startswith('{')][-1])


def _table(rows, sep=' | '):
    return NL.join(sep.join(map(str, r)) for r in rows)


# ------------------------------------------------------------------------------------------------ T1
def test_t1_reviewer_example_scores_the_same_in_both_orders():
    gold = _table([['Label', 'Value'], ['A', 100], ['B', 105]], ',')
    a = fidelity(_table([['Label', 'Value'], ['A', 104], ['B', 96]]), gold)
    b = fidelity(_table([['Label', 'Value'], ['B', 96], ['A', 104]]), gold)
    assert a['matched_5pct'] == b['matched_5pct'] == 2 and a['match_rate'] == b['match_rate'] == 1.0


def test_t1_permutation_invariance_and_multiplicity():
    rng = random.Random(0)
    for _ in range(200):
        gold = [rng.choice([0, 50, 95, 100, 103, 105, 110, 200]) for _ in range(rng.randint(1, 8))]
        pred = [rng.choice([0, 0.01, 48, 96, 99, 101, 104, 108, 210]) for _ in range(rng.randint(0, 8))]
        base = max_matching(gold, pred)
        for _ in range(5):
            g2, p2 = gold[:], pred[:]
            rng.shuffle(g2); rng.shuffle(p2)
            assert max_matching(g2, p2) == base
        assert base <= min(len(gold), len(pred))
    assert max_matching([100, 100], [100]) == 1                 # a predicted value is never reused
    assert max_matching([100, 100], [100, 100]) == 2            # duplicates count as often as they occur
    assert max_matching([0], [0.01]) == 0 and max_matching([0], [0]) == 1   # exact rule for zero


def test_t1_explicit_edge_cases():
    gold = _table([['Label', 'Value'], ['A', 100]], ',')
    assert fidelity('not a table', gold) == dict(parsed=False, numeric_cells=1, matched_5pct=0, match_rate=0.0, header_match=0.0)
    no_numbers = _table([['Label', 'Value'], ['A', 'n/a']], ',')
    assert fidelity(_table([['Label', 'Value'], ['A', 1]]), no_numbers)['match_rate'] is None


def test_t1_chart_statistic_counts_failed_charts_as_zero(tmp_path, capsys):
    b = make_bundle(tmp_path / 'b', n_groups=6, q_per_group=1)
    base = ['--config', 'configs/team/d3_chartqa.json', '--bundle', b, '--member', 'elaine', '--work', str(tmp_path / 'w'),
            '--hb-interval', '0.5', '--candidate', '--fake', '--backend', 'vlm_readout', '--n', '4',
            '--fake-params', json.dumps(dict(slow_on='generate', slow_s=0.4))]
    assert _cli('table-fidelity', *base, '--dry-run') == 0
    appr = write_approval(tmp_path / 'ap', _last(capsys)['spec_id'], 'tf', minutes=0.6 / 60)
    assert _cli('table-fidelity', *base, '--approval', appr) == 3          # budget ends before every chart is read
    out = _last(capsys)
    fid = json.load(open(os.path.join(out['RUN_PATH'], 'fidelity.json')))
    S = fid['summary']
    assert S['completed'] < S['charts'] == 4 and S['charts_scored'] == 4     # unfinished charts stay in the mean
    rates = [c['match_rate'] for c in fid['charts']]
    assert S['mean_match_rate'] == pytest.approx(sum(rates) / 4)
    assert 'pooled_cell_rate' in S and S['primary'].startswith('mean_match_rate')


# ------------------------------------------------------------------------------------------------ T2 / T3
def _attempt(tmp_path, capsys, fake_params, minutes, limit='4'):
    b = make_bundle(tmp_path / 'b', n_groups=4)
    base = ['--config', 'configs/team/d3_chartqa.json', '--bundle', b, '--member', 'elaine', '--work', str(tmp_path / 'w'),
            '--hb-interval', '0.5', '--candidate', '--fake', '--backend', 'vlm_readout', '--limit', limit, '--arms', 'no_tool',
            '--fake-params', json.dumps(fake_params)]
    assert _cli('pilot', *base, '--dry-run') == 0
    spec_id = _last(capsys)['spec_id']
    code = _cli('pilot', *base, '--approval', write_approval(tmp_path / 'ap', spec_id, 'x1', minutes=minutes))
    return code, _last(capsys), spec_id


def test_t2_rejected_export_leaves_the_attempt_resumable(tmp_path, capsys):
    code, out, spec_id = _attempt(tmp_path, capsys, dict(init_sleep=8), minutes=0.5 / 60)   # worker start-up fails
    assert code == 3 and out['status'] == 'incomplete'
    rp = Path(out['RUN_PATH'])
    ledger = (rp / 'ledger.json').read_bytes()
    assert _cli('export', '--run', str(rp), '--results', str(tmp_path / 'res')) == 2
    assert 'can still be resumed' in _last(capsys)['error']
    assert not any((rp / m).exists() for m in ('finalizing.json', 'exported.json'))
    assert (rp / 'ledger.json').read_bytes() == ledger and not (tmp_path / 'res').joinpath('elaine').exists()
    att = json.loads((rp / 'manifest.json').read_text())['attempt_id']
    appr2 = write_approval(tmp_path / 'ap2', spec_id, 'x2', minutes=10, attempt_id=att)
    assert _cli('resume', '--run', str(rp), '--approval', appr2) == 0          # recovery path intact
    assert _last(capsys)['status'] == 'complete'
    assert _cli('export', '--run', str(rp), '--results', str(tmp_path / 'res')) == 0


def test_t2_crash_just_before_publication_stays_final_and_recovers(tmp_path, capsys, monkeypatch):
    code, out, spec_id = _attempt(tmp_path, capsys, dict(slow_on='answer', slow_s=0.3), minutes=1.0 / 60)
    rp, res = Path(out['RUN_PATH']), str(tmp_path / 'res')
    real = artifacts.publish_export

    def crash(*a, **k):
        raise KeyboardInterrupt('simulated crash before publication')
    monkeypatch.setattr(artifacts, 'publish_export', crash)
    with pytest.raises(KeyboardInterrupt):
        _cli('export', '--run', str(rp), '--results', res)
    assert (rp / 'finalizing.json').exists() and not (rp / 'exported.json').exists()
    assert not (rp / 'lock.json').exists()
    att = json.loads((rp / 'manifest.json').read_text())['attempt_id']
    appr2 = write_approval(tmp_path / 'ap2', spec_id, 'x2', minutes=10, attempt_id=att)
    assert _cli('resume', '--run', str(rp), '--approval', appr2) == 2          # finalized: not resumable
    assert 'final' in _last(capsys)['error']
    monkeypatch.setattr(artifacts, 'publish_export', real)
    assert _cli('export', '--run', str(rp), '--results', res) == 0
    assert _last(capsys)['result'] == 'exported' and (rp / 'exported.json').exists()


def test_t3_retry_republishes_the_recorded_bytes_even_if_assessment_changes(tmp_path, capsys, monkeypatch):
    code, out, _ = _attempt(tmp_path, capsys, {}, minutes=10, limit='3')
    rp, res = Path(out['RUN_PATH']), str(tmp_path / 'res')
    assert _cli('export', '--run', str(rp), '--results', res) == 0
    first = _last(capsys)
    pub = Path(first['SUBMISSION'])
    before = {f.name: f.read_bytes() for f in pub.iterdir()}
    os.remove(rp / 'exported.json')                                            # crash after publication
    monkeypatch.setattr(submission, 'eligibility', lambda *a, **k: dict(eligible=False, reasons=['release tag now found']))
    assert _cli('export', '--run', str(rp), '--results', res) == 0              # nothing is regenerated
    again = _last(capsys)
    assert again['result'] == 'already exported' and (rp / 'exported.json').exists()
    assert {f.name: f.read_bytes() for f in pub.iterdir()} == before


def test_t3_changed_snapshot_or_destination_is_refused(tmp_path, capsys):
    code, out, _ = _attempt(tmp_path, capsys, {}, minutes=10, limit='3')
    rp, res = Path(out['RUN_PATH']), str(tmp_path / 'res')
    assert _cli('export', '--run', str(rp), '--results', res) == 0
    _last(capsys)
    assert _cli('export', '--run', str(rp), '--results', str(tmp_path / 'elsewhere')) == 2   # destination contract
    assert 'finalized for' in _last(capsys)['error']
    F = json.loads((rp / 'finalizing.json').read_text())
    readme = rp / F['snapshot_dir'] / 'README.md'
    readme.write_text(readme.read_text() + 'edited' + NL)                    # a non-prediction artifact changes
    assert _cli('export', '--run', str(rp), '--results', res) == 2
    assert 'changed since finalization' in _last(capsys)['error']
