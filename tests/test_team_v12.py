"""Regression tests for review v1.2 (doc/2026_12_07/Review/revision_v1.2.md): V1, execution vs publication identity.

The positive path goes through the ACTUAL exporter and central merger. The run itself uses the fake host; its
manifest is then given synthetic released metadata (from team_fixtures.release_fixture) solely to exercise the
release-aware contract, exactly as the reviewer's probe did. This proves nothing about GPU correctness.
"""
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from team_fixtures import make_bundle, release_fixture, scientific_meta, write_approval
from agent.team import artifacts, submission
from agent.team.artifacts import spec_digest

NL = chr(10)
ARMS = ['3b_direct', 'note_skip', 'note_forced_tool']
RELEASED = ('config_path', 'resolved_sha256', 'release', 'descriptor_sha256', 'code_status', 'host', 'backend',
            'platform', 'execution_digest', 'readiness', 'environment', 'models')


def _cli(*args):
    from tools import team_run
    try:
        return team_run.main(list(args))
    except SystemExit as e:
        return e.code


def _last(capsys):
    return json.loads([x for x in capsys.readouterr().out.strip().splitlines() if x.startswith('{')][-1])


def _scientific_bundle(root):
    """A synthetic bundle whose bundle.json carries the release's frozen historical-exclusion fields."""
    b = Path(make_bundle(root, n_groups=6, q_per_group=2))
    meta = json.loads((b / 'bundle.json').read_text())
    (b / 'bundle.json').write_text(json.dumps(dict(meta, **scientific_meta())))
    lines = [f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(b).as_posix()}{NL}'
             for p in sorted(b.rglob('*')) if p.is_file() and p.name != 'checksums.sha256']
    (b / 'checksums.sha256').write_text(''.join(lines), encoding='utf-8')
    return str(b)


@pytest.fixture
def released(tmp_path, monkeypatch, capsys):
    """-> make_run(name): a completed fake attempt whose manifest is rewritten as a release-consistent production job
    (spec_id recomputed BEFORE export, as an approved released job would have it)."""
    ctx, make_manifest = release_fixture()
    monkeypatch.setattr(submission, 'load_release_context',
                        lambda repo, name: ctx if name == ctx.name else (_ for _ in ()).throw(artifacts.ReleaseError(name)))
    b = _scientific_bundle(tmp_path / 'bundle')

    def make_run(tag):
        base = ['--config', 'configs/team/d3_chartqa.json', '--bundle', b, '--member', 'elaine',
                '--work', str(tmp_path / f'w-{tag}'), '--hb-interval', '0.5', '--candidate', '--fake',
                '--backend', 'deplot', '--arms', ','.join(ARMS), '--limit', '8']
        assert _cli('pilot', *base, '--dry-run') == 0
        assert _cli('pilot', *base, '--approval', write_approval(tmp_path / f'ap-{tag}', _last(capsys)['spec_id'], tag)) == 0
        rp = Path(_last(capsys)['RUN_PATH'])
        M = json.loads((rp / 'manifest.json').read_text())
        rel = make_manifest()
        S = dict(M['spec'], **{k: rel[k] for k in RELEASED})
        M.update(spec=S, spec_id=spec_digest(S))
        (rp / 'manifest.json').write_text(json.dumps(M))
        return rp, M['spec_id']
    return make_run, ctx, b


def _central(tmp_path, res, rp, sub, b):
    from tools import team_merge
    M = json.loads(Path(sub, 'run_manifest.json').read_text())
    priv = tmp_path / 'private' / M['run_id']; priv.mkdir(parents=True)
    shutil.copy(rp / M['predictions_file'], priv / M['predictions_file'])
    bundles = tmp_path / 'bundles'; bundles.mkdir(exist_ok=True)
    if not (bundles / M['bundle_id']).exists():
        shutil.copytree(b, bundles / M['bundle_id'])
    return team_merge.summarize(str(res), str(tmp_path / 'central'), private_root=str(tmp_path / 'private'),
                                bundles_root=str(bundles))


def _check_eligible_everywhere(tmp_path, capsys, rp, spec_id, b, *extra):
    res = tmp_path / 'res'
    assert _cli('export', '--run', str(rp), '--results', str(res), *extra) == 0
    out = _last(capsys)
    sub = out['SUBMISSION']
    M = json.loads(Path(sub, 'run_manifest.json').read_text())
    assert M['spec_id'] == spec_id                                       # the approved identity is never recomputed
    assert spec_digest(submission.execution_spec(M)) == spec_id
    assert out['eligible_for_claims'] is True, json.loads(Path(sub, 'metrics.json').read_text())['eligibility_reasons']
    assert _cli('validate-submission', '--path', sub) == 0
    S = _central(tmp_path, res, rp, sub, b)
    run = S['runs'][M['run_id']]
    assert S['kind'] == 'authoritative' and run['centrally_rescored'] is True
    assert run['eligible_for_claims'] is True, run['eligibility_reasons']   # inspected, not just the exit code
    return sub, M


def test_v1_reviewer_probe_null_submitter_inputs_keep_eligibility():
    ctx, make_manifest = release_fixture()
    M = make_manifest()
    meta = scientific_meta()
    rows = [dict(evidence='deployable')]
    assert submission.eligibility(M, meta, rows, ctx) == dict(eligible=True, reasons=[])
    for si in (dict(audit_sha256=None, methods_sha256=None), dict(audit_sha256='a' * 64, methods_sha256='m' * 64)):
        assert submission.eligibility(dict(M, submitter_inputs=si), meta, rows, ctx) == dict(eligible=True, reasons=[])


def test_v1_released_export_without_audit_is_eligible_centrally(tmp_path, capsys, released):
    make_run, _, b = released
    rp, spec_id = make_run('plain')
    _, M = _check_eligible_everywhere(tmp_path, capsys, rp, spec_id, b)
    assert M['submitter_inputs'] == dict(audit_sha256=None, methods_sha256=None)


def test_v1_released_export_with_audit_and_methods_is_eligible_centrally(tmp_path, capsys, released):
    make_run, _, b = released
    rp, spec_id = make_run('audit')
    assert _cli('audit-sample', '--run', str(rp), '--arm', 'note_forced_tool', '--n', '4') == 0
    tpl = Path(_last(capsys)['AUDIT_TEMPLATE'])
    A = json.loads(tpl.read_text()); A['labels'] = {i: 'read' for i in A['sample_ids']}; tpl.write_text(json.dumps(A))
    methods = tmp_path / 'methods.md'; methods.write_text('# Methods' + NL + 'DePlot table, then a 7B note.' + NL)
    sub, M = _check_eligible_everywhere(tmp_path, capsys, rp, spec_id, b, '--audit', str(tpl), '--methods', str(methods))
    assert M['submitter_inputs']['audit_sha256'] == artifacts.file_digest(str(tpl))
    # still immutable: a different audit after finalization is refused, and a hand edit fails artifact validation
    A['labels'][A['sample_ids'][0]] = 'format'; tpl.write_text(json.dumps(A))
    assert _cli('export', '--run', str(rp), '--results', str(tmp_path / 'res'), '--audit', str(tpl)) == 2
    m = Path(sub, 'run_manifest.json')
    m.write_text(json.dumps(dict(M, submitter_inputs=dict(M['submitter_inputs'], audit_sha256='0' * 64))))
    assert _cli('validate-submission', '--path', sub) == 1


@pytest.mark.parametrize('field,value', [('backend', 'vlm_readout'), ('resolved_sha256', '0' * 64),
                                         ('bundle_digest', '1' * 64), ('models', {})])
def test_v1_changed_execution_fields_still_fail(field, value):
    ctx, make_manifest = release_fixture()
    M = make_manifest(bundle_digest='b' * 64)
    bad = dict(M, **{field: value})                                      # edited after approval (spec_id unchanged)
    r = submission.eligibility(bad, scientific_meta(), [dict(evidence='deployable')], ctx)
    assert not r['eligible'] and any('re-hash to spec_id' in x for x in r['reasons']), r


def test_v1_unclassified_export_field_fails_the_export_not_eligibility(tmp_path, capsys, released, monkeypatch):
    """The exporter checks that removing the attempt/publication fields gives back exactly the approved spec."""
    make_run, _, _ = released
    rp, _ = make_run('guard')
    monkeypatch.setattr(submission, 'SPEC_EXTRA', submission.ATTEMPT_FIELDS)   # forget to classify submitter_inputs
    assert _cli('export', '--run', str(rp), '--results', str(tmp_path / 'res')) == 2
    assert 'approved job specification' in _last(capsys)['error'] and not (rp / 'finalizing.json').exists()


def test_v1_candidate_and_unknown_release_stay_ineligible(tmp_path, capsys, released, monkeypatch):
    ctx, make_manifest = release_fixture()
    rows, meta = [dict(evidence='deployable')], scientific_meta()
    for over in (dict(code_status='candidate', release='candidate:' + 'x' * 64), dict(host='fake'), dict(release='team-v9')):
        r = submission.eligibility(make_manifest(**over), meta, rows, None if over.get('release') == 'team-v9' else ctx)
        assert not r['eligible'], over
    assert not submission.eligibility(make_manifest(), meta, [dict(evidence='oracle')], ctx)['eligible']
