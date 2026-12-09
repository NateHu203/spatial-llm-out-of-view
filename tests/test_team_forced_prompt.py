"""team-v1.1 (2026-12-09): the forced arm's action prompt offers no "skip" reply.

The D2 detector smoke on team-v1 showed the 7B answering {"action": "skip"} in 6 of 10 forced cases: the prompt
offered skip and only an appended sentence said to use the tool. The forced arm now gets its own template with the
tool form only; the selective arm keeps both choices; a skip that still comes back is recorded as declined."""
import json

from team_fixtures import REPO, make_bundle
from agent.team import helper
from agent.team.data import load_bundle
from agent.team.schema import project

PROTO = json.loads((REPO / 'configs/team/protocol_v1.json').read_text())
CFG = {d: json.loads((REPO / f'configs/team/{f}.json').read_text())
       for d, f in (('d2', 'd2_vsr'), ('d4', 'd4_detail'), ('d1', 'd1_video'))}


def _pin(tmp_path, domain):
    b = make_bundle(tmp_path / domain, domain=domain, n_groups=1, q_per_group=1, kind='open')
    return project(load_bundle(b).items['dev'][0], b)


def test_forced_prompt_offers_only_the_tool(tmp_path):
    for d in ('d2', 'd4', 'd1'):
        cfg, pin = CFG[d], _pin(tmp_path, d)
        forced = helper.action_prompt(PROTO, cfg, pin, forced=True)
        free = helper.action_prompt(PROTO, cfg, pin)
        tool = cfg['tool']
        assert '"skip"' not in forced and f'"action": "{tool}"' in forced, d
        assert 'You must use the tool' in forced, d
        assert '"skip"' in free and f'"action": "{tool}"' in free and 'You must use the tool' not in free, d


def test_runner_sends_the_forced_template_and_records_a_skip_as_declined(tmp_path):
    from agent.team import artifacts, runner, worker
    from agent.team.fake_model import FakeHost
    seen = []

    class Spy(FakeHost):
        def call(self, op, **kw):
            if op == 'generate' and 'Reply with JSON only' in kw['prompt']:
                seen.append(kw['prompt'])
            return super().call(op, **kw)

    b = make_bundle(tmp_path / 'b', domain='d2', n_groups=1, q_per_group=1, kind='open')
    items = load_bundle(b).items['dev'][:1]
    spec = dict(x=1)
    run = artifacts.RunDir.create(str(tmp_path / 'runs'), 'r', dict(spec=spec, spec_id=artifacts.spec_digest(spec)))
    ledger = dict(gpu_seconds=0.0, max_gpu_minutes=1000, approvals=['t'])
    host = Spy(dict(action_text='{"action": "skip"}'))
    R = runner.Runner(run, 'r', items, ['note_forced_tool', 'note_selective'], CFG['d2'], PROTO, worker.InlineHost(host),
                      ledger, 'grounding_dino', b, runner.donor_map(items), str(tmp_path / 's'), 'development')
    R.execute()
    forced = [p for p in seen if 'You must use the tool' in p]
    free = [p for p in seen if 'You must use the tool' not in p]
    assert len(forced) == 1 and '"skip"' not in forced[0]
    assert len(free) == 1 and '"skip"' in free[0]
    rows = {r['arm']: r for r in R.build_rows()}
    assert rows['note_forced_tool']['action_reason'] == 'forced arm: helper declined the tool'
    assert rows['note_forced_tool']['fallback_used'] is True and rows['note_forced_tool']['status'] == 'ok'
