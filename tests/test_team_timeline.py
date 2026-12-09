"""timeline tool (owner: nate; scaffold). Future-frame invariance, ordering, frame citation, fixture never production."""
import json

from team_fixtures import REPO
from agent.team.schema import PolicyInput, ToolRequest
from agent.team.tools import timeline as tl

F = json.loads((REPO / 'tests/fixtures/team/timeline/events_cups.json').read_text())


class Host:
    def __init__(self, events):
        self.events = events

    def call(self, op, **kw):
        assert op == 'timeline_fixture'
        return dict(events=self.events)


def _run(events, frames=('f0', 'f1', 'f2'), cutoff=F['cutoff_ms']):
    pin = PolicyInput('vid-1', 'd1', 'mc', 'Where is the ball?', ('A', 'B'), ('x',), cutoff)
    return tl.run(ToolRequest('vid-1', 'timeline', tl.VERSION, {}, dict(backend='fixture', frame_ids=list(frames))), pin, Host(events))


def test_cutoff_order_and_production_flag():
    obs = _run(F['events'])
    assert obs.status == 'ok' and obs.production is False                       # fixture backend
    assert [e['frame_id'] for e in obs.evidence['events']] == ['f0', 'f1', 'f2']  # f3 is after the cut
    assert obs.evidence['events'][2]['observed'] is False and '(inferred)' in obs.text
    changed = [dict(e) for e in F['events']]; changed[3]['event'] = 'something else entirely'
    assert _run(changed).to_dict() == obs.to_dict()                              # future frames change nothing


def test_invalid_and_unknown():
    swapped = [F['events'][1], F['events'][0]]
    assert _run(swapped).status == 'invalid'                                     # out of order
    assert _run([dict(F['events'][0], frame_id='zz')]).status == 'invalid'       # cites an unavailable frame
    assert _run([]).status == 'unknown'                                          # insufficient evidence
    assert _run(F['events'], frames=()).status == 'invalid'
