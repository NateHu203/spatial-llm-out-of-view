"""spatial tool (owner: nate; starter cases). Missing, ambiguous, too close, and plain relations."""
import json

from team_fixtures import REPO
from agent.team.tools import spatial as sp

F = json.loads((REPO / 'tests/fixtures/team/spatial/boxes.json').read_text())


def test_relations():
    wh = F['image_wh']
    assert sp.relation(F['cup'], F['plate'], 'left_of', wh) == ('true', '')
    assert sp.relation(F['cup'], F['plate'], 'right_of', wh) == ('false', '')
    assert sp.relation(F['plate'], F['cup'], 'left_of', wh) == ('false', '')
    assert sp.relation([], F['plate'], 'left_of', wh)[0] is None                        # missing
    assert sp.relation(F['two_mugs'], F['plate'], 'left_of', wh)[0] is None             # ambiguous
    assert sp.relation(F['cup'], [[0.9, [12, 50, 42, 80]]], 'left_of', wh)[0] is None   # too close horizontally
    assert sp.relation(F['cup'], [[0.9, [12, 50, 42, 80]]], 'above', wh) == ('true', '')
    assert sp.relation(F['cup'], F['plate'], 'behind', wh)[0] is None                   # unsupported (no depth)
