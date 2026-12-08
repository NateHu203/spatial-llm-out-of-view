"""D2 spatial-relation tool (owner: Nate; starter written centrally). Detector boxes + geometry; no depth model.

Plain: a detector finds the two named objects; the tool says whether one is left of / right of / above / below the
other. If an object is missing, appears several times with similar confidence, or the two are too close to call, the
answer is "unknown" rather than a guess. The historical detector+depth note hurt the small model (E6a), so this
detector-only version must be remeasured before any training (docs/gates/team_tool_pilot_v1.md).
"""
from ..schema import ToolObservation
from .base import fail

NAME = 'spatial'
VERSION = 'spatial-v1'
NEEDS_ARGUMENTS = True   # forced arm: arguments come from the helper; invalid ones are a recorded intervention failure (v0.7 R09)
BACKENDS = {'grounding_dino': dict(production=True, needs=['detector'])}
RELATIONS = ('left_of', 'right_of', 'above', 'below')
AMBIGUOUS_GAP = 0.10     # second candidate within 0.10 of the best score -> ambiguous
MIN_SEPARATION = 0.03    # centres closer than 3% of the image side -> too close to call


def best_box(cands):
    """cands: [(score, [x1,y1,x2,y2]), ...] -> (box, reason)."""
    if not cands:
        return None, 'not found'
    c = sorted(cands, key=lambda x: -x[0])
    if len(c) > 1 and c[0][0] - c[1][0] < AMBIGUOUS_GAP:
        return None, 'several candidates'
    return c[0][1], ''


def relation(boxes_a, boxes_b, rel, image_wh):
    """-> ('true' | 'false' | None, reason)."""
    if rel not in RELATIONS:
        return None, f'unsupported relation {rel!r}'
    a, ra = best_box(boxes_a)
    b, rb = best_box(boxes_b)
    if a is None or b is None:
        return None, f'object a: {ra or "ok"}; object b: {rb or "ok"}'
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    W, H = image_wh
    if rel in ('left_of', 'right_of'):
        d = (bx - ax) / W
        if abs(d) < MIN_SEPARATION:
            return None, 'too close horizontally'
        return ('true' if (d > 0) == (rel == 'left_of') else 'false'), ''
    d = (by - ay) / H
    if abs(d) < MIN_SEPARATION:
        return None, 'too close vertically'
    return ('true' if (d > 0) == (rel == 'above') else 'false'), ''


def run(request, inputs, host):
    args = request.arguments or {}
    a, b, rel = args.get('object_a'), args.get('object_b'), args.get('relation')
    if not (isinstance(a, str) and isinstance(b, str) and a.strip() and b.strip()):
        return fail('invalid', 'object_a and object_b must be non-empty strings', 'grounding_dino', VERSION)
    if rel not in RELATIONS:
        return fail('invalid', f'relation must be one of {RELATIONS}', 'grounding_dino', VERSION)
    if len(inputs.media_paths) != 1:
        return fail('invalid', 'spatial needs exactly one image', 'grounding_dino', VERSION)
    det = host.call('detect', image=inputs.media_paths[0], labels=[a, b])
    verdict, why = relation(det['boxes'].get(a, []), det['boxes'].get(b, []), rel, det['image_wh'])
    if verdict is None:
        return fail('unknown', why, 'grounding_dino', VERSION, boxes=det['boxes'])
    text = f'{a} is {"" if verdict == "true" else "not "}{rel.replace("_", " ")} {b} (from detected box centres)'
    return ToolObservation(status='ok', evidence=dict(verdict=verdict, boxes=det['boxes']), text=text,
                           backend='grounding_dino', tool_version=VERSION, production=True)
