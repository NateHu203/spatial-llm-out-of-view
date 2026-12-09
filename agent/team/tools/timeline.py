"""D1 timeline tool (owner: Nate). R0 ships the API and a FIXTURE backend only; Nate adds the production backend.

API (plan_Nate.md section 4):
    input   PolicyInput (frames up to the cut only; later frames are removed by schema.project), arguments
            {"query": "<object to follow>"} (optional), budget (max events, max model calls)
    output  ToolObservation: status ok | unknown (insufficient evidence) | invalid | failed;
            evidence.events = [{"t_ms", "frame_id", "event", "objects", "observed": bool}] in time order;
            inferred events are marked observed=False; every event cites a frame at or before the cut.

Plain: the tool lists, in order, what happens in the video up to the moment the question is asked. The fixture
version replays events written in a test file; it exists so everyone can build against the interface, and it can
never produce a production result.
"""
from ..schema import ToolObservation
from .base import check_backend, fail

NAME = 'timeline'
VERSION = 'timeline-v0-fixture'
NEEDS_ARGUMENTS = False   # forced arm: dispatch directly with {} (v0.7 R09)
BACKENDS = {'fixture': dict(production=False, needs=[])}   # Nate: add {'<name>': dict(production=True, needs=[...])}
MAX_EVENTS = 24


def validate_events(events, cutoff_ms, frame_ids):
    """Events must be ordered, at or before the cut, and cite an available frame."""
    out, last = [], -1.0
    for e in events:
        t = float(e['t_ms'])
        if cutoff_ms is not None and t > cutoff_ms:
            continue                                        # never use information after the cut
        if t < last:
            return None, 'events out of time order'
        if e.get('frame_id') not in frame_ids:
            return None, f'event cites unavailable frame {e.get("frame_id")!r}'
        last = t
        out.append(dict(t_ms=t, frame_id=e['frame_id'], event=str(e['event']), objects=list(e.get('objects', [])),
                        observed=bool(e.get('observed', True))))
    return out, ''


def render(events):
    return '\n'.join(f'{e["t_ms"] / 1000:.1f}s: {e["event"]}{"" if e["observed"] else " (inferred)"}' for e in events)


def run(request, inputs, host):
    import sys
    backend = request.budget.get('backend', 'fixture')
    spec = check_backend(sys.modules[__name__], backend)
    frames = request.budget.get('frame_ids') or []
    if not frames:
        return fail('invalid', 'no frames before the cut', backend, VERSION, spec['production'])
    if backend == 'fixture':
        raw = host.call('timeline_fixture', item_id=request.item_id)
    else:   # pragma: no cover - production backends are added by the owner
        return fail('failed', f'backend {backend} not implemented', backend, VERSION, False)
    events, why = validate_events(raw.get('events', []), inputs.cutoff_ms, set(frames))
    if events is None:
        return fail('invalid', why, backend, VERSION, spec['production'])
    if not events:
        return fail('unknown', 'insufficient evidence: no event before the cut', backend, VERSION, spec['production'])
    events = events[:request.budget.get('max_events', MAX_EVENTS)]
    return ToolObservation(status='ok', evidence=dict(events=events), text=render(events), backend=backend,
                           tool_version=VERSION, production=spec['production'])
