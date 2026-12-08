"""Stage timing with an injectable clock (pure). Model loads and switches are their own stages, so they are charged.

Plain: every step of answering (loading a model, switching models, the tool, writing the note, the small model's
answer, a fallback) gets its own stopwatch reading. Totals and p50/p95 come from those readings.
"""
import time
from contextlib import contextmanager

STAGES = ('load', 'switch', 'action', 'tool', 'note', 'answer', 'fallback', 'other')


class StageTimer:
    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.records = []

    @contextmanager
    def stage(self, name, **meta):
        if name not in STAGES:
            raise ValueError(f'unknown stage {name!r}')
        t0 = self.clock()
        try:
            yield
        finally:
            self.records.append(dict(stage=name, ms=1000.0 * (self.clock() - t0), **meta))

    def add(self, name, ms, **meta):
        if name not in STAGES:
            raise ValueError(f'unknown stage {name!r}')
        self.records.append(dict(stage=name, ms=float(ms), **meta))

    def total_ms(self, item_id=None):
        return sum(r['ms'] for r in self.records if item_id is None or r.get('item_id') == item_id)

    def by_stage(self):
        out = {}
        for r in self.records:
            out[r['stage']] = out.get(r['stage'], 0.0) + r['ms']
        return out


def percentile(xs, q):
    """Linear-interpolation percentile (numpy's default), pure Python."""
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(per_item_ms):
    v = list(per_item_ms)
    return dict(n=len(v), p50=percentile(v, 50), p95=percentile(v, 95), mean=(sum(v) / len(v)) if v else None)
