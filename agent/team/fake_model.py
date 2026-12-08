"""Deterministic fake model host for CPU tests (never production: every response carries production=False).

It implements the same operations as the real host (models.RealHost), so the runner, worker, executor and CLI can be
tested end to end without a GPU. Behaviour is a pure function of the inputs (hash-based), plus optional switches to
simulate a hang or a crash for the worker tests.
"""
import hashlib
import json
import os
import time

PRODUCTION = False
LARGE = ('student', 'helper')


def _h(*parts):
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest(), 16)


class FakeHost:
    def __init__(self, params=None):
        p = params or {}
        self.hang_on = p.get('hang_on')            # op name that sleeps forever (worker kill test)
        self.hang_s = p.get('hang_s', 3600)
        self.crash_on = p.get('crash_on')          # op name that raises
        self.select_tool_rate = p.get('select_tool_rate', 0.5)
        self.tool_args = p.get('tool_args', {})
        self.table_text = p.get('table_text', 'Year | A | B <0x0A> 2019 | 10 | 20 <0x0A> 2020 | 12 | 25')
        self.fixtures = p.get('fixtures', {})      # item_id -> timeline events
        self.load_ms = p.get('load_ms', 5.0)
        self.tool_args_forced = p.get('tool_args_forced')      # different arguments when the tool is forced
        self.action_text = p.get('action_text')                # e.g. malformed JSON for every action
        self.slow_on, self.slow_s = p.get('slow_on'), p.get('slow_s', 0.0)
        self.interrupt_on = p.get('interrupt_on')              # raise KeyboardInterrupt (simulated parent crash)
        self.provenance_on = p.get('provenance_on')            # raise ModelAssetError (assets changed before a load)
        self.n_calls = 0
        if p.get('init_sleep'):
            time.sleep(p['init_sleep'])                        # slow startup (cancellation tests)
        self.resident = None
        self.calls = []

    def _use(self, role):
        out = dict(load_ms=0.0, switch=False)
        if role in LARGE and self.resident != role:
            out = dict(load_ms=self.load_ms, switch=self.resident is not None)
            self.resident = role
        return out

    def call(self, op, **kw):
        self.calls.append(op); self.n_calls += 1
        if op == self.slow_on:
            time.sleep(self.slow_s)
        if op == self.interrupt_on:
            raise KeyboardInterrupt(f'simulated interruption in {op}')
        if op == self.provenance_on:
            from .models import ModelAssetError
            raise ModelAssetError(f'fake: assets changed before {op}')
        if op == self.hang_on:
            time.sleep(self.hang_s)
        if op == self.crash_on:
            raise RuntimeError(f'fake crash in {op}')
        fn = getattr(self, f'op_{op}', None)
        if fn is None:
            raise ValueError(f'unknown op {op!r}')
        r = fn(**kw)
        r.setdefault('production', PRODUCTION)
        return r

    def op_generate(self, role, images, prompt, max_new, prefill='', as_video=False, **kw):
        res = self._use(role)
        k = _h(role, prompt, *images)
        if 'Reply with JSON only' in prompt:
            tool = prompt.split('"action": "')[-1].split('"')[0] if '"action": "' in prompt else ''
            forced = 'You must use the tool' in prompt
            use = (forced or (k % 1000) / 1000.0 < self.select_tool_rate) and tool and tool != 'skip'
            args = (self.tool_args_forced if forced and self.tool_args_forced is not None else self.tool_args).get(tool, {})
            text = json.dumps({'action': tool, 'arguments': args}) if use else '{"action": "skip"}'
            if self.action_text is not None:
                text = self.action_text
        elif 'Transcribe the data table' in prompt:
            text = self.table_text.replace(' <0x0A> ', '\n')
        else:
            text = (prefill + f' fake fact {k % 97}.').strip()
        n = min(max_new, len(text.split()))
        return dict(text=text, n_tok=n, cap_hit=n >= max_new, max_pixels=kw.get('max_pixels'), **res)

    def op_answer(self, role, kind, images, prompt, n_options=0, as_video=False, **kw):
        res = self._use(role)
        k = _h(role, prompt, *images)
        if kind == 'yn':
            pred = k % 2
        elif kind == 'mc':
            pred = k % max(2, n_options)
        else:
            pred = str(k % 5)
        return dict(pred=pred, conf=0.5, max_pixels=kw.get('max_pixels'), **res)

    def op_deplot_table(self, image, prompt, max_new):
        return dict(text=self.table_text, load_ms=0.0, switch=False)

    def op_detect(self, image, labels):
        boxes = {lab: [(0.9, [10 + 50 * i, 10, 40 + 50 * i, 40])] for i, lab in enumerate(labels)}
        return dict(boxes=boxes, image_wh=[200, 100], load_ms=0.0, switch=False)

    def op_image_geometry(self, image, max_pixels=None):
        from PIL import Image
        from .tools.crop import smart_resize
        w, h = Image.open(image).size
        rh, rw = smart_resize(h, w, max_pixels=max_pixels or 14 * 14 * 4 * 1280)
        return dict(orig_wh=[w, h], resized_wh=[rw, rh], load_ms=0.0, switch=False)

    def op_timeline_fixture(self, item_id):
        return dict(events=self.fixtures.get(item_id, []), load_ms=0.0, switch=False)

    def op_ping(self):
        return dict(pid=os.getpid(), load_ms=0.0, switch=False)
