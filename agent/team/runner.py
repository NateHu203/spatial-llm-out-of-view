"""Run the requested arms for one attempt, in stages that keep one large model resident at a time.

Stages (all items per stage, so the 7B and the 3B are each loaded once):
    H1  helper (7B)  action JSON for tools that need generated arguments (forced: "you must use the tool"; selective:
                     free choice). Forced arms of argument-free tools (chart_table, timeline) skip H1 and are
                     dispatched directly (review v0.7 R09)
    T   tool         at most one call per (item, tool arm); CPU tools in this process, model ops in the worker
    H2  helper (7B)  notes (ordinary, from the tool observation, or the one charged fallback), 7B direct answer,
                     D1 facts-then-answer
    S   student (3B) answers: alone, with each note, with the donor's note (shuffled control)

Accounting (review v0.7 R03): every MODEL CALL is charged on its own, through BudgetHost: before the call a durable
in-flight marker is written to the ledger, progress ticks update it while the call runs, and the marker is replaced
by the charge when the call returns. A crash leaves the marker, and `approvals.reconcile` charges it on resume. Each
call's deadline is the remaining budget at that moment, so a second call in the same stage cannot reuse time the
first one spent.

Cost (review v0.7 R08): rows keep `cost_components` (load/switch vs inference vs tool time) separately from
`ms_total`, which is only this attempt's schedule-dependent allocation (protocol_v1.json "cost_convention").

Plain: every model call is recorded as it happens, so an interrupted attempt resumes exactly where it stopped and can
never get its time back. If the approved time runs out, or the model process has to be killed, the attempt stops
and is marked incomplete; finished rows stay as they are, and aborted rows count as wrong.
"""
import hashlib
import os
import time

from . import approvals, helper
from .errors import Stop, Terminal, WorkerAborted
from .executor import call_tool_once, needs_fallback, parse_action
from .schema import ARMS, TOOL_ARMS, ToolObservation, project
from .tools import get_tool

STAGES = ('H1', 'T', 'H2', 'S')
FORCED_SUFFIX = '\nYou must use the tool for this question.'
READINESS = ('production', 'candidate', 'fixture_only', 'failed', 'unavailable')
RUNNABLE = {'production': ('production',), 'candidate': ('production', 'candidate'),
            'development': ('production', 'candidate', 'fixture_only')}


def resolve_arms(cfg, requested, backend, readiness, code_status='candidate'):
    """-> (runnable arms, {arm: reason} unavailable). Unknown/not-applicable requests, unknown readiness states and an
    empty runnable set are errors (review v0.7 R05)."""
    applicable = [a for a in ARMS if cfg['arms'].get(a, 'not_applicable') != 'not_applicable']
    if requested == 'all':
        want = applicable
    elif requested == 'no_tool':
        want = [a for a in applicable if cfg['arms'][a] == 'applicable']
    elif requested == 'tool':
        want = [a for a in applicable if cfg['arms'][a] == 'tool']
    else:
        want = list(requested)
        bad = [a for a in want if a not in applicable]
        if bad:
            raise ValueError(f'arms {bad} are not applicable to domain {cfg["domain"]}')
    # readiness[backend] is either one state (meaning: BOTH tool arms passed with that backend) or a per-arm map
    # {arm: state} (v0.8 N6), so a smoke of one arm never promotes the other by implication
    flat = {f'{b}:{a}': s for b, v in readiness.items() for a, s in (v.items() if isinstance(v, dict) else [('*', v)])}
    unknown = {k: s for k, s in flat.items() if s not in READINESS}
    if unknown:
        raise ValueError(f'unknown readiness states {unknown}; allowed {READINESS}')
    unavailable = {}
    if any(cfg['arms'][a] == 'tool' for a in want):
        if backend not in cfg['backends']:
            raise ValueError(f'backend {backend!r} is not one of {cfg["backends"]} for {cfg["domain"]}')
        v = readiness.get(backend, 'unavailable')
        for a in want:
            if cfg['arms'][a] == 'tool':
                state = v.get(a, 'unavailable') if isinstance(v, dict) else v
                if state not in RUNNABLE[code_status]:
                    unavailable[a] = f'{a} with backend {backend} is {state!r}; a {code_status} run needs one of {RUNNABLE[code_status]}'
    arms = [a for a in want if a not in unavailable]
    if not arms:
        raise ValueError(f'no runnable arms ({unavailable or "nothing requested"})')
    return arms, unavailable


def donor_map(items):
    """Shuffled-note donors: same split, different media group, chosen by hash (never by label). Frozen per attempt."""
    out = {}
    for it in items:
        cands = sorted((x for x in items if x.split == it.split and x.group_id != it.group_id),
                       key=lambda x: hashlib.sha256(f'donor|{it.item_id}|{x.item_id}'.encode()).hexdigest())
        out[it.item_id] = cands[0].item_id if cands else None
    return out


class BudgetHost:
    """Wraps the worker: per-call deadline = remaining budget; durable in-flight marker; per-call charge; op log."""

    def __init__(self, host, runner, tick_s=5.0):
        self.host, self.runner, self.tick_s = host, runner, tick_s
        self.ops = []                                        # (op, role, wall_ms, load_ms, switch) of the current stage

    def call(self, op, **kw):
        R = self.runner
        ok, why = approvals.can_continue(R.ledger)
        if not ok:
            raise Stop(why)
        rem = approvals.remaining_seconds(R.ledger)
        approvals.begin_inflight(R.ledger, op, getattr(self.host, 'tail_s', 0.0) + self.tick_s); R.run.save_ledger(R.ledger)

        def tick(elapsed):
            approvals.tick_inflight(R.ledger, elapsed); R.run.save_ledger(R.ledger)
        t0 = R.clock()
        try:
            r = self.host.call(op, deadline_s=min(R.per_call_s, rem), on_tick=tick, tick_s=self.tick_s, **kw)
        finally:
            approvals.end_inflight(R.ledger, R.clock() - t0); R.run.save_ledger(R.ledger)
        rec = dict(op=op, role=kw.get('role'), wall_ms=1000 * (R.clock() - t0), load_ms=float(r.get('load_ms') or 0.0),
                   switch=bool(r.get('switch')))
        for k in ('max_pixels', 'visual_grid', 'visual_tokens', 'processed_pixels', 'max_patches'):
            if k in r:
                rec[k] = r[k]                     # the visual input the model actually received (review v1.1 U1)
        self.ops.append(rec)
        return r


class Runner:
    def __init__(self, run, run_id, items, arms, cfg, proto, host, ledger, backend, bundle_root, donors, scratch_dir,
                 code_status, per_call_s=600.0, clock=time.perf_counter):
        self.run, self.run_id, self.items, self.arms = run, run_id, items, arms
        self.cfg, self.proto, self.backend, self.root = cfg, proto, backend, bundle_root
        self.ledger, self.donors, self.scratch, self.code_status = ledger, donors, scratch_dir, code_status
        self.per_call_s, self.clock = per_call_s, clock
        self.host = BudgetHost(host, self)
        self.pins = {it.item_id: project(it, bundle_root) for it in items}
        self.mp = proto['budgets']['max_pixels'].get(cfg['domain'])
        self.video = cfg['domain'] == 'd1'
        self.tool = get_tool(cfg['tool']) if any(a in TOOL_ARMS for a in arms) else None

    # ---------------------------------------------------------------- bookkeeping
    def _step(self, stage, it, arm, fn):
        key = (it.item_id, arm, stage)
        if self.run.get('stage', key) is not None:
            return                                           # resume: already done
        self.host.ops = []
        t0 = self.clock()
        try:
            rec = fn()
            rec.setdefault('status', 'ok')
        except WorkerAborted as e:
            self.run.put('stage', key, dict(status='aborted', reason=str(e), ms=1000 * (self.clock() - t0), ops=self.host.ops))
            raise Stop(f'worker aborted: {e}')
        except Stop:
            raise
        except Terminal as e:                                # e.g. model assets changed since approval (v0.8 N2)
            self.run.put('stage', key, dict(status='aborted', reason=str(e), ms=1000 * (self.clock() - t0), ops=self.host.ops))
            raise Stop(f'provenance: {e}')
        except RuntimeError as e:                            # a model error: this (item, arm) fails, the run goes on
            rec = dict(status='failed', reason=str(e)[:500])
        rec['ms'] = 1000 * (self.clock() - t0)
        rec['ops'] = self.host.ops
        self.run.put('stage', key, rec)

    def _get(self, it, arm, stage):
        return self.run.get('stage', (it.item_id, arm, stage))

    # ---------------------------------------------------------------- model calls
    def _gen(self, prompt, images, max_new, prefill=''):
        return self.host.call('generate', role='helper', images=list(images), prompt=prompt, max_new=max_new,
                              prefill=prefill, as_video=self.video, max_pixels=self.mp)

    def _answer(self, role, pin, prompt, images=None):
        return self.host.call('answer', role=role, kind=pin.kind, images=list(images or pin.media_paths), prompt=prompt,
                              n_options=len(pin.options), as_video=self.video, max_pixels=self.mp)

    # ---------------------------------------------------------------- stages
    def _direct_forced(self, arm):
        return arm == 'note_forced_tool' and not self.tool.NEEDS_ARGUMENTS

    def _h1(self, it, arm):
        if self._direct_forced(arm):
            return dict(action=dict(action=self.cfg['tool'], arguments={}), action_valid=True, action_reason='',
                        action_tokens=0, forced_dispatched=True)
        pin = self.pins[it.item_id]
        prompt = helper.action_prompt(self.proto, self.cfg, pin) + (FORCED_SUFFIX if arm == 'note_forced_tool' else '')
        r = self._gen(prompt, pin.media_paths, self.proto['generation']['action_max_new'])
        act, why = parse_action(r['text'], self.cfg['tool'])
        out = dict(action=act, action_valid=act is not None, action_reason=why, action_tokens=r['n_tok'], forced_dispatched=False)
        if arm == 'note_forced_tool' and act is not None and act['action'] == 'skip':
            out.update(action=None, action_valid=False, action_reason='forced arm: helper declined the tool')
        return out

    def table_budget(self):
        """Transcription settings shared by the tool stage and the fidelity diagnostic (review v1.1 U1)."""
        return dict(model_max_pixels=self.mp, table_max_new=self.proto['generation']['table_max_new'])

    def _t(self, it, arm):
        a = self._get(it, arm, 'H1')
        if a['status'] != 'ok' or not a.get('action') or a['action']['action'] == 'skip':
            return dict(tool_used=False, observation=None)
        budget = dict(self.table_budget(), scratch_dir=self.scratch, artifact_tag=arm,
                      crop_max_pixels=self.proto['budgets']['crop_max_pixels'],
                      frame_ids=[m.id for m in it.media if it.cutoff_ms is None or m.timestamp_ms is None
                                 or m.timestamp_ms <= it.cutoff_ms])
        obs = call_tool_once(self.cfg['tool'], self.backend, a['action']['arguments'], self.pins[it.item_id],
                             self.host, budget, it.item_id)
        return dict(tool_used=True, observation=obs.to_dict())

    def _crop_ok(self, o):
        """The crop file must still be the one this observation produced (immutable evidence, v0.7 R07)."""
        p, h = o.evidence.get('crop_path'), o.evidence.get('crop_sha256')
        if not (p and h and os.path.exists(p)):
            return False
        return hashlib.sha256(open(p, 'rb').read()).hexdigest() == h

    def _h2(self, it, arm):
        pin = self.pins[it.item_id]; g = self.proto['generation']
        if arm == '7b_direct':
            r = self._answer('helper', pin, helper.question_block(self.proto, pin))
            return dict(pred=r['pred'], final=True)
        if arm == 'd1_7b_facts_then_7b_answer':
            f = self._gen(helper.facts_prompts(self.proto, self.cfg, pin), pin.media_paths, g['note_max_new'])
            r = self._answer('helper', pin, helper.facts_prompts(self.proto, self.cfg, pin, f['text']))
            return dict(pred=r['pred'], facts=f['text'], note_tokens=f['n_tok'], final=True)
        if arm == 'note_skip':
            r = self._gen(helper.note_prompt(self.proto, self.cfg, pin), pin.media_paths, g['note_max_new'], g['note_prefill'])
            return dict(note=r['text'], note_tokens=r['n_tok'], cap_hit=r.get('cap_hit', False), fallback_used=False)
        if arm in TOOL_ARMS:
            a = self._get(it, arm, 'H1') or {}
            t = self._get(it, arm, 'T')
            obs = (t or {}).get('observation')
            o = ToolObservation(**obs) if obs else None
            if o is not None and self.cfg['tool'] == 'crop' and o.status == 'ok' and not self._crop_ok(o):
                raise RuntimeError('crop artifact changed or missing since the tool ran')
            if t and t.get('tool_used') and not needs_fallback(o):
                images = list(pin.media_paths) + ([o.evidence['crop_path']] if self.cfg['tool'] == 'crop' else [])
                prompt = helper.tool_note_prompt(self.proto, self.cfg, pin, helper.observation_text(self.proto, self.cfg, o))
                r = self._gen(prompt, images, g['note_max_new'], g['note_prefill'])
                return dict(note=r['text'], note_tokens=r['n_tok'], cap_hit=r.get('cap_hit', False), fallback_used=False,
                            tool_status='ok')
            # selective chose skip -> ordinary note (not a fallback). Otherwise (invalid action on a forced arm, or a
            # tool result that is not ok) -> ONE charged fallback to the ordinary note, recorded as such (v0.7 R09)
            chose_skip = arm == 'note_selective' and a.get('action_valid') and (a.get('action') or {}).get('action') == 'skip'
            r = self._gen(helper.note_prompt(self.proto, self.cfg, pin), pin.media_paths, g['note_max_new'], g['note_prefill'])
            status = 'skipped' if chose_skip else ('action_error' if a.get('status') == 'failed' else
                                                   'invalid_action' if not a.get('action_valid') else (o.status if o else 'failed'))
            return dict(note=r['text'], note_tokens=r['n_tok'], cap_hit=r.get('cap_hit', False),
                        fallback_used=not chose_skip, tool_status=status)
        return dict(skipped_stage=True)

    def _s(self, it, arm):
        pin = self.pins[it.item_id]
        if arm == '3b_direct':
            return dict(pred=self._answer('student', pin, helper.question_block(self.proto, pin))['pred'])
        if arm in ('7b_direct', 'd1_7b_facts_then_7b_answer'):
            return dict(skipped_stage=True)
        src_item, src_arm = (self.donors[it.item_id], 'note_skip') if arm == 'note_shuffled' else (it.item_id, arm)
        if src_item is None:
            raise RuntimeError('no shuffled-note donor (single media group in split)')
        h2 = self.run.get('stage', (src_item, src_arm, 'H2'))
        if not h2 or h2.get('status') != 'ok':
            raise RuntimeError(f'note unavailable ({src_item}/{src_arm})')
        r = self._answer('student', pin, helper.with_note(self.proto, pin, h2['note']))
        return dict(pred=r['pred'], donor=src_item if arm == 'note_shuffled' else None)

    # ---------------------------------------------------------------- driver
    def stage_arms(self, stage):
        tool = [a for a in self.arms if a in TOOL_ARMS]
        if stage in ('H1', 'T'):
            return tool
        if stage == 'H2':
            need = [a for a in self.arms if a in ('note_skip', '7b_direct', 'd1_7b_facts_then_7b_answer')] + tool
            if 'note_shuffled' in self.arms and 'note_skip' not in need:
                need.insert(0, 'note_skip')                      # donors' notes
            return need
        return [a for a in self.arms if a not in ('7b_direct', 'd1_7b_facts_then_7b_answer')]

    def execute(self):
        """-> 'complete' or raises Stop (attempt incomplete). Rows are built by build_rows()."""
        fns = dict(H1=self._h1, T=self._t, H2=self._h2, S=self._s)
        for stage in STAGES:
            for it in self.items:
                for arm in self.stage_arms(stage):
                    self._step(stage, it, arm, lambda it=it, arm=arm, f=fns[stage]: f(it, arm))
        return 'complete'

    @staticmethod
    def _components(recs):
        c = dict(load_ms=0.0, switches=0, inference_ms=0.0, tool_ms=0.0, fallback_ms=0.0)
        for s, r in recs.items():
            if not r:
                continue
            for o in r.get('ops') or []:
                c['load_ms'] += o['load_ms']; c['switches'] += int(o['switch'])
                inf = max(0.0, o['wall_ms'] - o['load_ms'])
                if s == 'T':
                    c['tool_ms'] += inf
                elif s == 'H2' and r.get('fallback_used'):
                    c['fallback_ms'] += inf
                else:
                    c['inference_ms'] += inf
        return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in c.items()}

    def build_rows(self):
        rows = []
        for it in self.items:
            for arm in self.arms:
                recs = {s: self._get(it, arm, s) for s in STAGES}
                own = dict(recs)
                if arm == 'note_shuffled':
                    recs['H2'] = self.run.get('stage', (self.donors.get(it.item_id), 'note_skip', 'H2'))
                    own['H2'] = None                             # the donor's note cost is not this arm's cost
                done = [r for r in recs.values() if r]
                final = recs['H2'] if arm in ('7b_direct', 'd1_7b_facts_then_7b_answer') else recs['S']
                # Outcome policy (review v1.1 U2): the arms are evaluated as SYSTEMS WITH THEIR DECLARED FALLBACK. A row
                # is scored whenever its final answer stage completed, wherever an earlier recoverable error happened
                # (action generation, tool, note): the fallback's answer counts, as it already did for a malformed
                # action or a tool error. Aborted stages (worker/budget/provenance) still mark the row aborted; a
                # failed or missing final stage scores 0.
                if any(r.get('status') == 'aborted' for r in done) or final is None:
                    status = 'aborted'                           # stopped, or never reached
                elif final.get('status') == 'failed':
                    status = 'failed'
                else:
                    status = 'ok'
                recovered = [dict(stage=s, reason=str(recs[s].get('reason', ''))[:200]) for s in STAGES
                             if recs[s] and recs[s].get('status') == 'failed' and recs[s] is not final]
                h1, t, h2 = recs['H1'] or {}, recs['T'] or {}, recs['H2'] or {}
                h1_failed = h1.get('status') == 'failed'
                rows.append(dict(
                    run_id=self.run_id, item_id=it.item_id, group_id=it.group_id, split=it.split, route='focused', arm=arm,
                    status=status, pred=(final or {}).get('pred') if status == 'ok' else None, evidence='deployable',
                    media_sha256=[m.sha256 for m in it.media],
                    tool_used=bool(t.get('tool_used')), tool_status=h2.get('tool_status') if arm in TOOL_ARMS else None,
                    action_valid=(False if h1_failed else h1.get('action_valid')) if arm in TOOL_ARMS else None,
                    action_reason=(f"action error: {h1.get('reason', '')}"[:300] if h1_failed else h1.get('action_reason'))
                    if arm in TOOL_ARMS else None,
                    recovered_errors=recovered,
                    forced_dispatched=h1.get('forced_dispatched') if arm in TOOL_ARMS else None,
                    fallback_used=bool(h2.get('fallback_used')) if arm != 'note_shuffled' else False,
                    action_tokens=h1.get('action_tokens'), note_tokens=h2.get('note_tokens'), cap_hit=bool(h2.get('cap_hit')),
                    stage_ms={s: round(recs[s]['ms'], 1) for s in STAGES if recs[s] and 'ms' in recs[s]},
                    ms_total=round(sum(r.get('ms', 0.0) for r in own.values() if r), 1),
                    cost_components=self._components(own), code_status=self.code_status))
        return rows


class FidelityRunner(Runner):
    """D3 table-fidelity diagnostic through the SAME attempt/budget/resume machinery (review v0.7 R02).

    One question per chart (selected by the CLI). The tool never sees the gold table; after the tool calls, the parent
    compares each extracted table with the gold CSV from the scorer-side labels and writes fidelity.json.
    """

    def __init__(self, run, run_id, items, cfg, proto, host, ledger, backend, bundle_root, scratch_dir, code_status,
                 per_call_s=600.0, clock=time.perf_counter):
        super().__init__(run, run_id, items, [], cfg, proto, host, ledger, backend, bundle_root, {}, scratch_dir,
                         code_status, per_call_s, clock)
        self.tool = get_tool('chart_table')

    def execute(self):
        def fn(it):
            # same transcription settings as the adoption runs' tool stage (review v1.1 U1)
            obs = call_tool_once('chart_table', self.backend, {}, self.pins[it.item_id], self.host,
                                 self.table_budget(), it.item_id)
            return dict(observation=obs.to_dict())
        for it in self.items:
            self._step('T', it, 'table_fidelity', lambda it=it: fn(it))
        return 'complete'

    def build_rows(self):
        from .data import load_bundle
        from .tools.chart_table import fidelity
        b = load_bundle(self.root, splits=[self.items[0].split], with_labels=True)
        out = []
        from .tools.chart_table import fidelity as _f
        for it in self.items:
            rec = self._get(it, 'table_fidelity', 'T')
            if not rec or rec.get('status') != 'ok':                # failed/aborted charts stay in the denominator
                gold = b.labels[it.item_id].extra.get('gold_table', '') if it.item_id in b.labels else ''
                z = _f('', gold)                                        # unparsed -> 0 matched of the gold cells
                out.append(dict(item_id=it.item_id, group_id=it.group_id, status=(rec or {}).get('status', 'aborted'),
                                **{k: z[k] for k in ('numeric_cells', 'matched_5pct', 'match_rate')}))
                continue
            o = rec['observation']
            text = o['text'] if o['status'] == 'ok' else (o['evidence'].get('raw') or '')
            gold = b.labels[it.item_id].extra.get('gold_table', '') if it.item_id in b.labels else ''
            out.append(dict(item_id=it.item_id, group_id=it.group_id, status='ok', tool_status=o['status'], **fidelity(text, gold)))
        # PRIMARY statistic (review v1.0 T1): the equal-chart mean of match_rate over every selected chart with at least
        # one gold numeric cell; failed, aborted and unparsed charts count as 0. The pooled cell fraction is reported
        # as a secondary number only.
        rates = [x['match_rate'] for x in out if x.get('match_rate') is not None]
        cells = sum(x.get('numeric_cells') or 0 for x in out)
        summary = dict(backend=self.backend, charts=len(out), completed=sum(x['status'] == 'ok' for x in out),
                       parsed=sum(bool(x.get('parsed')) for x in out), charts_scored=len(rates),
                       mean_match_rate=(sum(rates) / len(rates)) if rates else None,
                       pooled_cell_rate=(sum(x.get('matched_5pct') or 0 for x in out) / cells) if cells else None,
                       primary='mean_match_rate (equal-chart mean; failures count 0)',
                       note='maximum one-to-one numeric matching; ignores row/series alignment (v0.7 section 5, v1.0 T1)')
        from .artifacts import write_json_atomic
        write_json_atomic(os.path.join(self.run.path, 'fidelity.json'), dict(summary=summary, charts=out))
        return []
