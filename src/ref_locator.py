"""Which step does the small model get wrong? Split the question, compare step answers with a reference model. (no GPU)

Plain: E6e split each question into small steps and helped the step the small model was least sure of; that was no
better than a random step. Here the step is chosen another way: a reference model answers every step too, and the
step to help is the first one where the small model's answer differs from the reference's. Nothing here is designed
for one kind of question: the split, the comparison and the note are the same code for video, photos and charts.

Technical:
  items    results/strong_model_pilot/items_<d>_first100.json (the first 100 E6a scoring items of each set)
  small    hosted Qwen3-VL-8B (OpenAI-compatible endpoint); stands in for the 3B, which needs a GPU
  ref      Claude Sonnet through `claude -p` (api_twin_eval.ask_claude_cli)
  split    ref sees the media and the question (E6e's split prompt and examples, copied from e6e.py): 2-4 steps
  steps    small answers each step in its own call (media + the step, at most 15 words); ref answers all steps in one
           call (media + the steps; it does not see the main question, the options or the small model's answers)
  judge    ref, text only: for each step, does the small model's answer agree with the reference's? SAME / DIFFERENT
  read     small answers the main question with the media and a note about ONE step, for every step of the question:
             "About this step: <step> A larger model answered: <ref's answer>."
           plus `all` (every step in one note) and `shuf` (the chosen step's note of another question, control)
  policies, computed from those answers with no further calls:
    method      the first DIFFERENT step; if every step is SAME, no help (the small model's own answer)
    random      a step drawn at random: the mean over the question's steps
    same        the first SAME step (control: help where the small model was already right); no help if none
    oracle      the best single step, or no help: right if any of them is right
Reading, fixed before the run:
  - the locator works if (method - random) has a 95% lower bound above 0;
  - the method helps if (method - none) and (method - shuf) both have a lower bound above 0;
  - reported beside them: the AUC of DIFFERENT for "this step's note changed a wrong answer into a right one", and
    how often a chosen step's reference answer contains the text of an option (it then carries the answer itself).
  Ranges: paired bootstrap over videos or images, 10,000 resamples.
Commands (from src/, OPENROUTER_API_KEY set):
  python ref_locator.py all --domain d1 [--n 100]     # split, steps, judge, read, report (each also runs alone)
  python ref_locator.py report --domain d1
Outputs: <work>/pilot/<d>/ref_locator.json, ref_locator_report.md.
"""
import argparse, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

import strong_pilot as S
import notes_to_student as N

RES = N.RES
MEDIA = {'d1': 'video', 'd2': 'photo', 'd3': 'chart', 'd4': 'photo'}
NAMES = {'d1': 'Perception Test video (3 options, chance 33%)', 'd2': 'VSR photos (yes / no, chance 50%)',
         'd3': 'ChartQA charts (number within 5%)', 'd4': 'Visual CoT small details (exact match)'}
EXAMPLES = {   # copied from e6e.py (written from the question types only, 2026-11-29)
    'd1': [("Where is the ball at the end of the video?",
            ["Which container is the ball in at the start?", "Which containers are moved or swapped, and in what order?"]),
           ("Which cup hides the ball after the cups are shuffled?",
            ["Which cup is the ball put under?", "Which two cups are swapped first?", "Which two cups are swapped after that?"]),
           ("Is the toy still on the table at the end?",
            ["Where is the toy at the start?", "Does anyone pick up, cover or move the toy?"])],
    'd2': [("Statement: The cat is to the left of the dog.",
            ["Where is the cat in the photo?", "Where is the dog in the photo?"]),
           ("Statement: The car is behind the bench.",
            ["Where is the car in the photo?", "Where is the bench in the photo?", "Which of the two is closer to the camera?"]),
           ("Statement: The cup is inside the bag.",
            ["Where is the cup?", "Where is the bag, and is it open?"])],
    'd3': [("What is the difference between the highest and the lowest value of the blue bars?",
            ["What is the highest value among the blue bars?", "What is the lowest value among the blue bars?"]),
           ("What is the average of the values for 2018, 2019 and 2020?",
            ["What is the value for 2018?", "What is the value for 2019?", "What is the value for 2020?"]),
           ("In which year was the share of exports the largest?",
            ["Which line or bar shows the share of exports?", "What are its values in each year?"])],
    'd4': [("What color is the sign on the left?",
            ["Where is the sign on the left side of the photo?", "What is on or around that sign?"]),
           ("What brand is the laptop on the desk?",
            ["Where is the desk in the photo?", "Where is the laptop on it?", "What logo or text is on the laptop's lid?"]),
           ("What is written on the man's shirt?",
            ["Where is the man in the photo?", "Where on his shirt is there text or a logo?"])],
}
SYSTEM = 'You answer questions about pictures and videos briefly and exactly in the requested format.'


def lead(d):
    return 'These are 16 frames of a video, in order.\n' if d == 'd1' else ''


def split_prompt(d, it):   # e6e.split_prompt
    ex = '\n\n'.join(f"Question: {q}\n" + '\n'.join(f'{k + 1}. {s}' for k, s in enumerate(ss)) for q, ss in EXAMPLES[d])
    q = it['question'] if it['kind'] != 'yn' else f"Statement: {it['question']}"
    if it['kind'] == 'mc':
        q += '\nOptions: ' + '; '.join(f'({S.LET[k]}) {o}' for k, o in enumerate(it['options']))
    return (f"{lead(d)}Break a question about this {MEDIA[d]} into small steps. Write 2 to 4 short questions, one per line, that "
            f"are needed before the final answer. The last question must not ask for the final answer itself, and no question may "
            f"repeat or reword the question. Do not answer them.\n\nExamples:\n{ex}\n\nNow this {MEDIA[d]}.\n"
            f"Question: {q}")


def parse_split(raw, question):   # e6e.parse_split (a step that restates the main question is dropped)
    words = lambda s: set(S._norm(s).split())
    subs = []
    for line in raw.replace('*', '').splitlines():
        m = re.match(r'\s*\d+[.)]\s*(.+?\?)\s*$', line)
        if m:
            qw, sw = words(question), words(m.group(1))
            if not (S._norm(question) in S._norm(m.group(1)) or (qw and len(sw & qw) >= 0.9 * len(qw))):
                subs.append(m.group(1).strip())
    return subs[:4]


def step_prompt(d, q):
    return f"{lead(d)}Look at the {MEDIA[d]}.\nQuestion: {q}\nAnswer in at most 15 words."


def ref_steps_prompt(d, subs):
    return (f"{lead(d)}Look at the {MEDIA[d]}. Answer each question in at most 15 words. Write one line per question, starting with its "
            f"number, and nothing else.\n" + '\n'.join(f'{k + 1}. {s}' for k, s in enumerate(subs)))


def judge_prompt(d, subs, ref, small):
    body = '\n'.join(f'{k + 1}. Question: {s}\n   Reference answer: {ref[k]}\n   Second answer: {small[k]}' for k, s in enumerate(subs))
    return (f"Two models answered short questions about the same {MEDIA[d]}. You do not see it. For each numbered question, say whether "
            f"the second answer agrees with the reference answer on what the question asks. More or less detail is fine. A different "
            f"object, place, number, order, colour, or yes instead of no is a disagreement; so is 'cannot tell' against a definite "
            f"answer.\n\n{body}\n\nReply with one line per question and nothing else: '<number>: SAME' or '<number>: DIFFERENT'.")


def numbered(text, n):
    out = [None] * n
    for line in text.replace('*', '').splitlines():
        m = re.match(r'\s*(\d+)\s*[.):]\s*(.+?)\s*$', line)
        if m and 1 <= int(m.group(1)) <= n and out[int(m.group(1)) - 1] is None:
            out[int(m.group(1)) - 1] = m.group(2)
    return out


def step_note(sub, ans):
    return f"About this step: {sub} A larger model answered: {str(ans).rstrip('.')}."


def with_note(d, note, it):
    return f"{lead(d)}Note from a helper: {note}\n" + S.question_text(d, it)


def ask_small(a, key, imgs, text, max_tokens):
    """(reply, prompt tokens, written tokens) from the hosted model: images inline, then the text."""
    import urllib.error, urllib.request
    content = [{'type': 'image_url', 'image_url': {'url': f'data:{mt};base64,{b}'}} for mt, b in imgs] + [{'type': 'text', 'text': text}]
    body = dict(model=a.api_model, max_tokens=max_tokens, temperature=0, messages=[{'role': 'user', 'content': content}])
    req = urllib.request.Request(a.base_url.rstrip('/') + '/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                r = json.load(resp)
            u = r.get('usage') or {}
            return r['choices'][0]['message'].get('content') or '', u.get('prompt_tokens') or 0, u.get('completion_tokens') or 0
        except urllib.error.HTTPError as e:
            if e.code not in (408, 409, 429) and e.code < 500 or attempt == 5:
                raise RuntimeError(f'HTTP {e.code}: {e.read()[:300]!r}')
        except (OSError, KeyError, ValueError):
            if attempt == 5:
                raise RuntimeError('no usable reply')
        time.sleep(min(60, 2 ** attempt))


class Run:
    def __init__(self, a):
        self.a, self.d = a, a.domain
        self.its = json.load(open(os.path.join(RES, f'items_{self.d}_first100.json')))[:a.n]
        self.out = os.path.join(S.ddir(self.d), 'ref_locator.json')
        self.st = json.load(open(self.out)) if os.path.exists(self.out) else dict(rows={}, usd=0.0, models=dict(small=a.api_model, ref=a.model))
        self.lock = threading.Lock(); self.key = os.environ.get(a.key_env)

    def save(self):
        with self.lock:
            json.dump(self.st, open(self.out, 'w'))

    def row(self, it):
        with self.lock:
            return self.st['rows'].setdefault(it['id'], {})

    def small(self, it, text, max_tokens):
        if not self.key:
            sys.exit(f'set {self.a.key_env} first')
        with self.lock:
            if self.st['usd'] >= self.a.max_usd:
                raise RuntimeError('spend limit reached')
        t, pt, ct = ask_small(self.a, self.key, S.media_b64(self.d, it), text, max_tokens)
        with self.lock:
            self.st['usd'] += (pt * self.a.price_in + ct * self.a.price_out) / 1e6
        return t

    def ref(self, it, text, media=True):
        from api_twin_eval import ask_claude_cli
        return ask_claude_cli(self.a.model, S.media_b64(self.d, it) if media else [], text, system=SYSTEM)[0]

    def each(self, fn, todo, label):
        print(f'{label}: {len(todo)} to do, spent so far ${self.st["usd"]:.3f}', flush=True)
        done = [0]

        def one(x):
            try:
                fn(x)
            except (RuntimeError, OSError) as e:
                print(f'  failed {label} {x["id"] if isinstance(x, dict) else x[0]["id"]}: {str(e)[:140]}', flush=True)
            with self.lock:
                done[0] += 1; k = done[0]
            if k % 25 == 0:
                self.save()

        with ThreadPoolExecutor(self.a.workers) as ex:
            list(ex.map(one, todo))
        self.save()


def cmd_split(R):
    def one(it):
        raw = R.ref(it, split_prompt(R.d, it)); R.row(it).update(split_raw=raw, subs=parse_split(raw, it['question']))
    R.each(one, [it for it in R.its if 'subs' not in R.st['rows'].get(it['id'], {})], 'split')
    n = [len(R.st['rows'][it['id']].get('subs', [])) for it in R.its if it['id'] in R.st['rows']]
    print(f'  splits with 2-4 steps: {sum(2 <= x <= 4 for x in n)} of {len(n)}; steps per question {np.mean(n):.2f}')


def usable(R):
    return [it for it in R.its if 2 <= len(R.st['rows'].get(it['id'], {}).get('subs', [])) <= 4]


def cmd_steps(R):
    def ref_one(it):
        r = R.row(it); r['ref'] = numbered(R.ref(it, ref_steps_prompt(R.d, r['subs'])), len(r['subs']))

    def small_one(job):
        it, k = job; r = R.row(it)
        t = ' '.join(R.small(it, step_prompt(R.d, r['subs'][k]), 48).split())
        with R.lock:
            r.setdefault('small', {})[str(k)] = t

    its = usable(R)
    R.each(ref_one, [it for it in its if not all(R.st['rows'][it['id']].get('ref') or [None])], 'ref steps')
    R.each(small_one, [(it, k) for it in its for k in range(len(R.st['rows'][it['id']]['subs'])) if str(k) not in R.st['rows'][it['id']].get('small', {})], 'small steps')


def ready(R, need=('ref', 'small')):
    out = []
    for it in usable(R):
        r = R.st['rows'][it['id']]; n = len(r['subs'])
        if all(r.get('ref') or [None]) and len(r.get('small', {})) == n and ('same' not in need or (r.get('same') and None not in r['same'])):
            out.append(it)
    return out


def cmd_judge(R):
    def one(it):
        r = R.row(it); n = len(r['subs'])
        v = numbered(R.ref(it, judge_prompt(R.d, r['subs'], r['ref'], [r['small'][str(k)] for k in range(n)]), media=False), n)
        r['same'] = [None if x is None else ('DIFFERENT' not in x.upper() and 'SAME' in x.upper()) if ('SAME' in x.upper() or 'DIFFERENT' in x.upper()) else None for x in v]
    R.each(one, [it for it in ready(R) if not R.st['rows'][it['id']].get('same') or None in R.st['rows'][it['id']]['same']], 'judge')
    s = [x for it in ready(R, ('ref', 'small', 'same')) for x in R.st['rows'][it['id']]['same']]
    print(f'  steps judged: {len(s)}, DIFFERENT {100 * (1 - np.mean(s)):.1f}%')


def pick(r):
    """Index of the first DIFFERENT step, else None."""
    return next((k for k, x in enumerate(r['same']) if not x), None)


def cmd_read(R):
    its = ready(R, ('ref', 'small', 'same')); n = len(its)
    part = [(k + n // 2) % n for k in range(n)]   # another question, fixed: the item half the list away
    mt = 8 if R.d in ('d1', 'd2') else 24

    def note_for(it, arm):
        r = R.st['rows'][it['id']]
        if arm == 'all':
            return ' '.join(step_note(s, x) for s, x in zip(r['subs'], r['ref']))
        if arm == 'shuf':
            o = R.st['rows'][its[part[its.index(it)]]['id']]; k = pick(o) or 0
            return step_note(o['subs'][k], o['ref'][k])
        return step_note(r['subs'][int(arm)], r['ref'][int(arm)])

    def one(job):
        it, arm = job
        t = R.small(it, with_note(R.d, note_for(it, arm), it), mt); pred = S.parse(it, t)
        with R.lock:
            R.st['rows'][it['id']].setdefault('arms', {})[arm] = dict(pred=pred, text=t[:80], correct=S.correct(R.d, it, pred))

    todo = [(it, arm) for it in its for arm in [str(k) for k in range(len(R.st['rows'][it['id']]['subs']))] + ['all', 'shuf']
            if arm not in R.st['rows'][it['id']].get('arms', {})]
    R.each(one, todo, 'read')


def baseline(d):
    """The small model alone on these questions, from its earlier run."""
    if d == 'd1':   # the same prompt lead as the arms here
        rows = json.load(open(os.path.join(RES, 'd1_student_api_qwen3_vl_8b.json')))['rows']
        return {k: v['none']['correct'] for k, v in rows.items() if 'none' in v}
    return {r['id']: r['correct'] for r in map(json.loads, open(os.path.join(RES, f'{d}_api_qwen3_vl_8b.jsonl')))}


def auc(score, label):
    s, y = np.asarray(score, float), np.asarray(label, bool)
    if y.all() or not y.any():
        return float('nan')
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in s[y] for b in s[~y]]))


def cmd_report(R):
    d = R.d; base = baseline(d)
    its = [it for it in ready(R, ('ref', 'small', 'same')) if it['id'] in base and
           all(a in R.st['rows'][it['id']].get('arms', {}) for a in [str(k) for k in range(len(R.st['rows'][it['id']]['subs']))] + ['all', 'shuf'])]
    if not its:
        sys.exit('nothing complete to report')
    rows = [R.st['rows'][it['id']] for it in its]; g = [it.get('video') or it.get('image') or it.get('imgname') or it['id'] for it in its]
    none = [base[it['id']] for it in its]
    step = lambda r, k: r['arms'][str(k)]['correct']
    P = dict(none=none,
             random=[float(np.mean([step(r, k) for k in range(len(r['subs']))])) for r in rows],
             method=[n if pick(r) is None else step(r, pick(r)) for r, n in zip(rows, none)],
             same=[n if all(not x for x in r['same']) else step(r, r['same'].index(True)) for r, n in zip(rows, none)],
             all=[r['arms']['all']['correct'] for r in rows], shuf=[r['arms']['shuf']['correct'] for r in rows],
             oracle=[max([n] + [step(r, k) for k in range(len(r['subs']))]) for r, n in zip(rows, none)])
    label = dict(none='no help', random='a random step (mean over steps)', method='method: first step that differs from the reference; no help if none differs',
                 same='control: first step that agrees with the reference', all='every step in one note', shuf="control: the chosen step's note of another question",
                 oracle='best single step or no help, picked afterwards')
    f = lambda t: '{:+.1f} [{:+.1f}, {:+.1f}]'.format(*t)
    L = [f'# Reference-located step help: {NAMES[d]}, {len(its)} questions\n',
         f"Small model {R.st['models']['small']}, reference {R.st['models']['ref']}. Steps per question {np.mean([len(r['subs']) for r in rows]):.2f}; "
         f"steps judged DIFFERENT {100 * np.mean([not x for r in rows for x in r['same']]):.1f}%; questions with at least one DIFFERENT step "
         f"{100 * np.mean([pick(r) is not None for r in rows]):.1f}%.\n",
         '| what the small model gets | right % [95% range] | minus no help |', '|---|---|---|']
    for k in ('none', 'random', 'method', 'same', 'all', 'shuf', 'oracle'):
        m, lo, hi = N.boot(g, P[k]); L.append(f"| {label[k]} | {m:.1f} [{lo:.1f}, {hi:.1f}] | {'' if k == 'none' else f(N.boot(g, P[k], none))} |")
    L += ['', f"method minus random step: {f(N.boot(g, P['method'], P['random']))}", f"method minus its shuffled note: {f(N.boot(g, P['method'], P['shuf']))}",
          f"method minus the agreeing step: {f(N.boot(g, P['method'], P['same']))}"]
    sc, fix, brk = [], [], []
    for r, n in zip(rows, none):
        for k in range(len(r['subs'])):
            sc.append(0 if r['same'][k] else 1); fix.append(step(r, k) > n); brk.append(step(r, k) < n)
    sc, fix, brk = np.array(sc), np.array(fix), np.array(brk); w = np.array([n == 0 for r, n in zip(rows, none) for _ in r['subs']])
    L += ['', f"Per step ({len(sc)} steps): AUC of DIFFERENT for \"this step's note turned a wrong answer right\": {auc(sc, fix):.3f}.",
          f"On questions the small model had wrong: a DIFFERENT step's note fixed {100 * fix[w & (sc == 1)].mean() if (w & (sc == 1)).any() else float('nan'):.1f}% "
          f"({int((w & (sc == 1)).sum())} steps), a SAME step's note {100 * fix[w & (sc == 0)].mean() if (w & (sc == 0)).any() else float('nan'):.1f}% ({int((w & (sc == 0)).sum())} steps).",
          f"On questions it had right: a DIFFERENT step's note broke {100 * brk[~w & (sc == 1)].mean() if (~w & (sc == 1)).any() else float('nan'):.1f}% "
          f"({int((~w & (sc == 1)).sum())} steps), a SAME step's note {100 * brk[~w & (sc == 0)].mean() if (~w & (sc == 0)).any() else float('nan'):.1f}% ({int((~w & (sc == 0)).sum())} steps)."]
    if its[0]['kind'] == 'mc':
        lk = [any(S._norm(o) and S._norm(o) in S._norm(r['ref'][pick(r)]) for o in it['options']) for it, r in zip(its, rows) if pick(r) is not None]
        L.append(f"Chosen steps whose reference answer contains the text of an option: {sum(lk)} of {len(lk)}.")
    L.append(f"Spend on the hosted model: ${R.st['usd']:.3f}.")
    txt = '\n'.join(L); print(txt)
    open(os.path.join(S.ddir(d), 'ref_locator_report.md'), 'w').write(txt + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('split', 'steps', 'judge', 'read', 'report', 'all'))
    ap.add_argument('--domain', default='d1'); ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--api_model', default='qwen/qwen3-vl-8b-instruct'); ap.add_argument('--base_url', default='https://openrouter.ai/api/v1')
    ap.add_argument('--key_env', default='OPENROUTER_API_KEY'); ap.add_argument('--model', default='sonnet', help='the reference (Claude) model')
    ap.add_argument('--workers', type=int, default=5); ap.add_argument('--max_usd', type=float, default=0.6)
    ap.add_argument('--price_in', type=float, default=0.25); ap.add_argument('--price_out', type=float, default=0.75)
    a = ap.parse_args(); R = Run(a)
    for c in (('split', 'steps', 'judge', 'read', 'report') if a.cmd == 'all' else (a.cmd,)):
        dict(split=cmd_split, steps=cmd_steps, judge=cmd_judge, read=cmd_read, report=cmd_report)[c](R)
