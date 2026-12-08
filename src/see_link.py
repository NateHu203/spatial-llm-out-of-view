"""Seeing or connecting? Who writes what was seen x who connects it into a timeline. (no GPU; follow-up to notes_to_student.py)

Plain: on video a timeline note helps the small model and a frame-by-frame description helps less. A timeline takes two
steps: see what is in the frames, then connect it over time. Here each step is done by the strong model (Claude Sonnet)
or by a small one (hosted Qwen3-VL-8B), in all four combinations, and the 8B answers with each resulting timeline. If
the timeline is still good when the small model does one of the steps, that step is not what the small model lacks.

Technical:
  items    results/strong_model_pilot/items_d1_first100.json (Perception Test, 3 options, chance 33%)
  see      observations (at most 80 words) from the three-level note of each writer:
             sonnet   results/strong_model_pilot/d1_notes_sonnet.jsonl (run 10)
             small    the same prompt (strong_pilot.NOTE_PROMPT) answered by the hosted 8B: command `write`
           Both writers produced observations, timeline, fact and answer in one reply, so their observations are not
           blind to their own conclusion.
  link     text only, no frames: the question with its options + one writer's observations -> a timeline of at most 50
           words (LINK_PROMPT, the timeline line of NOTE_PROMPT). Linker: sonnet (`claude -p`) or the 8B.
  read     the 8B answers with the 16 frames and "Note from a helper: <timeline>", as in notes_to_student.py `api`
           (frames as 16 images, at most 8 new tokens, answer read from the text).
  arms     <see>><link> for see, link in {sonnet, small}; own_timeline (the 8B's timeline written straight from the
           frames in its three-level note). none, timeline (Sonnet's direct timeline) and timeline:shuf are taken from
           the 8B's earlier run on the same questions (runs 13 and 18).
Reading, fixed before the run:
  - a combination helps if (arm - none) and (arm - timeline:shuf) both have a 95% lower bound above 0;
  - seeing is the missing step if small>sonnet does not help while sonnet>small does; connecting is the missing step
    if it is the other way round; both if only sonnet>sonnet helps.
  Ranges: paired bootstrap over videos, 10,000 resamples, all questions.
Commands (from src/, OPENROUTER_API_KEY set):
  python see_link.py write  [--n 100]     # the 8B's three-level notes
  python see_link.py link   [--n 100]     # the four timelines per question
  python see_link.py read   [--n 100]     # the 8B answers
  python see_link.py report
Outputs: <work>/pilot/d1/notes_api_<model>.jsonl, see_link.json, see_link_report.md.
"""
import argparse, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np

import strong_pilot as S
import notes_to_student as N

LINK_PROMPT = """Another model looked at the 16 frames of a video, in order, and wrote down what it saw. You do not see the video.
{q}

What it saw: {obs}

Write one labelled line and nothing else:
TIMELINE: <at most 50 words. What happened to the objects the question is about, in order, including where each one is while it is hidden or out of view. Do not answer the question.>"""
CELLS = [(s, l) for s in ('sonnet', 'small') for l in ('sonnet', 'small')]
tag = lambda a: ''.join(c if c.isalnum() else '_' for c in a.api_model)


def paths(a):
    d = S.ddir('d1')
    return os.path.join(d, f'notes_api_{tag(a)}.jsonl'), os.path.join(d, 'see_link.json')


def load_state(a):
    p = paths(a)[1]
    return json.load(open(p)) if os.path.exists(p) else dict(links={}, rows={}, usd=0.0, models={a.api_model: dict(via=a.base_url)})


def cmd_write(a):
    """The 8B writes the three-level note Sonnet wrote (same prompt, frames as 16 images)."""
    key = os.environ.get(a.key_env) or sys.exit(f'set {a.key_env} first')
    its, _, _ = N.load(); its = its[:a.n]; out = paths(a)[0]; lock = threading.Lock(); st = load_state(a)
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [it for it in its if it['id'] not in done]; a.max_tokens = 400
    print(f'write: {len(done)} done, {len(todo)} to do, spent so far ${st["usd"]:.3f}', flush=True)

    def one(it):
        with lock:
            if st['usd'] >= a.max_usd:
                return
        try:
            text, pt, ct = N.ask_api(a, key, S.frames_d1(it), S.NOTE_PROMPT.format(q=S.question_text('d1', it)))
        except RuntimeError as e:
            print(f'  failed {it["id"]}: {str(e)[:160]}', flush=True); return
        n = S.parse_note(text); pred = S.parse(it, n['answer'] or '')
        row = dict(id=it['id'], domain='d1', model=a.api_model, video=it['video'], question=it['question'], options=it['options'], label=it['label'],
                   reply=text, **{k: n[k] for k in ('observations', 'timeline', 'fact')}, pred=pred, correct=S.correct('d1', it, pred),
                   format_ok=int(all(n[k] for k in n)), words={k: len((n[k] or '').split()) for k in ('observations', 'timeline', 'fact')},
                   tok_in=pt, tok_out=ct)
        with lock:
            open(out, 'a').write(json.dumps(row) + '\n'); st['usd'] += (pt * a.price_in + ct * a.price_out) / 1e6

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    json.dump(st, open(paths(a)[1], 'w'))
    rows = [json.loads(l) for l in open(out)] if os.path.exists(out) else []
    if not rows:
        sys.exit('no notes written')
    print(f"notes: {len(rows)} written, format ok {sum(r['format_ok'] for r in rows)}, the note's own answer right "
          f"{100 * np.mean([r['correct'] for r in rows]):.1f}%, median words " +
          ', '.join(f"{k} {int(np.median([r['words'][k] for r in rows]))}" for k in ('observations', 'timeline', 'fact')) + f"; spent ${st['usd']:.3f}")


def observations(a):
    son = {r['id']: r for r in map(json.loads, open(os.path.join(N.RES, 'd1_notes_sonnet.jsonl')))}
    sm = {r['id']: r for r in map(json.loads, open(paths(a)[0]))} if os.path.exists(paths(a)[0]) else {}
    return dict(sonnet=son, small=sm)


def cmd_link(a):
    from api_twin_eval import ask_claude_cli
    key = os.environ.get(a.key_env)   # without it only Sonnet connects
    its, _, _ = N.load(); its = its[:a.n]; obs = observations(a); st = load_state(a); lock = threading.Lock(); a.max_tokens = 160
    todo = [(it, s, l) for it in its for s, l in CELLS
            if (key or l == 'sonnet') and f'{s}>{l}' not in st['links'].get(it['id'], {}) and (obs[s].get(it['id']) or {}).get('observations')]
    print(f'link: {len(todo)} to do', flush=True)

    def one(job):
        it, s, l = job
        prompt = LINK_PROMPT.format(q=S.question_text('d1', it), obs=obs[s][it['id']]['observations'])
        try:
            if l == 'sonnet':
                text, _ = ask_claude_cli(a.model, [], prompt, system=S.NOTE_SYSTEM)
            else:
                with lock:
                    if st['usd'] >= a.max_usd:
                        return
                text, pt, ct = N.ask_api(a, key, None, prompt)
                with lock:
                    st['usd'] += (pt * a.price_in + ct * a.price_out) / 1e6
        except (RuntimeError, OSError) as e:
            print(f'  failed {it["id"]} {s}>{l}: {str(e)[:160]}', flush=True); return
        t = text.replace('*', '').strip()
        t = t.split('TIMELINE:', 1)[1].strip() if 'TIMELINE:' in t else t
        with lock:
            st['links'].setdefault(it['id'], {})[f'{s}>{l}'] = ' '.join(t.split())
            if sum(len(v) for v in st['links'].values()) % 40 == 0:
                json.dump(st, open(paths(a)[1], 'w'))

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    json.dump(st, open(paths(a)[1], 'w'))
    for s, l in CELLS:
        w = [len(v[f'{s}>{l}'].split()) for v in st['links'].values() if f'{s}>{l}' in v]
        print(f'  {s}>{l}: {len(w)} timelines, median {int(np.median(w)) if w else 0} words')
    print(f"spent ${st['usd']:.3f}")


def cmd_read(a):
    key = os.environ.get(a.key_env) or sys.exit(f'set {a.key_env} first')
    its, _, _ = N.load(); its = its[:a.n]; st = load_state(a); lock = threading.Lock(); a.max_tokens = 8
    own = {r['id']: r for r in map(json.loads, open(paths(a)[0]))}
    lead = 'These are 16 frames of a video, in order.\n'
    arms = [f'{s}>{l}' for s, l in CELLS] + ['own_timeline']

    def note(it, arm):
        return (own.get(it['id']) or {}).get('timeline') if arm == 'own_timeline' else st['links'].get(it['id'], {}).get(arm)

    todo = [(it, arm) for arm in arms for it in its if arm not in st['rows'].get(it['id'], {}) and note(it, arm)]
    print(f'read: {len(todo)} to do, spent so far ${st["usd"]:.3f}', flush=True)

    def one(job):
        it, arm = job
        with lock:
            if st['usd'] >= a.max_usd:
                return
        try:
            text, pt, ct = N.ask_api(a, key, S.frames_d1(it), lead + N.with_note(note(it, arm), it))
        except RuntimeError as e:
            print(f'  failed {it["id"]} {arm}: {str(e)[:160]}', flush=True); return
        pred = S.parse(it, text)
        with lock:
            st['rows'].setdefault(it['id'], {})[arm] = dict(pred=pred, conf=None, tokens=pt, text=text[:80], correct=int(pred == it['label']))
            st['usd'] += (pt * a.price_in + ct * a.price_out) / 1e6

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    json.dump(st, open(paths(a)[1], 'w')); print(f"spent ${st['usd']:.3f}", flush=True)
    cmd_report(a)


def cmd_report(a):
    its, _, _ = N.load(); st = load_state(a)
    prior = json.load(open(os.path.join(N.RES, 'd1_student_api_qwen3_vl_8b.json')))['rows']
    arms = [f'{s}>{l}' for s, l in CELLS] + ['own_timeline']
    its = [it for it in its if all(x in st['rows'].get(it['id'], {}) for x in arms)]
    g = [it['video'] for it in its]; f = lambda t: '{:+.1f} [{:+.1f}, {:+.1f}]'.format(*t)
    col = lambda arm: [(prior if arm in ('none', 'timeline', 'timeline:shuf') else st['rows'])[it['id']][arm]['correct'] for it in its]
    base, shuf = col('none'), col('timeline:shuf')
    L = [f'# Seeing or connecting: who writes what was seen > who connects it; the 8B answers. Perception Test video ({len(its)} questions, chance 33%)\n',
         '| timeline from (sees > connects) | right % [95% range] | minus none | minus timeline from another video | fixed / broken vs none | no answer |', '|---|---|---|---|---|---|']
    for arm in ['none', 'timeline:shuf', 'timeline'] + arms:
        c = col(arm); m, lo, hi = N.boot(g, c)
        name = {'none': 'no note', 'timeline:shuf': "Sonnet's timeline of another video", 'timeline': "Sonnet's timeline, written from the frames",
                'own_timeline': "the 8B's timeline, written from the frames"}.get(arm, arm.replace('small', '8B').replace('sonnet', 'Sonnet'))
        fb = '' if arm == 'none' else f"{sum(x and not y for x, y in zip(c, base))} / {sum(y and not x for x, y in zip(c, base))}"
        na = '' if arm in ('none', 'timeline', 'timeline:shuf') else str(sum(st['rows'][it['id']][arm]['pred'] is None for it in its))
        L.append(f"| {name} | {m:.1f} [{lo:.1f}, {hi:.1f}] | {'' if arm == 'none' else f(N.boot(g, c, base))} | "
                 f"{'' if arm in ('none', 'timeline:shuf') else f(N.boot(g, c, shuf))} | {fb} | {na} |")
    d = lambda x, y: f(N.boot(g, col(x), col(y)))
    L += ['', f"Effect of who sees (Sonnet minus 8B), Sonnet connecting: {d('sonnet>sonnet', 'small>sonnet')}; 8B connecting: {d('sonnet>small', 'small>small')}.",
          f"Effect of who connects (Sonnet minus 8B), Sonnet seeing: {d('sonnet>sonnet', 'sonnet>small')}; 8B seeing: {d('small>sonnet', 'small>small')}.",
          f"Spend on the hosted model for writing, connecting and reading: ${st['usd']:.3f}."]
    txt = '\n'.join(L); print(txt)
    open(os.path.join(S.ddir('d1'), 'see_link_report.md'), 'w').write(txt + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('write', 'link', 'read', 'report'))
    ap.add_argument('--api_model', default='qwen/qwen3-vl-8b-instruct'); ap.add_argument('--base_url', default='https://openrouter.ai/api/v1')
    ap.add_argument('--key_env', default='OPENROUTER_API_KEY'); ap.add_argument('--model', default='sonnet', help='the Claude model for linking')
    ap.add_argument('--workers', type=int, default=6); ap.add_argument('--max_usd', type=float, default=0.45)
    ap.add_argument('--price_in', type=float, default=0.25); ap.add_argument('--price_out', type=float, default=0.75)
    ap.add_argument('--n', type=int, default=100)
    a = ap.parse_args()
    dict(write=cmd_write, link=cmd_link, read=cmd_read, report=cmd_report)[a.cmd](a)
