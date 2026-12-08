"""A harness with no larger model: the 3B takes its own notes, a few frames at a time, then answers. (needs a GPU)

Plain: the 3B sees 16 frames at once and answers about 43 of 100 video questions. Here it first looks at the video in
four short pieces of 4 frames. After each piece it writes one line about what happened to the objects the question
is about, with its earlier lines in front of it. Then it answers with the four lines. Nothing else helps it: no
larger model, no tool, no training. The frames are the same 16 as in the baseline, so any gain comes from the
procedure, not from seeing more.

Technical:
  items    results/strong_model_pilot/items_d1_first100.json; student Qwen2.5-VL-3B untrained (as notes_to_student.py)
  arms     none             the 16 frames and the question (taken from student_notes.json when it is there)
           whole            one note written from all 16 frames at once, then the answer with frames + note
           seg              four notes, one per 4 frames, each written with the earlier notes; answer with frames + notes
           seg:novideo      the same four notes without the frames
           seg:shuf         the four notes of another video, with the frames (control)
  limits   each written note at most 48 new tokens (whole: 96), greedy
  cost     prompt tokens and written tokens of every call are saved, to compare with one call of a larger model
Reading, fixed before the run:
  - the harness helps if (seg - none) has a 95% lower bound above 0 AND (seg - seg:shuf) does too;
  - cutting into pieces matters if (seg - whole) has a lower bound above 0;
  - ranges: paired bootstrap over videos, 10,000 resamples, on all questions.
  Whether to run this at all depends on notes_to_student.py: it is worth running if a note below the `fact` level
  (timeline or observations) helps the 3B there.
Commands (from src/):
  python segment_notes.py run [--n 100]      # GPU
  python segment_notes.py api [--api_model qwen/qwen3-vl-8b-instruct]   # a hosted model, no GPU
  python segment_notes.py report [--file <name>]   # CPU
Outputs: <work>/pilot/d1/segment_notes.json, segment_notes_report.md.
"""
import argparse, json, os, time
import numpy as np

import strong_pilot as S
import notes_to_student as N

N_SEG = 4
SEG_PROMPT = ("These are frames {a} to {b} of the 16 frames of a video.\nA question will be asked about the whole video later: {q}\n"
              "{prev}In at most 25 words, say what happens in these frames to the objects the question is about, and where "
              "each of them is at the end of these frames. Do not answer the question.")
WHOLE_PROMPT = ("These are the 16 frames of a video.\nA question will be asked about it: {q}\nIn at most 50 words, say what happens "
                "to the objects the question is about, in order, and where each of them is at the end. Do not answer the question.")


def seg_text(notes):
    return ' '.join(f'Frames {4 * k + 1}-{4 * k + 4}: {n}' for k, n in enumerate(notes))


def cmd_run(a):
    import torch
    its, _, _ = N.load(); its = its[:a.n]; part = N.partner(its)
    out = os.path.join(S.ddir('d1'), 'segment_notes.json')
    res = json.load(open(out)) if os.path.exists(out) else dict(rows={}, models={})
    prior = os.path.join(S.ddir('d1'), 'student_notes.json')
    prior = json.load(open(prior))['rows'] if os.path.exists(prior) else {}
    for it in its:
        S.frames_d1(it)
    m = N.VLM(a.student); t0 = time.time()
    res['models'][a.student] = dict(transformers=__import__('transformers').__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    q_only = lambda it: it['question']   # the note writer sees the question but not the options
    for k, it in enumerate(its):         # pass 1: write the notes
        row = res['rows'].setdefault(it['id'], {})
        if 'notes' in row:
            continue
        vid = S.frames_d1(it); segs, cost = [], []
        for j in range(N_SEG):
            prev = ('Notes on the earlier frames: ' + seg_text(segs) + '\n') if segs else ''
            txt, pt, nt = m.write(vid[4 * j:4 * j + 4], SEG_PROMPT.format(a=4 * j + 1, b=4 * j + 4, q=q_only(it), prev=prev), max_new=48)
            segs.append(' '.join(txt.split())); cost.append([pt, nt])
        whole, pt, nt = m.write(vid, WHOLE_PROMPT.format(q=q_only(it)), max_new=96)
        row['notes'] = dict(seg=segs, whole=' '.join(whole.split()), seg_cost=cost, whole_cost=[pt, nt])
        if (k + 1) % 10 == 0:
            json.dump(res, open(out, 'w')); print(f'notes {k + 1}/{len(its)} {time.time() - t0:.0f}s', flush=True)
    json.dump(res, open(out, 'w'))
    for k, it in enumerate(its):         # pass 2: answer (the shuffled arm needs every video's notes)
        row = res['rows'][it['id']]; vid = S.frames_d1(it)
        own, other = seg_text(row['notes']['seg']), seg_text(res['rows'][its[part[k]]['id']]['notes']['seg'])
        arms = {'none': (vid, S.question_text('d1', it)), 'whole': (vid, N.with_note(row['notes']['whole'], it)),
                'seg': (vid, N.with_note(own, it)), 'seg:novideo': (None, N.with_note(own, it)), 'seg:shuf': (vid, N.with_note(other, it))}
        for arm, (v, text) in arms.items():
            if arm in row:
                continue
            if arm == 'none' and 'none' in prior.get(it['id'], {}):
                row[arm] = prior[it['id']]['none']; continue
            pred, conf, ntok = m.answer(v, text)
            row[arm] = dict(pred=pred, conf=round(conf, 4), tokens=ntok, correct=int(pred == it['label']))
        if (k + 1) % 10 == 0:
            json.dump(res, open(out, 'w')); print(f'answers {k + 1}/{len(its)} {time.time() - t0:.0f}s', flush=True)
    res['models'][a.student]['peak_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    json.dump(res, open(out, 'w'))
    cmd_report(a)


def cmd_api(a):
    """The same harness with a hosted model writing and reading its own notes (no GPU). Frames go in as images and the
    answer is read from the reply text. 'none' is taken from the model's earlier run on these questions when it exists."""
    import sys, threading
    from concurrent.futures import ThreadPoolExecutor
    key = os.environ.get(a.key_env) or sys.exit(f'set {a.key_env} first')
    its, _, _ = N.load(); its = its[:a.n]; part = N.partner(its)
    tag = ''.join(c if c.isalnum() else '_' for c in a.api_model)
    name = 'segment_notes_api_' + tag; out = os.path.join(S.ddir('d1'), name + '.json')
    res = json.load(open(out)) if os.path.exists(out) else dict(rows={}, models={a.api_model: dict(via=a.base_url, note='frames as images; answer parsed from text')}, usd=0.0)
    prior = os.path.join(S.ddir('d1'), f'student_notes_api_{tag}.json')
    prior = json.load(open(prior))['rows'] if os.path.exists(prior) else {}
    lock = threading.Lock()

    def call(frames, text, max_tokens):
        a.max_tokens = max_tokens
        t, pt, ct = N.ask_api(a, key, frames, text)
        with lock:
            res['usd'] += (pt * a.price_in + ct * a.price_out) / 1e6
        return t, pt, ct

    def write(it):
        row = res['rows'].setdefault(it['id'], {})
        if 'notes' in row or res['usd'] >= a.max_usd:
            return
        vid = S.frames_d1(it); segs, cost = [], []
        try:
            for j in range(N_SEG):
                prev = ('Notes on the earlier frames: ' + seg_text(segs) + '\n') if segs else ''
                t, pt, ct = call(vid[4 * j:4 * j + 4], SEG_PROMPT.format(a=4 * j + 1, b=4 * j + 4, q=it['question'], prev=prev), 48)
                segs.append(' '.join(t.split())); cost.append([pt, ct])
            whole, pt, ct = call(vid, WHOLE_PROMPT.format(q=it['question']), 96)
        except RuntimeError as e:
            print(f'  failed notes {it["id"]}: {str(e)[:160]}', flush=True); return
        row['notes'] = dict(seg=segs, whole=' '.join(whole.split()), seg_cost=cost, whole_cost=[pt, ct])

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(write, its))
    json.dump(res, open(out, 'w')); print(f'notes written for {sum("notes" in r for r in res["rows"].values())} questions, spent ${res["usd"]:.3f}', flush=True)

    def answer(k):
        it = its[k]; row = res['rows'].get(it['id'], {}); src = res['rows'].get(its[part[k]]['id'], {})
        if 'notes' not in row or 'notes' not in src:
            return
        vid = S.frames_d1(it); own, other = seg_text(row['notes']['seg']), seg_text(src['notes']['seg'])
        lead = 'These are 16 frames of a video, in order.\n'
        arms = {'none': (vid, lead + S.question_text('d1', it)), 'whole': (vid, lead + N.with_note(row['notes']['whole'], it)),
                'seg': (vid, lead + N.with_note(own, it)), 'seg:novideo': (None, N.with_note(own, it)), 'seg:shuf': (vid, lead + N.with_note(other, it))}
        for arm, (v, text) in arms.items():
            if arm in row or res['usd'] >= a.max_usd:
                continue
            if arm == 'none' and 'none' in prior.get(it['id'], {}):
                row[arm] = prior[it['id']]['none']; continue
            try:
                t, pt, ct = call(v, text, 220)   # room for a lead-in, so a reply that reasons first is not cut off
            except RuntimeError as e:
                print(f'  failed {it["id"]} {arm}: {str(e)[:160]}', flush=True); continue
            pred = S.parse(it, t) if len(t.strip()) <= 12 else N.parse_long(t)
            row[arm] = dict(pred=pred, conf=None, tokens=pt, text=t[-300:], correct=int(pred == it['label']))

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(answer, range(len(its))))
    json.dump(res, open(out, 'w')); print(f'spent ${res["usd"]:.3f}', flush=True)
    a.file = name; cmd_report(a)


def cmd_report(a):
    its, _, _ = N.load()
    name = getattr(a, 'file', '') or 'segment_notes'
    res = json.load(open(os.path.join(S.ddir('d1'), name + '.json')))
    its = [it for it in its if all(x in res['rows'].get(it['id'], {}) for x in ('none', 'whole', 'seg', 'seg:novideo', 'seg:shuf'))]
    g = [it['video'] for it in its]; col = lambda arm: [res['rows'][it['id']][arm]['correct'] for it in its]
    f = lambda t: '{:+.1f} [{:+.1f}, {:+.1f}]'.format(*t)
    L = [f'# A model with its own notes, Perception Test video ({len(its)} questions)\n', f"Models and versions: {json.dumps(res['models'])}\n",
         '| arm | right % [95% range] | minus none | fixed / broken vs none | answer prompt tokens |', '|---|---|---|---|---|']
    base = col('none')
    for arm in ('none', 'whole', 'seg', 'seg:novideo', 'seg:shuf'):
        c = col(arm); mm, lo, hi = N.boot(g, c)
        fb = '' if arm == 'none' else f"{sum(x and not y for x, y in zip(c, base))} / {sum(y and not x for x, y in zip(c, base))}"
        tok = int(np.median([res['rows'][it['id']][arm]['tokens'] or 0 for it in its]))
        fb += f"  (no answer: {sum(res['rows'][it['id']][arm]['pred'] is None for it in its)})" if arm != 'none' else ''
        L.append(f"| {arm} | {mm:.1f} [{lo:.1f}, {hi:.1f}] | {'' if arm == 'none' else f(N.boot(g, c, base))} | {fb} | {tok} |")
    L += ['', f"seg minus seg:shuf: {f(N.boot(g, col('seg'), col('seg:shuf')))}", f"seg minus whole: {f(N.boot(g, col('seg'), col('whole')))}"]
    nt = [res['rows'][it['id']]['notes'] for it in its]
    seg_in = np.median([sum(c[0] for c in n['seg_cost']) for n in nt]); seg_out = np.median([sum(c[1] for c in n['seg_cost']) for n in nt])
    L += ['', f"Cost of the notes per question (median): seg {int(seg_in)} prompt tokens + {int(seg_out)} written over {N_SEG} calls; "
              f"whole {int(np.median([n['whole_cost'][0] for n in nt]))} + {int(np.median([n['whole_cost'][1] for n in nt]))} in one call.",
          f"Notes cut off at the token limit: seg {sum(c[1] >= 48 for n in nt for c in n['seg_cost'])} of {N_SEG * len(nt)}, "
          f"whole {sum(n['whole_cost'][1] >= 96 for n in nt)} of {len(nt)}."]
    txt = '\n'.join(L); print(txt)
    open(os.path.join(S.ddir('d1'), name + '_report.md'), 'w').write(txt + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('run', 'api', 'report'))
    ap.add_argument('--file', default=''); ap.add_argument('--api_model', default='qwen/qwen3-vl-8b-instruct')
    ap.add_argument('--base_url', default='https://openrouter.ai/api/v1'); ap.add_argument('--key_env', default='OPENROUTER_API_KEY')
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--max_usd', type=float, default=0.45)
    ap.add_argument('--price_in', type=float, default=0.25); ap.add_argument('--price_out', type=float, default=0.75)
    ap.add_argument('--n', type=int, default=100); ap.add_argument('--student', default=N.STUDENT)
    a = ap.parse_args()
    dict(run=cmd_run, api=cmd_api, report=cmd_report)[a.cmd](a)
