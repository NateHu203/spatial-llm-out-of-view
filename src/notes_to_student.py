"""Which kind of information fixes the 3B's answer on real video? (follow-up to strong_pilot.py; needs a GPU)

Plain: Claude Sonnet answers 74 of 100 Perception Test questions; the 3B answers about 43 of 100. Sonnet wrote down
its reading of each video at three levels: what was seen (observations), what happened to the objects (timeline), and
the one fact that decides the question (fact). Here the 3B answers every question again with each of those notes in
front of it. The first level at which its answers get better shows which step it cannot do by itself.

Technical:
  items    results/strong_model_pilot/items_d1_first100.json (the first 100 E6a scoring items of d1)
  notes    results/strong_model_pilot/d1_notes_sonnet.jsonl (observations / timeline / fact, one reply per question)
  student  Qwen2.5-VL-3B, untrained, as in e6a.py: 16 frames (long side 448), the option with the highest first-token
           logit among A/B/C, "Note from a helper: <note>" placed before the question
  arms     none                               the question alone (should repeat E6a's 3B-alone number)
           obs | timeline | fact              the question's own note at that level
           obs:shuf | timeline:shuf | fact:shuf   the same level's note from another video (control: is it the content?)
           obs:novideo | timeline:novideo | fact:novideo   the note without the frames (does the student only read?)
  --also   a second model answering alone on the same 100 (e.g. the 7B), for a paired baseline
Reading, fixed before the run:
  - a level helps if (level - none) has a 95% lower bound above 0 AND (level - level:shuf) does too;
  - the step the 3B is missing is the lowest level that helps (obs < timeline < fact);
  - if a level scores about the same with and without the frames, the student is reading the note, not combining it.
  Ranges: paired bootstrap over videos, 10,000 resamples. Reported on all 100 and on the questions Sonnet got right in
  both of its runs (the note's reading is then right); the all-100 number is the one to quote.
Commands (from src/):
  python notes_to_student.py run [--n 100] [--also Qwen/Qwen2.5-VL-7B-Instruct]   # GPU; frames are fetched on first use
  python notes_to_student.py api --api_model qwen/qwen3-vl-8b-instruct [--max_usd 0.25]   # a hosted student, no GPU
  python notes_to_student.py report [--file <name>]                              # CPU; reads the saved answers
  python notes_to_student.py clean [--file d1_student_3b]                        # CPU; the shuffled control without same-question videos
Outputs: <work>/pilot/d1/student_notes.json (+ report printed and saved as student_notes_report.md).
"""
import argparse, json, os, sys, time
import numpy as np

import strong_pilot as S

RES = os.path.join(S.ROOT, 'results', 'strong_model_pilot')
STUDENT = 'Qwen/Qwen2.5-VL-3B-Instruct'
LEVELS = [('obs', 'observations'), ('timeline', 'timeline'), ('fact', 'fact')]
SEED = 6
NOTES = 'd1_notes_sonnet'   # --notes: the three-level notes the student reads (a file in results/strong_model_pilot, no .jsonl)


def load():
    its = json.load(open(os.path.join(RES, 'items_d1_first100.json')))
    notes = {r['id']: r for r in map(json.loads, open(os.path.join(RES, NOTES + '.jsonl')))}
    plain = {r['id']: r for r in map(json.loads, open(os.path.join(RES, 'd1_claude_sonnet.jsonl')))}
    return its, notes, plain


def partner(its):
    """For each item, another item's index from a different video (fixed by the seed): the source of its shuffled note."""
    rng = np.random.default_rng(SEED); n = len(its)
    for _ in range(1000):
        p = rng.permutation(n)
        if all(its[i]['video'] != its[int(p[i])]['video'] for i in range(n)):
            return [int(x) for x in p]
    raise RuntimeError('no derangement found')


def with_note(note, it):
    return f"Note from a helper: {note.strip()}\n" + S.question_text('d1', it)


class VLM:
    """Loading and answering as in e6a.py (VLM.enc / VLM.answer for kind 'mc')."""

    def __init__(self, path):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.torch = torch
        self.model = AutoModelForImageTextToText.from_pretrained(path, device_map='cuda', dtype=torch.bfloat16).eval()
        self.proc = AutoProcessor.from_pretrained(path)
        tok = self.proc.tokenizer
        self.ids = [tok.encode(w, add_special_tokens=False)[0] for w in ('A', 'B', 'C')]

    def answer(self, video, text):
        torch = self.torch
        content = ([{'type': 'video'}] if video is not None else []) + [{'type': 'text', 'text': text}]
        t = self.proc.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True, tokenize=False)
        kw = dict(text=[t], return_tensors='pt')
        if video is not None:
            kw['videos'] = [np.stack(video)]; kw['videos_kwargs'] = dict(do_sample_frames=False)
        e = {k: v.to('cuda') for k, v in self.proc(**kw).items()}
        with torch.no_grad():
            lg = self.model(**e, logits_to_keep=1).logits[0, -1].float()
        p = torch.softmax(lg[self.ids], 0)
        return int(p.argmax()), float(p.max()), int(e['input_ids'].shape[1])

    def write(self, video, text, max_new=64):
        """Greedy text for a prompt about some frames -> (text, prompt tokens, new tokens)."""
        torch = self.torch
        content = ([{'type': 'video'}] if video is not None else []) + [{'type': 'text', 'text': text}]
        t = self.proc.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True, tokenize=False)
        kw = dict(text=[t], return_tensors='pt')
        if video is not None:
            kw['videos'] = [np.stack(video)]; kw['videos_kwargs'] = dict(do_sample_frames=False)
        e = {k: v.to('cuda') for k, v in self.proc(**kw).items()}
        with torch.no_grad():
            g = self.model.generate(**e, max_new_tokens=max_new, do_sample=False)
        new = g[0, e['input_ids'].shape[1]:]
        return self.proc.tokenizer.decode(new, skip_special_tokens=True).strip(), int(e['input_ids'].shape[1]), int(len(new))


def cmd_run(a):
    import torch
    its, notes, _ = load(); its = its[:a.n]; part = partner(its)
    a.file = 'student_notes' + ('' if NOTES == 'd1_notes_sonnet' else '_' + NOTES)   # other writers get their own file
    out = os.path.join(S.ddir('d1'), a.file + '.json')
    res = json.load(open(out)) if os.path.exists(out) else dict(rows={}, models={})
    t0 = time.time()
    for k, it in enumerate(its):   # frames first, so a download problem shows before the model is loaded
        S.frames_d1(it)
        if (k + 1) % 20 == 0:
            print(f'frames {k + 1}/{len(its)} {time.time() - t0:.0f}s', flush=True)
    for path in [a.student] + ([a.also] if a.also else []):
        solo = path != a.student   # a second model answers alone only
        m = VLM(path); t0 = time.time()
        res['models'][path] = dict(transformers=__import__('transformers').__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
        for k, it in enumerate(its):
            row = res['rows'].setdefault(it['id'], {})
            vid = S.frames_d1(it); src = its[part[k]]
            arms = {'none': (vid, S.question_text('d1', it))}
            if not solo:
                for short, key in LEVELS:
                    arms[short] = (vid, with_note(notes[it['id']][key], it))
                    arms[short + ':shuf'] = (vid, with_note(notes[src['id']][key], it))
                    arms[short + ':novideo'] = (None, with_note(notes[it['id']][key], it))
            for arm, (v, text) in arms.items():
                name = arm if not solo else f'alone:{path}'
                if name in row:
                    continue
                pred, conf, ntok = m.answer(v, text)
                row[name] = dict(pred=pred, conf=round(conf, 4), tokens=ntok, correct=int(pred == it['label']))
            if (k + 1) % 10 == 0:
                json.dump(res, open(out, 'w'))
                print(f'{path} {k + 1}/{len(its)} {time.time() - t0:.0f}s', flush=True)
        res['models'][path]['peak_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        json.dump(res, open(out, 'w'))
        del m; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    cmd_report(a)


def ask_api(a, key, frames, text):
    """One answer from an OpenAI-compatible endpoint: the frames as separate JPEG images, then the text."""
    import base64, io, urllib.error, urllib.request
    from PIL import Image
    content = []
    for f in (frames if frames is not None else []):
        b = io.BytesIO(); Image.fromarray(f).save(b, 'JPEG', quality=92)
        content.append({'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()}})
    content.append({'type': 'text', 'text': text})
    body = dict(model=a.api_model, max_tokens=a.max_tokens, temperature=0, messages=[{'role': 'user', 'content': content}])
    req = urllib.request.Request(a.base_url.rstrip('/') + '/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                r = json.load(resp)
            ch, u = r['choices'][0], r.get('usage') or {}
            return ch['message'].get('content') or '', u.get('prompt_tokens') or 0, u.get('completion_tokens') or 0
        except urllib.error.HTTPError as e:
            if e.code not in (408, 409, 429) and e.code < 500 or attempt == 5:
                raise RuntimeError(f'HTTP {e.code}: {e.read()[:300]!r}')
        except (OSError, KeyError, ValueError):
            if attempt == 5:
                raise RuntimeError('no usable reply')
        time.sleep(min(60, 2 ** attempt))


def parse_long(text):
    """The option letter a reply ends on, when the model wrote out its reasoning first: the last 'answer ... X', else the
    last '(X)', else a lone letter on the last line. None if there is none."""
    import re
    t = text.replace('*', '')
    m = re.findall(r'answer[^A-Za-z]{0,6}(?:is|:)?[^A-Za-z]{0,6}\(?([ABC])\)?(?![A-Za-z])', t, re.I) or re.findall(r'\(([ABC])\)', t)
    if m:
        return 'ABC'.index(m[-1])
    last = ([l.strip() for l in t.splitlines() if l.strip()] or [''])[-1]
    m = re.fullmatch(r'\(?([ABC])\)?\.?', last)
    return 'ABC'.index(m.group(1)) if m else None


def cmd_api(a):
    """The same arms with a hosted model as the student (no GPU). The frames go in as 16 images, not as one video, and the
    answer is read from the reply text, not from option logits, so this is not the same measurement as `run`.
    Arms are done one after another in the order of --arms; the run stops before the spend passes --max_usd."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    key = os.environ.get(a.key_env) or sys.exit(f'set {a.key_env} first')
    its, notes, _ = load(); its = its[:a.n]; part = partner(its)
    name = 'student_notes_api_' + ''.join(c if c.isalnum() else '_' for c in a.api_model)
    out = os.path.join(S.ddir('d1'), name + '.json')
    res = json.load(open(out)) if os.path.exists(out) else dict(rows={}, models={a.api_model: dict(via=a.base_url, note='frames as 16 images; answer parsed from text')}, usd=0.0)
    lock = threading.Lock(); keys = dict(LEVELS)

    def text_for(arm, k):
        it = its[k]
        if arm == 'none':
            return S.question_text('d1', it)
        lev = arm.split(':')[0]; src = its[part[k]] if arm.endswith(':shuf') else it
        return with_note(notes[src['id']][keys[lev]], it)

    for arm in a.arms.split(','):
        todo = [k for k, it in enumerate(its) if arm not in res['rows'].get(it['id'], {})
                or (a.retry_unparsed and res['rows'][it['id']][arm]['pred'] is None)]   # cut-off replies, asked again with more room
        print(f'{arm}: {len(todo)} to do, spent so far ${res["usd"]:.3f}', flush=True)

        def one(k):
            it = its[k]
            with lock:
                if res['usd'] >= a.max_usd:
                    return
            frames = None if arm.endswith(':novideo') else S.frames_d1(it)
            lead = 'These are 16 frames of a video, in order.\n' if frames is not None else ''
            try:
                text, pt, ct = ask_api(a, key, frames, lead + text_for(arm, k))
            except RuntimeError as e:
                print(f'  failed {it["id"]} {arm}: {str(e)[:160]}', flush=True); return
            pred = S.parse(it, text) if a.max_tokens <= 8 else parse_long(text)
            with lock:
                res['rows'].setdefault(it['id'], {})[arm] = dict(pred=pred, conf=None, tokens=pt, text=text[:80] if a.max_tokens <= 8 else text[-600:],
                                                                 correct=int(pred == it['label']), max_tokens=a.max_tokens)
                res['usd'] += (pt * a.price_in + ct * a.price_out) / 1e6

        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, todo))
        json.dump(res, open(out, 'w'))
        if res['usd'] >= a.max_usd:
            print(f'stopped: spend ${res["usd"]:.3f} reached the limit ${a.max_usd}', flush=True); break
    print(f'spent ${res["usd"]:.3f} (from token counts at ${a.price_in}/M in, ${a.price_out}/M out)')
    a.file = name; cmd_report(a)


def boot(groups, x, y=None, n=10000):
    """Mean of x (or of x - y) in %, with a 95% range from resampling groups (videos)."""
    d = np.asarray(x, float) - (0 if y is None else np.asarray(y, float))
    g = sorted(set(groups)); idx = {v: [i for i, q in enumerate(groups) if q == v] for v in g}
    rng = np.random.default_rng(0); bs = []
    for _ in range(n):
        pick = [i for v in rng.choice(g, len(g)) for i in idx[v]]
        bs.append(d[pick].mean())
    return 100 * d.mean(), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))


def cmd_report(a):
    its, notes, plain = load()
    name = getattr(a, 'file', '') or 'student_notes'
    res = json.load(open(os.path.join(S.ddir('d1'), name + '.json')))
    order = ['none'] + [x + y for x, _ in LEVELS for y in ('', ':shuf', ':novideo')]
    full = [x for x in order if all(x in res['rows'].get(it['id'], {}) for it in its if 'none' in res['rows'].get(it['id'], {}))]
    its = [it for it in its if it['id'] in res['rows'] and 'none' in res['rows'][it['id']]]
    good = {it['id'] for it in its if plain[it['id']]['correct'] and notes[it['id']]['correct']}
    arms = full + [x for x in res['rows'][its[0]['id']] if x not in order]   # arms answered for every question, then 'alone:<model>'
    L = [f'# Student with notes from {NOTES}, Perception Test video ({len(its)} questions)\n',
         f"Models and versions: {json.dumps(res['models'])}\n"]
    for title, sub in (('All questions', its), (f'Questions Sonnet got right in both runs', [it for it in its if it['id'] in good]),
                       ('The other questions', [it for it in its if it['id'] not in good])):
        if not sub:
            continue
        g = [it['video'] for it in sub]; col = lambda arm: [res['rows'][it['id']][arm]['correct'] for it in sub]
        L += [f'\n## {title} (n = {len(sub)})\n', '| arm | right % [95% range] | minus none | minus its shuffled note | fixed / broken vs none | prompt tokens |', '|---|---|---|---|---|---|']
        base = col('none')
        for arm in arms:
            c = col(arm); m, lo, hi = boot(g, c)
            dn = '' if arm == 'none' else '{:+.1f} [{:+.1f}, {:+.1f}]'.format(*boot(g, c, base))
            sh = arm + ':shuf'
            ds = '{:+.1f} [{:+.1f}, {:+.1f}]'.format(*boot(g, c, col(sh))) if sh in arms else ''
            fb = '' if arm == 'none' else f"{sum(x and not y for x, y in zip(c, base))} / {sum(y and not x for x, y in zip(c, base))}"
            tok = int(np.median([res['rows'][it['id']][arm]['tokens'] or 0 for it in sub]))
            L.append(f'| {arm} | {m:.1f} [{lo:.1f}, {hi:.1f}] | {dn} | {ds} | {fb} | {tok} |')
    L.append(f"\nSonnet on the same {len(its)}: plain answer {100 * np.mean([plain[it['id']]['correct'] for it in its]):.1f}%, "
             f"the answer inside its note {100 * np.mean([notes[it['id']]['correct'] for it in its]):.1f}%.")
    txt = '\n'.join(L); print(txt)
    open(os.path.join(S.ddir('d1'), name + '_report.md'), 'w').write(txt + '\n')


def cmd_clean(a):
    """The shuffled-note control again, without the questions whose control note came from a video with the same question
    text (such a note is not unrelated to the question). No new answers: reads a saved file in results/strong_model_pilot."""
    its, _, _ = load(); part = partner(its)
    same = [its[i]['question'].strip().lower() == its[part[i]]['question'].strip().lower() for i in range(len(its))]
    rows = json.load(open(os.path.join(RES, (a.file or 'd1_student_3b') + '.json')))['rows']
    f = lambda t: '{:.1f} [{:.1f}, {:.1f}]'.format(*t); fd = lambda t: '{:+.1f} [{:+.1f}, {:+.1f}]'.format(*t)
    for title, keep in (('control note from a video with a different question', [i for i, x in enumerate(same) if not x]),
                        ('control note from a video with the same question', [i for i, x in enumerate(same) if x])):
        sub = [its[i] for i in keep]; g = [it['video'] for it in sub]; col = lambda arm: [rows[it['id']][arm]['correct'] for it in sub]
        print(f'\n## {title} (n = {len(sub)})\n\n| level | right % | its shuffled note | minus none | minus its shuffled note | shuffled minus none |\n|---|---|---|---|---|---|')
        print(f"| none | {f(boot(g, col('none')))} | | | | |")
        for lev, _ in LEVELS:
            c, sh, b = col(lev), col(lev + ':shuf'), col('none')
            print(f'| {lev} | {f(boot(g, c))} | {f(boot(g, sh))} | {fd(boot(g, c, b))} | {fd(boot(g, c, sh))} | {fd(boot(g, sh, b))} |')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('run', 'api', 'report', 'clean'))
    ap.add_argument('--file', default='', help='report: the result file name without .json (default student_notes)')
    ap.add_argument('--api_model', default='qwen/qwen3-vl-8b-instruct'); ap.add_argument('--base_url', default='https://openrouter.ai/api/v1')
    ap.add_argument('--key_env', default='OPENROUTER_API_KEY'); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--arms', default='none,fact,timeline,obs,fact:shuf,timeline:shuf,obs:shuf,fact:novideo,timeline:novideo,obs:novideo')
    ap.add_argument('--max_tokens', type=int, default=8); ap.add_argument('--retry_unparsed', action='store_true')
    ap.add_argument('--max_usd', type=float, default=0.25); ap.add_argument('--price_in', type=float, default=0.25); ap.add_argument('--price_out', type=float, default=0.75)
    ap.add_argument('--n', type=int, default=100); ap.add_argument('--student', default=STUDENT)
    ap.add_argument('--also', default='', help='a second model that answers alone on the same questions, e.g. Qwen/Qwen2.5-VL-7B-Instruct')
    ap.add_argument('--notes', default=NOTES, help='notes file in results/strong_model_pilot without .jsonl, e.g. d1_notes_api_qwen3_vl_8b')
    a = ap.parse_args(); NOTES = a.notes
    dict(run=cmd_run, api=cmd_api, report=cmd_report, clean=cmd_clean)[a.cmd](a)
