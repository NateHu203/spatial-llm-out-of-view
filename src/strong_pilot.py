"""Pilot: can a strong model answer the four kinds of E6a questions by itself?

Plain: before a strong model is used to find out what the small model is missing, it has to get the questions right
itself. This asks Claude (through `claude -p`, on the logged-in account) a small sample of the same questions the 3B
and the 7B were scored on in E6a, with the same question wording and the same pictures or video frames.

Technical:
  items   chosen with E6a's code and seed (src/e6a.py items_d1..d4, seed 6, 100 calibration + 300 scoring), copied
          here so it runs without torch or pandas. The pilot takes the first --n scoring items of each domain.
          Not checked against the teammate's own items_<d>.json (those are in a workspace, not in git).
  media   only what the sample needs is downloaded: single COCO photos by URL, single files read out of the two large
          remote archives (Perception Test videos 28 GB, GQA images 22 GB) with HTTP Range requests, and the small
          question files (about 130 MB in all). Videos: 16 frames, cut at the cut frame, long side 448, as in E6a.
  model   src/api_twin_eval.ask_claude_cli: our own system prompt, no tools, images inline, default thinking on.
  scoring E6a's rules: option letter (video), Yes/No (photos), relaxed 5% numeric match (charts), normalised exact
          match (small details).
Commands (from src/):
  python strong_pilot.py prepare --n 20            # items + media for the first 20 scoring items of each domain
  python strong_pilot.py run --model sonnet --n 20 [--domains d1,d2,d3,d4] [--workers 4]
  python strong_pilot.py run --backend openai --model qwen/qwen3-vl-8b-instruct --n 100   # a hosted model on the same items
  python strong_pilot.py notes --model sonnet --n 100                  # video: three levels of note + answer
  python strong_pilot.py report
Needs: numpy, pillow, requests, pyarrow, av. Outputs: <work>/pilot/.
"""
import argparse, base64, io, json, os, re, string, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

HERE = os.environ.get('SPATIAL_LLM_WORK') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'workspace')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.environ.get('SPATIAL_LLM_DATA') or os.path.join(ROOT, 'data', 'public')
OUT = os.path.join(HERE, 'pilot')
N_CAL, N_SCORE, SEED = 100, 300, 6
PIX = {'d2': 448 * 448, 'd3': 1024 * 28 * 28, 'd4': 1024 * 28 * 28}
N_FRAMES, FRAME_LONG = 16, 448
TAGS = {'object permanence', 'occlusion', 'containment', 'change detection'}
NAMES = {'d1': 'video (Perception Test)', 'd2': 'photo (VSR)', 'd3': 'chart (ChartQA)', 'd4': 'small detail (Visual CoT GQA)'}
CHANCE = {'d1': 33.3, 'd2': 50.0, 'd3': None, 'd4': None}
PT = 'https://storage.googleapis.com/dm-perception-test/'
HF = 'https://huggingface.co/datasets/'
SMALL = {   # path under DATA -> url (the same sources and revisions as agent/data/manifest.py)
    'perception_test/mc_question_train_annotations.zip': PT + 'zip_data/mc_question_train_annotations.zip',
    'perception_test/cut_frame_mapping_train.json': PT + 'misc/cut_frame_mapping_train.json',
    'vsr/dev.jsonl': HF + 'cambridgeltl/vsr_random/resolve/b2053328fafdd018ff56cf1dfa9643caaa4e69b8/dev.jsonl',
    'chartqa/data/val-00000-of-00001.parquet': HF + 'ahmed-masry/ChartQA/resolve/af8b6f5c08c95085271561c2a3f9d15f2b5a9031/data/val-00000-of-00001.parquet',
    'visual_cot/metadata/gqa_cot_train.jsonl': HF + 'deepcs233/Visual-CoT/resolve/223d2d8c1146fda2bb918801b8276c587b78b61c/metadata/gqa_cot_train.jsonl',
}
BIG = {'pt': PT + 'zip_data/train_videos.zip', 'gqa': 'https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip'}


# ------------------------------------------------------------------------------------------------ downloads
def _session():
    import requests
    return requests.Session()


def get_small(rel):
    p = os.path.join(DATA, rel)
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        r = _session().get(SMALL[rel], timeout=300); r.raise_for_status()
        open(p + '.part', 'wb').write(r.content); os.replace(p + '.part', p)
        print(f'  downloaded {rel} ({len(r.content) / 2**20:.1f} MB)', flush=True)
    return p


class RangeFile(io.RawIOBase):
    """A remote file read with HTTP Range requests, so zipfile can pull single members out of a 20 GB archive."""
    BLOCK = 4 * 2**20

    def __init__(self, url):
        self.url, self.s, self.pos, self.blocks, self.fetched = url, _session(), 0, {}, 0
        r = self.s.get(url, headers={'Range': 'bytes=0-0'}, timeout=120); r.raise_for_status()
        self.size = int(r.headers['Content-Range'].rsplit('/', 1)[1])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _block(self, k):
        if k not in self.blocks:
            a, b = k * self.BLOCK, min(self.size, (k + 1) * self.BLOCK) - 1
            for attempt in range(5):
                try:
                    r = self.s.get(self.url, headers={'Range': f'bytes={a}-{b}'}, timeout=300); r.raise_for_status()
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(3 * (attempt + 1))
            if len(self.blocks) > 12:   # keep memory bounded; the directory blocks are simply fetched again if needed
                self.blocks.pop(next(iter(self.blocks)))
            self.blocks[k] = r.content; self.fetched += len(r.content)
        return self.blocks[k]

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            k, o = divmod(self.pos, self.BLOCK)
            chunk = self._block(k)[o:o + n]
            out += chunk; self.pos += len(chunk); n -= len(chunk)
        return bytes(out)


_RZ = {}


def remote_zip(key):
    if key not in _RZ:
        _RZ[key] = zipfile.ZipFile(RangeFile(BIG[key]))
    return _RZ[key]


# ------------------------------------------------------------------------------------------------ items (as in e6a.py)
def items_d1(rng):
    d = json.loads(zipfile.ZipFile(get_small('perception_test/mc_question_train_annotations.zip')).read('mc_question_train.json'))
    qs = [dict(id=f"{vid}:{q['id']}", group=vid, kind='mc', question=q['question'], options=q['options'], label=int(q['answer_id']),
               video=vid, n_frames=d[vid]['metadata']['num_frames'], tags=q['tag'])
          for vid in sorted(d) for q in d[vid]['mc_question'] if TAGS & set(q['tag'])]
    return [qs[i] for i in rng.permutation(len(qs))[:N_CAL + N_SCORE]]


def vsr_items():
    from agent.photo_packets import REL
    out = []
    for line in open(get_small('vsr/dev.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        out.append(dict(image=r['image'], folder=r['image_link'].split('/')[-2], caption=r['caption'], relation=r['relation'],
                        label=int(r['label']), measurable=r['relation'] in REL))
    return out


def items_d2(rng):
    its = vsr_items()
    idx = [i for i, it in enumerate(its) if it['measurable']]
    out = []
    for i in rng.permutation(idx)[:N_CAL + N_SCORE]:
        it = its[int(i)]
        out.append(dict(id=f'vsr_dev:{int(i)}', group=it['image'], kind='yn', question=it['caption'], label=it['label'],
                        dev_index=int(i), image=it['image'], folder=it['folder'], relation=it['relation']))
    return out


_CQ = None


def chartqa():
    """The 'human' rows of ChartQA val, in file order: (columns as lists, original row numbers)."""
    global _CQ
    if _CQ is None:
        import pyarrow.parquet as pq
        t = pq.read_table(get_small('chartqa/data/val-00000-of-00001.parquet'))
        typ = t.column('type').to_pylist()
        keep = [i for i, x in enumerate(typ) if x == 'human']
        _CQ = (t, keep)
    return _CQ


def items_d3(rng):
    t, keep = chartqa()
    name, query, label = (t.column(c).to_pylist() for c in ('imgname', 'query', 'label'))
    return [dict(id=f'chartqa_val:{int(i)}', group=name[keep[i]], kind='open', question=query[keep[i]], label=str(label[keep[i]]),
                 imgname=name[keep[i]], row=int(i)) for i in rng.permutation(len(keep))[:N_CAL + N_SCORE]]


def items_d4(rng):
    rows = []
    for line in open(get_small('visual_cot/metadata/gqa_cot_train.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        x1, y1, x2, y2 = r['bboxs'][0]
        if (x2 - x1) * (y2 - y1) < 0.05 * r['width'] * r['height']:
            rows.append(r)
    out, seen = [], set()
    for i in rng.permutation(len(rows)):
        r = rows[int(i)]
        if r['image'] in seen:
            continue
        seen.add(r['image'])
        out.append(dict(id=f"gqa_cot:{r['image']}:{int(i)}", group=r['image'], kind='open', question=r['question'], label=r['answer'],
                        image=r['image'], box=r['bboxs'][0]))
        if len(out) == N_CAL + N_SCORE:
            break
    return out


ITEMS = {'d1': items_d1, 'd2': items_d2, 'd3': items_d3, 'd4': items_d4}


def ddir(d, *more):
    p = os.path.join(OUT, d, *more); os.makedirs(p, exist_ok=True); return p


def load_items(d, n):
    its = json.load(open(os.path.join(ddir(d), f'items_{d}.json')))
    return [it for it in its if it['part'] == 'score'][:n]


# ------------------------------------------------------------------------------------------------ media
def frames_d1(it):
    """16 frames evenly spaced up to the cut frame, long side 448 (sizes rounded to 28), cached as npz: as in e6a.py."""
    p = os.path.join(ddir('d1', 'frames'), it['video'] + '.npz')
    if os.path.exists(p):
        return list(np.load(p)['f'])
    import av
    cut = json.load(open(get_small('perception_test/cut_frame_mapping_train.json'))).get(it['video'], -1)
    last = (cut if cut and cut > 0 else it['n_frames']) - 1
    want = set(np.linspace(0, last, N_FRAMES).round().astype(int).tolist())
    cont = av.open(io.BytesIO(remote_zip('pt').read(f"videos/{it['video']}.mp4"))); cont.streams.video[0].thread_type = 'AUTO'
    fr = []
    for k, f in enumerate(cont.decode(video=0)):
        if k in want:
            im = f.to_image(); s = FRAME_LONG / max(im.size)
            fr.append(np.asarray(im.resize((round(im.width * s / 28) * 28, round(im.height * s / 28) * 28))))
        if k >= last:
            break
    cont.close()
    while len(fr) < N_FRAMES:
        fr.append(fr[-1])
    np.savez(p, f=np.stack(fr[:N_FRAMES]))
    return fr[:N_FRAMES]


def image_file(d, it):
    """The picture of a d2/d3/d4 item at full size, cached under <work>/pilot/<d>/img/."""
    name = it['image'] if d != 'd3' else it['imgname']
    p = os.path.join(ddir(d, 'img'), name.replace('/', '_'))
    if not os.path.exists(p):
        if d == 'd2':
            r = _session().get(f"http://images.cocodataset.org/{it['folder']}/{it['image']}", timeout=120); r.raise_for_status(); raw = r.content
        elif d == 'd3':
            t, keep = chartqa()
            v = t.column('image')[keep[it['row']]].as_py(); raw = v['bytes'] if isinstance(v, dict) else v
        else:
            raw = remote_zip('gqa').read('images/' + it['image'])
        open(p, 'wb').write(raw)
    return p


def media_b64(d, it):
    """[(media type, base64 JPEG)] at the sizes E6a gave its models."""
    if d == 'd1':
        ims = [Image.fromarray(f) for f in frames_d1(it)]
    else:
        im = Image.open(image_file(d, it)).convert('RGB'); m = PIX[d]
        if im.width * im.height > m:
            s = (m / (im.width * im.height)) ** 0.5; im = im.resize((max(28, int(im.width * s)), max(28, int(im.height * s))))
        ims = [im]
    out = []
    for im in ims:
        b = io.BytesIO(); im.save(b, 'JPEG', quality=92); out.append(('image/jpeg', base64.b64encode(b.getvalue()).decode()))
    return out


# ------------------------------------------------------------------------------------------------ prompts, scoring (e6a.py)
LET = 'ABC'


def question_text(d, it):
    if it['kind'] == 'yn':
        return f"Statement: {it['question']}\nIs the statement true for the photo? Answer Yes or No."
    if it['kind'] == 'mc':
        opts = '\n'.join(f'({LET[k]}) {o}' for k, o in enumerate(it['options']))
        return f"Question: {it['question']}\nOptions:\n{opts}\nAnswer with the letter of the correct option."
    return f"Question: {it['question']}\nAnswer with a single word or number."


def _norm(s):
    s = str(s).lower().strip()
    s = ''.join(ch for ch in s if ch not in string.punctuation)
    return ' '.join(w for w in s.split() if w not in ('a', 'an', 'the'))


def _num(s):
    try:
        return float(str(s).replace(',', '').replace('%', '').strip())
    except ValueError:
        return None


def parse(it, text):
    s = text.replace('*', '').strip()   # the model sometimes writes the answer in bold
    if it['kind'] == 'yn':
        m = re.search(r'\b(yes|no|true|false)\b', s, re.I)
        return None if not m else int(m.group(1).lower() in ('yes', 'true'))
    if it['kind'] == 'mc':
        last = ([l.strip() for l in s.splitlines() if l.strip()] or [''])[-1]   # the letter alone on the last line, after some working
        m = re.match(r'\(?([ABC])\)?(?![A-Za-z])', s) or re.fullmatch(r'\(?([ABC])\)?\.?', last) or re.search(r'\(([ABC])\)', s)
        if m:
            return LET.index(m.group(1))
        hit = [k for k, o in enumerate(it['options']) if _norm(o) and _norm(o) in _norm(s)]
        return hit[0] if len(hit) == 1 else None
    lines = [l.strip().strip('*').strip() for l in s.splitlines() if l.strip().strip('*').strip()]
    return lines[-1].rstrip('.').strip() if lines else None   # the last line, in case the working was written out


def loose(it, pred):
    """Small details only, not E6a's rule: right if every word of the reference answer appears in the reply.
    The references are single GQA words ('man'), and a longer true reply ('the man on the roof') fails exact match."""
    return int(pred is not None and bool(_norm(it['label'])) and set(_norm(it['label']).split()) <= set(_norm(pred).split()))


def correct(d, it, pred):
    if pred is None:
        return 0
    if it['kind'] in ('yn', 'mc'):
        return int(pred == it['label'])
    if d == 'd3':
        p, g = _num(pred), _num(it['label'])
        if p is not None and g is not None:
            return int(abs(p - g) <= 0.05 * abs(g)) if g != 0 else int(p == 0)
    return int(_norm(pred) == _norm(it['label']))


# ------------------------------------------------------------------------------------------------ commands
def cmd_prepare(a):
    for d in a.domains.split(','):
        p = os.path.join(ddir(d), f'items_{d}.json')
        if not os.path.exists(p):
            its = ITEMS[d](np.random.default_rng(SEED))
            for k, it in enumerate(its):
                it['part'] = 'cal' if k < N_CAL else 'score'
            json.dump(its, open(p, 'w'), indent=0)
        its = load_items(d, a.n); t0 = time.time()
        for k, it in enumerate(its):
            frames_d1(it) if d == 'd1' else image_file(d, it)
            if (k + 1) % 5 == 0:
                print(f'  {d} media {k + 1}/{len(its)} {time.time() - t0:.0f}s', flush=True)
        mb = sum(z.fp.fetched for z in _RZ.values()) / 2**20
        print(f'{d}: {len(its)} items ready ({NAMES[d]}); read from the remote archives so far: {mb:.0f} MB', flush=True)


def ask_hosted(a, imgs, q):
    """One question to an OpenAI-compatible endpoint (--backend openai): images inline, room for 64 tokens so a short
    lead-in before the answer is not cut off."""
    import urllib.error, urllib.request
    key = os.environ.get(a.key_env) or sys.exit(f'set {a.key_env} first')
    content = [{'type': 'image_url', 'image_url': {'url': f'data:{mt};base64,{b}'}} for mt, b in imgs] + [{'type': 'text', 'text': q}]
    body = dict(model=a.model, max_tokens=64, temperature=0, messages=[{'role': 'user', 'content': content}])
    req = urllib.request.Request(a.base_url.rstrip('/') + '/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    for attempt in range(6):
        try:
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=300) as resp:
                r = json.load(resp)
            u = r.get('usage') or {}
            return r['choices'][0]['message'].get('content') or '', dict(served_model=r.get('model'), sec=round(time.time() - t0, 1),
                                                                         tok_in=u.get('prompt_tokens'), tok_out=u.get('completion_tokens'), tok_think=0)
        except urllib.error.HTTPError as e:
            if e.code not in (408, 409, 429) and e.code < 500 or attempt == 5:
                raise RuntimeError(f'HTTP {e.code}: {e.read()[:300]!r}')
        except (OSError, KeyError, ValueError):
            if attempt == 5:
                raise RuntimeError('no usable reply')
        time.sleep(min(60, 2 ** attempt))


def cmd_run(a):
    from api_twin_eval import ask_claude_cli
    hosted = a.backend == 'openai'
    stem = ('api_' + re.sub(r'[^A-Za-z0-9]+', '_', a.model)) if hosted else f'claude_{a.model}'
    lock = threading.Lock()
    for d in a.domains.split(','):
        its = load_items(d, a.n)
        out = os.path.join(ddir(d), stem + '.jsonl')
        done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
        todo = [it for it in its if it['id'] not in done]
        print(f'{d}: {len(its)} items, {len(done)} done, {len(todo)} to do -> {out}', flush=True)

        def one(it, d=d, out=out):
            imgs = media_b64(d, it)
            q = ('These are 16 frames of a video, in order.\n' if d == 'd1' else '') + question_text(d, it)
            if it['kind'] == 'open':   # added after the first pilot run: without it the model wrote out its working
                q += ' Reply with only the final answer, nothing else.'
            try:
                text, info = ask_hosted(a, imgs, q) if hosted else ask_claude_cli(a.model, imgs, q)
            except (RuntimeError, OSError) as e:
                print(f'  failed {it["id"]}: {str(e)[:160]}', flush=True); return
            pred = parse(it, text)
            row = dict(id=it['id'], domain=d, model=a.model, question=it['question'], label=it['label'], text=text[-400:], pred=pred,
                       correct=correct(d, it, pred), loose=loose(it, pred) if d == 'd4' else None, no_answer=int(pred is None), **info)
            with lock:
                open(out, 'a').write(json.dumps(row) + '\n')

        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, todo))
    cmd_report(a)


NOTE_SYSTEM = 'You write short notes about videos for another model that will answer a question. Follow the requested format exactly.'
NOTE_PROMPT = """These are 16 frames of a video, in order.
{q}

Write four labelled lines, in this order and with nothing else:
OBSERVATIONS: <at most 80 words. Only what can be seen in the frames, frame by frame where it matters for the question. No guesses about anything that is hidden or out of view, and no conclusion.>
TIMELINE: <at most 50 words. What happened to the objects the question is about, in order, including where each one is while it is hidden or out of view. Do not answer the question.>
FACT: <at most 25 words. The one fact that decides the question, as a plain statement. Do not name an option letter.>
ANSWER: <the letter of the correct option>"""
LEVELS = ('OBSERVATIONS', 'TIMELINE', 'FACT', 'ANSWER')


def parse_note(text):
    """The four labelled lines of a note reply -> dict (None for a missing line)."""
    t = text.replace('*', '')
    out = {}
    for k, lab in enumerate(LEVELS):
        nxt = '|'.join(LEVELS[k + 1:]) or '$^'
        m = re.search(rf'{lab}\s*:\s*(.*?)(?=\n\s*(?:{nxt})\s*:|\Z)', t, re.S)
        out[lab.lower()] = m.group(1).strip() if m else None
    return out


def cmd_notes(a):
    """Video only: the strong model writes the same facts at three levels of processing (what was seen, what happened
    to the objects, the deciding fact) plus its answer, in one reply, so the three levels come from one reading."""
    from api_twin_eval import ask_claude_cli
    d = 'd1'; its = load_items(d, a.n); lock = threading.Lock()
    out = os.path.join(ddir(d), f'notes_{a.model}.jsonl')
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    todo = [it for it in its if it['id'] not in done]
    print(f'{d}: {len(its)} items, {len(done)} done, {len(todo)} to do -> {out}', flush=True)

    def one(it):
        try:
            text, info = ask_claude_cli(a.model, media_b64(d, it), NOTE_PROMPT.format(q=question_text(d, it)), system=NOTE_SYSTEM)
        except (RuntimeError, OSError) as e:
            print(f'  failed {it["id"]}: {str(e)[:160]}', flush=True); return
        n = parse_note(text); pred = parse(it, n['answer'] or '')
        row = dict(id=it['id'], domain=d, model=a.model, video=it['video'], tags=it.get('tags'), question=it['question'], options=it['options'],
                   label=it['label'], reply=text, **{k: n[k] for k in ('observations', 'timeline', 'fact')}, pred=pred,
                   correct=correct(d, it, pred), format_ok=int(all(n[k] for k in n)),
                   words={k: len((n[k] or '').split()) for k in ('observations', 'timeline', 'fact')}, **info)
        with lock:
            open(out, 'a').write(json.dumps(row) + '\n')

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    rows = [json.loads(l) for l in open(out)]
    print(f"notes: {len(rows)} written, format ok {sum(r['format_ok'] for r in rows)}, the note's own answer right "
          f"{100 * np.mean([r['correct'] for r in rows]):.1f}%, median words " +
          ', '.join(f"{k} {int(np.median([r['words'][k] for r in rows]))}" for k in ('observations', 'timeline', 'fact')))


def cmd_report(a):
    rng = np.random.default_rng(0); res = {}
    print('\n| domain | model | right % [95% range] | n | no answer | s per question | thinking tokens per question |\n|---|---|---|---|---|---|---|')
    for d in ('d1', 'd2', 'd3', 'd4'):
        for f in sorted(os.listdir(ddir(d))):
            if not (f.startswith(('claude_', 'api_')) and f.endswith('.jsonl')):
                continue
            rows = [json.loads(l) for l in open(os.path.join(ddir(d), f))]
            by_id = {it['id']: it for it in json.load(open(os.path.join(ddir(d), f'items_{d}.json')))}
            for r in rows:   # scored again from the saved reply, so a change to parse() needs no new calls
                it = by_id[r['id']]; pred = parse(it, r['text'])
                r.update(pred=pred, correct=correct(d, it, pred), no_answer=int(pred is None), loose=loose(it, pred) if d == 'd4' else None)
            open(os.path.join(ddir(d), f), 'w').write(''.join(json.dumps(r) + '\n' for r in rows))
            c = np.array([r['correct'] for r in rows])
            bs = [c[rng.integers(0, len(c), len(c))].mean() for _ in range(2000)]
            s = dict(model=rows[0].get('served_model') or rows[0]['model'], acc=round(100 * c.mean(), 1),
                     ci=[round(100 * float(np.percentile(bs, q)), 1) for q in (2.5, 97.5)], n=len(c), no_answer=int(sum(r['no_answer'] for r in rows)),
                     sec=round(float(np.mean([r['sec'] for r in rows])), 1), think=round(float(np.mean([r.get('tok_think') or 0 for r in rows]))),
                     chance=CHANCE[d], loose=round(100 * float(np.mean([r['loose'] for r in rows])), 1) if d == 'd4' else None)
            res[f'{d}/{f[:-6]}'] = s
            print(f"| {NAMES[d]} | {s['model']} | {s['acc']} [{s['ci'][0]}, {s['ci'][1]}] | {s['n']} | {s['no_answer']} | {s['sec']} | {s['think']} |"
                  + (f"  (word-match: {s['loose']})" if d == 'd4' else ''))
    json.dump(res, open(os.path.join(OUT, 'pilot_summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('prepare', 'run', 'notes', 'report'))
    ap.add_argument('--n', type=int, default=20, help='first n scoring items of each domain')
    ap.add_argument('--backend', choices=('claude_cli', 'openai'), default='claude_cli')
    ap.add_argument('--base_url', default='https://openrouter.ai/api/v1'); ap.add_argument('--key_env', default='OPENROUTER_API_KEY')
    ap.add_argument('--domains', default='d1,d2,d3,d4'); ap.add_argument('--model', default='sonnet'); ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    dict(prepare=cmd_prepare, run=cmd_run, notes=cmd_notes, report=cmd_report)[a.cmd](a)
