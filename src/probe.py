"""Can a small probe on the 3B's hidden state tell when its answer is wrong, better than its answer probability does?

Plain: the pipeline has to know when the 3B needs help. So far "how sure it is" was the probability of its answer,
and on video that is a weak signal (AUC 0.61 in E4a). Here we save the 3B's internal vector at the point where it is
about to answer, for every question, and train a very small classifier on it to predict "this answer is right".
No larger model and no notes are involved: the labels are the benchmark answers. If the probe is clearly better than
the answer probability, it is a better input for deciding when to ask for help.

Technical:
  items    <work>/pilot/<d>/items_<d>.json, all 400 of each set (strong_pilot.py prepare writes them): d1 Perception Test
           video (3 options), d2 VSR photos (yes / no), d3 ChartQA (number within 5%), d4 Visual CoT small details
  student  Qwen2.5-VL-3B, untrained, bf16; inputs as in strong_pilot.py (16 frames as one video; images at PIX[d]);
           prompt = strong_pilot.question_text
  saved    per question: the hidden state at the last prompt position (where the first answer token is predicted) at
           three depths (half, three quarters, last layer); the answer; its probability (options: softmax over the
           option tokens; open answers: geometric mean of the token probabilities, as in e6a.py); right or wrong
  probe    standardise -> PCA to 32 components -> logistic regression with L2 = 1.0 (all fitted on the training folds
           only; nothing is tuned). Scores for every question come from 5-fold cross-fitting with folds by `group`
           (video / image), seed 0.
           within   trained on the other folds of the same set
           pooled   trained on the other folds of all four sets
           transfer trained on the other three sets only (does it carry over to a kind of question it never saw?)
           +conf    the same as `within` with the answer probability added as one more input
  Reading, fixed before the run:
    - headline: last layer, `within`. The probe is better than the answer probability on a set if
      (AUC probe - AUC probability) has a 95% lower bound above 0 (bootstrap over groups, 2,000 resamples).
    - the other layers and variants are reported beside it and are not used to pick a winner.
    - also printed: the 3B's accuracy on the half of the questions each signal is most sure about.
  The 3B-alone accuracy printed by `train` should be near E6a's 43.0 / 86.5 / 74.2 / 41.0; a large gap means the
  inputs differ from E6a's and should be said in the report.
Commands (from src/):
  python strong_pilot.py prepare --n 300          # question lists and media (downloads)
  python probe.py extract [--domains d1,d2,d3,d4] [--n 400]   # GPU; continues from what is saved
  python probe.py train                            # CPU; prints and saves the report
Outputs: <work>/probe/<d>.npz, <work>/probe/probe_report.md, probe_summary.json.
"""
import argparse, json, os, time, warnings
import numpy as np

warnings.filterwarnings('ignore', message='.*encountered in matmul')   # spurious on macOS builds of numpy

import strong_pilot as S

OUT = os.path.join(S.HERE, 'probe')
STUDENT = 'Qwen/Qwen2.5-VL-3B-Instruct'
NAMES = {'d1': 'video (Perception Test)', 'd2': 'photos (VSR)', 'd3': 'charts (ChartQA)', 'd4': 'small details (Visual CoT)'}
PCA_K, L2, FOLDS, SEED = 32, 1.0, 5, 0


def all_items(d, n):
    return json.load(open(os.path.join(S.ddir(d), f'items_{d}.json')))[:n]


# ------------------------------------------------------------------------------------------------ extract (GPU)
def cmd_extract(a):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    os.makedirs(OUT, exist_ok=True)
    model = AutoModelForImageTextToText.from_pretrained(a.student, device_map='cuda', dtype=torch.bfloat16).eval()
    proc = AutoProcessor.from_pretrained(a.student); tok = proc.tokenizer
    ids = {w: tok.encode(w, add_special_tokens=False)[0] for w in ('Yes', 'No', 'A', 'B', 'C')}

    def enc(d, it):
        if d == 'd1':
            content = [{'type': 'video'}]; kw = dict(videos=[np.stack(S.frames_d1(it))], videos_kwargs=dict(do_sample_frames=False))
        else:
            im = Image.open(S.image_file(d, it)).convert('RGB'); m = S.PIX[d]
            if im.width * im.height > m:
                s = (m / (im.width * im.height)) ** 0.5; im = im.resize((max(28, int(im.width * s)), max(28, int(im.height * s))))
            content = [{'type': 'image'}]; kw = dict(images=[im])
        t = proc.apply_chat_template([{'role': 'user', 'content': content + [{'type': 'text', 'text': S.question_text(d, it)}]}],
                                     add_generation_prompt=True, tokenize=False)
        return {k: v.to('cuda') for k, v in proc(text=[t], return_tensors='pt', **kw).items()}

    for d in a.domains.split(','):
        its = all_items(d, a.n); p = os.path.join(OUT, d + '.npz'); t0 = time.time()
        R = dict(np.load(p, allow_pickle=True)) if os.path.exists(p) else dict(ids=np.array([], dtype=object))
        done = set(R['ids'].tolist()); rows = {k: list(v) for k, v in R.items()}
        for k0 in ('h_half', 'h_3q', 'h_last', 'conf', 'correct', 'group', 'pred', 'part'):
            rows.setdefault(k0, [])
        print(f'{d}: {len(done)} done, {len(its) - len(done)} to do', flush=True)
        for k, it in enumerate(its):
            if it['id'] in done:
                continue
            try:
                e = enc(d, it)
            except Exception as ex:   # a media file that cannot be fetched or read: skipped and counted
                print(f'  skipped {it["id"]}: {str(ex)[:120]}', flush=True); continue
            with torch.no_grad():
                o = model(**e, output_hidden_states=True)
                hs = o.hidden_states; nl = len(hs) - 1
                H = [hs[i][0, -1].float().cpu().numpy() for i in (nl // 2, 3 * nl // 4, nl)]
                lg = o.logits[0, -1].float()
                if it['kind'] in ('yn', 'mc'):
                    keys = ['No', 'Yes'] if it['kind'] == 'yn' else ['A', 'B', 'C']
                    pr = torch.softmax(lg[[ids[x] for x in keys]], 0); pred, conf = int(pr.argmax()), float(pr.max())
                else:
                    del o, hs
                    g = model.generate(**e, max_new_tokens=16, do_sample=False, output_scores=True, return_dict_in_generate=True)
                    new = g.sequences[0, e['input_ids'].shape[1]:]
                    lp = [float(torch.log_softmax(s[0].float(), -1)[t]) for s, t in zip(g.scores, new)]
                    pred = tok.decode(new, skip_special_tokens=True).strip(); conf = float(np.exp(np.mean(lp))) if lp else 0.0
            for name, v in zip(('h_half', 'h_3q', 'h_last'), H):
                rows[name].append(v.astype(np.float32))
            rows['ids'].append(it['id']); rows['conf'].append(conf); rows['correct'].append(S.correct(d, it, pred))
            rows['group'].append(str(it.get('group') or it['id'])); rows['pred'].append(str(pred)); rows['part'].append(it['part'])
            if len(rows['ids']) % 25 == 0 or k == len(its) - 1:
                np.savez(p, **{k1: (np.array(v, dtype=object) if k1 in ('ids', 'group', 'pred', 'part') else np.array(v)) for k1, v in rows.items()})
                print(f'  {d} {len(rows["ids"])}/{len(its)} {time.time() - t0:.0f}s  right so far {100 * np.mean(rows["correct"]):.1f}%', flush=True)
        np.savez(p, **{k1: (np.array(v, dtype=object) if k1 in ('ids', 'group', 'pred', 'part') else np.array(v)) for k1, v in rows.items()})
    json.dump(dict(student=a.student, transformers=__import__('transformers').__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(0)),
              open(os.path.join(OUT, 'versions.json'), 'w'))


# ------------------------------------------------------------------------------------------------ train (CPU, numpy only)
def auc(score, y):
    s, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return float('nan')
    r = np.argsort(np.argsort(s, kind='stable'), kind='stable').astype(float) + 1   # ranks; ties get their mean rank below
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def fit_predict(Xtr, ytr, Xte):
    """standardise -> PCA (PCA_K) -> logistic regression (L2), fitted on the training rows only."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    k = min(PCA_K, A.shape[0] - 1, A.shape[1])
    _, _, Vt = np.linalg.svd(A - A.mean(0), full_matrices=False)
    c = A.mean(0); P = Vt[:k].T
    A, B = (A - c) @ P, (B - c) @ P
    s = A.std(0) + 1e-6; A, B = A / s, B / s
    w, b = np.zeros(k), 0.0
    for _ in range(50):   # Newton steps
        p = 1 / (1 + np.exp(-(A @ w + b))); g = A.T @ (p - ytr) + L2 * w; gb = (p - ytr).sum()
        W = p * (1 - p) + 1e-6
        Hm = (A * W[:, None]).T @ A + L2 * np.eye(k); hb = W.sum(); hx = A.T @ W
        M = np.block([[Hm, hx[:, None]], [hx[None, :], np.array([[hb]])]])
        step = np.linalg.solve(M, np.append(g, gb)); w -= step[:-1]; b -= step[-1]
        if np.abs(step).max() < 1e-6:
            break
    return 1 / (1 + np.exp(-(B @ w + b)))


def folds_of(groups):
    g = sorted(set(groups)); rng = np.random.default_rng(SEED); order = rng.permutation(len(g))
    f = {g[i]: k % FOLDS for k, i in enumerate(order)}
    return np.array([f[x] for x in groups])


def boot_diff(groups, y, s1, s2, n=2000):
    g = sorted(set(groups)); idx = {v: np.where(np.asarray(groups) == v)[0] for v in g}; rng = np.random.default_rng(0); out = []
    for _ in range(n):
        pick = np.concatenate([idx[v] for v in rng.choice(g, len(g))])
        d = auc(s1[pick], y[pick]) - auc(s2[pick], y[pick])
        if d == d:
            out.append(d)
    return auc(s1, y) - auc(s2, y), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def cmd_train(a):
    D = {}
    for d in a.domains.split(','):
        p = os.path.join(OUT, d + '.npz')
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            D[d] = dict(y=z['correct'].astype(float), conf=z['conf'].astype(float), group=[d + ':' + str(x) for x in z['group']],
                        **{k: z[k].astype(np.float64) for k in ('h_half', 'h_3q', 'h_last')})
            D[d]['fold'] = folds_of(D[d]['group'])
    if not D:
        raise SystemExit('nothing extracted yet')
    f = lambda t: '{:+.3f} [{:+.3f}, {:+.3f}]'.format(*t)
    L = ['# Probe on the 3B\'s hidden state: does it tell right answers from wrong ones better than the answer probability?\n',
         f"Probe: standardise, PCA {PCA_K}, logistic regression (L2 {L2}); scores from {FOLDS}-fold cross-fitting by video / image. Headline: last layer, trained within the set.\n",
         '| set | questions | 3B right % | AUC answer probability | AUC probe (last layer, within) | probe minus probability [95% range] |', '|---|---|---|---|---|---|']
    summ, S2 = {}, {}
    for d, x in D.items():
        sc = {}
        for layer in ('h_half', 'h_3q', 'h_last'):
            X = x[layer]; s = np.zeros(len(X))
            for k in range(FOLDS):
                te = x['fold'] == k; s[te] = fit_predict(X[~te], x['y'][~te], X[te])
            sc[layer + ':within'] = s
        X = np.column_stack([x['h_last'], np.tile(x['conf'][:, None], (1, 1))]); s = np.zeros(len(X))
        for k in range(FOLDS):   # +conf: the probe's own score and the probability go into a second, two-input logistic fit
            te = x['fold'] == k; tr = ~te; inner = np.zeros(tr.sum()); fi = x['fold'][tr]
            for j in set(fi):
                m = fi == j; inner[m] = fit_predict(x['h_last'][tr][~m], x['y'][tr][~m], x['h_last'][tr][m])
            s[te] = fit_predict(np.column_stack([inner, x['conf'][tr]]), x['y'][tr],
                                np.column_stack([fit_predict(x['h_last'][tr], x['y'][tr], x['h_last'][te]), x['conf'][te]]))
        sc['h_last:+conf'] = s
        if len(D) > 1:
            s = np.zeros(len(x['y']))
            for k in range(FOLDS):
                te = x['fold'] == k
                Xtr = np.concatenate([o['h_last'][o['fold'] != k] for o in D.values()]); ytr = np.concatenate([o['y'][o['fold'] != k] for o in D.values()])
                s[te] = fit_predict(Xtr, ytr, x['h_last'][te])
            sc['h_last:pooled'] = s
            Xtr = np.concatenate([o['h_last'] for e, o in D.items() if e != d]); ytr = np.concatenate([o['y'] for e, o in D.items() if e != d])
            sc['h_last:transfer'] = fit_predict(Xtr, ytr, x['h_last'])
        S2[d] = sc; y = x['y'].astype(bool)
        head = boot_diff(x['group'], y, sc['h_last:within'], x['conf'])
        L.append(f"| {NAMES.get(d, d)} | {len(y)} | {100 * y.mean():.1f} | {auc(x['conf'], y):.3f} | {auc(sc['h_last:within'], y):.3f} | {f(head)} |")
        summ[d] = dict(n=int(len(y)), acc=float(y.mean()), auc_conf=auc(x['conf'], y), head=head,
                       **{k: dict(auc=auc(v, y), minus_conf=boot_diff(x['group'], y, v, x['conf'])) for k, v in sc.items()})
    L += ['', '## Other layers and ways of training (AUC; in brackets: minus the answer probability, 95% range)\n',
          '| set | half depth | three quarters | last layer | last + probability | pooled over the sets | trained on the other sets only |', '|---|---|---|---|---|---|---|']
    for d in D:
        c = lambda k: f"{summ[d][k]['auc']:.3f} ({f(summ[d][k]['minus_conf'])})" if k in summ[d] else ''
        L.append(f"| {NAMES.get(d, d)} | {c('h_half:within')} | {c('h_3q:within')} | {c('h_last:within')} | {c('h_last:+conf')} | {c('h_last:pooled')} | {c('h_last:transfer')} |")
    L += ['', '## The 3B\'s accuracy on the half of the questions each signal is most sure about (%)\n', '| set | all questions | answer probability | probe (last layer, within) |', '|---|---|---|---|']
    for d, x in D.items():
        top = lambda s: 100 * x['y'][np.argsort(-s, kind='stable')[:len(s) // 2]].mean()
        L.append(f"| {NAMES.get(d, d)} | {100 * x['y'].mean():.1f} | {top(x['conf']):.1f} | {top(S2[d]['h_last:within']):.1f} |")
    v = os.path.join(OUT, 'versions.json')
    L.append('\nModel and versions: ' + (open(v).read() if os.path.exists(v) else 'not recorded'))
    txt = '\n'.join(L); print(txt)
    open(os.path.join(OUT, 'probe_report.md'), 'w').write(txt + '\n')
    json.dump(summ, open(os.path.join(OUT, 'probe_summary.json'), 'w'), indent=1)
    np.savez(os.path.join(OUT, 'probe_scores.npz'), **{f'{d}|{k}': v for d, sc in S2.items() for k, v in sc.items()},
             **{f'{d}|y': D[d]['y'] for d in D}, **{f'{d}|conf': D[d]['conf'] for d in D})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('extract', 'train'))
    ap.add_argument('--domains', default='d1,d2,d3,d4'); ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--student', default=STUDENT)
    a = ap.parse_args()
    dict(extract=cmd_extract, train=cmd_train)[a.cmd](a)
