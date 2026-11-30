"""Does the model's confidence tell right answers from wrong ones?

Reads a result file whose rows carry 'margin' (logit of option 1 minus option 0, saved by sts.py and distill.py) and
reports, for the twin questions (differs) and for the other questions separately:
  - accuracy, and the mean confidence of right and of wrong answers (confidence = sigmoid(|margin|), 0.5 to 1)
  - AUROC of confidence as a detector of right answers (0.5 = confidence carries no information)
  - accuracy in each quarter of the questions ordered by confidence
and, for the twin pairs, how often both twins get the same answer and how far apart their margins are.

    python confidence_report.py res_m_w_conf.jsonl
"""
import json
import sys

import numpy as np


def auroc(conf, ok):
    """Probability that a right answer has higher confidence than a wrong one (ties count half)."""
    pos, neg = conf[ok == 1], conf[ok == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def report(name, rows):
    rows = [r for r in rows if r.get('margin') is not None]
    if not rows:
        print(f'{name}: no rows with a margin'); return
    conf = 1 / (1 + np.exp(-np.abs([r['margin'] for r in rows])))
    ok = np.array([r['correct'] for r in rows])
    print(f'\n{name}: {len(rows)} answers, accuracy {100 * ok.mean():.1f}')
    for lab, m in (('right', ok == 1), ('wrong', ok == 0)):
        if m.any():
            q = np.percentile(conf[m], [25, 50, 75])
            print(f'  confidence when {lab}: mean {conf[m].mean():.3f}, quartiles {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f}  (n={int(m.sum())})')
    print(f'  AUROC (confidence detects right answers): {auroc(conf, ok):.3f}')
    order = np.argsort(conf)
    for j, part in enumerate(np.array_split(order, 4)):
        print(f'  quarter {j + 1} by confidence ({conf[part].min():.3f} to {conf[part].max():.3f}): accuracy {100 * ok[part].mean():.1f}')


def twin_pairs(rows):
    """How much the answer depends on what differs between the twins (everything but the last frame)."""
    by = {}
    for r in rows:
        if r.get('differs') and r.get('pair') is not None and r.get('margin') is not None:
            by.setdefault((r['pair'], r['t'], r['qtype']), []).append(r)
    pairs = [v for v in by.values() if len(v) == 2]
    if not pairs:
        return
    same = np.mean([(a['margin'] > 0) == (b['margin'] > 0) for a, b in pairs])
    both = np.mean([a['correct'] and b['correct'] for a, b in pairs])
    gap = np.median([abs(a['margin'] - b['margin']) for a, b in pairs])
    size = np.median([abs(r['margin']) for v in pairs for r in v])
    print(f'\ntwin pairs: {len(pairs)}, both right {100 * both:.1f}, same answer on both twins {100 * same:.1f}')
    print(f'  median |margin of twin 0 - margin of twin 1| {gap:.3f}; median |margin| {size:.3f}')


if __name__ == '__main__':
    for line in open(sys.argv[1]):
        res = json.loads(line)
        rows = [r for r in res['rows'] if r.get('mode', 'video') == 'video']
        print(f"== {res.get('arm')} on {res.get('split')}")
        report('twin questions (labels differ between the twins)', [r for r in rows if r.get('differs')])
        report('other questions', [r for r in rows if not r.get('differs')])
        twin_pairs(rows)
