"""Answer scoring and grouped intervals (pure; numpy only for the bootstrap).

The answer rules are COPIES of `_norm`, `_num` and `correct` in src/e6a.py (that module imports torch, so it is not
imported here). tests/test_team_scoring.py checks parity against the historical functions on fixed cases.

Plain: a numeric chart answer counts as right within 5% (exactly 0 must be 0); everything else must match after
lower-casing and removing punctuation and the words a/an/the. Failed or aborted rows count as wrong.
"""
import string

SCORER_VERSION = 'team-scoring-v1 (copy of src/e6a.py correct/_norm/_num, 2026-11-26)'


def _norm(s):
    s = str(s).lower().strip()
    s = ''.join(ch for ch in s if ch not in string.punctuation)
    return ' '.join(w for w in s.split() if w not in ('a', 'an', 'the'))


def _num(s):
    try:
        return float(str(s).replace(',', '').replace('%', '').strip())
    except ValueError:
        return None


def correct(domain, kind, label, pred):
    """Historical e6a rule with the item fields passed explicitly. mc/yn: pred and label are option indices."""
    if kind in ('yn', 'mc'):
        return int(pred == label)
    if domain == 'd3':   # ChartQA relaxed accuracy
        p, g = _num(pred), _num(label)
        if p is not None and g is not None:
            return int(abs(p - g) <= 0.05 * abs(g)) if g != 0 else int(p == 0)
        return int(_norm(pred) == _norm(label))
    return int(_norm(pred) == _norm(label))


def score_row(row, item, label):
    """1/0 for a result row; failed or aborted rows are wrong (they stay in the denominator)."""
    if row['status'] != 'ok' or row.get('pred') is None:
        return 0
    return correct(item.domain, item.kind, label.answer, row['pred'])


def boot(diff_by_group, B=10000, seed=1):
    """Paired difference in points with a 95% interval, resampling media groups (all questions of a group kept),
    question-weighted. Same estimator as src/e6a.py boot()."""
    import numpy as np
    keys = sorted(diff_by_group)
    if not keys:
        return None, [None, None]
    rng = np.random.default_rng(seed)
    sums = np.array([sum(diff_by_group[k]) for k in keys], float)
    cnts = np.array([len(diff_by_group[k]) for k in keys], float)
    m = 100 * sums.sum() / cnts.sum()
    idx = rng.integers(0, len(keys), size=(B, len(keys)))
    bs = 100 * sums[idx].sum(1) / cnts[idx].sum(1)
    return round(float(m), 2), [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]


def paired(scores_u, scores_b, groups):
    """scores_*: {item_id: 0/1}; groups: {item_id: group}. Requires identical item sets (paired coverage)."""
    if set(scores_u) != set(scores_b):
        raise ValueError(f'unpaired arms: {len(set(scores_u) ^ set(scores_b))} items differ')
    dg = {}
    for i in scores_u:
        dg.setdefault(groups[i], []).append(scores_u[i] - scores_b[i])
    fixes = sum(1 for i in scores_u if scores_u[i] and not scores_b[i])
    breaks = sum(1 for i in scores_u if scores_b[i] and not scores_u[i])
    est, ci = boot(dg)
    return dict(diff=est, ci=ci, fixes=fixes, breaks=breaks, n=len(scores_u), groups=len(dg))


def macro(acc_by_domain):
    """Macro average over the domains that are present; absent domains are not imputed."""
    vals = [v for v in acc_by_domain.values() if v is not None]
    return (sum(vals) / len(vals), sorted(k for k, v in acc_by_domain.items() if v is not None)) if vals else (None, [])
