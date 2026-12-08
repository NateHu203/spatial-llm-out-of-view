"""Router outcome-table READER (R0). Fitting comes later (step 6), on final-version development outcomes only.

Plain: turns exported result rows into one table per question: for each way of answering (arm), was it right and
what did it cost. It refuses rows that carry anything answer-like as a feature, and keeps failed arms as failures.
"""
import hashlib

FEATURE_BLOCKLIST = ('pred', 'label', 'answer', 'reference', 'gold', 'note', 'question')


def outcome_table(rows, arms, cohort, splits=('dev',)):
    """rows: exported per-item rows (with 'score'); cohort: the explicit list of run_ids to use (v0.7 R08).
    -> ({item_id: {arm: (score, ms)}}, report). Duplicates (same item and arm twice) are an error, never overwritten."""
    T, groups, missing = {}, {}, {}
    cohort = set(cohort)
    for r in rows:
        if r['run_id'] not in cohort or r['split'] not in splits or r.get('evidence') == 'oracle':
            continue
        bad = [k for k in r if k in FEATURE_BLOCKLIST]
        if bad:
            raise ValueError(f'outcome rows must not carry {bad} (row {r["item_id"]}/{r["arm"]})')
        if r['arm'] in T.get(r['item_id'], {}):
            raise ValueError(f'duplicate outcome for {r["item_id"]}/{r["arm"]}: select one attempt per arm')
        score = r.get('score', 0) if r['status'] == 'ok' else 0
        T.setdefault(r['item_id'], {})[r['arm']] = (int(score), float(r.get('ms_total') or 0.0))
        groups[r['item_id']] = r['group_id']
    for i, by_arm in T.items():
        for a in arms:
            if a not in by_arm:
                missing.setdefault(a, []).append(i)
    return T, dict(items=len(T), missing_arms={a: len(v) for a, v in missing.items()}, groups=groups)


def group_folds(groups, k=5, salt='router-v1'):
    """Deterministic fold per media group (every question of a group in the same fold)."""
    return {i: int(hashlib.sha256(f'{salt}|{g}'.encode()).hexdigest(), 16) % k for i, g in groups.items()}


def policy_value(T, choose):
    """Accuracy of a fixed policy over ALL items; an item whose chosen arm has no outcome counts as a failure and is
    reported, never dropped from the denominator (v0.7 R08). Cost is averaged over items with an outcome."""
    acc, cost, n_cost, missing = 0, 0.0, 0, 0
    for i, by in T.items():
        a = choose(i)
        if a in by:
            acc += by[a][0]; cost += by[a][1]; n_cost += 1
        else:
            missing += 1
    n = len(T)
    return dict(n=n, acc=acc / n if n else None, ms=cost / n_cost if n_cost else None, missing=missing)
