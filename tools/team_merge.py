"""Validate, rescore and summarize team submissions (INSTRUCTIONS_v2 sections 4.2, 5.2; reviews v0.6 C3, v0.7 R01/R06).

    python -m tools.team_merge validate  --root results/team_2026_12_09
    python -m tools.team_merge summarize --root results/team_2026_12_09 --private <dir with <run_id>/predictions-<sha>.jsonl>
                                         --bundles <dir with <bundle_id>/> [--output .../central] [--partial]

validate: every submission passes the strict shared validator (agent/team/submission.py); no duplicate row keys
across submissions; an item, a media group or an image (by content hash) never appears in two splits across all
submissions; comparison manifests (comparisons/<name>.json: {"domain", "runs": [...], "required_arms": [...]}) name
runs on the same domain, bundle, split, item set, resolved config and release, which together cover the required arms.

summarize: numbers come ONLY from submissions that validate AND are centrally rescored from their private predictions
against the original bundle; groups and image identities come from that verified bundle. The summary is
"authoritative" only if EVERY run verifies; otherwise it is refused (non-zero exit) unless --partial is given, in which
case it is labelled "partial" and lists the included and excluded runs (review v0.8 N5).

Plain: before anything is pooled, each result folder is checked, the central scorer re-marks every answer itself, and
results that cannot be checked are kept out of the official tables.
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def submissions(root):
    out = []
    for member in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        mp = os.path.join(root, member)
        if not os.path.isdir(mp) or member in ('central', 'comparisons'):
            continue
        for domain in sorted(os.listdir(mp)):
            dp = os.path.join(mp, domain)
            for run_id in sorted(os.listdir(dp)) if os.path.isdir(dp) else []:
                out.append((member, domain, run_id, os.path.join(dp, run_id)))
    return out


def validate(root, owners=None):
    from agent.team import submission
    owners = owners or json.load(open(os.path.join(REPO, 'configs/team/owners.json'), encoding='utf-8'))
    probs, seen, where, runs = [], set(), {}, {}
    if not os.path.isdir(root):                           # a mistyped path must never look like a clean run (v0.9 S5)
        return [f'results root {root} does not exist or is not a folder'], {}
    found = submissions(root)
    if not found:
        probs.append(f'no submissions found under {root}')
    for member, domain, run_id, p in found:
        if '.tmp-' in run_id:
            probs.append(f'{p}: leftover temporary export'); continue
        P, M, rows = submission.validate(p, owners)
        probs += [f'{p}: {x}' for x in P]
        if M is None:
            continue
        for r in rows:
            k = (r['run_id'], r['item_id'], r['route'], r['arm'])
            if k in seen:
                probs.append(f'duplicate row across submissions {k}')
            seen.add(k)
            keys = [('item', r['item_id']), ('group', r['group_id'])] + [('image', h) for h in r.get('media_sha256') or []]
            for key in keys:
                prev = where.setdefault(key, r['split'])
                if prev != r['split']:
                    probs.append(f'{key[0]} {str(key[1])[:16]} appears in splits {prev} and {r["split"]}')
        runs[run_id] = dict(M=M, rows=rows, path=p, problems=P)
    cdir = os.path.join(root, 'comparisons')
    for f in sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []:
        C = json.load(open(os.path.join(cdir, f), encoding='utf-8'))
        rs = [runs.get(x) for x in C.get('runs', [])]
        if not rs or any(r is None for r in rs):
            probs.append(f'comparison {f}: missing or unknown run ids'); continue
        keys = {(r['M']['domain'], r['M']['bundle_digest'], r['M']['split'], r['M']['item_ids_sha256'],
                 r['M']['resolved_sha256'], r['M']['release']) for r in rs}
        if len(keys) != 1:
            probs.append(f'comparison {f}: runs differ in domain/bundle/split/items/resolved config/release')
        arms = set().union(*(set(r['M']['arms']) for r in rs))
        need = set(C.get('required_arms') or [])
        if not need or not need <= arms:
            probs.append(f'comparison {f}: required_arms {sorted(need)} not all covered (have {sorted(arms)})')
        if any(r['M'].get('status', {}).get('state') != 'complete' for r in rs):
            probs.append(f'comparison {f}: includes an incomplete attempt')
    return probs, runs


def summarize(root, output, private_root=None, bundles_root=None, partial=False, repo=None):
    """Authoritative only if EVERY submitted run validates and is centrally rescored (review v0.8 N5), and at least
    one run exists (v0.9 S5). With partial=True, a labelled partial summary lists the included and excluded runs; it
    is never authoritative. Eligibility is judged against each run's OWN release, resolved from the Git tags of
    `repo` (v0.9 S1); a release that cannot be resolved makes the run 'unverified', not eligible."""
    from agent.team import artifacts, scoring, submission
    repo = repo or REPO
    contexts = {}

    def release_ctx(name):
        if name not in contexts:
            try:
                contexts[name] = submission.load_release_context(repo, name)
            except (artifacts.ReleaseError, ValueError):
                contexts[name] = None
        return contexts[name]
    probs, runs = validate(root)
    out = dict(kind=None, problems=list(probs), runs={}, excluded=[])
    if probs and not partial:
        raise SystemExit(json.dumps(dict(error='validation failed; no authoritative summary', problems=probs[:50])))
    media_split = {}
    for run_id, R in runs.items():
        M = R['M']
        pred = os.path.join(private_root, run_id, M['predictions_file']) if private_root else None
        bundle = os.path.join(bundles_root, M['bundle_id']) if bundles_root else None
        if R['problems'] or not pred or not bundle:
            out['excluded'].append(dict(run_id=run_id, reason='invalid' if R['problems'] else 'no private predictions/bundle'))
            continue
        P, scores, canon, bmeta = submission.rescore(R['path'], pred, bundle)
        if P:
            out['excluded'].append(dict(run_id=run_id, reason='rescoring failed', problems=P[:10]))
            continue
        for i, c in canon.items():                        # cross-bundle image identity from VERIFIED bundles (N1)
            for h in c['media']:
                prev = media_split.setdefault(h, (c['split'], run_id))
                if prev[0] != c['split']:
                    out['problems'].append(f'image {h[:12]} is in split {prev[0]} ({prev[1]}) and {c["split"]} ({run_id})')
        ids = M['item_ids']
        groups = {i: canon[i]['group'] for i in ids}      # canonical groups, never the submitted ones (N1)
        by = {arm: {i: scores[(i, arm)] for i in ids} for arm in M['arms']}
        acc = {arm: 100.0 * sum(v.values()) / len(ids) for arm, v in by.items()}
        pairs = {f'{u} - note_skip': scoring.paired(by[u], by['note_skip'], groups)
                 for u in M['arms'] if u != 'note_skip' and 'note_skip' in by}
        rel = None if str(M.get('release', '')).startswith('candidate:') else release_ctx(M.get('release'))
        elig = submission.eligibility(M, bmeta, R['rows'], rel)
        out['runs'][run_id] = dict(domain=M['domain'], member=M['member'], code_status=M['code_status'], accuracy=acc,
                                   paired=pairs, n_items=len(ids), groups=len(set(groups.values())),
                                   centrally_rescored=True, eligible_for_claims=elig['eligible'],
                                   eligibility_reasons=elig['reasons'])
    complete = not out['problems'] and not out['excluded']
    if not complete and not partial:
        raise SystemExit(json.dumps(dict(error='not every run could be verified; no authoritative summary',
                                         excluded=out['excluded'], problems=out['problems'][:50])))
    out['kind'] = 'authoritative' if complete and not partial else 'partial'
    out['included'] = sorted(out['runs'])
    os.makedirs(output, exist_ok=True)
    json.dump(out, open(os.path.join(output, 'summary.json'), 'w', encoding='utf-8'), indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=['validate', 'summarize'])
    ap.add_argument('--root', required=True)
    ap.add_argument('--output'); ap.add_argument('--private'); ap.add_argument('--bundles')
    ap.add_argument('--partial', action='store_true')
    ap.add_argument('--repo', help="checkout whose release tags resolve each run's release (default: this repo)")
    a = ap.parse_args(argv)
    if a.cmd == 'validate':
        probs, runs = validate(a.root)
        print(json.dumps(dict(valid=not probs, runs=len(runs), problems=probs[:50])))
        return 0 if not probs else 1
    out = summarize(a.root, a.output or os.path.join(a.root, 'central'), a.private, a.bundles, a.partial, a.repo)
    print(json.dumps(dict(kind=out['kind'], runs=len(out['runs']), excluded=len(out['excluded']))))
    return 0 if out['kind'] == 'authoritative' else 1


if __name__ == '__main__':
    sys.exit(main())
