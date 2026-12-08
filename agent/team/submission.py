"""One strict submission validator and the central rescoring (review v0.7 R01, R11). Standard library only.

Used by `team_run export` (on the folder before it is published), `team_run validate-submission` and
`tools.team_merge`. Coverage is checked against the run's independently recorded item list (run_manifest.item_ids,
whose hash is item_ids_sha256), never against whatever rows happen to be present.

Central rescoring: the public folder carries scores but no predictions. The predictions stay private
(<run dir>/predictions.jsonl, hash recorded in run_manifest.predictions_sha256). `rescore` checks that hash and that
the original bundle (labels included) still has the recorded digest, then recomputes every score. Only rescored,
valid submissions are authoritative; anything else is reported as unverified.

Plain: before results are pooled, each folder is checked file by file, every expected question must be present for
every arm, failures must count as wrong, and the central scorer re-marks every answer itself from the private
predictions and the original answer key.
"""
import hashlib
import json
import os

from .artifacts import EXPORT_FILES, file_digest
from .schema import EVIDENCE, ROW_STATUSES, ROUTES

MANIFEST_KEYS = ('run_id', 'member', 'domain', 'split', 'arms', 'item_ids', 'item_ids_sha256', 'n_items', 'bundle_digest',
                 'bundle_id', 'release', 'code_status', 'spec_id', 'attempt_id', 'predictions_sha256', 'predictions_file',
                 'resolved_sha256')
ROW_KEYS = ('run_id', 'item_id', 'group_id', 'split', 'route', 'arm', 'status', 'score', 'evidence')


def items_sha(ids):
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()


def validate(path, owners=None, check_layout=True):
    """-> (problems, manifest or None, rows). Empty problems = structurally valid (not yet rescored)."""
    P = []
    present = sorted(os.listdir(path)) if os.path.isdir(path) else []
    want = sorted(EXPORT_FILES)
    if present != want:
        return [f'files {present} != required {want}'], None, []
    hashes = json.load(open(os.path.join(path, 'artifact_manifest.json'), encoding='utf-8')).get('files', {})
    expect_keys = sorted(f for f in EXPORT_FILES if f != 'artifact_manifest.json')
    if sorted(hashes) != expect_keys:
        return [f'artifact_manifest lists {sorted(hashes)}, must list exactly {expect_keys}'], None, []
    for f, h in hashes.items():
        if file_digest(os.path.join(path, f)) != h:
            P.append(f'hash mismatch {f}')
    M = json.load(open(os.path.join(path, 'run_manifest.json'), encoding='utf-8'))
    miss = [k for k in MANIFEST_KEYS if k not in M]
    if miss:
        return P + [f'run_manifest lacks {miss}'], M, []
    ids = list(M['item_ids'])
    if items_sha(ids) != M['item_ids_sha256'] or len(ids) != M['n_items'] or len(set(ids)) != len(ids):
        P.append('item_ids do not match item_ids_sha256 / n_items')
    if check_layout:
        parts = os.path.normpath(path).split(os.sep)
        if parts[-3:] != [M['member'], M['domain'], M['run_id']]:
            P.append(f'folder {parts[-3:]} disagrees with run_manifest {[M["member"], M["domain"], M["run_id"]]}')
    if owners is not None and M['member'] not in owners['domains'].get(M['domain'], {}).get('submitters', []):
        P.append(f'{M["member"]} does not submit domain {M["domain"]}')
    rows = [json.loads(x) for x in open(os.path.join(path, 'per_item_metrics.jsonl'), encoding='utf-8') if x.strip()]
    if not rows:
        P.append('no rows')
    seen, idset = set(), set(ids)
    for r in rows:
        mk = [k for k in ROW_KEYS if k not in r]
        if mk:
            P.append(f'row lacks {mk}'); continue
        k = (r['run_id'], r['item_id'], r['route'], r['arm'])
        if k in seen:
            P.append(f'duplicate row {k}')
        seen.add(k)
        if r['run_id'] != M['run_id']:
            P.append(f'row of another run {r["run_id"]}')
        if r['split'] != M['split']:
            P.append(f'row {r["item_id"]} split {r["split"]} != {M["split"]}')
        if r['route'] not in ROUTES or r['arm'] not in M['arms']:
            P.append(f'row {r["item_id"]}: route/arm {r["route"]}/{r["arm"]} not requested')
        if r['evidence'] not in EVIDENCE or r['status'] not in ROW_STATUSES:
            P.append(f'row {r["item_id"]}/{r["arm"]}: bad evidence/status')
        if r['score'] not in (0, 1):
            P.append(f'row {r["item_id"]}/{r["arm"]}: score must be 0 or 1')
        if r['status'] != 'ok' and r['score'] != 0:
            P.append(f'row {r["item_id"]}/{r["arm"]}: {r["status"]} row with a nonzero score')
        if r['item_id'] not in idset:
            P.append(f'row for an item outside the run: {r["item_id"]}')
        mh = r.get('media_sha256')
        if not isinstance(mh, list) or not mh or not all(isinstance(h, str) and len(h) == 64 for h in mh):
            P.append(f'row {r["item_id"]}/{r["arm"]}: media_sha256 must list the item image hashes')
    per_item = {}
    for r in rows:                                        # one group and one image set per item across arms (v0.8 N1)
        if 'group_id' in r:
            per_item.setdefault(r['item_id'], set()).add((r['group_id'], tuple(r.get('media_sha256') or [])))
    for i, v in per_item.items():
        if len(v) > 1:
            P.append(f'item {i}: arms disagree on group/media')
    for arm in M['arms']:
        have = {r['item_id'] for r in rows if r['arm'] == arm}
        if have != idset:
            P.append(f'arm {arm} covers {len(have & idset)} of {len(idset)} selected items')
    m = json.load(open(os.path.join(path, 'metrics.json'), encoding='utf-8'))
    if m.get('n_items') != M['n_items']:
        P.append(f'metrics n_items {m.get("n_items")} != run n_items {M["n_items"]}')
    return P, M, rows


def rescore(path, predictions_path, bundle_root):
    """Central rescoring from private predictions and the original bundle (reviews v0.7 R01, v0.8 N1).

    Every row's group and image hashes are compared with the VERIFIED bundle, and the canonical metadata the central
    statistics use comes from the bundle, never from the submitted rows. The private prediction keys must equal the
    row keys exactly (duplicates and extras are errors).
    -> (problems, {(item, arm): score}, canon {item_id: dict(group, media, split)}, bundle meta)."""
    from . import data, scoring
    P, M, rows = validate(path, check_layout=False)
    if M is None:
        return P, {}, {}, {}
    if not os.path.exists(predictions_path) or file_digest(predictions_path) != M['predictions_sha256']:
        return P + ['private predictions missing or not the exported ones'], {}, {}, {}
    if data.verify_bundle(bundle_root) or data.bundle_digest(bundle_root) != M['bundle_digest']:
        return P + ['bundle changed since the run (labels or media)'], {}, {}, {}
    b = data.load_bundle(bundle_root, splits=[M['split']], with_labels=True)
    items = {it.item_id: it for it in b.all_items()}
    missing_items = [i for i in M['item_ids'] if i not in items]
    if missing_items:
        return P + [f'selected items not in the bundle: {missing_items[:3]}'], {}, {}, {}
    canon = {i: dict(group=items[i].group_id, media=[m.sha256 for m in items[i].media], split=items[i].split)
             for i in M['item_ids']}
    plist = [json.loads(x) for x in open(predictions_path, encoding='utf-8') if x.strip()]
    pkeys = [(r['item_id'], r['arm']) for r in plist]
    if len(pkeys) != len(set(pkeys)):
        P.append('private predictions contain duplicate keys')
    rkeys = {(r['item_id'], r['arm']) for r in rows}
    if set(pkeys) != rkeys:
        P.append(f'private prediction keys differ from the rows ({len(set(pkeys) ^ rkeys)} keys)')
    preds = dict(zip(pkeys, plist))
    scores = {}
    for r in rows:
        key = (r['item_id'], r['arm'])
        c = canon.get(r['item_id'])
        if c is None:
            continue
        if r.get('group_id') != c['group'] or list(r.get('media_sha256') or []) != c['media']:
            P.append(f'row {key}: group/media metadata differ from the bundle')
        pr = preds.get(key)
        if pr is None or pr['status'] != r['status']:
            P.append(f'prediction missing or status differs for {key}'); continue
        s = scoring.score_row(pr, items[r['item_id']], b.labels[r['item_id']])
        if s != r['score']:
            P.append(f'submitted score {r["score"]} != central score {s} for {key}')
        scores[key] = s
    return P, scores, canon, b.meta


# Fields an exported run_manifest.json adds to the approved job specification S. Execution identity = S (hashed to
# spec_id before any model work); everything below is attempt or publication metadata and is dropped when the
# specification is re-hashed (review v1.2 V1). Publication fields stay protected by artifact_manifest.json and the
# finalization record; leaving them out of spec_id does not make them editable. tools/team_run.py checks at export
# that removing these fields gives back exactly S, so a new unclassified field fails the export instead of silently
# making every run ineligible.
ATTEMPT_FIELDS = ('run_id', 'attempt_id', 'spec_id', 'status', 'item_ids', 'predictions_sha256', 'predictions_file')
PUBLICATION_FIELDS = ('submitter_inputs',)
SPEC_EXTRA = ATTEMPT_FIELDS + PUBLICATION_FIELDS


def execution_spec(M):
    """The approved job specification inside an exported manifest."""
    return {k: v for k, v in M.items() if k not in SPEC_EXTRA}


class ReleaseContext:
    """What a release actually fixed, read from the release itself (review v0.9 S1), never from the working checkout.

    descriptor: the JSON at <name>-descriptor:docs/team/releases/<name>.json (executable_commit, execution_digest
    {platform}, readiness {domain: {backend: state | {arm: state}}}); descriptor_sha256: hash of its exact bytes;
    read(rel) -> bytes of a file AT the executable commit (configs, protocol, platform locks)."""

    def __init__(self, name, descriptor, descriptor_sha256, read):
        self.name, self.descriptor, self.descriptor_sha256, self.read = name, descriptor, descriptor_sha256, read

    def json(self, rel):
        return json.loads(self.read(rel).decode('utf-8'))


def load_release_context(repo, name):
    """Resolve a release from the local Git tag `<name>-descriptor` and its executable commit. Raises ReleaseError."""
    from .artifacts import _git, sha256_bytes
    raw = _git(repo, 'show', f'{name}-descriptor:docs/team/releases/{name}.json')
    desc = json.loads(raw.decode('utf-8'))
    commit = desc.get('executable_commit')
    if not isinstance(commit, str) or not commit:
        from .artifacts import ReleaseError
        raise ReleaseError(f'descriptor of {name} names no executable commit')
    return ReleaseContext(name, desc, sha256_bytes(raw), lambda rel: _git(repo, 'show', f'{commit}:{rel}'))


def _text_digest(b):
    from .artifacts import sha256_bytes
    try:
        b.decode('utf-8')
        b = b.replace(b'\r\n', b'\n')                     # same rule as artifacts.file_digest
    except UnicodeDecodeError:
        pass
    return sha256_bytes(b)


def eligibility(M, bundle_meta, rows, release=None):
    """The ONE decision whether a run may support a scientific claim (reviews v0.8 N6, v0.9 S1).
    -> dict(eligible, reasons). `release` is a ReleaseContext for M['release'], or None when it is unavailable.

    Internal consistency: the exported specification re-hashes to spec_id; production code, real host, complete
    attempt, deployable rows only.
    Release consistency (everything compared with what the RELEASE fixed, so an old run keeps its verdict when the
    working checkout advances): the descriptor hash; the execution digest for the run's platform; the resolved
    config + protocol digest recomputed from the executable commit; readiness equal to the descriptor's for the
    domain and 'production' for every tool arm; an environment attestation with no mismatch against the release's
    platform lock; model identities for every needed role, agreeing with the release protocol's pins; applicable
    arms per the release config; a bundle whose historical exclusion list is frozen in the release protocol.
    No release context -> 'unverified' (ineligible)."""
    from .artifacts import spec_digest
    R = []
    spec = execution_spec(M)
    if spec_digest(spec) != M.get('spec_id'):
        R.append('exported job specification does not re-hash to spec_id (inconsistent metadata)')
    if M.get('code_status') != 'production':
        R.append(f'code_status {M.get("code_status")!r} is not production')
    if M.get('host') != 'real':
        R.append(f'host {M.get("host")!r} is not the real model host')
    if str(M.get('release', '')).startswith('candidate:') or not M.get('release'):
        R.append('not a released descriptor run')
    if (M.get('status') or {}).get('state') != 'complete':
        R.append('attempt not complete')
    if any(r.get('evidence') != 'deployable' for r in rows):
        R.append('rows include non-deployable (oracle) evidence')
    env = M.get('environment') or {}
    if env.get('mismatches') or not env.get('lock_sha256'):
        R.append(f'environment not attested against the released lock: {list(env.get("mismatches") or ["no lock"])[:3]}')
    if R and any(x.startswith(('not a released', 'code_status')) for x in R):
        return dict(eligible=False, reasons=R)           # no release to compare with
    if release is None or release.name != M.get('release'):
        R.append(f'release {M.get("release")!r} could not be verified (no release context): unverified')
        return dict(eligible=False, reasons=R)
    D = release.descriptor
    if M.get('descriptor_sha256') != release.descriptor_sha256:
        R.append('descriptor hash differs from the released descriptor')
    plat = M.get('platform')
    if M.get('execution_digest') != (D.get('execution_digest') or {}).get(plat):
        R.append(f'execution digest differs from the release for platform {plat!r}')
    try:
        cfg = release.json(M['config_path'])
        proto = release.json(cfg['protocol'])
    except Exception as e:                                # noqa: BLE001  (missing file at the commit, bad JSON)
        R.append(f'release config/protocol unreadable at the executable commit ({type(e).__name__})')
        return dict(eligible=False, reasons=R)
    if spec_digest(dict(config_path=M['config_path'], config=cfg, protocol=proto)) != M.get('resolved_sha256'):
        R.append('resolved config/protocol digest differs from the release')
    want_ready = (D.get('readiness') or {}).get(M.get('domain'))
    if M.get('readiness') != want_ready:
        R.append('readiness differs from the release descriptor')
    bad = [a for a in M.get('arms', []) if cfg['arms'].get(a, 'not_applicable') == 'not_applicable']
    if bad:
        R.append(f'arms not applicable to {cfg["domain"]}: {bad}')
    for a in M.get('arms', []):
        if cfg['arms'].get(a) == 'tool':
            st = (want_ready or {}).get(M.get('backend'))
            st = st.get(a) if isinstance(st, dict) else st
            if st != 'production':
                R.append(f'arm {a} backend {M.get("backend")} readiness {st!r} is not production in the release')
    try:
        inv =release.json('configs/team/runtime_inventory.json')
        lock_sha = _text_digest(release.read(inv['platform_locks'][plat]))
        if env.get('lock_sha256') != lock_sha:
            R.append('environment lock differs from the release lock')
    except Exception as e:                                # noqa: BLE001
        R.append(f'release lock unreadable for platform {plat!r} ({type(e).__name__})')
    from .models import roles_for
    models = M.get('models') or {}
    for role in roles_for(cfg, M.get('arms', []), M.get('backend')):
        got, pin = models.get(role), (proto.get('models') or {}).get(role, {})
        if not isinstance(got, dict) or not got.get('files'):
            R.append(f'model identity missing for role {role}'); continue
        if got.get('repo') != pin.get('repo') or got.get('revision') != pin.get('revision'):
            R.append(f'model {role} is not the release-pinned {pin.get("repo")}@{str(pin.get("revision"))[:12]}')
        for f, h in (pin.get('sha256') or {}).items():
            if got['files'].get(f) != h:
                R.append(f'model {role} file {f} differs from the release pin')
    frozen = (proto.get('historical_exclusions') or {}).get(M.get('domain'), [])
    if (bundle_meta or {}).get('historical_exclusion') != 'applied' or bundle_meta.get('exclusion_manifest_sha256') not in frozen:
        R.append('bundle is not a scientific bundle (historical exclusion missing or not frozen in the release)')
    if M.get('domain') in (proto.get('allocation_required') or []):           # review v1.3 X2
        allowed = (proto.get('allocations') or {}).get(M.get('domain')) or []
        if (bundle_meta or {}).get('allocation_sha256') not in allowed:
            R.append('bundle is not cut from a split allocation frozen in the release')
    return dict(eligible=not R, reasons=R)
