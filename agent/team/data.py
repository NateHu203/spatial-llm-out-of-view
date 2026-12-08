"""Question bundles: load, verify and hash (pure; standard library only).

Layout (written by tools/prepare_team_data.py):
    <bundle>/bundle.json                 domain, bundle_id, splits, source revision, licence notes, exporter sha256
    <bundle>/items_<split>.jsonl         public inputs only (schema.Item rows; label-like keys are rejected)
    <bundle>/labels_<split>.jsonl        scorer-only; never present for split 'confirm' in a member bundle
    <bundle>/media/...                   images or frames
    <bundle>/checksums.sha256            "<sha256>  <relative path>" for every file except itself

Plain: a bundle is a folder of questions and pictures. The answers sit in a separate file that only the scorer
reads. Before anything runs, every file is checked against its fingerprint, and every picture group must sit in
exactly one split (train, dev or confirm).
"""
import hashlib
import json
import os
from dataclasses import dataclass, field

from .schema import Item, Label, SchemaError, safe_relpath

CHECKSUMS = 'checksums.sha256'


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


@dataclass
class Bundle:
    root: str
    meta: dict
    items: dict                       # split -> [Item]
    labels: dict = field(default_factory=dict)   # item_id -> Label (only when loaded for scoring)

    @property
    def domain(self):
        return self.meta['domain']

    def all_items(self, split=None):
        return [it for s, its in self.items.items() if split in (None, s) for it in its]


def load_bundle(root, splits=None, with_labels=False):
    meta = json.load(open(os.path.join(root, 'bundle.json'), encoding='utf-8'))
    items = {}
    for s in meta['splits']:
        if splits and s not in splits:
            continue
        rows = read_jsonl(os.path.join(root, f'items_{s}.jsonl'))
        its = [Item.from_row(r) for r in rows]
        if any(it.split != s or it.domain != meta['domain'] for it in its):
            raise SchemaError(f'items_{s}.jsonl holds an item of another split or domain')
        items[s] = its
    labels = {}
    if with_labels:
        for s in items:
            if s == 'confirm' and meta.get('role') != 'central':
                continue                                     # member bundles never carry confirmation labels
            for r in read_jsonl(os.path.join(root, f'labels_{s}.jsonl')):
                if r['item_id'] in labels:                   # never overwrite silently (review v1.1 U3)
                    raise SchemaError(f'duplicate label for {r["item_id"]}')
                labels[r['item_id']] = Label(r['item_id'], r['answer'], r.get('extra', {}))
    return Bundle(root, meta, items, labels)


def label_splits(meta):
    """Splits whose labels this bundle must carry: every split, except 'confirm' in a member bundle (its labels stay
    central, by design)."""
    return [s for s in meta['splits'] if not (s == 'confirm' and meta.get('role') != 'central')]


def _answer_problem(it, ans):
    if isinstance(ans, bool):
        return 'answer is a boolean'
    if it.kind == 'yn':
        return None if isinstance(ans, int) and ans in (0, 1) else f'yes/no answer must be 0 or 1, got {ans!r}'
    if it.kind == 'mc':
        ok = isinstance(ans, int) and 0 <= ans < len(it.options)
        return None if ok else f'multiple-choice answer must be an option index 0..{len(it.options) - 1}, got {ans!r}'
    ok = isinstance(ans, (str, int, float)) and str(ans).strip() != ''
    return None if ok else f'open answer must be a non-empty string or number, got {ans!r}'


def verify_labels(root, meta, items):
    """Scoring contract (review v1.1 U3): for every split that must carry labels, labels_<split>.jsonl exists and holds
    exactly one valid label per item, with no duplicate or extra ids, and an answer of the right type for the item's
    kind. Checksums prove integrity, not completeness: a bundle can be self-consistent and still unscoreable."""
    probs = []
    for s in label_splits(meta):
        its = {it.item_id: it for it in items.get(s, [])}
        path = os.path.join(root, f'labels_{s}.jsonl')
        if not os.path.exists(path):
            probs.append(f'labels_{s}.jsonl missing ({len(its)} items need labels)'); continue
        try:
            rows = read_jsonl(path)
        except json.JSONDecodeError as e:
            probs.append(f'labels_{s}.jsonl unreadable: {e}'); continue
        seen = set()
        for r in rows:
            iid = r.get('item_id') if isinstance(r, dict) else None
            if iid is None or 'answer' not in r:
                probs.append(f'labels_{s}.jsonl: row without item_id/answer'); continue
            if iid in seen:
                probs.append(f'labels_{s}.jsonl: duplicate label {iid}'); continue
            seen.add(iid)
            if iid not in its:
                probs.append(f'labels_{s}.jsonl: label {iid} has no item in split {s}'); continue
            why = _answer_problem(its[iid], r['answer'])
            if why:
                probs.append(f'labels_{s}.jsonl: {iid}: {why}')
        miss = sorted(set(its) - seen)
        if miss:
            probs.append(f'labels_{s}.jsonl: {len(miss)} item(s) without a label, e.g. {miss[:3]}')
    return probs


def missing_gold_tables(bundle, item_ids):
    """Table-fidelity diagnostic policy (review v1.1 U3): every selected chart must have a gold table, checked before
    any model time is spent. -> ids without one. Needs a bundle loaded with labels (scorer side only)."""
    return [i for i in item_ids if not (bundle.labels.get(i) and bundle.labels[i].extra.get('gold_table'))]


def verify_bundle(root):
    """-> list of problems (empty = valid): checksums, media hashes, path containment, split/group disjointness,
    duplicate ids, label custody, and label completeness/validity for every split that must be scoreable."""
    probs = []
    ck = os.path.join(root, CHECKSUMS)
    if not os.path.exists(ck):
        return [f'missing {CHECKSUMS}']
    listed = {}
    for line in open(ck, encoding='utf-8'):
        if line.strip():
            h, rel = line.rstrip('\n').split('  ', 1)
            listed[rel] = h
    for rel, h in listed.items():
        try:
            p = safe_relpath(root, rel)
        except SchemaError as e:
            probs.append(str(e)); continue
        if not os.path.exists(p):
            probs.append(f'listed file missing: {rel}')
        elif sha256_file(p) != h:
            probs.append(f'hash mismatch: {rel}')
    for dp, _, fs in os.walk(root):
        for f in fs:
            rel = os.path.relpath(os.path.join(dp, f), root).replace(os.sep, '/')
            if rel != CHECKSUMS and rel not in listed:
                probs.append(f'unlisted file: {rel}')
    try:
        b = load_bundle(root)
    except (SchemaError, KeyError, json.JSONDecodeError) as e:
        return probs + [f'cannot load: {e}']
    seen, group_split = set(), {}
    for it in b.all_items():
        if it.item_id in seen:
            probs.append(f'duplicate item id {it.item_id}')
        seen.add(it.item_id)
        if group_split.setdefault(it.group_id, it.split) != it.split:
            probs.append(f'group {it.group_id} appears in two splits')
        for m in it.media:
            try:
                if listed.get(m.path.replace('\\', '/')) != m.sha256:
                    probs.append(f'item {it.item_id}: media {m.path} hash differs from checksums')
            except SchemaError as e:
                probs.append(str(e))
    for h, where in media_overlap([b]).items():           # same image content in two splits (v0.7 R06)
        probs.append(f'image {h[:12]} appears in splits {sorted({s for _, s in where})}')
    if 'confirm' in b.meta['splits'] and b.meta.get('role') != 'central' and os.path.exists(os.path.join(root, 'labels_confirm.jsonl')):
        probs.append('member bundle carries labels_confirm.jsonl')
    probs += verify_labels(root, b.meta, b.items)
    probs += verify_allocation(root, b.meta, b.items)
    return probs


def verify_allocation(root, meta, items):
    """Split membership contract (review v1.3 X2). A bundle that names an allocation must carry it (allocation.json,
    covered by the checksums) with the named SHA-256, and every item must sit in the split, and the group, that the
    allocation assigned. Whether an allocation is REQUIRED, and which ones may support a claim, is the protocol's
    business (allocation_required / allocations), checked at preflight and by eligibility."""
    sha = meta.get('allocation_sha256')
    path = os.path.join(root, 'allocation.json')
    if not sha:
        return ['bundle carries allocation.json but names no allocation_sha256'] if os.path.exists(path) else []
    if not os.path.exists(path):
        return ['allocation.json missing']
    if sha256_file(path) != sha:
        return ['allocation.json differs from bundle.json allocation_sha256']
    try:
        A = json.load(open(path, encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as e:
        return [f'allocation.json unreadable: {e}']
    if A.get('domain') != meta.get('domain'):
        return ['allocation domain differs from the bundle domain']
    where = {}
    for split, groups in (A.get('splits') or {}).items():
        for g in groups:
            for i in g.get('items', []):
                where[i] = (split, g.get('group'))
    probs = []
    for split, its in items.items():
        for it in its:
            got = where.get(it.item_id)
            if got is None:
                probs.append(f'item {it.item_id} is not in the allocation')
            elif got[0] != split:
                probs.append(f'item {it.item_id} is allocated to {got[0]}, not {split}')
            elif not it.group_id.endswith(f':{got[1]}'):
                probs.append(f'item {it.item_id} is in group {it.group_id}, the allocation says {got[1]}')
    return probs[:20]


def bundle_digest(root):
    """Content identity of a bundle = sha256 of its checksum list (which covers every other file)."""
    return sha256_file(os.path.join(root, CHECKSUMS))


def media_overlap(bundles):
    """Media sha256 that appear in more than one (bundle, split); used by the merger for cross-domain/split leaks."""
    where = {}
    for b in bundles:
        for it in b.all_items():
            for m in it.media:
                where.setdefault(m.sha256, set()).add((b.meta['bundle_id'], it.split))
    return {h: sorted(s) for h, s in where.items() if len({x[1] for x in s}) > 1}
