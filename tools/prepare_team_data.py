"""Build compact question bundles from YiTong's local copies (INSTRUCTIONS_v2 section 5.2).

R0 exporters for all four domains. Running an export on real data needs YiTong's go and a per-source terms check (it
creates files meant for sharing). Historical lists and allocations must be the ones whose SHA-256 is frozen in
configs/team/protocol_v1.json (historical_exclusions, allocations), or the bundle can never support a claim.

D3 (unchanged; its splits come from three separate ChartQA source splits):
    python -m tools.prepare_team_data d3 --out artifacts/data/d3/<bundle_id> --train 600 --dev 300 [--confirm 300 --role central]
        --exclude pilot/e6a/d3/items_d3.json    # REQUIRED for dev/confirm: historical charts never enter them (v0.7 R06)
D1, D2, D4 (review v1.3): ONE frozen allocation per domain, then bundles cut from it:
    python -m tools.prepare_team_data allocate d2 --history pilot/team_exclusions/d2_vsr_historical.json \
        --population supported --dev 300 --confirm 300 --train 600 --report          # capacity only, writes nothing
    python -m tools.prepare_team_data allocate d2 ... --out pilot/team_allocations/d2-v1.json   # refuses on shortfall
    python -m tools.prepare_team_data export --allocation pilot/team_allocations/d2-v1.json --splits train,dev \
        --out artifacts/data/d2/<bundle_id> [--n dev=150]                                      # member view
    python -m tools.prepare_team_data export --allocation ... --splits confirm --role central --out ...   # central view

D1 Perception Test (videos): MC questions tagged object permanence, occlusion, containment or change detection (as
   E6a), from the train and valid annotation files; 16 JPEG frames up to the cut, each with its timestamp. E6a used
   308 train videos and E6b every tagged valid video, so the fresh pool is small (see the capacity report).
D2 VSR (photo relations): every VSR dev/test photo was used by E1-D2 or E6a, so the pool is VSR train;
   --population supported (left/right/above/below, what the spatial tool measures) or broad (adds depth and
   containment), recorded in the allocation with per-item support labels.
D4 Visual CoT GQA (small details): boxes validated first (finite, positive size, inside the image; no clipping), then
   answer box < 5% of the image, one question per image; the decoded image size must match the metadata; the gold box
   goes to the labels only (central crop_gold oracle).

D3 source (local): data/public/chartqa/data/{train,val,test}-*.parquet (human questions only, as in E6a) and
"ChartQA Dataset.zip" for the gold tables. Splits: ChartQA train -> train; ChartQA val minus historical charts -> dev;
ChartQA test -> confirm (central bundles only; member bundles never get confirmation labels). One chart = one media
group, so all questions about a chart stay in one split. Gold tables go ONLY into labels_*.jsonl (scorer side).

Plain: this copies the chosen questions and their chart images into one folder, puts the answers and the true tables
in separate files that only the scorer reads, and writes a fingerprint for every file.
"""
import argparse
import glob
import hashlib
import io
import json
import os
import sys
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORTER_VERSION = 'prepare_team_data-v3'   # v3: D1/D2/D4 through frozen allocations (review v1.3); D3 unchanged


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _order(key):
    return hashlib.sha256(f'team-v1|{key}'.encode()).hexdigest()


def read_chartqa(data_root, split):
    import pandas as pd
    fs = sorted(glob.glob(os.path.join(data_root, 'chartqa', 'data', f'{split}-*.parquet')))
    if not fs:
        raise FileNotFoundError(f'no ChartQA {split} parquet under {data_root}')
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return df[df['type'] == 'human'].reset_index(drop=True)


def gold_table(zf, split, imgname):
    name = f"ChartQA Dataset/{split}/tables/{os.path.splitext(imgname)[0]}.csv"
    try:
        return zf.read(name).decode('utf-8', 'replace').strip()
    except KeyError:
        return None


def export_d3(data_root, out, n_train, n_dev, n_confirm=0, role='member', exclude=None, bundle_id=None,
              allow_no_exclusion=False):
    if os.path.exists(out):
        raise SystemExit(f'{out} exists; bundles are immutable')
    if (n_dev or n_confirm) and not exclude and not allow_no_exclusion:
        raise SystemExit('dev/confirm exports need --exclude <historical items file> (v0.7 R06); '
                         'pass --no-historical-exclusion only for a deliberately labelled non-scientific bundle')
    excl, excl_sha = set(), None
    if exclude:
        raw = open(exclude, 'rb').read(); excl_sha = _sha(raw)
        excl = {it['imgname'] for it in json.loads(raw.decode('utf-8'))}
    os.makedirs(os.path.join(out, 'media'))
    zf = zipfile.ZipFile(os.path.join(data_root, 'chartqa', 'ChartQA Dataset.zip'))
    plan = [('train', 'train', n_train), ('dev', 'val', n_dev)] + ([('confirm', 'test', n_confirm)] if n_confirm else [])
    counts, files, used_images = {}, {}, set()
    for split, src, n in plan:
        df = read_chartqa(data_root, src)
        groups = sorted(set(df['imgname']) - (excl if split != 'train' else set()), key=_order)
        items, labels, nq = [], [], 0
        for g in groups:
            if nq >= n:
                break
            rows = df[df['imgname'] == g]
            img = rows.iloc[0]['image']; raw = img['bytes'] if isinstance(img, dict) else img
            if _sha(raw) in used_images:                  # the same chart image already sits in an earlier split
                counts.setdefault('dropped_cross_split_duplicates', 0)
                counts['dropped_cross_split_duplicates'] += 1
                continue
            used_images.add(_sha(raw))
            rel = f'media/{src}_{g}'.replace('\\', '_')
            open(os.path.join(out, rel), 'wb').write(raw)
            h = _sha(raw); files[rel] = h
            tbl = gold_table(zf, src, g)
            for _, r in rows.iterrows():
                if nq >= n:
                    break
                iid = f'chartqa:{src}:{g}:{_sha(r["query"].encode())[:10]}'
                items.append(dict(item_id=iid, group_id=f'chartqa:{g}', domain='d3', split=split, kind='open',
                                  question=r['query'], media=[dict(id=g, path=rel, sha256=h)],
                                  source_revision=f'chartqa:{src}'))
                labels.append(dict(item_id=iid, answer=str(r['label']), extra=dict(gold_table=tbl) if tbl else {}))
                nq += 1
        for name, recs in ((f'items_{split}.jsonl', items), (f'labels_{split}.jsonl', labels)):
            if name == 'labels_confirm.jsonl' and role != 'central':
                continue
            body = ''.join(json.dumps(x, sort_keys=True) + '\n' for x in recs).encode('utf-8')
            open(os.path.join(out, name), 'wb').write(body); files[name] = _sha(body)
        counts[split] = dict(items=len(items), groups=len({x['group_id'] for x in items}))
    meta = dict(schema_version='team-v1', bundle_id=bundle_id or os.path.basename(os.path.normpath(out)), domain='d3',
                role=role, splits=[s for s, _, _ in plan], counts=counts, exporter=EXPORTER_VERSION,
                exporter_sha256=_sha(open(os.path.abspath(__file__), 'rb').read()),
                source=dict(name='ChartQA', files='data/public/chartqa', note='human questions only'),
                licence_note='ChartQA terms apply; redistribution to teammates needs the per-source check first',
                excluded_historical_groups=len(excl), exclusion_manifest_sha256=excl_sha,
                excluded_groups_sha256=_sha(chr(10).join(sorted(excl)).encode()) if excl else None,
                historical_exclusion='applied' if exclude else 'NONE (non-scientific bundle)')
    body = json.dumps(meta, indent=1, sort_keys=True).encode('utf-8')
    open(os.path.join(out, 'bundle.json'), 'wb').write(body); files['bundle.json'] = _sha(body)
    with open(os.path.join(out, 'checksums.sha256'), 'w', encoding='utf-8', newline='\n') as f:
        for rel in sorted(files):
            f.write(f'{files[rel]}  {rel}\n')
    return meta


# ------------------------------------------------------------------------------------------------ D1, D2, D4: allocate, then export
# Review v1.3 (X1, X2). Plain: first, ONE frozen allocation decides, once and for all, which picture or video belongs to
# train, dev or confirm. It reads only the question files and the zip directories (no pictures), removes everything an
# earlier experiment used (by name AND by file content), and takes dev and confirm only from never-used media. If there
# isn't enough never-used media, it refuses and reports how much there is. Every bundle is then cut from that
# allocation, so two exports can never put the same picture in two splits, whatever sizes they ask for.
#
# Technical: a canonical group is one media file identity (zip CRC-32 + size), so the same bytes under two names stay
# together. Groups are ordered by a hash of that identity; dev, then confirm, take whole fresh groups until the requested
# number of questions; train takes the following groups (fresh or historically exposed). The allocation lists group and
# item ids only (no answers) and is embedded in every bundle cut from it; data.verify_bundle checks each item against it,
# and the protocol freezes the allocations that may support a claim (`allocations`, `allocation_required`).

ALLOCATION_SCHEMA = 'team-allocation-v1'
ALLOCATION_ALGORITHM = 'prepare_team_data-v3/allocate'
SPLIT_ORDER = ('dev', 'confirm', 'train')          # allocation order: evaluation splits are reserved first


def _zip_identity(zf, name):
    """Content identity of a zip member without reading it: CRC-32 and size from the central directory."""
    i = zf.getinfo(name)
    return f'crc{i.CRC:08x}:{i.file_size}'


def load_history(path, keys=('video', 'image', 'group', 'imgname')):
    """-> (set of historical names, sha256 of the file's exact bytes). JSON list of objects; the first present key
    names the media."""
    raw = open(path, 'rb').read()
    out = set()
    for it in json.loads(raw.decode('utf-8')):
        k = next((k for k in keys if it.get(k)), None)
        if k is None:
            raise SystemExit(f'history entry without any of {keys}: {str(it)[:80]}')
        out.add(str(it[k]))
    return out, _sha(raw)


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# -------------------------------------------------- source universes: every candidate question with its media identity
# A universe is a dict: domain, sources {relative path: sha256 of the annotation file}, policy {...}, counts {...},
# and candidates: [dict(item_id, name, alias, stratum, item, label, ref)] in source order. `item` holds the public fields
# (question, kind, options, ...), `label` the scorer-only fields, `ref` what export needs to fetch the media.

D1_TAGS = ('object permanence', 'occlusion', 'containment', 'change detection')   # same scope as E6a d1


def universe_d1(data_root):
    base = os.path.join(data_root, 'perception_test')
    cands, sources, zips = [], {}, {}
    for src in ('train', 'valid'):
        ann = os.path.join(base, f'mc_question_{src}_annotations.zip')
        cutp = os.path.join(base, f'cut_frame_mapping_{src}.json')
        sources[f'perception_test/mc_question_{src}_annotations.zip'] = _file_sha(ann)
        sources[f'perception_test/cut_frame_mapping_{src}.json'] = _file_sha(cutp)
        d = json.loads(zipfile.ZipFile(ann).read(f'mc_question_{src}.json'))
        cut = json.load(open(cutp))
        zv = zips[src] = zipfile.ZipFile(os.path.join(base, f'{src}_videos.zip'))
        for vid in sorted(d):
            qs = [q for q in d[vid]['mc_question'] if set(D1_TAGS) & set(q['tag'])]
            if not qs:
                continue
            md = d[vid]['metadata']
            alias = _zip_identity(zv, f'videos/{vid}.mp4')
            for q in sorted(qs, key=lambda q: _order(f"d1q|{vid}|{q['id']}")):
                cands.append(dict(
                    item_id=f"perception_test:{src}:{vid}:{q['id']}", name=vid, alias=alias, stratum='tagged',
                    item=dict(kind='mc', question=q['question'], options=list(q['options']),
                              source_revision=f'perception_test:{src}'),
                    label=dict(answer=int(q['answer_id']),
                               extra=dict(tags=list(q['tag']), area=q.get('area'), is_cup_game=md.get('is_cup_game'))),
                    ref=dict(src=src, video=vid, num_frames=int(md['num_frames']), fps=float(md['frame_rate']),
                             cut=cut.get(vid, -1))))
    return dict(domain='d1', sources=sources, policy=dict(tags=list(D1_TAGS)), counts={}, candidates=cands,
                name_alias=lambda name: next((_zip_identity(z, f'videos/{name}.mp4') for z in zips.values()
                                              if f'videos/{name}.mp4' in z.NameToInfo), None))


# D2. The current tool (agent/team/tools/spatial.py) measures only left_of / right_of / above / below from box centres.
# Reviewed mapping of VSR relation names onto it (review v1.3 X3). Depth and containment names are NOT supported.
D2_SUPPORTED = {'left of': 'left_of', 'at the left side of': 'left_of', 'right of': 'right_of',
                'at the right side of': 'right_of', 'above': 'above', 'over': 'above', 'on top of': 'above',
                'below': 'below', 'under': 'below', 'beneath': 'below'}
D2_UNSUPPORTED = {'in front of': 'depth', 'behind': 'depth', 'at the back of': 'depth', 'in': 'containment',
                  'inside': 'containment', 'contains': 'containment', 'surrounding': 'containment'}
D2_RELATIONS = frozenset(D2_SUPPORTED) | frozenset(D2_UNSUPPORTED)    # the historical "measurable" set (E6a d2)
D2_POPULATIONS = {'supported': frozenset(D2_SUPPORTED), 'broad': D2_RELATIONS}


def universe_d2(data_root, population):
    if population not in D2_POPULATIONS:
        raise SystemExit(f'd2 needs --population {sorted(D2_POPULATIONS)} (review v1.3 X3: choose the estimand)')
    p = os.path.join(data_root, 'vsr', 'train.jsonl')
    if not os.path.exists(p):
        raise SystemExit(f'{p} missing: the VSR train split is needed (cambridgeltl/vsr_random)')
    rows = [json.loads(x) for x in open(p, encoding='utf-8') if x.strip()]
    keep = D2_POPULATIONS[population]
    zips, cands, seen, strata = {}, [], set(), {}
    for r in sorted(rows, key=lambda r: _order(f"d2q|{r['image']}|{r['caption']}")):
        if r['relation'] not in keep or (r['image'], r['caption']) in seen:
            continue
        seen.add((r['image'], r['caption']))
        folder = r['image_link'].rstrip('/').split('/')[-2]
        if folder not in zips:
            zips[folder] = zipfile.ZipFile(os.path.join(data_root, 'coco2017', f'{folder}.zip'))
        member = f"{folder}/{r['image']}"
        if member not in zips[folder].NameToInfo:
            continue
        support = 'supported' if r['relation'] in D2_SUPPORTED else D2_UNSUPPORTED[r['relation']]
        strata[support] = strata.get(support, 0) + 1
        cands.append(dict(
            item_id=f"vsr:train:{r['image']}:{_sha(r['caption'].encode())[:10]}", name=r['image'],
            alias=_zip_identity(zips[folder], member), stratum=support,
            item=dict(kind='yn', question=r['caption'], source_revision='vsr_random:train'),
            label=dict(answer=int(r['label']), extra=dict(relation=r['relation'], support=support,
                                                          tool_relation=D2_SUPPORTED.get(r['relation']))),
            ref=dict(folder=folder, image=r['image'])))

    def name_alias(name):
        for folder, z in zips.items():
            if f'{folder}/{name}' in z.NameToInfo:
                return _zip_identity(z, f'{folder}/{name}')
        return None
    return dict(domain='d2', sources={'vsr/train.jsonl': _file_sha(p)},
                policy=dict(population=population, relations=sorted(keep),
                            supported_mapping=D2_SUPPORTED, unsupported=D2_UNSUPPORTED),
                counts=dict(candidates_by_support=strata), candidates=cands, name_alias=name_alias)


# D4. Geometry is validated BEFORE the small-box rule (review v1.3 X4). Policy: a box must have finite coordinates,
# positive width and height, and lie inside the image (0 <= x1 < x2 <= width, 0 <= y1 < y2 <= height); anything else is
# rejected, not clipped. The decoded image size is checked against the metadata when the allocation is built.
D4_MAX_BOX_FRACTION = 0.05      # the answer region covers < 5% of the image, as E6a d4


def box_problem(box, w, h):
    import math
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
        w, h = float(w), float(h)
    except (TypeError, ValueError):
        return 'malformed'
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2, w, h)) or w <= 0 or h <= 0:
        return 'nonfinite'
    if x2 <= x1 or y2 <= y1:
        return 'degenerate_or_reversed'
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return 'out_of_bounds'
    return None


def universe_d4(data_root):
    p = os.path.join(data_root, 'visual_cot', 'metadata', 'gqa_cot_train.jsonl')
    zf = zipfile.ZipFile(os.path.join(data_root, 'gqa', 'images.zip'))
    rejected, cands, first = {}, [], {}
    for line in open(p, encoding='utf-8'):
        r = json.loads(line)
        why = box_problem((r.get('bboxs') or [None])[0], r.get('width'), r.get('height'))
        if why:
            rejected[why] = rejected.get(why, 0) + 1
            continue
        x1, y1, x2, y2 = (float(v) for v in r['bboxs'][0])
        if (x2 - x1) * (y2 - y1) >= D4_MAX_BOX_FRACTION * r['width'] * r['height']:
            continue
        k = _order(f"d4q|{r['image']}|{r['question']}")
        if r['image'] not in first or k < first[r['image']][0]:
            first[r['image']] = (k, r)                       # one question per image (as E6a d4)
    for img in sorted(first):
        r = first[img][1]
        member = f'images/{img}'
        if member not in zf.NameToInfo:
            rejected['image_missing'] = rejected.get('image_missing', 0) + 1
            continue
        cands.append(dict(
            item_id=f"visual_cot:gqa:{img}:{_sha(r['question'].encode())[:10]}", name=img,
            alias=_zip_identity(zf, member), stratum='small_box',
            item=dict(kind='open', question=r['question'], source_revision='visual_cot:gqa_cot_train'),
            label=dict(answer=str(r['answer']), extra=dict(gold_box=[float(v) for v in r['bboxs'][0]],
                                                           image_wh=[int(r['width']), int(r['height'])])),
            ref=dict(image=img, width=int(r['width']), height=int(r['height']))))
    return dict(domain='d4', sources={'visual_cot/metadata/gqa_cot_train.jsonl': _file_sha(p)},
                policy=dict(max_box_fraction=D4_MAX_BOX_FRACTION, geometry='reject non-finite, degenerate, reversed and '
                            'out-of-bounds boxes; no clipping; decoded size must equal metadata'),
                counts=dict(rejected_boxes=rejected), candidates=cands,
                name_alias=lambda name: _zip_identity(zf, f'images/{name}') if f'images/{name}' in zf.NameToInfo else None,
                zip=zf)


def build_universe(domain, data_root, population=None):
    if domain == 'd1':
        return universe_d1(data_root)
    if domain == 'd2':
        return universe_d2(data_root, population)
    if domain == 'd4':
        return universe_d4(data_root)
    raise SystemExit(f'allocation is defined for d1, d2 and d4 (d3 keeps its source-separated splits), not {domain}')


def _groups(U, hist_names):
    """Canonical groups keyed by content identity, in allocation order. -> [dict(alias, names, items, fresh)]."""
    hist_alias = {a for a in (U['name_alias'](n) for n in hist_names) if a}
    G = {}
    for c in U['candidates']:
        g = G.setdefault(c['alias'], dict(alias=c['alias'], names=set(), items=[]))
        g['names'].add(c['name']); g['items'].append(c)
    out = []
    for alias, g in G.items():
        g['fresh'] = not (g['names'] & hist_names) and alias not in hist_alias
        g['names'] = sorted(g['names'])
        out.append(g)
    out.sort(key=lambda g: _order(f"{U['domain']}|{g['alias']}"))
    return out


def _d4_size_ok(U, g):
    """D4: decoded image size must match the metadata (reads the image header of an allocated group only)."""
    from PIL import Image
    c = g['items'][0]
    with Image.open(io.BytesIO(U['zip'].read(f"images/{c['ref']['image']}"))) as im:
        return list(im.size) == [c['ref']['width'], c['ref']['height']]


def allocate(domain, data_root, history, requested, population=None, report_only=False, allocation_id=None):
    """-> allocation manifest (dict). Refuses (SystemExit, with a capacity report) when the fresh pool cannot supply the
    requested dev + confirm questions, or the remaining pool the requested train questions."""
    U = build_universe(domain, data_root, population)
    hist_names, hist_sha = load_history(history)
    groups = _groups(U, hist_names)
    fresh = [g for g in groups if g['fresh']]
    capacity = dict(groups=len(groups), questions=sum(len(g['items']) for g in groups),
                    fresh_groups=len(fresh), fresh_questions=sum(len(g['items']) for g in fresh),
                    historical_groups=len(groups) - len(fresh))
    if domain == 'd2':
        capacity['fresh_questions_by_support'] = {}
        for g in fresh:
            for c in g['items']:
                capacity['fresh_questions_by_support'][c['stratum']] = capacity['fresh_questions_by_support'].get(c['stratum'], 0) + 1
    report = dict(domain=domain, requested=requested, capacity=capacity, policy=U['policy'], counts=U['counts'])
    need_eval = requested.get('dev', 0) + requested.get('confirm', 0)
    short = []
    if need_eval > capacity['fresh_questions']:
        short.append(f"dev + confirm need {need_eval} fresh questions; only {capacity['fresh_questions']} exist "
                     f"({capacity['fresh_groups']} fresh groups)")
    if need_eval + requested.get('train', 0) > capacity['questions']:
        short.append(f"dev + confirm + train need {need_eval + requested.get('train', 0)} questions; the pool has "
                     f"{capacity['questions']}")
    if report_only:
        return dict(report, shortfall=short)
    if short:
        raise SystemExit(json.dumps(dict(report, error='insufficient capacity; nothing allocated (review v1.3 X1)',
                                         shortfall=short)))
    used, splits, dropped = set(), {}, {}
    for split in SPLIT_ORDER:
        n = requested.get(split, 0)
        rows, taken = [], 0
        for g in groups:
            if taken >= n:
                break
            if g['alias'] in used or (split != 'train' and not g['fresh']):
                continue
            if domain == 'd4' and not _d4_size_ok(U, g):
                used.add(g['alias']); dropped['d4_size_mismatch'] = dropped.get('d4_size_mismatch', 0) + 1
                continue
            items = [c['item_id'] for c in g['items'][:n - taken]]
            used.add(g['alias'])
            rows.append(dict(group=g['names'][0], names=g['names'], alias=g['alias'], fresh=g['fresh'], items=items))
            taken += len(items)
        if taken < n:
            raise SystemExit(json.dumps(dict(report, error=f'{split}: only {taken} of {n} questions could be '
                                             'allocated after the size checks; nothing allocated', dropped=dropped)))
        splits[split] = rows
    return dict(schema=ALLOCATION_SCHEMA, algorithm=ALLOCATION_ALGORITHM, exporter_version=EXPORTER_VERSION,
                allocation_id=allocation_id or f'{domain}-allocation', domain=domain, sources=U['sources'],
                history=dict(file=os.path.basename(history), sha256=hist_sha, names=len(hist_names)),
                policy=U['policy'], requested=requested, capacity=capacity, source_counts=U['counts'],
                dropped=dropped, splits=splits)


def allocation_bytes(A):
    return (json.dumps(A, indent=1, sort_keys=True) + '\n').encode('utf-8')


# -------------------------------------------------- export: a bundle is a view of one allocation
def video_frames(zf, vid, num_frames, cut, n_frames=16, long_side=448):
    """n_frames evenly spaced from frame 0 to the last frame before the cut (the whole video if there is no cut), long
    side `long_side` rounded to multiples of 28, as E6a d1. -> ([(frame_index, jpeg_bytes)], last_index)."""
    import av
    import numpy as np
    last = (cut if cut and cut > 0 else num_frames) - 1
    want = sorted(set(np.linspace(0, last, n_frames).round().astype(int).tolist()))
    cont = av.open(io.BytesIO(zf.read(f'videos/{vid}.mp4')))
    out = []
    try:
        for k, f in enumerate(cont.decode(video=0)):
            if k in want:
                im = f.to_image().convert('RGB')
                s = long_side / max(im.size)
                im = im.resize((max(28, round(im.width * s / 28) * 28), max(28, round(im.height * s / 28) * 28)))
                b = io.BytesIO(); im.save(b, format='JPEG', quality=92)
                out.append((k, b.getvalue()))
            if k >= last:
                break
    finally:
        cont.close()
    if not out:
        raise ValueError(f'{vid}: no frame decoded')
    return out, last


class _Writer:
    def __init__(self, out):
        self.out, self.files, self.rows = out, {}, {}
        os.makedirs(os.path.join(out, 'media'))

    def media(self, rel, b):
        if rel not in self.files:
            with open(os.path.join(self.out, rel), 'wb') as f:
                f.write(b)
            self.files[rel] = _sha(b)
        return self.files[rel]

    def add(self, split, item, label):
        its, labs = self.rows.setdefault(split, ([], []))
        its.append(item); labs.append(label)

    def finish(self, splits, role, meta):
        counts = {}
        for split in splits:
            items, labels = self.rows.get(split, ([], []))
            for name, recs in ((f'items_{split}.jsonl', items), (f'labels_{split}.jsonl', labels)):
                if name == 'labels_confirm.jsonl' and role != 'central':
                    continue                              # member bundles never carry confirmation labels
                body = ''.join(json.dumps(x, sort_keys=True) + '\n' for x in recs).encode('utf-8')
                with open(os.path.join(self.out, name), 'wb') as f:
                    f.write(body)
                self.files[name] = _sha(body)
            counts[split] = dict(items=len(items), groups=len({x['group_id'] for x in items}))
        meta = dict(meta, schema_version='team-v1', role=role, splits=list(splits), counts=counts,
                    exporter=EXPORTER_VERSION, exporter_sha256=_sha(open(os.path.abspath(__file__), 'rb').read()))
        body = json.dumps(meta, indent=1, sort_keys=True).encode('utf-8')
        with open(os.path.join(self.out, 'bundle.json'), 'wb') as f:
            f.write(body)
        self.files['bundle.json'] = _sha(body)
        with open(os.path.join(self.out, 'checksums.sha256'), 'w', encoding='utf-8', newline='\n') as f:
            for rel in sorted(self.files):
                f.write(f'{self.files[rel]}  {rel}\n')
        return meta


GROUP_PREFIX = {'d1': 'perception_test', 'd2': 'coco', 'd4': 'gqa'}
SOURCE_NOTE = {
    'd1': ('Perception Test', 'data/public/perception_test', 'Perception Test terms apply'),
    'd2': ('VSR (random split) on COCO 2017', 'data/public/vsr/train.jsonl, data/public/coco2017',
           'VSR annotations CC-BY-4.0; COCO images under their Flickr licences'),
    'd4': ('Visual CoT (GQA subset) on GQA images', 'data/public/visual_cot, data/public/gqa',
           'Visual CoT annotations Apache-2.0; GQA images (Visual Genome) CC-BY-4.0')}


def export_allocation(allocation_path, data_root, out, splits, n=None, role='member', bundle_id=None,
                      n_frames=16, long_side=448):
    """Cut a bundle from a frozen allocation. `splits` lists the splits to include; `n` {split: questions} takes a
    PREFIX of the allocated split (never more, never another split's groups). Confirm only in a central bundle."""
    if os.path.exists(out):
        raise SystemExit(f'{out} exists; bundles are immutable')
    if 'confirm' in splits and role != 'central':
        raise SystemExit('confirmation items are exported only in a central bundle (--role central)')
    raw = open(allocation_path, 'rb').read()
    A = json.loads(raw.decode('utf-8'))
    if A.get('schema') != ALLOCATION_SCHEMA:
        raise SystemExit(f'{allocation_path} is not a {ALLOCATION_SCHEMA} file')
    n = n or {}
    for s in splits:
        if s not in A['splits']:
            raise SystemExit(f'split {s} is not in allocation {A["allocation_id"]}')
        have = sum(len(g['items']) for g in A['splits'][s])
        if n.get(s, have) > have:
            raise SystemExit(f'{s}: {n[s]} questions requested, the allocation holds {have}; a larger split needs a new, '
                             'reviewed allocation (groups never move between splits)')
    U = build_universe(A['domain'], data_root, A['policy'].get('population'))
    if U['sources'] != A['sources']:
        raise SystemExit('the source annotations differ from the ones this allocation was built from; refused')
    by_id = {c['item_id']: c for c in U['candidates']}
    W = _Writer(out)
    zips = {}
    for split in splits:
        want, taken = n.get(split), 0
        for g in A['splits'][split]:
            if want is not None and taken >= want:
                break
            ids = g['items'] if want is None else g['items'][:want - taken]
            cs = [by_id[i] for i in ids]
            if any(c['alias'] != g['alias'] for c in cs):
                raise SystemExit(f'group {g["group"]}: media identity changed since the allocation; refused')
            media = _export_media(A['domain'], W, data_root, zips, cs[0], g, n_frames, long_side)
            for c in cs:
                item = dict(c['item'], item_id=c['item_id'], group_id=f"{GROUP_PREFIX[A['domain']]}:{g['group']}",
                            domain=A['domain'], split=split, media=media['media'])
                if 'cutoff_ms' in media:
                    item['cutoff_ms'] = media['cutoff_ms']
                W.add(split, item, dict(item_id=c['item_id'], **c['label']))
            taken += len(cs)
    with open(os.path.join(out, 'allocation.json'), 'wb') as f:
        f.write(raw)
    W.files['allocation.json'] = _sha(raw)
    name, files, lic = SOURCE_NOTE[A['domain']]
    return W.finish(list(splits), role, dict(
        bundle_id=bundle_id or os.path.basename(os.path.normpath(out)), domain=A['domain'],
        allocation_id=A['allocation_id'], allocation_sha256=_sha(raw), policy=A['policy'],
        source=dict(name=name, files=files), licence_note=f'{lic}; redistribution to teammates needs the per-source check first',
        exclusion_manifest_sha256=A['history']['sha256'], historical_exclusion='applied'))


def _export_media(domain, W, data_root, zips, c, g, n_frames, long_side):
    ref = c['ref']
    if domain == 'd1':
        zf = zips.setdefault(ref['src'], zipfile.ZipFile(os.path.join(data_root, 'perception_test', f"{ref['src']}_videos.zip")))
        frames, last = video_frames(zf, ref['video'], ref['num_frames'], ref['cut'], n_frames, long_side)
        fps = ref['fps']
        media = []
        for k, b in frames:
            rel = f"media/{ref['src']}_{ref['video']}_f{k:05d}.jpg"
            media.append(dict(id=f"{ref['video']}#{k}", path=rel, sha256=W.media(rel, b),
                              timestamp_ms=round(1000.0 * k / fps, 3)))
        while len(media) < n_frames:                      # fewer decodable frames than requested: repeat the last
            media.append(dict(media[-1], id=f'{media[-1]["id"]}r{len(media)}'))
        return dict(media=media, cutoff_ms=round(1000.0 * last / fps, 3))
    if domain == 'd2':
        zf = zips.setdefault(ref['folder'], zipfile.ZipFile(os.path.join(data_root, 'coco2017', f"{ref['folder']}.zip")))
        rel = f"media/coco_{ref['folder']}_{ref['image']}"
        return dict(media=[dict(id=ref['image'], path=rel, sha256=W.media(rel, zf.read(f"{ref['folder']}/{ref['image']}")))])
    zf = zips.setdefault('gqa', zipfile.ZipFile(os.path.join(data_root, 'gqa', 'images.zip')))
    rel = f"media/gqa_{ref['image']}"
    return dict(media=[dict(id=ref['image'], path=rel, sha256=W.media(rel, zf.read(f"images/{ref['image']}")))])


def _parse_counts(s):
    out = {}
    for part in (s or '').split(','):
        if part.strip():
            k, v = part.split('=')
            out[k.strip()] = int(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=['allocate', 'export', 'd1', 'd2', 'd3', 'd4'])
    ap.add_argument('domain_arg', nargs='?', help='allocate: d1 | d2 | d4')
    ap.add_argument('--out')
    ap.add_argument('--data-root', dest='data_root', default=os.environ.get('SPATIAL_LLM_DATA', os.path.join(REPO, 'data', 'public')))
    ap.add_argument('--train', type=int, default=0); ap.add_argument('--dev', type=int, default=0)
    ap.add_argument('--confirm', type=int, default=0); ap.add_argument('--role', choices=['member', 'central'], default='member')
    ap.add_argument('--exclude', help='d3: historical list'); ap.add_argument('--bundle-id', dest='bundle_id')
    ap.add_argument('--no-historical-exclusion', dest='no_excl', action='store_true')
    ap.add_argument('--history', help='allocate: the consolidated historical exposure list of the domain')
    ap.add_argument('--population', choices=sorted(D2_POPULATIONS), help='allocate d2: the relation population')
    ap.add_argument('--allocation-id', dest='allocation_id'); ap.add_argument('--report', action='store_true')
    ap.add_argument('--allocation', help='export: the frozen allocation file')
    ap.add_argument('--splits', default='train,dev', help='export: comma-separated splits')
    ap.add_argument('--n', help='export: per-split question counts, e.g. dev=150,train=300 (a prefix of each split)')
    a = ap.parse_args(argv)
    if a.cmd in ('d1', 'd2', 'd4'):
        print(json.dumps(dict(error=f'{a.cmd} bundles are cut from a frozen allocation (review v1.3 X2): run '
                              f'`allocate {a.cmd} ...`, then `export --allocation ...`')))
        return 2
    if a.cmd == 'd3':
        if not a.out:
            ap.error('--out is required')
        if a.confirm and a.role != 'central':
            print(json.dumps(dict(error='confirmation items are exported only in a central bundle (--role central)')))
            return 2
        meta = export_d3(a.data_root, a.out, a.train, a.dev, a.confirm, a.role, a.exclude, a.bundle_id, a.no_excl)
        print(json.dumps(dict(BUNDLE=os.path.abspath(a.out), **meta)))
        return 0
    if a.cmd == 'allocate':
        if a.domain_arg not in ('d1', 'd2', 'd4') or not a.history:
            ap.error('allocate needs a domain (d1, d2, d4) and --history')
        req = dict(dev=a.dev, confirm=a.confirm, train=a.train)
        A = allocate(a.domain_arg, a.data_root, a.history, req, a.population, a.report, a.allocation_id)
        if a.report:
            print(json.dumps(A, indent=1))
            return 0 if not A['shortfall'] else 3
        if not a.out or os.path.exists(a.out):
            ap.error('allocate needs a new --out file (allocations are immutable)')
        b = allocation_bytes(A)
        with open(a.out, 'wb') as f:
            f.write(b)
        print(json.dumps(dict(ALLOCATION=os.path.abspath(a.out), sha256=_sha(b), capacity=A['capacity'],
                              counts={s: sum(len(g['items']) for g in A['splits'][s]) for s in A['splits']})))
        return 0
    if not (a.allocation and a.out):
        ap.error('export needs --allocation and --out')
    splits = [s.strip() for s in a.splits.split(',') if s.strip()]
    meta = export_allocation(a.allocation, a.data_root, a.out, splits, _parse_counts(a.n), a.role, a.bundle_id)
    print(json.dumps(dict(BUNDLE=os.path.abspath(a.out), **meta)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
