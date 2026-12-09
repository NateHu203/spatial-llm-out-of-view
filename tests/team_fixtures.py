"""Synthetic bundles for the team tests (tiny generated images; no dataset content)."""
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def make_bundle(root, domain='d3', n_groups=6, q_per_group=2, splits=('dev',), kind='open', gold_table=True, role='member'):
    from PIL import Image
    root = Path(root); (root / 'media').mkdir(parents=True)
    files = {}
    for split in splits:
        items, labels = [], []
        for g in range(n_groups):
            gid = f'{split}-g{g}'
            im = Image.new('RGB', (64 + 8 * g, 48), (40 * g % 255, 80 + 40 * list(splits).index(split), 120))   # unique per split
            rel = f'media/{gid}.png'; im.save(root / rel)
            h = hashlib.sha256((root / rel).read_bytes()).hexdigest(); files[rel] = h
            for q in range(q_per_group):
                iid = f'{gid}-q{q}'
                it = dict(item_id=iid, group_id=gid, domain=domain, split=split, kind=kind, question=f'What is value {q}?',
                          media=[dict(id=gid, path=rel, sha256=h)])
                if kind == 'mc':
                    it['options'] = ['a', 'b', 'c']
                items.append(it)
                labels.append(dict(item_id=iid, answer=str(q) if kind == 'open' else q,
                                   extra=dict(gold_table='Year,A,B\n2019,10,20\n2020,12,25') if gold_table else {}))
        for name, recs in ((f'items_{split}.jsonl', items), (f'labels_{split}.jsonl', labels)):
            if name == 'labels_confirm.jsonl' and role != 'central':
                continue
            body = ''.join(json.dumps(x) + '\n' for x in recs).encode()
            (root / name).write_bytes(body); files[name] = hashlib.sha256(body).hexdigest()
    meta = dict(schema_version='team-v1', bundle_id=root.name, domain=domain, role=role, splits=list(splits))
    body = json.dumps(meta).encode(); (root / 'bundle.json').write_bytes(body); files['bundle.json'] = hashlib.sha256(body).hexdigest()
    (root / 'checksums.sha256').write_text(''.join(f'{h}  {p}\n' for p, h in sorted(files.items())), encoding='utf-8')
    return str(root)


def write_approval(dirp, job_digest, approval_id='a1', minutes=10, items=1000, attempt_id=None, expires='2099-01-01T00:00:00+00:00'):
    os.makedirs(dirp, exist_ok=True)
    rec = dict(approval_id=approval_id, approved_by='yitong', approved_at='2026-12-07T23:00:00-05:00', job_digest=job_digest,
               max_items=items, max_gpu_minutes=minutes, expires_at=expires, note='test: "go"')
    if attempt_id:
        rec['attempt_id'] = attempt_id
    p = os.path.join(dirp, f'{approval_id}.json')
    json.dump(rec, open(p, 'w'), indent=1)
    return p


# ------------------------------------------------------------------------------------------------ release context (v0.9 S1)
RELEASE_LOCK = b'torch==1.0\n'


def release_fixture(name='team-v1', protocol=None, readiness=None, platform='windows'):
    """An in-memory ReleaseContext over the repository's own configs (or a given protocol), plus a manifest builder
    that produces a run fully consistent with it. -> (ctx, make_manifest(**overrides))."""
    from agent.team import artifacts, submission
    cfg_rel = 'configs/team/d3_chartqa.json'
    files = {
        cfg_rel: (REPO / cfg_rel).read_bytes(),
        'configs/team/protocol_v1.json': json.dumps(protocol).encode() if protocol else (REPO / 'configs/team/protocol_v1.json').read_bytes(),
        'configs/team/runtime_inventory.json': (REPO / 'configs/team/runtime_inventory.json').read_bytes(),
        'requirements/locks/team-windows.txt': RELEASE_LOCK,
    }
    ready = readiness if readiness is not None else {'deplot': {'note_forced_tool': 'production', 'note_selective': 'candidate'}}
    desc = dict(executable_commit='e' * 40, execution_digest={platform: 'x' * 64}, readiness={'d3': ready})
    raw = json.dumps(desc).encode()

    def read(rel):
        if rel not in files:
            raise FileNotFoundError(rel)
        return files[rel]
    ctx = submission.ReleaseContext(name, desc, artifacts.sha256_bytes(raw), read)
    cfg = json.loads(files[cfg_rel]); proto = json.loads(files['configs/team/protocol_v1.json'])

    def ident(role):
        pin = proto['models'][role]
        return dict(role=role, repo=pin['repo'], revision=pin.get('revision'),
                    files=dict(pin.get('sha256') or {}, **{'config.json': 'c' * 64}))

    def make_manifest(**over):
        spec = dict(command='run', member='elaine', domain='d3', split='dev', config_path=cfg_rel,
                    resolved_sha256=artifacts.spec_digest(dict(config_path=cfg_rel, config=cfg, protocol=proto)),
                    release=name, descriptor_sha256=ctx.descriptor_sha256, code_status='production', host='real',
                    backend='deplot', platform=platform, execution_digest='x' * 64,
                    arms=['3b_direct', 'note_skip', 'note_forced_tool'], readiness=ready,
                    environment=dict(lock_sha256=artifacts.sha256_bytes(RELEASE_LOCK), mismatches=[]),
                    models={r: ident(r) for r in ('student', 'helper', 'chart_table')})
        spec.update(over)
        return dict(spec, run_id='r', attempt_id='a', spec_id=artifacts.spec_digest(spec), status=dict(state='complete'),
                    item_ids=['i'], predictions_sha256='p', predictions_file='f')
    return ctx, make_manifest


def scientific_meta(protocol=None):
    proto = protocol or json.loads((REPO / 'configs/team/protocol_v1.json').read_text())
    return dict(historical_exclusion='applied', exclusion_manifest_sha256=proto['historical_exclusions']['d3'][0])
