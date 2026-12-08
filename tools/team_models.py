"""Check (offline) or fetch (approved) the pinned model weights of protocol_v1.json.

    python -m tools.team_models check --protocol configs/team/protocol_v1.json            # never uses the network
    python -m tools.team_models fetch --protocol configs/team/protocol_v1.json --roles student,helper --approved
        roles: student, helper, chart_table (DePlot, 1.13 GB), detector (Grounding DINO tiny)

Plain: `check` tells you which model files are present and match their fingerprints, without downloading anything.
`fetch` downloads only the roles you name, prints the sizes first, and refuses to start unless you pass --approved
(which records that YiTong approved this download).
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROLES = ('student', 'helper', 'chart_table', 'detector')


def _data_root():
    return os.environ.get('SPATIAL_LLM_DATA', os.path.join(REPO, 'data', 'public'))


def check(proto, full_hash=True):
    """The same verification a job runs before loading (agent.team.models.verify_role), offline. -> {role: identity|error}."""
    os.environ['HF_HUB_OFFLINE'] = '1'
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from agent.team.models import ModelAssetError, verify_role
    out = {}
    for role in proto['models']:
        try:
            ident = verify_role(proto, role, _data_root(), full_hash=full_hash)
            out[role] = dict(ok=True, revision=ident.get('revision'), files=len(ident['files']))
        except ModelAssetError as e:
            out[role] = dict(ok=False, error=str(e))
    return out


def fetch(proto, roles, approved):
    from huggingface_hub import HfApi, snapshot_download
    if not approved:
        raise SystemExit('fetch refuses without --approved (YiTong approves each model download)')
    for role in roles:
        s = proto['models'][role]
        info = HfApi().model_info(s['repo'], revision=s.get('revision'), files_metadata=True)
        size = sum((x.size or 0) for x in info.siblings if x.rfilename.endswith(('.safetensors', '.json', '.model', '.txt')))
        print(json.dumps(dict(role=role, repo=s['repo'], revision=s.get('revision'), approx_bytes=size)), flush=True)
        kw = dict(revision=s.get('revision'), allow_patterns=['*.json', '*.model', '*.txt', '*.safetensors'])
        if 'local_dir' in s:
            kw['local_dir'] = os.path.join(_data_root(), s['local_dir'])
        snapshot_download(s['repo'], **kw)
    return check(proto)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=['check', 'fetch'])
    ap.add_argument('--protocol', default='configs/team/protocol_v1.json')
    ap.add_argument('--roles', default='')
    ap.add_argument('--approved', action='store_true')
    a = ap.parse_args(argv)
    proto = json.load(open(os.path.join(REPO, a.protocol), encoding='utf-8'))
    if a.cmd == 'check':
        res = check(proto)
        print(json.dumps(res, indent=1))
        return 0 if all(v['ok'] for v in res.values()) else 1      # missing or mismatched assets: non-zero (v0.7 R05)
    roles = [r for r in a.roles.split(',') if r]
    bad = [r for r in roles if r not in ROLES or r not in proto['models']]
    if not roles or bad:
        print(json.dumps(dict(error=f'--roles must be a subset of {ROLES}', bad=bad))); return 2
    res = fetch(proto, roles, a.approved)
    print(json.dumps(res, indent=1))
    return 0 if all(res[r]['ok'] for r in roles) else 1


if __name__ == '__main__':
    sys.exit(main())
