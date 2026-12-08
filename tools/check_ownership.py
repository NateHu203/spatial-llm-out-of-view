"""Ownership guard for team branches (INSTRUCTIONS_v2 section 3.2; reviews v0.4 F6, v0.5 R4-R6, v0.6 section 4).

Standard library only, so CI can run it from a separate trusted checkout of the PR's base commit.

Plain: one list (configs/team/owners.json) says who owns which file. This script looks at what a branch changed
compared with where it branched from (renames and deletions included) and fails if someone changed a file they do
not own. It is a collaboration control, not a security system: it only helps when the required GitHub check is on.

    # member PR (CI or local): rules read from the target branch, diff from the merge base
    python tools/check_ownership.py --mode member --member nate --base origin/evidence-pipeline --head HEAD \
        [--policy-ref origin/evidence-pipeline] [--branch team/nate-dec09] [--author <login>]
    # staged files, before a commit
    python tools/check_ownership.py --staged --mode member --member nate
    # YiTong on a team/shared-* branch: may add starters owned by others, may not modify/delete their files
    python tools/check_ownership.py --mode integrator --member yitong --base ... --head ...
    # YiTong applying a member's patch to THAT member's own files; trailer checked once the commit exists
    python tools/check_ownership.py --mode on-behalf --member yitong --on-behalf nate --paths a.py b.py --head HEAD ...

Exit codes: 0 ok; 1 violation; 2 usage or repository error; 3 manual setup review required; 4 incomplete
(identities not configured, or nothing staged).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

POLICY_PATH = 'configs/team/owners.json'
POLICY_FILES = ('configs/team/owners.json', 'tools/check_ownership.py', '.github/workflows/team-cpu.yml',
                '.githooks/pre-push')
OK, VIOLATION, USAGE, SETUP, INCOMPLETE = 0, 1, 2, 3, 4
NUL, RS = chr(0), chr(30)          # git log field / record separators (%x00, %x1e)


class PolicyError(Exception):
    pass


# ------------------------------------------------------------------------------------------------ policy
def validate_policy(P):
    if P.get('schema') != 'team-owners-v2':
        raise PolicyError('unknown policy schema')
    members = P.get('members') or {}
    if P.get('default_owner') not in members:
        raise PolicyError('default_owner must be a member')
    for pat, who in P.get('paths', []):
        if who not in members:
            raise PolicyError(f'path {pat!r} owned by unknown member {who!r}')
        if not pat or pat.startswith('/') or '*' in pat or '?' in pat or '[' in pat or '..' in pat.split('/'):
            raise PolicyError(f'pattern {pat!r}: only exact relative paths or directory prefixes ending in "/"')
    for d, spec in (P.get('domains') or {}).items():
        for s in spec.get('submitters', []):
            if s not in members:
                raise PolicyError(f'domain {d}: unknown submitter {s!r}')
        for tool, author in (spec.get('tools') or {}).items():
            f = (P.get('tool_files') or {}).get(tool)
            if f is None:
                raise PolicyError(f'domain {d}: tool {tool!r} has no entry in tool_files')
            if owner_of(P, f) != author:
                raise PolicyError(f'domain {d}: tool {tool!r} author {author!r} but {f} is owned by {owner_of(P, f)!r}')
    return P


def owner_of(P, path):
    """First match wins; exact path, or directory prefix ending in '/'; case-sensitive; else default_owner."""
    for pat, who in P['paths']:
        if (pat.endswith('/') and path.startswith(pat)) or path == pat:
            return who
    return P['default_owner']


def policy_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


# ------------------------------------------------------------------------------------------------ git
def git(repo, *args, check=True):
    r = subprocess.run(['git', '-C', repo, *args], capture_output=True)
    if check and r.returncode != 0:
        raise RuntimeError(f'git {" ".join(args)}: {r.stderr.decode("utf-8", "replace").strip()}')
    return r


def resolve(repo, ref):
    r = git(repo, 'rev-parse', '--verify', f'{ref}^{{commit}}', check=False)
    if r.returncode != 0:
        raise RuntimeError(f'cannot resolve {ref!r} (fetch first?)')
    return r.stdout.decode().strip()


def read_policy_at(repo, ref):
    r = git(repo, 'show', f'{ref}:{POLICY_PATH}', check=False)
    if r.returncode != 0:
        return None
    return r.stdout.decode('utf-8')


def parse_name_status_z(raw):
    """`git diff -z --name-status -M` output -> [(status, old, new)]; old == new except for renames/copies."""
    toks = raw.decode('utf-8', 'surrogateescape').split('\0')
    out, i = [], 0
    while i < len(toks) and toks[i]:
        st = toks[i]; i += 1
        if st[0] in 'RC':
            out.append((st[0], toks[i], toks[i + 1])); i += 2
        else:
            out.append((st[0], toks[i], toks[i])); i += 1
    return out


def branch_changes(repo, base, head):
    b, h = resolve(repo, base), resolve(repo, head)
    r = git(repo, 'merge-base', b, h, check=False)
    if r.returncode != 0:
        raise RuntimeError('no merge base between base and head (missing history? use fetch-depth: 0)')
    mb = r.stdout.decode().strip()
    return parse_name_status_z(git(repo, 'diff', '-z', '--name-status', '-M', mb, h).stdout), mb, b, h


def staged_changes(repo):
    return parse_name_status_z(git(repo, 'diff', '--cached', '-z', '--name-status', '-M').stdout)


def exists_at(repo, ref, path):
    return git(repo, 'cat-file', '-e', f'{ref}:{path}', check=False).returncode == 0


# ------------------------------------------------------------------------------------------------ rules
def check_changes(P, mode, member, changes, exists_in_base, on_behalf=None, allowed_paths=None):
    """-> (violations, notes). exists_in_base(path) tells whether a file already existed before the change."""
    v, notes = [], []
    M = P['members']
    if member not in M:
        return [f'unknown member {member!r}'], notes
    if mode in ('integrator', 'on-behalf') and 'integrator' not in M[member]['roles']:
        return [f'{member} has no integrator role'], notes
    if mode == 'on-behalf':
        if on_behalf not in M or on_behalf == member:
            return [f'--on-behalf must name another member (got {on_behalf!r})'], notes
        allowed = set(allowed_paths or [])
    for st, old, new in changes:
        paths = [old] if st == 'D' else ([old, new] if old != new else [new])
        if any(p in POLICY_FILES for p in paths):
            if mode != 'integrator':
                v.append(f'{st} {new}: policy/checker files change only in integrator mode (and need review)')
            else:
                notes.append(f'policy file changed: {new} (needs manual review)')
        for p in paths:
            own = owner_of(P, p)
            if mode == 'member':
                if own != member:
                    v.append(f'{st} {p}: owned by {own}, not {member}')
            elif mode == 'integrator':
                if own == member:
                    continue
                added_new = (st == 'A' and p == new and not exists_in_base(p))
                if not added_new:
                    v.append(f'{st} {p}: existing file owned by {own}; use their PR or on-behalf mode')
                else:
                    notes.append(f'starter added for {own}: {p}')
            elif mode == 'on-behalf':
                if p not in allowed:
                    v.append(f'{st} {p}: not in --paths')
                elif own != on_behalf:
                    v.append(f'{st} {p}: owned by {own}, not {on_behalf} (shared files use integrator mode)')
    return v, notes


def check_branch(P, member, branch):
    if branch is None:
        return []
    if branch.startswith('refs/heads/'):
        branch = branch[len('refs/heads/'):]
    pre = P['members'].get(member, {}).get('branch_prefixes', [])
    owners = [m for m, s in P['members'].items() if any(branch.startswith(x) for x in s['branch_prefixes'])]
    if not owners:
        return [f'branch {branch!r} matches no member prefix']
    if not any(branch.startswith(x) for x in pre):
        return [f'branch {branch!r} belongs to {owners}, not {member}']
    return []


def load_identities(path=None, env='TEAM_IDENTITIES'):
    raw = None
    if path and os.path.exists(path):
        raw = open(path, encoding='utf-8').read()
    elif os.environ.get(env):
        raw = os.environ[env]
    if not raw:
        return None
    ids = json.loads(raw)
    return {k: str(v) for k, v in ids.items() if v}


def check_author(member, author, ids):
    """-> (status, message); status 'ok' | 'violation' | 'incomplete'."""
    if author is None:
        return 'ok', 'no author given (local check)'
    if not ids or member not in ids:
        return 'incomplete', 'identities not configured (TEAM_IDENTITIES / identities.local.json)'
    if ids[member].lower() != author.lower():
        return 'violation', f'PR author {author!r} is not the login recorded for {member}'
    return 'ok', 'author matches'


def check_trailer(repo, head, on_behalf, ids, base=None):
    """Every commit in base..head (or just head) must carry a Co-authored-by trailer naming the member."""
    if not ids or on_behalf not in ids:
        return 'incomplete', 'identities not configured; cannot check Co-authored-by'
    rng = [f'{base}..{head}'] if base else ['-1', head]
    out = git(repo, 'log', '--format=%H%x00%B%x1e', *rng).stdout.decode('utf-8', 'replace')
    bad = []
    for rec in [x for x in out.split(RS) if x.strip()]:
        sha, body = rec.strip().split(NUL, 1)
        lines = [x for x in body.splitlines() if x.lower().startswith('co-authored-by:')]
        if not any(ids[on_behalf].lower() in x.lower() for x in lines):
            bad.append(sha[:12])
    if bad:
        return 'violation', f'commits {bad} lack a Co-authored-by trailer naming {on_behalf}'
    return 'ok', 'co-author trailers present'


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--mode', choices=['setup', 'member', 'integrator', 'on-behalf'], required=True)
    ap.add_argument('--member')
    ap.add_argument('--repo', default='.')
    ap.add_argument('--base')
    ap.add_argument('--head')
    ap.add_argument('--staged', action='store_true')
    ap.add_argument('--policy', help='policy file path (default: read from --policy-ref, else --base)')
    ap.add_argument('--policy-ref', help='commit/ref whose configs/team/owners.json is trusted')
    ap.add_argument('--on-behalf', dest='on_behalf', help="member, or 'auto' = from a team/shared-onbehalf-<member>- branch")
    ap.add_argument('--paths', nargs='*', help="files the patch may touch, or 'auto' = every changed path")
    ap.add_argument('--branch')
    ap.add_argument('--author')
    ap.add_argument('--identities', default='configs/team/identities.local.json')
    ap.add_argument('--check-trailer', action='store_true', help='on-behalf: require the trailer on --head')
    a = ap.parse_args(argv)
    out = dict(mode=a.mode, member=a.member)

    def done(code, **kw):
        out.update(kw, exit=code)
        print(json.dumps(out))
        return code

    if a.mode == 'setup':
        return done(SETUP, result='manual-setup-review-required',
                    reason='first install of policy/checker/CI: a teammate reviews the files by hand')
    if not a.member:
        return done(USAGE, result='usage', reason='--member is required')
    try:
        if a.policy:
            text = open(a.policy, encoding='utf-8').read(); src = a.policy
        else:
            ref = a.policy_ref or a.base
            if not ref:
                return done(USAGE, result='usage', reason='give --policy, --policy-ref or --base')
            resolve(a.repo, ref)                     # an unknown ref is a usage error (fetch first), not "no policy"
            text = read_policy_at(a.repo, ref); src = ref
            if text is None:
                return done(VIOLATION, result='fail', reason=f'no trusted policy at {ref} (never falls back to setup)')
        P = validate_policy(json.loads(text))
        out.update(policy_source=src, policy_sha256=policy_sha(text))
        if a.member == 'auto':   # CI: the member is the unique owner of the branch prefix (never a default)
            br = (a.branch or '').removeprefix('refs/heads/')
            hits = [m for m, s in P['members'].items() if any(br.startswith(x) for x in s['branch_prefixes'])]
            if len(hits) != 1:
                return done(VIOLATION, result='fail', reason=f'branch {br!r} matches {hits or "no"} member prefix')
            a.member = hits[0]; out['member'] = a.member
        if a.on_behalf == 'auto':   # CI on-behalf route: team/shared-onbehalf-<member>-<topic>
            br = (a.branch or '').removeprefix('refs/heads/')
            if not br.startswith('team/shared-onbehalf-'):
                return done(VIOLATION, result='fail', reason='--on-behalf auto needs a team/shared-onbehalf-<member>- branch')
            a.on_behalf = br[len('team/shared-onbehalf-'):].split('-', 1)[0]
            out['on_behalf'] = a.on_behalf
        if a.staged:
            changes = staged_changes(a.repo)
            if not changes:
                return done(INCOMPLETE, result='nothing-staged', reason='git add the exact files first')
            exists = lambda p: exists_at(a.repo, 'HEAD', p)  # noqa: E731
        else:
            if not (a.base and a.head):
                return done(USAGE, result='usage', reason='give --base and --head, or --staged')
            changes, mb, b, h = branch_changes(a.repo, a.base, a.head)
            out.update(merge_base=mb, base_sha=b, head_sha=h)
            exists = lambda p: exists_at(a.repo, mb, p)  # noqa: E731
    except (PolicyError, RuntimeError, json.JSONDecodeError) as e:
        return done(USAGE, result='error', reason=str(e))
    paths = a.paths
    if paths == ['auto']:
        paths = sorted({p for _, o, n in changes for p in (o, n)})
    viol, notes = check_changes(P, a.mode, a.member, changes, exists, a.on_behalf, paths)
    viol += check_branch(P, a.member, a.branch)
    ids = load_identities(a.identities)
    ast, amsg = check_author(a.member, a.author, ids)
    notes.append(amsg)
    if ast == 'violation':
        viol.append(amsg)
    incomplete = ast == 'incomplete'
    if a.mode == 'on-behalf' and a.check_trailer and not a.staged:
        tst, tmsg = check_trailer(a.repo, a.head, a.on_behalf, ids, out.get('merge_base'))
        notes.append(tmsg)
        if tst == 'violation':
            viol.append(tmsg)
        incomplete = incomplete or tst == 'incomplete'
    out.update(changed=len(changes), notes=notes, violations=viol)
    if viol:
        return done(VIOLATION, result='fail')
    if incomplete:
        return done(INCOMPLETE, result='incomplete')
    return done(OK, result='ok')


if __name__ == '__main__':
    sys.exit(main())
