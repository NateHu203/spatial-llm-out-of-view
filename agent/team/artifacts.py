"""What ran, exactly: execution digest, release resolution, attempts, locks, atomic rows and immutable export.

INSTRUCTIONS_v2 section 4 (reviews v0.4 F1/F2, v0.5 R7/R8, v0.6 C1-C3). Standard library only.

Plain: before a run starts we fingerprint every file that can change what the code does (the list is written out in
configs/team/runtime_inventory.json). A production run must be on the released commit with exactly that
fingerprint. Each run gets its own folder; every result row is written on its own so a crash never leaves a
half-written row; and an export is built aside and only then moved into place, so it is all-or-nothing.
"""
import ast
import datetime as _dt
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import subprocess

INVENTORY = 'configs/team/runtime_inventory.json'
_MODNAME = re.compile(r'agent\.team(\.[A-Za-z_]\w*)+')   # lazy registry targets


class ReleaseError(RuntimeError):
    pass


class RunDirError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ hashing
def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, default=str).encode('utf-8')


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def spec_digest(spec):
    return sha256_bytes(canonical(spec))


def file_digest(path):
    """Text files are hashed with LF line endings (so a Windows checkout and a Linux checkout agree); binary raw."""
    data = open(path, 'rb').read()
    try:
        data.decode('utf-8')
        data = data.replace(b'\r\n', b'\n')
    except UnicodeDecodeError:
        pass
    return sha256_bytes(data)


# ------------------------------------------------------------------------------------------------ inventory (C1)
def load_inventory(repo):
    return json.load(open(os.path.join(repo, INVENTORY), encoding='utf-8'))


def _excluded(rel, inv):
    return any(rel == e or (e.endswith('/') and (rel.startswith(e) or f'/{e}' in f'/{rel}')) for e in inv['exclude'])


def inventory_files(repo, platform):
    """Sorted relative POSIX paths of every execution input, plus the list of listed-but-missing files."""
    inv = load_inventory(repo)
    files, missing = set(), []
    entries = list(inv['include']) + [inv['platform_locks'][platform]]
    for e in entries:
        full = os.path.join(repo, e)
        if e.endswith('/'):
            if not os.path.isdir(full):
                missing.append(e); continue
            for dp, dns, fs in os.walk(full):
                dns[:] = sorted(d for d in dns if d != '__pycache__')
                for f in fs:
                    rel = os.path.relpath(os.path.join(dp, f), repo).replace(os.sep, '/')
                    if not _excluded(rel, inv) and not f.endswith(('.pyc', '.pyo')):
                        files.add(rel)
        elif os.path.isfile(full):
            if not _excluded(e, inv):
                files.add(e)
        else:
            missing.append(e)
    return sorted(files), sorted(missing)


def git_status(repo, files):
    """{rel: 'committed' | 'staged' | 'unstaged' | 'untracked'} for the given files (recorded, not hashed)."""
    out = {f: 'committed' for f in files}
    r = subprocess.run(['git', '-C', repo, 'status', '--porcelain=v1', '-z', '--untracked-files=all'], capture_output=True)
    if r.returncode != 0:
        return {f: 'unknown' for f in files}
    toks = r.stdout.decode('utf-8', 'surrogateescape').split('\0')
    i = 0
    while i < len(toks) and toks[i]:
        x = toks[i]; code, path = x[:2], x[3:]
        if code[0] in 'RC':
            i += 1
        i += 1
        if path in out:
            out[path] = 'untracked' if code == '??' else ('unstaged' if code[1] != ' ' else 'staged')
    return out


def execution_digest(repo, platform):
    files, missing = inventory_files(repo, platform)
    hashes = {f: file_digest(os.path.join(repo, f)) for f in files}
    lines = ''.join(f'{f}\0{h}\n' for f, h in hashes.items()) + ''.join(f'{m}\0MISSING\n' for m in missing)
    inv = load_inventory(repo)
    pf = os.path.join(repo, inv['policy_file'])
    return dict(digest=sha256_bytes(lines.encode('utf-8')), files=hashes, missing=missing,
                git_status=git_status(repo, files), platform=platform,
                policy_sha256=file_digest(pf) if os.path.exists(pf) else None)


def unlisted_repo_imports(repo, files):
    """AST check (a test aid, not the authority): repository modules imported by inventory Python files, including
    the string targets of the fixed tool map, that are not themselves in the inventory."""
    listed = set(files)
    missing = set()
    for f in files:
        if not f.endswith('.py'):
            continue
        tree = ast.parse(open(os.path.join(repo, f), encoding='utf-8').read(), filename=f)
        mods = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods += [n.name for n in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:      # relative import inside a package
                    base = os.path.dirname(f).replace('/', '.').split('.')
                    base = base[:len(base) - (node.level - 1)] if node.level > 1 else base
                    mods.append('.'.join(base + ([node.module] if node.module else [])))
                    mods += ['.'.join(base + ([node.module] if node.module else []) + [n.name]) for n in node.names]
                elif node.module:
                    mods.append(node.module)
                    mods += [f'{node.module}.{n.name}' for n in node.names]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _MODNAME.fullmatch(node.value):
                mods.append(node.value)           # lazy registry targets
        for m in mods:
            parts = m.split('.')
            if parts[0] not in ('agent', 'tools', 'src', 'pipeline'):
                continue
            cands = ['/'.join(parts) + '.py', '/'.join(parts) + '/__init__.py']
            exist = [c for c in cands if os.path.exists(os.path.join(repo, c))]
            if exist and not any(c in listed for c in exist):
                missing.add((f, exist[0]))
    return sorted(missing)


# ------------------------------------------------------------------------------------------------ releases (C1)
def _git(repo, *args):
    r = subprocess.run(['git', '-C', repo, *args], capture_output=True)
    if r.returncode != 0:
        raise ReleaseError(f'git {" ".join(args)}: {r.stderr.decode("utf-8", "replace").strip()}')
    return r.stdout


def resolve_release(repo, name, platform):
    """Exact executable checkout policy: the descriptor (from the local tag <name>-descriptor) must name HEAD as its
    executable commit, the computed execution digest must equal the descriptor's, and no inventory file may be
    staged, unstaged or untracked. Returns (descriptor, descriptor_sha256, execution)."""
    raw = _git(repo, 'show', f'{name}-descriptor:docs/team/releases/{name}.json')
    desc = json.loads(raw.decode('utf-8'))
    head = _git(repo, 'rev-parse', 'HEAD').decode().strip()
    if desc.get('executable_commit') != head:
        raise ReleaseError(f'HEAD {head[:12]} is not the executable commit {str(desc.get("executable_commit"))[:12]} '
                           f'of {name}: git switch --detach {desc.get("executable_commit")}')
    ex = execution_digest(repo, platform)
    if ex['missing']:
        raise ReleaseError(f'inventory files missing: {ex["missing"]}')
    want = (desc.get('execution_digest') or {}).get(platform)
    if ex['digest'] != want:
        raise ReleaseError(f'execution digest {ex["digest"][:12]} differs from the released {str(want)[:12]}')
    dirty = {f: s for f, s in ex['git_status'].items() if s != 'committed'}
    if dirty:
        raise ReleaseError(f'inventory files not committed: {dirty}')
    return desc, sha256_bytes(raw), ex


# ------------------------------------------------------------------------------------------------ run ids (C2)
def new_attempt_id(now=None):
    now = now or _dt.datetime.now(_dt.timezone.utc)
    return now.strftime('%Y%m%dT%H%M%SZ') + '-' + secrets.token_hex(3)


def make_run_id(member, domain, phase, spec_id, attempt_id):
    return f'{member}-{domain}-{phase}-{spec_id[:12]}-{attempt_id}'


def write_json_atomic(path, obj):
    tmp = f'{path}.tmp-{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _pid_alive(pid):
    """Read-only liveness probe. On Windows os.kill(pid, 0) would TERMINATE the process, so the Win32 API is
    queried instead (OpenProcess + GetExitCodeProcess, STILL_ACTIVE = 259)."""
    if pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)            # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)                                    # POSIX: signal 0 only checks existence
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RunDir:
    """One attempt's folder: manifest.json (immutable), lock, rows/<key>.json, stage/<key>.json, ledger.json."""

    def __init__(self, path):
        self.path = path

    @staticmethod
    def create(root, run_id, manifest):
        path = os.path.join(root, run_id)
        os.makedirs(root, exist_ok=True)
        try:
            os.mkdir(path)                                # exclusive: a second create of the same attempt fails
        except FileExistsError:
            raise RunDirError(f'run directory exists: {path}')
        for d in ('rows', 'stage'):
            os.mkdir(os.path.join(path, d))
        write_json_atomic(os.path.join(path, 'manifest.json'), dict(manifest, run_id=run_id))
        return RunDir(path)

    def manifest(self):
        return json.load(open(os.path.join(self.path, 'manifest.json'), encoding='utf-8'))

    def check_resume(self, spec):
        """Resume only into an attempt whose immutable specification matches exactly."""
        m = self.manifest()
        if m.get('spec_id') != spec_digest(spec):
            diff = sorted(k for k in set(spec) | set(m.get('spec', {})) if spec.get(k) != m.get('spec', {}).get(k))
            raise RunDirError(f'resume refused: the resolved job differs from this attempt in {diff}')
        return m

    # -------------------------------------------------------------------- lock
    def lock(self):
        p = os.path.join(self.path, 'lock.json')
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError):     # Windows reports a lock being deleted as PermissionError
            try:
                holder = open(p, encoding='utf-8').read()
            except OSError:
                holder = '(being released)'
            raise RunDirError(f'another writer holds {p}: {holder}')
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(dict(pid=os.getpid(), host=socket.gethostname(), started=new_attempt_id()), f)
        return p

    def release_lock(self):
        p = os.path.join(self.path, 'lock.json')
        if os.path.exists(p):
            os.remove(p)

    def unlock_stale(self):
        """Clear a lock only if it was taken on this host by a process that no longer exists."""
        p = os.path.join(self.path, 'lock.json')
        if not os.path.exists(p):
            return 'no lock'
        L = json.load(open(p, encoding='utf-8'))
        if L.get('host') != socket.gethostname():
            raise RunDirError(f'lock taken on another host ({L.get("host")}); not cleared')
        if _pid_alive(int(L.get('pid', -1))):
            raise RunDirError(f'lock holder pid {L.get("pid")} is still running')
        os.remove(p)
        with open(os.path.join(self.path, 'unlock.log'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(dict(cleared=L, at=new_attempt_id())) + '\n')
        return 'cleared'

    # -------------------------------------------------------------------- rows
    @staticmethod
    def _key_name(key):
        return sha256_bytes(canonical(list(key)))[:32] + '.json'

    def put(self, kind, key, obj):
        write_json_atomic(os.path.join(self.path, kind, self._key_name(key)), dict(obj, _key=list(key)))

    def get(self, kind, key):
        p = os.path.join(self.path, kind, self._key_name(key))
        return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None

    def all(self, kind):
        d = os.path.join(self.path, kind)
        out = []
        for f in sorted(os.listdir(d)):
            if f.endswith('.json'):                       # *.tmp-* files of an interrupted write are ignored
                out.append(json.load(open(os.path.join(d, f), encoding='utf-8')))
        return out

    def ledger(self):
        p = os.path.join(self.path, 'ledger.json')
        return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else dict(gpu_seconds=0.0, approvals=[])

    def save_ledger(self, L):
        write_json_atomic(os.path.join(self.path, 'ledger.json'), L)


# ------------------------------------------------------------------------------------------------ export (C3)
EXPORT_ROW_FIELDS = ('run_id', 'item_id', 'group_id', 'split', 'route', 'arm', 'status', 'score', 'evidence',
                     'media_sha256', 'tool_status', 'tool_used', 'action_valid', 'action_reason', 'forced_dispatched',
                     'fallback_used', 'recovered_errors', 'note_tokens', 'action_tokens', 'cap_hit', 'ms_total', 'stage_ms',
                     'cost_components')
EXPORT_FILES = ('README.md', 'run_manifest.json', 'metrics.json', 'per_item_metrics.jsonl', 'stages.jsonl',
                'environment.json', 'checks.json', 'artifact_manifest.json', 'failure_cases.md', 'methods.md')


def redact_row(r):
    return {k: r[k] for k in EXPORT_ROW_FIELDS if k in r}


def _tree_hashes(d):
    return {f: file_digest(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f != 'artifact_manifest.json'}


def stage_snapshot(build_fn, run_path, validate_fn=None):
    """Build the COMPLETE proposed export privately in the run folder and validate it (review v1.0 T2/T3).
    -> (snapshot_dir, {file: sha256}). The folder is named by the hash of its file hashes and never modified; nothing
    is marked final here, so a failed build or validation leaves the attempt exactly as it was."""
    tmp = os.path.join(run_path, f'staging.tmp-{os.getpid()}-{secrets.token_hex(2)}')
    os.mkdir(tmp)
    try:
        build_fn(tmp)
        hashes = _tree_hashes(tmp)
        write_json_atomic(os.path.join(tmp, 'artifact_manifest.json'), dict(files=hashes))
        missing = [f for f in EXPORT_FILES if not os.path.exists(os.path.join(tmp, f))]
        if missing:
            raise RunDirError(f'export incomplete, missing {missing}')
        if validate_fn is not None:
            validate_fn(tmp)
        snap = os.path.join(run_path, f'export-snapshot-{spec_digest(hashes)[:16]}')
        if os.path.exists(snap):
            if _tree_hashes(snap) != hashes:
                raise RunDirError(f'staged snapshot {snap} exists with different content')
        else:
            os.rename(tmp, snap)
        return snap, hashes
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)


def verify_snapshot(snap, hashes):
    """The staged bytes still match what finalization recorded (any changed file is detected)."""
    if not os.path.isdir(snap):
        raise RunDirError(f'staged snapshot {snap} is missing')
    if _tree_hashes(snap) != hashes:
        raise RunDirError(f'staged snapshot {snap} changed since finalization')


def copy_snapshot(snap):
    """build_fn for publish_export that publishes the staged bytes unchanged."""
    def build(tmp):
        for f in os.listdir(snap):
            if f != 'artifact_manifest.json':
                shutil.copyfile(os.path.join(snap, f), os.path.join(tmp, f))
    return build


def publish_export(build_fn, dest, validate_fn=None):
    """build_fn(tmp_dir) writes the files. The folder is built aside, validated, then moved into place. An existing
    destination is compared file by file: identical -> 'already exported'; anything else -> error."""
    parent = os.path.dirname(dest)
    os.makedirs(parent, exist_ok=True)
    tmp = f'{dest}.tmp-{os.getpid()}-{secrets.token_hex(2)}'
    os.mkdir(tmp)
    try:
        build_fn(tmp)
        hashes = _tree_hashes(tmp)
        write_json_atomic(os.path.join(tmp, 'artifact_manifest.json'), dict(files=hashes))
        missing = [f for f in EXPORT_FILES if not os.path.exists(os.path.join(tmp, f))]
        if missing:
            raise RunDirError(f'export incomplete, missing {missing}')
        if validate_fn is not None:
            validate_fn(tmp)                              # the strict submission validator, before publication
        if os.path.exists(dest):
            old = os.path.join(dest, 'artifact_manifest.json')
            if os.path.exists(old) and json.load(open(old, encoding='utf-8')).get('files') == hashes \
                    and _tree_hashes(dest) == hashes:
                return 'already exported'
            raise RunDirError(f'export destination exists with different content: {dest}')
        # one directory rename (v0.7 section 5): atomic, so a crash never exposes a partial final folder. Windows refuses
        # an existing destination; POSIX refuses a non-empty one (and the existence check above covers the rest).
        os.rename(tmp, dest)
        return 'exported'
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
