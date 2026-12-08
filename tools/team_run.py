"""Team command line (INSTRUCTIONS_v2 section 5.4; review v0.7). Nothing is loaded or run on import.

    python -m tools.team_run doctor              [--member M] [--config C]
    python -m tools.team_run validate-data       --config C --bundle B
    python -m tools.team_run smoke|pilot|run     --config C --bundle B --split dev (--release team-v1 | --candidate)
                                                 --approval approvals/<id>.json [--arms all|no_tool|tool|a,b] [--backend X]
                                                 smoke: --n 1..10   pilot: --limit 1..50   run: no limit (approval max_items)
    python -m tools.team_run table-fidelity      --config configs/team/d3_chartqa.json --bundle B --backend vlm_readout|deplot
                                                 --n 1..100 (unique charts) --approval A (--release | --candidate)
    python -m tools.team_run resume              --run <RUN_PATH> --approval approvals/<id>.json
    python -m tools.team_run audit-sample        --run <RUN_PATH> [--arm note_forced_tool] [--n 40]   (private; before export)
    python -m tools.team_run export              --run <RUN_PATH> [--audit <run>/audit/audit-<arm>.json] [--methods methods.md]
                                                 [--results results/team_2026_12_09]
    python -m tools.team_run validate-submission --path <exported dir>
    python -m tools.team_run unlock              --run <RUN_PATH>
    inspect-crops | collect | train | evaluate | audit-traces     unavailable in this release (exit 2)

Every model job prints exactly one final JSON line {"RUN_PATH": ..., "run_id": ..., "status": ...} and exits non-zero
unless the attempt completed. `--fake` (tests only) uses the deterministic fake model host; it implies --candidate,
its rows are `development`, and it needs no GPU and no model files.

Plain: this is the one command teammates use. Before any model starts it checks who you are, that the code, configs,
model files and installed packages are the released ones, how much you asked to run, and that YiTong approved exactly
that job. Every model call is booked as it happens, and an export re-checks everything before it is published.
"""
import argparse
import datetime as _dt
import hashlib
import json
import os
import platform as _platform
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

LIMITS = {'smoke': ('n', 1, 10), 'pilot': ('limit', 1, 50), 'table-fidelity': ('n', 1, 100)}
UNAVAILABLE = ('inspect-crops', 'collect', 'train', 'evaluate', 'audit-traces')
RESULTS = 'results/team_2026_12_09'
PROTOCOL = 'configs/team/protocol_v1.json'


class CliError(SystemExit):
    def __init__(self, msg, code=2):
        print(json.dumps(dict(error=msg)), flush=True)
        super().__init__(code)


# ------------------------------------------------------------------------------------------------ helpers
def jload(p):
    return json.load(open(p, encoding='utf-8'))


def platform_name():
    return 'windows' if os.name == 'nt' else 'linux'


def data_root():
    return os.environ.get('SPATIAL_LLM_DATA', os.path.join(REPO, 'data', 'public'))


def resolve_member(a):
    m = a.member
    if not m:
        r = subprocess.run(['git', '-C', REPO, 'config', 'team.member'], capture_output=True, text=True)
        m = r.stdout.strip()
    owners = jload(os.path.join(REPO, 'configs/team/owners.json'))
    if not m:
        raise CliError('no member: pass --member or run `git config team.member <yitong|nate|elaine>`')
    if m not in owners['members']:
        raise CliError(f'unknown member {m!r}')
    return m, owners


def load_cfg(path):
    """Only the released runtime configs, and only the released protocol (review v0.7 R04). Returns the resolved
    content and its digest; the worker receives this content, never a path."""
    from agent.team import artifacts
    inv = artifacts.load_inventory(REPO)
    try:
        rel = os.path.relpath(os.path.abspath(os.path.join(REPO, path) if not os.path.isabs(path) else path), REPO).replace(os.sep, '/')
    except ValueError:                                    # e.g. another drive on Windows: certainly not released
        raise CliError(f'config {path!r} is not a released runtime config')
    allowed = [f for f in inv['include'] if f.startswith('configs/team/d') and f.endswith('.json')]
    if rel not in allowed:
        raise CliError(f'config {path!r} is not a released runtime config {allowed}')
    cfg = jload(os.path.join(REPO, rel))
    if cfg.get('protocol') != PROTOCOL:
        raise CliError(f'config protocol must be {PROTOCOL}')
    proto = jload(os.path.join(REPO, PROTOCOL))
    resolved = dict(config_path=rel, config=cfg, protocol=proto)
    return cfg, proto, rel, artifacts.spec_digest(resolved)


def check_bounds(cmd, a):
    """Before anything else (same rule as E6g fix C): explicit values must be in range; run takes no limit flag."""
    if cmd in LIMITS:
        flag, lo, hi = LIMITS[cmd]
        v = getattr(a, flag)
        other = 'limit' if flag == 'n' else 'n'
        if getattr(a, other) is not None:
            raise CliError(f'{cmd} takes --{flag} only')
        if v is None or isinstance(v, bool) or not lo <= v <= hi:
            raise CliError(f'{cmd} needs --{flag} in {lo}..{hi} (got {v!r})')
        return v
    if cmd == 'run' and (a.n is not None or a.limit is not None):
        raise CliError('run takes no --n/--limit: its size is the approval record max_items')
    return None


def environment_attestation(lock_rel):
    """Installed package versions against the platform lock (pip freeze format). -> dict(lock_sha256, mismatches)."""
    import importlib.metadata as md
    p = os.path.join(REPO, lock_rel)
    if not os.path.exists(p):
        return dict(lock=lock_rel, lock_sha256=None, mismatches=['lock file missing'])
    # supported format (v0.8 N7): one `name==version` per line (what `pip freeze` prints for ordinary installs);
    # comments and blank lines allowed; anything else (options, editable/direct references, ranges) is refused
    import re
    bad, pins = [], {}
    for n, raw in enumerate(open(p, encoding='utf-8'), 1):
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r'([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9.+!_-]+)', line)
        if not m:
            bad.append(f'line {n}: unsupported lock entry {line[:60]!r} (only name==version)')
            continue
        pins[re.sub(r'[-_.]+', '-', m.group(1).lower())] = m.group(2)
    if not pins:
        bad.append('the lock pins no package')
    proto = jload(os.path.join(REPO, PROTOCOL))
    for req in proto.get('required_pins', []):
        if req not in pins:
            bad.append(f'required runtime package {req} is not pinned')
    for name, ver in sorted(pins.items()):
        try:
            got = md.version(name)
        except md.PackageNotFoundError:
            got = None
        if got != ver:
            bad.append(f'{name}: installed {got}, lock {ver}')
    from agent.team.artifacts import file_digest
    return dict(lock=lock_rel, lock_sha256=file_digest(p), mismatches=bad, pinned=len(pins))


def identity(a, cfg):
    from agent.team import artifacts
    from agent.team.tools import get_tool
    plat = platform_name()
    if a.fake:
        a.candidate = True
    if bool(a.release) == bool(a.candidate):
        raise CliError('give exactly one of --release <name> or --candidate')
    if a.release:
        try:
            desc, dsha, ex = artifacts.resolve_release(REPO, a.release, plat)
        except artifacts.ReleaseError as e:
            raise CliError(f'release check failed: {e}')
        readiness = desc.get('readiness', {}).get(cfg['domain'], {})
        return dict(release=a.release, descriptor_sha256=dsha, code_status='production', readiness=readiness), ex
    ex = artifacts.execution_digest(REPO, plat)
    tool = get_tool(cfg['tool'])
    readiness = {b: ('candidate' if tool.BACKENDS.get(b, {}).get('production') else 'fixture_only') for b in cfg['backends']}
    return dict(release=f'candidate:{ex["digest"]}', descriptor_sha256=None,
                code_status='development' if a.fake else 'candidate', readiness=readiness), ex


def select_items(bundle, split, k=None, unique_groups=False):
    its = sorted(bundle.items.get(split, []), key=lambda it: hashlib.sha256(f'order|{it.item_id}'.encode()).hexdigest())
    if unique_groups:                                     # one question per chart (table fidelity, v0.7 R02)
        seen, out = set(), []
        for it in its:
            if it.group_id not in seen:
                seen.add(it.group_id); out.append(it)
        its = out
    return its[:k] if k else its


def preflight_models(a, cfg, arms):
    """Required-role model check (no network). Fake runs need no model files."""
    if a.fake:
        return {}
    from agent.team.models import ModelAssetError, roles_for, verify_role
    proto = jload(os.path.join(REPO, PROTOCOL))
    roles = roles_for(cfg, arms, a.backend) if arms else (['chart_table'] if a.backend == 'deplot' else ['helper'])
    out = {}
    for r in roles:
        try:
            out[r] = verify_role(proto, r, data_root(), full_hash=True)
        except ModelAssetError as e:
            raise CliError(f'model preflight failed: {e}')
    return out


# ------------------------------------------------------------------------------------------------ prepare / run / resume
def _prepare(cmd, a):
    from agent.team import data, runner
    check_bounds(cmd, a)
    member, owners = resolve_member(a)
    cfg, proto, cfg_rel, resolved_sha = load_cfg(a.config)
    integrator_check = cmd in ('smoke', 'table-fidelity') and member in owners['domains']['central']['submitters']
    if member not in owners['domains'][cfg['domain']]['submitters'] and not integrator_check:
        # the central integrator may run release checks (smokes, table fidelity) on any domain (YiTong runbook §3);
        # pilots and frozen runs stay with the domain's submitters
        raise CliError(f'{member} does not submit domain {cfg["domain"]} (configs/team/owners.json)')
    if a.split == 'confirm':
        raise CliError('confirmation runs are central only and not available from team_run')
    probs = data.verify_bundle(a.bundle)
    if probs:
        raise CliError(f'bundle check failed: {probs[:5]}')
    bundle = data.load_bundle(a.bundle, splits=[a.split])
    if bundle.domain != cfg['domain']:
        raise CliError(f'bundle domain {bundle.domain} != config domain {cfg["domain"]}')
    ident, ex = identity(a, cfg)
    env = environment_attestation(artifacts_lock(ex['platform']))
    if cfg['domain'] in proto.get('allocation_required', []):                 # review v1.3 X2, before any model time
        alloc = bundle.meta.get('allocation_sha256')
        if not alloc and not a.fake:
            raise CliError(f'{cfg["domain"]} bundles must be cut from a split allocation (prepare_team_data export)')
        if ident['code_status'] == 'production' and alloc not in (proto.get('allocations') or {}).get(cfg['domain'], []):
            raise CliError(f'allocation {str(alloc)[:12]} is not frozen in the protocol for {cfg["domain"]}')
    if ident['code_status'] == 'production':
        if ex['missing']:
            raise CliError(f'inventory files missing: {ex["missing"]}')
        if env['mismatches']:
            raise CliError(f'installed packages differ from the released lock: {env["mismatches"][:5]}')
    if cmd == 'table-fidelity':
        if cfg['domain'] != 'd3':
            raise CliError('table-fidelity is for D3')
        if a.backend not in cfg['backends']:
            raise CliError(f'--backend must be one of {cfg["backends"]}')
        v = ident['readiness'].get(a.backend, 'unavailable')
        v = v.get('table_fidelity', 'unavailable') if isinstance(v, dict) else v      # per-arm map: its own entry
        if v not in runner.RUNNABLE[ident['code_status']]:
            raise CliError(f'backend {a.backend} is not runnable for a {ident["code_status"]} job')
        arms, unavailable = [], {}
        items = select_items(bundle, a.split, a.n, unique_groups=True)
        # explicit diagnostic policy (review v1.1 U3): every selected chart needs a gold table, checked here, before any
        # model time; the labels are read in this parent process only and never reach the tool
        scorer = data.load_bundle(a.bundle, splits=[a.split], with_labels=True)
        no_gold = data.missing_gold_tables(scorer, [it.item_id for it in items])
        if no_gold:
            raise CliError(f'table-fidelity refused: {len(no_gold)} selected chart(s) have no gold table, e.g. {no_gold[:3]}')
    else:
        arms_req = a.arms if a.arms in ('all', 'no_tool', 'tool') else a.arms.split(',')
        try:
            arms, unavailable = runner.resolve_arms(cfg, arms_req, a.backend, ident['readiness'], ident['code_status'])
        except ValueError as e:
            raise CliError(str(e))
        k = getattr(a, LIMITS[cmd][0]) if cmd in LIMITS else None
        items = select_items(bundle, a.split, k)
    if not items:
        raise CliError(f'no items in split {a.split}')
    models = preflight_models(a, cfg, arms)
    donors = runner.donor_map(items) if arms else {}
    from agent.team import artifacts
    spec = dict(
        schema='team-job-v2', command=cmd, member=member, domain=cfg['domain'], phase=a.phase, split=a.split,
        config_path=cfg_rel, resolved_sha256=resolved_sha, release=ident['release'],
        descriptor_sha256=ident['descriptor_sha256'], code_status=ident['code_status'], execution_digest=ex['digest'],
        policy_sha256=ex['policy_sha256'], platform=ex['platform'], bundle_digest=data.bundle_digest(a.bundle),
        bundle_id=bundle.meta['bundle_id'], item_ids_sha256=artifacts.sha256_bytes('\n'.join(it.item_id for it in items).encode()),
        n_items=len(items), arms=list(arms), unavailable=unavailable, backend=a.backend, readiness=ident['readiness'],
        donor_map_sha256=artifacts.spec_digest(donors), adapter=None, host='fake' if a.fake else 'real', models=models,
        environment=env, hardware=dict(python=sys.version.split()[0], machine=_platform.machine()))
    return member, cfg, proto, ident, items, arms, donors, spec


def artifacts_lock(platform):
    from agent.team import artifacts
    return artifacts.load_inventory(REPO)['platform_locks'][platform]


def _workspace(member, a):
    return a.work or os.environ.get('TEAM_WORK') or os.path.join(REPO, f'workspace_{member}')


def _approval(a, spec_id, attempt_id, ledger, n_items):
    from agent.team import approvals
    if a.approval is None:
        if a.fake:
            ledger.update(max_gpu_minutes=ledger.get('max_gpu_minutes', 1e6), max_items=10 ** 9,
                          approvals=ledger.get('approvals') or ['fake-test'], gpu_seconds=ledger.get('gpu_seconds', 0.0))
            return ledger
        raise CliError('--approval is required for any model job (an approval record of YiTong\'s go)')
    try:
        rec = approvals.load_record(a.approval)
        ledger = approvals.bind(rec, spec_id, attempt_id, ledger)
    except approvals.ApprovalError as e:
        raise CliError(f'approval refused: {e}')
    if n_items > rec['max_items']:
        raise CliError(f'{n_items} items exceed the approval max_items {rec["max_items"]}')
    return ledger


def _write_status(run, state, reason):
    from agent.team.artifacts import write_json_atomic
    write_json_atomic(os.path.join(run.path, 'status.json'),
                      dict(state=state, reason=reason, at=_dt.datetime.now(_dt.timezone.utc).isoformat()))


def _execute(a, run, run_id, cfg, proto, spec, items, arms, donors, ledger):
    """The run directory is already LOCKED by the caller (v0.7 R03); this function releases it."""
    from agent.team import approvals, runner, worker
    spec_host = dict(kind='fake', params=json.loads(a.fake_params or '{}')) if a.fake else \
        dict(kind='real', protocol=proto, data_root=data_root(), roles=spec['models'])
    status, reason, host = 'incomplete', '', None
    try:
        ok, why = approvals.can_continue(ledger)
        if not ok:
            raise runner.Stop(why)
        t0 = time.monotonic()
        approvals.begin_inflight(ledger, 'startup', a.hb_interval + 10.0 + 5.0); run.save_ledger(ledger)

        def tick(elapsed):                                # startup is accounted while it runs (v0.8 N3)
            approvals.tick_inflight(ledger, elapsed); run.save_ledger(ledger)
        try:
            host = worker.WorkerClient(spec_host, hb_interval=a.hb_interval,
                                       hb_timeout=a.hb_timeout or proto['budgets']['worker_heartbeat_s'],
                                       start_timeout=min(900.0, max(1.0, approvals.remaining_seconds(ledger))),
                                       on_tick=tick, tick_s=5.0)
        finally:
            approvals.end_inflight(ledger, time.monotonic() - t0); run.save_ledger(ledger)   # startup is charged
        if spec['command'] == 'table-fidelity':
            R = runner.FidelityRunner(run, run_id, items, cfg, proto, host, ledger, spec['backend'], a.bundle,
                                      os.path.join(run.path, 'scratch'), spec['code_status'],
                                      per_call_s=proto['budgets']['per_call_wall_s'])
        else:
            R = runner.Runner(run, run_id, items, arms, cfg, proto, host, ledger, spec['backend'], a.bundle, donors,
                              os.path.join(run.path, 'scratch'), spec['code_status'], per_call_s=proto['budgets']['per_call_wall_s'])
        try:
            status = R.execute()
        except runner.Stop as e:
            reason = str(e)
        for r in R.build_rows():
            run.put('rows', (r['run_id'], r['item_id'], r['route'], r['arm']), r)
    except (runner.Stop, worker.WorkerAborted) as e:
        reason = f'stopped before running: {e}'
    finally:
        if host is not None:
            host.close()
        _write_status(run, status, reason)
        run.release_lock()
    print(json.dumps(dict(RUN_PATH=run.path, run_id=run_id, status=status, reason=reason)), flush=True)
    return 0 if status == 'complete' else 3


def cmd_runlike(cmd, a):
    from agent.team import artifacts
    member, cfg, proto, ident, items, arms, donors, spec = _prepare(cmd, a)
    spec_id = artifacts.spec_digest(spec)
    if a.dry_run:                                         # stops before any approval is consumed or worker built
        print(json.dumps(dict(dry_run=True, spec_id=spec_id, n_items=len(items), arms=arms, unavailable=spec['unavailable'],
                              runtime='unknown until pilot', spec=spec)), flush=True)
        return 0
    attempt = artifacts.new_attempt_id()
    run_id = artifacts.make_run_id(member, cfg['domain'], a.phase if cmd == 'run' else cmd, spec_id, attempt)
    run = artifacts.RunDir.create(os.path.join(_workspace(member, a), 'runs'), run_id,
                                  dict(spec=spec, spec_id=spec_id, attempt_id=attempt, member=member, domain=cfg['domain'],
                                       bundle_root=os.path.abspath(a.bundle), config=spec['config_path'],
                                       arms_requested=a.arms, donors=donors, item_ids=[it.item_id for it in items],
                                       resolved=dict(config=cfg, protocol=proto), fake_params=a.fake_params))
    run.lock()                                            # before any accounting state is touched (v0.7 R03)
    try:
        ledger = _approval(a, spec_id, attempt, dict(gpu_seconds=0.0, approvals=[]), len(items))
        run.save_ledger(ledger)
    except BaseException:
        run.release_lock(); raise
    return _execute(a, run, run_id, cfg, proto, spec, items, arms, donors, ledger)


FINAL_MARKERS = ('finalizing.json', 'exported.json')


def _refuse_if_final(run):
    """Publication contract (v0.8 N4, v0.9 S2): an attempt that export has begun to finalize, or has exported, is
    final; a completed attempt has nothing to resume."""
    if any(os.path.exists(os.path.join(run.path, m)) for m in FINAL_MARKERS):
        raise CliError('this attempt was exported and is final; start a new attempt with `run` instead')
    stp = os.path.join(run.path, 'status.json')
    if os.path.exists(stp) and jload(stp).get('state') == 'complete':
        raise CliError('this attempt is already complete; nothing to resume (export it, or start a new attempt)')


def cmd_resume(a):
    from agent.team import approvals, artifacts
    run = artifacts.RunDir(os.path.abspath(a.run))
    M = run.manifest()
    s = M['spec']
    _refuse_if_final(run)                                 # early convenience check; repeated under the lock below
    a.config, a.bundle, a.split, a.phase, a.backend = M['config'], M['bundle_root'], s['split'], s['phase'], s['backend']
    a.arms = M['arms_requested']
    a.release, a.candidate = (None, True) if s['release'].startswith('candidate:') else (s['release'], False)
    a.fake = s['host'] == 'fake'
    a.fake_params = M.get('fake_params')
    a.member = M['member']
    cmd = s['command']
    a.n = s['n_items'] if cmd in ('smoke', 'table-fidelity') else None
    a.limit = s['n_items'] if cmd == 'pilot' else None
    member, cfg, proto, ident, items, arms, donors, spec = _prepare(cmd, a)
    try:
        run.check_resume(spec)
    except artifacts.RunDirError as e:
        raise CliError(str(e))
    if [it.item_id for it in items] != M['item_ids'] or donors != M['donors']:
        raise CliError('resume refused: item selection or donor map changed')
    try:
        run.lock()                                        # before reading or changing the ledger (v0.7 R03)
    except artifacts.RunDirError as e:
        raise CliError(str(e))
    try:
        _refuse_if_final(run)                             # an export may have won the lock meanwhile (v0.9 S2)
        ledger = approvals.reconcile(run.ledger())        # an interrupted call is charged conservatively
        ledger = _approval(a, M['spec_id'], M['attempt_id'], ledger, len(items))
        run.save_ledger(ledger)
    except BaseException:
        run.release_lock(); raise
    return _execute(a, run, M['run_id'], cfg, proto, spec, items, arms, donors, ledger)


# ------------------------------------------------------------------------------------------------ export
# ------------------------------------------------------------------------------------------------ audit (review v1.1 U4)
AUDIT_SCHEMA = 'team-audit-v1'
AUDIT_CATEGORIES = ('read', 'arithmetic', 'question', 'format', 'other')
AUDIT_DEFAULT_N = 40
METHODS_MAX_BYTES = 20000


def _scored_rows(run, M, S):
    """Scorer side only: the run's rows with their scores. Refuses a changed or malformed bundle (v0.7 R01, v1.1 U3)."""
    from agent.team import data, scoring
    probs = data.verify_bundle(M['bundle_root'])
    if probs or data.bundle_digest(M['bundle_root']) != S['bundle_digest']:
        raise CliError(f'the bundle (labels or media) changed since this run or is invalid; refused (v0.7 R01) {probs[:3]}')
    b = data.load_bundle(M['bundle_root'], splits=[S['split']], with_labels=True)
    items = {it.item_id: it for it in b.all_items()}
    rows = [r for r in run.all('rows')] if os.path.isdir(os.path.join(run.path, 'rows')) else []
    for r in rows:
        r.pop('_key', None)
        r['score'] = scoring.score_row(r, items[r['item_id']], b.labels[r['item_id']])
    return b, items, rows


def audit_selection(rows, arm, n=AUDIT_DEFAULT_N):
    """The audited sample: completed-but-wrong answers of one arm, in a fixed hash order (not chosen by hand)."""
    wrong = [r['item_id'] for r in rows if r['arm'] == arm and r['status'] == 'ok' and r['score'] == 0]
    return sorted(wrong, key=lambda i: hashlib.sha256(f'audit|{arm}|{i}'.encode()).hexdigest())[:n]


def cmd_audit_sample(a):
    """PRIVATE inspection before export: writes <run>/audit/sample-<arm>.md (question, gold answer, prediction, note,
    tool observation of each sampled wrong answer) and a template <run>/audit/audit-<arm>.json to fill in. The run
    folder lives in the ignored workspace; neither file is published. Only the filled JSON's categories reach the
    submission, through `export --audit`."""
    from agent.team import artifacts
    if not a.run:
        raise CliError('--run is required')
    run = artifacts.RunDir(os.path.abspath(a.run))
    try:
        run.lock()                                        # never read rows while a resume or export is writing
    except artifacts.RunDirError as e:
        raise CliError(f'audit-sample refused: the attempt is in use ({e})')
    try:
        return _audit_sample_locked(a, run)
    finally:
        run.release_lock()


def _audit_sample_locked(a, run):
    from agent.team import artifacts
    M = run.manifest(); S = M['spec']
    if S['command'] == 'table-fidelity':
        raise CliError('table-fidelity attempts have no answers to audit')
    if os.path.exists(os.path.join(run.path, 'finalizing.json')):
        raise CliError('this attempt is already finalized: an audit can only go into an export before finalization')
    arm = a.arm or 'note_forced_tool'
    if arm not in S['arms']:
        raise CliError(f'--arm must be one of the run arms {S["arms"]}')
    n = a.n or AUDIT_DEFAULT_N
    if not 1 <= n <= 200:
        raise CliError('--n must be within [1, 200]')
    b, items, rows = _scored_rows(run, M, S)
    if not rows:
        raise CliError('the attempt has no result rows yet')
    ids = audit_selection(rows, arm, n)
    d = os.path.join(run.path, 'audit'); os.makedirs(d, exist_ok=True)
    lines = [f'# PRIVATE audit sample: {M["run_id"]} / {arm} ({len(ids)} wrong answers; never publish this file)\n']
    for i in ids:
        it, lab = items[i], b.labels[i]
        pr = next(r for r in rows if r['item_id'] == i and r['arm'] == arm)
        h2 = run.get('stage', (i, arm, 'H2')) or {}
        t = (run.get('stage', (i, arm, 'T')) or {}).get('observation') or {}
        lines += [f'\n## {i}\n', f'- question: {it.question}', f'- options: {list(it.options)}' if it.options else '',
                  f'- gold: {lab.answer!r}', f'- prediction: {pr.get("pred")!r}', f'- tool status: {pr.get("tool_status")}',
                  f'- note: {h2.get("note")!r}', '- tool observation:', '```', str(t.get('text') or t.get('reason') or ''), '```']
    open(os.path.join(d, f'sample-{arm}.md'), 'w', encoding='utf-8').write('\n'.join(x for x in lines if x != '') + '\n')
    tpl = os.path.join(d, f'audit-{arm}.json')
    if not os.path.exists(tpl):
        artifacts.write_json_atomic(tpl, dict(schema=AUDIT_SCHEMA, arm=arm, n=n, sample_ids=ids,
                                              categories=list(AUDIT_CATEGORIES), labels={i: '' for i in ids}))
    print(json.dumps(dict(PRIVATE_SAMPLE=os.path.join(d, f'sample-{arm}.md'), AUDIT_TEMPLATE=tpl, sampled=len(ids))), flush=True)
    return 0


def _read_audit(a, run, M, S, items, rows):
    """Validate the filled audit before finalization: the exact fixed sample, one category per id, nothing else (no
    free text, so no question, note, table or prediction can leak into the public submission)."""
    from agent.team import artifacts
    if not getattr(a, 'audit', None):
        return None
    try:
        A = jload(a.audit)
    except (OSError, ValueError) as e:
        raise CliError(f'--audit unreadable: {e}')
    if not isinstance(A, dict) or set(A) - {'schema', 'arm', 'n', 'sample_ids', 'categories', 'labels'} \
            or A.get('schema') != AUDIT_SCHEMA:
        raise CliError(f'--audit must be a {AUDIT_SCHEMA} file made by audit-sample (only its labels are edited)')
    arm, n = A.get('arm'), A.get('n')
    if arm not in S['arms'] or not isinstance(n, int) or not 1 <= n <= 200:
        raise CliError('--audit: arm or n invalid for this run')
    want = audit_selection(rows, arm, n)
    if A.get('sample_ids') != want or sorted((A.get('labels') or {})) != sorted(want):
        raise CliError('--audit: the sampled ids are not this run\'s fixed audit sample (re-run audit-sample)')
    bad = {i: c for i, c in A['labels'].items() if c not in AUDIT_CATEGORIES}
    if bad:
        raise CliError(f'--audit: every sampled id needs one of {list(AUDIT_CATEGORIES)}; not done: {list(bad)[:5]}')
    counts = {c: sum(1 for v in A['labels'].values() if v == c) for c in AUDIT_CATEGORIES}
    return dict(sha256=artifacts.file_digest(a.audit), arm=arm, n=n, sampled=len(want), counts=counts,
                ids={c: sorted(i for i, v in A['labels'].items() if v == c) for c in AUDIT_CATEGORIES},
                wrong_total=sum(1 for r in rows if r['arm'] == arm and r['status'] == 'ok' and r['score'] == 0))


def render_audit(au):
    if not au:
        return '## Failure audit\n\nNone supplied with --audit at export.\n'
    out = [f'## Failure audit: {au["arm"]}\n',
           f'{au["sampled"]} of {au["wrong_total"]} wrong (completed) answers, in a fixed hash order, each given one '
           'category by the submitter.\n', '| Category | Count | Item ids |', '| --- | ---: | --- |']
    out += [f'| {c} | {au["counts"][c]} | {", ".join(au["ids"][c])} |' for c in AUDIT_CATEGORIES]
    return '\n'.join(out) + '\n'


def _read_methods(a, run, items):
    """Free-text methods, supplied before finalization. Refused if it quotes this run's questions, notes or tool
    observations verbatim (24+ characters): those stay private."""
    from agent.team import artifacts
    if not getattr(a, 'methods', None):
        return None
    try:
        raw = open(a.methods, 'rb').read()
        text = raw.decode('utf-8').replace('\r\n', '\n')
    except (OSError, UnicodeDecodeError) as e:
        raise CliError(f'--methods unreadable as UTF-8 text: {e}')
    if len(raw) > METHODS_MAX_BYTES:
        raise CliError(f'--methods is over {METHODS_MAX_BYTES} bytes')
    private = [it.question for it in items.values()]
    if os.path.isdir(os.path.join(run.path, 'stage')):
        for s in run.all('stage'):
            private.append(str(s.get('note') or ''))
            private.append(str(((s.get('observation') or {}).get('text')) or ''))
    for p in private:
        for frag in (x.strip() for x in p.split('\n')):
            if len(frag) >= 24 and frag in text:
                raise CliError('--methods quotes private run text (a question, note or tool observation); describe it instead')
    return dict(sha256=artifacts.file_digest(a.methods), text=text if text.endswith('\n') else text + '\n')


def cmd_export(a):
    """Export holds the attempt lock while it reads the snapshot, publishes it and commits the finality marker, so it
    never runs alongside run/resume (v0.9 S2). A live attempt is refused."""
    from agent.team import artifacts
    run = artifacts.RunDir(os.path.abspath(a.run))
    try:
        run.lock()
    except artifacts.RunDirError as e:
        raise CliError(f'export refused: the attempt is in use ({e})')
    try:
        return _export_locked(a, run)
    finally:
        run.release_lock()


def _publish_finalized(run, F, dest_requested):
    """Publish (or re-publish after a crash) EXACTLY the snapshot that finalization recorded; nothing is regenerated,
    so a later change in release-tag availability or code cannot alter an export (review v1.0 T3)."""
    from agent.team import artifacts
    if dest_requested != F['dest']:
        raise CliError(f'this attempt was finalized for {F["dest"]}; re-run export with that --results location')
    snap = os.path.join(run.path, F['snapshot_dir'])
    pred_path = os.path.join(run.path, F['predictions_file'])
    try:
        artifacts.verify_snapshot(snap, F['files'])
        if artifacts.file_digest(pred_path) != F['predictions_sha256']:
            raise artifacts.RunDirError(f'private predictions {F["predictions_file"]} missing or changed')
        if jload(os.path.join(snap, 'run_manifest.json')).get('predictions_sha256') != F['predictions_sha256']:
            raise artifacts.RunDirError('finalization record and staged snapshot disagree')
        res = artifacts.publish_export(artifacts.copy_snapshot(snap), F['dest'])
    except (artifacts.RunDirError, OSError) as e:
        raise CliError(f'export refused: {e}')
    artifacts.write_json_atomic(os.path.join(run.path, 'exported.json'), dict(F, result=res))
    eligible = jload(os.path.join(snap, 'metrics.json')).get('eligible_for_claims')
    print(json.dumps(dict(SUBMISSION=F['dest'], result=res, PRIVATE_PREDICTIONS=pred_path,
                          predictions_sha256=F['predictions_sha256'], eligible_for_claims=eligible)), flush=True)
    return 0


def _export_locked(a, run):
    """One transaction under the attempt lock (reviews v0.9 S2, v1.0 T2/T3):
      1 prepare   build the complete export privately and validate it      (failure: attempt unchanged, resumable)
      2 finalize  write the private predictions, then finalizing.json with every file hash, the snapshot folder and
                  the destination                                          (from here on: final, not resumable)
      3 publish   copy the staged bytes to the destination; then exported.json
    A retry after step 2 skips step 1 and publishes the recorded snapshot only."""
    from agent.team import artifacts, data, scoring, submission
    M = run.manifest(); S = M['spec']
    if S['command'] == 'table-fidelity':
        raise CliError('table-fidelity attempts are diagnostics: read fidelity.json in the run directory; they are not exported')
    dest = os.path.join(a.results or os.path.join(REPO, RESULTS), M['member'], M['domain'], M['run_id'])
    fin = os.path.join(run.path, 'finalizing.json')
    if os.path.exists(fin):
        F = jload(fin)
        given = dict(audit_sha256=artifacts.file_digest(a.audit) if getattr(a, 'audit', None) else None,
                     methods_sha256=artifacts.file_digest(a.methods) if getattr(a, 'methods', None) else None)
        rec = F.get('submitter_inputs') or {}
        for k, v in given.items():
            if v is not None and v != rec.get(k):        # post-finalization edits are refused (review v1.1 U4)
                raise CliError(f'this attempt is finalized; its {k.split("_")[0]} cannot change now. '
                               'Re-run export without it to recover the recorded snapshot, or start a new attempt.')
        return _publish_finalized(run, F, dest)
    st = jload(os.path.join(run.path, 'status.json')) if os.path.exists(os.path.join(run.path, 'status.json')) else dict(state='unknown')
    b, items, rows = _scored_rows(run, M, S)
    sel = M['item_ids']                                    # the run's own population (v0.7 R11)
    arms = S['arms']
    audit_in = _read_audit(a, run, M, S, items, rows)      # submitter inputs, validated BEFORE finalization (v1.1 U4)
    methods_in = _read_methods(a, run, items)
    by_arm = {x: {r['item_id']: r['score'] for r in rows if r['arm'] == x} for x in arms}
    groups = {i: items[i].group_id for i in sel}
    comps = {}
    for base in ('note_skip', '3b_direct'):
        for u in arms:
            if u != base and base in by_arm and set(by_arm[u]) == set(by_arm[base]) == set(sel):
                comps[f'{u} - {base}'] = scoring.paired(by_arm[u], by_arm[base], groups)
    metrics = dict(
        run_id=M['run_id'], domain=M['domain'], member=M['member'], status=st.get('state'), scorer=scoring.SCORER_VERSION,
        n_items=len(sel), groups=len(set(groups.values())), bundle_items_in_split=len(items),
        accuracy={x: (100.0 * sum(v.values()) / len(sel)) if sel else None for x, v in by_arm.items()},
        failed={x: sum(1 for r in rows if r['arm'] == x and r['status'] != 'ok') for x in arms},
        invalid_action_rate={x: sum(1 for r in rows if r['arm'] == x and r.get('action_valid') is False) / len(sel)
                             for x in arms if x in ('note_forced_tool', 'note_selective')},
        tool_use_rate={x: sum(1 for r in rows if r['arm'] == x and r.get('tool_used')) / len(sel)
                       for x in arms if x in ('note_forced_tool', 'note_selective')},
        fallback_rate={x: sum(1 for r in rows if r['arm'] == x and r.get('fallback_used')) / len(sel)
                       for x in arms if x in ('note_forced_tool', 'note_selective')},
        cap_hits={x: sum(1 for r in rows if r['arm'] == x and r.get('cap_hit')) for x in arms},
        paired=comps, unavailable_arms=S['unavailable'], code_status=S['code_status'],
        cost_convention=M['resolved']['protocol'].get('cost_convention'))
    # PRIVATE predictions: content-addressed file in the ignored workspace. A different snapshot gets a different name,
    # so a later or failed export can never overwrite the evidence an earlier export points to (v0.8 N4).
    pred_bytes = ''.join(json.dumps(dict(item_id=r['item_id'], arm=r['arm'], status=r['status'], pred=r.get('pred')),
                                    sort_keys=True) + '\n' for r in sorted(rows, key=lambda r: (r['item_id'], r['arm']))).encode('utf-8')
    pred_sha = artifacts.sha256_bytes(pred_bytes.replace(b'\r\n', b'\n'))
    pred_name = f'predictions-{pred_sha[:16]}.jsonl'
    pred_path = os.path.join(run.path, pred_name)
    submitter_inputs = dict(audit_sha256=audit_in['sha256'] if audit_in else None,
                            methods_sha256=methods_in['sha256'] if methods_in else None)
    man = dict(S, run_id=M['run_id'], attempt_id=M['attempt_id'], spec_id=M['spec_id'], status=st, item_ids=sel,
               predictions_sha256=pred_sha, predictions_file=pred_name, submitter_inputs=submitter_inputs)
    # execution vs publication identity (review v1.2 V1): the exported manifest must give back exactly the approved
    # specification S once attempt/publication fields are removed; spec_id is never recomputed here
    if submission.execution_spec(man) != S or artifacts.spec_digest(S) != M['spec_id']:
        raise CliError('export refused: the manifest does not reduce to the approved job specification '
                       '(an export field is not classified in submission.SPEC_EXTRA); nothing was finalized')
    release = None
    if S['code_status'] == 'production' and not S['release'].startswith('candidate:'):
        try:
            release = submission.load_release_context(REPO, S['release'])
        except (artifacts.ReleaseError, ValueError):
            release = None                                # -> 'unverified' reason, never silently eligible
    elig = submission.eligibility(man, b.meta, [dict(r, evidence=r['evidence']) for r in rows], release)
    metrics['eligible_for_claims'] = elig['eligible']
    metrics['eligibility_reasons'] = elig['reasons']
    metrics['eligibility_assessed'] = "at export; central summaries re-assess against the run's own release"

    def build(tmp):
        artifacts.write_json_atomic(os.path.join(tmp, 'run_manifest.json'), man)
        artifacts.write_json_atomic(os.path.join(tmp, 'metrics.json'), metrics)
        with open(os.path.join(tmp, 'per_item_metrics.jsonl'), 'w', encoding='utf-8') as f:
            for r in sorted(rows, key=lambda r: (r['item_id'], r['arm'])):
                f.write(json.dumps(artifacts.redact_row(r), sort_keys=True) + '\n')
        with open(os.path.join(tmp, 'stages.jsonl'), 'w', encoding='utf-8') as f:
            for r in sorted(rows, key=lambda r: (r['item_id'], r['arm'])):
                f.write(json.dumps(dict(item_id=r['item_id'], arm=r['arm'], stage_ms=r.get('stage_ms'),
                                        cost_components=r.get('cost_components'))) + '\n')
        artifacts.write_json_atomic(os.path.join(tmp, 'environment.json'), dict(S['hardware'], platform=S['platform'],
                                                                                 environment=S['environment'], models=S['models']))
        artifacts.write_json_atomic(os.path.join(tmp, 'checks.json'), dict(status=st, ledger=run.ledger()))
        open(os.path.join(tmp, 'README.md'), 'w', encoding='utf-8').write(
            f'# {M["run_id"]}\n\nDomain {M["domain"]}, member {M["member"]}, status {st.get("state")}.\n'
            f'Arms: {", ".join(arms)}. Unavailable: {S["unavailable"] or "none"}.\n'
            f'Code status: {S["code_status"]}; release {S["release"]}. Selected items: {len(sel)}.\n')
        failed = [r for r in rows if r['status'] != 'ok']
        open(os.path.join(tmp, 'failure_cases.md'), 'w', encoding='utf-8').write(
            '# Failure cases\n\n## Rows that did not complete (ids only)\n\n' +
            (''.join(f'- {r["item_id"]} / {r["arm"]}: {r["status"]}\n' for r in failed[:200]) or '- none\n') +
            '\n' + render_audit(audit_in))
        open(os.path.join(tmp, 'methods.md'), 'w', encoding='utf-8').write(
            methods_in['text'] if methods_in else '# Methods\n\n(none supplied with --methods at export)\n')

    def check(tmp):
        probs = submission.validate(tmp, check_layout=False)[0]
        if probs:
            raise artifacts.RunDirError(f'export failed validation: {probs[:5]}')
    # 1 prepare: nothing is final yet; any failure here leaves the attempt resumable with its ledger untouched
    try:
        snap, hashes = artifacts.stage_snapshot(build, run.path, validate_fn=check)
    except artifacts.RunDirError as e:
        raise CliError(f'{e} (nothing was finalized; the attempt can still be resumed)')
    # 2 finalize: the private evidence first (content-addressed, never overwritten), then the durable marker
    if not os.path.exists(pred_path):
        tmpp = f'{pred_path}.tmp-{os.getpid()}'
        open(tmpp, 'wb').write(pred_bytes)
        os.replace(tmpp, pred_path)
    elif artifacts.file_digest(pred_path) != pred_sha:
        raise CliError(f'private predictions file {pred_name} exists with different content')
    F = dict(dest=dest, snapshot_dir=os.path.basename(snap), files=hashes, predictions_file=pred_name,
             predictions_sha256=pred_sha, submitter_inputs=submitter_inputs)
    artifacts.write_json_atomic(fin, F)
    # 3 publish the staged bytes
    return _publish_finalized(run, F, dest)


def cmd_validate_submission(a):
    from agent.team import submission
    owners = jload(os.path.join(REPO, 'configs/team/owners.json'))
    probs = submission.validate(a.path, owners)[0]
    print(json.dumps(dict(path=a.path, valid=not probs, problems=probs[:50])), flush=True)
    return 0 if not probs else 1


def cmd_unlock(a):
    from agent.team import artifacts
    try:
        r = artifacts.RunDir(os.path.abspath(a.run)).unlock_stale()
    except artifacts.RunDirError as e:
        raise CliError(str(e))
    print(json.dumps(dict(unlock=r)))
    return 0


def cmd_doctor(a):
    from agent.team import artifacts
    out = dict(python=sys.version.split()[0], platform=platform_name(), repo=REPO)
    try:
        out['member'] = resolve_member(a)[0]
    except SystemExit:
        out['member'] = None
    ex = artifacts.execution_digest(REPO, platform_name())
    out.update(execution_digest=ex['digest'], inventory_files=len(ex['files']), inventory_missing=ex['missing'],
               uncommitted={f: s for f, s in ex['git_status'].items() if s != 'committed'},
               environment=environment_attestation(artifacts_lock(platform_name())))
    try:
        import torch
        out['torch'] = torch.__version__; out['cuda'] = torch.cuda.is_available()
        out['gpu'] = torch.cuda.get_device_name(0) if out['cuda'] else None
    except ImportError:
        out['torch'] = None
    if a.config:
        cfg, proto, rel, rsha = load_cfg(a.config)
        out.update(domain=cfg['domain'], arms=cfg['arms'], resolved_sha256=rsha)
    print(json.dumps(out, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ main
def parser():
    ap = argparse.ArgumentParser(prog='team_run', description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=['doctor', 'validate-data', 'smoke', 'pilot', 'run', 'table-fidelity', 'resume', 'export',
                                    'audit-sample', 'validate-submission', 'unlock', *UNAVAILABLE])
    ap.add_argument('--arm', help='audit-sample: the arm whose wrong answers are audited (default note_forced_tool)')
    ap.add_argument('--audit', help='export: the filled audit JSON from audit-sample (validated before finalization)')
    ap.add_argument('--methods', help='export: a methods.md written by the submitter (validated before finalization)')
    ap.add_argument('--member'); ap.add_argument('--config'); ap.add_argument('--bundle')
    ap.add_argument('--split', default='dev'); ap.add_argument('--phase', default='frozen')
    ap.add_argument('--arms', default='all'); ap.add_argument('--backend')
    ap.add_argument('--approval'); ap.add_argument('--release'); ap.add_argument('--candidate', action='store_true')
    ap.add_argument('--n', type=int); ap.add_argument('--limit', type=int)
    ap.add_argument('--run'); ap.add_argument('--path'); ap.add_argument('--results'); ap.add_argument('--work')
    ap.add_argument('--dry-run', dest='dry_run', action='store_true')
    ap.add_argument('--fake', action='store_true', help='TESTS ONLY: deterministic fake models; never production')
    ap.add_argument('--fake-params', dest='fake_params')
    ap.add_argument('--hb-interval', dest='hb_interval', type=float, default=2.0)
    ap.add_argument('--hb-timeout', dest='hb_timeout', type=float)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd in UNAVAILABLE:
        print(json.dumps(dict(error=f'{a.cmd} is unavailable in this release')), flush=True)
        return 2
    if a.cmd in ('smoke', 'pilot', 'run', 'validate-data', 'table-fidelity') and not (a.config and a.bundle):
        raise CliError('--config and --bundle are required')
    if a.cmd == 'validate-data':
        from agent.team import data
        cfg = load_cfg(a.config)[0]
        probs = data.verify_bundle(a.bundle)
        if not probs and data.load_bundle(a.bundle).domain != cfg['domain']:
            probs = ['bundle domain differs from config']
        print(json.dumps(dict(bundle=a.bundle, valid=not probs, problems=probs[:20], digest=None if probs else data.bundle_digest(a.bundle))))
        return 0 if not probs else 1
    if a.cmd in ('smoke', 'pilot', 'run', 'table-fidelity'):
        if a.backend is None:
            a.backend = load_cfg(a.config)[0]['backends'][0]
        return cmd_runlike(a.cmd, a)
    return dict(resume=cmd_resume, export=cmd_export, unlock=cmd_unlock, doctor=cmd_doctor,
                **{'validate-submission': cmd_validate_submission, 'audit-sample': cmd_audit_sample})[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
