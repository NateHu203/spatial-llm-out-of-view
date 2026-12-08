"""Execution approvals (INSTRUCTIONS_v2 section 1; reviews v0.5 R10, v0.6 C2). Standard library only.

Plain: a GPU job runs only with a record of YiTong's approval for exactly that job. The record names the job's
fingerprint (what will run, on which data, with which settings), a time budget and an expiry. It is tied to one run
attempt the first time it is used; time spent is added up in the attempt's ledger, so restarting never gives a fresh
budget. The assistant writes a record only after the approval is given in chat, and quotes it in `note`.

Record (approvals/<approval_id>.json; private, gitignored):
    {"approval_id", "approved_by", "approved_at", "job_digest", "max_items", "max_gpu_minutes",
     "expires_at" (ISO 8601 with offset), "note", optional "attempt_id" (required for a replacement record),
     optional "max_train_steps"}
"""
import datetime as _dt
import json
import os

from .artifacts import write_json_atomic

REQUIRED = ('approval_id', 'approved_by', 'approved_at', 'job_digest', 'max_items', 'max_gpu_minutes', 'expires_at', 'note')
BINDINGS = '_bindings.json'


class ApprovalError(RuntimeError):
    pass


def load_record(path):
    rec = json.load(open(path, encoding='utf-8'))
    miss = [k for k in REQUIRED if k not in rec]
    if miss:
        raise ApprovalError(f'approval record {path} lacks {miss}')
    if not str(rec['note']).strip():
        raise ApprovalError('approval note must quote the approval given in chat')
    import math
    m = rec['max_gpu_minutes']
    if isinstance(m, bool) or not isinstance(m, (int, float)) or not math.isfinite(m) or m <= 0:
        raise ApprovalError('max_gpu_minutes must be a finite positive number')
    for k in ('max_items', 'max_train_steps'):
        if k in rec and (isinstance(rec[k], bool) or not isinstance(rec[k], int) or rec[k] <= 0):
            raise ApprovalError(f'{k} must be a positive whole number')
    rec['_path'] = os.path.abspath(path)
    return rec


def _now(now):
    return now or _dt.datetime.now(_dt.timezone.utc)


def expired(rec, now=None):
    exp = _dt.datetime.fromisoformat(rec['expires_at'])
    if exp.tzinfo is None:
        raise ApprovalError('expires_at needs a time zone offset')
    return _now(now) >= exp


def bind(rec, spec_id, attempt_id, ledger, now=None):
    """Check that the record authorizes this resolved job and this attempt; bind it. Mutates and returns ledger."""
    if rec['job_digest'] != spec_id:
        raise ApprovalError(f'approval {rec["approval_id"]} is for job {rec["job_digest"][:12]}, not {spec_id[:12]}')
    if expired(rec, now):
        raise ApprovalError(f'approval {rec["approval_id"]} expired at {rec["expires_at"]}')
    if rec.get('attempt_id') not in (None, attempt_id):
        raise ApprovalError(f'approval {rec["approval_id"]} names attempt {rec["attempt_id"]}, not {attempt_id}')
    if ledger.get('approvals') and rec.get('attempt_id') is None and rec['approval_id'] not in ledger['approvals']:
        raise ApprovalError('a replacement approval for an existing attempt must name that attempt_id')
    reg_path = os.path.join(os.path.dirname(rec['_path']), BINDINGS)
    with _exclusive(reg_path + '.lock'):                 # one consumer at a time (v0.7 R03)
        reg = json.load(open(reg_path, encoding='utf-8')) if os.path.exists(reg_path) else {}
        bound = reg.get(rec['approval_id'])
        if bound not in (None, attempt_id):
            raise ApprovalError(f'approval {rec["approval_id"]} is already bound to attempt {bound}')
        reg[rec['approval_id']] = attempt_id
        write_json_atomic(reg_path, reg)
    if rec['approval_id'] not in ledger.setdefault('approvals', []):
        ledger['approvals'].append(rec['approval_id'])
    ledger['max_gpu_minutes'] = rec['max_gpu_minutes']
    ledger['max_items'] = rec['max_items']
    ledger['expires_at'] = rec['expires_at']
    ledger.setdefault('gpu_seconds', 0.0)
    return ledger


class _exclusive:
    """A cross-process mutex by exclusive file creation; waits up to `timeout` s, then refuses."""

    def __init__(self, path, timeout=30.0):
        self.path, self.timeout = path, timeout

    def __enter__(self):
        import time
        t0 = time.monotonic()
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except (FileExistsError, PermissionError):     # Windows: PermissionError while another holder deletes it
                if time.monotonic() - t0 > self.timeout:
                    raise ApprovalError(f'approval registry busy ({self.path}); retry, or remove it if no job is running')
                time.sleep(0.05)

    def __exit__(self, *exc):
        os.close(self.fd)
        os.remove(self.path)


def begin_inflight(ledger, op, tail_s=0.0):
    """Durable marker of work in progress; a crash leaves it for reconcile() (v0.7 R03). `tail_s` bounds the child work
    that can follow the parent's last record (heartbeat watchdog + kill grace, v0.8 N3)."""
    import time
    now = time.time()
    ledger['inflight'] = dict(op=op, started=now, last=now, tail_s=float(tail_s))
    return ledger


def tick_inflight(ledger, elapsed_s):
    import time
    if ledger.get('inflight'):
        ledger['inflight']['last'] = ledger['inflight']['started'] + float(elapsed_s)
        ledger['inflight']['ticked_at'] = time.time()
    return ledger


def end_inflight(ledger, seconds):
    ledger.pop('inflight', None)
    return charge(ledger, seconds)


def reconcile(ledger, tick_s=5.0):
    """On resume: an interrupted in-flight call is charged conservatively (last recorded progress + one tick)."""
    f = ledger.pop('inflight', None)
    if f:
        s = (f['last'] - f['started']) + tick_s + float(f.get('tail_s', 0.0))
        charge(ledger, s)
        ledger.setdefault('reconciled', []).append(dict(op=f['op'], charged_s=s))
    return ledger


def remaining_seconds(ledger):
    """Cumulative over the attempt: budget of the current record minus everything spent so far (any record)."""
    return max(0.0, 60.0 * float(ledger.get('max_gpu_minutes', 0)) - float(ledger.get('gpu_seconds', 0.0)))


def charge(ledger, seconds):
    ledger['gpu_seconds'] = float(ledger.get('gpu_seconds', 0.0)) + max(0.0, float(seconds))
    return ledger


def can_continue(ledger, now=None):
    """(ok, reason). Expired approval: running work stops before the next item; a resume needs a new record."""
    if ledger.get('expires_at') and _dt.datetime.fromisoformat(ledger['expires_at']) <= _now(now):
        return False, 'approval expired'
    if remaining_seconds(ledger) <= 0:
        return False, 'GPU budget exhausted'
    return True, ''
