"""All model work runs in ONE child process that the parent can kill (reviews v0.5 R10, v0.6 section 5, v0.7 R03-R05).

Plain: the models run in a separate helper process. The main process keeps the books (time spent, results). If the
helper process stops answering, or a call runs past its time limit, the main process kills it; killing a process
also frees its GPU memory. The item is then recorded as "aborted" and nothing more runs for that attempt.

Technical: multiprocessing 'spawn' context (Windows-safe; module-level child entry point; the host spec is plain
JSON). Real hosts receive the RESOLVED protocol content (not a path that could change after the job was approved)
and run with HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1, so a missing model fails instead of downloading. The child
sends ('hb', t) every `hb_interval` seconds from a separate thread (a lock serialises sends) and ('ok', result) /
('err', message) per task. The parent waits with Connection.poll; it calls `on_tick(elapsed_s)` at most every
`tick_s` seconds so long calls are durably accounted while they run; a missing heartbeat for `hb_timeout` seconds
or a call past `deadline_s` terminates (then kills) the child and raises WorkerAborted.
Host specs: {"kind": "fake", "params": {...}} or {"kind": "real", "protocol": {...resolved...}, "data_root": path,
"roles": {role: identity}}.
"""
import multiprocessing as mp
import os
import threading
import time

from .errors import TERMINAL_BY_NAME, WorkerAborted  # noqa: F401  (re-exported: worker.WorkerAborted)


def _child_main(spec, conn, hb_interval):
    lock = threading.Lock()
    stop = threading.Event()

    def send(msg):
        with lock:
            conn.send(msg)

    parent = mp.parent_process()

    def beat():
        while not stop.wait(hb_interval):
            if parent is not None and not parent.is_alive():
                os._exit(3)                 # the parent is gone: stop computing within one heartbeat (v0.8 N3)
            try:
                send(('hb', time.time()))
            except (OSError, EOFError):
                os._exit(3)
    threading.Thread(target=beat, daemon=True).start()
    try:
        if spec['kind'] == 'fake':
            from .fake_model import FakeHost
            host = FakeHost(spec.get('params'))
        else:
            os.environ['HF_HUB_OFFLINE'] = '1'            # never download inside an execution job (v0.7 R05)
            os.environ['TRANSFORMERS_OFFLINE'] = '1'
            from .models import RealHost
            host = RealHost(spec['protocol'], spec['data_root'], spec.get('roles'))
        send(('ready', None))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            op, kw = msg
            t0 = time.perf_counter()
            try:
                r = host.call(op, **kw)
                r['wall_ms'] = 1000.0 * (time.perf_counter() - t0)
                send(('ok', r))
            except Exception as e:   # noqa: BLE001  - the class name travels, so terminal errors stay terminal
                names = [c.__name__ for c in type(e).__mro__]
                kind = next((n for n in names if n in TERMINAL_BY_NAME), type(e).__name__)
                send(('err', (kind, f'{type(e).__name__}: {e}'[:1000])))
    finally:
        stop.set()


class WorkerClient:
    def __init__(self, spec, hb_interval=2.0, hb_timeout=120.0, start_timeout=900.0, on_tick=None, tick_s=5.0):
        self.spec, self.hb_interval, self.hb_timeout = spec, hb_interval, hb_timeout
        ctx = mp.get_context('spawn')
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_child_main, args=(spec, child, hb_interval), daemon=True)
        self.proc.start()
        child.close()
        try:
            self._wait(start_timeout, expect='ready', on_tick=on_tick, tick_s=tick_s)
        except BaseException:
            self._kill()                    # a failed or cancelled start never leaves a worker behind (v0.8 N3)
            raise

    @property
    def tail_s(self):
        """Upper bound on unobserved child work after the parent's last record: heartbeat watchdog + kill grace."""
        return self.hb_interval + 10.0

    def _kill(self):
        if self.proc.is_alive():
            self.proc.terminate(); self.proc.join(5)
            if self.proc.is_alive():
                self.proc.kill(); self.proc.join(5)

    def _wait(self, deadline_s, expect='ok', on_tick=None, tick_s=5.0):
        t0 = last = last_tick = time.monotonic()
        while True:
            if not self.proc.is_alive():
                raise WorkerAborted(f'worker exited (code {self.proc.exitcode})')
            now = time.monotonic()
            if on_tick and now - last_tick >= tick_s:
                on_tick(now - t0); last_tick = now
            if now - t0 > deadline_s:
                self._kill(); raise WorkerAborted(f'call exceeded its {deadline_s:.1f} s limit; worker killed')
            if now - last > self.hb_timeout:
                self._kill(); raise WorkerAborted(f'no heartbeat for {self.hb_timeout:.0f} s; worker killed')
            if self.conn.poll(min(0.5, self.hb_interval, max(0.01, deadline_s - (now - t0)))):
                try:
                    kind, payload = self.conn.recv()
                except (EOFError, OSError):
                    raise WorkerAborted('worker connection lost')
                if kind == 'hb':
                    last = time.monotonic(); continue
                if kind == expect:
                    return payload
                if kind == 'err':
                    name, msg = payload
                    if name in TERMINAL_BY_NAME:
                        raise TERMINAL_BY_NAME[name](f'worker: {msg}')
                    raise RuntimeError(f'worker error: {msg}')
                last = time.monotonic()

    def call(self, op, deadline_s=600.0, on_tick=None, tick_s=5.0, **kw):
        try:
            self.conn.send((op, kw))
        except (OSError, BrokenPipeError):
            raise WorkerAborted('worker connection lost')
        try:
            return self._wait(deadline_s, on_tick=on_tick, tick_s=tick_s)
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            self._kill()                    # cancellation: stop the live computation BEFORE the caller charges (v0.8 N3)
            raise

    def close(self):
        try:
            if self.proc.is_alive():
                self.conn.send(None)
                self.proc.join(10)
        except (OSError, BrokenPipeError):
            pass
        self._kill()


class InlineHost:
    """Same interface without a process (unit tests of the runner only; never used by the CLI)."""
    tail_s = 0.0

    def __init__(self, host):
        self.host = host

    def call(self, op, deadline_s=600.0, on_tick=None, tick_s=5.0, **kw):
        t0 = time.perf_counter()
        r = self.host.call(op, **kw)
        r['wall_ms'] = 1000.0 * (time.perf_counter() - t0)
        return r

    def close(self):
        pass
