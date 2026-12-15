"""Run crash-prone kernel jobs (trim, fillet) in kernel/worker.py, in a
separate Python process, and bring the results back into Blender.

A command's job gets a process of its own, started beforehand (warm): the job
does not wait for Python and the kernel to load, and nothing is carried over
from one job to the next. Live rebuilds share one kept worker instead."""

import json
import os
import shutil
import subprocess
import sys
import tempfile

from . import geom, store

WORKER = os.path.join(os.path.dirname(__file__), "kernel", "worker.py")


class JobError(RuntimeError):
    timed_out = False


class JobTimeout(JobError):
    timed_out = True


KEEP = [False]      # history's live rebuilds: every job in the kept worker (no Python start-up per step)


def xform(obj):
    loc, rot, scale = geom.world_matrix(obj).decompose()
    axis, angle = rot.to_axis_angle()
    return {"loc": list(loc), "axis": list(axis), "angle": float(angle) * 57.29577951308232,
            "scale": list(scale)}


def curve_json(kcurve):
    from .kernel import ext
    d = ext.curve_cvs(kcurve)
    return {"degree": d["degree"], "points": [list(p) for p in d["points"]],
            "knots": list(d["knots"]), "weights": list(d["weights"])}


class _Server:
    """One worker kept running (worker.py --serve): a job then costs no Python start-up or kernel load. A
    crash or a time-out ends it like a one-off worker's would; the next job starts a new one."""
    MARK = b"@@nproto-result@@ "
    MAX_JOBS = 500                        # then a fresh one (whatever the kernel keeps between jobs)

    def __init__(self):
        import queue
        import threading
        self.proc = subprocess.Popen([sys.executable, "-I", WORKER, "--serve"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.lines = queue.Queue()
        self.jobs = 0

        def pump(out, q):
            for line in iter(out.readline, b""):
                q.put(line)
            q.put(None)                   # the worker is gone
        threading.Thread(target=pump, args=(self.proc.stdout, self.lines), daemon=True).start()

    def ask(self, jpath, timeout, meanwhile=None):
        """The worker's result line for one job (None: it died during the job). meanwhile(): called once
        the job is under way."""
        import queue
        import time
        self.jobs += 1
        self.proc.stdin.write((jpath + "\n").encode())
        self.proc.stdin.flush()
        end = time.monotonic() + timeout
        if meanwhile is not None:
            meanwhile()
        while True:
            left = end - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired("worker", timeout)
            try:
                line = self.lines.get(timeout=left)
            except queue.Empty:
                raise subprocess.TimeoutExpired("worker", timeout)
            if line is None:
                return None
            if line.startswith(self.MARK):
                return line[len(self.MARK):].decode()

    def stop(self):
        try:
            self.proc.kill()
            self.proc.wait(timeout=2)
        except Exception:
            pass


SPARES = 2                                # processes kept ready for the next commands' jobs
_spares = []                              # [_Server], started and not used yet, oldest first


def warm():
    """Have SPARES worker processes started and waiting. Returns at once (they load on their own). One that
    can't be started is no error here: the job that needs it starts its own."""
    _spares[:] = [s for s in _spares if s.proc.poll() is None]
    try:
        while len(_spares) < SPARES:
            _spares.append(_Server())
    except OSError:
        pass


def _ask_fresh(op, jpath, timeout):
    """One job in a process of its own, a waiting one if there is one; the next one starts while it runs."""
    s = None
    while _spares and s is None:
        s = _spares.pop(0)
        if s.proc.poll() is not None:
            s = None
    waited = s is not None
    s = s or _Server()
    try:
        try:
            line = s.ask(jpath, timeout, warm)
        except subprocess.TimeoutExpired:
            raise JobTimeout(f"kernel {op} timed out after {timeout:.0f}s")
        except OSError:                   # (the pipe broke: it had died before this job)
            if not waited:
                raise JobError(f"the kernel process for {op} could not be started")
            s.stop()
            s = _Server()
            try:
                line = s.ask(jpath, timeout)
            except subprocess.TimeoutExpired:
                raise JobTimeout(f"kernel {op} timed out after {timeout:.0f}s")
            except OSError:
                raise JobError(f"the kernel process for {op} could not be started")
        if line is None:
            try:
                code = s.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                code = "?"
            raise JobError(f"kernel crashed during {op} (exit {code}); "
                           "Blender is fine -- try other inputs or settings")
        return json.loads(line)
    finally:
        s.stop()


_server = [None]
import threading  # noqa: E402
_server_lock = threading.Lock()           # one job at a time through the kept worker's pipe


class _AsyncServer:
    """A second kept worker for jobs Blender does not wait for (SubD to BREP's background solves): submit()
    hands it a job and returns at once, poll() (from a timer) collects the finished ones without blocking.
    No reader thread: Blender lets other Python threads run only now and then (one starved for seconds)."""

    def __init__(self):
        self.proc = subprocess.Popen([sys.executable, "-I", WORKER, "--serve"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        os.set_blocking(self.proc.stdout.fileno(), False)
        self.buf = b""
        self.queue = []                   # [(handle, tmp dir, out_keys)] in the order sent

    def submit(self, tmp, jpath, out_keys):
        self.proc.stdin.write((jpath + "\n").encode())
        self.proc.stdin.flush()
        self.queue.append((tmp, out_keys))

    def lines(self):
        """The result lines that came in (None at the end: the worker is gone)."""
        out, fd = [], self.proc.stdout.fileno()
        while True:
            try:
                chunk = os.read(fd, 1 << 16)
            except BlockingIOError:
                break
            if not chunk:
                out.append(None)
                break
            self.buf += chunk
        *done, self.buf = self.buf.split(b"\n")
        return [ln[len(_Server.MARK):].decode() for ln in done if ln.startswith(_Server.MARK)] + out


_async = [None]


def submit(op, out_keys, **params):
    """Start a job in the background worker; returns its handle (poll() gives its result later)."""
    tmp = tempfile.mkdtemp(prefix="nproto_bg_")
    job = {"op": op, "breps": {}, "xforms": {}, "out": {k: os.path.join(tmp, f"out_{k}.sm") for k in out_keys},
           "out_dir": tmp}
    job.update(params)
    jpath = os.path.join(tmp, "job.json")
    with open(jpath, "w") as f:
        json.dump(job, f)
    s = _async[0]
    if s is None or s.proc.poll() is not None:
        s = _async[0] = _AsyncServer()
    try:
        s.submit(tmp, jpath, out_keys)
    except OSError:                       # (it had died: one new worker, once)
        s = _async[0] = _AsyncServer()
        s.submit(tmp, jpath, out_keys)
    return tmp


def pending():
    return len(_async[0].queue) if _async[0] is not None else 0


def poll():
    """The background jobs finished since: [(handle, result dict or None, {key: brep text}, {npz name: arrays},
    error or None)], in the order they were sent. Never waits."""
    s = _async[0]
    if s is None or not s.queue:
        return []
    out = []
    for line in s.lines():
        if not s.queue:
            break
        if line is None:                  # the worker died: every job still in it failed
            for t, _ in s.queue:
                out.append((t, None, {}, {}, "kernel crashed (background solve); Blender is fine"))
                shutil.rmtree(t, ignore_errors=True)
            s.queue.clear()
            _async[0] = None
            break
        tmp, _ = s.queue.pop(0)
        try:
            res = json.loads(line)
            if not res.get("ok"):
                out.append((tmp, None, {}, {}, res.get("error", "kernel error")))
                continue
            breps, arrays = {}, {}
            for name in sorted(os.listdir(tmp)):
                if name.startswith("out_") and name.endswith(".sm"):
                    with open(os.path.join(tmp, name)) as f:
                        breps[name[4:-3]] = f.read()
                elif name.endswith(".npz"):
                    import numpy as np
                    with np.load(os.path.join(tmp, name)) as z:
                        arrays[name[:-4]] = {k: z[k] for k in z.files}
            out.append((tmp, res["result"], breps, arrays, None))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return out


def _stop_server():
    """End live rebuilds' kept worker (the background solves in theirs go on)."""
    if _server[0] is not None:
        _server[0].stop()
        _server[0] = None


def shutdown():
    """End every worker (the add-on is switched off; Blender quits)."""
    _stop_server()
    while _spares:
        _spares.pop().stop()
    if _async[0] is not None:
        try:
            _async[0].proc.kill()
        except Exception:
            pass
        for tmp, _ in _async[0].queue:
            shutil.rmtree(tmp, ignore_errors=True)
        _async[0] = None


import atexit  # noqa: E402
atexit.register(shutdown)


def _ask_server(op, jpath, timeout):
    with _server_lock:
        return _ask_server_locked(op, jpath, timeout)


def _ask_server_locked(op, jpath, timeout):
    s = _server[0]
    if s is None or s.proc.poll() is not None or s.jobs >= _Server.MAX_JOBS:
        _stop_server()
        s = _server[0] = _Server()
    try:
        line = s.ask(jpath, timeout)
    except subprocess.TimeoutExpired:
        _stop_server()
        raise JobTimeout(f"kernel {op} timed out after {timeout:.0f}s")
    except OSError:                       # (the pipe broke: it had died before this job)
        _stop_server()
        line = None
    if line is None:
        _stop_server()
        raise JobError(f"kernel crashed during {op}; Blender is fine -- try other inputs or settings")
    return json.loads(line)


def run(op, objects, out_keys, timeout=120.0, persistent=False, **params):
    """objects: {key: blender object (NURBS)}. Returns (result dict, {key: Brep}). persistent: in the kept
    worker (SubD to BREP's live rebuilds) instead of a process of its own. While KEEP is on
    (history's live rebuilds) every job goes to the kept worker; one that fails there (but not one that
    timed out) is run again in a new process, so nothing the kept worker carried over between jobs can
    change a result."""
    if KEEP[0] and not persistent:
        try:
            return _run(op, objects, out_keys, timeout, True, params)
        except JobError as exc:
            if exc.timed_out:
                raise
    return _run(op, objects, out_keys, timeout, persistent, params)


def _run(op, objects, out_keys, timeout, persistent, params):
    tmp = tempfile.mkdtemp(prefix="nproto_job_")
    try:
        job = {"op": op, "breps": {}, "xforms": {}, "out": {}}
        for key, obj in objects.items():
            path = os.path.join(tmp, f"in_{key}.sm")
            if isinstance(obj, tuple):          # (brep text, xform dict): an intermediate result
                text, xf = obj
            else:
                text, xf = obj[store.PROP_BREP], xform(obj)
            with open(path, "w", newline="\n") as f:      # the same bytes on Windows (no \r added)
                f.write(text)
            job["breps"][key] = path
            job["xforms"][key] = xf
        for key in out_keys:
            job["out"][key] = os.path.join(tmp, f"out_{key}.sm")
        job["out_dir"] = tmp
        job.update(params)
        jpath = os.path.join(tmp, "job.json")
        with open(jpath, "w") as f:
            json.dump(job, f)
        if persistent:
            res = _ask_server(op, jpath, timeout)
        else:
            res = _ask_fresh(op, jpath, timeout)
        if not res.get("ok"):
            raise JobError(res.get("error", "kernel error"))
        breps = {}
        for name in sorted(os.listdir(tmp)):  # declared outputs + any out_*.sm a job wrote
            if name.startswith("out_") and name.endswith(".sm"):
                with open(os.path.join(tmp, name)) as f:
                    breps[name[4:-3]] = f.read()
        return res["result"], breps
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
