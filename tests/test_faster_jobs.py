"""Faster commands give the same answers: surface extension on whole arrays, cheaper volumes, and kernel
processes started beforehand:
    blender -b --factory-startup --python tests/test_faster_jobs.py"""
import json, math, os, sys, tempfile, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bpy
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, jobs, store
from blender_nurbs.kernel import natext

ctx = bpy.context
ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


# -- the end parameter, against the one-point-at-a-time search it replaces -------------------
def slow_end_parameter(rows, U, p, distance):
    b = U[len(rows[0])]
    def length(t):
        tot = 0.0
        for R in rows:
            X = np.array([natext.curve_point(R, U, p, x) for x in np.linspace(b, t, 65)])
            tot += np.linalg.norm(np.diff(X, axis=0), axis=1).sum()
        return np.sign(t - b) * tot / len(rows)
    span0 = b - U[p]
    if distance > 0:
        lo, hi = b, b + span0
        while length(hi) < distance and hi - b < 1e3 * span0:
            hi = b + 2 * (hi - b)
    else:
        if -distance >= abs(length(U[p] + 1e-9 * span0)):
            raise ValueError
        lo, hi = U[p] + 1e-9 * span0, b
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if length(mid) < distance:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


rng = np.random.default_rng(3)
worst, pts, n_cases, t_old, t_new = 0.0, 0.0, 0, 0.0, 0.0
for case in range(24):
    p = 1 + case % 5
    n = p + 1 + int(rng.integers(0, 7))
    inner = sorted(rng.random(n - p - 1).tolist())
    if len(inner) > 2 and case % 3 == 0:
        inner[1] = inner[0]                         # a double knot
    U = [0.0] * (p + 1) + inner + [1.0] * (p + 1)
    rows = []
    for _ in range(3):
        W = rng.uniform(0.6, 1.5, (n, 1)) if case % 2 else np.ones((n, 1))
        rows.append(list(np.hstack([np.cumsum(rng.random((n, 3)), axis=0) * W, W])))
    ts = np.concatenate([np.linspace(-0.1, 1.3, 41), U])
    X = natext._points(np.array(rows), U, p, ts)
    pts = max(pts, max(float(np.abs(X[i, j] - natext.curve_point(R, U, p, t)).max() / (1 + np.abs(X[i, j]).max()))
                       for i, R in enumerate(rows) for j, t in enumerate(ts)))
    for d in (0.25, -0.15):
        t0 = time.perf_counter()
        try:
            a = slow_end_parameter(rows, U, p, d)
        except ValueError:
            continue
        t1 = time.perf_counter()
        b = natext.end_parameter(rows, U, p, d)
        t_old, t_new = t_old + t1 - t0, t_new + time.perf_counter() - t1
        worst, n_cases = max(worst, abs(a - b)), n_cases + 1
check("extension: curve points on whole arrays match one by one (inside, beyond the ends, on knots)", pts < 1e-11, pts)
check("extension: the same end parameter, at least 5x quicker", n_cases > 30 and worst < 1e-12 and t_old > 5 * t_new,
      (n_cases, worst, round(t_old, 2), round(t_new, 3)))


# -- booleans: the volume shown, and none worked out for a rebuild ----------------------------
def prim(kind, loc):
    bpy.ops.nproto.add_primitive(kind=kind)
    o = ctx.active_object
    o.location = loc
    ctx.view_layer.update()
    return o


a, b = prim("SPHERE", (0, 0, 0)), prim("BOX", (6, 0, 0))
objs = {"s0": a, "s1": b}
res, _ = jobs.run("boolean", objs, ["result"], order=["s0", "s1"], into="_world_", operation="UNION")
exact = sum(abs(store.get_brep(o).volume(1e-6)) for o in (a, b))
check("boolean: its volume to the four digits shown", abs(res["volume"] / exact - 1) < 1e-4, (res["volume"], exact))
box, ball = prim("BOX", (20, 0, 0)), prim("SPHERE", (21, 0, 0))
objs = {"s0": box, "s1": ball}
shown, quick = (jobs.run("boolean", objs, ["result"], order=["s0", "s1"], into="_world_", operation="DIFFERENCE",
                         volume=v)[1]["result"] for v in (True, False))
NONE = "9999999"                          # (how the kernel writes an edge side without a trim curve)
check("boolean: a rebuild (no volume shown) gives the very same body, every trim curve in it",
      shown == quick and NONE not in quick.split(), (len(shown), len(quick), quick.split().count(NONE)))

# -- processes started beforehand --------------------------------------------------------------
used = []
ask0 = jobs._Server.ask
def ask(self, *args, **kw):
    used.append(self)
    return ask0(self, *args, **kw)
jobs._Server.ask = ask
sheet = prim("PLANE", (12, 0, 0))
def flip(**kw):
    jobs.forget()                     # (the same job again: run it, don't remember it)
    return jobs.run("flip", {"target": (sheet[store.PROP_BREP], jobs.xform(sheet))}, ["result"], **kw)
jobs.warm()
ready = [s.proc.pid for s in jobs._spares]
jobs.warm()
check("warm: the set number of processes, not more when asked twice",
      len(ready) == jobs.SPARES and ready == [s.proc.pid for s in jobs._spares], ready)
first = flip()[1]["result"]
same = all(flip()[1]["result"] == first for _ in range(4))
pids = [s.proc.pid for s in used]
check("a job takes a waiting process, each its own, and ends it", pids[:2] == ready and len(set(pids)) == 5
      and all(s.proc.poll() is not None for s in used) and same, pids)
check("the used ones are replaced", len(jobs._spares) == jobs.SPARES
      and all(s.proc.poll() is None for s in jobs._spares))

jobs._spares[0].proc.kill()
jobs._spares[0].proc.wait()
check("a waiting process that died is passed over", flip()[1]["result"] == first)

real = jobs.WORKER
def stand_in(body):
    fd, path = tempfile.mkstemp(suffix=".py")
    with os.fdopen(fd, "w") as f:
        f.write(body)
    jobs.shutdown()
    jobs.WORKER = path
    return path
try:
    for what, body, kind, word in (
            ("crash", "import sys, os\nsys.stdin.readline()\nos._exit(11)\n", jobs.JobError, "crashed"),
            ("time-out", "import sys, time\nsys.stdin.readline()\ntime.sleep(60)\n", jobs.JobTimeout, "timed out")):
        path = stand_in(body)
        t = time.monotonic()
        try:
            flip(timeout=1.0)
            got = None
        except jobs.JobError as exc:
            got = exc
        os.remove(path)
        check(f"a {what} is reported and the process ended", type(got) is kind and word in str(got)
              and time.monotonic() - t < 10 and used[-1].proc.poll() is not None, got)
finally:
    jobs.shutdown()
    jobs.WORKER = real
check("the next job after that works", flip()[1]["result"] == first)
left = [s.proc for s in jobs._spares]
jobs.shutdown()
check("switching off ends the waiting processes", left and not jobs._spares and all(q.poll() is not None for q in left))
jobs._Server.ask = ask0

# a live rebuild's kept worker timing out leaves the background solves alone
class _Bg:
    class proc:
        poll = staticmethod(lambda: None)
        kill = staticmethod(lambda: None)
    queue = []
jobs._async[0] = bg = _Bg()
jobs._server[0] = jobs._Server()
jobs._stop_server()
check("ending the kept worker leaves the background worker running", jobs._async[0] is bg and jobs._server[0] is None)
jobs._async[0] = None

print("\nALL PASSED" if ok else "\nFAILED")
sys.stdout.flush()
if not ok:
    sys.exit(1)
