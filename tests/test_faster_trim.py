"""Trim on a body of many faces: the checks round the cut look only at what is near, with the answers of
the plain loops over every face and edge:
    python3 tools/run_headless.py tests/test_faster_trim.py"""
import json, os, shutil, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bpy
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import store
sys.path.insert(0, os.path.join(ROOT, "blender_nurbs", "kernel"))
import worker
sm = worker.sm

ctx = bpy.context
ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


# a solid with 60 walls and a plane across it at a slant
cu = bpy.data.curves.new("P", 'CURVE'); cu.dimensions = '3D'
sp = cu.splines.new('POLY'); sp.points.add(59); sp.use_cyclic_u = True
for k, q in enumerate(sp.points):
    a, r = 2 * np.pi * k / 60, 1.0 + 0.15 * (k % 2)
    q.co = (r * np.cos(a), 0.8 * r * np.sin(a), 0.0, 1.0)
P = bpy.data.objects.new("P", cu); ctx.collection.objects.link(P)
bpy.ops.nproto.extrude(inputs=json.dumps([["P", "S0"]]), distance=1.0, direction="Z", body="NEW")
text = ctx.active_object[store.PROP_BREP]
tmp = tempfile.mkdtemp()
sheet = worker.ext.surface_from_cvs(1, 1, [(-3, -3, 0.2), (-3, 3, 0.4), (3, -3, 0.6), (3, 3, 0.8)],
                                    [0, 0, 1, 1], [0, 0, 1, 1], None)
with open(os.path.join(tmp, "in_target.sm"), "w") as f:
    f.write(text)
worker.save(worker.ext.brep_from_surface(sheet), os.path.join(tmp, "in_c0.sm"))


_load = worker.load
def trim(**kw):
    job = {"op": "trim", "breps": {k: os.path.join(tmp, f"in_{k}.sm") for k in ("target", "c0")}, "xforms": {},
           "out": {k: os.path.join(tmp, f"out_{k}.sm") for k in ("KEEP", "DELETE")}, "out_dir": tmp,
           "cutter_breps": ["c0"], "curves": [],
           "direction": [0.0, 0.0, 1.0], "ref_point": [0.0, 0.0, 0.0], "action": "KEEP", "extend": True}
    job.update(kw)
    path = os.path.join(tmp, "job.json")
    with open(path, "w") as f:
        json.dump(job, f)
    r = worker._run(path)
    if not r["ok"]:
        print(r["trace"])
    return r.get("result"), _load(job["out"][job["action"]]) if r["ok"] else None


target = worker.load(os.path.join(tmp, "in_target.sm"))
n = target.face_count()
calls = {}
def counted(cls, name):
    f = getattr(cls, name)
    def g(*a):
        calls[name] = calls.get(name, 0) + 1
        return f(*a)
    setattr(cls, name, g)
    return lambda: setattr(cls, name, f)


# -- the helpers against plain loops --------------------------------------------------------------
faces, edges = target.faces(), target.edges()
lo, hi = (np.array(v, float) for v in target.bounding_box())
size = float(np.linalg.norm(hi - lo))
rng = np.random.default_rng(2)
mids = [np.array(worker._edge_mid(e), float) for e in edges]
pts = [lo + (hi - lo) * rng.uniform(-0.3, 1.3, 3) for _ in range(40)] + mids[::3]   # (a mid: two faces as near)
nearest = worker._Nearest(faces)
want = []
for q in pts:
    d = [f.closest_point(tuple(map(float, q)))[1] for f in faces]
    want.append((int(np.argmin(d)), min(d)))
check("nearest face: as over every face, the first of equals", [nearest(q) for q in pts] == want)

tol = 1e-4 * size
on = worker._OnEdges(edges, 48, tol)
slow = worker._near_polys([worker._edge_poly(e, 48) for e in edges], tol)
pts += [m + rng.normal(size=3) * tol * k for m in mids for k in (0.2, 0.6, 2.0)]
got, exp = [on(q) for q in pts], [slow(np.asarray(q, float)) for q in pts]
check("on an edge: as over every edge", got == exp, f"{sum(exp)} of {len(exp)}")
check("edges far from every point are not sampled", any(p is None for p in on.polys))
twin = target.copy().edges()
check("an untouched edge lies along its original", all(on.along(e, 9) for e in twin))
check("another edge does not", not worker._OnEdges(edges[1:], 48, tol).along(edges[0], 9))
check("... unless it is asked to stay", worker._OnEdges(edges[1:], 48, tol).along(
      edges[0], 9, worker._near_polys([worker._edge_poly(edges[0], 400)], tol)))


def inner_plain(f, n=13):
    (u0, v0), (u1, v1) = f.uv_domain()
    E = np.vstack([np.array(worker._edge_poly(e, 64)) for e in f.edges()])
    best, best_d = None, -1.0
    for u in np.linspace(u0, u1, n + 2)[1:-1]:
        for v in np.linspace(v0, v1, n + 2)[1:-1]:
            if f.classify_uv(float(u), float(v)) == "inside":
                p = np.array(f.surface().evaluate(float(u), float(v)))
                d = float(np.min(np.linalg.norm(E - p, axis=1)))
                if d > best_d:
                    best, best_d = p, d
    return best


check("a point well inside a face: as before", all(np.array_equal(worker._inner_point(f), inner_plain(f))
                                                   for f in sorted(faces, key=lambda f: -f.area())[:12]))

# -- whole jobs -----------------------------------------------------------------------------------
undo = [counted(sm.Face, "closest_point"), counted(sm.Face, "classify_uv"), counted(sm.Brep, "read_from_file")]
loads = [0]
def load(path):
    loads[0] += 1
    return _load(path)
worker.load = load
r, b = trim()
worker.load = _load
for u in undo:
    u()
check("trim: the part below the plane, each wall and the floor", b is not None and b.face_count() == n - 1
      and r["info"]["regions"] == 2 and r["info"]["side"] in ([True], [False]), r)
zs = np.array([worker._edge_mid(e)[2] for e in b.edges()])
check("... up to the plane", abs(zs.min()) < 1e-6 and zs.max() < 0.8)
check("few faces are asked about", calls.get("closest_point", 0) < n and calls.get("classify_uv", 0) < n, calls)
check("each body is read once", loads[0] == 2, loads)
r2, up = trim(action="DELETE")
check("the other part: the rest of the area", up.face_count() == n - 1
      and abs(b.area(1e-6) + up.area(1e-6) - target.area(1e-6)) < 1e-5 * target.area(1e-6))
r3, whole = trim(marks=[[[0.0, 0.0, 0.0], True], [[0.0, 0.0, 1.0], True]])
check("both parts kept: the cut heals, every face as it was", whole.face_count() == n
      and len(whole.edges()) == len(edges) and abs(whole.area(1e-6) - target.area(1e-6)) < 1e-6 * target.area(1e-6),
      f"{whole.face_count()} of {n} faces, {len(whole.edges())} of {len(edges)} edges")

shutil.rmtree(tmp, ignore_errors=True)
print("ALL PASS" if ok else "SOME FAILED")
if not ok:
    sys.exit(1)
