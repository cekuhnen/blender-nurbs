"""Speed round 3: the faster paths give what the slower ones gave, and stay bounded:
    python3 tools/run_headless.py tests/test_speed_round3.py
- store.nearest_rows keeps its distance table small however many rows it searches (Mesh to BREP of a dense
  mesh asked for 12 GB at a time),
- mesh_brep: the closed-form circle fit, the rail index and bands not regrown from every pair of a refused round,
- surfmap.tensor (Unroll), snapping.closest_on_spans (exact crossings), face centres found only near the mouse."""
import math, os, sys, time, tracemalloc
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import curvejoin, mesh_brep, snapping as sn, store, surfmap

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
rng = np.random.default_rng(3)
T = time.perf_counter

# ---- nearest_rows: right, and no table past NEAREST_CELLS numbers
flat = rng.random((400_000, 3))
Q = rng.random((3000, 3))
tracemalloc.start()
k = store.nearest_rows(flat, Q)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
from mathutils import kdtree
kd = kdtree.KDTree(len(flat))
for i, p in enumerate(flat):
    kd.insert(p, i)
kd.balance()
ref = np.array([kd.find(q)[1] for q in Q])
far = np.abs(np.linalg.norm(flat[k] - Q, axis=1) - np.linalg.norm(flat[ref] - Q, axis=1)).max()
check("nearest_rows: the nearest of 400 000 rows", far < 1e-9, far)     # (4096 rows a batch were 13 GB here)
check("nearest_rows: its tables stay small", peak < 400e6, f"peak {peak / 1e6:.0f} MB")
few = rng.random((50, 3))
check("nearest_rows: few rows as before", np.array_equal(store.nearest_rows(few, Q),
      np.argmin(np.linalg.norm(Q[:, None] - few[None], axis=2), axis=1)))

# ---- fit_circle: the least-squares circle lstsq gave
def circle_lstsq(P, axis):
    u = np.cross(axis, (1.0, 0.0, 0.0) if abs(axis[0]) < 0.9 else (0.0, 1.0, 0.0))
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    c0 = P.mean(0)
    x, y = (P - c0) @ u, (P - c0) @ w
    s = np.linalg.lstsq(np.column_stack([x, y, np.ones_like(x)]), -(x * x + y * y), rcond=None)[0]
    cx, cy = -0.5 * s[0], -0.5 * s[1]
    r2 = cx * cx + cy * cy - s[2]
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    return c0 + cx * u + cy * w, r, float(np.abs(np.hypot(x - cx, y - cy) - r).max())

worst, n_none = 0.0, 0
for trial in range(400):
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    n = int(rng.integers(3, 40))
    if trial % 4 == 3:                      # points on a line (degenerate: the least-norm answer)
        P = rng.normal(size=3) + np.outer(np.linspace(0, 1, n), np.cross(ax, rng.normal(size=3)))
    else:                                   # an arc, a little noisy, anywhere
        u = np.cross(ax, rng.normal(size=3)); u /= np.linalg.norm(u)
        a = rng.uniform(0, 2 * math.pi) + np.linspace(0, rng.uniform(0.1, 2 * math.pi), n)
        r = 10 ** rng.uniform(-2, 2)
        P = rng.normal(size=3) * r + r * (np.outer(np.cos(a), u) + np.outer(np.sin(a), np.cross(ax, u))) \
            + np.outer(rng.normal(size=n), ax) + 1e-4 * r * rng.normal(size=(n, 3))
    a, b = mesh_brep.fit_circle(P, ax), circle_lstsq(P, ax)
    if a is None or b is None:
        n_none += (a is None) != (b is None)
        continue
    scale = max(b[1], float(np.ptp(P, axis=0).max()))
    if trial % 4 != 3:
        worst = max(worst, float(np.linalg.norm(a[0] - b[0])) / scale, abs(a[1] - b[1]) / scale, abs(a[2] - b[2]) / scale)
    else:
        worst = max(worst, min(abs(a[2] - b[2]) / scale, 1.0) if b[1] < 1e6 * scale else 0.0)
check("fit_circle: as lstsq gave it", worst < 1e-7 and n_none == 0, (worst, n_none))

# ---- the recogniser on a bevelled plate with holes, a sphere, a torus
def plate(seg, holes, bevel):
    bpy.ops.mesh.primitive_cube_add(size=2)
    a = ctx.object
    for i in range(holes):
        bpy.ops.mesh.primitive_cylinder_add(vertices=seg, radius=0.12, depth=3,
                                            location=(-0.8 + 1.6 * (i % 5) / 4, -0.8 + 1.6 * (i // 5) / 4, 0))
        c = ctx.object
        m = a.modifiers.new("b", 'BOOLEAN')
        m.object, m.operation, m.solver = c, 'DIFFERENCE', 'EXACT'
        c.hide_set(True)
    if bevel:
        m = a.modifiers.new("v", 'BEVEL')
        m.width, m.segments, m.limit_method = 0.05, 8, 'ANGLE'
    return a

def recognise(o):
    ctx.view_layer.update()
    V, F, size = mesh_brep.mesh_arrays(o, ctx.evaluated_depsgraph_get(), 1e-5)
    t = T()
    return mesh_brep.Recognizer(V, F, size), T() - t

r, took = recognise(plate(16, 3, True))
check("bevelled plate: 3 holes, 30 fillet grids", len(r.bands) == 3 and len(r.grids) == 30,
      (len(r.bands), len(r.grids), f"{took:.1f} s (10.4 s before)"))
check("bevelled plate: recognised in time", took < 6.0, f"{took:.1f} s")

def rail_all_edges(self, regs, j, ax):          # as it was: every edge of the mesh per question
    V, rid, ins = self.V, self.rid, set(regs)
    total = 0.0
    for (a, b), fs in self.E.items():
        if len(fs) == 2 and {rid[fs[0]], rid[fs[1]]} & ins and j in (rid[fs[0]], rid[fs[1]]):
            d = V[b] - V[a]
            ln = float(np.linalg.norm(d))
            if ln > 1e-12 and abs(d @ ax) > 0.99996 * ln:
                total += ln
    return total

worst, asked, long_ = 0.0, 0, 0
nreg = len(r.rarea)
for trial in range(300):
    s = int(rng.integers(nreg))
    regs = [s] + [int(x) for x in list(r.adj.get(s, ()))[:int(rng.integers(0, 3))]]
    near = sorted({int(x) for k in regs for x in r.adj.get(k, ())})
    j = int(rng.choice(near)) if near and trial % 5 else int(rng.choice(regs))
    for ax in np.eye(3):
        a, b = r._rail(regs, j, ax), rail_all_edges(r, regs, j, ax)
        worst, asked, long_ = max(worst, abs(a - b)), asked + 1, long_ + (b > 1e-6)
check("rail lengths from the index: as over every edge", worst < 1e-12 and long_ > 10, (worst, asked, long_))

bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24)
r, took = recognise(ctx.object)
check("sphere 48 x 24: no round found, in time", not r.bands and took < 5.0, (len(r.bands), f"{took:.1f} s (11.8 s before)"))
bpy.ops.mesh.primitive_torus_add(major_segments=96, minor_segments=24)
r, took = recognise(ctx.object)
check("torus: its 96 rings", len(r.bands) == 96, (len(r.bands), f"{took:.2f} s"))

# ---- surfmap.tensor: the einsum it replaces
Bu, Bv, C = rng.random((37, 9)), rng.random((23, 7)), rng.random((9, 7, 2))
d = np.abs(surfmap.tensor(Bu, C, Bv) - np.einsum("ia,abd,jb->ijd", Bu, C, Bv)).max()
check("surfmap.tensor: the same sum", d < 1e-13 and surfmap.tensor(Bu, C, Bv).shape == (37, 23, 2), d)

# ---- closest_on_spans: the same point as evaluated one by one
def closest_one_by_one(spans, Q, g0, h, rounds=16):
    point = lambda g: curvejoin.eval_span(spans[int(min(max(np.floor(g), 0), len(spans) - 1))],
                                          [g - int(min(max(np.floor(g), 0), len(spans) - 1))])[0]
    n = len(spans)
    for _ in range(rounds):
        gs = np.clip(g0 + np.linspace(-h, h, 9), 0.0, n)
        X = np.array([point(g) for g in gs])
        g0 = float(gs[np.argmin(np.linalg.norm(X - Q, axis=1))])
        h *= 0.3
    return point(g0)

spans = []
for k in range(5):                                  # rational cubic spans, joined end to end
    P = np.cumsum(rng.random((4, 3)), axis=0) + (spans[-1][-1, :3] / spans[-1][-1, 3] if spans else 0.0)
    w = np.r_[1.0, rng.uniform(0.5, 2.0, 2), 1.0]
    if spans:
        P[0] = spans[-1][-1, :3] / spans[-1][-1, 3]
    spans.append(np.column_stack([P * w[:, None], w]))
worst = 0.0
t_new = t_old = 0.0
for trial in range(200):
    g0 = rng.uniform(0, 5)
    Qp = sn._span_point(spans, g0) + 0.05 * rng.normal(size=3)
    t = T(); a = sn.closest_on_spans(spans, Qp, g0 + rng.uniform(-0.02, 0.02), 1.5 / 32); t_new += T() - t
    t = T(); b = closest_one_by_one(spans, Qp, g0, 1.5 / 32); t_old += T() - t
    worst = max(worst, abs(np.linalg.norm(a - Qp) - np.linalg.norm(b - Qp)))
check("closest_on_spans: as near as point by point", worst < 1e-9, worst)
check("closest_on_spans: faster", t_new < 0.6 * t_old, f"{1e3 * t_new / 200:.2f} ms, {1e3 * t_old / 200:.2f} ms point by point")

# ---- face centres: an estimate first, the exact one only with the mouse near it
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
bpy.ops.nproto.add_primitive(kind='BOX', width=4.0, depth=3.0, height=2.0)
box = ctx.view_layer.objects.active
ctx.view_layer.update()
VM = np.eye(4)
VM[2, 3] = -10.0
view = sn.View(np.diag([1 / 4.0, 1 / 4.0, -0.01, 1.0]) @ VM, VM, 1000, 1000)      # from the top, 125 px a unit
px = lambda P: view.project(np.asarray(P, float))[0][0]
M = np.array(box.matrix_world)
W = lambda p: M[:3, :3] @ np.asarray(p, float) + M[:3, 3]
faces = store.get_brep(box).faces()
top = max(range(len(faces)), key=lambda i: faces[i].centroid(1e-3)[2])
c_true = W(sn._center_of(faces[top]))
sn._CENTERS.clear(); sn._ROUGH.clear()
tg = sn.collect([box])
hit = tg.pick_info(view, px(c_true) + np.array([150.0, 90.0]), [])
exact = sn._CENTERS.get(box.session_uid, (0, {}))[1]
rough = sn._ROUGH.get(box.session_uid, (0, {}))[1]
check("mouse on a face, away from its centre: only estimates", not exact and top in rough
      and (hit is None or hit["kind"] != "center"), (sorted(exact), sorted(rough), hit and hit["kind"]))
hit = tg.pick_info(view, px(c_true) + np.array([3.0, -2.0]), [])
exact = sn._CENTERS.get(box.session_uid, (0, {}))[1]
check("mouse near the centre: the exact centre snaps", hit is not None and hit["kind"] == "center"
      and np.linalg.norm(np.asarray(hit["P"]) - c_true) < 1e-12 and top in exact, (hit and hit["kind"], sorted(exact)))
check("the exact centre serves as the estimate after", np.allclose(sn.face_center(box, top, rough=True), sn.face_center(box, top)))
box[store.PROP_REV] = box.get(store.PROP_REV, 0) + 1
check("a new revision: new centres", sn.face_center(box, top, rough=True) is not None
      and top not in sn._CENTERS.get(box.session_uid, (0, {}))[1] and sn._ROUGH[box.session_uid][0] == box[store.PROP_REV])
from blender_nurbs import fileload
fileload.flush()
check("opening a file drops them", not sn._CENTERS and not sn._ROUGH)

print("ALL OK" if ok else "SOME FAILED")
sys.stdout.flush()
os._exit(0 if ok else 1)
