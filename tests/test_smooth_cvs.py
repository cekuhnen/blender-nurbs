"""Smooth Curve / Smooth Surface (smoothcv.py):
    python3 tools/run_headless.py tests/test_smooth_cvs.py"""
import json, math, os, sys
import bpy, bmesh
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import curvejoin, curvetools, cvs, features, geom, history_ui, smoothcv, store
from blender_nurbs.kernel import load as _kl
from blender_nurbs.ops_sweep import continuity_report
ext = _kl().blender_ext

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
hist = lambda on: setattr(ctx.scene.nproto_settings, "construction_history", on)
rng = np.random.default_rng(3)

def select(*objs):
    if ctx.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    ctx.view_layer.objects.active = objs[-1]

def curve(name, pts, cyclic=False, order=4, kind='NURBS', endpoint=True, bezier=False):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new(kind); sp.points.add(len(pts) - 1)
    for p, q in zip(sp.points, pts):
        p.co = (*q, 1.0)
    sp.use_cyclic_u = cyclic
    if kind == 'NURBS':
        sp.use_endpoint_u, sp.use_bezier_u = endpoint and not cyclic, bezier; sp.order_u = order
    o = bpy.data.objects.new(name, cu); ctx.collection.objects.link(o); ctx.view_layer.update()
    return o

def bezier(name, rows, cyclic=False):
    """rows: (point, left handle, right handle)"""
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new('BEZIER'); sp.bezier_points.add(len(rows) - 1)
    for b, (c, l, r) in zip(sp.bezier_points, rows):
        b.handle_left_type = b.handle_right_type = 'FREE'
        b.co, b.handle_left, b.handle_right = c, l, r
    sp.use_cyclic_u = cyclic
    o = bpy.data.objects.new(name, cu); ctx.collection.objects.link(o); ctx.view_layer.update()
    return o

X_of = lambda o: smoothcv.spline_cvs(o.data.splines[0])[0]
rough = lambda X: float(np.linalg.norm(X[2:] - 2 * X[1:-1] + X[:-2], axis=1).max())

# --- curves
xs = np.linspace(0, 10, 12)
wob = [(x, 0.4 * math.sin(x / 2) + 0.25 * rng.uniform(-1, 1), 0.0) for x in xs]
c = curve("Wobbly", wob); a = X_of(c); select(c)
r = bpy.ops.nproto.smooth_curve(smooth_strength=0.5, smooth_ends="G1")
b = X_of(c)
dev = curvetools.DEVIATION[c.name][0]["max"]
check("a wobbly curve: calmer hull, the same CVs and degree, first two CVs of each end still",
      r == {'FINISHED'} and rough(b) < 0.6 * rough(a) and len(a) == len(b) and c.data.splines[0].order_u == 4
      and np.abs((a - b)[[0, 1, -2, -1]]).max() == 0, f"{rough(a):.2f} -> {rough(b):.2f}")
A_, B_ = (curvetools.dense_samples(curvejoin.spline_spans(o.data.splines[0])) for o in (curve("tmp", wob), c))
d2 = max(np.linalg.norm(A_ - p, axis=1).min() for p in B_[::7])
check("the deviation is the distance from the original", abs(d2 - dev) < 0.05 * dev, f"{dev:.4f} vs {d2:.4f}")
bpy.ops.nproto.smooth_curve(smooth_strength=0.5, smooth_ends="G1")
check("run again: calmer still", rough(X_of(c)) < rough(b))
c2 = curve("Wobbly2", wob); select(c2)
bpy.ops.nproto.smooth_curve(smooth_strength=0.5, smooth_passes=2, smooth_ends="G1")
check("two passes = run twice", np.abs(X_of(c2) - X_of(c)).max() < 1e-5)
for e, k in (("G0", 1), ("G2", 3)):
    c = curve("E" + e, wob); select(c); bpy.ops.nproto.smooth_curve(smooth_strength=1.0, smooth_passes=10, smooth_ends=e)
    D = np.abs(X_of(c) - a).max(axis=1)
    check(f"Ends {e}: {k} CV(s) still at each end, the next one moves", D[:k].max() == D[-k:].max() == 0 < min(D[k], D[-k - 1]))

line = curve("Line",
             [tuple(np.array([1.0, 2.0, 0.5]) * g) for g in smoothcv.greville(geom.clamped_uniform_knots(9, 3), 3, 9)])
a = X_of(line); select(line); bpy.ops.nproto.smooth_curve(smooth_strength=1.0, smooth_passes=20, smooth_ends="G0")
check("an evenly run line does not move", np.abs(X_of(line) - a).max() < 1e-5)

ring = [(3 * math.cos(t) + .3 * rng.uniform(-1, 1), 3 * math.sin(t) + .3 * rng.uniform(-1, 1), 0)
        for t in np.linspace(0, 2 * math.pi, 14, endpoint=False)]
c = curve("Ring", ring, cyclic=True); a = X_of(c); select(c)
bpy.ops.nproto.smooth_curve(smooth_strength=0.5, smooth_passes=2)
b = X_of(c); cyc = lambda X: rough(np.vstack([X, X[:2]]))
roll = curve("Ring2", ring[5:] + ring[:5], cyclic=True); select(roll)
bpy.ops.nproto.smooth_curve(smooth_strength=0.5, smooth_passes=2)
check("a cyclic curve is smoothed all round, wherever it starts", cyc(b) < 0.6 * cyc(a)
      and np.abs(np.roll(X_of(roll), 5, axis=0) - b).max() < 1e-5, f"{cyc(a):.2f} -> {cyc(b):.2f}")

# Bezier: smooth points stay smooth at unequal handles, corners stay corners
rows = []
for k in range(7):
    p = np.array([2.0 * k, rng.uniform(-.6, .6), 0.0]); t = np.array([1.0, rng.uniform(-.6, .6), 0]); t /= np.linalg.norm(t)
    l, r_ = (0.4, 0.9) if k % 2 else (0.7, 0.5)
    rows.append((p, p - l * t, p + r_ * t) if k != 3 else (p, p + np.array([-.5, .6, 0]), p + np.array([.5, .6, 0])))
for cyc_ in (False, True):
    c = bezier(f"Bez{cyc_}", rows, cyc_); select(c)
    bp = c.data.splines[0].bezier_points
    c3, len0 = np.array(bp[3].co), [(b.co - b.handle_left).length / (b.handle_right - b.co).length for b in bp]
    a = X_of(c)
    bpy.ops.nproto.smooth_curve(smooth_strength=0.6, smooth_passes=3); ctx.view_layer.update()
    bp = c.data.splines[0].bezier_points
    kink = [math.degrees((b.co - b.handle_left).angle(b.handle_right - b.co)) for b in bp]
    len1 = [(b.co - b.handle_left).length / (b.handle_right - b.co).length for b in bp]
    inner = [k for k in range(7) if k != 3 and (cyc_ or 0 < k < 6)]
    check(f"Bezier ({'cyclic' if cyc_ else 'open'}): points stay smooth, the corner stays a corner in place",
          max(kink[k] for k in inner) < 0.05 and max(abs(len0[k] / len1[k] - 1) for k in inner) < 1e-3
          and kink[3] > 5 and np.abs(np.array(bp[3].co) - c3).max() == 0 and np.abs(X_of(c) - a).max() > 0.01,
          f"kinks {np.round(kink, 3)}")

# a NURBS spline with full knots (Bezier switch): the same rule
P = []
for k in range(4):
    p = np.array([3.0 * k, rng.uniform(-1, 1), 0]); t = np.array([1.0, rng.uniform(-.5, .5), 0])
    P += ([p - t] if k else []) + [p] + ([p + 0.6 * t] if k < 3 else [])
c = curve("Full", P, bezier=True); a = X_of(c); select(c)
bpy.ops.nproto.smooth_curve(smooth_strength=0.8, smooth_ends="G0"); b = X_of(c)
bend = [math.degrees(math.acos(min(1, (b[j] - b[j - 1]) @ (b[j + 1] - b[j]) / np.linalg.norm(b[j] - b[j - 1])
                               / np.linalg.norm(b[j + 1] - b[j])))) for j in (3, 6)]
check("full knots of a NURBS spline stay smooth", np.abs(a - b).max() > 0.01 and max(bend) < 0.05, np.round(bend, 4))

poly = curve("Poly", wob, kind='POLY'); a = X_of(poly); select(poly)
bpy.ops.nproto.smooth_curve(smooth_strength=0.5)
check("a poly line is smoothed too", rough(X_of(poly)) < 0.7 * rough(a))

# closed but not cyclic: smooth across its ends
t = np.linspace(0, 2 * math.pi, 15); cl = [(3 * math.cos(x), 3 * math.sin(x) + .2 * rng.uniform(-1, 1), 0) for x in t]
cl[0] = cl[-1] = (3, 0, 0); cl[1] = (3, 1, 0); cl[-2] = (3, -1, 0)
c = curve("Closed", cl); select(c); bpy.ops.nproto.smooth_curve(smooth_strength=1.0, smooth_ends="G0")
b = X_of(c); check("a curve closed onto itself stays smooth where it closes", abs(b[1][0] - 3) < 1e-6 and abs(b[-2][0] - 3) < 1e-6)

# Edit Mode: only the picked CVs
c = curve("Pick", wob); a = X_of(c); select(c); bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.curve.select_all(action='DESELECT')
for k in (4, 5, 6):
    c.data.splines[0].points[k].select = True
bpy.ops.nproto.smooth_curve(smooth_strength=0.6)
D = np.abs(X_of(c) - a).max(axis=1); bpy.ops.object.mode_set(mode='OBJECT')
check("Edit Mode: only the picked CVs move", D[[4, 5, 6]].min() > 0 and np.delete(D, [4, 5, 6]).max() == 0)
check("Edit Mode: the edit is kept", np.abs(X_of(c) - a).max(axis=1)[5] > 0)

# --- surfaces
def surface(name, f, n=(10, 9), deg=(3, 3), w=None, ku=None, kv=None):
    nu, nv = n
    pts = [tuple(map(float, f(i, j))) for i in range(nu) for j in range(nv)]
    o = store.new_object(ctx, name, ext.surface_from_cvs(*deg, pts, ku or geom.clamped_uniform_knots(nu, deg[0]),
                                                         kv or geom.clamped_uniform_knots(nv, deg[1]), w))
    o[store.PROP_NATURAL] = 1
    return o
def cv(o):
    d = ext.surface_cvs(store.get_brep(o).faces()[0].surface())
    return np.array(d["points"], float).reshape(d["count_u"], d["count_v"], 3)
noise = rng.uniform(-.25, .25, (10, 9))
wavy = lambda i, j: (i, j, 0.5 * math.sin(i / 3) + noise[i, j])
R = lambda G: (np.mean([rough(G[:, j]) for j in range(1, G.shape[1] - 1)]),
               np.mean([rough(G[i]) for i in range(1, G.shape[0] - 1)]))
hist(False)
o = surface("S", wavy); a = cv(o); select(o)
r = bpy.ops.nproto.smooth_surface(smooth_strength=0.5); b = cv(o)
edge = np.abs(b - a).max(axis=2)
check("a wavy surface: calmer both ways, the edges exactly still", r == {'FINISHED'} and R(b)[0] < .6 * R(a)[0] and
      R(b)[1] < .6 * R(a)[1] and max(edge[0].max(), edge[-1].max(), edge[:, 0].max(), edge[:, -1].max()) < 1e-12
      and store.is_natural(o), f"{np.round(R(a), 2)} -> {np.round(R(b), 2)} dev {smoothcv.INFO[o.name]['deviation']:.3f}")
u = surface("SU", wavy); select(u); bpy.ops.nproto.smooth_surface(smooth_strength=0.5, smooth_v=False)
check("U only: the rows across stay rougher than along U", R(cv(u))[0] < .6 * R(a)[0] and R(cv(u))[1] > R(b)[1])
tr = surface("ST", lambda i, j: wavy(j, i), n=(9, 10)); select(tr); bpy.ops.nproto.smooth_surface(smooth_strength=0.5)
check("U and V are treated alike", np.abs(cv(tr).transpose(1, 0, 2) - b).max() < 1e-12)
f = surface("SF", wavy); select(f); bpy.ops.nproto.smooth_surface(smooth_strength=0.5, smooth_edges="FREE")
g = cv(f); check("Edges Free: the edges are smoothed, the corners stay", rough(g[0]) < rough(a[0])
                 and np.abs((g - a)[[0, 0, -1, -1], [0, -1, 0, -1]]).max() < 1e-12)
pl = surface("Plane", lambda i, j: (smoothcv.greville(geom.clamped_uniform_knots(10, 3), 3, 10)[i],
                                    smoothcv.greville(geom.clamped_uniform_knots(9, 3), 3, 9)[j], 0))
select(pl); a0 = store.get_brep(pl); r = bpy.ops.nproto.smooth_surface(smooth_strength=1.0)
check("an even plane: nothing moves", smoothcv.INFO[pl.name]["moved"] == 0)

# neighbours: G1 / G2 kept on the side that meets them
from blender_nurbs import isodetach
for e, k in (("G1", 1), ("G2", 2)):
    w = surface("W" + e, lambda i, j: (i, j, .5 * math.sin(i / 3) + .3 * noise[i % 10, j]), n=(14, 9))
    p, q = isodetach.apply(ctx, w, [0.4], [])
    X = cv(q); rr = continuity_report(q, p); select(q)
    side = min(("u0", "u1"), key=lambda s: np.abs(X[0 if s == "u0" else -1][:, 0] - cv(p)[:, :, 0].max()).max())
    kw = {"smooth_hold_" + s: ("FREE" if s != side else e) for s in smoothcv.SIDES}
    bpy.ops.nproto.smooth_surface(smooth_strength=0.8, smooth_per_side=True, **kw)
    rr = continuity_report(q, p)
    check(f"Each Side: {e} to the neighbour kept, the other edges free", rr["gap"] < 1e-6 and rr["angle"] < 0.01
          and (k < 2 or rr["curv_diff"] < 1e-3) and np.abs(cv(q) - X).max() > 0.01, {a_: round(float(v), 6) for a_, v in rr.items()})

# a closed tube with a pole-free seam, and a dome with a pole
kn = geom.clamped_uniform_knots(12, 3)
def tube(i, j):
    t = 2 * math.pi * smoothcv.greville(kn, 3, 12)[i]
    r_ = 2 + .3 * noise[i % 10, j]
    return (r_ * math.cos(t), r_ * math.sin(t), j)
P = np.array([[tube(i, j) for j in range(9)] for i in range(12)]); P[-1] = P[0]
P[-2] = 2 * P[0] - P[1]                                       # C1 across the seam
T = surface("Tube", lambda i, j: P[i, j], n=(12, 9)); select(T); a = cv(T)
bpy.ops.nproto.smooth_surface(smooth_strength=1.0, smooth_passes=3, smooth_edges="FREE"); b = cv(T)
k = [math.degrees(math.acos(min(1.0, (b[-1, j] - b[-2, j]) @ (b[1, j] - b[0, j]) / np.linalg.norm(b[-1, j] - b[-2, j])
                                / np.linalg.norm(b[1, j] - b[0, j])))) for j in range(9)]
check("a closed tube stays closed and smooth at its seam", np.abs(b[0] - b[-1]).max() < 1e-12 and max(k) < 1e-4
      and np.abs(b - a).max() > .05, f"seam kink {max(k):.1e}")
D = surface("Dome", lambda i, j: (0, 0, 2) if i == 0 else (i * math.cos(j * .3), i * math.sin(j * .3),
                                                           2 - (0 if i == 1 else .1 * i * i + noise[i, j])))
select(D); bpy.ops.nproto.smooth_surface(smooth_strength=1.0, smooth_passes=2); b = cv(D)
check("a pole keeps its tangent plane", np.abs(b[1][:, 2] - 2).max() < 1e-12 and np.abs(b[0] - (0, 0, 2)).max() == 0)

# seam inside (full knot, unequal spans) stays smooth; a crease stays in place
def two(crease):
    G = np.array([[(i + .3 * (i > 3), j, noise[i, j] * 2) for j in range(9)] for i in range(7)], float)
    if not crease:
        G[3] = G[2] + 0.4 * (G[4] - G[2])
    return G
for crease in (False, True):
    G = two(crease)
    s = surface(f"Two{crease}", lambda i, j: G[i, j], n=(7, 9), ku=[0] * 4 + [.4] * 3 + [1.] * 4); select(s)
    bpy.ops.nproto.smooth_surface(smooth_strength=0.7, smooth_v=crease is False); b = cv(s)
    off = np.linalg.norm(b[3] - (b[2] + .4 * (b[4] - b[2])), axis=1).max()
    check("a crease row stays in place" if crease else "a smooth seam inside stays smooth",
          np.abs(b[3] - G[3]).max() < 1e-12 if crease else off < 1e-12 and np.abs(b - G).max() > .01, f"{off:.1e}")

# trimmed: smoothed under its trim, same trim in UV, untrim still there
def trimmed(name):
    t_ = surface(name, wavy)
    c_ = curve(name + "c", [(4.5 + 2 * math.cos(x), 4 + 2 * math.sin(x), 3) for x in np.linspace(0, 2 * math.pi, 9)[:-1]], cyclic=True)
    select(t_)
    r_ = bpy.ops.nproto.trim(target=t_.name, cutters=json.dumps([[c_.name, "S0"]]), ref_point=(4.5, 4, 0), normal=(0, 0, 1),
                             view_dir=(0, 0, -1), action="KEEP")
    assert r_ == {'FINISHED'}
    select(t_); return t_
for on in (False, True):
    hist(on)
    t_ = trimmed(f"Trim{on}"); a = cv(t_); A0 = store.get_brep(t_).area(); assert not store.is_natural(t_)
    bpy.ops.nproto.smooth_surface(smooth_strength=0.5); b = cv(t_)
    br = store.get_brep(t_)
    whole = store.brep_from_text(t_[store.PROP_UNTRIM])
    wcv = np.array(ext.surface_cvs(whole.faces()[0].surface())["points"], float)
    check(f"trimmed (history {'on' if on else 'off'}): smoothed under its trim", np.abs(b - a).max() > .03
          and not store.is_natural(t_) and br.face_count() == 1 and abs(br.area() / A0 - 1) < .1,
          f"area {A0:.3f} -> {br.area():.3f}")
    if not on:
        check("   Untrim gives the smoothed whole surface", np.abs(wcv - b.reshape(-1, 3)).max() < 1e-9)

# --- history
hist(True)
h = surface("H", wavy); a = cv(h); select(h); bpy.ops.nproto.smooth_surface(smooth_strength=0.5, smooth_edges="G1")
k = len(history_ui._raw_stack(h)) - 1
check("a Smooth step", history_ui._raw_stack(h)[k]["op"] == "smooth_cvs" and store.is_natural(h),
      smoothcv.step_label(history_ui._raw_stack(h)[k]["params"]))
history_ui.sync_step(h, k); pg = h.nproto_step; b = cv(h)
check("   its settings are read back", abs(pg.smooth_strength - .5) < 1e-6 and pg.smooth_hold_v1 == "G1")
pg.smooth_passes = 6
check("   Passes edited: calmer", R(cv(h))[0] < R(b)[0] and not pg.error)
raw = history_ui._raw_stack(h); raw[k]["params"]["_off"] = True
h[features.PROP_STACK] = json.dumps(raw); features.rebuild(h, ctx, force=True)
check("   muted: the surface as it was", np.abs(cv(h) - a).max() < 1e-12)
small = surface("Small", lambda i, j: (i, j, 0), n=(4, 4)); select(small)
try:
    r = bpy.ops.nproto.smooth_surface(smooth_edges="G1")
except RuntimeError as exc:
    r = str(exc)
check("nothing free to move: refused with the reason, no step added", "no CV is free" in str(r)
      and not history_ui._raw_stack(small), str(r).strip()[:90])

# --- in the CV cage
e = surface("Cage", wavy); a = cv(e); select(e); bpy.ops.nproto.edit_cvs()
cage = ctx.active_object; bm = bmesh.from_edit_mesh(cage.data); bm.verts.ensure_lookup_table()
pick = [(4, 4), (4, 5), (5, 4)]
for i, j in pick:
    bm.verts[i * 9 + j].select = True
bmesh.update_edit_mesh(cage.data)
bpy.ops.nproto.smooth_surface(smooth_strength=0.6)
bpy.ops.nproto.cvs_done(); D = np.abs(cv(e) - a).max(axis=2)
mask = np.zeros_like(D, bool); mask[tuple(zip(*pick))] = True
check("Edit CVs: only the picked CVs are smoothed, and Done keeps it", D[mask].min() > 1e-4 and D[~mask].max() == 0)

class _L:
    alert = False
    def __getattr__(self, n): return lambda *a_, **k_: self
smoothcv.draw_info(_L(), ctx, [h.name]); check("readout draws", True)
print("ALL OK" if ok else "SOME FAILED")
