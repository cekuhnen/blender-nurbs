"""Loft's Rebuild (degrees / spans of the finished loft) and Rebuild Surface's
Edges: refits that hold G0 / G1 / G2 (heldfit.py):
    python3 tools/run_headless.py tests/test_loft_rebuild.py"""
import json, math, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, geom, heldfit, store, sweeps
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
ins = lambda *a: json.dumps([[o.name, r] for o, r in a])

def surface(name, f, n=(7, 6), deg=(3, 3)):
    """A spline surface with CVs f(x, y) over a grid, x, y in 0..1."""
    nu, nv = n
    pts = [tuple(map(float, f(i / (nu - 1), j / (nv - 1)))) for i in range(nu) for j in range(nv)]
    o = store.new_object(ctx, name, ext.surface_from_cvs(*deg, pts, geom.clamped_uniform_knots(nu, deg[0]),
                                                         geom.clamped_uniform_knots(nv, deg[1]), None))
    o[store.PROP_NATURAL] = 1
    return o

def curve(name, pts, cyclic=False, order=4, kind='NURBS'):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new(kind); sp.points.add(len(pts) - 1)
    for p, q in zip(sp.points, pts):
        p.co = (*q, 1.0)
    sp.use_cyclic_u = cyclic
    if kind == 'NURBS':
        sp.order_u = min(order, len(pts)); sp.use_endpoint_u = not cyclic
    o = bpy.data.objects.new(name, cu); ctx.collection.objects.link(o)
    ctx.view_layer.update()
    return o

def select(o):
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); ctx.view_layer.objects.active = o

def shape(o):
    d = ext.surface_cvs(store.get_surfaces(o)[0])
    return int(d["degree_u"]), int(d["degree_v"]), int(d["count_u"]), int(d["count_v"])

def holds(a, b, k):
    r = continuity_report(a, b)
    if r is None:
        return False, "no shared edge"
    good = r["gap"] < 1e-3 and (k < 1 or r["angle"] < 0.1) and (k < 2 or r["curv_diff"] < 0.05)
    return good, f"gap {r['gap']:.1e} angle {r['angle']:.3f} curv {100 * r.get('curv_diff', 0):.2f}%"

hist(True)
A = surface("A", lambda x, y: (-3 + 2 * x, 4 * y, 0.5 * math.sin(2.5 * y) + 0.3 * x * x))
B = surface("B", lambda x, y: (2 + 2 * x, 4 * y + 0.2 * x, 1.0 + 0.4 * math.cos(2.0 * y) - 0.3 * x))

# --- a G2 loft between two surface edges
def loft(**kw):
    r = bpy.ops.nproto.loft(inputs=ins((A, "U1"), (B, "U0")), **kw)
    assert r == {'FINISHED'}, r
    return ctx.active_object
L0 = loft(cont_a="G2", cont_b="G2")
base = shape(L0)
print("as built", base, holds(L0, A, 2), holds(L0, B, 2))
last = lambda o: features.LOFT_REBUILD[features.rebuild_key(*[features.history(o)[k] for k in ("inputs", "params")])]
# spans along the sides that hold the edges' own (3 cubic spans), or enough of them
for du, dv, su, sv in ((5, 3, 1, 3), (3, 3, 3, 3), (4, 5, 2, 12), (7, 3, 1, 6)):
    L = loft(cont_a="G2", cont_b="G2", rebuild=True, rb_degree_u=du, rb_degree_v=dv, rb_spans_u=su, rb_spans_v=sv)
    ga, gb = holds(L, A, 2), holds(L, B, 2)
    check(f"G2 loft rebuilt to degree {du} x {dv}, spans {su} x {sv}: that layout, G2 to both",
          shape(L) == (du, dv, du + su, dv + sv) and ga[0] and gb[0], f"{shape(L)} {ga[1]} | {gb[1]}")
L = loft(cont_a="G2", cont_b="G2", rebuild=True, rb_degree_u=5, rb_degree_v=5, rb_spans_u=1, rb_spans_v=2)
check("too few spans for the edges' shape: the panel says the edges are off", not holds(L, A, 2)[0]
      and not last(L)["edges_ok"] and "Edges off" in heldfit.edge_text(last(L)), heldfit.edge_text(last(L)))
L = loft(cont_a="G2", cont_b="G2", rebuild=True, rb_degree_u=3, rb_degree_v=3, rb_spans_u=1, rb_spans_v=3)
info = features.LOFT_REBUILD[features.rebuild_key(*[features.history(L)[k] for k in ("inputs", "params")])]
check("one cubic span can't hold G2 at both ends: spans raised to 3, with a note", shape(L)[2] == 6
      and any("Spans U raised to 3" in n for n in info["notes"]) and holds(L, A, 2)[0] and holds(L, B, 2)[0], info["notes"])
L = loft(cont_a="G2", cont_b="G1", rebuild=True, rb_degree_u=5, rb_degree_v=4)
info = features.LOFT_REBUILD[features.rebuild_key(*[features.history(L)[k] for k in ("inputs", "params")])]
check("spans 0: the fewest within the tolerance, G2 to A and G1 to B", info["deviation"] <= info["tolerance"] * 1.001
      and info["edges_ok"] and holds(L, A, 2)[0] and holds(L, B, 1)[0] and shape(L)[:2] == (5, 4),
      f"{shape(L)} dev {info['deviation']:.1e} tol {info['tolerance']:.1e}")
L = loft(cont_a="G3", cont_b="G0", rebuild=True, rb_degree_u=5, rb_degree_v=3, rb_spans_u=1, rb_spans_v=6)
check("a G3 side is held at G2, with a note", any("G2 at most" in n for n in features.LOFT_NOTES) and holds(L, A, 2)[0])

# --- the panels say what came out (drawn on a stand-in layout)
class Lay:
    """Records labels; every other layout call gives itself back."""
    def __init__(self): self.txt = []
    def label(self, text="", **k): self.txt.append(text)
    def __getattr__(self, n): return lambda *a, **k: self
from types import SimpleNamespace
from blender_nurbs import ops
L = loft(cont_a="G2", cont_b="G2", rebuild=True, rb_degree_u=5, rb_degree_v=3, rb_spans_u=1, rb_spans_v=3)
kw = {k: v for k, v in features.history(L)["params"].items()}
op = SimpleNamespace(layout=Lay(), inputs=ins((A, "U1"), (B, "U0")), _params=lambda: kw, **features.REBUILD_KEYS | {
    k: kw[k] for k in features.REBUILD_KEYS})
ops.NPROTO_OT_loft._draw_rebuild(op, ctx)
check("F9 panel: the rebuilt layout and its deviation", any("6 x 6 CVs · degree 5 x 3 · spans 1 x 3" in x for x in op.layout.txt)
      and any("Max deviation" in x for x in op.layout.txt), op.layout.txt)

# --- history: edited in the Feature panel, followed by an input edit, switched off
L = loft(cont_a="G2", cont_b="G2")
from blender_nurbs import feature_ui
select(L); feature_ui.sync_from_history(L) if hasattr(feature_ui, "sync_from_history") else feature_ui.sync(L)
pg = L.nproto_feature
pg.rebuild = True; pg.rb_degree_u = 5; pg.rb_degree_v = 3; pg.rb_spans_u = 1; pg.rb_spans_v = 3
check("Feature panel: Rebuild on with 5 x 3, spans 1 x 3", shape(L) == (5, 3, 6, 6) and holds(L, A, 2)[0], shape(L))
pg.rebuild = False
check("switched off: the loft as it was built", shape(L) == base, shape(L))

# --- through curves
secs = [curve(f"S{k}", [(x, 2.0 * k + 0.2 * math.sin(x + k), 0.6 * math.sin(1.3 * x + 0.7 * k)) for x in np.linspace(0, 5, 7)])
        for k in range(5)]
r = bpy.ops.nproto.loft(inputs=ins(*[(s, "S0") for s in secs]), rebuild=True, rb_degree_u=5, rb_degree_v=4, rb_spans_u=1, rb_spans_v=3)
L = ctx.active_object
info = features.LOFT_REBUILD[features.rebuild_key(*[features.history(L)[k] for k in ("inputs", "params")])]
s = store.get_surfaces(L)[0]
C0 = geom.sample_curve(features.input_curve(secs[0], "S0"), 9)
E = [np.array(s.evaluate(s.u_domain()[0], s.v_domain()[0] + (s.v_domain()[1] - s.v_domain()[0]) * t)) for t in np.linspace(0, 1, 400)]
gap = max(min(np.linalg.norm(np.array(E) - np.array(q, float), axis=1)) for q in C0)
check("5 curves rebuilt to degree 5 x 4, spans 1 x 3: deviation reported, end curve kept",
      r == {'FINISHED'} and shape(L) == (5, 4, 6, 7) and 0 < info["deviation"] < 0.05 and gap < 0.02,
      f"{shape(L)} dev {info['deviation']:.4f} end curve {gap:.4f}")

# a closed ring: smooth across its seam
ring = [curve(f"R{k}", [((3 + 0.5 * math.cos(b)) * math.cos(a), (3 + 0.5 * math.cos(b)) * math.sin(a), 0.5 * math.sin(b))
                        for b in np.linspace(0, 2 * math.pi, 8, endpoint=False)], cyclic=True)
        for k, a in enumerate(np.linspace(0, 2 * math.pi, 6, endpoint=False))]
r = bpy.ops.nproto.loft(inputs=ins(*[(s_, "S0") for s_ in ring]), closed=True, rebuild=True, rb_degree_u=3, rb_degree_v=3,
                        rb_spans_u=10, rb_spans_v=10)
L = ctx.active_object
net = heldfit.source_net(store.get_surfaces(L)[0])
from blender_nurbs import merge
lv = heldfit._seam_levels(lambda a, b, du=0, dv=0: merge.eval_d(net, np.asarray(a, float), np.asarray(b, float), du, dv), 7.0)
check("a closed loft keeps both seams C2", r == {'FINISHED'} and lv == [2, 2], f"{shape(L)} seam levels {lv}")

# sections with corners: the folds stay edges, a solid stays closed
box = [curve(f"Q{k}", [(x * w, y * w, 2.0 * k) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], cyclic=True, kind='POLY')
       for k, w in enumerate((1.0, 1.4, 0.8))]
faces = []
for kw in ({}, dict(rebuild=True, rb_degree_u=4, rb_degree_v=3, rb_spans_u=1)):
    bpy.ops.nproto.loft(inputs=ins(*[(s_, "S0") for s_ in box]), body="NEW", **kw)
    b = store.get_brep(ctx.active_object)
    faces.append((b.face_count(), sum(1 for e in b.edges() if len(e.faces()) != 2), round(b.volume(), 4)))
check("rectangles rebuilt: the same faces, still a closed solid of about the same volume",
      faces[0][0] == faces[1][0] == 6 and faces[1][1] == 0 and abs(faces[1][2] / faces[0][2] - 1) < 0.02, faces)

# --- rails
P0 = curve("P0", [(0, y, 0.4 * math.sin(y)) for y in np.linspace(0, 4, 6)])
P1 = curve("P1", [(5, y, 0.4 * math.sin(y) + 0.5) for y in np.linspace(0, 4, 6)])
R0 = curve("R0", [(x, 0, 0.1 * x + 0.3 * math.sin(math.pi * x / 5)) for x in np.linspace(0, 5, 6)])
z4 = 0.4 * math.sin(4)
R1 = curve("R1", [(x, 4, z4 + 0.1 * x + 0.3 * math.sin(math.pi * x / 5)) for x in np.linspace(0, 5, 6)])
r = bpy.ops.nproto.loft(inputs=ins((P0, "S0"), (P1, "S0"), (R0, "S0"), (R1, "S0")), sides="[1, 1, 1, 1]", rails=2,
                        rebuild=True, rb_degree_u=5, rb_degree_v=3, rb_spans_u=2, rb_spans_v=3)
L = ctx.active_object
info = features.LOFT_REBUILD[features.rebuild_key(*[features.history(L)[k] for k in ("inputs", "params")])]
check("a loft with two rails rebuilds too", r == {'FINISHED'} and sorted(shape(L)[:2]) == [3, 5]
      and info["deviation"] < 0.01, f"{shape(L)} dev {info['deviation']:.1e}")

# --- Rebuild Surface with Edges
hist(False)
def mid():
    """The middle surface of a G2 pair: the part of one wavy surface next to its own neighbour."""
    from blender_nurbs import isodetach
    w = surface("Whole", lambda x, y: (8 * x, 4 * y, 0.6 * math.sin(5 * x) * math.cos(2 * y)), n=(12, 7))
    a, b = isodetach.apply(ctx, w, [0.4], [])
    return a, b
for edges, k in (("FREE", -1), ("G0", 0), ("G1", 1), ("G2", 2)):
    a, b = mid(); select(a)
    r = bpy.ops.nproto.rebuild_surface(degree_u=5, degree_v=3, spans_u=3, spans_v=4, smoothing=0.3, rebuild_edges=edges)
    g = [holds(a, b, j) for j in (0, 1, 2)]
    print(f"   edges {edges}:", g[2][1], "deviation", f"{sweeps.REBUILD_INFO[a.name]['deviation']:.2e}")
    check(f"Rebuild Surface, Edges {edges}: " + ("as before" if k < 0 else f"still {edges} to its neighbour"),
          r == {'FINISHED'} and shape(a) == (5, 3, 8, 7) and (k < 0 or g[k][0]))
    for o in (a, b):
        bpy.data.objects.remove(o)
hist(True)
a = surface("H", lambda x, y: (4 * x, 4 * y, 0.5 * math.sin(4 * x) * math.cos(2 * y))); select(a)
bpy.ops.nproto.rebuild_surface(degree_u=5, degree_v=5, spans_u=2, spans_v=2, rebuild_edges="G1")
st = features.stack(a)
check("the history step keeps what each edge holds", st[-1]["params"].get("rebuild_cont_v1") == "G1"
      and "edges G1" in __import__("blender_nurbs.steps", fromlist=["LABEL"]).LABEL["rebuild_surface"](st[-1]["params"]))
bpy.ops.nproto.rebuild_surface(degree_u=3, degree_v=3, spans_u=3, spans_v=3)
check("an ordinary Rebuild step carries no edge settings", "rebuild_cont_u0" not in features.stack(a)[-1]["params"])

# smoothing with held edges: calmer inner CVs, the edges the same
bump = lambda x, y: (6 * x, 4 * y, 1.2 * math.exp(-30 * ((x - 0.4) ** 2 + (y - 0.5) ** 2)))
src = store.get_surfaces(surface("Bump", bump, n=(12, 10)))[0]
outs = [heldfit.rebuild(src, 5, 5, 1, 1, "G0", s_) for s_ in (0.0, 1.0)]
Z = [np.array(ext.surface_cvs(o_)["points"], float)[:, 2].reshape(6, 6) for o_, _ in outs]
check("smoothing calms the inner CVs and leaves held edges alone", np.ptp(Z[1]) < 0.8 * np.ptp(Z[0])
      and max(np.abs(Z[1][0] - Z[0][0]).max(), np.abs(Z[1][:, -1] - Z[0][:, -1]).max()) < 1e-12,
      f"{np.ptp(Z[0]):.2f} -> {np.ptp(Z[1]):.2f}")

print("ALL OK" if ok else "SOME FAILED")
