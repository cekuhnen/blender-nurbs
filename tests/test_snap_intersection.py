"""Intersection snap for the sketch tools: where two curves / surface edges (or
the lines drawn so far) truly cross, exact on both:
    blender -b --factory-startup --python tests/test_snap_intersection.py"""
import math, os, sys, time
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import curvejoin, primitives, snapping as sn, store

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

def view(kind="top", s=2.0, W=1000):
    """Orthographic view, 1 unit = W/(2s) px; top looks down -Z, side along -X."""
    VM = np.eye(4)
    if kind == "side":
        VM[:3, :3] = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
    VM[2, 3] = -10.0
    PM = np.diag([1 / s, 1 / s, -0.01, 1.0]) @ VM
    return sn.View(PM, VM, W, W)
top = view()
def px(P, v=top):
    return v.project(np.asarray(P, float))[0][0]

def curve(name, specs, loc=(0, 0, 0)):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    o = bpy.data.objects.new(name, cu); ctx.scene.collection.objects.link(o)
    for sp in specs:
        primitives._add_spline(cu, sp)
    o.location = loc
    return o

S = primitives.spec

def gap(obj, P):
    """Distance from P to the exact curve of obj (its spline's spans in world space).
    Blender keeps curve points in single precision, so a crossing worked out from
    the float64 inputs is ~1e-8 off the stored curves: check on the curves themselves."""
    sp = curvejoin.transform_spans(curvejoin.spline_spans(obj.data.splines[0]), np.array(obj.matrix_world))
    g = np.linspace(0, len(sp), 64 * len(sp) + 1)
    Q = np.array([sn._span_point(sp, x) for x in g])
    i = int(np.argmin(np.linalg.norm(Q - P, axis=1)))
    return float(np.linalg.norm(sn.closest_on_spans(sp, np.asarray(P, float), g[i], 2.0 / 64, rounds=30) - P))
EXACT = 1e-10
# a line and an exact circle in the XY plane: two crossings
A0, A1 = np.array([-1.0, -0.3, 0.0]), np.array([1.0, 0.5, 0.0])
LN = curve("Line", [S([A0, A1], order=2)])
R = 0.6
CI = curve("Circle", [primitives.exact_circle_spec(R)])
# the exact crossings: |A0 + t (A1 - A0)| = R
d = A1 - A0
qa, qb, qc = d @ d, 2 * A0 @ d, A0 @ A0 - R * R
ts = [(-qb + sg * math.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa) for sg in (-1, 1)]
X_true = [A0 + t * d for t in ts]
ctx.view_layer.update()
T = sn.collect([LN, CI])

for k, X in enumerate(X_true):
    t0 = time.perf_counter()
    h = T.pick_info(top, px(X) + (4.0, -3.0))
    dt = (time.perf_counter() - t0) * 1000
    err = np.linalg.norm(h["P"] - X) if h else None
    gl, gc = (gap(LN, h["P"]), gap(CI, h["P"])) if h else (None, None)
    check(f"line x circle crossing {k}: an Intersection snap, on both curves", h is not None and h["kind"] == "int"
          and err < 1e-6 and gl < EXACT and gc < EXACT, f"{h and h['kind']} err {err} on {gl} {gc} {dt:.1f} ms")
    t0 = time.perf_counter()
    h2 = T.pick_info(top, px(X) + (3.0, -2.0))
    dt2 = (time.perf_counter() - t0) * 1000
    check(f"... found again from the cache ({dt:.1f} ms first, {dt2:.1f} ms then)",
          h2 is not None and h2["kind"] == "int" and np.linalg.norm(h2["P"] - h["P"]) < 1e-12 and dt2 < 50)
    check(f"... its reference is one of the two curves, and both pass through it",
          h["src"] is not None and h["src"][0] in ("Line", "Circle")
          and {s3[0] for s3, _, _ in T.through(h["P"])} == {"Line", "Circle"},
          f"{h['src']} {[s3 for s3, _, _ in T.through(h['P'])]}")
LBL = sn.LABELS.get("int")
check("labelled Intersection", LBL == "Intersection")

# away from the crossings: on the curve, no intersection
h = T.pick_info(top, px(A0 + 0.1 * d) + (0, 3))
check("on the line away from the circle: On Curve", h is not None and h["kind"] == "curve", h and h["kind"])
# a closed curve's seam is not a crossing of itself
seam = np.array([0.0, -R, 0.0])
h = T.pick_info(top, px(seam) + (2, 2))
check("the circle's seam is no intersection", h is not None and h["kind"] != "int", h and h["kind"])

# curves that only seem to cross in the view (one is higher) give no intersection
HI = curve("High", [S([(-1, 0.4, 0.3), (1, -0.4, 0.3)], order=2)])
LO = curve("Low", [S([(-1, -0.4, 0.0), (1, 0.4, 0.0)], order=2)], loc=(3, 0, 0))
HI.location = (3, 0, 0)
ctx.view_layer.update()
T2 = sn.collect([HI, LO])
h = T2.pick_info(top, px((3, 0, 0.15)))
check("apparent crossing (0.3 apart in depth): not an intersection", h is None or h["kind"] != "int",
      h and (h["kind"], h["P"]))

# a free cubic curve crossing itself (a loop) and crossing a straight line in 3D, out of any plane
LOOP = curve("Loop", [S([(0, 0, 0), (2, 1, 0.2), (2, -1, 0.4), (0, 1, 0.6), (-0.5, 0, 0.8)], order=4)],
             loc=(0, 3, 0))
ctx.view_layer.update()
spans = curvejoin.transform_spans(curvejoin.spline_spans(LOOP.data.splines[0]), np.array(LOOP.matrix_world))
g = np.linspace(0, len(spans), 4001)
Q = np.array([sn._span_point(spans, x) for x in g])
# a point on the curve, and a line through it (in 3D, not along the curve)
P3 = sn._span_point(spans, 0.37 * len(spans))
dl = np.array([0.3, -0.8, 0.5])
L3 = curve("Through", [S([P3 - dl, P3 + dl], order=2)])
ctx.view_layer.update()
T3 = sn.collect([LOOP, L3])
side = view("side", s=3.0)
h = T3.pick_info(top, px(P3) + (2, 3))
# (the line's single-precision ends leave it ~1e-8 beside the curve: a crossing within CROSS_TOL)
check("3D crossing of a free curve and a line (out of plane): on both", h is not None and h["kind"] == "int"
      and np.linalg.norm(h["P"] - P3) < 1e-6 and gap(LOOP, h["P"]) + gap(L3, h["P"]) < 1e-7,
      h and (h["kind"], np.linalg.norm(h["P"] - P3), gap(LOOP, h["P"]), gap(L3, h["P"])))
# the loop's own crossing, in the top view: the curve in XY crosses itself, but z differs there -> none;
# flatten a copy: a planar loop crosses itself truly
FL = curve("Flat", [S([(0, 0, 0), (2, 1, 0), (2, -1, 0), (0, 1, 0), (-0.5, 0, 0)], order=4)], loc=(0, -3, 0))
ctx.view_layer.update()
sp2 = curvejoin.transform_spans(curvejoin.spline_spans(FL.data.splines[0]), np.array(FL.matrix_world))
G = np.array([sn._span_point(sp2, x) for x in np.linspace(0, len(sp2), 2001)])
# find the self crossing on the dense polyline (2D)
best = None
for i in range(len(G) - 1):
    for j in range(i + 3, len(G) - 1):
        a, b, c, e = G[i, :2], G[i + 1, :2], G[j, :2], G[j + 1, :2]
        M = np.array([b - a, c - e]).T
        if abs(np.linalg.det(M)) < 1e-14:
            continue
        st = np.linalg.solve(M, c - a)
        if 0 <= st[0] <= 1 and 0 <= st[1] <= 1:
            best = a + st[0] * (b - a)
            break
    if best is not None:
        break
T4 = sn.collect([FL])
Xs = np.array([best[0], best[1], 0.0]) if best is not None else None
h = T4.pick_info(top, px(Xs) + (3, 3)) if Xs is not None else None
on = lambda P: gap(FL, P)
check("a planar curve crossing itself: an intersection, on the curve", h is not None and h["kind"] == "int"
      and np.linalg.norm(h["P"] - Xs) < 1e-5 and on(h["P"]) < EXACT,
      h and (h["kind"], np.linalg.norm(h["P"] - Xs), on(h["P"])))

# a T-junction: a curve ending on the middle of another -- End wins over Intersection
TJ = curve("Stem", [S([(0, 0, 0), (0, 0.8, 0)], order=2)], loc=(-3, 0, 0))
BAR = curve("Bar", [S([(-0.5, 0, 0), (0.5, 0, 0)], order=2)], loc=(-3, 0, 0))
ctx.view_layer.update()
T5 = sn.collect([TJ, BAR])
h = T5.pick_info(top, px((-3, 0, 0)) + (2, 2))
check("T-junction: the stem's End wins", h is not None and h["kind"] == "end", h and h["kind"])

# a NURBS surface's edge crossed by a curve lying in its plane
bpy.ops.nproto.add_primitive(kind="PLANE", width=2, depth=2)
PL = ctx.active_object
PL.location = (0, 0, -2)
CR = curve("Across", [S([(0.4, -1.5, -2), (1.6, 0.2, -2)], order=2)])
ctx.view_layer.update()
T6 = sn.collect([PL, CR])
# the plane's +x edge at x = 1: the curve crosses it where x = 1
t = (1.0 - 0.4) / 1.2
Xe = np.array([1.0, -1.5 + t * 1.7, -2.0])
h = T6.pick_info(top, px(Xe) + (3, -3))
check("a curve crossing a surface edge: an Intersection on the edge and the curve", h is not None
      and h["kind"] == "int" and np.linalg.norm(h["P"] - Xe) < 1e-6 and gap(CR, h["P"]) < EXACT
      and abs(h["P"][0] - 1.0) < 1e-9 and abs(h["P"][2] + 2.0) < 1e-9,
      h and (h["kind"], h["P"], np.linalg.norm(h["P"] - Xe), gap(CR, h["P"])))

# the lines drawn so far cross a curve, and each other
D0, D1 = np.array([-0.2, -1.0, 0.0]), np.array([0.2, 1.0, 0.0])
segs = [(D0, D1), (np.array([-1.0, 0.8, 0.0]), np.array([1.0, 0.9, 0.0]))]
M2 = np.array([d[:2], -(D1 - D0)[:2]]).T
st = np.linalg.solve(M2, (D0 - A0)[:2])
Xd = A0 + st[0] * d
h = T.pick_info(top, px(Xd) + (3, 2), segments=segs)
seg_gap = lambda P, a, b: float(np.linalg.norm(a + np.clip((P - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1) * (b - a) - P))
check("a drawn line crossing a curve: an Intersection on both", h is not None and h["kind"] == "int"
      and np.linalg.norm(h["P"] - Xd) < 1e-6 and gap(LN, h["P"]) < EXACT and seg_gap(h["P"], D0, D1) < EXACT,
      h and (h["kind"], np.linalg.norm(h["P"] - Xd), gap(LN, h["P"]), seg_gap(h["P"], D0, D1)))
M3 = np.array([(D1 - D0)[:2], -(segs[1][1] - segs[1][0])[:2]]).T
st = np.linalg.solve(M3, (segs[1][0] - D0)[:2])
Xdd = D0 + st[0] * (D1 - D0)
h = T.pick_info(top, px(Xdd) + (2, -3), segments=segs)
check("two drawn lines crossing: an Intersection", h is not None and h["kind"] == "int"
      and np.linalg.norm(h["P"] - Xdd) < 1e-9, h and (h["kind"], np.linalg.norm(h["P"] - Xdd)))
# a drawn arc (its chords, one refine for all) has no crossings at its chord joints
C0, rr = np.array([0.0, 2.0, 0.0]), 0.5
onto = lambda Q: C0 + rr * (Q - C0) / np.linalg.norm(Q - C0)
pts = [C0 + rr * np.array([math.cos(a), math.sin(a), 0.0]) for a in np.linspace(0, math.pi, 33)]
arc = [(pts[k], pts[k + 1], False, onto) for k in range(32)]
Tn = sn.collect([])
hits = [Tn.pick_info(top, px(pts[k]) + (1, 1), segments=arc) for k in range(3, 30, 4)]
check("a drawn arc's chord joints are no intersections", all(h is not None and h["kind"] != "int" for h in hits),
      str([h and h["kind"] for h in hits]))
# points only (a lock): crossings still snap, they are points
h = T.pick_info(top, px(X_true[0]) + (3, 3), edges=False)
check("with edges off (a lock in charge) crossings still snap", h is not None and h["kind"] == "int",
      h and h["kind"])

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
