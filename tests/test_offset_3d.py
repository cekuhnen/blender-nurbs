"""Offset Curve on non-planar curves:  python3 tools/run_headless.py tests/test_offset_3d.py"""
import json, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import curvejoin, curveoffset, features, geom

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

def curve(name, pts, order):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new('NURBS'); sp.points.add(len(pts) - 1)
    for q, c in zip(sp.points, pts): q.co = (*c, 1.0)
    sp.order_u = order; sp.use_endpoint_u = True
    o = bpy.data.objects.new(name, cu); bpy.context.collection.objects.link(o)
    return o

def pts(o, per=60):
    return np.vstack([curvejoin.eval_span(s, np.linspace(0, 1, per)) for sp in o.data.splines
                      for s in curvejoin.transform_spans(curvejoin.spline_spans(sp), geom.world_matrix(o))])

def offset(objs, **kw):
    try:
        r = bpy.ops.nproto.offset_curve(names=json.dumps([o.name for o in objs]), **kw)
    except RuntimeError as exc:
        print("   refused:", str(exc).strip()); r = {'CANCELLED'}
    return (bpy.context.active_object if r == {'FINISHED'} else None), dict(curveoffset.LAST_INFO)

def plan(P, objs):
    """Distance to the input seen from above."""
    I = np.vstack([pts(o, 400) for o in objs])[:, :2]
    return np.array([np.linalg.norm(I - p, axis=1).min() for p in P[:, :2]])

def slope(P):
    D = np.diff(P, axis=0); D = D[np.linalg.norm(D, axis=1) > 1e-7]
    return float((np.abs(D[:, 2]) / np.maximum(np.hypot(D[:, 0], D[:, 1]), 1e-12)).max())

Z = curve("Zig", [(0, 0, 0), (2, 0, .5), (2, 2, 0), (4, 2, .8), (4, 4, .2)], 2)
for d in (.3, -.3):
    o, i = offset([Z], distance=d, oc_corner="ROUND")
    e = np.abs(plan(pts(o), [Z]) - .3).max()
    check(f"3D polyline, {d}: no leg dropped, the distance holds all along", i["dropped"] == 0 and e < 1e-3, f"{e:.1e} {i}")

A = curve("A", [(0, 0, 0), (.7, .2, .5), (1.4, -.2, .3), (2, 0, .6)], 4)
B = curve("B", [(2, 0, .6), (2.3, .7, .9), (1.8, 1.3, .2), (2, 2, .4)], 4)
o, i = offset([A, B], distance=.3)
P = pts(o); e = np.abs(plan(P, [A, B]) - .3).max(); m = max(slope(pts(A, 400)), slope(pts(B, 400)))
check("3D curves, inside corner: trimmed where they cross seen from above", i["unresolved"] == 0 and e < 2e-3, f"{e:.1e}")
check("3D curves, inside corner: no step in height", slope(P) < 1.5 * m, f"{slope(P):.2f}, input {m:.2f}")
o, i = offset([A, B], distance=-.3)
check("3D curves, outside corner: extended, not cut short", plan(pts(o), [A, B]).min() > .3 - 2e-3)

V = [curve("V0", [(0, 0, 0), (1, 0, 0), (1.5, 0, .2), (1.5, 0, 1)], 4)]
o, i = offset(V, distance=.3, oc_plane="WORKPLANE")
check("a curve that ends along the normal offsets", o is not None and np.abs(plan(pts(o), V) - .3).max() < 2e-3)
U = curve("Up", [(0, 0, 0), (0, 0, 1)], 2)
o, i = offset([U], distance=.3)
check("a line along the normal is refused", o is None)

F = curve("Flat", [(0, 0, 0), (2, 0, 0)], 2)
o, i = offset([F], distance=.3)
check("Curve Plane stays on world Z without a work plane", np.allclose(pts(o)[:, 1:], [.3, 0], atol=1e-6))
o, i = offset([F], distance=.3, oc_plane="VIEW", view_n=(0, -1, 0))
p = json.loads(json.dumps(pts(o)[:, 1:].tolist()))
check("View Plane offsets square to the view", np.allclose(p, [0, .3], atol=1e-6), str(p[0]))
features.rebuild(o, bpy.context)
check("View Plane is kept in the history", np.allclose(pts(o)[:, 1:], [0, .3], atol=1e-6))

pcs = [curvejoin.input_spans(Z, "S0")]
L = curveoffset.preview_polylines(pcs, {"distance": .3, "oc_corner": "ROUND"}, 1e-3)
check("the preview shows the same", len(L) == 1 and np.abs(plan(L[0], [Z]) - .3).max() < 1e-3)

print("ALL OK" if ok else "FAILED")
if not ok:
    raise SystemExit(1)
