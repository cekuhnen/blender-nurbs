"""Curves up to degree 7 (Blender 5.2+ splines hold order 8; before, order 6).
    blender -b --factory-startup --python tests/test_curve_degree7.py
Degree 6/7 curves are set, joined exactly, rebuilt, drawn by CV Curve and fed
into Loft (which keeps their degree) and Square (fitted on Auto, exact at 7)."""
import json, math, os, sys

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import curvejoin, drawtools, geom, store
from blender_nurbs.kernel import load as _kl
ext = _kl().blender_ext

ok = True


def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, "" if cond else extra)
    ok &= bool(cond)


ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)


def nurbs(name, pts, order):
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    sp = cu.splines.new('NURBS')
    sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts):
        p.co = (*c, 1.0)
    sp.order_u, sp.use_endpoint_u = order, True
    o = bpy.data.objects.new(name, cu)
    ctx.collection.objects.link(o)
    return o


def bernstein(P, t):
    P = np.asarray(P, float)
    n = len(P) - 1
    return sum(math.comb(n, i) * t ** i * (1 - t) ** (n - i) * P[i] for i in range(n + 1))


hard = bpy.types.Spline.bl_rna.properties["order_u"].hard_max
check("MAX_DEGREE follows Blender's order limit (7 when order 8 is allowed)",
      curvejoin.MAX_DEGREE == (7 if hard >= 8 else 5), f"hard_max {hard} MAX_DEGREE {curvejoin.MAX_DEGREE}")
if curvejoin.MAX_DEGREE < 7:
    print("Blender's splines stop below order 8: nothing more to test")
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)

# --- UI: every degree list reaches 7 --------------------------------------
from blender_nurbs import curvetools, feature_ui
check("degree menus and keys reach 7",
      [d for d, *_ in drawtools.DEGREE_ITEMS][-1] == "7" and [d for d, *_ in curvetools.DEGREE_ITEMS][-1] == "7"
      and [d for d, *_ in feature_ui.DEGREE_ITEMS][-1] == "7" and [d for d, *_ in feature_ui.SMOOTH_DEGREE_ITEMS][-1] == "7"
      and drawtools.DEGREE_KEYS[-2:] == ["SIX", "SEVEN"] and drawtools.DEGREE_PAD.get("NUMPAD_7") == 7)

# --- a degree-7 curve goes into the kernel exactly ------------------------
P7 = [(i, 2.0 * math.sin(1.3 * i), 0.3 * i * (7 - i) / 7) for i in range(8)]
c7 = nurbs("C7", P7, 8)
kc = geom.spline_to_kernel_curve(c7.data.splines[0], c7.matrix_world)
cv = ext.curve_cvs(kc) if hasattr(ext, "curve_cvs") else None
check("degree-7 spline stays degree 7 in the kernel", cv is None or cv["degree"] == 7, f"{cv and cv['degree']}")

# --- Curve Degree (same CVs): 7 and 6 -------------------------------------
c8 = nurbs("C8", P7, 4)
ctx.view_layer.objects.active = c8
r = bpy.ops.nproto.curve_degree(degree=7, spline=0)
check("Curve Degree 7 on 8 CVs", r == {'FINISHED'} and c8.data.splines[0].order_u == 8, f"{r}")
r = bpy.ops.nproto.curve_degree(degree=6, spline=0)
check("Curve Degree 6", r == {'FINISHED'} and c8.data.splines[0].order_u == 7)

# --- Join Exact: two degree-7 pieces stay degree 7 (was 'use Rebuild') ---
spans = curvejoin.spline_spans(c7.data.splines[0])
S = np.asarray(P7, float)
half = [np.c_[S, np.ones(8)]]
# split the single span at t = 0.4 (de Casteljau) into two degree-7 spans
def split(A, t):
    L, R, A = [A[0]], [A[-1]], A.copy()
    for _ in range(len(A) - 1):
        A = (1 - t) * A[:-1] + t * A[1:]
        L.append(A[0]); R.append(A[-1])
    return np.array(L), np.array(R[::-1])
a, b = split(half[0], 0.4)
sp = curvejoin.spans_to_spec([a, b])
check("Join Exact of two degree-7 spans: one degree-7 spline", sp["order"] == 8, f"order {sp['order']}")

# --- Rebuild to degree 7 ---------------------------------------------------
rs = curvejoin.rebuild_spec(spans, 7, 0, False)[0]
check("Rebuild degree 7", rs["order"] == 8, f"order {rs['order']}")
rs6 = curvejoin.rebuild_spec(spans, 6, 12, False)[0]
check("Rebuild degree 6, 12 CVs", rs6["order"] == 7 and len(rs6["points"]) == 12,
      f"order {rs6['order']} cvs {len(rs6['points'])}")

# --- CV Curve: degree 7 from 8 clicks, clamped with fewer, G3 ends --------
clicks = [(i, (-1) ** i * 0.5, 0.0) for i in range(8)]
s8 = drawtools.build_spec(clicks, "CV", 7, False)
s4 = drawtools.build_spec(clicks[:4], "CV", 7, False)
st = drawtools.build_spec(clicks, "THROUGH", 7, False)
check("CV Curve degree 7: 8 clicks order 8, 4 clicks clamp to 3, Through Points 7",
      s8["order"] == 8 and s4["order"] == 4 and st["order"] == 8,
      f"{s8['order']} {s4['order']} {st['order']}")

# --- Loft between two degree-7 curves: the surface is degree 7 across them
la = nurbs("LA", [(x, y, 0.0) for x, y, _ in P7], 8)
lb = nurbs("LB", [(x, y + 0.3, 3.0) for x, y, _ in P7], 8)
r = bpy.ops.nproto.loft(inputs=json.dumps([[la.name, "S0"], [lb.name, "S0"]]))
lo = ctx.active_object
srf = store.get_surfaces(lo)[0]
ds = ext.surface_cvs(srf)
dev = max(min(np.linalg.norm(np.array(srf.evaluate(u, v)) - bernstein([(x, y, 0.0) for x, y, _ in P7], t))
              for t in np.linspace(0, 1, 401)) for u in np.linspace(0, 1, 9) for v in (0.0, 1.0)
          if abs(srf.evaluate(u, v)[2]) < 1e-9)
check("Loft of degree-7 curves: degree 7 along them, edge on the curve", r == {'FINISHED'}
      and 7 in (ds["degree_u"], ds["degree_v"]) and dev < 1e-3, f"deg {ds['degree_u']}x{ds['degree_v']} dev {dev:.1e}")

# --- Square from four degree-7 curves --------------------------------------
# Square samples plain curves and fits them (as for any degree): Auto keeps the
# lightest layout within tolerance; Degree 7 set by hand holds them as they are
def edge(name, a, b, bump):
    a, b = np.array(a, float), np.array(b, float)
    n = np.array([0, 0, 1.0])
    pts = [tuple(a + (b - a) * i / 7 + n * bump * math.sin(math.pi * i / 7)) for i in range(8)]
    return nurbs(name, pts, 8)
e0 = edge("Q0", (0, 0, 0), (4, 0, 0), 0.5)
e1 = edge("Q1", (4, 0, 0), (4, 4, 0), 0.3)
e2 = edge("Q2", (4, 4, 0), (0, 4, 0), 0.5)
e3 = edge("Q3", (0, 4, 0), (0, 0, 0), 0.3)
q_in = json.dumps([[o.name, "S0"] for o in (e0, e1, e2, e3)])
r = bpy.ops.nproto.square(inputs=q_in)
qi = json.loads(ctx.active_object["nproto_square_info"]) if r == {'FINISHED'} else {}
check("Square Auto on degree-7 curves: fitted within tolerance", qi.get("boundary_dev", 1.0) < 1e-4 * qi.get("size", 1.0),
      f"{r} {qi}")
r = bpy.ops.nproto.square(inputs=q_in, sq_degree_u="7", sq_degree_v="7", sq_spans_u=1, sq_spans_v=1)
ds = ext.surface_cvs(store.get_surfaces(ctx.active_object)[0]) if r == {'FINISHED'} else {"degree_u": None, "degree_v": None}
qi = json.loads(ctx.active_object["nproto_square_info"]) if r == {'FINISHED'} else {}
check("Square degree 7 on degree-7 curves: 8x8, edges exact", (ds["degree_u"], ds["degree_v"]) == (7, 7)
      and qi.get("boundary_dev", 1.0) < 1e-7 * qi.get("size", 1.0), f"{r} deg {ds['degree_u']}x{ds['degree_v']} {qi}")

# --- Smooth primitive at degree 7 -----------------------------------------
r = bpy.ops.nproto.add_primitive(kind="CIRCLE", degree="7", spans_u=8)
po = ctx.active_object
check("Smooth circle primitive degree 7", r == {'FINISHED'} and po.type == 'CURVE'
      and po.data.splines[0].order_u == 8, f"{r} {po.type} {po.data.splines[0].order_u if po.type == 'CURVE' else ''}")

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
