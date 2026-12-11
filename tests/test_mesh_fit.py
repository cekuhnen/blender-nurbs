"""Mesh to BREP, Fit: a SubD cage (quad grid) fitted as one NURBS patch with a chosen degree and spans (or
the fewest spans within a tolerance), and meshes of edges fitted as NURBS curves.
    python3 tools/run_headless.py tests/test_mesh_fit.py
The patch is compared with Match SubD's exact limit patch, the curves with the vertices Blender's
Subdivision Surface makes from the edges (it subdivides a chain of loose edges as the cubic B-spline)."""
import math, os, sys

import bmesh
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import curvejoin, curvetools, curvetrim, geom, meshfit, store, surfeval
from blender_nurbs.kernel import load as _kl
_kl()

ok = True


def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, "" if cond else extra)
    ok &= bool(cond)


ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)


def wavy(i, j):
    return 0.3 * math.sin(1.3 * i) * math.cos(0.9 * j) + 0.05 * i * j


def smooth(i, j):                       # a dense cage over a calm shape (as one snapped onto a scan)
    return 3.0 * math.sin(i / 7.0) * math.cos(j / 6.0) + 0.02 * (i - 12) ** 2


def cage(name, nu, nv, sub=True, z=wavy):
    b = bmesh.new()
    vs = [[b.verts.new((i, j, z(i, j))) for j in range(nv)] for i in range(nu)]
    for i in range(nu - 1):
        for j in range(nv - 1):
            b.faces.new([vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]])
    me = bpy.data.meshes.new(name)
    b.to_mesh(me)
    b.free()
    o = bpy.data.objects.new(name, me)
    ctx.scene.collection.objects.link(o)
    if sub:
        o.modifiers.new("Subdivision", 'SUBSURF').boundary_smooth = 'PRESERVE_CORNERS'
    return o


def edges(name, P, closed=False, sub=True):
    b = bmesh.new()
    vs = [b.verts.new(p) for p in P]
    for i in range(len(vs) - (0 if closed else 1)):
        b.edges.new((vs[i], vs[(i + 1) % len(vs)]))
    me = bpy.data.meshes.new(name)
    b.to_mesh(me)
    b.free()
    o = bpy.data.objects.new(name, me)
    ctx.scene.collection.objects.link(o)
    if sub:
        o.modifiers.new("Subdivision", 'SUBSURF')
    return o


def run(o, **kw):
    o.hide_set(False)
    for x in ctx.view_layer.objects:
        x.select_set(x is o)
    ctx.view_layer.objects.active = o
    r = bpy.ops.nproto.mesh_to_brep(**kw)
    return r, ctx.active_object


def surf_world(obj):
    S = surfeval.Surf(store.get_brep(obj).faces()[0].surface())
    return S, np.array(geom.world_matrix(obj))


def grid_world(S, M, t):
    u, v = np.meshgrid(t, t, indexing="ij")
    P = np.asarray(S.at(u.ravel(), v.ravel(), 0)[0, 0]).reshape(-1, 3)
    return P @ M[:3, :3].T + M[:3, 3]


def surf_gap(a, b, m=61):
    """Largest distance between two patches at matching parameters (both span [0, 1] after normalising)."""
    (Sa, Ma), (Sb, Mb) = surf_world(a), surf_world(b)
    t = np.linspace(0, 1, m)
    return float(np.linalg.norm(grid_world(Sa, Ma, t) - grid_world(Sb, Mb, t), axis=1).max())


# --- patches ------------------------------------------------------------------------------------------------
c6 = cage("Fit6", 6, 5)
c6.location, c6.rotation_euler, c6.scale = (2, -1, 0.5), (0.2, -0.4, 0.7), (1.5, 0.8, 1.2)
ctx.view_layer.update()
r, ref = run(c6, mode='CV_PATCH', patch_fit='SUBD')
check("Match SubD reference made", r == {'FINISHED'})
Sref, _ = surf_world(ref)
check("the cage has 5 x 4 faces, Match SubD 8 x 7 CVs", (Sref.nu, Sref.nv) == (8, 7), f"{Sref.nu} x {Sref.nv}")

r, fit = run(c6, mode='CV_PATCH', patch_fit='FIT', fit_by='SPANS', degree_u=3, degree_v=3, spans_u=5, spans_v=4)
S, _ = surf_world(fit)
check("Fit by Spans, cubic, as many spans as cage faces: the limit surface itself",
      r == {'FINISHED'} and (S.p, S.q, S.nu, S.nv) == (3, 3, 8, 7) and surf_gap(ref, fit) < 1e-9,
      f"{r} {(S.p, S.q, S.nu, S.nv)} gap {surf_gap(ref, fit) if r == {'FINISHED'} else None}")

r, fit = run(c6, mode='CV_PATCH', patch_fit='FIT', fit_by='SPANS', degree_u=3, degree_v=3, spans_u=10, spans_v=8)
check("twice the spans: still exact", r == {'FINISHED'} and surf_gap(ref, fit) < 1e-9)

r, fit = run(c6, mode='CV_PATCH', patch_fit='FIT', fit_by='SPANS', degree_u=5, degree_v=5, spans_u=1, spans_v=1)
S, Mf = surf_world(fit)
corners = grid_world(S, Mf, np.array([0.0, 1.0]))
S0, M0 = surf_world(ref)
ref_corners = grid_world(S0, M0, np.array([0.0, 1.0]))
gap = surf_gap(ref, fit)
check("degree 5, one span each way: a 6 x 6 patch, corners on the limit surface's corners, close to it",
      (S.p, S.q, S.nu, S.nv) == (5, 5, 6, 6) and np.abs(corners - ref_corners).max() < 1e-9 and 0 < gap < 0.05,
      f"{(S.p, S.q, S.nu, S.nv)} corners {np.abs(corners - ref_corners).max()} gap {gap}")


def edge_gap(a, b, m=201):
    """Largest distance between two patches along their four edges (matching parameters)."""
    (Sa, Ma), (Sb, Mb) = surf_world(a), surf_world(b)
    t = np.linspace(0, 1, m)
    worst = 0.0
    for u, v in ((t, 0 * t), (t, 0 * t + 1), (0 * t, t), (0 * t + 1, t)):
        Pa = np.asarray(Sa.at(u, v, 0)[0, 0]).reshape(-1, 3) @ Ma[:3, :3].T + Ma[:3, 3]
        Pb = np.asarray(Sb.at(u, v, 0)[0, 0]).reshape(-1, 3) @ Mb[:3, :3].T + Mb[:3, 3]
        worst = max(worst, float(np.linalg.norm(Pa - Pb, axis=1).max()))
    return worst


# an edge of the fit is the fit of the limit surface's edge alone: the same edge fitted from a cage that
# differs only inside comes out the same
c6b = cage("Fit6b", 6, 5)
c6b.location, c6b.rotation_euler, c6b.scale = c6.location, c6.rotation_euler, c6.scale
for i in range(1, 5):                     # vertices two rows in from the border do not reach the limit edge
    for j in range(1, 4):
        if 2 <= i <= 3 and j == 2:
            c6b.data.vertices[i * 5 + j].co.z += 0.4
ctx.view_layer.update()
r, fitb = run(c6b, mode='CV_PATCH', patch_fit='FIT', fit_by='SPANS', degree_u=5, degree_v=5, spans_u=1, spans_v=1)
check("patch edges follow the limit surface's edges only (inside moved: the same edges)",
      r == {'FINISHED'} and edge_gap(fit, fitb) < 1e-9 and surf_gap(fit, fitb) > 1e-3,
      f"edge {edge_gap(fit, fitb)} inside {surf_gap(fit, fitb)}")

for tol in (1e-2, 1e-3, 1e-4):
    r, fit = run(c6, mode='CV_PATCH', patch_fit='FIT', fit_by='TOLERANCE', degree_u=3, degree_v=3,
                 fit_tolerance=tol)
    S, _ = surf_world(fit)
    gap = surf_gap(ref, fit, 121)
    check(f"Fit by Tolerance {tol:g}: within it ({gap:.2e}), {S.nu - 3} x {S.nv - 3} spans (cage 5 x 4)",
          r == {'FINISHED'} and gap <= tol and S.nu <= 8 and S.nv <= 7, f"{r} {S.nu} x {S.nv}")
r, fit = run(c6, mode='CV_PATCH', patch_fit='FIT', fit_by='TOLERANCE', degree_u=5, degree_v=5, fit_tolerance=1e-2)
S, _ = surf_world(fit)
check("degree 5 by Tolerance 1e-2: few spans", r == {'FINISHED'} and S.p == 5 and S.nu - 5 <= 2 and
      surf_gap(ref, fit, 121) <= 1e-2, f"{S.nu} x {S.nv} gap {surf_gap(ref, fit, 121)}")

# a big cage fitted to few spans (the scan-fitted mesh case)
cb = cage("FitBig", 24, 18, z=smooth)
r, refb = run(cb, mode='CV_PATCH', patch_fit='SUBD')
import time
t0 = time.perf_counter()
r, fitb = run(cb, mode='CV_PATCH', patch_fit='FIT', fit_by='TOLERANCE', degree_u=5, degree_v=5, fit_tolerance=1e-3)
print(f"  (fit by tolerance took {time.perf_counter() - t0:.2f} s)")
S, _ = surf_world(fitb)
gap = surf_gap(refb, fitb, 241)
check(f"a 24 x 18 cage by Tolerance 1e-3, degree 5: {S.nu} x {S.nv} CVs instead of 26 x 20, within it ({gap:.1e})",
      r == {"FINISHED"} and S.nu * S.nv < 26 * 20 / 3 and gap <= 1e-3)
r, fitb = run(cb, mode='CV_PATCH', patch_fit='FIT', fit_by='TOLERANCE', degree_u=3, degree_v=3, fit_tolerance=1e-2)
S, _ = surf_world(fitb)
gap = surf_gap(refb, fitb, 241)
check(f"... cubic by Tolerance 1e-2: {S.nu} x {S.nv} CVs, within it ({gap:.1e})",
      r == {'FINISHED'} and S.nu * S.nv < 26 * 20 / 2 and gap <= 1e-2)

r, fitd = run(cb, mode='AUTO', patch_fit='FIT', fit_by='SPANS', degree_u=2, degree_v=1, spans_u=4, spans_v=3)
S, _ = surf_world(fitd)
check("Auto with Fit: degree 2 x 1, 4 x 3 spans", r == {'FINISHED'} and (S.p, S.q, S.nu, S.nv) == (2, 1, 6, 4),
      f"{(S.p, S.q, S.nu, S.nv)}")


# --- curves -------------------------------------------------------------------------------------------------
def curve_points(obj, per=64):
    out = []
    M = np.array(geom.world_matrix(obj))
    for sp in obj.data.splines:
        spans = curvejoin.transform_spans(curvejoin.spline_spans(sp), M)
        out.append(curvetrim.sample_spans(spans, per)[0])
    return out


def subd_vertices(obj, levels=5):
    m = obj.modifiers[0]
    m.levels = levels
    dg = ctx.evaluated_depsgraph_get()
    dg.update()
    me = obj.evaluated_get(dg).data
    V = np.array([v.co[:] for v in me.vertices])
    W = np.array(geom.world_matrix(obj))
    m.levels = 1
    return V @ W[:3, :3].T + W[:3, 3]


def curve_gap(obj, V):
    """Largest distance from points V to the (densely sampled) curve object, point by point."""
    C = np.vstack(curve_points(obj, 256 // max(1, len(obj.data.splines[0].points) // 4)))
    return float(curvetools._seg_dist(V, C).max())


P = np.array([(0, 0, 0), (1, 0.6, 0), (2, -0.3, 0.4), (3, 0.5, 0), (4.5, 0, 0.6), (5, 1, 1)], float)
oe = edges("EdgeOpen", P)
oe.location, oe.rotation_euler, oe.scale = (1, 2, -1), (0.3, 0.1, -0.5), (2, 2, 2)
ctx.view_layer.update()
V = subd_vertices(oe)
r, cu = run(oe, fit_by='SPANS', degree_u=3, spans_u=5)
sp = cu.data.splines[0] if r == {'FINISHED'} and cu.type == 'CURVE' else None
check("Auto on a SubD edge chain: a NURBS curve, cubic with one span per edge, on Blender's subdivided edges",
      sp is not None and sp.order_u == 4 and len(sp.points) == 8 and not sp.use_cyclic_u and curve_gap(cu, V) < 1e-5,
      f"{r} {cu.type} {sp and (sp.order_u, len(sp.points))} gap {sp and curve_gap(cu, V)}")
ends = curve_points(cu)[0][[0, -1]] if sp else None
W = np.array(geom.world_matrix(oe))
check("its ends are the chain's end vertices", sp is not None and
      np.abs(ends - (P[[0, -1]] @ W[:3, :3].T + W[:3, 3])).max() < 1e-6)
for tol in (1e-2, 1e-4):
    r, cu = run(oe, fit_by='TOLERANCE', degree_u=5, fit_tolerance=tol)
    g = curve_gap(cu, V)
    check(f"curve degree 5 by Tolerance {tol:g}: within it ({g:.1e}), {len(cu.data.splines[0].points)} CVs",
          r == {'FINISHED'} and cu.data.splines[0].order_u == 6 and g <= tol + 2e-6)

oc = edges("EdgeClosed", [(math.cos(a) * (1 + 0.3 * math.sin(3 * a)), math.sin(a), 0.2 * math.cos(2 * a))
                          for a in np.linspace(0, 2 * math.pi, 9)[:-1]], closed=True)
V = subd_vertices(oc)
r, cu = run(oc, fit_by='SPANS', degree_u=3, spans_u=8)
sp = cu.data.splines[0]
check("a closed SubD chain: a cyclic cubic, 8 spans, on the subdivided edges",
      r == {'FINISHED'} and sp.use_cyclic_u and sp.order_u == 4 and len(sp.points) == 8 and curve_gap(cu, V) < 1e-5,
      f"{sp.use_cyclic_u} {sp.order_u} {len(sp.points)} {curve_gap(cu, V)}")
r, cu = run(oc, fit_by='TOLERANCE', degree_u=3, fit_tolerance=1e-3)
check("closed by Tolerance 1e-3: within it", r == {'FINISHED'} and curve_gap(cu, V) <= 1e-3 + 2e-6)

op = edges("EdgePlain", P, sub=False)
r, cu = run(op, fit_by='TOLERANCE', degree_u=3, fit_tolerance=1e-4)
pts = curve_points(cu)[0]
dv = float(curvetools._seg_dist(P, pts).max())
check(f"an edge chain without the modifier: a curve through its vertices ({dv:.1e}), {len(cu.data.splines[0].points)} CVs",
      r == {'FINISHED'} and np.abs(pts[[0, -1]] - P[[0, -1]]).max() < 1e-9 and dv < 1e-4 + 1e-6)
r, cu = run(op, fit_by='SPANS', degree_u=3, spans_u=5)
pts = curve_points(cu)[0]
check("... by Spans, cubic, one span per edge: close to every vertex",
      r == {'FINISHED'} and len(cu.data.splines[0].points) == 8 and float(curvetools._seg_dist(P, pts).max()) < 0.05)
oq = edges("EdgePlainClosed", [(math.cos(a), math.sin(a), 0.0) for a in np.linspace(0, 2 * math.pi, 7)[:-1]],
           closed=True, sub=False)
r, cu = run(oq, fit_by='TOLERANCE', degree_u=3, fit_tolerance=1e-4)
pts = curve_points(cu)[0]
Q = np.array([(math.cos(a), math.sin(a), 0.0) for a in np.linspace(0, 2 * math.pi, 7)[:-1]])
check("a closed plain hexagon: a cyclic curve through its corners",
      r == {'FINISHED'} and cu.data.splines[0].use_cyclic_u and float(curvetools._seg_dist(Q, pts).max()) < 1e-4 + 1e-6)

# a mesh with two chains: two splines
b2 = bmesh.new()
a_ = [b2.verts.new((i, 0, 0.2 * i * i)) for i in range(4)]
c_ = [b2.verts.new((i, 3, 0.1 * i)) for i in range(5)]
for ch in (a_, c_):
    for x, y in zip(ch, ch[1:]):
        b2.edges.new((x, y))
me2 = bpy.data.meshes.new("Two")
b2.to_mesh(me2)
b2.free()
o2 = bpy.data.objects.new("TwoChains", me2)
ctx.scene.collection.objects.link(o2)
o2.modifiers.new("Subdivision", 'SUBSURF')
r, cu = run(o2, fit_by='SPANS', degree_u=3, spans_u=2)
check("two chains in one mesh: one curve object with two splines", r == {'FINISHED'} and len(cu.data.splines) == 2)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
