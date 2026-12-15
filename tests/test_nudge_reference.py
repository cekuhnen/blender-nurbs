"""Nudge CVs along a picked reference (cvref.py: Parallel / Project) and on
curve CVs (cvhost.py):
    python3 tools/run_headless.py tests/test_nudge_reference.py"""
import math, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import cvhost, cvnudge, cvref, cvs, fileload, geom, store
from blender_nurbs.kernel import load as _kl
ext = _kl().blender_ext

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

near = lambda a, b, t=1e-9: np.abs(np.asarray(a, float) - np.asarray(b, float)).max() < t
ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

# --- lines
L = cvref.line((0, 0, 0), (2, 0, 0))
x = np.array([1.0, 2.0, 3.0])
check("line, Parallel: the CV keeps its distance", near(cvref.slide(L, x, 0.5, False), (1.5, 2, 3)))
check("line, Project: onto it, then along it", near(cvref.slide(L, x, 0.5, True), (1.5, 0, 0)))
check("a line of no length is no reference", cvref.line((0, 0, 0), (0, 0, 0)) is None)

# --- curves: a quarter circle of radius 2
t = np.linspace(0, math.pi / 2, 2001)
C = cvref.curve(np.c_[2 * np.cos(t), 2 * np.sin(t), 0 * t])
p = np.array([3 * math.cos(.5), 3 * math.sin(.5), 1.0])
check("curve, Project: the nearest point, then that far along the arc",
      near(cvref.slide(C, p, 0.4, True), (2 * math.cos(.7), 2 * math.sin(.7), 0), 1e-5))
check("curve, Parallel: along the tangent at the nearest point",
      near(cvref.slide(C, p, 0.4, False), p + .4 * np.array([-math.sin(.5), math.cos(.5), 0]), 1e-3))
check("past a curve's end it runs on straight", near(cvref.slide(C, (2, -1, 0), 0, True), (2, -1, 0), 2e-3)
      and near(cvref.slide(C, (2 * math.cos(1.4), 2 * math.sin(1.4), 0), 2 * (math.pi / 2 - 1.4) + 1, True), (-1, 2, 0), 2e-3))
tt = np.linspace(0, 2 * math.pi, 4001)
O = cvref.curve(np.c_[np.cos(tt), np.sin(tt), 0 * tt])
check("a closed curve goes round", near(cvref.slide(O, (2 * math.cos(6.2), 2 * math.sin(6.2), 0), .2, True),
                                       (math.cos(6.4), math.sin(6.4), 0), 1e-5))
check("a straight curve is a line", cvref.curve([(0, 0, 0), (1, 1, 0), (3, 3, 0)])["kind"] == "LINE")

# --- planes
P = cvref.plane((0, 0, 1), (0, 0, 3))
check("plane, Parallel: the move's part in the plane", near(cvref.in_plane(P, x, (1, 1, 5), False), (2, 3, 3)))
check("plane, Project: onto it first", near(cvref.in_plane(P, x, (1, 1, 5), True), (2, 3, 1)))
a, b = cvref.plane_axes(P, (1, 0, 0), (0, 0, 1))
check("plane axes: right stays right, a view along the plane still gives two", near(a, (1, 0, 0)) and near(abs(b[1]), 1))

# --- what a snap element becomes
el = lambda **k: dict({"label": "Edge", "o": np.zeros(3), "d": None, "r": None, "hint": None, "P": np.zeros(3), "obj": "X",
                       "src": None, "glyph": []}, **k)
check("elements: straight edge, axis, flat face, curved edge, corner",
      cvref.from_element(el(type="LINE", d=np.array([0, 1., 0])))["kind"] == "LINE"
      and cvref.from_element(el(type="AXIS", label="Axis", d=np.array([0, 1., 0])))["kind"] == "LINE"
      and cvref.from_element(el(type="PLANE", label="Face", d=np.array([0, 1., 0])))["kind"] == "PLANE"
      and cvref.from_element(el(type="POINT", glyph=[(C["W"], "main")]))["kind"] == "CURVE"
      and cvref.from_element(el(type="POINT", label="Vertex")) is None and cvref.from_element(None) is None)

# --- curve CVs
def spline(cu, kind, pts, cyclic=False):
    sp = cu.splines.new(kind)
    if kind == 'BEZIER':
        sp.bezier_points.add(len(pts) - 1)
        for b_, (c, l, r, tl, tr) in zip(sp.bezier_points, pts):
            b_.handle_left_type = b_.handle_right_type = 'FREE'
            b_.co, b_.handle_left, b_.handle_right = c, l, r
            b_.handle_left_type, b_.handle_right_type = tl, tr
    else:
        sp.points.add(len(pts) - 1)
        for q, c in zip(sp.points, pts):
            q.co = c
        sp.order_u = 4
    sp.use_cyclic_u = cyclic
    return sp
cu = bpy.data.curves.new("C", 'CURVE'); cu.dimensions = '3D'
n_ = spline(cu, 'NURBS', [(0, 0, 0, 1), (1, 1, 0, 2), (2, 1, 0, 1), (3, 0, 0, 1), (4, 0, 0, 1)])
z_ = spline(cu, 'BEZIER', [((0, 5, 0), (-1, 5, 0), (1, 5, 0), 'ALIGNED', 'ALIGNED'), ((3, 5, 0), (2, 5, 0), (5, 5, 0), 'ALIGNED', 'ALIGNED'),
                           ((8, 5, 0), (7, 6, 0), (9, 6, 0), 'FREE', 'FREE')])
ob = bpy.data.objects.new("C", cu); ctx.collection.objects.link(ob)
ob.select_set(True); ctx.view_layer.objects.active = ob
check("Object Mode: no CVs to nudge", cvhost.host_of(ctx) is None)
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.curve.select_all(action='DESELECT')
h = cvhost.host_of(ctx)
X = h.read()
check("curve host: every spline's CVs, Bezier handles too", h.kind == "CURVE" and X.shape == (14, 3) and h.alive()
      and (4, 5) not in h.legs and (3, 4) in h.legs and near(X[6], (0, 5, 0)))
h.select(1, False); h.select(2, True)
check("picking: Shift adds", h.selected() == {1, 2} and h.active() == 2)
d = h.dirs(X)
check("directions: U along the hull, N across it in the curve's plane, V out of it",
      near(d["U"][2], np.array([2, -1, 0]) / math.sqrt(5), 1e-6) and near(np.abs(d["V"][:5]), [(0, 0, 1)] * 5, 1e-6)
      and near(np.einsum("ij,ij->i", d["U"], d["N"]), 0) and near(d["V"][6], (0, 0, 1), 1e-6))
W = cvnudge.nudge(X, {1, 2}, lambda k: cvref.slide(L, X[k], .25, True) - X[k])
h.write(h.settle(X, W, {1, 2})); Y = h.read()
check("two CVs projected onto a line and run along it; weights and the others stay",
      near(Y[1], (1.25, 0, 0), 1e-6) and near(Y[2], (2.25, 0, 0), 1e-6) and near(np.delete(Y, [1, 2], 0), np.delete(X, [1, 2], 0))
      and abs(cu.splines[0].points[1].co[3] - 2) < 1e-9)
h.write(X); check("written back exactly", np.abs(h.read() - X).max() == 0)

h.select(9, False); check("a Bezier point brings its handles", h.selected() == {8, 9, 10})
W = X.copy(); W[9] += (0, 0, 1); h.write(h.settle(X, W, {9})); Y = h.read()
check("   they move with it", near(Y[[8, 9, 10]] - X[[8, 9, 10]], [(0, 0, 1)] * 3, 1e-6)); h.write(X)
h.select(10, False); W = X.copy(); W[10] = (3, 7, 0)
h.write(h.settle(X, W, {10})); ctx.view_layer.update(); Y = h.read()
check("   a smooth point's handle turns the other one, which keeps its length", near(Y[8], (3, 4, 0), 1e-6) and near(Y[9], X[9]))
h.write(X)
W = X.copy(); W[13] += (0, 0, 2); h.write(h.settle(X, W, {13})); Y = h.read()
check("   a free handle moves alone", near(Y[11], X[11]) and near(Y[13], X[13] + (0, 0, 2), 1e-6)); h.write(X)
sp = cu.splines[1]; sp.bezier_points[1].handle_left_type = sp.bezier_points[1].handle_right_type = 'AUTO'
ctx.view_layer.update(); h = cvhost.host_of(ctx); X2 = h.read(); W = X2.copy(); W[10] += (0, .5, 0)
h.write(h.settle(X2, W, {10})); ctx.view_layer.update()
check("   an Auto handle stays where it is put", near(h.read()[10], W[10], 1e-6) and sp.bezier_points[1].handle_right_type == 'ALIGNED')
h.restore(X2); ctx.view_layer.update()
check("   Cancel brings the Auto handles back", near(h.read(), X2, 1e-6) and sp.bezier_points[1].handle_right_type == 'AUTO')
bpy.ops.curve.select_all(action='SELECT'); bpy.ops.object.mode_set(mode='OBJECT')
check("out of Edit Mode the host is gone", not h.alive())

# --- a surface's cage through the same interface
kn = geom.clamped_uniform_knots(4, 3)
s = store.new_object(ctx, "S", ext.surface_from_cvs(3, 3, [(i, j, 0.1 * i * j) for i in range(4) for j in range(4)], kn, kn, None))
s[store.PROP_NATURAL] = 1
bpy.ops.object.select_all(action='DESELECT'); s.select_set(True); ctx.view_layer.objects.active = s
bpy.ops.nproto.edit_cvs()
h = cvhost.host_of(ctx); X = h.read()
h.select(5, False); h.select(6, True)
check("cage host: 16 CVs, 24 hull legs, picking", h.kind == "SURFACE" and X.shape == (16, 3) and len(h.legs) == 24
      and h.selected() == {5, 6} and h.active() == 6)
leg = h.legs[0]; H = cvref.line(X[leg[0]], X[leg[1]] - X[leg[0]], "Hull line")
h.write(cvnudge.nudge(X, {5, 6}, lambda k: cvref.slide(H, X[k], 0.3, False) - X[k]))
bpy.ops.nproto.cvs_done()
Y = np.array(ext.surface_cvs(store.get_surfaces(s)[0])["points"], float)
check("the surface follows a move along a hull line", near((Y - X)[[5, 6]], [(0, .3, 0)] * 2, 1e-6)
      and near(np.delete(Y, [5, 6], 0), np.delete(X, [5, 6], 0), 1e-6))

class FakeView:
    def project(self, P_):
        P_ = np.asarray(P_, float); return P_[:, :2] * 100, P_[:, 2], np.ones(len(P_), bool)
check("the hull line under the mouse", cvref.hull_leg(FakeView(), np.array([103., 150.]), X, h.legs) == (5, 4 + 2)
      and cvref.hull_leg(FakeView(), np.array([150., 150.]), X, h.legs) is None)

cvref.CURRENT.update(L); fileload.flush()
check("opening a file drops the reference", not cvref.CURRENT and cvnudge.overlay["ref"] == [])
print("ALL OK" if ok else "SOME FAILED")
