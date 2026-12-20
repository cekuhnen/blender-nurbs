"""Annotations (names, notes, dimensions):  python3 tools/run_headless.py tests/test_annotate.py"""
import json, math, os, sys, tempfile
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import annotate as an, measurefield, measurepin as pn, store

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
close = lambda a, b, t=1e-9: abs(a - b) <= t * max(1.0, abs(b))

# --- pure geometry ---------------------------------------------------------------------------------
X, Y, Z = np.eye(3)
A, B = np.array([0.0, 0, 0]), np.array([3.0, 4, 0])
g = an.linear_geom(A, B, Z, None, 1.0)
check("aligned: 5, the line 1 to the left of A B", close(g["value"], 5.0)
      and np.allclose(g["A2"] if "A2" in g else g["lines"][0][0], A + np.cross(Z, [0.6, 0.8, 0])), g["lines"][0])
g = an.linear_geom(A, B, Z, X, 2.0)
check("horizontal: 3, the dimension line at y = 2", close(g["value"], 3.0) and np.allclose(g["lines"][0][:, 1], 2.0)
      and np.allclose(g["lines"][0][:, 0], [0, 3]), g["lines"][0])
g = an.linear_geom(A, B, Z, Y, -1.0)
check("vertical: 4, at x = 1 (w = n x Y = -X, off -1)", close(g["value"], 4.0) and np.allclose(g["lines"][0][:, 0], 1.0), g["lines"][0])
g = an.linear_geom(A, np.array([3.0, 4, 7]), Z, X, 0.0)
check("B off the plane: measured in the plane", close(g["value"], 3.0))
check("aligned on one point: none", an.linear_geom(A, A + 5 * Z, Z, None, 0.0) is None)
check("Rhino's Dim: above the points -> horizontal", np.allclose(an.linear_axis(A, B, [1.5, 9, 0], X, Y), X))
check("beside them -> vertical", np.allclose(an.linear_axis(A, B, [-6, 2, 0], X, Y), Y))
check("offset through the mouse point", close(an.linear_offset(A, Y, [7, 2.5, 3]), 2.5))
g = an.angle_geom(A, X, Y, 2.0, (1.0, 3.0))
check("angle 90°, arc radius 2, an extension line only on the shorter side",
      close(g["value"], 90.0) and np.allclose(np.linalg.norm(g["lines"][0], axis=1), 2.0) and len(g["ext"]) == 1
      and np.allclose(g["ext"][0][0], X), g["ext"])
check("parallel sides: no angle", an.angle_geom(A, X, -X, 1.0) is None)
d1, d2 = X, an._unit([1.0, 1.0, 0])
check("the mouse picks the angle: inside 45°", an.angle_sides(A, d1, d2, [2, 0.5, 0]) == (1.0, 1.0))
check("... behind both: the opposite 45°", an.angle_sides(A, d1, d2, [-2, -0.5, 0]) == (-1.0, -1.0))
check("... the 135° beside it", an.angle_sides(A, d1, d2, [0.5, 2, 0]) in ((-1.0, 1.0),)
      and close(an.angle_geom(A, -d1, d2, 1.0)["value"], 135.0))
check("corner of two lines", np.allclose(an.line_corner([0, 5, 0], X, [2, 0, 0], Y), [2, 5, 0]))
g = an.radius_geom([0, 0, 0], [1, 0, 0], [2, 1, 0], 1.0)
check("radius: R, the arrow on the curve pointing in", g["sym"] == "R " and close(g["value"], 1.0)
      and np.allclose(g["arrows"][0][0], [1, 0, 0]) and np.allclose(g["marks"][0], 0))
g = an.radius_geom([0, 0, 0], [1, 0, 0], [2, 1, 0], 1.0, dia=True)
check("diameter: Ø 2, through the centre to the far side", g["sym"] == "Ø " and close(g["value"], 2.0)
      and np.allclose(g["lines"][1][1], [-1, 0, 0]))
look = {"D1": "12 mm"}.get
check("text: <> and fields", an.expand(ctx, "<> TYP. / {name} / {D1} / {D9}", "5 mm", "Box", look)
      == "5 mm TYP. / Box / 12 mm / {D9}")

us = ctx.scene.unit_settings
us.system, us.length_unit, us.scale_length = 'METRIC', 'MILLIMETERS', 0.001
check("decimals: 2 in mm", an.fmt_value(ctx, 12.3456, 1, 2) == "12.35 mm" and an.fmt_value(ctx, 400.0, 2, 1) == "400.0 mm²",
      an.fmt_value(ctx, 400.0, 2, 1))
check("angle with decimals", an.fmt_value(ctx, 33.3333, "deg", 1) == "33.3°")
us.system, us.length_unit, us.scale_length = 'METRIC', 'METERS', 1.0

# --- styles ----------------------------------------------------------------------------------------
sts = an.ensure_styles(ctx.scene)
check("styles: Default and Engineering made, Default current",
      [s.name for s in sts] == ["Default", "Engineering"] and ctx.scene.nproto_annot_style == "Default")

# --- dimensions on a box: follow moves, scales, rebuilds -------------------------------------------
def fnear(o, q):
    fs = store.get_brep(o).faces()
    return min(range(len(fs)), key=lambda k: fs[k].closest_point(tuple(map(float, q)))[1])

def enear(o, q):
    es = store.get_brep(o).edges()
    return min(range(len(es)), key=lambda k: es[k].closest_point(tuple(map(float, q)))[2])

def T(label):
    p = next(q for q in ctx.scene.nproto_pins if q.label == label)
    return pn.text(ctx, p)

def V(label, kind="LENGTH"):
    return measurefield.pin_value(next(q for q in ctx.scene.nproto_pins if q.label == label), kind)

bpy.ops.nproto.add_primitive(kind="BOX", width=2, depth=1.5, height=1); Bx = ctx.active_object
bb = np.array([list(v) for v in Bx.bound_box]); lo, hi = bb.min(0), bb.max(0)
c0, c1 = np.array([lo[0], lo[1], hi[2]]), np.array([hi[0], hi[1], hi[2]])
frame = {"obj": Bx.name, "x": [1.0, 0, 0], "y": [0, 1.0, 0]}
d = {"kind": "linear", "a": pn.point_ref(c0, Bx), "b": pn.point_ref(c1, Bx), "frame": frame, "mode": "h", "off": -0.4}
p = an.add(ctx.scene, d)
D1 = p.label
check("Linear (horizontal) across the top: D1, 2 m", D1 == "D1" and T(D1) == ("2 m", False), T(D1))
p = an.add(ctx.scene, dict(d, mode="v", off=0.3))
D2 = p.label
check("vertical: 1.5 m", T(D2) == ("1.5 m", False), T(D2))
p = an.add(ctx.scene, dict(d, mode="aligned", off=0.0), text="<> diag.")
D3 = p.label
check("aligned with its own text: 2.5 m diag.", T(D3) == ("2.5 m diag.", False), T(D3))
Bx.location = (5, 1, 2); Bx.rotation_euler = (0.3, 0.1, 0.6); ctx.view_layer.update()
check("moved and turned: the same (the plane turns with the box)", T(D1)[0] == "2 m" and T(D2)[0] == "1.5 m"
      and T(D3)[0] == "2.5 m diag.", (T(D1), T(D2), T(D3)))
Bx.location = (0, 0, 0); Bx.rotation_euler = (0, 0, 0); Bx.scale = (2, 1, 1); ctx.view_layer.update()
check("scaled x2 along X: horizontal 4, vertical 1.5", T(D1)[0] == "4 m" and T(D2)[0] == "1.5 m", (T(D1), T(D2)))
Bx.scale = (1, 1, 1); ctx.view_layer.update()
check("a field reads it: =D1 is 2", close(V(D1), 2.0))

ev = an.evaluate_pin(next(q for q in ctx.scene.nproto_pins if q.label == D1))
check("the dimension line sits 0.4 below the points (off -0.4 along w = Z x X = Y)",
      np.allclose(ev["lines"][0][:, 1], lo[1] - 0.4), ev["lines"][0])

nf0 = len(store.get_brep(Bx).faces())
top = fnear(Bx, [0.3, 0.2, hi[2]])
p = an.add(ctx.scene, {"kind": "area", "a": pn.element_ref(("F", Bx.name, top), at=np.array([0.3, 0.2, hi[2]])),
                       "lead": [0.5, 0.5, 0.5]})
D4 = p.label
check("Area of the top face: A 3 m²", T(D4) == ("A 3 m²", False) and close(V(D4, "AREA"), 3.0, 1e-6), T(D4))
p = an.add(ctx.scene, {"kind": "volume", "a": an.obj_ref(Bx), "lead": [1.0, 0, 0]})
D5 = p.label
check("Volume of the box: V 3 m³", T(D5) == ("V 3 m³", False) and close(V(D5, "VOLUME"), 3.0, 1e-6), T(D5))
ev = an.evaluate_pin(next(q for q in ctx.scene.nproto_pins if q.label == D5))
check("its leader starts at the centre of mass", np.allclose(ev["lines"][0][1], 0.5 * (lo + hi), atol=1e-6), ev["lines"][0])

bpy.ops.nproto.edge_fillet(inputs=json.dumps([[Bx.name, f"E{enear(Bx, [hi[0], hi[1], 0.5 * (lo[2] + hi[2])])}"]]), radius=0.2)
Bx = ctx.active_object
check("a fillet renumbers the faces", len(store.get_brep(Bx).faces()) == nf0 + 1)
check("the area dimension finds its face again: 3 - fillet corner", T(D4)[1] is False
      and close(V(D4, "AREA"), 3.0 - (0.2 ** 2 - math.pi * 0.2 ** 2 / 4), 1e-4), T(D4))
check("the volume follows: less than 3", T(D5)[1] is False and V(D5, "VOLUME") < 3.0, T(D5))

# --- angle: two box edges meeting at a corner; three points ------------------------------------------
e1 = enear(Bx, [0.0, lo[1], hi[2]]); e2 = enear(Bx, [lo[0], 0.0, hi[2]])
p = an.add(ctx.scene, {"kind": "angle", "a": pn.element_ref(("E", Bx.name, e1)), "b": pn.element_ref(("E", Bx.name, e2)),
                       "off": 0.4, "sides": [1.0, 1.0]})
D6 = p.label
check("Angle between two top edges at their corner: 90°", T(D6) == ("90°", False) and close(V(D6, "ANGLE"), 90.0, 1e-9), T(D6))
ev = an.evaluate_pin(next(q for q in ctx.scene.nproto_pins if q.label == D6))
check("its corner is the box's corner", np.allclose(ev["corner"], [lo[0], lo[1], hi[2]], atol=1e-9), ev["corner"])
p = an.add(ctx.scene, {"kind": "angle", "a": pn.point_ref([0, 0, 9]), "b": pn.point_ref([1, 0, 9]),
                       "c": pn.point_ref([1, 1, 9]), "off": 0.5})
D7 = p.label
check("three points: corner first, 45°", T(D7) == ("45°", False), T(D7))

# --- radius / diameter: a cylinder's rim and side ------------------------------------------------------
bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=0.5, height=2.0, caps=True); C = ctx.active_object
C.location = (10, 0, 0); ctx.view_layer.update()
cb = np.array([list(v) for v in C.bound_box]); z1 = cb[:, 2].max()
rim = pn.element_ref(("E", C.name, enear(C, [0.5, 0, z1])), at=np.array([10.5, 0, z1 + 1.0]))
p = an.add(ctx.scene, {"kind": "radius", "a": rim, "lead": [0.3, 0, 0.3]})
D8 = p.label
check("Radius on the rim: R 0.5 m", T(D8) == ("R 0.5 m", False), T(D8))
p = an.add(ctx.scene, {"kind": "radius", "a": rim, "lead": [0.3, 0, 0.3], "dia": True})
D9 = p.label
check("Diameter: Ø 1 m, a field reads 1", T(D9) == ("Ø 1 m", False) and close(V(D9), 1.0, 1e-9), T(D9))
side = pn.element_ref(("F", C.name, fnear(C, [0.5, 0, 0])), at=np.array([10.5, 0, 0.0]))
p = an.add(ctx.scene, {"kind": "radius", "a": side, "lead": [0.3, 0, 0]})
D10 = p.label
check("Radius on the cylinder's side face: R 0.5 m", T(D10)[0].startswith("R 0.5 m") or T(D10)[0].startswith("R 50 cm"), T(D10))
C.scale = (2, 2, 2); ctx.view_layer.update()
check("scaled x2: R 1 m", T(D8)[0] == "R 1 m", T(D8))
C.scale = (1, 1, 1); ctx.view_layer.update()
check("scaled back: R 0.5 m", T(D8)[0] == "R 0.5 m", T(D8))

# --- length of a curve; notes and names with fields -------------------------------------------------------
cu = bpy.data.curves.new("Rail", 'CURVE'); cu.dimensions = '3D'
sp = cu.splines.new('POLY'); sp.points.add(1)
sp.points[0].co = (0, 5, 0, 1); sp.points[1].co = (3, 9, 0, 1)
Lo = bpy.data.objects.new("Rail", cu); ctx.collection.objects.link(Lo); ctx.view_layer.update()
p = an.add(ctx.scene, {"kind": "length", "a": pn.element_ref(("S", Lo.name, "S0"), at=np.array([1.5, 7, 0])),
                       "lead": [0, 1, 0]})
D11 = p.label
check("Length of a straight curve: L 5 m", T(D11) == ("L 5 m", False), T(D11))
sp.points[1].co = (6, 13, 0, 1); ctx.view_layer.update()
check("the curve edited: L 10 m", T(D11)[0] == "L 10 m", T(D11))
p = an.add(ctx.scene, {"kind": "note", "a": pn.point_ref(c1, Bx), "lead": [0.2, 0.2, 0.2]}, text="Wall {D1}, rail {D11}")
N1 = p.label
check("Note: named N1, fields filled", N1 == "N1" and T(N1) == ("Wall 2 m, rail L 10 m", False), T(N1))
p = an.add(ctx.scene, {"kind": "dot", "a": pn.point_ref([10, 0, 1], C)}, text="{name}")
N2 = p.label
check("Name (dot): the object's name", T(N2) == (C.name, False), T(N2))
ctx.scene.nproto_annot_styles["Engineering"].name   # exists
next(q for q in ctx.scene.nproto_pins if q.label == D3).style = "Engineering"
check("a style with 2 decimals: 2.50 m diag.", T(D3)[0] == "2.50 m diag.", T(D3))

# --- stale: the cylinder deleted -------------------------------------------------------------------------
bpy.data.objects.remove(C); ctx.view_layer.update()
check("cylinder deleted: its dimension is stale and keeps its last text", T(D8)[1] and T(D8)[0] == "R 0.5 m", T(D8))
check("... and has no value for fields", V(D8) is None)

# --- P in Measure: two points -> Aligned, a circle -> Radius --------------------------------------------------
class Op:
    def _view_plane(self, context, through=None):
        return np.asarray(through, float), Z.copy(), X.copy(), Y.copy()
    def _win(self, context):
        raise RuntimeError("not needed: the points do not stand along Z")
n0 = len(ctx.scene.nproto_pins)
p = an.from_measure(ctx, Op(), (pn.point_ref([0, 0, 20]), pn.point_ref([3, 4, 20])), None, False)
check("P on two points: an Aligned dimension of 5", p is not None and T(p.label)[0] == "5 m"
      and pn._data(p)["kind"] == "linear" and len(ctx.scene.nproto_pins) == n0 + 1)
bpy.ops.nproto.add_primitive(kind="CIRCLE", radius=0.7); CI = ctx.active_object
m = {"kind": "radius", "source": "circle", "radius": 0.7, "centre": np.zeros(3), "point": np.array([0.7, 0, 0])}
p = an.from_measure(ctx, Op(), (pn.element_ref(("S", CI.name, "S0"), at=np.array([0.7, 0, 0])), None), m, True)
check("P on a circle with D: a Diameter dimension Ø 1.4", p is not None and T(p.label)[0] == "Ø 1.4 m", p and T(p.label))
check("P on anything else: not a dimension", an.from_measure(ctx, Op(), (pn.point_ref([0, 0, 0]), None),
                                                             {"kind": "point"}, False) is None)

# --- ordinate: pure, then on a box ---------------------------------------------------------------------------
ax, w = an.ordinate_axis(A, [0.3, 2.0, 0], X, Y)
check("Ordinate: up from the point -> its X (leader along Y)", np.allclose(ax, X) and np.allclose(w, Y))
ax, w = an.ordinate_axis(A, [2.0, -0.3, 0], X, Y)
check("... sideways -> its Y", np.allclose(ax, Y) and np.allclose(w, X))
g = an.ordinate_geom([3, 4, 0], [1, 1, 0], X, Y, 1.5)
check("ordinate value 2, a straight leader to the label", close(g["value"], 2.0) and len(g["lines"][0]) == 2
      and np.allclose(g["at"], [3, 5.5, 0]), g["lines"])
g = an.ordinate_geom([3, 4, 0], [1, 1, 0], X, Y, 1.5, 0.8)
check("shifted along the axis: the leader jogs (4 points), value unchanged", len(g["lines"][0]) == 4
      and np.allclose(g["at"], [3.8, 5.5, 0]) and close(g["value"], 2.0), g["lines"][0])

bpy.ops.nproto.add_primitive(kind="BOX", width=2, depth=1.5, height=1); Bo = ctx.active_object
Bo.location = (30.0, 0.0, 0.0); ctx.view_layer.update()
bo = np.array([list(v) for v in Bo.bound_box]); blo, bhi = bo.min(0), bo.max(0)
o0 = np.array([blo[0], blo[1], bhi[2]]) + Bo.location
o1 = np.array([bhi[0], bhi[1], bhi[2]]) + Bo.location
ofr = {"obj": Bo.name, "x": [1.0, 0, 0], "y": [0, 1.0, 0]}
p = an.add(ctx.scene, {"kind": "ordinate", "a": pn.point_ref(o1, Bo), "b": pn.point_ref(o0, Bo), "frame": ofr,
                       "mode": "h", "off": 0.5, "shift": 0.0})
DO1 = p.label
p = an.add(ctx.scene, {"kind": "ordinate", "a": pn.point_ref(o1, Bo), "b": pn.point_ref(o0, Bo), "frame": ofr,
                       "mode": "v", "off": 0.5, "shift": 0.0})
DO2 = p.label
p = an.add(ctx.scene, {"kind": "ordinate", "a": pn.point_ref(o0, Bo), "b": pn.point_ref(o1, Bo), "frame": ofr,
                       "mode": "h", "off": -0.5, "shift": 0.0})
DO3 = p.label
check("Ordinate X of the far corner from the near one: 2", T(DO1) == ("2 m", False), T(DO1))
check("... its Y: 1.5", T(DO2) == ("1.5 m", False), T(DO2))
check("... the other way round: -2 (signed)", T(DO3)[0] in ("-2 m", "−2 m"), T(DO3))
check("a field reads the ordinate", close(V(DO1), 2.0))
Bo.rotation_euler = (0.0, 0.0, math.radians(90)); ctx.view_layer.update()
check("the box turned 90°: still X 2 / Y 1.5 in its own frame", T(DO1)[0] == "2 m" and T(DO2)[0] == "1.5 m",
      (T(DO1), T(DO2)))
Bo.rotation_euler = (0.0, 0.0, 0.0); ctx.view_layer.update()

# --- deviation: pure -------------------------------------------------------------------------------------------
j, dmax, davg, dpos, dneg = an.deviation_stats([0.1, -0.3, 0.2])
check("deviation stats: largest |d| 0.3 at 1, mean 0.2, +0.2 / -0.3", j == 1 and close(dmax, 0.3) and close(davg, 0.2)
      and close(dpos, 0.2) and close(dneg, 0.3))
Pd = np.array([[0, 0, 0], [1, 0, 0.0]]); Qd = np.array([[0, 0, 0.1], [1, 0, 0.3]])
Td = an.deviation_tips(Pd, Qd, [0.1, 0.3], 1.0, 5.0)
check("needles: the longest is size / 5, toward the closest point", np.allclose(Td[1], [1, 0, 1.0])
      and np.allclose(Td[0], [0, 0, 1.0 / 3]), Td)

# --- deviation: curve to curve ----------------------------------------------------------------------------------
def poly(name, pts):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for k, q in enumerate(pts):
        sp.points[k].co = (*q, 1)
    o = bpy.data.objects.new(name, cu); ctx.collection.objects.link(o); ctx.view_layer.update()
    return o, sp

Ca, _ = poly("DevA", [(0, 20, 0), (4, 20, 0)])
Cb, spb = poly("DevB", [(0, 20, 0.25), (4, 20, 0.25)])
ra = pn.element_ref(("S", Ca.name, "S0"), at=np.array([2, 20, 0]))
rb = pn.element_ref(("S", Cb.name, "S0"), at=np.array([2, 20, 0.25]))
p = an.add(ctx.scene, {"kind": "deviation", "a": ra, "b": rb, "lead": [0, 0, 0.5]})
DV1 = p.label
check("Deviation between two parallel lines: 0.25 everywhere", T(DV1) == ("Δ max 0.25 m · avg 0.25 m", False), T(DV1))
check("its samples: the pin's 200, in order (a curve)", len(an.evaluate_pin(p)["dev"]["P"]) == 200
      and an.evaluate_pin(p)["dev"]["ordered"])
spb.points.add(1)
spb.points[0].co, spb.points[1].co, spb.points[2].co = (0, 20, 0.25, 1), (2, 20, 0.75, 1), (4, 20, 0.25, 1)
ctx.view_layer.update()
xs = np.linspace(0.0, 4.0, 200)
segs = [((0, 0.25), (2, 0.75)), ((2, 0.75), (4, 0.25))]
def segd(x):
    best = 1e9
    for (x0, z0), (x1, z1) in segs:
        a_, b_ = np.array([x0, z0]), np.array([x1, z1]); q = np.array([x, 0.0])
        t = np.clip((q - a_) @ (b_ - a_) / ((b_ - a_) @ (b_ - a_)), 0, 1)
        best = min(best, float(np.linalg.norm(a_ + t * (b_ - a_) - q)))
    return best
want = max(segd(x) for x in xs)
check("the second curve bent up: the largest gap follows it (exact closest points)",
      not T(DV1)[1] and close(V(DV1), want, 1e-7), (V(DV1), want))
ev = an.evaluate_pin(p)
check("the largest is marked in the middle, its label leads from there",
      abs(ev["marks"][0][0] - 2.0) < 0.03 and np.allclose(ev["at"], ev["marks"][0] + [0, 0, 0.5]), ev["marks"])
p.comb_samples = 50
check("Samples 50: re-sampled", len(an.evaluate_pin(p)["dev"]["P"]) == 50)

# --- deviation: face to face (signed) -----------------------------------------------------------------------------
bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=0.5, height=1.0, caps=True); Ci = ctx.active_object
bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=0.52, height=1.0, caps=True); Co = ctx.active_object
for o in (Ci, Co):
    o.location = (40.0, 0.0, 0.0)
ctx.view_layer.update()
from blender_nurbs import measurepair as mp
zc = float(np.mean([v[2] for v in Ci.bound_box]))
def side(o, r):
    fs = mp.world_brep(o).faces()
    return min(range(len(fs)), key=lambda k: fs[k].closest_point((40.0 + r, 0.0, zc))[1])
fi, fo = side(Ci, 0.5), side(Co, 0.52)
ri = pn.element_ref(("F", Ci.name, fi), at=np.array([40.5, 0, zc]))
ro = pn.element_ref(("F", Co.name, fo), at=np.array([40.52, 0, zc]))
p = an.add(ctx.scene, {"kind": "deviation", "a": ri, "b": ro, "lead": [0, 0, 0.5]})
DV2 = p.label
ev = an.evaluate_pin(p)
check("inner cylinder face to outer: 0.02, inside it (signed -)", close(V(DV2), 0.02, 1e-7)
      and ev["dev"]["signed"] and float(ev["dev"]["d"].max()) < 0, (T(DV2), ev["dev"]["d"][:3]))
check("... about 200 samples on the face grid", 150 <= len(ev["dev"]["P"]) <= 225, len(ev["dev"]["P"]))
p = an.add(ctx.scene, {"kind": "deviation", "a": ro, "b": ri, "lead": [0, 0, 0.5]})
DV3 = p.label
ev = an.evaluate_pin(p)
check("outer to inner: 0.02 outside it (signed +)", close(V(DV3), 0.02, 1e-7) and float(ev["dev"]["d"].min()) > 0,
      T(DV3))

# --- deviation: a scan (mesh) against a face, and a face against the scan ------------------------------------------
fs = store.get_brep(Bo).faces()
top = min(range(len(fs)), key=lambda k: fs[k].closest_point((0.0, 0.0, float(bhi[2])))[1])
rt = pn.element_ref(("F", Bo.name, top), at=np.array([30.0, 0, bhi[2]]))
bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=1.0, location=(30.0, 0.0, float(bhi[2]) + 0.1))
Sm = ctx.active_object
p = an.add(ctx.scene, {"kind": "deviation", "a": an.obj_ref(Sm), "b": rt, "lead": [0, 0, 0.5]})
DV4 = p.label
ev = an.evaluate_pin(p)
check("a scan 0.1 above the box's top face: 0.1, outside (+)", close(V(DV4), 0.1, 1e-6)
      and float(ev["dev"]["d"].min()) > 0, T(DV4))
Sm.data.vertices[len(Sm.data.vertices) // 2].co.z += 0.3
Sm.data.update(); ctx.view_layer.update()
ev = an.evaluate_pin(p)
check("one scan point lifted 0.3: the largest is 0.4 there", close(V(DV4), 0.4, 1e-6)
      and np.allclose(ev["marks"][0], np.array(Sm.matrix_world) [:3, :3] @ np.array(Sm.data.vertices[len(Sm.data.vertices) // 2].co)
                      + np.array(Sm.matrix_world)[:3, 3], atol=1e-6), (T(DV4), ev["marks"]))
bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=6.0, location=(30.0, 0.0, float(bhi[2]) + 0.1))
Sb = ctx.active_object
p = an.add(ctx.scene, {"kind": "deviation", "a": rt, "b": an.obj_ref(Sb), "lead": [0, 0, 0.5]})
DV5 = p.label
ev = an.evaluate_pin(p)
check("the top face against a wide scan above it: 0.1, below the scan (-)", close(V(DV5), 0.1, 1e-6)
      and float(ev["dev"]["d"].max()) < 0, T(DV5))
bpy.data.objects.remove(Sb); ctx.view_layer.update()
check("the scan deleted: stale", T(DV5)[1], T(DV5))

# --- a Name dragged off its point; anchors moved (re-attached) ------------------------------------------------
from blender_nurbs import measurepair as mp
bpy.ops.nproto.add_primitive(kind="BOX", width=2, depth=1.5, height=1); Bn = ctx.active_object
bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=0.5, height=1.0, caps=True); Cn = ctx.active_object
bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=0.3, height=1.0, caps=True); Cs = ctx.active_object
nb = np.array([list(v) for v in Bn.bound_box]); nlo, nhi = nb.min(0), nb.max(0)
Bn.location = (80.0, 0, 0); Cn.location = (84.0, 0, 0); Cs.location = (86.0, 0, 0); ctx.view_layer.update()
W = lambda o, q: np.array(o.matrix_world) [:3, :3] @ np.asarray(q, float) + np.array(o.matrix_world)[:3, 3]
pd = an.add(ctx.scene, {"kind": "dot", "a": pn.point_ref(W(Bn, nhi), Bn), "lead": [0.5, 0.0, 0.5]}, text="{name}")
ev = an.evaluate_pin(pd)
check("a Name dragged off its point: the label there, a thin leader back, no arrow",
      np.allclose(ev["at"], W(Bn, nhi) + [0.5, 0, 0.5]) and len(ev["lines"]) == 1 and not ev["arrows"]
      and np.allclose(ev["lines"][0][1], W(Bn, nhi)) and ev.get("dot"), ev)
pd0 = an.add(ctx.scene, {"kind": "dot", "a": pn.point_ref(W(Bn, nlo), Bn)}, text="old")
ev = an.evaluate_pin(pd0)
check("... one without a lead (older files) sits on its point", np.allclose(ev["at"], W(Bn, nlo)) and not ev["lines"])
Bn.location = (80.0, 0, 1.0); ctx.view_layer.update()
check("... and follows its object", np.allclose(an.evaluate_pin(pd)["at"], W(Bn, nhi) + [0.5, 0, 0.5]))
Bn.location = (80.0, 0, 0); ctx.view_layer.update()

c0n, c1n, c2n = W(Bn, [nlo[0], nlo[1], nhi[2]]), W(Bn, [nhi[0], nlo[1], nhi[2]]), W(Bn, [nhi[0], nhi[1], nhi[2]])
d = {"kind": "linear", "a": pn.point_ref(c0n, Bn), "b": pn.point_ref(c1n, Bn),
     "frame": {"obj": Bn.name, "x": [1.0, 0, 0], "y": [0, 1.0, 0]}, "mode": "aligned", "off": 0.3}
ref, why = an.anchor_ref(d, "b", ("point", c2n), mp.point_el(c2n), Bn)
nd = an.retarget(d, "b", ref)
check("Linear: its second anchor moved to the far corner: 2.5 (aligned), the first kept",
      nd is not None and close(an.evaluate(nd)["value"], 2.5) and nd["a"] == d["a"] and nd["off"] == 0.3, nd)
ref, why = an.anchor_ref(d, "b", ("point", c0n), mp.point_el(c0n), Bn)
check("... onto the first one's point: refused (nothing to measure)", an.retarget(d, "b", ref) is None)
es = store.get_brep(Bn).edges()
e_side = min(range(len(es)), key=lambda k: es[k].closest_point((float(nhi[0]), 0.0, float(nhi[2])))[2])
Pe = W(Bn, [nhi[0], 0.3, nhi[2]])
ref, why = an.anchor_ref(d, "a", ("L", ("L", Bn.name, f"E{e_side}"), Pe), mp.edge_el(Bn, e_side), None)
check("... a point on an edge: that point, kept on the box", ref["t"] == "point" and ref["obj"] == Bn.name
      and np.allclose(pn._to_world(Bn, ref["co"]), Pe), ref)

ce = store.get_brep(Cn).edges()
rim = min(range(len(ce)), key=lambda k: ce[k].closest_point((0.5, 0.0, 0.5))[2])
se = store.get_brep(Cs).edges()
rim2 = min(range(len(se)), key=lambda k: se[k].closest_point((0.3, 0.0, 0.5))[2])
dr = {"kind": "radius", "a": pn.element_ref(("E", Cn.name, rim), at=W(Cn, [0.5, 0, 0.5])), "lead": [0.4, 0, 0.4]}
check("Radius on the r 0.5 rim", close(an.evaluate(dr)["value"], 0.5, 1e-6))
ref, why = an.anchor_ref(dr, "a", ("L", ("L", Bn.name, f"E{e_side}"), Pe), mp.edge_el(Bn, e_side), None)
check("... moved onto a straight edge: refused, says why", ref is None and why.startswith("Radius"), why)
ref, why = an.anchor_ref(dr, "a", ("point", Pe), mp.point_el(Pe), Bn)
check("... onto a plain point: refused", ref is None)
P2 = W(Cs, [0.3, 0, 0.5])
ref, why = an.anchor_ref(dr, "a", ("L", ("L", Cs.name, f"E{rim2}"), P2), mp.edge_el(Cs, rim2), None)
nd = an.retarget(dr, "a", ref)
check("... onto the other cylinder's rim: R 0.3 now, its lead kept", nd is not None
      and close(an.evaluate(nd)["value"], 0.3, 1e-6) and nd["lead"] == dr["lead"], nd and an.evaluate(nd)["value"])

fs = store.get_brep(Bn).faces()
ftop = min(range(len(fs)), key=lambda k: fs[k].closest_point((0.0, 0.0, float(nhi[2])))[1])
fside = min(range(len(fs)), key=lambda k: fs[k].closest_point((float(nhi[0]), 0.0, 0.0))[1])
da = {"kind": "area", "a": pn.element_ref(("F", Bn.name, ftop), at=W(Bn, [0, 0, nhi[2]])), "lead": [0.3, 0.3, 0.3]}
check("Area of the top: 3", close(an.evaluate(da)["value"], 3.0, 1e-6))
Ps = W(Bn, [nhi[0], 0, 0])
ref, why = an.anchor_ref(da, "a", ("F", ("F", Bn.name, fside), Ps), mp.face_el(Bn, fside), None)
check("... moved onto the 1.5 x 1 side face: 1.5", close(an.evaluate(an.retarget(da, "a", ref))["value"], 1.5, 1e-6))
ref, why = an.anchor_ref(da, "a", ("L", ("L", Bn.name, f"E{e_side}"), Pe), mp.edge_el(Bn, e_side), None)
check("... onto an edge: refused", ref is None and why.startswith("Area"), why)

dv = {"kind": "volume", "a": an.obj_ref(Bn), "lead": [1.0, 0, 0]}
ref, why = an.anchor_ref(dv, "a", ("F", ("F", Cn.name, 0), W(Cn, [0, 0, 0.5])), None, None)
check("Volume moved onto the cylinder: pi r² h", close(an.evaluate(an.retarget(dv, "a", ref))["value"],
                                                        math.pi * 0.25, 1e-6), ref)
ddv = {"kind": "deviation", "a": an.obj_ref(Bn), "b": pn.element_ref(("E", Cn.name, rim), at=W(Cn, [0.5, 0, 0.5]))}
ref, why = an.anchor_ref(ddv, "a", ("L", ("L", Cn.name, f"E{rim}"), W(Cn, [-0.5, 0, 0.5])), None, None)
check("Deviation: an anchor onto the one it is measured against: refused", ref is None and "Deviation" in why, why)

dp = {"kind": "angle", "a": pn.point_ref(c0n, Bn), "b": pn.point_ref(c1n, Bn), "c": pn.point_ref(c2n, Bn), "off": 0.3}
ref, why = an.anchor_ref(dp, "c", ("point", W(Bn, [nlo[0], nlo[1], nlo[2]])), None, Bn)
check("Angle of three points: the third moved to the corner below the first: 90°",
      close(an.evaluate(an.retarget(dp, "c", ref))["value"], 90.0, 1e-9))

pa_ = an.add(ctx.scene, da)
ra = dict(da["a"], i=999)
an.set_data(pa_, dict(da, a=ra))
check("a face index that is gone: its handle where it was", np.allclose(an.handle_point(ra), W(Bn, [0, 0, nhi[2]])),
      an.handle_point(ra))
gone = pn.point_ref(c0n, Cs)
pg = an.add(ctx.scene, dict(d, a=dict(gone)))
bpy.data.objects.remove(Cs); ctx.view_layer.update()
check("its object deleted: stale, no handle for that anchor", pn.text(ctx, pg)[1] and an.handle_point(gone) is None
      and an.handle_point(d["b"]) is not None)
ref, why = an.anchor_ref(d, "a", ("point", c2n), None, Bn)
an.set_data(pg, an.retarget(pn._data(pg), "a", ref))
check("re-attached to the box: measures again", not pn.text(ctx, pg)[1] and close(an.pin_value(pg), 1.5), pn.text(ctx, pg))

# --- collections, visibility, select by type ---------------------------------------------------------------------
from blender_nurbs import annotmanage as am
sc = ctx.scene
Parts = bpy.data.collections.new("Parts"); sc.collection.children.link(Parts)
Sub = bpy.data.collections.new("Sub"); Parts.children.link(Sub)
bpy.ops.mesh.primitive_cube_add(location=(60.0, 0, 0)); Cu = ctx.active_object
for c_ in list(Cu.users_collection):
    c_.objects.unlink(Cu)
Sub.objects.link(Cu)
pa = an.add(sc, {"kind": "note", "a": pn.point_ref([60.0, 0, 1], Cu), "lead": [0, 0, 1]}, text="lid")
NA = pa.label
pb = an.add(sc, {"kind": "linear", "a": pn.point_ref([59.0, -1, 1], Cu), "b": pn.point_ref([61.0, -1, 1], Cu),
                 "frame": {"obj": Cu.name, "x": [1.0, 0, 0], "y": [0, 1.0, 0]}, "mode": "h", "off": -0.3})
DA = pb.label
pr = pn.add(sc, pn.point_ref([60.0, 0, 1], Cu), pn.point_ref([60.0, 0, -1], Cu))
MA = pr.label
pc = pn.add(sc, pn.element_ref(("S", Ca.name, "S0")), comb=True)
CA = pc.label
P_ = lambda lab: next(q for q in sc.nproto_pins if q.label == lab)
check("a new annotation goes in its object's collection (Sub)", P_(NA).collection == Sub and P_(DA).collection == Sub
      and P_(MA).collection == Sub, [P_(x).collection for x in (NA, DA, MA)])
check("... a dimension on the box: the box's collection", P_(D1).collection in Bx.users_collection
      or P_(D1).collection is None, P_(D1).collection)
vis = lambda lab: am.shown(P_(lab), view_layer=ctx.view_layer)
check("all shown at first", vis(NA) and vis(DA) and vis(D1))
Sub.nproto_annot_show = False
check("Sub's Annotations eye off: its annotations hidden, the cube not",
      not vis(NA) and not vis(DA) and vis(D1) and not Cu.hide_get() and Cu.visible_get())
Sub.nproto_annot_show = True
Parts.nproto_annot_show = False
check("the parent's eye off: hidden too (inherited)", not vis(NA) and vis(D1))
Parts.nproto_annot_show = True
lc = ctx.view_layer.layer_collection.children["Parts"].children["Sub"]
lc.hide_viewport = True
check("Sub hidden in the Outliner: its annotations go with its objects", not vis(NA) and not vis(DA))
lc.hide_viewport = False
ctx.view_layer.layer_collection.children["Parts"].exclude = True
check("Parts excluded from the view layer: hidden", not vis(NA))
ctx.view_layer.layer_collection.children["Parts"].exclude = False
lc = ctx.view_layer.layer_collection.children["Parts"].children["Sub"]
check("back on: shown", vis(NA) and vis(DA))

n_dims = sum(1 for q in sc.nproto_pins if am.pin_type(q) in an.DIM_KINDS)
bpy.ops.nproto.annot_select(type="DIMENSIONS")
sel = [q.label for q in sc.nproto_pins if q.select]
check("Select Dimensions: every dimension, nothing else", len(sel) == n_dims and DA in sel and NA not in sel
      and MA not in sel, sel)
bpy.ops.nproto.annot_select(type="NOTE", extend=True)
check("Notes added (Extend)", P_(NA).select and P_(DA).select)
bpy.ops.nproto.annot_select(type="LINEAR")
sel = [q.label for q in sc.nproto_pins if q.select]
check("Select Linear: only linear dimensions", sel and all(am.pin_type(P_(x)) == "linear" for x in sel)
      and D1 in sel and DA in sel and NA not in sel, sel)
bpy.ops.nproto.annot_select(type="READING")
check("Select Measurements: the plain reading", [q.label for q in sc.nproto_pins if q.select] == [MA])
bpy.ops.nproto.annot_select(type="COMB")
check("Select Combs", [q.label for q in sc.nproto_pins if q.select] == [CA])
bpy.ops.nproto.annot_select(type="STALE")
st_ = [q.label for q in sc.nproto_pins if q.select]
check("Select Stale: the deviation on the deleted scan", DV5 in st_ and D1 not in st_, st_)
Sub.nproto_annot_show = False
bpy.ops.nproto.annot_select(type="ALL")
check("Select All skips hidden ones", not P_(NA).select and not P_(DA).select and P_(D1).select)
bpy.ops.nproto.annot_select(type="ALL", skip_hidden=False)
check("... unless Skip Hidden is off", P_(NA).select and P_(DA).select)
bpy.ops.nproto.annot_select(type="ALL", skip_hidden=False)
n0 = len(sc.nproto_pins)
bpy.ops.nproto.annot_edit(action="DELETE")
check("Delete skips hidden: Sub's three stay, the rest go", n0 > 3 and
      [q.label for q in sc.nproto_pins] == [NA, DA, MA], [q.label for q in sc.nproto_pins])
bpy.ops.ed.undo_push(message="test")
Sub.nproto_annot_show = True
am.click(sc, pn._data(P_(NA))["id"])
check("a click selects one alone", [q.label for q in sc.nproto_pins if q.select] == [NA])
am.click(sc, pn._data(P_(DA))["id"], extend=True)
check("Shift adds", P_(NA).select and P_(DA).select)
am.click(sc, pn._data(P_(NA))["id"], extend=True)
check("Shift again takes it away", not P_(NA).select and P_(DA).select)
bpy.ops.nproto.annot_edit(action="HIDE")
check("Hide: its eye off, deselected, not shown", not P_(DA).visible and not P_(DA).select and not vis(DA))
bpy.ops.nproto.annot_edit(action="REVEAL")
check("Show All: back, and selected", P_(DA).visible and P_(DA).select and vis(DA))
Other = bpy.data.collections.new("Drawing"); sc.collection.children.link(Other)
bpy.ops.nproto.annot_move(collection="Drawing")
check("Move to Collection: it follows that one now", P_(DA).collection == Other and vis(DA))
Other.nproto_annot_show = False
check("... hidden with it, the note in Sub still shown", not vis(DA) and vis(NA))
Other.nproto_annot_show = True
bpy.ops.nproto.annot_move(collection="")
check("... and to the Scene Collection: always shown", P_(DA).collection is None and vis(DA))
P_(DA).collection = Other
P_(DA).select = False
P_(NA).select = True
lines = pn.copy_lines(ctx)
check("Copy with a selection: only the selected", len(lines) == 1 and lines[0].startswith(NA + ":"), lines)
gs = am.groups(sc)
check("the panel groups them by collection", [(c.name, [q.label for _, q in it]) for c, it in gs]
      == [("Sub", [NA, MA]), ("Drawing", [DA])], [(c.name if c else "", len(it)) for c, it in gs])

# --- saved with the file -------------------------------------------------------------------------------------
path = os.path.join(tempfile.mkdtemp(), "annot.blend")
bpy.ops.wm.save_as_mainfile(filepath=path)
want = [(q.label, pn.text(ctx, q)[0]) for q in ctx.scene.nproto_pins if not pn.text(ctx, q)[1]]
bpy.ops.wm.open_mainfile(filepath=path)
ctx = bpy.context
got = [(q.label, pn.text(ctx, q)[0]) for q in ctx.scene.nproto_pins if not pn.text(ctx, q)[1]]
check("saved and opened: the same annotations and texts", got == want, (got, want))
check("styles saved", [s.name for s in ctx.scene.nproto_annot_styles] == ["Default", "Engineering"])
sv = {q.label: (q.collection.name if q.collection else "", q.select) for q in ctx.scene.nproto_pins}
check("collections and selection saved", sv.get(NA) == ("Sub", True) and sv.get(DA) == ("Drawing", False), sv)
check("a collection's Annotations eye saved", bpy.data.collections["Sub"].nproto_annot_show is True)

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
