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

# --- saved with the file -------------------------------------------------------------------------------------
path = os.path.join(tempfile.mkdtemp(), "annot.blend")
bpy.ops.wm.save_as_mainfile(filepath=path)
want = [(q.label, pn.text(ctx, q)[0]) for q in ctx.scene.nproto_pins if not pn.text(ctx, q)[1]]
bpy.ops.wm.open_mainfile(filepath=path)
ctx = bpy.context
got = [(q.label, pn.text(ctx, q)[0]) for q in ctx.scene.nproto_pins if not pn.text(ctx, q)[1]]
check("saved and opened: the same annotations and texts", got == want, (got, want))
check("styles saved", [s.name for s in ctx.scene.nproto_annot_styles] == ["Default", "Engineering"])

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
