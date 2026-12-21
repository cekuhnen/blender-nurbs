"""Constrained Sketch on objects (sketch.py, sketchui.py): Constrain on / off,
curves read as a sketch, the relations kept from exact geometry, drawing into
a sketch, relations between picked things, the Phase 1 dimensions driving it,
hand-moved points, the overlay's data, and what a file load drops:
    python3 tools/run_headless.py tests/test_sketchui.py
(The Sketch tool itself, with the mouse: tests/test_sketch_gui.py.)"""
import json, math, os, sys

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import (annotate as an, drawtools as dt, features, fileload, history, measurepin as pn,
                           sketch as sko, sketchui as su, workplanes)
from blender_nurbs.primitives import _add_spline, exact_arc_spec, exact_circle_spec, spec
from blender_nurbs.sketchsolve import Sketch, SketchError

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
close = lambda a, b, tol=1e-9: bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0.0, atol=tol))


def wipe():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    ctx.scene.nproto_pins.clear()
    st = ctx.scene.nproto_workplanes
    st.planes.clear()
    st.active = -1


def curve_obj(specs, name="c", loc=(0, 0, 0), rot=(0, 0, 0)):
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    o = bpy.data.objects.new(name, cu)
    ctx.collection.objects.link(o)
    for sp in specs:
        _add_spline(cu, sp)
    o.location, o.rotation_euler = loc, rot
    ctx.view_layer.update()
    return o


def select(*objs):
    for x in ctx.selected_objects:
        x.select_set(False)
    for o in objs:
        o.select_set(True)
    ctx.view_layer.objects.active = objs[0] if objs else None


def kinds(obj):
    return sorted(r["t"] for r in sko.load(obj).relations)


def pts(obj):
    sk = sko.load(obj)
    return sorted({(round(p[0], 9), round(p[1], 9)) for p in sk.points.values()})


rect_spec = lambda w=4, h=2: spec([(0, 0, 0), (w, 0, 0), (w, h, 0), (0, h, 0)], order=2, cyclic=True, endpoint=False)
P3 = lambda *v: np.array(v, float)


def slot_spec():
    A, B, C, D = P3(0, 0, 0), P3(4, 0, 0), P3(4, 2, 0), P3(0, 2, 0)
    return dt.segments_spec([(A, B, None), (B, C, P3(5, 1, 0)), (C, D, None), (D, A, P3(-1, 1, 0))])


def moved_spec(sp, dx, dy):
    return dict(sp, points=[(p[0] + dx, p[1] + dy) + tuple(p[2:]) for p in sp["points"]])


class Op:
    said = []
    def report(self, kind, text):
        Op.said.append((kind, text))


# --- Constrain on existing curves: what they are read as ----------------------------------------------
wipe()
R = curve_obj([rect_spec()], "rect")
select(R)
r = bpy.ops.nproto.sketch_constrain()
sk = sko.load(R)
check("Constrain on a rectangle polyline: 4 lines, horizontal / vertical kept, 4 freedoms",
      r == {'FINISHED'} and sko.is_sketch(R) and sorted(c["t"] for c in sk.curves.values()) == ["line"] * 4
      and kinds(R) == ["horizontal", "horizontal", "vertical", "vertical"] and su.status(R)[0] == "4 DOF",
      (kinds(R), su.status(R)))
check("... the spline is as it was (one closed polyline of 4 points)", len(R.data.splines) == 1
      and len(R.data.splines[0].points) == 4 and R.data.splines[0].use_cyclic_u and R.data.splines[0].order_u == 2)
check("... and the sketch is the current one (active, selected)", su.current(ctx) is R and close(su.active_frame(ctx)[3], (0, 0, 1)))

S = curve_obj([slot_spec()], "slot", loc=(1, 2, 3), rot=(0.4, 0.3, 0.2))
M0 = np.array(S.matrix_world)
select(S)
bpy.ops.nproto.sketch_constrain()
sk = sko.load(S)
check("a slot (two lines, two arcs) on a turned object: lines and arcs, tangent where they meet, in its own frame",
      sorted(c["t"] for c in sk.curves.values()) == ["arc", "arc", "line", "line"]
      and kinds(S) == ["horizontal", "horizontal", "tangent", "tangent", "tangent", "tangent"]
      and close(np.array(S.matrix_world), M0, 1e-6) and su.status(S)[0] == "4 DOF", (kinds(S), su.status(S)))
check("... its spline keeps its 12 points, closed", len(S.data.splines) == 1 and len(S.data.splines[0].points) == 12
      and S.data.splines[0].use_cyclic_u)
check("... the arcs' radius read exactly (1, not a single-precision 0.99999997)",
      all(c["r"] == 1.0 for c in sk.curves.values() if c["t"] == "arc"), [c.get("r") for c in sk.curves.values()])

C = curve_obj([exact_circle_spec(1.5)], "circ", loc=(2, 0, 0))
select(C)
bpy.ops.nproto.sketch_constrain()
sk = sko.load(C)
check("an exact circle: a circle of radius 1.5 about the origin, 3 freedoms", [c["t"] for c in sk.curves.values()] == ["circle"]
      and next(iter(sk.curves.values()))["r"] == 1.5 and close(next(iter(sk.points.values())), (0, 0), 1e-12)
      and su.status(C)[0] == "3 DOF", (sk.curves, sk.points))

A = curve_obj([exact_arc_spec(2.0, 200.0)], "arc")
select(A)
bpy.ops.nproto.sketch_constrain()
sk = sko.load(A)
arc = next(c for c in sk.curves.values())
check("an exact arc of 200 degrees (3 pieces): one arc, radius 2, sweep 200", arc["t"] == "arc" and abs(arc["r"] - 2.0) < 1e-6
      and abs(math.degrees(sk.sweep(next(iter(sk.curves)))) - 200.0) < 1e-4, (arc, len(sk.curves)))

F = curve_obj([spec([(0, 0, 0), (1, 2, 0), (3, 2, 0), (4, 0, 0)], order=4, endpoint=True)], "free")
select(F)
r = bpy.ops.nproto.sketch_constrain()
sk = sko.load(F) if sko.is_sketch(F) else None
check("a free-form curve joins the sketch as it is: its 4 CVs are the sketch's points, 8 freedoms",
      r == {'FINISHED'} and sk is not None and [c["t"] for c in sk.curves.values()] == ["spline"]
      and len(next(iter(sk.curves.values()))["p"]) == 4 and su.status(F)[0] == "8 DOF"
      and len(F.data.splines) == 1 and len(F.data.splines[0].points) == 4 and F.data.splines[0].order_u == 4, su.status(F))
B = curve_obj([spec([(0, 0, 0), (1, 2, 0), (3, 2, 0)], order=3, endpoint=True)], "bez")
B.data.splines.clear()
bz = B.data.splines.new('BEZIER')
bz.bezier_points.add(1)
select(B)
r = bpy.ops.nproto.sketch_constrain()
check("a Bezier (handle) spline is refused, and left alone", r == {'CANCELLED'} and not sko.is_sketch(B))
N = curve_obj([spec([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0.5)], order=2, endpoint=True)], "bent")
select(N)
r = bpy.ops.nproto.sketch_constrain()
check("a polyline that leaves its plane is refused", r == {'CANCELLED'} and not sko.is_sketch(N))

# a tilted polyline whose object frame does not hold it: the sketch gets the curve's own plane
wipe()
T = curve_obj([spec([(0, 0, 0), (2, 0, 2), (2, 3, 2), (0, 3, 0)], order=2, cyclic=True, endpoint=False)], "tilt", loc=(1, 1, 1))
W0 = [np.array(T.matrix_world) @ np.array([*p.co[:3], 1.0]) for p in T.data.splines[0].points]
select(T)
bpy.ops.nproto.sketch_constrain()
W1 = [np.array(T.matrix_world) @ np.array([*p.co[:3], 1.0]) for p in T.data.splines[0].points]
check("a tilted rectangle: re-seated on its own plane, the curve stays where it was in the world",
      sko.is_sketch(T) and close(W0, W1, 1e-5) and max(abs(p.co[2]) for p in T.data.splines[0].points) < 1e-6
      and abs(np.array(T.matrix_world)[:3, 2] @ np.array([1, 0, -1]) / math.sqrt(2)) > 1 - 1e-6, np.array(T.matrix_world)[:3, 2])
check("... its sides square to each other are kept (not level in this frame: perpendicular)",
      "perpendicular" in kinds(T) or kinds(T).count("horizontal") + kinds(T).count("vertical") == 4, kinds(T))

# on the active work plane: its frame is the sketch's
wipe()
fr = workplanes.frame_from_axes if hasattr(workplanes, "frame_from_axes") else None
wp = workplanes.add_plane(ctx.scene, "WP", (np.array([5.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), np.array([1.0, 0, 0])))
L1 = curve_obj([spec([(5, 1, 1), (5, 3, 1)], order=2, endpoint=True)], "l1")
L2 = curve_obj([spec([(5, 3, 1), (5, 3, 4)], order=2, endpoint=True)], "l2")
select(L1, L2)
r = bpy.ops.nproto.sketch_constrain()
host = ctx.view_layer.objects.active
check("two line objects on the active work plane: one sketch in the plane's frame, the other object gone",
      r == {'FINISHED'} and len(bpy.data.objects) == 1 and sko.is_sketch(host)
      and close(np.array(host.matrix_world)[:3, 3], (5, 0, 0), 1e-6) and close(np.array(host.matrix_world)[:3, 2], (1, 0, 0), 1e-6),
      [o.name for o in bpy.data.objects])
check("... joined where they met, level and upright along the plane's axes, one polyline",
      kinds(host) == ["coincident", "horizontal", "vertical"] and len(host.data.splines) == 1
      and len(host.data.splines[0].points) == 3 and pts(host) == [(1, 1), (3, 1), (3, 4)], (kinds(host), pts(host)))

# nothing selected: an empty sketch on the work plane
select()
r = bpy.ops.nproto.sketch_constrain()
E = ctx.view_layer.objects.active
check("Constrain on nothing: an empty sketch on the work plane, active", r == {'FINISHED'} and sko.is_sketch(E) and E is not host
      and len(E.data.splines) == 0 and close(np.array(E.matrix_world)[:3, 2], (1, 0, 0), 1e-6) and su.status(E)[0] == "Fully defined")

# --- drawing into the sketch: the snaps kept --------------------------------------------------------------
wipe()
select()
bpy.ops.nproto.sketch_constrain()
K = ctx.view_layer.objects.active
W = lambda u, v: sko.to_world(K, (u, v))
seg = lambda a, b, m=None: (W(*a), W(*b), None if m is None else W(*m))
Op.said = []
took = su.take_lines(ctx, Op(), [seg((0, 0), (4, 0)), seg((4, 0), (4, 2)), seg((4, 2), (0, 2)), seg((0, 2), (0, 0))])
check("a rectangle drawn from the origin: taken into the sketch, closed, one spline", took and len(K.data.splines) == 1
      and K.data.splines[0].use_cyclic_u and len(sko.load(K).points) == 4, Op.said)
check("... kept: on the origin, horizontal x 2, vertical x 2 (nothing twice)",
      kinds(K) == ["coincident", "horizontal", "horizontal", "vertical", "vertical"] and su.status(K)[0] == "2 DOF", kinds(K))
n0 = len(sko.load(K).relations)
su.take_lines(ctx, Op(), [seg((4, 1), (6, 1)), seg((6, 1), (6, 3), None)])
sk = sko.load(K)
new = sk.relations[n0:]
check("a line from the middle of a side: Midpoint kept, level and upright",
      sorted(r["t"] for r in new) == ["horizontal", "midpoint", "vertical"], [(r["t"], r["on"]) for r in new])
n0 = len(sk.relations)
# an arc leaving the last line tangentially (as Draw Line's R makes it)
mid = dt.tangent_arc(W(6, 3), np.array(K.matrix_world)[:3, 1], W(8, 5))
su.take_lines(ctx, Op(), [(W(6, 3), W(8, 5), mid)])
sk = sko.load(K)
check("a tangent arc from the line's end: joined and Tangent kept", sorted(r["t"] for r in sk.relations[n0:]) == ["coincident", "tangent"],
      [(r["t"], r["on"]) for r in sk.relations[n0:]])
n0 = len(sk.relations)
su.take_lines(ctx, Op(), [seg((2, 5), (3, 6.5))], locks=["A"])           # (drawn parallel to nothing: no relation)
su.take_lines(ctx, Op(), [seg((0, 5), (1, 6.5))], locks=["A"])           # parallel to the last, by the A lock
sk = sko.load(K)
check("A (parallel to a line): Parallel kept between lines that do not touch",
      [r["t"] for r in sk.relations[n0:]] == ["parallel"], [(r["t"], r["on"]) for r in sk.relations[n0:]])
n0 = len(sk.relations)
su.take_lines(ctx, Op(), [seg((-3, 5), (-2, 6.5))])                      # the same direction with no lock: free
check("... without the lock the same direction keeps nothing", len(sko.load(K).relations) == n0)
n0 = len(sko.load(K).relations)
c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
su.take_lines(ctx, Op(), [seg((10, 0), (10 + 2 * c30, 2 * s30))])          # Shift: 30 degrees from X
su.take_lines(ctx, Op(), [seg((10, 3), (10 - 2 * s30, 3 - 2 * c30))])      # 240 degrees: 60 from X, the other way round
su.take_lines(ctx, Op(), [seg((10, 5), (11.9, 5.7))])                      # no step: nothing
sk = sko.load(K)
angs = [r for r in sk.relations[n0:]]
check("lines drawn at whole 15 degree steps (Shift) keep their angle to the sketch's X: 30 and 60; any other angle nothing",
      [(r["t"], r["on"][0], r["value"]) for r in angs] == [("angle", "X", 30.0), ("angle", "X", 60.0)]
      and all(abs(sk.measure(r["id"]) - r["value"]) < 1e-9 for r in angs), [(r["t"], r["on"], r.get("value")) for r in angs])
lab = [s_[1] for s_ in su.glyph_sites(sk) if s_[0] == angs[0]["id"]]
check("... shown as a glyph with its value (30 degrees)", lab == ["30\u00b0"], lab)
far = sk.curves[angs[0]["on"][1]]["p"][1]
sko.drag(K, {far: W(13.0, 0.2)})
sk = sko.load(K)
a_, b_ = (sk.pos(q) for q in sk.curves[angs[0]["on"][1]]["p"])
check("... dragged by its end: the line keeps its 30 degrees",
      abs(math.degrees(math.atan2((b_ - a_)[1], (b_ - a_)[0])) - 30.0) < 1e-8, b_ - a_)
K.data.nproto_sketch_auto = False
n0 = len(sko.load(K).relations)
su.take_lines(ctx, Op(), [seg((0, 2), (0, 4)), seg((0, 4), (2, 4))])
sk = sko.load(K)
check("Relations from Snaps off: only the joined end is kept", [r["t"] for r in sk.relations[n0:]] == ["coincident"],
      [(r["t"], r["on"]) for r in sk.relations[n0:]])
K.data.nproto_sketch_auto = True
Op.said = []
off = su.take_lines(ctx, Op(), [(W(0, 0) + np.array([0, 0, 1.0]), W(1, 0) + np.array([0, 0, 1.0]), None)])
check("a line off the sketch's plane is not taken (it becomes a free curve)", off is False and "free curve" in Op.said[-1][1], Op.said)
rep = su.reading(K)["rep"]
check("the sketch holds: nothing redundant or conflicting after all that", rep["ok"] and not rep["redundant"], rep["problems"])

# --- relations between picked things ------------------------------------------------------------------------
wipe()
R = curve_obj([spec([(0, 0, 0), (4, 0.5, 0), (3.5, 2.2, 0), (0.2, 2, 0)], order=2, cyclic=True, endpoint=False),
               moved_spec(exact_circle_spec(0.5), 2.0, 1.2)], "quad")
select(R)
bpy.ops.nproto.sketch_constrain()
sk = sko.load(R)
check("a skew quad and a circle: no relations found, 11 freedoms", kinds(R) == [] and su.status(R)[0] == "11 DOF", (kinds(R), su.status(R)))
line = lambda a, b: next(cid for cid, c in sk.curves.items() if c["t"] == "line" and
                         {tuple(np.round(sk.pos(p), 4)) for p in c["p"]} == {tuple(np.round(a, 4)), tuple(np.round(b, 4))})
pid = lambda a: next(p for p, q in sk.points.items() if close(q, a, 1e-4))
la, lb, lc, ld = line((0, 0), (4, .5)), line((4, .5), (3.5, 2.2)), line((3.5, 2.2), (.2, 2)), line((.2, 2), (0, 0))
circ = next(cid for cid, c in sk.curves.items() if c["t"] == "circle")
pick = lambda *xs: [("curve" if x in sk.curves or x in ("X", "Y") else "point", x) for x in xs]
ap = lambda *xs: su.applicable(sk, pick(*xs))
check("what applies: one line -> H, V; two lines -> parallel, perpendicular, equal; line + circle -> tangent",
      ap(la) == ["horizontal", "vertical"] and ap(la, lb) == ["horizontal", "vertical", "parallel", "perpendicular", "equal"]
      and ap(la, circ) == ["tangent"], (ap(la), ap(la, lb), ap(la, circ)))
check("... two points -> H, V, coincident; point + line -> on, midpoint; 2 points + line -> symmetric; a point -> fix",
      ap(pid((0, 0)), pid((4, .5))) == ["horizontal", "vertical", "coincident", "fix"]
      and ap(pid((0, 0)), lc) == ["coincident", "midpoint"] and ap(pid((0, 0)), pid((4, .5)), "Y") == ["symmetric"]
      and ap(pid((0, 0))) == ["fix"] and ap(la, "X") == ["parallel", "perpendicular"] and ap("X", "Y") == [],
      (ap(pid((0, 0)), pid((4, .5))), ap(pid((0, 0)), lc), ap(pid((0, 0)))))
for k, on in (("horizontal", [la]), ("vertical", [lb]), ("parallel", [la, lc]), ("perpendicular", [lc, ld]),
              ("coincident", [pid((0, 0)), "O"])):
    rep, made = su.relate(R, k, pick(*on))
check("H, V, parallel, perpendicular, on the origin: a rectangle from the origin with 2 freedoms left (+3 of the circle)",
      rep["ok"] and su.status(R)[0] == "5 DOF" and len({round(p[0], 9) for p in pts(R) if p != pts(R)[0]}) >= 2, su.status(R))
sk = sko.load(R)
rep, made = su.relate(R, "tangent", pick(la, circ))
sk = sko.load(R)
c = sk.curves[circ]
check("Tangent: the circle touches the bottom side", rep["ok"] and abs(abs(sk.pos(c["c"])[1]) - c["r"]) < 1e-10, (sk.pos(c["c"]), c["r"]))
try:
    su.relate(R, "midpoint", pick(la, lb))
    refused = False
except SketchError as exc:
    refused = "does not apply" in str(exc)
check("a relation that does not apply to the picks is refused", refused)
rep, made = su.relate(R, "horizontal", pick(lb))
st = su.status(R)
cc, pc = su._curve_colours(su.reading(R))
check("Horizontal on the upright side: kept, the sketch says Conflict and names it as the one to remove",
      not rep["ok"] and st[0] == "Conflict" and st[2] and rep["suggest"] == made[0] and cc[lb] == su.COL_BAD, (st, rep["problems"]))
sites = su.glyph_sites(sko.load(R))
check("every relation has a glyph (two-line relations one at each line)",
      {s[0] for s in sites} == {r["id"] for r in sko.load(R).relations} and len(sites) == 9,
      [(s[0], s[1]) for s in sites])
su.remove_relation(R, made[0])
cc, pc = su._curve_colours(su.reading(R))
check("removed: no conflict; free curves blue", su.status(R)[0] == "4 DOF" and cc[la] == su.COL_FREE, su.status(R))

# --- the Phase 1 dimensions drive the sketch -----------------------------------------------------------------
sk = sko.load(R)
Wp = lambda uv: sko.to_world(R, uv)
corner = sorted(pts(R))


def linear(a, b, mode, off=-0.5, world=True):
    d = {"kind": "linear", "a": pn.point_ref(Wp(a), None if world else R), "b": pn.point_ref(Wp(b), None if world else R),
         "mode": mode, "off": off, "frame": {"obj": "", "x": [1.0, 0, 0], "y": [0, 1.0, 0]}}
    return an.add(ctx.scene, d)


sk = sko.load(R)
xs, ys = sorted({p[0] for p in sk.points.values()}), sorted({p[1] for p in sk.points.values()})
w, h = max(p[0] for p in pts(R) if abs(p[1]) < 1e-9), max(p[1] for p in pts(R) if abs(p[0]) < 1e-9)
D1 = linear((0, 0), (w, 0), "h")
how1 = su.adopt(ctx, D1)
d1 = pn._data(D1)
check("a Linear dimension between two corners (snapped as world points): tied to the sketch's points, driving",
      how1 == "driving" and d1["a"].get("sk") is not None and d1["a"]["obj"] == R.name and su.drive_of(d1) is not None
      and d1["frame"]["obj"] == R.name and su.status(R)[0] == "3 DOF", (how1, d1))
D2 = linear((w, 0), (w, h), "v", 0.5)
D3 = linear((0, h), (w, h), "h", 0.5)
how2, how3 = su.adopt(ctx, D2), su.adopt(ctx, D3)
check("the height drives too; the width a second time would over-define: it stays a reference",
      how2 == "driving" and how3.startswith("a reference") and su.drive_of(pn._data(D3)) is None
      and pn._data(D3)["a"].get("sk") is not None, (how2, how3))
rep = su.set_dim(ctx, D1, "6")
check("typed 6: the width is 6, the dimension and the reference both read 6 m, the height as it was",
      rep["ok"] and pn.text(ctx, D1)[0] == "6 m" and pn.text(ctx, D3)[0] == "6 m"
      and abs(max(p[0] for p in pts(R)) - 6.0) < 1e-9 and abs(max(p[1] for p in pts(R)) - h) < 1e-9,
      (pn.text(ctx, D1), pn.text(ctx, D3), pts(R)))
rep = su.set_dim(ctx, D2, f"={D1.label}/2")
check("typed =D1/2: the height is half the width", rep["ok"] and abs(max(p[1] for p in pts(R)) - 3.0) < 1e-9, pts(R))
rep = su.set_dim(ctx, D2, "250cm")
check("typed with a unit (250cm)", abs(max(p[1] for p in pts(R)) - 2.5) < 1e-9, pts(R))
try:
    su.set_dim(ctx, D3, "9")
    msg = ""
except SketchError as exc:
    msg = str(exc)
check("a reference dimension takes no value", "reference" in msg, msg)
try:
    su.set_dim(ctx, D1, "-2")
    msg = ""
except (SketchError, ValueError) as exc:
    msg = str(exc)
check("a length must be above zero", msg != "" and abs(max(p[0] for p in pts(R)) - 6.0) < 1e-9, msg)
check("a driving dimension is drawn in its own colour, a reference in the style's", su.pin_colour(pn._data(D1)) == su.COL_DRIVE
      and su.pin_colour(pn._data(D3)) is None)

# radius and diameter on the circle
sk = sko.load(R)
c = sk.curves[circ]
onc = sk.pos(c["c"]) + c["r"] * np.array([math.cos(1.0), math.sin(1.0)])
dR = {"kind": "radius", "a": pn.element_ref(("S", R.name, f"S{next(i for i, sp in enumerate(sk.splines) if sp['kind'] == 'circle')}"),
                                              at=Wp(onc)), "lead": [0.6, 0.6, 0.0], "dia": True}
D4 = an.add(ctx.scene, dR)
how4 = su.adopt(ctx, D4)
check("a Diameter on the circle drives its radius", how4 == "driving" and sko.load(R).relation(su.drive_of(pn._data(D4))[1]["id"])["t"] == "radius", how4)
su.set_dim(ctx, D4, "3")
sk = sko.load(R)
check("typed 3 (a diameter): radius 1.5, still touching the bottom side, the label follows the circle",
      abs(sk.curves[circ]["r"] - 1.5) < 1e-10 and abs(abs(sk.pos(sk.curves[circ]["c"])[1]) - 1.5) < 1e-10
      and an.evaluate_pin(D4) is not None and abs(an.evaluate_pin(D4)["value"] - 3.0) < 1e-5,
      (sk.curves[circ], an.evaluate_pin(D4) and an.evaluate_pin(D4)["value"]))

# an arc's length drives
A2 = curve_obj([exact_arc_spec(2.0, 90.0)], "arc2", loc=(20, 0, 0))
select(A2)
bpy.ops.nproto.sketch_constrain()
DL = an.add(ctx.scene, {"kind": "length", "a": pn.element_ref(("S", A2.name, "S0"), at=sko.to_world(A2, (math.sqrt(2), math.sqrt(2)))),
                        "lead": [0.5, 0.5, 0.0]})
pin = lambda label: next(p_ for p_ in ctx.scene.nproto_pins if p_.label == label)
D1, D2, D3, D4 = (pin(x.label) if x.label else x for x in (D1, D2, D3, D4)) if all(x.label for x in (D1, D2, D3, D4)) \
    else (pin("D1"), pin("D2"), pin("D3"), pin("D4"))       # (adding a pin can move the others in memory)
howL = su.adopt(ctx, DL)
ska = sko.load(A2)
arc2 = next(iter(ska.curves))
for q in (ska.curves[arc2]["c"], ska.curves[arc2]["s"]):
    su.relate(A2, "fix", [("point", q)])
if howL == "driving":
    su.set_dim(ctx, DL, "4")
    ska = sko.load(A2)
    check("a Length dimension on an arc drives its length: 4 m on radius 2 is a sweep of 2 radians",
          abs(ska.sweep(arc2) - 2.0) < 1e-9 and abs(ska.curves[arc2]["r"] - 2.0) < 1e-9 and pn.text(ctx, DL)[0].startswith("L 4"),
          (ska.sweep(arc2), pn.text(ctx, DL)))
else:
    check("a Length dimension on an arc drives", False, howL)
select(R)

# the sketch turned and moved: nothing re-solves, the dimensions read the same and still drive
raw = R.data[sko.PROP]
R.rotation_euler = (0.5, -0.3, 1.1)
R.location = (3, -2, 1)
ctx.view_layer.update()
check("the object turned and moved: the record is untouched, the dimensions read the same",
      R.data[sko.PROP] == raw and pn.text(ctx, D1)[0] == "6 m" and pn.text(ctx, D2)[0] == "2.5 m", (pn.text(ctx, D1), pn.text(ctx, D2)))
su.set_dim(ctx, D1, "5")
check("... and a new value is still measured along the sketch's own X", pn.text(ctx, D1)[0] == "5 m"
      and abs(max(p[0] for p in pts(R)) - 5.0) < 1e-9, pn.text(ctx, D1))
R.scale = (2, 2, 2)
ctx.view_layer.update()
su.set_dim(ctx, D1, "8")
check("scaled x 2: a typed 8 m is 8 m in the world (4 in the sketch)", pn.text(ctx, D1)[0] == "8 m"
      and abs(max(p[0] for p in pts(R)) - 4.0) < 1e-9, (pn.text(ctx, D1), pts(R)))
R.scale = (1, 1, 1)
R.rotation_euler = (0, 0, 0)
R.location = (0, 0, 0)
ctx.view_layer.update()

# unbind / bind, deleting a pin, dragging with dimensions
su.unbind(ctx.scene, D1)
check("driving -> reference: its relation is gone, a freedom more", su.drive_of(pn._data(D1)) is None and su.status(R)[0] == "2 DOF", su.status(R))
rid, why = su.bind(ctx.scene, D3)
check("the other width dimension can drive now (the circle still slides along its side: 1 freedom)", rid is not None
      and su.status(R)[0] == "1 DOF", (rid, why, su.status(R)))
gone = pn._data(D3)["id"]
k, _ = an.pin_by_id(ctx.scene, gone)
from blender_nurbs import annotmanage
annotmanage.delete(ctx.scene, [ctx.scene.nproto_pins[k]])
check("a deleted dimension takes its relation with it", su.status(R)[0] == "2 DOF"
      and not any(r.get("pin") == gone for r in sko.load(R).relations), su.status(R))
D1 = next(p for p in ctx.scene.nproto_pins if p.label == "D1")
sk = sko.load(R)
far = next(p for p, q in sk.points.items() if abs(q[0] - max(x[0] for x in pts(R))) < 1e-9 and abs(q[1]) > 1e-6)
sko.drag(R, {far: Wp((7.0, sk.points[far][1]))})
check("dragging a corner: the reference dimension follows it (7 m)", pn.text(ctx, D1)[0] == "7 m", pn.text(ctx, D1))

# an angle between two single lines, and a length
wipe()
G1 = curve_obj([spec([(0, 0, 0), (3, 0, 0)], order=2, endpoint=True)], "g1")
G2 = curve_obj([spec([(0, 0, 0), (2, 2, 0)], order=2, endpoint=True)], "g2")
select(G1, G2)
bpy.ops.nproto.sketch_constrain()
G = ctx.view_layer.objects.active
sk = sko.load(G)
check("two lines from one point: two splines (a V is one polyline), joined", len(G.data.splines) in (1, 2) and "coincident" in kinds(G), kinds(G))
if len(G.data.splines) == 2:
    dA = {"kind": "angle", "a": pn.element_ref(("S", G.name, "S0"), at=sko.to_world(G, (1.5, 0))),
          "b": pn.element_ref(("S", G.name, "S1"), at=sko.to_world(G, (1, 1))), "sides": [1.0, 1.0], "off": 1.0}
else:
    dA = {"kind": "angle", "a": pn.point_ref(sko.to_world(G, (0, 0))), "b": pn.point_ref(sko.to_world(G, (3, 0))),
          "c": pn.point_ref(sko.to_world(G, (2, 2))), "off": 1.0}
DA = an.add(ctx.scene, dA)
howA = su.adopt(ctx, DA)
ev = an.evaluate_pin(DA)
check("an Angle dimension between them drives (45 degrees)", howA == "driving" and ev is not None and abs(ev["value"] - 45.0) < 1e-4, (howA, ev and ev["value"]))
su.set_dim(ctx, DA, "60")
ev = an.evaluate_pin(DA)
sk = sko.load(G)
dirs = [sk.pos(c["p"][1]) - sk.pos(c["p"][0]) for c in sk.curves.values()]
cosa = abs(float(dirs[0] @ dirs[1])) / float(np.linalg.norm(dirs[0]) * np.linalg.norm(dirs[1]))
check("typed 60: the lines stand 60 degrees apart, the dimension reads it", ev is not None and abs(ev["value"] - 60.0) < 1e-4
      and abs(math.degrees(math.acos(cosa)) - 60.0) < 1e-9, (ev and ev["value"], math.degrees(math.acos(cosa))))

# --- points moved by hand (Edit Mode), splines removed by hand ---------------------------------------------
wipe()
R = curve_obj([rect_spec()], "rect")
select(R)
bpy.ops.nproto.sketch_constrain()
sp = R.data.splines[0]
co = list(sp.points[2].co)
sp.points[2].co = (co[0] + 0.5, co[1] + 0.7, 0.0, 1.0)
how = sko.sync(R)
check("a corner moved by hand: the sketch follows it, and is a rectangle still", how == "moved"
      and pts(R) == [(0, 0), (0, 2.7), (4.5, 0), (4.5, 2.7)], (how, pts(R)))
check("... nothing to follow the next time", sko.sync(R) == "ok")
cu = R.data
cu.splines.new('NURBS').points.add(1)
check("a spline added by hand: the sketch says Edited", sko.sync(R) == "edited" and su.status(R)[0] == "Edited", su.status(R))
cu.splines.remove(cu.splines[-1])
check("... removed again: in step", sko.sync(R) == "ok" and su.status(R)[0] == "4 DOF", su.status(R))
s2 = cu.splines.new('NURBS')
s2.points.add(1)
s2.points[0].co, s2.points[1].co = (6, 0, 0, 1), (6, 3, 0, 1)
s2.order_u, s2.use_endpoint_u = 2, True
select(R)
r = bpy.ops.nproto.sketch_constrain()
check("Constrain on an edited sketch reads the curves again (the new line is in)", r == {'FINISHED'} and sko.is_sketch(R)
      and len(sko.load(R).curves) == 5 and su.status(R)[0] != "Edited", su.status(R))

# --- more curves into a sketch; Constrain off -----------------------------------------------------------------
X = curve_obj([exact_circle_spec(0.5)], "hole", loc=(2, 1, 0))
select(R, X)
n0 = len(sko.load(R).curves)
r = bpy.ops.nproto.sketch_constrain()
check("a sketch and a circle selected: the circle is brought in, its object gone, the relations stay",
      r == {'FINISHED'} and bpy.data.objects.get("hole") is None and len(sko.load(R).curves) == n0 + 1
      and kinds(R).count("horizontal") == 2 and ctx.view_layer.objects.active is R, kinds(R))
D = an.add(ctx.scene, {"kind": "linear", "a": pn.point_ref(sko.to_world(R, (0, 0))), "b": pn.point_ref(sko.to_world(R, (4.5, 0))),
                       "mode": "h", "off": -0.5, "frame": {"obj": "", "x": [1.0, 0, 0], "y": [0, 1.0, 0]}})
su.adopt(ctx, D)
su.set_dim(ctx, D, "5")
nsp = [len(s.points) for s in R.data.splines]
select(R)
r = bpy.ops.nproto.sketch_constrain()
d = pn._data(D)
check("Constrain off: no sketch, the curves as they were, the dimension a plain one that still reads 5 m",
      r == {'FINISHED'} and not sko.is_sketch(R) and [len(s.points) for s in R.data.splines] == nsp
      and "drive" not in d and "sk" not in d["a"] and pn.text(ctx, D)[0] == "5 m", (d, pn.text(ctx, D)))

# --- the shape tools draw into the current sketch too -------------------------------------------------------------
wipe()
select()
bpy.ops.nproto.sketch_constrain()
K = ctx.view_layer.objects.active
K.location, K.rotation_euler = (1, 2, 0.5), (0.3, 0.2, 0.1)
ctx.view_layer.update()
from mathutils import Matrix
from blender_nurbs.feature_ui import primitive_params
MK = np.array(K.matrix_world)
at = lambda u, v: (Matrix(MK.tolist()) @ Matrix.Translation((u, v, 0))).copy()
T = at(1.5, 1.0)
r = bpy.ops.nproto.draw_rectangle(data=json.dumps({"matrix": [list(row) for row in T], "op": "prim_rectangle", "name": "NURBS Rectangle",
                                                   "params": primitive_params("prim_rectangle", width=3.0, depth=2.0, corner=0.0)}),
                                  width=3.0, depth=2.0, corner=0.0)
sk = sko.load(K)
check("Rectangle with a sketch current (a turned one): drawn into it (no new object), level and upright sides kept, the sketch still current",
      r == {'FINISHED'} and len(bpy.data.objects) == 1 and sorted(c["t"] for c in sk.curves.values()) == ["line"] * 4
      and kinds(K) == ["horizontal", "horizontal", "vertical", "vertical"] and su.current(ctx) is K
      and close(pts(K), [(0, 0), (0, 2), (3, 0), (3, 2)], 1e-6), (len(bpy.data.objects), kinds(K), pts(K)))
T = at(3.0, 2.0)
r = bpy.ops.nproto.draw_circle(data=json.dumps({"matrix": [list(row) for row in T]}), radius=0.5)
sk = sko.load(K)
circ = [c for c in sk.curves.values() if c["t"] == "circle"]
check("Circle centred on a corner: a circle of the sketch, its centre joined to the corner",
      r == {'FINISHED'} and len(bpy.data.objects) == 1 and len(circ) == 1 and abs(circ[0]["r"] - 0.5) < 1e-6
      and kinds(K).count("coincident") == 1 and len(K.data.splines) == 2, (kinds(K), circ))
T = at(8.0, 1.0)
r = bpy.ops.nproto.draw_slot(data=json.dumps({"matrix": [list(row) for row in T], "op": "prim_slot", "name": "NURBS Slot",
                                              "params": primitive_params("prim_slot", length=2.0, width=1.0)}), length=2.0, width=1.0)
sk = sko.load(K)
check("Slot: two lines and two arcs of the sketch, tangent where they meet",
      r == {'FINISHED'} and len(bpy.data.objects) == 1 and sum(c["t"] == "arc" for c in sk.curves.values()) == 2
      and kinds(K).count("tangent") == 4 and su.reading(K)["rep"]["ok"], (kinds(K), su.status(K)))
select()
T = at(0.0, 0.0)
bpy.ops.nproto.draw_circle(data=json.dumps({"matrix": [list(row) for row in T]}), radius=0.5)
check("with no sketch current the Circle tool makes its own object as before", len(bpy.data.objects) == 2
      and not sko.is_sketch(ctx.view_layer.objects.active))

# --- free-form curves: G1 / G2 ends kept, rigid and scalable, drawn into a sketch --------------------------------------
from blender_nurbs import geom
from blender_nurbs import sketchsolve as ssm
same = all(ssm._knots(n, k, bz) == [float(u) for u in geom.blender_knots(n, k, False, True, bz)]
           for bz in (False, True) for k in (2, 3, 4, 5, 6) for n in range(k, 13))
check("the solver's knots of an open Endpoint spline are Blender's (orders 2-6, 2-12 points, uniform and Bezier)", same)


def true_bend(skc, cid, k, h=2e-4):
    """The curvature at a free-form curve's end from points on the curve itself (signed, the way in)."""
    c = skc.curves[cid]
    P = [(float(q[0]), float(q[1]), 0.0) for q in (skc.pos(p) for p in c["p"])]
    deg, Q, W, U = geom.blender_nurbs_to_clamped(P, c.get("w") or [1.0] * len(P), c["order"], False, True, c["bezier"])
    def at(h):
        ts = [0.0, h, 2 * h] if k == 0 else [1.0, 1.0 - h, 1.0 - 2 * h]
        a, b, d = (geom.eval_bspline(Q, W, U, deg, t)[:2] for t in ts)
        cr = float((b - a)[0] * (d - b)[1] - (b - a)[1] * (d - b)[0])
        return 2.0 * cr / float(np.linalg.norm(b - a) * np.linalg.norm(d - b) * np.linalg.norm(d - a))
    return 2.0 * at(h / 2) - at(h)                      # (the three-point estimate is first order in h)


worst = 0.0
rngf = np.random.default_rng(3)
for order, n, bz, wts in ((3, 3, False, None), (3, 6, False, None), (4, 4, False, None), (4, 5, False, None), (4, 9, False, None),
                         (4, 7, True, None), (5, 6, False, None), (6, 6, False, None), (6, 9, False, None),
                         (4, 6, False, [1, 0.7, 1.4, 1, 2.0, 1]), (3, 5, True, [1, 0.8, 1, 0.6, 1])):
    t = Sketch()
    P = np.cumsum(rngf.uniform(0.5, 1.5, size=(n, 2)) * np.array([1.0, 1.0]) * rngf.choice([1.0, -0.6], size=(n, 2)), axis=0)
    cv = t.spline([tuple(q) for q in P], order=order, bezier=bz, weights=wts)
    for k in (0, 1):
        kap, ref = t.end_bend(cv, k)[1], true_bend(t, cv, k)
        worst = max(worst, abs(kap - ref) / max(abs(ref), 1e-3))
        if abs(kap - ref) / max(abs(ref), 1e-3) > 1e-4:
            print("   curvature gap", order, n, bz, wts, k, kap, ref)
check("a free-form curve's end curvature from its first three CVs is the curve's own (degrees 2-5, Bezier knots, weights)",
      worst < 1e-4, f"worst relative gap {worst:.1e}")

wipe()
LN = curve_obj([spec([(0, 0, 0), (2, 0, 0)], order=2, endpoint=True)], "ln")
G1c = curve_obj([spec([(2, 0, 0), (3, 0, 0), (4, 1, 0), (5, 1, 0)], order=4, endpoint=True)], "g1")
select(LN, G1c)
bpy.ops.nproto.sketch_constrain()
K = ctx.view_layer.objects.active
sk = sko.load(K)
tg = [r for r in sk.relations if r["t"] in ("tangent", "curvature")]
check("a line and a curve leaving its end along it: joined, and G1 kept (the 2nd CV on the line's run)",
      kinds(K) == ["coincident", "horizontal", "tangent"] and tg[0].get("end") == [0] and len(K.data.splines) == 2
      and su.status(K)[0] == "8 DOF", (kinds(K), su.status(K)))
check("... its glyph reads G1 at the joint", [s_[1] for s_ in su.glyph_sites(sk) if s_[0] == tg[0]["id"]] == ["G1"]
      and close([s_[2] for s_ in su.glyph_sites(sk) if s_[0] == tg[0]["id"]][0], (2, 0)))
cvid = next(cid for cid, c in sk.curves.items() if c["t"] == "spline")
lnid = next(cid for cid, c in sk.curves.items() if c["t"] == "line")
pick = lambda *xs: [("curve" if x in sk.curves or x in ("X", "Y") else "point", x) for x in xs]
check("what applies to a curve and the line it ends on: Tangent (G1) and Curvature (G2)",
      su.applicable(sk, pick(cvid, lnid)) == ["tangent", "curvature"], su.applicable(sk, pick(cvid, lnid)))
for q in sk.curves[lnid]["p"]:
    su.relate(K, "fix", [("point", q)])
rep, made = su.relate(K, "curvature", pick(lnid, cvid))
sk = sko.load(K)
P = np.array([sk.pos(p) for p in sk.curves[cvid]["p"]])
check("Curvature (K): G2 replaces the G1 relation; the first three CVs in line, the curve starts straight",
      rep["ok"] and kinds(K) == ["coincident", "curvature", "fix", "fix", "horizontal"] and abs(P[1, 1]) < 1e-9 and abs(P[2, 1]) < 1e-9
      and close(P[:3], [(2, 0), (3, 0), (4, 0)], 1e-9)
      and abs(true_bend(sk, cvid, 0)) < 1e-6 and su.status(K)[0].startswith("4 DOF"), (kinds(K), P, su.status(K)))
sp_ = K.data.splines[[len(s_.points) for s_ in K.data.splines].index(4)]
sp_.points[2].co = (4.0, 1.5, 0.0, 1.0)
how = sko.sync(K)
sk = sko.load(K)
P = np.array([sk.pos(p) for p in sk.curves[cvid]["p"]])
check("the 3rd CV moved by hand off the line: the sketch keeps G2 (it slides along the line only)",
      how == "moved" and abs(P[2, 1]) < 1e-9 and P[2, 0] > P[1, 0] > 2.0 and abs(true_bend(sk, cvid, 0)) < 1e-6, (how, P))

wipe()
AR = curve_obj([exact_arc_spec(2.0, 90.0)], "ar")                          # from (2, 0) round to (0, 2)
kq = 1.0 / 2.0                                                             # the arc's curvature
a_ = 1.0
b_y = -kq * a_ * a_ / (2.0 / 3.0)                                          # a cubic Bezier end: k = 2/3 * cross / |a|^3
CV = curve_obj([spec([(0, 2, 0), (-a_, 2, 0), (-2 * a_, 2 + b_y, 0), (-3.5, 0.5, 0)], order=4, endpoint=True)], "cv")
select(AR, CV)
bpy.ops.nproto.sketch_constrain()
K = ctx.view_layer.objects.active
sk = sko.load(K)
cvid = next(cid for cid, c in sk.curves.items() if c["t"] == "spline")
arid = next(cid for cid, c in sk.curves.items() if c["t"] == "arc")
check("an arc and a curve that carries its curvature on: G2 kept", kinds(K) == ["coincident", "curvature"]
      and abs(abs(true_bend(sk, cvid, 0)) - 0.5) < 1e-3, (kinds(K), true_bend(sk, cvid, 0)))
su.relate(K, "fix", [("point", sk.curves[arid]["c"])])
D = an.add(ctx.scene, {"kind": "radius", "a": pn.element_ref(("S", K.name, "S0"), at=sko.to_world(K, (math.sqrt(2), math.sqrt(2)))), "lead": [0.6, 0.6, 0.0]})
howD = su.adopt(ctx, D)
if howD == "driving":
    su.set_dim(ctx, D, "3")
    sk = sko.load(K)
    check("the arc's radius driven to 3: the curve's end curvature follows (1 / 3), still tangent",
          abs(sk.curves[arid]["r"] - 3.0) < 1e-9 and abs(abs(true_bend(sk, cvid, 0)) - 1.0 / 3.0) < 1e-3
          and su.reading(K)["rep"]["ok"], (sk.curves[arid]["r"], true_bend(sk, cvid, 0)))
else:
    check("a radius dimension on the arc drives", False, howD)

wipe()
C1 = curve_obj([spec([(-3, 1, 0), (-2, 2, 0), (-1, 1, 0), (0, 0, 0)], order=4, endpoint=True)], "c1")
C2 = curve_obj([spec([(0, 0, 0), (1, 0.5, 0), (2, 1.5, 0), (3, 0, 0), (4, 1, 0)], order=4, endpoint=True)], "c2")
select(C1, C2)
bpy.ops.nproto.sketch_constrain()
K = ctx.view_layer.objects.active
sk = sko.load(K)
ids = sorted(sk.curves)
check("two curves end to start, not smooth: only joined", kinds(K) == ["coincident"] and su.status(K)[0] == "16 DOF", (kinds(K), su.status(K)))
pick = lambda *xs: [("curve", x) for x in xs]
rep, made = su.relate(K, "curvature", pick(*ids))
sk = sko.load(K)
ka, kb = true_bend(sk, ids[0], 1), true_bend(sk, ids[1], 0)
check("Curvature between them: one smooth curve through the joint (the same curvature from both sides)",
      rep["ok"] and abs(ka + kb) < 2e-3 * max(1.0, abs(ka)) and abs(ka) > 1e-3 and su.status(K)[0] == "14 DOF", (ka, kb, su.status(K)))
rep = su.set_mode(K, ids[0], "rigid")
sites = su.glyph_sites(sko.load(K))
check("the first curve Rigid: it counts 3 freedoms, not 8, and says so with a mark",
      rep["ok"] and su.status(K)[0] in ("9 DOF", "10 DOF") and (("mode", ids[0]), "Rigid") in [(s_[0], s_[1]) for s_ in sites], su.status(K))
P0 = np.array([sko.load(K).pos(p) for p in sko.load(K).curves[ids[0]]["p"]])
sko.drag(K, {sko.load(K).curves[ids[1]]["p"][1]: sko.to_world(K, (1.0, -1.0))})
sk = sko.load(K)
P1 = np.array([sk.pos(p) for p in sk.curves[ids[0]]["p"]])
dist = lambda P: np.linalg.norm(P[:, None] - P[None], axis=2)
ka, kb = true_bend(sk, ids[0], 1), true_bend(sk, ids[1], 0)
check("... the other curve's 2nd CV dragged: the rigid curve turns as one piece, the joint stays G2",
      close(dist(P1), dist(P0), 1e-8) and abs(ka + kb) < 2e-3 * max(1.0, abs(ka)), (float(np.abs(dist(P1) - dist(P0)).max()), ka, kb))
su.set_mode(K, ids[0], "free")
check("free again: the mark is gone", not any(isinstance(s_[0], tuple) for s_ in su.glyph_sites(sko.load(K))))

wipe()
EL = curve_obj([exact_circle_spec(2.0, 1.0)], "ell")
select(EL)
r = bpy.ops.nproto.sketch_constrain()
sk = sko.load(EL)
el = next(iter(sk.curves))
line_ = sko.polyline(sk, el)
check("an ellipse (the exact rational one) joins as a closed free-form curve: its 8 CVs, drawn as it is",
      r == {'FINISHED'} and sk.curves[el]["t"] == "spline" and sk.curves[el]["cyclic"] and len(sk.curves[el]["p"]) == 8
      and abs(float(np.abs(line_[:, 0]).max()) - 2.0) < 5e-3 and abs(float(np.abs(line_[:, 1]).max()) - 1.0) < 5e-3
      and close(line_[0], line_[-1], 1e-9) and float(np.abs((line_[:, 0] / 2) ** 2 + line_[:, 1] ** 2 - 1.0).max()) < 1e-6
      and len(EL.data.splines[0].points) == 8 and su.status(EL)[0] == "16 DOF", (su.status(EL), np.abs(line_).max(0)))
su.set_mode(EL, el, "scalable")
check("... Scalable: 4 freedoms (place, turn, size)", su.status(EL)[0] == "4 DOF", su.status(EL))

# drawn into a turned sketch: CV Curve's object is taken in
wipe()
select()
bpy.ops.nproto.sketch_constrain()
K = ctx.view_layer.objects.active
K.location, K.rotation_euler = (1, 2, 0.5), (0.3, 0.2, 0.1)
ctx.view_layer.update()
Wk = lambda u, v: sko.to_world(K, (u, v))
su.take_lines(ctx, Op(), [(Wk(0, 0), Wk(2, 0), None)])
Op.said = []
C = dt.add_curve(ctx, "NURBS Curve", [dict(spec([tuple(Wk(2, 0)), tuple(Wk(3, 0)), tuple(Wk(4, 1)), tuple(Wk(5, 1))],
                                                order=4, endpoint=True))])
took = su.take_object(ctx, Op(), C)
sk = sko.load(K)
check("a CV curve drawn from the line's end along it: taken into the sketch, joined and G1 kept",
      took and len(bpy.data.objects) == 1 and sorted(c["t"] for c in sk.curves.values()) == ["line", "spline"]
      and "tangent" in kinds(K) and kinds(K).count("coincident") == 2 and su.reading(K)["rep"]["ok"], (kinds(K), Op.said))
K.data.nproto_sketch_auto = False
C = dt.add_curve(ctx, "NURBS Curve", [dict(spec([tuple(Wk(5, 1)), tuple(Wk(6, 1)), tuple(Wk(7, 0)), tuple(Wk(8, 0))],
                                                order=4, endpoint=True))])
n0 = len(sko.load(K).relations)
su.take_object(ctx, Op(), C)
check("Relations from Snaps off: the next curve is only joined", [r["t"] for r in sko.load(K).relations[n0:]] == ["coincident"],
      [r["t"] for r in sko.load(K).relations[n0:]])
K.data.nproto_sketch_auto = True
# the Ellipse tool, as its operator runs it
from blender_nurbs.feature_ui import primitive_params
select(K)
n_cv = len(sko.load(K).curves)
T = np.array(K.matrix_world, float)
T[:3, 3] = sko.to_world(K, (3.0, 5.0))
r = bpy.ops.nproto.draw_ellipse(data=json.dumps({
    "matrix": T.tolist(), "op": "prim_circle", "name": "NURBS Ellipse",
    "params": primitive_params("prim_circle", radius=2.0, radius2=1.0, elliptic=True, degree=2, spans_u=8)}),
    radius=2.0, radius2=1.0)
sk = sko.load(K)
new = [c for c in sk.curves.values() if c["t"] == "spline" and c["cyclic"]]
check("the Ellipse tool with a sketch current: the ellipse is drawn into it (a closed free-form curve), no new object",
      r == {'FINISHED'} and len(bpy.data.objects) == 1 and len(sk.curves) == n_cv + 1 and len(new) == 1
      and su.reading(K)["rep"]["ok"], (r, len(bpy.data.objects), [c["t"] for c in sk.curves.values()]))

# --- variables, and dimensions that follow an expression ---------------------------------------------------------------
from blender_nurbs import variables as va
wipe()
ctx.scene.pop(va.PROP, None)
R = curve_obj([rect_spec(4, 2)], "plate")
select(R)
bpy.ops.nproto.sketch_constrain()
su.relate(R, "coincident", [("point", next(p for p, q in sko.load(R).points.items() if close(q, (0, 0)))), ("point", "O")])
mk = lambda a, b, mode, off: an.add(ctx.scene, {"kind": "linear", "a": pn.point_ref(sko.to_world(R, a)), "b": pn.point_ref(sko.to_world(R, b)),
                                                "mode": mode, "off": off, "frame": {"obj": "", "x": [1.0, 0, 0], "y": [0, 1.0, 0]}})
su.adopt(ctx, mk((0, 0), (4, 0), "h", -0.5))
su.adopt(ctx, mk((4, 0), (4, 2), "v", 0.5))
pin = lambda label: next(p_ for p_ in ctx.scene.nproto_pins if p_.label == label)
size = lambda o=None: (max(p[0] for p in pts(o or R)), max(p[1] for p in pts(o or R)))
va.set_var(ctx.scene, "W", "6")
va.set_var(ctx.scene, "t", "250mm")
va.set_var(ctx.scene, "half", "=W/2")
check("variables: a number, a length with its unit, an expression of another; used by name in any typed value",
      [r["name"] for r in va.table(ctx.scene)] == ["W", "t", "half"] and abs(dt.parse_length(ctx, "=W") - 6.0) < 1e-6
      and abs(dt.parse_length(ctx, "=half+1") - 4.0) < 1e-6 and abs(dt.parse_length(ctx, "=t*2") - 0.5) < 1e-6
      and abs(dt.parse_length(ctx, "=w/4") - 1.5) < 1e-6 and abs(dt.parse_number(ctx, "=W*10", "ANGLE") - 60.0) < 1e-9,
      (dt.parse_length(ctx, "=W"), dt.parse_length(ctx, "=half+1"), dt.parse_length(ctx, "=t*2")))
errs = []
for name, expr in (("mm", "3"), ("w", "3"), ("D1", "3"), ("2x", "3"), ("x", ""), ("loop", "=loop+1")):
    try:
        va.set_var(ctx.scene, name, expr)
        errs.append("")
    except ValueError as exc:
        errs.append(str(exc))
check("a name can't be a unit, a name in use, a measurement's, or malformed; a variable needs a value, and not itself",
      all(errs) and len(va.table(ctx.scene)) == 3, errs)
va.set_var(ctx.scene, "a", "=half")
try:
    va.set_var(ctx.scene, "half", "=a+1", index=2)
    loop = ""
except ValueError as exc:
    loop = str(exc)
check("... nor through another (a = half, half = a + 1): refused, the table as it was",
      "itself" in loop and va.table(ctx.scene)[2]["expr"] == "=W/2", loop)
va.remove_var(ctx.scene, 3)

rep = su.set_dim(ctx, pin("D1"), "=W")
check("a dimension typed =W: 6 wide, and it keeps the expression (drawn in its own colour)",
      size() == (6.0, 2.0) and su.expression_of(pn._data(pin("D1"))) == "W" and su.pin_colour(pn._data(pin("D1"))) == su.COL_EXPR, size())
su.set_dim(ctx, pin("D2"), "=D1/2 + t")
check("another typed =D1/2 + t: it follows the first dimension and a variable (3.25)", size() == (6.0, 3.25), size())
va.set_var(ctx.scene, "W", "8", index=0)
ch = su.refresh(ctx)
check("W changed to 8: both dimensions follow (8 wide, 4.25 high)", size() == (8.0, 4.25) and len(ch) == 2, (size(), ch))
r = bpy.ops.nproto.var_set(index=0, name="W", expr="10")
check("... changed through the panel's operator: followed at once", r == {'FINISHED'} and size() == (10.0, 5.25), size())
# a second sketch following a dimension of the first
span = lambda o: max(p[0] for p in pts(o)) - min(p[0] for p in pts(o))      # (the bar grows both ways: nothing holds an end)
S2 = curve_obj([spec([(0, 0, 0), (1, 0, 0)], order=2, endpoint=True)], "bar", loc=(0, 5, 0))
select(S2)
bpy.ops.nproto.sketch_constrain()
DL = an.add(ctx.scene, {"kind": "linear", "a": pn.point_ref(sko.to_world(S2, (0, 0))), "b": pn.point_ref(sko.to_world(S2, (1, 0))),
                        "mode": "h", "off": -0.5, "frame": {"obj": "", "x": [1.0, 0, 0], "y": [0, 1.0, 0]}})
su.adopt(ctx, DL)
su.set_dim(ctx, pin(DL.label), "=D2*2")
check("a dimension in another sketch typed =D2*2: 10.5 long", abs(span(S2) - 10.5) < 1e-9, span(S2))
su.set_dim(ctx, pin("D2"), "3")
check("D2 typed as a plain number: no expression any more; the other sketch follows it (6 long)",
      su.expression_of(pn._data(pin("D2"))) is None and size() == (10.0, 3.0) and abs(span(S2) - 6.0) < 1e-9, (size(), span(S2)))
select(R)
sk = sko.load(R)
top = next(p for p, q in sk.points.items() if close(q, (10, 3)))
sko.drag(R, {top: sko.to_world(R, (10.0, 4.0))})          # held by D2 = 3: stays
su.unbind(ctx.scene, pin("D2"))
sko.drag(R, {top: sko.to_world(R, (10.0, 4.5))})
ch = su.refresh(ctx)
check("D2 made a reference and the plate dragged to 4.5 high: the bar follows the measured value (9 long)",
      size() == (10.0, 4.5) and abs(span(S2) - 9.0) < 1e-9, (size(), span(S2), ch))
va.remove_var(ctx.scene, 0)
su.refresh(ctx)
d1 = pn._data(pin("D1"))
check("W removed: its dimension keeps 10, and is marked as having no value",
      size()[0] == 10.0 and (R.name, d1["drive"]["rid"]) in su.EXPR_BAD and su.pin_colour(d1) == su.COL_WARN, su.EXPR_BAD)
va.set_var(ctx.scene, "W", "7")
su.refresh(ctx)
check("W back as 7: followed again, the mark gone", size()[0] == 7.0 and not su.EXPR_BAD, (size(), su.EXPR_BAD))
va.set_var(ctx.scene, "ang", "30")
G1 = curve_obj([spec([(0, 0, 0), (3, 0, 0)], order=2, endpoint=True)], "ga", loc=(0, 9, 0))
G2 = curve_obj([spec([(0, 0, 0), (2, 2, 0)], order=2, endpoint=True)], "gb", loc=(0, 9, 0))
select(G1, G2)
bpy.ops.nproto.sketch_constrain()
G = ctx.view_layer.objects.active
DA = an.add(ctx.scene, {"kind": "angle", "a": pn.point_ref(sko.to_world(G, (0, 0))), "b": pn.point_ref(sko.to_world(G, (3, 0))),
                        "c": pn.point_ref(sko.to_world(G, (2, 2))), "off": 1.0})
su.adopt(ctx, DA)
su.set_dim(ctx, pin(DA.label), "=ang*2")
ev = an.evaluate_pin(pin(DA.label))
check("an angle dimension typed =ang*2: 60 degrees", ev is not None and abs(ev["value"] - 60.0) < 1e-4, ev and ev["value"])
ctx.scene.pop(va.PROP, None)

# --- Edit Mode: the sketch follows the points being moved ---------------------------------------------------------------
wipe()
R = curve_obj([rect_spec(4, 2)], "live", loc=(1, 2, 0), rot=(0, 0, 0.4))
select(R)
bpy.ops.nproto.sketch_constrain()
su.relate(R, "fix", [("point", next(p for p, q in sko.load(R).points.items() if close(q, (0, 0))))])


def spline_co(o):
    return np.array([[q.co[0], q.co[1]] for sp_ in o.data.splines for q in sp_.points], float)


srt = lambda C: sorted((round(float(a), 5) + 0.0, round(float(b), 5) + 0.0) for a, b in C)


def edit_move(o, at, by):
    """Edit Mode: select the spline point at `at` (sketch coordinates), move it by `by` (local)."""
    flat = [q for sp_ in o.data.splines for q in sp_.points]
    for q in flat:
        q.select = False
    next(q for q in flat if close((q.co[0], q.co[1]), at, 1e-5)).select = True
    bpy.ops.transform.translate(value=(by[0], by[1], 0.0), orient_type='LOCAL')
    ctx.view_layer.update()


bpy.ops.object.mode_set(mode='EDIT')
edit_move(R, (4, 2), (1.0, 0.5))
C = spline_co(R)
check("Edit Mode: a corner moved with G; the rectangle stays one (its neighbours follow), the fixed corner stays",
      close(srt(C), [(0, 0), (0, 2.5), (5, 0), (5, 2.5)], 1e-5) and pts(R) == [(0.0, 0.0), (0.0, 2.5), (5.0, 0.0), (5.0, 2.5)]
      and su.status(R)[0] == "2 DOF", (C, pts(R), su.status(R)))
edit_move(R, (0, 0), (0.7, 0.3))
check("... the fixed corner moved: it goes back", close(srt(spline_co(R)), [(0, 0), (0, 2.5), (5, 0), (5, 2.5)], 1e-5), spline_co(R))
check("... the header and the panel read the sketch in Edit Mode", su.editing(ctx) is R and su.current(ctx) is None)
R.data.nproto_sketch_live = False
edit_move(R, (5, 2.5), (1.0, 1.0))
check("Solve While Editing off: the point moves alone", close(srt(spline_co(R)), [(0, 0), (0, 2.5), (5, 0), (6, 3.5)], 1e-5), spline_co(R))
R.data.nproto_sketch_live = True
bpy.ops.object.mode_set(mode='OBJECT')
select(R)
bpy.ops.nproto.sketch_solve()
check("... back in Object Mode, Solve follows the hand-moved point (6 by 3.5)", pts(R) == [(0.0, 0.0), (0.0, 3.5), (6.0, 0.0), (6.0, 3.5)], pts(R))
# a slot: arcs' middle CVs are the sketch's own
wipe()
S = curve_obj([slot_spec()], "liveslot")
select(S)
bpy.ops.nproto.sketch_constrain()
bpy.ops.object.mode_set(mode='EDIT')
C0 = spline_co(S)
edit_move(S, (5, 1), (0.4, 0.3))
check("an arc's middle CV moved in Edit Mode: it goes back (the sketch derives it)", close(spline_co(S), C0, 1e-5), spline_co(S) - C0)
edit_move(S, (4, 2), (0.0, 1.0))
sk = sko.load(S)
arcs = [c for c in sk.curves if sk.curves[c]["t"] == "arc"]
check("an arc's end moved: the slot stays tangent, level and closed",
      su.status(S)[0].endswith("DOF") and len(arcs) == 2 and not sk.check()["unsolved"]
      and abs(max(q[1] for q in sk.points.values() if True) - 3.0) < 0.6, (su.status(S), pts(S)))
bpy.ops.curve.select_all(action='SELECT')
bpy.ops.curve.subdivide()
ctx.view_layer.update()
check("points added in Edit Mode: the sketch is left alone and says Edited", su.status(S)[0] == "Edited", su.status(S))
bpy.ops.object.mode_set(mode='OBJECT')

# --- references: other objects' geometry held in the sketch -----------------------------------------------------------
wipe()
ctx.scene.pop(va.PROP, None)
R = curve_obj([rect_spec(4, 2)], "plate")
select(R)
bpy.ops.nproto.sketch_constrain()
P_ = curve_obj([spec([(0, 0, 0), (0, 3, 0)], order=2, endpoint=True)], "post", loc=(6, 1, 3))       # above the plane
C_ = curve_obj([exact_circle_spec(1.0)], "ring", loc=(9, 5, -2))
uv = lambda o=None: {p: tuple(round(x, 9) for x in q) for p, q in sko.load(o or R).points.items()}
r_pt = sko.add_reference(R, pn.point_ref((6.0, 1.0, 3.0), P_), "point")
sk = sko.load(R)
e_pt = next(e for e in sk.refs if e["id"] == r_pt)
check("a reference on a point of another object: dropped onto the sketch's plane and held; the curves and freedoms as before",
      close(sk.pos(e_pt["p"][0]), (6, 1)) and e_pt["p"][0] in sk.held and su.status(R)[0] == "4 DOF"
      and len(R.data.splines) == 1 and len(R.data.splines[0].points) == 4, (sk.points, su.status(R)))
check("... the same thing again: the reference there is", sko.add_reference(R, pn.point_ref((6.0, 1.0, 3.0), P_), "point") == r_pt
      and len(sko.load(R).refs) == 1)
corner = next(p for p, q in sk.points.items() if close(q, (4, 0)))
su.relate(R, "coincident", [("point", corner), ("point", e_pt["p"][0])])
check("a corner joined to it: the rectangle goes there (2 freedoms left: its size)",
      close(sko.load(R).pos(corner), (6, 1)) and su.status(R)[0] == "2 DOF", (uv(), su.status(R)))
sko.drag(R, {corner: sko.to_world(R, (3.0, 3.0))})
check("... dragged: the corner stays on the reference", close(sko.load(R).pos(corner), (6, 1)), uv())
P_.location.x += 1.5
ctx.view_layer.update()
check("the other object moved: the sketch follows it (the corner at 7.5, 1)",
      close(sko.load(R).pos(corner), (7.5, 1)) and close(sko.load(R).pos(e_pt["p"][0]), (7.5, 1)), uv())
check("... the reference is drawn in its colour and marked Ref",
      su._curve_colours(su.reading(R))[1][e_pt["p"][0]] == su.COL_REF
      and [g[1] for g in su.glyph_sites(sko.load(R)) if g[0] == ("ref", r_pt)] == ["Ref"])
# a reference line and a reference circle
L1 = curve_obj([spec([(0, -3, 0), (3, -2, 0)], order=2, endpoint=True)], "bar")
select(L1)
bpy.ops.nproto.sketch_constrain()
r_ln = sko.add_reference(L1, pn.element_ref(("S", P_.name, "S0")), "line")
r_ci = sko.add_reference(L1, pn.element_ref(("S", C_.name, "S0")), "circle")
sk = sko.load(L1)
e_ln, e_ci = (next(e for e in sk.refs if e["id"] == r) for r in (r_ln, r_ci))
bar = next(c for c in sk.curves if not sk.curves[c].get("cons"))
check("a straight line and a circle of other objects as references: a held line (7.5, 1)-(7.5, 4) and a held circle of radius 1 at (9, 5)",
      close([sk.pos(q) for q in e_ln["p"]], [(7.5, 1), (7.5, 4)]) and close(sk.pos(e_ci["p"][0]), (9, 5), 1e-7)
      and abs(sk.curves[e_ci["c"]]["r"] - 1.0) < 1e-7 and su.status(L1)[0] == "4 DOF" and len(L1.data.splines) == 1, sk.points)
su.relate(L1, "parallel", [("curve", bar), ("curve", e_ln["c"])])
su.relate(L1, "tangent", [("curve", bar), ("curve", e_ci["c"])])
sk = sko.load(L1)
a_, b_ = (sk.pos(q) for q in sk.curves[bar]["p"])
check("the bar parallel to the reference line and tangent to the reference circle: upright, 1 from the centre",
      abs((b_ - a_)[0]) < 1e-9 and abs(abs(a_[0] - 9.0) - 1.0) < 1e-7 and su.status(L1)[0] == "2 DOF", (a_, b_, su.status(L1)))
side = math.copysign(1.0, a_[0] - 9.0)
P_.rotation_euler.z = math.radians(30.0)
C_.scale = (2.0, 2.0, 2.0)
ctx.view_layer.update()
sk = sko.load(L1)
a_, b_ = (sk.pos(q) for q in sk.curves[bar]["p"])
d_ = (b_ - a_) / np.linalg.norm(b_ - a_)
check("the post turned 30 degrees and the ring scaled to radius 2: the bar turned with it, still tangent",
      abs(abs(d_ @ (-math.sin(math.radians(30)), math.cos(math.radians(30)))) - 1.0) < 1e-9
      and abs(abs(float(d_[0] * (a_ - (9, 5))[1] - d_[1] * (a_ - (9, 5))[0])) - 2.0) < 1e-6
      and abs(sk.curves[e_ci["c"]]["r"] - 2.0) < 1e-6, (a_, b_))
# what can't be one
T_ = curve_obj([exact_circle_spec(1.0)], "tilted", loc=(0, 9, 0), rot=(0.5, 0, 0))
U_ = curve_obj([spec([(0, 0, 0), (0, 0, 2)], order=2, endpoint=True)], "upright", loc=(3, 9, 0))
ctx.view_layer.update()
errs = []
for ref, kind in ((pn.element_ref(("S", T_.name, "S0")), "circle"), (pn.element_ref(("S", U_.name, "S0")), "line"),
                  (pn.element_ref(("S", L1.name, "S0")), "line")):
    try:
        sko.add_reference(L1, ref, kind)
        errs.append("")
    except SketchError as exc:
        errs.append(str(exc))
check("a tilted circle, a line seen end on, and the sketch's own line are refused, with the reason", all(errs), errs)
r_back = sko.add_reference(R, pn.element_ref(("S", L1.name, "S0")), "line")      # plate refers to bar: fine
try:
    sko.add_reference(L1, pn.point_ref((0.0, 0.0, 0.0), R), "point")
    loop = ""
except SketchError as exc:
    loop = str(exc)
check("a sketch can refer to another sketch's curve; not back (it would go in a circle)", r_back and "circle" in loop, loop)
sko.remove_reference(R, r_back)
# a dimension from the sketch to a point of another object
select(R)
sk = sko.load(R)
far = min((p for p in sk.points if p not in sk.held), key=lambda p: tuple(sk.pos(p)))      # the bottom left corner
x0 = float(sk.pos(far)[0])
D = an.add(ctx.scene, {"kind": "linear", "a": pn.point_ref(sko.to_world(R, sk.pos(far))),      # (as picked: world points)
                       "b": pn.point_ref((9.0, 5.0, -2.0), C_), "mode": "h", "off": -1.0,
                       "frame": {"obj": "", "x": [1.0, 0, 0], "y": [0, 1.0, 0]}})
how = su.adopt(ctx, D)
sk = sko.load(R)
check("a linear dimension from a sketch point to a point of another object: that point becomes a reference and the dimension drives",
      how == "driving" and len(sk.refs) == 2 and abs(sk.measure(pn._data(D)["drive"]["rid"]) - (9.0 - x0)) < 1e-9, (how, sk.refs))
su.set_dim(ctx, next(p_ for p_ in ctx.scene.nproto_pins if p_.label == D.label), "3")
check("... typed 3: the rectangle's side is 3 from the ring's centre", abs(sko.load(R).pos(far)[0] - 6.0) < 1e-9, uv())
C_.location.x -= 2.0
ctx.view_layer.update()
check("... the ring moved 2: the side follows (4)", abs(sko.load(R).pos(far)[0] - 4.0) < 1e-9, uv())
# ... and to a curve's end picked as a bare world point: the curve it is on is found
D2 = an.add(ctx.scene, {"kind": "linear", "a": pn.point_ref(sko.to_world(R, sko.load(R).pos(far))), "b": pn.point_ref((7.5, 1.0, 3.0)),
                        "mode": "v", "off": 1.0, "frame": {"obj": "", "x": [1.0, 0, 0], "y": [0, 1.0, 0]}})
check("a curve's end picked as a bare world point: the curve it is on is found",
      su.owner_of(ctx.scene, (7.5, 1.0, 3.0), R) is P_ and su.owner_of(ctx.scene, (1.0, 2.0, 3.0), R) is None)
how2 = su.adopt(ctx, D2)
check("... a dimension to it: nothing new to refer to (the post's end is a reference already), a reference dimension as it over-defines",
      len(sko.load(R).refs) == 2 and how2 != "", (how2, sko.load(R).refs))
# the sketch itself moved: nothing re-solves until the next solve
before = uv()
R.location.y += 1.0
ctx.view_layer.update()
same = uv() == before
sko.solve(R)
check("the sketch itself moved: nothing is solved again (its points keep their numbers); the next solve drops the references anew",
      same and abs(sko.load(R).pos(corner)[1] - 0.0) < 1e-9 and close(sko.load(R).pos(e_pt["p"][0]), (7.5, 0)), (same, uv()))
# gone, and removed
n_rel = len(sko.load(L1).relations)
bpy.data.objects.remove(C_)
sko.solve(L1)
sk = sko.load(L1)
check("the ring deleted: its reference stays where it was, marked stale (Ref ?)",
      next(e for e in sk.refs if e["id"] == r_ci).get("stale") and close(sk.pos(e_ci["p"][0]), (7, 5), 1e-6)
      and "Ref ?" in [g[1] for g in su.glyph_sites(sk)], sk.refs)
gone = sko.remove_reference(L1, r_ci)
sk = sko.load(L1)
check("the reference removed: its circle, its point and the relation on it go",
      len(gone) == 1 and len(sk.relations) == n_rel - 1 and e_ci["c"] not in sk.curves and e_ci["p"][0] not in sk.points
      and su.status(L1)[0] == "3 DOF", (gone, su.status(L1)))
got, why = su.reference_of(("L", ("L", P_.name, "S0"), np.zeros(3)), {"type": "line"}, None)
check("the Reference tool reads a straight line as a line, a free curve not at all",
      got is not None and got[1] == "line" and su.reference_of(("L", ("L", P_.name, "S0"), np.zeros(3)), {"type": "curve"}, None)[0] is None)

# --- history: a body built from the sketch follows a dimension ------------------------------------------------
wipe()
R = curve_obj([rect_spec(4, 2)], "base")
select(R)
bpy.ops.nproto.sketch_constrain()
D = an.add(ctx.scene, {"kind": "linear", "a": pn.point_ref(sko.to_world(R, (0, 0))), "b": pn.point_ref(sko.to_world(R, (4, 0))),
                       "mode": "h", "off": -0.5, "frame": {"obj": "", "x": [1.0, 0, 0], "y": [0, 1.0, 0]}})
su.adopt(ctx, D)
try:
    bpy.ops.nproto.extrude(inputs=json.dumps([[R.name, "S0"]]), distance=1.0, direction="Z", body="NEW")
    body = ctx.active_object
    ctx.view_layer.update()
    dim0 = tuple(round(x, 4) for x in body.dimensions)
    su.set_dim(ctx, D, "6")
    ctx.view_layer.update()
    history.settle_now()
    ctx.view_layer.update()
    dim1 = tuple(round(x, 4) for x in body.dimensions)
    check("an Extrude built from the sketch follows the dimension (4 -> 6 wide)", abs(dim0[0] - 4.0) < 1e-3 and abs(dim1[0] - 6.0) < 1e-3
          and abs(dim1[1] - 2.0) < 1e-3, (dim0, dim1))
except Exception as exc:
    check("an Extrude built from the sketch follows the dimension", False, repr(exc))

# --- opening a file drops what the overlay and the tool kept ---------------------------------------------------
su.reading(R)
su.GLYPHS[123] = [(1, 0, 0, 1, 1)]
su._tool.update(obj=R.name, hover=("point", 1), picks=[("point", 1)], typing={"pid": "x", "buf": "1", "label": "D1"})
su.EXPR_BAD[("x", 1)] = "gone"
fileload.flush()
check("a file load empties the sketch overlay's state", su._state == {} and su.GLYPHS == {} and su.EXPR_BAD == {}
      and su._tool == {"obj": None, "hover": None, "picks": [], "typing": None}, su._tool)

print("ALL OK" if ok else "SOME FAILED")
sys.stdout.flush()
os._exit(0 if ok else 1)
