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

# --- on a free-form curve: a point on it, its length and its radius at a point drive ---------------------------------------
worst = 0.0
for n, order, cyc, endp, bz, wts in ((6, 4, False, True, False, None), (7, 4, False, True, True, None), (5, 3, True, False, False, None),
                                     (8, 4, True, False, False, None), (6, 4, False, False, False, None), (9, 6, False, True, False, None),
                                     (5, 3, False, True, True, [1, 0.7, 1, 0.7, 1]), (7, 4, True, False, False, [1, 2, 1, 0.5, 1, 1, 3])):
    P = np.cumsum(rngf.uniform(0.3, 1.5, size=(n, 2)) * rngf.choice([1.0, -0.6], size=(n, 2)), axis=0)
    deg, Q, W, U = geom.blender_nurbs_to_clamped([(q[0], q[1], 0.0) for q in P], wts or [1.0] * n, order, cyc, endp, bz)
    b = ssm.Basis(n, order, cyc, endp, bz, wts)
    for f in np.linspace(0.0, 1.0, 17):
        mine = b.rows(b.t0 + f * (b.t1 - b.t0))[0] @ P
        worst = max(worst, float(np.abs(mine - geom.eval_bspline(Q, W, U, deg, float(f))[:2]).max()))
check("the solver's curve basis draws the curve Blender draws (open, Bezier, closed, without Endpoint, weights, degree 5)",
      worst < 1e-9, f"worst {worst:.1e}")

wipe()
FC = curve_obj([spec([(0, 0, 0), (1, 2, 0), (3, 2.5, 0), (5, 1, 0), (6, -1, 0)], order=4, endpoint=True)], "fc", loc=(1, 2, 3), rot=(0.4, 0.2, 0.9))
skp = Sketch()
cp = skp.spline([(0, 0), (1, 2), (3, 2.5), (5, 1), (6, -1)], order=4)
mid_uv = skp.curve_at(cp, 0.9)
LNf = curve_obj([spec([(*mid_uv, 0.0), (mid_uv[0] + 1.0, mid_uv[1] + 3.0, 0.0)], order=2, endpoint=True)], "lnf", loc=(1, 2, 3), rot=(0.4, 0.2, 0.9))
select(FC, LNf)
bpy.ops.nproto.sketch_constrain()
F = ctx.view_layer.objects.active
sk = sko.load(F)
fcv = next(cid for cid, c in sk.curves.items() if c["t"] == "spline")
fln = next(cid for cid, c in sk.curves.items() if c["t"] == "line")
on_rel = [r for r in sk.relations if r["t"] == "on"]
foot = next(p_ for p_ in sk.curves[fln]["p"] if close(sk.pos(p_), mid_uv, 1e-6))
check("a line starting on a free-form curve: read as its end On the curve", len(on_rel) == 1 and on_rel[0]["on"] == [foot, fcv],
      (kinds(F), on_rel))
for q in sk.curves[fcv]["p"]:
    su.relate(F, "fix", [("point", q)])
rep = sko.drag(F, {foot: sko.to_world(F, (4.6, 2.4))})
sk = sko.load(F)
u_f = sk.nearest_u(fcv, sk.pos(foot))
check("... dragged: the end slides along the curve", rep["ok"] and float(np.linalg.norm(sk.curve_at(fcv, u_f) - sk.pos(foot))) < 1e-9
      and sk.pos(foot)[0] > 3.5, sk.pos(foot))
su.remove_relation(F, on_rel[0]["id"])
sko.drag(F, {foot: sko.to_world(F, (3.0, 4.0))})
check("Coincident picked on a point and a free-form curve means On Curve; not for the curve's own CV",
      su.relations_for(sko.load(F), "coincident", [("point", foot), ("curve", fcv)]) == [("on", [foot, fcv])]
      and "coincident" in su.applicable(sko.load(F), [("curve", fcv), ("point", foot)])
      and su.relations_for(sko.load(F), "coincident", [("point", sko.load(F).curves[fcv]["p"][2]), ("curve", fcv)]) == [])
rep, made = su.relate(F, "coincident", [("point", foot), ("curve", fcv)])
sk = sko.load(F)
u_f = sk.nearest_u(fcv, sk.pos(foot))
check("... applied: the point drops onto the curve", rep["ok"] and float(np.linalg.norm(sk.curve_at(fcv, u_f) - sk.pos(foot))) < 1e-9, sk.pos(foot))

wipe()
FC = curve_obj([spec([(0, 0, 0), (1, 2, 0), (3, 2.5, 0), (5, 1, 0), (6, -1, 0)], order=4, endpoint=True)], "fc", loc=(1, 2, 3), rot=(0.4, 0.2, 0.9))
select(FC)
bpy.ops.nproto.sketch_constrain()
sk = sko.load(FC)
fcv = next(iter(sk.curves))
L0 = sk.spline_length(fcv)
at_uv = sk.curve_at(fcv, 0.9)
DLf = an.add(ctx.scene, {"kind": "length", "a": pn.element_ref(("S", FC.name, "S0"), at=sko.to_world(FC, at_uv)), "lead": [0.5, 0.5, 0.0]})
howLf = su.adopt(ctx, DLf)
check("a Length dimension on a free-form curve drives; it reads the curve's length",
      howLf == "driving" and abs(an.evaluate_pin(DLf)["value"] - L0) < 1e-5 * L0, (howLf, an.evaluate_pin(DLf)["value"], L0))
su.relate(FC, "fix", [("point", sk.curves[fcv]["p"][0])])
rep = su.set_dim(ctx, DLf, "10")
sk = sko.load(FC)
check("typed 10: the curve is 10 long (the dimension and the curve object agree), its start where it was fixed",
      rep["ok"] and abs(sk.spline_length(fcv) - 10.0) < 1e-8 and abs(an.evaluate_pin(DLf)["value"] - 10.0) < 1e-4
      and close(sk.pos(sk.curves[fcv]["p"][0]), (0, 0)), (sk.spline_length(fcv), an.evaluate_pin(DLf)["value"]))
u_r = 1.1
k_r = sk.curvature(fcv, u_r)
DRf = an.add(ctx.scene, {"kind": "radius", "a": pn.element_ref(("S", FC.name, "S0"), at=sko.to_world(FC, sk.curve_at(fcv, u_r))),
                         "lead": [0.6, 0.6, 0.0]})
DLf = pin(DLf.label) if DLf.label else DLf
DLf = next(p_ for p_ in ctx.scene.nproto_pins if pn._data(p_).get("kind") == "length")
howRf = su.adopt(ctx, DRf)
dr = pn._data(DRf)
rel_r = sko.load(FC).relation(su.drive_of(dr)[1]["id"]) if howRf == "driving" else {}
check("a Radius dimension on a free-form curve drives the radius of curvature at the point it was put on",
      howRf == "driving" and abs(rel_r.get("u", 9) - u_r) < 1e-6 and abs(dr["a"].get("u", 9) - u_r) < 1e-6
      and abs(an.evaluate_pin(DRf)["value"] - 1.0 / abs(k_r)) < 1e-4 / abs(k_r), (howRf, rel_r, an.evaluate_pin(DRf)["value"], 1.0 / abs(k_r)))
rep = su.set_dim(ctx, DRf, "3")
sk = sko.load(FC)
check("typed 3: the curve bends with radius 3 there (the same way), still 10 long, and the dimension reads 3 at that point",
      rep["ok"] and abs(1.0 / abs(sk.curvature(fcv, u_r)) - 3.0) < 1e-8 and sk.curvature(fcv, u_r) * k_r > 0
      and abs(sk.spline_length(fcv) - 10.0) < 1e-8 and abs(an.evaluate_pin(DRf)["value"] - 3.0) < 1e-3
      and close(an.anchor(pn._data(DRf)["a"])[0], sko.to_world(FC, sk.curve_at(fcv, u_r)), 1e-7),
      (1.0 / abs(sk.curvature(fcv, u_r)), sk.spline_length(fcv), an.evaluate_pin(DRf)["value"]))
check("... 8 freedoms left of 10: both dimensions take one", su.status(FC)[0] == "6 DOF", su.status(FC))
STf = curve_obj([spec([(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)], order=4, endpoint=True)], "straight", loc=(0, 9, 0))
select(STf)
bpy.ops.nproto.sketch_constrain()
DRs = an.add(ctx.scene, {"kind": "length", "a": pn.element_ref(("S", STf.name, "S0"), at=sko.to_world(STf, (1.5, 0.0))), "lead": [0.5, 0.5, 0.0]})
check("a Length on a straight free-form curve drives too", su.adopt(ctx, DRs) == "driving")

# --- one segment of a polyline or chain: Angle between two, Length of one --------------------------------------------------
from blender_nurbs import measure as ms, measurepair as mpair


class Tool(ms.TargetMixin):
    """The Annotate tool's picking, without its modal loop."""
    _take, _obj_of = an.NPROTO_OT_annotate._take, an.NPROTO_OT_annotate._obj_of

    def __init__(self, kind, seg=None):
        self.kind, self._picks, self._els, self._curves, self._datum, self._seg, self.said = kind, [], {}, {}, None, seg, []

    def report(self, how, text):
        self.said.append(text)

    def fix_plane(self, context, P):
        pass

    def click(self, obj, uv, ref="S0"):
        return self._take(ctx, ("L", ("L", obj.name, ref), np.asarray(sko.to_world(obj, uv), float)))


wipe()
Z = curve_obj([spec([(0, 0, 0), (4, 0, 0), (4, 3, 0)], order=2, endpoint=True)], "zed", loc=(2, 1, 0.5), rot=(0.3, 0.1, 0.7))
kz = features.input_curve(Z, "S0")
pe1, pe2 = mpair.piece_el(Z, "S0", sko.to_world(Z, (1.0, 0.0))), mpair.piece_el(Z, "S0", sko.to_world(Z, (4.0, 2.0)))
smooth = curve_obj([spec([(0, 0, 0), (1, 2, 0), (3, 2, 0), (4, 0, 0), (6, 1, 0)], order=4, endpoint=True)], "smooth", loc=(0, 20, 0))
check("a polyline is read in pieces (its segments: 4 and 3 long); a smooth curve is one piece",
      len(mpair.piece_ranges(kz)) == 2 and pe1["type"] == pe2["type"] == "line" and abs(pe1["length"] - 4.0) < 1e-6
      and abs(pe2["length"] - 3.0) < 1e-6 and (pe1["piece"], pe2["piece"]) == (0, 1)
      and mpair.piece_el(smooth, "S0", sko.to_world(smooth, (2, 2))) is None, (pe1["length"], pe2["length"]))
t = Tool("ANGLE")
first, again = t.click(Z, (1.0, 0.0)), t.click(Z, (3.0, 0.0))
done = t.click(Z, (4.0, 2.0))
check("Angle: a click on a segment of a polyline takes that segment; the same one twice is refused; a second one completes it",
      first is False and again is False and done is True and len(t._picks) == 2 and all(r.get("seg") for r, _, _ in t._picks)
      and any("different" in x for x in t.said), (first, again, done, t.said))
DZ = an.add(ctx.scene, {"kind": "angle", "a": t._picks[0][0], "b": t._picks[1][0], "sides": [-1.0, 1.0], "off": 1.0})
ev = an.evaluate_pin(DZ)
check("... the Angle between the two segments of one polyline reads 90 degrees", ev is not None and abs(ev["value"] - 90.0) < 1e-4,
      ev and ev["value"])
Z.data.splines[0].points[2].co = (4.0 + 3.0 * math.sin(math.radians(30)), 3.0 * math.cos(math.radians(30)), 0.0, 1.0)
Z.data.update_tag()
ctx.view_layer.update()
ev = an.evaluate_pin(DZ)
check("... the polyline's end moved: it reads 120", ev is not None and abs(ev["value"] - 120.0) < 1e-4, ev and ev["value"])
t = Tool("ANGLE")
t.click(smooth, (2.0, 1.5))
check("Angle on a curved curve is still refused", not t._picks and any("straight" in x for x in t.said), t.said)
ref, why = an.anchor_ref(pn._data(DZ), "a", ("L", ("L", Z.name, "S0"), np.asarray(sko.to_world(Z, (4.5, 1.0)), float)),
                         mpair.spline_el(Z, "S0"), None)
check("an Angle's anchor dragged onto another segment takes it", ref is not None and ref.get("seg") and why is None, (ref, why))
t = Tool("LENGTH")
t.click(Z, (1.0, 0.0))
DW = an.add(ctx.scene, {"kind": "length", "a": t._picks[0][0], "lead": [0.3, -0.5, 0.0]})
t = Tool("LENGTH", seg=True)
t.click(Z, (1.0, 0.0))
DS = an.add(ctx.scene, {"kind": "length", "a": t._picks[0][0], "lead": [0.3, -0.5, 0.0]})
DW = next(p_ for p_ in ctx.scene.nproto_pins if pn._data(p_).get("kind") == "length" and not pn._data(p_)["a"].get("seg"))
check("Length on a plain polyline: the whole curve (7); with S, the segment under the mouse (4)",
      abs(an.evaluate_pin(DW)["value"] - 7.0) < 1e-5 and abs(an.evaluate_pin(DS)["value"] - 4.0) < 1e-5
      and an.one_piece(("L", ("L", Z.name, "S0"), None)) is False, (an.evaluate_pin(DW)["value"], an.evaluate_pin(DS)["value"]))
t = Tool("LINEAR")
done = t.click(Z, (1.0, 0.0))
check("Linear: a click on a segment of a polyline takes its two ends",
      done is True and close([P for _, P, _ in t._picks], [sko.to_world(Z, (0, 0)), sko.to_world(Z, (4, 0))], 1e-5),
      [P for _, P, _ in t._picks])

# ... in a sketch: they drive
wipe()
V = curve_obj([spec([(0, 0, 0), (3, 0, 0), (5, 2, 0), (5, 5, 0)], order=2, endpoint=True)], "vee", loc=(1, 0, 2), rot=(0.2, 0.5, 0.3))
select(V)
bpy.ops.nproto.sketch_constrain()
sk = sko.load(V)
check("a polyline of three segments constrained: one spline, three lines", len(V.data.splines) == 1
      and sorted(c["t"] for c in sk.curves.values()) == ["line"] * 3, (len(V.data.splines), kinds(V)))
line_at = lambda uv: next(cid for cid, c in sko.load(V).curves.items()
                          if float(np.linalg.norm(su._nearest_on(sko.load(V), cid, np.asarray(uv, float)) - uv)) < 1e-6)
t = Tool("ANGLE")
t.click(V, (1.5, 0.0))
t.click(V, (4.0, 1.0))
DV = an.add(ctx.scene, {"kind": "angle", "a": t._picks[0][0], "b": t._picks[1][0], "sides": [-1.0, 1.0], "off": 0.8})
howV = su.adopt(ctx, DV)
dv = pn._data(DV)
rel_v = sko.load(V).relation(su.drive_of(dv)[1]["id"]) if howV == "driving" else {}
check("an Angle picked on two segments of one polyline of a sketch drives (135 degrees between them)",
      howV == "driving" and rel_v.get("t") == "angle" and sorted(rel_v["on"]) == sorted([line_at((1.5, 0.0)), line_at((4.0, 1.0))])
      and abs(an.evaluate_pin(DV)["value"] - 135.0) < 1e-6, (howV, rel_v, an.evaluate_pin(DV)["value"]))
rep = su.set_dim(ctx, DV, "120")
sk = sko.load(V)
la, lb = (sk.curves[c]["p"] for c in rel_v["on"])
da, db = sk.pos(la[0]) - sk.pos(la[1]), sk.pos(lb[1]) - sk.pos(lb[0])
got = math.degrees(math.acos(float(da @ db) / float(np.linalg.norm(da) * np.linalg.norm(db))))
check("typed 120: the two segments stand 120 degrees apart, and the dimension reads it",
      rep["ok"] and abs(got - 120.0) < 1e-8 and abs(an.evaluate_pin(DV)["value"] - 120.0) < 1e-6, (got, an.evaluate_pin(DV)["value"]))
sk = sko.load(V)
end_c = max(sk.curves, key=lambda cid: sk.pos(sk.curves[cid]["p"][1])[1] + sk.pos(sk.curves[cid]["p"][0])[1])
seg_len = lambda cid: float(np.linalg.norm(sko.load(V).pos(sko.load(V).curves[cid]["p"][1]) - sko.load(V).pos(sko.load(V).curves[cid]["p"][0])))
L_end = seg_len(end_c)
t = Tool("LENGTH")
t.click(V, 0.5 * (sk.pos(sk.curves[end_c]["p"][0]) + sk.pos(sk.curves[end_c]["p"][1])))
seg_ref = t._picks[0][0]
DLs = an.add(ctx.scene, {"kind": "length", "a": seg_ref, "lead": [0.5, 0.0, 0.0]})
howS = su.adopt(ctx, DLs)
check("Length clicked on a sketch's chain takes the one segment under the mouse, and drives it",
      seg_ref.get("seg") and howS == "driving" and abs(an.evaluate_pin(DLs)["value"] - L_end) < 1e-6
      and sko.load(V).relation(su.drive_of(pn._data(DLs))[1]["id"])["on"] == [end_c], (howS, an.evaluate_pin(DLs)["value"]))
rid_s = su.drive_of(pn._data(DLs))[1]["id"]
seg_c = sko.load(V).relation(rid_s)["on"][0]
rep = su.set_dim(ctx, DLs, "4.5")
sk = sko.load(V)
check("typed 4.5: that segment is 4.5 long, the dimension reads it, the angle between the other two still 120",
      rep["ok"] and abs(seg_len(seg_c) - 4.5) < 1e-9 and abs(an.evaluate_pin(DLs)["value"] - 4.5) < 1e-6
      and abs(an.evaluate_pin(next(p_ for p_ in ctx.scene.nproto_pins if pn._data(p_).get("kind") == "angle"))["value"] - 120.0) < 1e-5,
      (seg_len(seg_c), an.evaluate_pin(DLs)["value"]))
t = Tool("LENGTH", seg=False)
t.click(V, 0.5 * (sk.pos(sk.curves[end_c]["p"][0]) + sk.pos(sk.curves[end_c]["p"][1])))
DLw = an.add(ctx.scene, {"kind": "length", "a": t._picks[0][0], "lead": [0.5, -0.5, 0.0]})
howW = su.adopt(ctx, DLw)
check("Length of the whole chain (S off) stays a reference, and says how to get one segment",
      howW.startswith("a reference") and "segment" in howW, howW)
SLo = curve_obj([slot_spec()], "slot2", loc=(0, 30, 0))
select(SLo)
bpy.ops.nproto.sketch_constrain()
sk = sko.load(SLo)
arc_c = next(cid for cid, c in sk.curves.items() if c["t"] == "arc" and sk.pos(c["c"])[0] > 2.0)
t = Tool("LENGTH")
t.click(SLo, (5.0, 1.0))
DLa = an.add(ctx.scene, {"kind": "length", "a": t._picks[0][0], "lead": [0.5, 0.0, 0.0]})
howA2 = su.adopt(ctx, DLa)
check("Length on an arc of a chain (a slot's end) drives that arc's length (pi)",
      howA2 == "driving" and sko.load(SLo).relation(su.drive_of(pn._data(DLa))[1]["id"])["on"] == [arc_c]
      and abs(an.evaluate_pin(DLa)["value"] - math.pi) < 1e-9, (howA2, an.evaluate_pin(DLa)["value"]))
rep = su.set_dim(ctx, DLa, "1.5*pi")
sk = sko.load(SLo)
check("typed 1.5 pi: the slot's end has radius 1.5", rep["ok"] and abs(sk.curves[arc_c]["r"] - 1.5) < 1e-7, sk.curves[arc_c]["r"])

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
e_up = next((e for e in sko.load(L1).refs if e["ref"].get("obj") == U_.name), None)
check("a tilted circle as a circle and the sketch's own line are refused, with the reason; a line seen end on becomes its pierce point",
      errs[0] and errs[2] and not errs[1] and e_up is not None and e_up["t"] == "pierce"
      and close(sko.load(L1).pos(e_up["p"][0]), (3, 9)), (errs, e_up))
sko.remove_reference(L1, e_up["id"])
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
check("the Reference tool reads a straight line as a line, a free curve as a curve",
      got is not None and got[1] == "line"
      and su.reference_of(("L", ("L", P_.name, "S0"), np.zeros(3)), {"type": "curve"}, None)[0][1] == "curve")

# --- free curves and faces as references ---------------------------------------------------------------------------------
wipe()
S1 = curve_obj([spec([(0, -2, 0), (2, -1, 0)], order=2, endpoint=True)], "s1", loc=(0.5, 0.2, -1.0), rot=(0, 0, 0.3))
select(S1)
bpy.ops.nproto.sketch_constrain()
Fr = curve_obj([spec([(0, 0, 0), (1, 2, 0.5), (3, 2.5, 1.0), (5, 1, 0.2), (6, -1, 0)], order=4, endpoint=True)], "free",
               loc=(0.3, 1.0, 2.0), rot=(0.2, -0.1, 0.5))
ctx.view_layer.update()


def off_curve(host, cid, other, ref="S0", n=25):
    """How far the sketch curve cid lies from the curve of another object dropped onto the sketch's plane."""
    from blender_nurbs import linesolve, store
    c = linesolve.kernel_curve(features.input_curve(other, ref), store._k()[0])
    Mi = np.linalg.inv(sko.matrix(host))
    skh = sko.load(host)
    worst = 0.0
    for t in np.linspace(c.t0, c.t1, n):
        q = (Mi[:3, :3] @ c.at(t)[1] + Mi[:3, 3])[:2]
        worst = max(worst, float(np.linalg.norm(skh.curve_at(cid, skh.nearest_u(cid, q)) - q)))
    return worst


r_fc = sko.add_reference(S1, pn.element_ref(("S", Fr.name, "S0")), "curve")
sk = sko.load(S1)
e_fc = next(e for e in sk.refs if e["id"] == r_fc)
cfc = sk.curves[e_fc["c"]]
check("a free curve of another object (tilted, off the plane) as a reference: its drop onto the sketch, exactly (its Bezier CVs, held)",
      e_fc["t"] == "curve" and cfc.get("cons") and cfc["order"] == 4 and cfc["bezier"] and len(cfc["p"]) == 7
      and all(p in sk.held for p in cfc["p"]) and off_curve(S1, e_fc["c"], Fr) < 1e-9
      and su.status(S1)[0] == "4 DOF" and len(S1.data.splines) == 1, (cfc, off_curve(S1, e_fc["c"], Fr), su.status(S1)))
bar1 = next(c for c in sk.curves if not sk.curves[c].get("cons"))
tip = sk.curves[bar1]["p"][1]
rep, made = su.relate(S1, "coincident", [("point", tip), ("curve", e_fc["c"])])
sk = sko.load(S1)
sko.drag(S1, {tip: sko.to_world(S1, sk.curve_at(e_fc["c"], 0.8) + np.array([0.05, 0.1]))})      # (past its ends a curve runs on straight)
sk = sko.load(S1)
on_it = lambda: float(np.linalg.norm(sko.load(S1).curve_at(e_fc["c"], sko.load(S1).nearest_u(e_fc["c"], sko.load(S1).pos(tip)))
                                     - sko.load(S1).pos(tip)))
check("the line's end put On the reference curve: it lands on it (3 freedoms left)",
      rep["ok"] and sk.relation(made[0])["t"] == "on" and on_it() < 1e-9 and su.status(S1)[0] == "3 DOF", (on_it(), su.status(S1)))
before = sko.load(S1).pos(tip).copy()
Fr.location.y += 0.7
Fr.rotation_euler.z += 0.2
ctx.view_layer.update()
check("the curve's object moved and turned: the reference is its drop again, and the line's end is still on it",
      off_curve(S1, e_fc["c"], Fr) < 1e-9 and on_it() < 1e-9 and float(np.linalg.norm(sko.load(S1).pos(tip) - before)) > 0.05,
      (off_curve(S1, e_fc["c"], Fr), on_it()))
Fr.data.splines[0].points[2].co = (3.0, 3.5, 1.0, 1.0)
Fr.data.update_tag()
ctx.view_layer.update()
check("a CV of the curve moved: the reference follows the new shape", off_curve(S1, e_fc["c"], Fr) < 1e-9 and on_it() < 1e-9,
      (off_curve(S1, e_fc["c"], Fr), on_it()))
ends0 = [sko.load(S1).curves[e_fc["c"]]["p"][0], sko.load(S1).curves[e_fc["c"]]["p"][-1]]
Fr.data.splines[0].points.add(1)
Fr.data.splines[0].points[5].co = (7.0, -2.0, 0.0, 1.0)
Fr.data.update_tag()
ctx.view_layer.update()
sk = sko.load(S1)
cfc = sk.curves[e_fc["c"]]
check("a point added to the curve (3 spans now): the reference has 10 CVs, its end points keep their ids, the line's end still on it",
      len(cfc["p"]) == 10 and [cfc["p"][0], cfc["p"][-1]] == ends0 and all(p in sk.held for p in cfc["p"])
      and off_curve(S1, e_fc["c"], Fr) < 1e-9 and on_it() < 1e-9 and su.reading(S1)["rep"]["ok"], (len(cfc["p"]), on_it()))
# a sketch curve leaves the reference curve's end with G2
G2c = curve_obj([spec([(0, 0, 0), (1, 0.5, 0), (2, 0.2, 0), (3, 1, 0)], order=4, endpoint=True)], "g2c", loc=(0.5, 0.2, -1.0), rot=(0, 0, 0.3))
select(S1, G2c)
ctx.view_layer.objects.active = S1
bpy.ops.nproto.sketch_constrain()
sk = sko.load(S1)
mine = next(c for c, v in sk.curves.items() if v["t"] == "spline" and not v.get("cons"))
su.relate(S1, "coincident", [("point", sk.curves[mine]["p"][0]), ("point", sk.curves[e_fc["c"]]["p"][-1])])
rep, made = su.relate(S1, "curvature", [("curve", mine), ("curve", e_fc["c"])])
sk = sko.load(S1)
tm, km = sk.end_bend(mine, 0)
tr_, kr = sk.end_bend(e_fc["c"], 1)
check("a sketch curve joined to the reference curve's end with Curvature: it leaves along it with the same bend (G2 with the drop)",
      rep["ok"] and abs(float(tm[0] * tr_[1] - tm[1] * tr_[0])) < 1e-9 and abs(abs(km) - abs(kr)) < 1e-8
      and abs(kr) > 1e-3, (tm, tr_, km, kr))
check("... the reference curve's inner CVs are no points to pick or show; its ends are",
      set(su._curve_colours(su.reading(S1))[1]) & set(sk.curves[e_fc["c"]]["p"]) == set(ends0))
# a tilted circle: an ellipse here
Tc = curve_obj([exact_circle_spec(1.0)], "tilted", loc=(8, 0, 0), rot=(math.radians(60), 0, 0))
ctx.view_layer.update()
got, why = su.reference_of(("L", ("L", Tc.name, "S0"), np.zeros(3)), mpair.spline_el(Tc, "S0"), None, None, S1)
r_el = su.add_reference(ctx, S1, *got)
sk = sko.load(S1)
e_el = next(e for e in sk.refs if e["id"] == r_el)
check("a circle tilted against the sketch is a curve here (the ellipse it drops to), a parallel one a circle",
      got[1] == "curve" and e_el["t"] == "curve" and off_curve(S1, e_el["c"], Tc) < 1e-9
      and su.reference_of(("L", ("L", Tc.name, "S0"), np.zeros(3)), {"type": "circle", "n": sko.matrix(S1)[:3, 2]}, None, None, S1)[0][1]
      == "circle", (got, off_curve(S1, e_el["c"], Tc)))
gone = sko.remove_reference(S1, r_fc)
sk = sko.load(S1)
check("the curve reference removed: its curve, its CVs and the relations on it go (On, Coincident, Curvature)",
      len(gone) == 3 and e_fc["c"] not in sk.curves and not (set(cfc["p"]) & set(sk.points)), (gone, len(sk.points)))

# a face: its outline
wipe()
Bs = curve_obj([rect_spec(4, 2)], "base")
bpy.ops.nproto.extrude(inputs=json.dumps([[Bs.name, "S0"]]), distance=1.0, direction="Z", body="NEW")
Box = ctx.active_object
ctx.view_layer.update()
from blender_nurbs import store as st
faces = st.get_brep(Box).faces()
Mb = sko.matrix(Box)
fmid = lambda f: Mb[:3, :3] @ np.asarray(f.centroid(), float) + Mb[:3, 3]
f_front = next(i for i, f in enumerate(faces) if abs(fmid(f)[1]) < 1e-6)             # the y = 0 wall
f_back = next(i for i, f in enumerate(faces) if abs(fmid(f)[1] - 2.0) < 1e-6)        # the y = 2 wall
Sx = curve_obj([spec([(0.5, 0.2, 0), (1.5, 0.6, 0)], order=2, endpoint=True)], "sx", loc=(0, -3, 0), rot=(math.radians(90), 0, 0))
select(Sx)
bpy.ops.nproto.sketch_constrain()
ids = su.add_reference(ctx, Sx, pn.element_ref(("F", Box.name, f_front), at=fmid(faces[f_front])), "face")
sk = sko.load(Sx)
es = [e for e in sk.refs if e["id"] in ids]
segs = sorted(tuple(sorted(tuple(np.round(sk.pos(p), 6)) for p in e["p"])) for e in es)
check("a face as a reference: its outline, a held line for each of its 4 edges (a wall seen face on: a 4 x 1 rectangle), one group",
      len(ids) == 4 and all(e["t"] == "line" for e in es) and len({e.get("g") for e in es}) == 1 and es[0].get("g")
      and segs == sorted([((0.0, 0.0), (4.0, 0.0)), ((0.0, 1.0), (4.0, 1.0)), ((0.0, 0.0), (0.0, 1.0)), ((4.0, 0.0), (4.0, 1.0))])
      and su.status(Sx)[0] == "4 DOF", (segs, su.status(Sx)))
check("... the same face again adds nothing", su.add_reference(ctx, Sx, pn.element_ref(("F", Box.name, f_front), at=fmid(faces[f_front])), "face") == ids
      and len(sko.load(Sx).refs) == 4)
Sz = curve_obj([spec([(0.5, 0.2, 0), (1.5, 0.6, 0)], order=2, endpoint=True)], "sz", loc=(0, 0, -1))
select(Sz)
bpy.ops.nproto.sketch_constrain()
ids_z = su.add_reference(ctx, Sz, pn.element_ref(("F", Box.name, f_back), at=fmid(faces[f_back])), "face")
sk = sko.load(Sz)
ez = [e for e in sk.refs if e["id"] in ids_z]
check("a wall seen edge on: its top and bottom edge fall onto one line (one reference), its upright edges are left out",
      len(ids_z) == 1 and ez[0]["t"] == "line" and close(sorted(tuple(np.round(sk.pos(p), 6)) for p in ez[0]["p"]), [(0, 2), (4, 2)]),
      [(e["t"], [tuple(sk.pos(p)) for p in e["p"]]) for e in ez])
Cy = curve_obj([exact_circle_spec(1.5)], "disc", loc=(10, 0, 0))
bpy.ops.nproto.extrude(inputs=json.dumps([[Cy.name, "S0"]]), distance=2.0, direction="Z", body="NEW")
Cyl = ctx.active_object
ctx.view_layer.update()
ids_c = su.add_reference(ctx, Sz, pn.element_ref(("F", Cyl.name, 0), at=(11.5, 0.0, 1.0)), "face")
sk = sko.load(Sz)
ec = [e for e in sk.refs if e["id"] in ids_c]
check("a cylinder's wall seen from its end: one held circle (both rims fall onto it; the seam is seen end on)",
      [e["t"] for e in ec] == ["circle"] and abs(sk.curves[ec[0]["c"]]["r"] - 1.5) < 1e-6 and close(sk.pos(ec[0]["p"][0]), (10, 0), 1e-6),
      [(e["t"], [tuple(sk.pos(p)) for p in e["p"]]) for e in ec])
got, why = su.reference_of(("F", ("F", Box.name, f_front), fmid(faces[f_front])), None, None, None, Sx)
check("the Reference tool reads a face as a face", got is not None and got[1] == "face" and got[0]["t"] == "F", (got, why))

# --- relations in 3D: where other geometry meets the sketch's plane -------------------------------------------------------
# a pierce point: a profile's end on a rail
Rail = curve_obj([spec([(1, 1, -3), (1.5, 2, -1), (1.0, 3, 1), (2, 3, 3)], order=4, endpoint=True)], "rail")
ctx.view_layer.update()
from blender_nurbs import linesolve
crail = linesolve.kernel_curve(features.input_curve(Rail, "S0"), st._k()[0])
r_pc = sko.add_reference(Sz, pn.element_ref(("S", Rail.name, "S0"), at=(1.4, 2.0, -1.0)), "pierce")
sk = sko.load(Sz)
e_pc = next(e for e in sk.refs if e["id"] == r_pc)
Wpc = np.asarray(sko.to_world(Sz, sk.pos(e_pc["p"][0])), float)
on_rail = lambda W: float(np.linalg.norm(crail.at(linesolve.nearest_t(crail, W))[1] - W))
check("a pierce point: where a rail curve goes through the sketch's plane (on the plane and on the rail, in 3D)",
      e_pc["t"] == "pierce" and e_pc["p"][0] in sk.held and abs(Wpc[2] + 1.0) < 1e-9 and on_rail(Wpc) < 1e-7
      and "Pierce" in [g[1] for g in su.glyph_sites(sk)], (Wpc, on_rail(Wpc)))
barz = next(c for c in sk.curves if not sk.curves[c].get("cons"))
su.relate(Sz, "coincident", [("point", sk.curves[barz]["p"][0]), ("point", e_pc["p"][0])])
Sz.location.z = 0.5
ctx.view_layer.update()
sko.solve(Sz)
sk = sko.load(Sz)
Wend = np.asarray(sko.to_world(Sz, sk.pos(sk.curves[barz]["p"][0])), float)
check("the profile's end Coincident with it, and the sketch's plane moved up: the end is where the rail goes through the plane now",
      abs(Wend[2] - 0.5) < 1e-9 and on_rail(Wend) < 1e-7 and float(np.linalg.norm(Wend - Wpc)) > 0.5, (Wend, on_rail(Wend)))
Rail.location.x += 2.0
ctx.view_layer.update()
crail = linesolve.kernel_curve(features.input_curve(Rail, "S0"), st._k()[0])
Wend2 = np.asarray(sko.to_world(Sz, sko.load(Sz).pos(sko.load(Sz).curves[barz]["p"][0])), float)
check("the rail moved: the profile's end follows it", on_rail(Wend2) < 1e-7 and abs(Wend2[0] - Wend[0] - 2.0) < 1e-7, (Wend2, on_rail(Wend2)))
Far = curve_obj([spec([(0, 0, 5), (1, 0, 6), (2, 0, 9)], order=3, endpoint=True)], "far")
ctx.view_layer.update()
try:
    sko.add_reference(Sz, pn.element_ref(("S", Far.name, "S0")), "pierce")
    miss = ""
except SketchError as exc:
    miss = str(exc)
check("a curve that does not reach the plane has no pierce point", "through" in miss, miss)
Ring = curve_obj([exact_circle_spec(2.0)], "ring", loc=(20, 0, 0.5), rot=(math.radians(90), 0, 0))       # crosses the plane twice
ctx.view_layer.update()
r_a = sko.add_reference(Sz, pn.element_ref(("S", Ring.name, "S0"), at=(22.0, 0.0, 0.5)), "pierce")
r_b = sko.add_reference(Sz, pn.element_ref(("S", Ring.name, "S0"), at=(18.0, 0.0, 0.5)), "pierce")
sk = sko.load(Sz)
xa, xb = (float(sk.pos(next(e for e in sk.refs if e["id"] == r)["p"][0])[0]) for r in (r_a, r_b))
check("a curve that goes through twice: the place nearest the click (both can be references)",
      r_a != r_b and abs(xa - 22.0) < 1e-6 and abs(xb - 18.0) < 1e-6, (xa, xb))

# a plane's trace
r_tr = sko.add_reference(Sz, pn.element_ref(("F", Box.name, f_back), at=fmid(faces[f_back])), "trace")
sk = sko.load(Sz)
e_tr = next(e for e in sk.refs if e["id"] == r_tr)
check("a flat face's trace: the line its plane cuts the sketch in, as long as the face is wide (y = 2, x 0 to 4)",
      e_tr["t"] == "trace" and close(sorted(tuple(np.round(sk.pos(p), 6)) for p in e_tr["p"]), [(0, 2), (4, 2)], 1e-6)
      and sk.curves[e_tr["c"]].get("cons"), [tuple(sk.pos(p)) for p in e_tr["p"]])
try:
    sko.add_reference(Sx, pn.element_ref(("F", Box.name, f_front), at=fmid(faces[f_front])), "trace")
    par = ""
except SketchError as exc:
    par = str(exc)
check("a plane parallel to the sketch has no trace", "parallel" in par, par)

# two sketches on two planes: G1 and G2 between their curves, in 3D
wipe()
A = curve_obj([spec([(-3, 2, 0), (-2, 1.5, 0), (-1, 1.2, 0), (0, 0.4, 0)], order=4, endpoint=True)], "skA")
select(A)
bpy.ops.nproto.sketch_constrain()
B = curve_obj([spec([(0.3, 0.5, 0), (1, 1.0, 0), (2, 0.8, 0), (3, 2, 0)], order=4, endpoint=True)], "skB", rot=(math.radians(60), 0, 0))
select(B)
bpy.ops.nproto.sketch_constrain()
ctx.view_layer.update()
gotA, _ = su.reference_of(("L", ("L", B.name, "S0"), np.zeros(3)), None, None, "trace", A)
rA = su.add_reference(ctx, A, *gotA)
ska = sko.load(A)
eA = next(e for e in ska.refs if e["id"] == rA)
ca = next(c for c in ska.curves if not ska.curves[c].get("cons"))
check("the trace of another sketch's plane (60 degrees about X): the X axis, held; it follows that sketch's transform only",
      gotA == ({"t": "obj", "obj": B.name}, "trace") and all(abs(ska.pos(p)[1]) < 1e-9 for p in eA["p"]) and eA.get("span")
      and sko.ref_objects(A) == set() and su.referenced(A) == {B.name}, ([tuple(ska.pos(p)) for p in eA["p"]], eA))
su.relate(A, "coincident", [("point", ska.curves[ca]["p"][-1]), ("curve", eA["c"])])
repA, _ = su.relate(A, "tangent", [("curve", ca), ("curve", eA["c"])])
# B: the end of A's curve where it meets B's plane, B's curve from there, tangent to the trace of A's plane
rP = su.add_reference(ctx, B, pn.element_ref(("S", A.name, "S0"), at=sko.to_world(A, sko.load(A).pos(sko.load(A).curves[ca]["p"][-1]))), "pierce")
gotB, _ = su.reference_of(("L", ("L", A.name, "S0"), np.zeros(3)), None, None, "trace", B)
rB = su.add_reference(ctx, B, *gotB)
skb = sko.load(B)
eP, eB = (next(e for e in skb.refs if e["id"] == r) for r in (rP, rB))
cb = next(c for c in skb.curves if not skb.curves[c].get("cons"))
su.relate(B, "coincident", [("point", skb.curves[cb]["p"][0]), ("point", eP["p"][0])])
repB, _ = su.relate(B, "tangent", [("curve", cb), ("curve", eB["c"])])


def joint3d():
    """(gap, sine of the angle between the two tangents, the two end curvatures) of A's end and B's start, in the world."""
    sa, sb = sko.load(A), sko.load(B)
    Ma, Mb_ = sko.matrix(A), sko.matrix(B)
    ua, ub = sa.basis(ca).t1, sb.basis(cb).t0
    Pa, Ta = sa.curve_at(ca, ua, 1)
    Pb, Tb = sb.curve_at(cb, ub, 1)
    Wa, Wb = Ma[:3, :2] @ Pa + Ma[:3, 3], Mb_[:3, :2] @ Pb + Mb_[:3, 3]
    Da, Db = Ma[:3, :2] @ Ta, Mb_[:3, :2] @ Tb
    Da, Db = Da / np.linalg.norm(Da), Db / np.linalg.norm(Db)
    return float(np.linalg.norm(Wa - Wb)), float(np.linalg.norm(np.cross(Da, Db))), float(Da @ Db), sa.curvature(ca, ua), sb.curvature(cb, ub)


gap, sine, cosine, ka, kb = joint3d()
check("two curves on two planes, each Tangent to the other plane's trace where they meet: joined and G1 in 3D",
      repA["ok"] and repB["ok"] and gap < 1e-6 and sine < 1e-9 and cosine > 0.0, (gap, sine, cosine))
check("... each sketch may refer to the other this way (a trace follows a transform, a pierce point a curve): no circle",
      len(sko.load(A).refs) == 1 and len(sko.load(B).refs) == 2)
endA = sko.load(A).curves[ca]["p"][-1]
sko.drag(A, {endA: sko.to_world(A, (1.2, 0.0))})
ctx.view_layer.update()
gap, sine, cosine, ka, kb = joint3d()
check("A's end dragged along the trace: B's curve follows it, still joined and G1 in 3D",
      abs(sko.load(A).pos(endA)[0] - 1.2) < 1e-9 and gap < 1e-6 and sine < 1e-9, (sko.load(A).pos(endA), gap, sine))
su.relate(A, "curvature", [("curve", ca), ("curve", eA["c"])])
ctx.view_layer.update()
su.relate(B, "curvature", [("curve", cb), ("curve", eB["c"])])
gap, sine, cosine, ka, kb = joint3d()
check("Curvature with the trace in both: no bend at the joint on either side (G2 in 3D)",
      gap < 1e-6 and sine < 1e-9 and abs(ka) < 1e-9 and abs(kb) < 1e-9, (gap, sine, ka, kb))
B.rotation_euler.x = math.radians(35)
ctx.view_layer.update()
gap, sine, cosine, ka, kb = joint3d()
check("B's plane turned to 35 degrees: both sketches follow, still joined, G1 and G2", gap < 1e-6 and sine < 1e-9 and abs(ka) < 1e-9
      and abs(kb) < 1e-9, (gap, sine, ka, kb))
B.rotation_euler.x = 0.0
ctx.view_layer.update()
sko.solve(A)
check("B's plane turned into A's: the trace is gone (marked stale), the sketch stays as it was",
      next(e for e in sko.load(A).refs if e["id"] == rA).get("stale") and "Trace ?" in [g[1] for g in su.glyph_sites(sko.load(A))])

# --- tangent and curvature in a free-form curve's middle; a curved face's section as a reference -------------------------------
wipe()
from blender_nurbs import sketchsolve as sso
import time as _time
cr2 = lambda a, b: float(a[0] * b[1] - a[1] * b[0])
un2 = lambda v: np.asarray(v, float) / np.linalg.norm(v)
CV5 = np.array([(0, 0), (1, 2), (3, 2.5), (5, 1), (6, -1)], float)
b5 = sso.Basis(5, 4)
Cm, Tm = (r @ CV5 for r in b5.rows(0.9, 1))
tm = un2(Tm)
Cn, Tn = (r @ CV5 for r in b5.rows(1.5, 1))
tn = un2(Tn)
z3 = lambda uv: tuple(float(x) for x in uv) + (0.0,)
Tg = curve_obj([spec([z3(p) for p in CV5], order=4, endpoint=True),
                spec([z3(Cm - 1.5 * tm), z3(Cm + 1.5 * tm)], order=2, endpoint=True),          # touches at u = 0.9, ends off the curve
                spec([z3(Cn), z3(Cn + 2.0 * tn)], order=2, endpoint=True)],                    # leaves the curve at u = 1.5 along it
               "touch", loc=(1, 2, 3), rot=(0.3, 0.2, 0.1))
select(Tg)
bpy.ops.nproto.sketch_constrain()
sk = sko.load(Tg)
fc = next(c for c, v in sk.curves.items() if v["t"] == "spline")
l1, l2 = sorted(c for c, v in sk.curves.items() if v["t"] == "line")
mids = [r for r in sk.relations if r["t"] == "tangent" and r.get("mid")]
by = {r["on"][1]: r for r in mids}
check("Constrain reads a line that touches a free-form curve in its middle as Tangent there, and one that leaves it along it as "
      "On + Tangent", len(mids) == 2 and all(r["on"][0] == fc for r in mids) and abs(by[l1].get("u", 9) - 0.9) < 1e-4
      and ("on", [sk.curves[l2]["p"][0], fc]) in [(r["t"], r["on"]) for r in sk.relations] and su.status(Tg)[0] == "15 DOF",
      ([(r["t"], r["on"], r.get("u")) for r in sk.relations], su.status(Tg)))
gl = [g for g in su.glyph_sites(sk) if g[0] in (by[l1]["id"], by[l2]["id"])]
check("... each shows one T where the two touch", len(gl) == 2 and all(g[1] == "T" for g in gl)
      and close(next(g[2] for g in gl if g[0] == by[l1]["id"]), Cm, 1e-4) and close(next(g[2] for g in gl if g[0] == by[l2]["id"]), Cn, 1e-4),
      gl)
for q_ in sk.curves[fc]["p"]:
    su.relate(Tg, "fix", [("point", q_)])
sk = sko.load(Tg)
far = sk.curves[l1]["p"][1]
rep = sko.drag(Tg, {far: sko.to_world(Tg, (6.0, 1.2))})
sk = sko.load(Tg)
A_, B_ = sk._seg(l1)
ut = sk.relation(by[l1]["id"])["u"]
Ct, Tt = sk.curve_at(fc, ut, 1)
check("... the curve fixed and the touching line's end dragged: it rolls along the curve (the touching place moved on)",
      rep["solved"] and ut > 1.0 and abs(cr2(un2(B_ - A_), Ct - A_)) < 1e-9 and abs(cr2(un2(B_ - A_), un2(Tt))) < 1e-9, (ut, rep["problems"]))
wipe()
W2 = curve_obj([spec([(0, 0, 0), (1, 3, 0), (2, -3, 0), (3, 3, 0), (4, -3, 0), (5, 0, 0)], order=4, endpoint=True),
                spec([(0, 2.5, 0), (5, 2.2, 0)], order=2, endpoint=True)], "wavy")
select(W2)
bpy.ops.nproto.sketch_constrain()
sk = sko.load(W2)
wc = next(c for c, v in sk.curves.items() if v["t"] == "spline")
wl = next(c for c, v in sk.curves.items() if v["t"] == "line")
check("T applies to a line and a free-form curve that do not meet", "tangent" in su.applicable(sk, [("curve", wl), ("curve", wc)]))
for q_ in sk.curves[wc]["p"]:
    su.relate(W2, "fix", [("point", q_)])
rep, made = su.relate(W2, "tangent", [("curve", wl), ("curve", wc)], {("curve", wc): (1.9, -0.5)})
sk = sko.load(W2)
rl = sk.relation(made[0])
Ct, Tt = sk.curve_at(wc, rl["u"], 1)
A_, B_ = sk._seg(wl)
check("Tangent on a line and a wavy curve clicked in its valley: the line touches it there, not at the nearer crest",
      rep["ok"] and rl.get("mid") and Ct[1] < 0.0 and abs(cr2(un2(B_ - A_), Ct - A_)) < 1e-9 and abs(cr2(un2(B_ - A_), un2(Tt))) < 1e-9
      and su.status(W2)[0] == "3 DOF", (rl, Ct, su.status(W2)))
rep, made = su.relate(W2, "curvature", [("curve", wl), ("curve", wc)], {("curve", wc): (1.9, -0.5)})
sk = sko.load(W2)
rl = sk.relation(made[0])
Ct, Tt = sk.curve_at(wc, rl["u"], 1)
A_, B_ = sk._seg(wl)
check("Curvature on the same pair: it replaces the Tangent, and the line lies along the curve at the inflection nearest the click",
      rep["ok"] and rl.get("slide") and not [r for r in sk.relations if r["t"] == "tangent"] and abs(sk.curvature(wc, rl["u"])) < 1e-9
      and abs(cr2(un2(B_ - A_), Ct - A_)) < 1e-9 and abs(cr2(un2(B_ - A_), un2(Tt))) < 1e-9 and abs(Ct[0] - 1.9) < 0.8,
      (rl, Ct, sk.curvature(wc, rl["u"]), su.status(W2)))
gl = [g for g in su.glyph_sites(sk) if g[0] == rl["id"]]
check("... its G2 mark is shown at that place", len(gl) == 1 and gl[0][1] == "G2" and close(gl[0][2], Ct, 1e-6), gl)

# two free-form curves that touch in their middles
wipe()
cb_ = np.array([(1, 5), (2, 3.2), (3.5, 3.0), (5, 4), (6, 6)], float)
Ct_, Tt_ = (r @ CV5 for r in b5.rows(0.8, 1))
Cb_, Tb_ = (r @ cb_ for r in b5.rows(0.9, 1))
ang_ = math.atan2(Tt_[1], Tt_[0]) - math.atan2(Tb_[1], Tb_[0])
rot_ = np.array([[math.cos(ang_), -math.sin(ang_)], [math.sin(ang_), math.cos(ang_)]])
cb2 = (cb_ - Cb_) @ rot_.T + Ct_                        # turned and moved to touch the first curve at its u = 0.8
T2 = curve_obj([spec([z3(p) for p in CV5], order=4, endpoint=True), spec([z3(p) for p in cb2], order=4, endpoint=True)],
               "kiss", loc=(1, 2, 3), rot=(0.3, 0.2, 0.1))
select(T2)
bpy.ops.nproto.sketch_constrain()
sk = sko.load(T2)
mids = [r for r in sk.relations if r["t"] == "tangent" and r.get("mid")]
ca_, cb_id = sorted(c for c, v in sk.curves.items() if v["t"] == "spline")
check("Constrain reads two free-form curves that touch in their middles as Tangent there (19 freedoms: 20 - 1)",
      len(mids) == 1 and mids[0].get("slide") and sorted(mids[0]["on"]) == [ca_, cb_id] and su.status(T2)[0] == "19 DOF"
      and min(abs(mids[0]["u"] - 0.8), abs(mids[0]["u"] - 0.9)) < 1e-3, ([(r["t"], r["on"], r.get("u"), r.get("v")) for r in sk.relations], su.status(T2)))
for q_ in sk.curves[ca_]["p"]:
    su.relate(T2, "fix", [("point", q_)])
sk = sko.load(T2)
rep = sko.drag(T2, {sk.curves[cb_id]["p"][0]: sko.to_world(T2, sk.pos(sk.curves[cb_id]["p"][0]) + np.array([-0.8, 0.6]))})
sk = sko.load(T2)
rl = sk.relation(mids[0]["id"])
(Xa, Ta_), (Xb, Tb2) = sk.curve_at(rl["on"][0], rl["u"], 1), sk.curve_at(rl["on"][1], rl["v"], 1)
check("... one fixed, a CV of the other dragged: they still touch, further along",
      rep["solved"] and float(np.linalg.norm(Xa - Xb)) < 1e-9 and abs(cr2(un2(Ta_), un2(Tb2))) < 1e-9
      and abs(rl["u"] - mids[0]["u"]) > 1e-3, (float(np.linalg.norm(Xa - Xb)), mids[0]["u"], rl["u"]))
gl = [g for g in su.glyph_sites(sk) if g[0] == rl["id"]]
check("... one T where they touch", len(gl) == 1 and gl[0][1] == "T" and close(gl[0][2], Xa, 1e-6), gl)

# Constrain reads the bend as well: a line through a curve's inflection along it, a curve's own circle of curvature,
# two curves that kiss
wipe()
WV = np.array([(0, 0), (1, 2), (3, 2.5), (4, 0.5), (5, -1.5), (7, -1), (8, 1)], float)        # (point-symmetric: its
b7 = sso.Basis(7, 4)                                                                        # inflection is at u = 2)
Ci_, Ti_ = (r @ WV for r in b7.rows(2.0, 1))
Ck_, Tk_, C2k_ = (r @ WV for r in b7.rows(0.8, 2))
kk_ = cr2(Tk_, C2k_) / float(np.linalg.norm(Tk_)) ** 3
cen_ = Ck_ + np.array([-Tk_[1], Tk_[0]]) / float(np.linalg.norm(Tk_)) / kk_                 # the centre of curvature at u = 0.8
oc_ = Sketch()
oc_sp = oc_.spline([tuple(p) for p in WV], order=4)
oc_ci = oc_.circle(tuple(cen_), abs(1.0 / kk_))
sko.infer(oc_, [oc_ci])
check("... and a circle that is a curve's circle of curvature as Curvature there (the place found by the bend)",
      [(r["t"], r.get("slide"), r.get("side"), round(r.get("u", -1), 3)) for r in oc_.relations if r.get("mid")]
      == [("curvature", 1, 1 if kk_ > 0 else -1, 0.8)], [(r["t"], r["on"], r.get("u"), r.get("side")) for r in oc_.relations])
BD = curve_obj([spec([z3(p) for p in WV], order=4, endpoint=True),
                spec([z3(Ci_ - 1.2 * un2(Ti_)), z3(Ci_ + 1.5 * un2(Ti_))], order=2, endpoint=True)], "bend",
               loc=(1, 2, 3), rot=(0.3, 0.2, 0.1))
select(BD)
bpy.ops.nproto.sketch_constrain()
sk = sko.load(BD)
got_ = [(r["t"], r.get("slide"), round(r.get("u", -1), 4)) for r in sk.relations if r.get("mid")]
check("Constrain reads a line that lies along a curve through its inflection as Curvature there (not only Tangent)",
      got_ == [("curvature", 1, 2.0)], ([(r["t"], r["on"], r.get("u")) for r in sk.relations], su.status(BD)))
wipe()
A0_ = np.array([(0, 0), (1, 2), (3, 2.5), (5, 1), (6, -1)], float)
B0_ = np.array([(0.3, 1.2), (1.4, 3.4), (3.0, 3.1), (4.6, 2.4), (5.6, 0.2)], float)
ks_ = Sketch()
ka_ = ks_.spline([tuple(p) for p in A0_], order=4)
for q_ in ks_.curves[ka_]["p"]:
    ks_.add("fix", q_)
kb_ = ks_.spline([tuple(p) for p in B0_], order=4)
ks_.add("curvature", kb_, ka_)
ks_.solve()                                             # (the solver makes the second curve kiss the first)
KS = curve_obj([spec([z3(p) for p in A0_], order=4, endpoint=True),
                spec([z3(ks_.pos(q_)) for q_ in ks_.curves[kb_]["p"]], order=4, endpoint=True)], "kissing",
               loc=(1, 2, 3), rot=(0.3, 0.2, 0.1))
select(KS)
bpy.ops.nproto.sketch_constrain()
sk = sko.load(KS)
got_ = [(r["t"], r.get("slide")) for r in sk.relations if r.get("mid")]
check("Constrain reads two free-form curves that kiss in their middles as Curvature (18 freedoms: 20 - 2)",
      got_ == [("curvature", 1)] and su.status(KS)[0] == "18 DOF", ([(r["t"], r["on"], r.get("u"), r.get("v")) for r in sk.relations],
                                                                   su.status(KS)))

# a curved face's section
wipe()
Cy = curve_obj([exact_circle_spec(1.5)], "disc", loc=(10, 0, 0))
bpy.ops.nproto.extrude(inputs=json.dumps([[Cy.name, "S0"]]), distance=4.0, direction="Z", body="NEW")
Cyl = ctx.active_object
Ff = curve_obj([spec([(0, 0, 0), (1, 1.5, 0), (2.5, -0.5, 0), (4, 1, 0), (5, 0.2, 0)], order=4, endpoint=True)], "ff")
bpy.ops.nproto.extrude(inputs=json.dumps([[Ff.name, "S0"]]), distance=3.0, direction="Z", body="SURFACE")
Sheet = ctx.active_object
ctx.view_layer.update()
Sq = curve_obj([spec([(0.5, 0.2, 0), (1.5, 0.6, 0)], order=2, endpoint=True)], "sq", loc=(10, 0, 2), rot=(0.5, 0, 0))
select(Sq)
bpy.ops.nproto.sketch_constrain()
wall = next(i for i, f in enumerate(st.get_brep(Cyl).faces()) if not f.surface().is_planar())
got, why = su.reference_of(("F", ("F", Cyl.name, wall), np.array([11.5, 0.0, 2.0])), None, None, "trace", Sq)
t0_ = _time.perf_counter()
r_se = su.add_reference(ctx, Sq, *got)
t_add = _time.perf_counter() - t0_
sk = sko.load(Sq)
e_se = next(e for e in sk.refs if e["id"] == r_se)
cse = sk.curves[e_se["c"]]
ts_ = np.linspace(sk.basis(e_se["c"]).t0, sk.basis(e_se["c"]).t1, 201)
Wse = np.array([sko.to_world(Sq, sk.curve_at(e_se["c"], t)) for t in ts_], float)
rad = np.linalg.norm((Wse - np.array([10.0, 0.0, 0.0]))[:, :2], axis=1)
check("Trace on a curved face: its section, the curve it cuts the sketch's plane in (a cylinder cut at a slant: the exact "
      "ellipse, the circle's own 9 weighted CVs slid along the cylinder -- the kernel's own section is 4e-5 off)",
      got[1] == "section" and e_se["t"] == "section" and cse.get("cons") and cse["order"] == 3 and len(cse["p"]) == 9
      and cse.get("w") and all(p in sk.held for p in cse["p"])
      and float(np.abs(rad - 1.5).max()) < 1.5e-8 and "Section" in [g[1] for g in su.glyph_sites(sk)],
      (got[1], len(cse["p"]), float(np.abs(rad - 1.5).max()), f"{t_add * 1e3:.0f} ms"))
check("... a reference's points are given to the solver, not solved for: nothing of it is free, and it adds no freedoms",
      not any(any(sk.check()["free"][p]) for p in cse["p"]) and sk.check()["dof"] == 4, sk.check()["dof"])
check("... a closed section starts and stops in one place, and reaches all the way round",
      close(sk.pos(cse["p"][0]), sk.pos(cse["p"][-1]), 1e-12) and float(np.ptp(np.arctan2(Wse[:, 1], Wse[:, 0] - 10.0))) > 6.0)
flat = next(i for i, f in enumerate(st.get_brep(Cyl).faces()) if f.surface().is_planar())
gotf, _ = su.reference_of(("F", ("F", Cyl.name, flat), np.asarray(sko.matrix(Cyl)[:3, :3] @ np.asarray(st.get_brep(Cyl).faces()[flat].centroid(), float)
                                                                  + sko.matrix(Cyl)[:3, 3])), None, None, "trace", Sq)
check("... a flat face in the same mode is still a plane's trace", gotf[1] == "trace", gotf)
# a line that ends on the section and is Tangent to it is tangent to the face
bar = next(c for c in sk.curves if not sk.curves[c].get("cons"))
p0 = sk.curves[bar]["p"][0]
t0_ = _time.perf_counter()
su.relate(Sq, "coincident", [("point", p0), ("curve", e_se["c"])])
rep, made = su.relate(Sq, "tangent", [("curve", bar), ("curve", e_se["c"])])
t_rel = _time.perf_counter() - t0_
sk = sko.load(Sq)
Wa, Wb = (np.asarray(sko.to_world(Sq, sk.pos(p)), float) for p in sk.curves[bar]["p"])
nrm = np.array([Wa[0] - 10.0, Wa[1], 0.0]) / 1.5
check("a sketch line that ends On the section, Tangent to it: it leaves the face along the face (square to the face's normal there)",
      rep["ok"] and sk.relation(made[0]).get("mid") and abs(float(np.linalg.norm((Wa - np.array([10.0, 0.0, 0.0]))[:2])) - 1.5) < 1e-7
      and abs(float(un2(Wb - Wa) @ nrm)) < 1e-7, (float(un2(Wb - Wa) @ nrm), f"{t_rel * 1e3:.0f} ms for 2 relations"))
t0_ = _time.perf_counter()
rep = sko.drag(Sq, {p0: sko.to_world(Sq, (-1.0, 1.2))})
t_drag = _time.perf_counter() - t0_
sk = sko.load(Sq)
Wa, Wb = (np.asarray(sko.to_world(Sq, sk.pos(p)), float) for p in sk.curves[bar]["p"])
nrm = np.array([Wa[0] - 10.0, Wa[1], 0.0]) / 1.5
check("... its end dragged round the section: still on the face and along it",
      rep["solved"] and abs(float(np.linalg.norm((Wa - np.array([10.0, 0.0, 0.0]))[:2])) - 1.5) < 1e-7 and abs(float(un2(Wb - Wa) @ nrm)) < 1e-7
      and Wa[0] < 10.0, (Wa, float(un2(Wb - Wa) @ nrm), f"{t_drag * 1e3:.0f} ms"))
Cyl.location.x += 0.5
ctx.view_layer.update()
sko.follow_refs(Sq)
sk = sko.load(Sq)
Wa = np.asarray(sko.to_world(Sq, sk.pos(sk.curves[bar]["p"][0])), float)
check("the cylinder moved: the section and the line's end follow it",
      abs(float(np.linalg.norm((Wa - np.array([10.5, 0.0, 0.0]))[:2])) - 1.5) < 1e-7, Wa)
Cyl.location.z += 20.0
ctx.view_layer.update()
sko.follow_refs(Sq)
check("... moved away from the plane: the section is marked stale and stays where it was",
      next(e for e in sko.load(Sq).refs if e["id"] == r_se).get("stale") is True)
# a free-form face
So = curve_obj([spec([(0.5, 0.2, 0), (1.5, 0.6, 0)], order=2, endpoint=True)], "so", loc=(0, 0, 1.5), rot=(0.3, 0.2, 0.0))
select(So)
bpy.ops.nproto.sketch_constrain()
r_ff = sko.add_reference(So, pn.element_ref(("F", Sheet.name, 0), at=(2.5, 0.3, 1.5)), "section")
sk = sko.load(So)
e_ff = next(e for e in sk.refs if e["id"] == r_ff)
tsf = np.linspace(sk.basis(e_ff["c"]).t0, sk.basis(e_ff["c"]).t1, 81)
Pff = np.array([tuple(np.float32(x) for x in p) for p in ((0, 0), (1, 1.5), (2.5, -0.5), (4, 1), (5, 0.2))], float)
bff = sso.Basis(5, 4)                                   # (the wall stands on this curve: a point is on it when its x, y are)
offs = []
for t in tsf:
    w_ = np.asarray(sko.to_world(So, sk.curve_at(e_ff["c"], t)), float)
    offs.append(float(np.linalg.norm(bff.rows(bff.nearest(Pff, w_[:2]))[0] @ Pff - w_[:2])))
ends_w = [np.asarray(sko.to_world(So, sk.pos(sk.curves[e_ff["c"]]["p"][k])), float) for k in (0, -1)]
check("a free-form extruded face's section: exact (the profile's own cubic pieces), and it stops on the face's outline",
      sk.curves[e_ff["c"]]["order"] == 4 and len(sk.curves[e_ff["c"]]["p"]) == 7 and not sk.curves[e_ff["c"]].get("w") and
      max(offs) < 5e-8 and all(min(abs(w[2]), abs(w[2] - 3.0)) > 1e-3 for w in ends_w) and
      all(min(float(np.linalg.norm(w[:2] - e)) for e in ((0.0, 0.0), (5.0, 0.2))) < 1e-6 for w in ends_w),
      (max(offs), len(sk.curves[e_ff["c"]]["p"]), ends_w))
# the cylinder primitive (4 spans and 5 rows of CVs along its length): the same closed form, from its first and last row
bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=1.0, height=8.0, caps=False)
Tube = ctx.active_object
Tube.rotation_euler, Tube.location = (0.0, 1.2, 0.0), (50.0, -5.0, 0.0)
ctx.view_layer.update()
St = curve_obj([spec([(0.5, 0.2, 0), (1.5, 0.6, 0)], order=2, endpoint=True)], "st", loc=(50, 0, 0))
select(St)
bpy.ops.nproto.sketch_constrain()
r_tu = sko.add_reference(St, pn.element_ref(("F", Tube.name, 0), at=(50.0 + math.sin(1.2), -5.0, 1.0)), "section")
sk = sko.load(St)
ctu = sk.curves[next(e for e in sk.refs if e["id"] == r_tu)["c"]]
ctu_id = next(e for e in sk.refs if e["id"] == r_tu)["c"]
Wtu = np.array([sko.to_world(St, sk.curve_at(ctu_id, t)) for t in np.linspace(sk.basis(ctu_id).t0, sk.basis(ctu_id).t1, 161)], float)
cs_ = math.cos(float(np.float32(1.2)))
offt = np.abs(np.hypot((Wtu[:, 0] - 50.0) * cs_, Wtu[:, 1] + 5.0) - 1.0)
check("a cylinder with several rows of CVs along its length (the primitive), cut at a slant across its knot lines: the exact "
      "ellipse again, in rational arcs", ctu["order"] == 3 and ctu.get("w") and len(ctu["p"]) <= 21 and float(offt.max()) < 2e-7
      and float(np.ptp(Wtu[:, 0])) > 5.0, (ctu["order"], len(ctu["p"]), float(offt.max())))
# a cone: exact again (a conic); a revolved free-form profile: no closed form, quintic pieces through exact points
# of the cut with the cut's own direction and bend, as many as bring it within 1e-8 of the face's size
Kp = curve_obj([spec([(21, 0, 0), (22, 0, 3)], order=2, endpoint=True)], "kp")
bpy.ops.nproto.revolve(inputs=json.dumps([[Kp.name, "S0"]]), angle=360.0, axis="PICKED", axis_point=(20, 0, 0), axis_dir=(0, 0, 1))
Cone = ctx.active_object
vp_ = [(1.0, 0.0), (2.0, 1.0), (0.75, 2.0), (1.5, 3.0)]
Vp = curve_obj([spec([(30 + r_, 0, z_) for r_, z_ in vp_], order=4, endpoint=True)], "vp")
bpy.ops.nproto.revolve(inputs=json.dumps([[Vp.name, "S0"]]), angle=360.0, axis="PICKED", axis_point=(30, 0, 0), axis_dir=(0, 0, 1))
Vase = ctx.active_object
ctx.view_layer.update()
Sc = curve_obj([spec([(0.5, 0.2, 0), (1.5, 0.6, 0)], order=2, endpoint=True)], "sc", loc=(20, 0, 1.5), rot=(0.25, 0.1, 0.0))
select(Sc)
bpy.ops.nproto.sketch_constrain()
r_co = sko.add_reference(Sc, pn.element_ref(("F", Cone.name, 0), at=(21.5, 0.0, 1.5)), "section")
sk = sko.load(Sc)
cco_id = next(e for e in sk.refs if e["id"] == r_co)["c"]
cco = sk.curves[cco_id]
Wco = np.array([sko.to_world(Sc, sk.curve_at(cco_id, t)) for t in np.linspace(sk.basis(cco_id).t0, sk.basis(cco_id).t1, 201)], float)
offc = np.abs(np.linalg.norm(Wco[:, :2] - np.array([20.0, 0.0]), axis=1) - (1.0 + Wco[:, 2] / 3.0)) * 3.0 / math.sqrt(10.0)
check("a cone's section: the exact conic, its circle's 9 CVs slid along the cone's rulings with their weights re-made",
      cco["order"] == 3 and len(cco["p"]) == 9 and cco.get("w") and float(offc.max()) < 2e-8
      and float(np.ptp(np.arctan2(Wco[:, 1], Wco[:, 0] - 20.0))) > 6.0, (cco["order"], len(cco["p"]), float(offc.max())))
Sv = curve_obj([spec([(0.5, 0.2, 0), (1.5, 0.6, 0)], order=2, endpoint=True)], "sv", loc=(30, 0, 1.5), rot=(0.25, 0.1, 0.0))
select(Sv)
bpy.ops.nproto.sketch_constrain()
t0_ = _time.perf_counter()
r_va = sko.add_reference(Sv, pn.element_ref(("F", Vase.name, 0), at=(31.2, 0.0, 1.5)), "section")
t_add = _time.perf_counter() - t0_
sk = sko.load(Sv)
cva_id = next(e for e in sk.refs if e["id"] == r_va)["c"]
cva = sk.curves[cva_id]
Pva = np.array([(np.float32(30 + r_) - 30.0, np.float32(z_)) for r_, z_ in vp_], float)
bva = sso.Basis(4, 4)
offv = []
for t in np.linspace(sk.basis(cva_id).t0, sk.basis(cva_id).t1, 241):
    w_ = np.asarray(sko.to_world(Sv, sk.curve_at(cva_id, t)), float)
    q_ = np.array([math.hypot(w_[0] - 30.0, w_[1]), w_[2]])
    offv.append(float(np.linalg.norm(bva.rows(bva.nearest(Pva, q_))[0] @ Pva - q_)))
check("a revolved free-form face's section (no closed form): within 1e-8 of the face's size of the true cut all along, closed, "
      "where the kernel's section curve is 1e-4 off",
      cva["order"] == 6 and not cva.get("w") and max(offv) < 4e-8 and close(sk.pos(cva["p"][0]), sk.pos(cva["p"][-1]), 1e-9),
      (max(offv), len(cva["p"]), f"{t_add * 1e3:.0f} ms"))
bar = next(c for c in sk.curves if not sk.curves[c].get("cons"))
p0 = sk.curves[bar]["p"][0]
t0_ = _time.perf_counter()
su.relate(Sv, "coincident", [("point", p0), ("curve", cva_id)])
rep, made = su.relate(Sv, "tangent", [("curve", bar), ("curve", cva_id)])
rep2 = sko.drag(Sv, {p0: sko.to_world(Sv, (-0.6, 1.0))})
t_rel = _time.perf_counter() - t0_
sk = sko.load(Sv)
Wa, Wb = (np.asarray(sko.to_world(Sv, sk.pos(p)), float) for p in sk.curves[bar]["p"])
qa_ = np.array([math.hypot(Wa[0] - 30.0, Wa[1]), Wa[2]])
ta_ = bva.nearest(Pva, qa_)
d1_ = bva.rows(ta_, 1)[1] @ Pva                         # the profile's direction there -> the face's normal
ca_, sa_ = (Wa[0] - 30.0) / qa_[0], Wa[1] / qa_[0]
nrm = un2(np.array([d1_[1] * ca_, d1_[1] * sa_, -d1_[0]]))
check("... a line On it and Tangent to it, its end dragged along: on the face and along the face (square to its normal)",
      rep["ok"] and rep2["solved"] and float(np.linalg.norm(bva.rows(ta_)[0] @ Pva - qa_)) < 4e-8
      and abs(float(un2(Wb - Wa) @ nrm)) < 2e-6, (float(un2(Wb - Wa) @ nrm), f"{t_rel * 1e3:.0f} ms for 2 relations and a drag"))
# a curved face's silhouette: its outline as the sketch sees it (where the face turns away from the sketch's view)
def touch_axis(W, Nw, A, Z):
    """How far the lines through the world points W along Nw pass the axis (A, Z)."""
    c = np.cross(Nw, Z)
    return np.abs((W - A) @ c) / float(np.linalg.norm(c))


def ref_world(obj, rid, n=161):
    sk_ = sko.load(obj)
    e_ = next(e for e in sk_.refs if e["id"] == rid)
    c_ = sk_.curves[e_["c"]]
    b_ = sk_.basis(e_["c"])
    return sk_, c_, np.array([sko.to_world(obj, sk_.curve_at(e_["c"], t)) for t in np.linspace(b_.t0, b_.t1, n)], float)


def sketch_at(name, loc, rot):
    o = curve_obj([spec([(0.5, 0.2, 0), (1.5, 0.6, 0)], order=2, endpoint=True)], name, loc=loc, rot=rot)
    select(o)
    bpy.ops.nproto.sketch_constrain()
    ctx.view_layer.update()
    return o, np.array(o.matrix_world, float)[:3, 2]


Cy2 = curve_obj([exact_circle_spec(1.5)], "disc2", loc=(10, 40, 0))
bpy.ops.nproto.extrude(inputs=json.dumps([[Cy2.name, "S0"]]), distance=4.0, direction="Z", body="NEW")
Cyl2 = ctx.active_object
ctx.view_layer.update()
wall = next(i for i, f in enumerate(st.get_brep(Cyl2).faces()) if not f.surface().is_planar())
So1, N1 = sketch_at("so1", (10, 34, 2), (math.pi / 2, 0, 0))            # an extruded cylinder from its side
got, why = su.reference_of(("F", ("F", Cyl2.name, wall), np.array([11.4, 39.5, 2.0])), None, None, "silhouette", So1)
r_s1 = su.add_reference(ctx, So1, *got)
sk, c_s1, W1 = ref_world(So1, r_s1)
check("Silhouette of a cylinder seen from its side: the straight line the sketch sees it end in (2 CVs), on the side "
      "that was clicked, as long as the cylinder", got[1] == "silhouette" and c_s1["order"] == 2 and len(c_s1["p"]) == 2
      and float(np.abs(W1[:, 0] - 11.5).max()) < 1e-9 and abs(float(np.ptp(W1[:, 2])) - 4.0) < 1e-6
      and float(np.abs(W1[:, 1] - 34.0).max()) < 1e-6, (why, c_s1["order"], len(c_s1["p"]), W1[0], W1[-1]))
check("... its mark says Silhouette", "Silhouette" in [g[1] for g in su.glyph_sites(sk)], [g[1] for g in su.glyph_sites(sk)])
So2, N2 = sketch_at("so2", (10, 34, 2), (1.2, 0.3, 0.2))                 # ... and from any side
r_s2 = sko.add_reference(So2, pn.element_ref(("F", Cyl2.name, wall), at=(8.5, 40.2, 2.0)), "silhouette")
sk, c_s2, W2 = ref_world(So2, r_s2)
check("... seen at a slant: still a straight line, where the view grazes the cylinder (the other side clicked: the other line)",
      c_s2["order"] == 2 and float(np.abs(touch_axis(W2, N2, np.array([10.0, 40.0, 0]), np.array([0, 0, 1.0])) - 1.5).max()) < 1e-7
      and float(np.abs((W2 - np.array([10.0, 34.0, 2])) @ N2).max()) < 1e-6 and float(W2[:, 0].max()) < 10.5,
      (c_s2["order"], W2[0], W2[-1], float(np.abs(touch_axis(W2, N2, np.array([10.0, 40.0, 0]), np.array([0, 0, 1.0])) - 1.5).max()),
       float(np.abs((W2 - np.array([10.0, 34.0, 2])) @ N2).max())))
St2, N3 = sketch_at("st2", (50, 3, 0), (0.4, 0.2, 0.0))                  # the tilted primitive (rows of CVs along it)
r_s3 = sko.add_reference(St2, pn.element_ref(("F", Tube.name, 0), at=(50.0, -4.0, 0.0)), "silhouette")
sk, c_s3, W3 = ref_world(St2, r_s3)
ax_t = np.array([math.sin(float(np.float32(1.2))), 0.0, math.cos(float(np.float32(1.2)))])
check("... the cylinder primitive (4 spans along it), tilted: one straight line over its whole length",
      c_s3["order"] == 2 and float(np.abs(touch_axis(W3, N3, np.array([50.0, -5.0, 0.0]), ax_t) - 1.0).max()) < 1e-7
      and abs(float(np.linalg.norm(np.cross(W3[-1] - W3[0], N3))) - 8.0 * float(np.linalg.norm(np.cross(ax_t, N3)))) < 1e-6,
      (c_s3["order"], float(np.abs(touch_axis(W3, N3, np.array([50.0, -5.0, 0.0]), ax_t) - 1.0).max())))
bpy.ops.nproto.add_primitive(kind="SPHERE", radius=2.0)
Ball = ctx.active_object
Ball.location, Ball.rotation_euler = (70.0, 1.0, 0.5), (0.0, 0.0, 0.0)
ctx.view_layer.update()
cen = np.array([70.0, 1.0, 0.5])
Sb1, Nb1 = sketch_at("sb1", (70, -5, 0), (math.pi / 2, 0, 0))            # seen square to its axis: through both poles
t0_ = _time.perf_counter()
r_b1 = sko.add_reference(Sb1, pn.element_ref(("F", Ball.name, 0), at=(72.0, 1.0, 0.5)), "silhouette")
t_add = _time.perf_counter() - t0_
sk, c_b1, Wb1 = ref_world(Sb1, r_b1, 401)
rb1 = np.linalg.norm(np.cross(Wb1 - cen, Nb1), axis=1)
bb1 = sk.basis(next(e for e in sk.refs if e["id"] == r_b1)["c"])
check("Silhouette of a sphere seen square to its axis (the outline runs through both poles, along the seam and a knot line): "
      "the whole circle, closed, within 1e-8 of the sphere's size",
      c_b1["order"] == 6 and float(np.abs(rb1 - 2.0).max()) < 8e-8 and close(sk.pos(c_b1["p"][0]), sk.pos(c_b1["p"][-1]), 1e-9)
      and float(np.ptp(Wb1[:, 0])) > 3.99 and float(np.ptp(Wb1[:, 2])) > 3.99,
      (c_b1["order"], len(c_b1["p"]), float(np.abs(rb1 - 2.0).max()), f"{t_add * 1e3:.0f} ms"))
Sb2, Nb2 = sketch_at("sb2", (70, -5, 0), (1.0, 0.4, 0.3))                # ... and from any side: over the seam
r_b2 = sko.add_reference(Sb2, pn.element_ref(("F", Ball.name, 0), at=(72.0, 1.0, 0.5)), "silhouette")
sk, c_b2, Wb2 = ref_world(Sb2, r_b2, 401)
rb2 = np.linalg.norm(np.cross(Wb2 - cen, Nb2), axis=1)
check("... seen at a slant (the outline goes over the seam, past the poles): the whole circle again",
      c_b2["order"] == 6 and float(np.abs(rb2 - 2.0).max()) < 8e-8 and close(sk.pos(c_b2["p"][0]), sk.pos(c_b2["p"][-1]), 1e-9)
      and float(np.ptp(Wb2 @ np.array(Sb2.matrix_world, float)[:3, 0])) > 3.99, (len(c_b2["p"]), float(np.abs(rb2 - 2.0).max())))
# a sketch circle tangent to the outline, and the ball moved: the outline and the circle follow
sk = sko.load(Sb2)
e_b2 = next(e for e in sk.refs if e["id"] == r_b2)
to_local = lambda o, X: (np.linalg.inv(np.array(o.matrix_world, float)) @ np.array([X[0], X[1], X[2], 1.0]))[:2]
cl_ = to_local(Sb2, cen)
ci_b = sk.circle((cl_[0] + 3.2, cl_[1]), 1.0)
sk.add("fix", sk.curves[ci_b]["c"])
sk.add("tangent", ci_b, e_b2["c"], mid=1)
rep_ = sk.solve()
sko.save(Sb2, sk)
check("a sketch circle Tangent to the silhouette: it touches the ball's outline (radius = distance of the centres - 2)",
      rep_["ok"] and abs(sk.curves[ci_b]["r"] - 1.2) < 1e-6, (rep_["problems"], sk.curves[ci_b]["r"]))
Ball.location = (70.5, 1.0, 0.5)
ctx.view_layer.update()
sko.follow_refs(Sb2)
sk = sko.load(Sb2)
moved = float(np.linalg.norm(to_local(Sb2, (70.5, 1.0, 0.5)) - cl_))
check("... the ball moved: the silhouette follows it and the circle still touches it",
      abs(sk.curves[ci_b]["r"] - (float(np.linalg.norm(to_local(Sb2, (70.5, 1.0, 0.5))
                                                         - np.array([cl_[0] + 3.2, cl_[1]]))) - 2.0)) < 1e-6 and moved > 0.3,
      (sk.curves[ci_b]["r"], moved))
# a trimmed face: the outline stops where the face does
bpy.ops.nproto.add_primitive(kind="SPHERE", radius=2.0)
Ball2 = ctx.active_object
Ball2.location = (90.0, 1.0, 0.5)
bpy.ops.nproto.add_primitive(kind="BOX", width=4.0, depth=6.0, height=6.0, degree="0")
Bx = ctx.active_object
Bx.location = (93.0, 1.0, 0.5)
ctx.view_layer.update()
bpy.ops.nproto.boolean(operation="DIFFERENCE", keep_tools=False, names=json.dumps([Ball2.name, Bx.name]))
Cut = ctx.active_object
ctx.view_layer.update()
round_ = next(i for i, f in enumerate(st.get_brep(Cut).faces()) if not f.surface().is_planar())
Sb3, Nb3 = sketch_at("sb3", (90, -5, 0), (1.0, 0.4, 0.3))
r_b3 = sko.add_reference(Sb3, pn.element_ref(("F", Cut.name, round_), at=(88.0, 1.0, 0.5)), "silhouette")
sk, c_b3, Wb3 = ref_world(Sb3, r_b3, 201)
cen3 = np.array([90.0, 1.0, 0.5])
Nb3u = Nb3 / np.linalg.norm(Nb3)
Xb3 = Wb3 + ((cen3 - Wb3) @ Nb3u)[:, None] * Nb3u                        # the points of the ball the outline is seen at
check("Silhouette of a trimmed face (a ball with a slice cut off): the outline stops at the cut, on both ends (where the "
      "kernel has the cut's edge: 1e-5 off the true plane)",
      c_b3["order"] == 6 and float(np.abs(np.linalg.norm(Xb3 - cen3, axis=1) - 2.0).max()) < 8e-8
      and abs(Xb3[0][0] - 91.0) < 5e-5 and abs(Xb3[-1][0] - 91.0) < 5e-5 and float(Xb3[:, 0].max()) < 91.0 + 5e-5
      and float(Xb3[:, 0].min()) < 88.5 and not close(sk.pos(c_b3["p"][0]), sk.pos(c_b3["p"][-1]), 1e-3),
      (c_b3["order"], len(c_b3["p"]), Xb3[0], Xb3[-1], float(np.abs(np.linalg.norm(Xb3 - cen3, axis=1) - 2.0).max())))
# a revolved free-form face: from its side the outline is its profile; at a slant every point of it is where a line
# along the sketch's normal just touches the face
Sv1, Nv1 = sketch_at("sv1", (30, -4, 1.5), (math.pi / 2, 0, 0))
r_v1 = sko.add_reference(Sv1, pn.element_ref(("F", Vase.name, 0), at=(31.2, 0.0, 1.5)), "silhouette")
sk, c_v1, Wv1 = ref_world(Sv1, r_v1, 241)
offv1 = []
for w_ in Wv1:
    q_ = np.array([abs(w_[0] - 30.0), w_[2]])
    offv1.append(float(np.linalg.norm(bva.rows(bva.nearest(Pva, q_))[0] @ Pva - q_)))
def vase_gap(X):
    """How far the world point X is outside the vase's wall (inside: negative)."""
    return math.hypot(X[0] - 30.0, X[1]) - float((bva.rows(bva.t0 + (bva.t1 - bva.t0) * min(max(X[2] / 3.0, 0.0), 1.0))[0] @ Pva)[0])


def grazes(P, Nw):
    """The value of vase_gap where the line through P along Nw comes nearest the wall (0: it just touches it)."""
    ts_ = np.linspace(-9.0, 9.0, 721)
    f = np.array([vase_gap(P + t * Nw) for t in ts_])
    best = None
    for k in range(1, len(ts_) - 1):
        sg = 1.0 if f[k] <= f[k - 1] and f[k] <= f[k + 1] else -1.0 if f[k] >= f[k - 1] and f[k] >= f[k + 1] else 0.0
        if not sg or not 0.0 <= (P + ts_[k] * Nw)[2] <= 3.0:
            continue
        lo, hi = float(ts_[k - 1]), float(ts_[k + 1])
        for _ in range(70):                             # (golden section)
            a_, b_ = hi - 0.6180339887 * (hi - lo), lo + 0.6180339887 * (hi - lo)
            if sg * vase_gap(P + a_ * Nw) < sg * vase_gap(P + b_ * Nw):
                hi = b_
            else:
                lo = a_
        v_ = vase_gap(P + 0.5 * (lo + hi) * Nw)
        if best is None or abs(v_) < abs(best):
            best = v_
    return math.inf if best is None else best


gr1 = [abs(grazes(w_, Nv1)) for w_ in Wv1[1:-1:8]]
check("Silhouette of a revolved free-form face seen from its side (the outline runs along the seam, to and fro over it): the "
      "profile itself, from its foot to its top (within the last digits of the sketch's own turn)",
      c_v1["order"] == 6 and max(offv1) < 1e-6 and max(gr1) < 2e-7 and float(np.ptp(Wv1[:, 2])) > 2.999
      and float(Wv1[:, 0].min()) > 30.0, (max(offv1), max(gr1), len(c_v1["p"]), float(np.ptp(Wv1[:, 2]))))
Sv2, Nv2 = sketch_at("sv2", (30, -4, 1.5), (math.pi / 2 + 0.3, 0.15, 0.1))
r_v2 = sko.add_reference(Sv2, pn.element_ref(("F", Vase.name, 0), at=(31.2, 0.0, 1.5)), "silhouette")
sk, c_v2, Wv2 = ref_world(Sv2, r_v2, 41)
gr_ = [abs(grazes(w_, Nv2)) for w_ in Wv2[1:-1]]
check("... seen at a slant (no closed form, the outline crosses the surface's knot lines): a line along the sketch's normal "
      "through any point of it just touches the face", c_v2["order"] == 6 and max(gr_) < 2e-7,
      (max(gr_), len(c_v2["p"])))
# a face that shows no outline of its own, and a flat one
try:
    sko.add_reference(So1, pn.element_ref(("F", Sheet.name, 0), at=(2.5, 0.3, 1.5)), "silhouette")
    why = "added"
except SketchError as exc:
    why = str(exc)
Sz, _ = sketch_at("sz", (0, 0, 5), (0, 0, 0))
try:
    sko.add_reference(Sz, pn.element_ref(("F", Sheet.name, 0), at=(2.5, 0.3, 1.5)), "silhouette")
    why2 = "added"
except SketchError as exc:
    why2 = str(exc)
check("Silhouette of a face seen edge on all over (an extruded sheet from above) is refused, with the reason",
      "turns away" in why2, (why, why2))

# curvature continuity with a face: Curvature with its section. A curve in the sketch's plane lies on the face to
# second order exactly when it has the section's curvature (Meusnier: both are the face's normal curvature over
# the same tilt), so the face's own second derivatives are what it is checked against here
def section_bend(Xu, Xv, Xuu, Xuv, Xvv, Npl):
    """(the face's unit normal, the curvature a curve in the plane square to Npl has when it lies on the face to second order)."""
    N = un2(np.cross(Xu, Xv))
    tv = un2(np.cross(Npl, N))
    a_, b_ = np.linalg.lstsq(np.array([Xu, Xv]).T, tv, rcond=None)[0]
    kn = a_ * a_ * float(Xuu @ N) + 2.0 * a_ * b_ * float(Xuv @ N) + b_ * b_ * float(Xvv @ N)
    return N, abs(kn / float(np.cross(Npl, tv) @ N))


def vase_bend(W, Npl):
    th = math.atan2(W[1], W[0] - 30.0)
    tp = bva.nearest(Pva, np.array([math.hypot(W[0] - 30.0, W[1]), W[2]]))
    (r, z), (r1, z1), (r2, z2) = (R_ @ Pva for R_ in bva.rows(tp, 2))
    c, s_ = math.cos(th), math.sin(th)
    return section_bend(np.array([r1 * c, r1 * s_, z1]), np.array([-r * s_, r * c, 0.0]), np.array([r2 * c, r2 * s_, z2]),
                        np.array([-r1 * s_, r1 * c, 0.0]), np.array([-r * c, -r * s_, 0.0]), Npl)


def end_bend_world(obj, cid, k=0):
    """(a free-form sketch curve's end in world space, its unit direction there, its curvature there)."""
    sk_ = sko.load(obj)
    b_ = sk_.basis(cid)
    C, T, C2 = sk_.curve_at(cid, b_.t1 if k else b_.t0, 2)
    M_ = np.array(obj.matrix_world, float)
    return (np.asarray(sko.to_world(obj, C), float), un2(M_[:3, :3] @ np.array([T[0], T[1], 0.0])),
            abs(cr2(T, C2)) / float(np.linalg.norm(T)) ** 3)


Sg = curve_obj([spec([(-0.9, 0.9, 0), (-0.2, 1.6, 0), (0.8, 1.9, 0), (1.9, 1.4, 0)], order=4, endpoint=True)], "sg",
               loc=(30, 0, 1.5), rot=(0.25, 0.1, 0.0))
select(Sg)
bpy.ops.nproto.sketch_constrain()
r_g = sko.add_reference(Sg, pn.element_ref(("F", Vase.name, 0), at=(31.2, 0.0, 1.5)), "section")
sk = sko.load(Sg)
sec_g = next(e for e in sk.refs if e["id"] == r_g)["c"]
fg = next(c for c in sk.curves if c != sec_g and sk.curves[c]["t"] == "spline")
pg = sk.curves[fg]["p"][0]
Npl_g = un2(np.array(Sg.matrix_world, float)[:3, 2])
su.relate(Sg, "coincident", [("point", pg), ("curve", sec_g)])
t0_ = _time.perf_counter()
rep, made = su.relate(Sg, "curvature", [("curve", fg), ("curve", sec_g)])
t_k = _time.perf_counter() - t0_
Wg, Tg_, kg = end_bend_world(Sg, fg)
Ng, kface = vase_bend(Wg, Npl_g)
check("a curve's end On a face's section, Curvature: it leaves the face along it and with the face's own bend there "
      "(curvature continuous with the face; 5 freedoms: 8 - 3)",
      rep["ok"] and su.status(Sg)[0] == "5 DOF" and sko.load(Sg).relation(made[0]).get("end") == [0]
      and abs(float(Tg_ @ Ng)) < 2e-6 and abs(kg - kface) < 2e-5 * kface, (su.status(Sg), float(Tg_ @ Ng), kg, kface, f"{t_k * 1e3:.0f} ms"))
t0_ = _time.perf_counter()
rep = sko.drag(Sg, {pg: sko.to_world(Sg, (-0.3, 1.3))})
t_k = _time.perf_counter() - t0_
Wg2, Tg_, kg = end_bend_world(Sg, fg)
Ng, kface = vase_bend(Wg2, Npl_g)
check("... its end dragged along the section: still along the face with the face's bend there (another one)",
      rep["solved"] and float(np.linalg.norm(Wg2 - Wg)) > 0.3 and abs(float(Tg_ @ Ng)) < 2e-6 and abs(kg - kface) < 2e-5 * kface,
      (float(Tg_ @ Ng), kg, kface, f"{t_k * 1e3:.0f} ms"))
# ... and from where the face ends: a curve joined to the end of an open face's section carries the face on
Sh = curve_obj([spec([(0.5, 0.2, 0), (1.5, 0.6, 0)], order=2, endpoint=True)], "sh", loc=(0, 0, 1.5), rot=(0.3, 0.2, 0.0))
select(Sh)
bpy.ops.nproto.sketch_constrain()
r_h = sko.add_reference(Sh, pn.element_ref(("F", Sheet.name, 0), at=(2.5, 0.3, 1.5)), "section")
sk = sko.load(Sh)
sec_h = next(e for e in sk.refs if e["id"] == r_h)["c"]
ends_h = [sk.curves[sec_h]["p"][k] for k in (0, -1)]
e_far = max(ends_h, key=lambda q_: sko.to_world(Sh, sk.pos(q_))[0])            # the end at the profile's x = 5
E_ = sk.pos(e_far)
out_ = un2(E_ - sk.pos(ends_h[0] if e_far == ends_h[1] else ends_h[1]))
Sh2 = curve_obj([spec([tuple(np.asarray(sko.to_world(Sh, E_ + out_ * d_ + np.array([-out_[1], out_[0]]) * h_), float))
                       for d_, h_ in ((0.05, 0.1), (0.8, 0.3), (1.6, 0.1), (2.4, 0.5))], order=4, endpoint=True)], "sh2")
_, new_h, _ = sko.absorb(Sh, [Sh2], auto=False)
sk = sko.load(Sh)
fh = next(c for c in new_h if c in sk.curves and sk.curves[c]["t"] == "spline")
su.relate(Sh, "coincident", [("point", sk.curves[fh]["p"][0]), ("point", e_far)])
rep, made = su.relate(Sh, "curvature", [("curve", fh), ("curve", sec_h)])
sk = sko.load(Sh)
Wh, Th_, kh = end_bend_world(Sh, fh)
(_, d1h, d2h) = (R_ @ Pff for R_ in bff.rows(bff.t1, 2))
Nh, kface = section_bend(np.array([d1h[0], d1h[1], 0.0]), np.array([0.0, 0.0, 1.0]), np.array([d2h[0], d2h[1], 0.0]),
                         np.zeros(3), np.zeros(3), un2(np.array(Sh.matrix_world, float)[:3, 2]))
check("a curve joined to the end of an open face's section, Curvature: it carries the face on past its edge, along it and "
      "with its bend (the two ends' G2; 8 freedoms: 12 - 4)",
      rep["ok"] and len(sk.relation(made[0]).get("end", [])) == 2 and su.status(Sh)[0] == "8 DOF"
      and float(np.linalg.norm(Wh[:2] - (5.0, 0.2))) < 1e-6 and abs(float(Th_ @ Nh)) < 1e-7 and abs(kh - kface) < 1e-6 * max(kface, 1.0),
      (su.status(Sh), Wh, float(Th_ @ Nh), kh, kface))

# round both poles, although a single-precision plane misses the axis by 1e-7 and the true cut swerves round each pole
pill_ = [(0.0, -1.0), (1.0, -1.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
Pp = curve_obj([spec([(40 + r_, 0, z_) for r_, z_ in pill_], order=3, endpoint=True)], "pp")
bpy.ops.nproto.revolve(inputs=json.dumps([[Pp.name, "S0"]]), angle=360.0, axis="PICKED", axis_point=(40, 0, 0), axis_dir=(0, 0, 1))
Pill = ctx.active_object
ctx.view_layer.update()
Sp = curve_obj([spec([(0.2, 0.2, 0), (0.6, 0.5, 0)], order=2, endpoint=True)], "sp", loc=(40, 0, 0), rot=(math.pi / 2, 0, 0.3))
select(Sp)
bpy.ops.nproto.sketch_constrain()
r_pi = sko.add_reference(Sp, pn.element_ref(("F", Pill.name, 0), at=(40.9, 0.28, 0.0)), "section")
sk = sko.load(Sp)
cpi_id = next(e for e in sk.refs if e["id"] == r_pi)["c"]
cpi = sk.curves[cpi_id]
Ppi = np.array([(np.float32(40 + r_) - 40.0, np.float32(z_)) for r_, z_ in pill_], float)
bpi = sso.Basis(5, 3)
offp, side = [], set()
for t in np.linspace(sk.basis(cpi_id).t0, sk.basis(cpi_id).t1, 161):
    w_ = np.asarray(sko.to_world(Sp, sk.curve_at(cpi_id, t)), float)
    q_ = np.array([math.hypot(w_[0] - 40.0, w_[1]), w_[2]])
    offp.append(float(np.linalg.norm(bpi.rows(bpi.nearest(Ppi, q_))[0] @ Ppi - q_)))
    side.add(bool(sk.curve_at(cpi_id, t)[0] > 0.0))
check("a revolved body cut through its axis: the section is its profile (the surface's own lines where the plane holds "
      "the axis to 1e-7, fitted pieces beside the poles where it does not), on both sides of the axis, closed through both poles",
      cpi["order"] in (3, 6) and len(cpi["p"]) <= 61 and max(offp) < 4e-7 and side == {True, False}
      and close(sk.pos(cpi["p"][0]), sk.pos(cpi["p"][-1]), 1e-12), (cpi["order"], len(cpi["p"]), max(offp)))
Fl = curve_obj([spec([(0, 0, 0), (4, 0, 0)], order=2, endpoint=True)], "fl", loc=(0, 0, 9))
try:
    sko.add_reference(Fl if False else So, pn.element_ref(("F", Cyl.name, wall), at=(12.0, 0.0, 22.0)), "section")
    miss = ""
except SketchError as exc:
    miss = str(exc)
check("a face the plane does not cut has no section", "cuts through" in miss, miss)

# --- several sketches solved together: a reference onto another sketch follows that sketch for the solve ---------------------
wipe()
RailS = curve_obj([spec([(1.0, -2.0, 0), (1.5, 2.0, 0)], order=2, endpoint=True)], "rail")              # on the world's XY plane
ProfS = curve_obj([spec([(3.0, 0.0, 0), (1.5, 1.0, 0)], order=2, endpoint=True)], "profile", rot=(math.pi / 2, 0, 0))   # on XZ
for o_ in (RailS, ProfS):
    select(o_)
    bpy.ops.nproto.sketch_constrain()
ctx.view_layer.update()
r_pp = sko.add_reference(ProfS, pn.element_ref(("S", RailS.name, "S0"), at=(1.25, 0.0, 0.0)), "pierce")
sk = sko.load(ProfS)
pl_ = next(c for c in sk.curves if sk.curves[c]["t"] == "line" and not sk.curves[c].get("cons"))
q0_, q1_ = sk.curves[pl_]["p"]
pp_ = next(e for e in sk.refs if e["id"] == r_pp)["p"][0]
sk.add("fix", q0_)
sk.add("coincident", q1_, pp_)
rep_ = sk.solve()
sko.save(ProfS, sk)
sko.write_splines(ProfS, sk)
check("a profile's end Coincident with the pierce point of a rail in another sketch: on its own the profile comes to the rail",
      rep_["ok"] and close(sk.pos(q1_), (1.25, 0.0), 1e-6), (rep_["problems"], sk.pos(q1_)))
k_len = sk.add("distance", q0_, q1_, value=1.0)
rep_ = sk.solve()
sko.save(ProfS, sk)
check("... its length given as well: on its own it can't be (the rail is given, the other end fixed)", not rep_["ok"], rep_["problems"])
rail_was = [tuple(q) for q in sko.load(RailS).points.values()]
select(RailS, ProfS)
check("Solve Together is offered with two sketches selected", bpy.ops.nproto.sketch_solve_together.poll())
tog = sko.solve_together([RailS, ProfS])
skp, skr = sko.load(ProfS), sko.load(RailS)
rl_ = next(c for c in skr.curves if skr.curves[c]["t"] == "line")
Ra_, Rb_ = (np.asarray(skr.pos(q), float) for q in skr.curves[rl_]["p"])
x_at = Ra_[0] + (Rb_[0] - Ra_[0]) * (0.0 - Ra_[1]) / (Rb_[1] - Ra_[1])                              # where the rail crosses y = 0
check("Solve Together: the rail moves until it goes through the place the profile's length asks for (x = 2 on the profile's "
      "plane), the profile's end is on it, and both sketches hold on their own afterwards",
      tog["ok"] and tog["settled"] and tog["links"] >= 1 and abs(x_at - 2.0) < 1e-5 and close(skp.pos(q1_), (2.0, 0.0), 1e-5)
      and abs(float(np.linalg.norm(skp.pos(q1_) - skp.pos(q0_))) - 1.0) < 1e-9 and close(skp.pos(q0_), (3.0, 0.0), 1e-9)
      and [tuple(q) for q in skr.points.values()] != rail_was and all(r["ok"] for r in tog["reports"].values()),
      (tog["ok"], tog["settled"], tog["rounds"], tog["links"], x_at, skp.pos(q1_), {n: r["problems"] for n, r in tog["reports"].items()}))
check("... the rail moved the short way (neither end by more than the pierce point had to go)",
      float(np.linalg.norm(Ra_ - np.array([1.0, -2.0]))) < 0.76 and float(np.linalg.norm(Rb_ - np.array([1.5, 2.0]))) < 0.76, (Ra_, Rb_))
rep_ = sko.solve(ProfS)
check("... afterwards the profile solves on its own again (the reference given, as ever)", rep_["ok"], rep_["problems"])
# the operator, on a clash: the rail fixed as well
skr.add("fix", skr.curves[rl_]["p"][0])
skr.add("fix", skr.curves[rl_]["p"][1])
sko.save(RailS, skr)
skp.relation(k_len)["value"] = 1.4
sko.save(ProfS, skp)
select(RailS, ProfS)
res_ = bpy.ops.nproto.sketch_solve_together()
skr2 = sko.load(RailS)
check("Solve Together where it can't be (the rail fixed, the length changed): the rail stays, the profile's length is the "
      "relation named", close([skr2.pos(q) for q in skr2.curves[rl_]["p"]], [Ra_, Rb_], 1e-6) and su.status(ProfS)[0] == "Conflict"
      and su.status(RailS)[0] != "Conflict", (res_, su.status(ProfS), su.status(RailS)))
# a reference curve dropped onto a parallel plane: a fixed point On it pulls the other sketch's free CV
wipe()
CvS = curve_obj([spec([(0, 0, 0), (1, 2, 0), (3, 2.5, 0), (5, 1, 0)], order=4, endpoint=True)], "shape")
PtS = curve_obj([spec([(2.6, 3.4, 0), (2.9, 3.6, 0)], order=2, endpoint=True)], "pin", loc=(0, 0, 2))
for o_ in (CvS, PtS):
    select(o_)
    bpy.ops.nproto.sketch_constrain()
skc = sko.load(CvS)
cs_ = next(c for c in skc.curves if skc.curves[c]["t"] == "spline")
for q in (skc.curves[cs_]["p"][0], skc.curves[cs_]["p"][1], skc.curves[cs_]["p"][3]):
    skc.add("fix", q)
sko.save(CvS, skc)
r_cv = sko.add_reference(PtS, pn.element_ref(("S", CvS.name, "S0")), "curve")
skq = sko.load(PtS)
ln_ = next(c for c in skq.curves if skq.curves[c]["t"] == "line")
e0_ = skq.curves[ln_]["p"][0]
skq.add("fix", e0_)
skq.add("fix", skq.curves[ln_]["p"][1])
skq.add("on", e0_, next(e for e in skq.refs if e["id"] == r_cv)["c"])
sko.save(PtS, skq)
alone_ = sko.solve(PtS)
tog = sko.solve_together([PtS, CvS])
skc, skq = sko.load(CvS), sko.load(PtS)
gap_ = float(np.linalg.norm(skc.curve_at(cs_, skc.nearest_u(cs_, (2.6, 3.4))) - np.array([2.6, 3.4])))
check("a fixed point On another sketch's curve (referred to, dropped onto a parallel plane): alone it can't hold; together the "
      "curve's one free CV moves until the curve runs under the point",
      not alone_["ok"] and tog["ok"] and tog["rounds"] <= 3 and gap_ < 5e-6 and close(skc.pos(skc.curves[cs_]["p"][1]), (1, 2), 1e-9)
      and not close(skc.pos(skc.curves[cs_]["p"][2]), (3, 2.5), 1e-2), (alone_["ok"], tog["ok"], tog["rounds"], tog["links"], gap_))
try:
    sko.solve_together([PtS])
    why = ""
except SketchError as exc:
    why = str(exc)
check("Solve Together with one sketch is refused, with the reason", "two or more" in why, why)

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
      and su._tool == {"obj": None, "hover": None, "picks": [], "typing": None, "at": {}}, su._tool)

print("ALL OK" if ok else "SOME FAILED")
sys.stdout.flush()
os._exit(0 if ok else 1)
