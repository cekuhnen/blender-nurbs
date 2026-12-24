"""Extend Surface / Extend Curve: Type (Natural / Linear) and New Object.
blender -b --factory-startup --python tests/test_extend_options.py"""
import json, math, os, sys
import bpy
import numpy as np
from mathutils import Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import curvejoin as cj, curvetools as cv, extend as ex, features, geom, history_ui, store
from blender_nurbs import feature_ui
from blender_nurbs.kernel import trimext as tx

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
sm, ext = store._k()
ctx.scene.nproto_settings.construction_history = True
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

SIDES = ("U0", "U1", "V0", "V1")
def ins(*pairs): return json.dumps([[o.name, r] for o, r in pairs])
def area(o): return store.get_brep(o).area(1e-6)

def side_frame(s, iso, f, inside=0.0):
    """Point and unit normal, and the unit direction out of the surface, at share f of side iso (inside: a share back from it)."""
    (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
    across_u, end = iso[0] == "U", iso[1] == "1"
    a0, a1, b0, b1 = (u0, u1, v0, v1) if across_u else (v0, v1, u0, u1)
    a = a1 - (a1 - a0) * inside if end else a0 + (a1 - a0) * inside
    b = b0 + (b1 - b0) * f
    p, du, dv = (np.array(x, float) for x in s.derivatives(*((a, b) if across_u else (b, a))))
    n = np.cross(du, dv)
    d = (du if across_u else dv) * (1 if end else -1)
    return p, n / np.linalg.norm(n), d / np.linalg.norm(d)

OPP = {"U0": "U1", "U1": "U0", "V0": "V1", "V1": "V0"}
FS = np.linspace(0.03, 0.97, 9)

# --- the maths, on every side: free-form, rational free-form, degree 1, exact cylinder -----------
def freeform(rational=False, deg=3):
    P = [(i * 0.6, j * 0.6 + 0.05 * i * j, 0.35 * math.sin(i * 1.1) * math.cos(j * 0.8) + 0.1 * i) for i in range(5) for j in range(6)]
    w = [1.0 + 0.3 * math.sin(1.7 * i + j) for i in range(5) for j in range(6)] if rational else None
    return ext.surface_from_cvs(deg, deg, P, geom.clamped_uniform_knots(5, deg), geom.clamped_uniform_knots(6, deg), w)

r2 = math.sqrt(0.5)
quarter = ext.surface_from_cvs(2, 1, [(1, 0, 0), (1, 0, 2), (1, 1, 0), (1, 1, 2), (0, 1, 0), (0, 1, 2)],
                               [0, 0, 0, 1, 1, 1], [0, 0, 1, 1], [1, 1, r2, r2, 1, 1])
for name, s in (("free-form", freeform()), ("rational", freeform(True)), ("degree 1", freeform(deg=1)), ("quarter cylinder", quarter)):
    worst = dict(old=0.0, bend=0.0, line=0.0, length=0.0, patch=0.0, meet=0.0)
    for iso in SIDES:
        L = 0.4
        big = tx.extended_surface(s, iso, L, "LINEAR")
        band = tx.extension_patch(s, iso, L, "LINEAR")
        (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
        for a in np.linspace(0, 1, 7):
            for b in np.linspace(0, 1, 7):
                uv = (u0 + (u1 - u0) * a, v0 + (v1 - v0) * b)
                worst["old"] = max(worst["old"], np.linalg.norm(np.subtract(s.evaluate(*uv), big.evaluate(*uv))))
        lens = []
        for f in FS:
            p, n, d = side_frame(s, iso, f)
            q, m, e = side_frame(band, OPP[iso], f)            # the band's own inner side
            far, m2, _ = side_frame(band, iso, f)
            worst["meet"] = max(worst["meet"], np.linalg.norm(p - q))
            worst["bend"] = max(worst["bend"], np.linalg.norm(np.cross(n, m)), 1 - float(n @ m))
            worst["line"] = max(worst["line"], np.linalg.norm(np.cross(far - p, d)) / np.linalg.norm(far - p),
                                0.0 if (far - p) @ d > 0 else 1.0)
            worst["patch"] = max(worst["patch"], np.linalg.norm(far - side_frame(big, iso, f)[0]))
        for f in (0.1, 0.3, 0.5, 0.7, 0.9):
            lens.append(np.linalg.norm(side_frame(band, iso, f)[0] - side_frame(s, iso, f)[0]))
        worst["length"] = max(worst["length"], abs(np.mean(lens) - L))
    check(f"linear, {name}: every side goes on straight along the tangents (G1), {0.4} long on average, "
          "the old part unchanged; the band alone is the same", max(worst.values()) < 1e-7,
          " ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    gap = 0.0
    for iso in SIDES:
        big, band = tx.extended_surface(s, iso, 0.4), tx.extension_patch(s, iso, 0.4)
        for f in FS:
            gap = max(gap, np.linalg.norm(side_frame(big, iso, f)[0] - side_frame(band, iso, f)[0]),
                      np.linalg.norm(side_frame(s, iso, f)[0] - side_frame(band, OPP[iso], f)[0]))
    check(f"natural, {name}: the band alone runs from the old edge to the extended one", gap < 1e-9, f"{gap:.1e}")
try:
    tx.extended_surface(freeform(True), "U1", 1e6, "LINEAR"); far_ok = "made"
except ValueError as exc:
    far_ok = str(exc)
print("rational surface, 1e6 long:", far_ok)

# --- Extend Surface: Linear in place, as a history step -------------------------------------------
Q = store.new_object(ctx, "Quarter", quarter)
a0 = area(Q)
r = bpy.ops.nproto.extend(inputs=ins((Q, "U1")), distance=0.5, extend_type="LINEAR")
st = features.stack(Q)
check("Linear on a cylinder's side: a flat piece 0.5 x 2 (Natural would stay round)",
      r == {'FINISHED'} and st[-1]["params"]["extend_type"] == "LINEAR" and abs(area(Q) - a0 - 1.0) < 1e-5
      and abs(min(v.co[0] for v in Q.data.vertices) + 0.5) < 1e-5
      and max(v.co[1] for v in Q.data.vertices) < 1 + 1e-5, f"{r} dA {area(Q) - a0:.6f}")
history_ui.sync_step(Q, len(st) - 1)
shown = Q.nproto_step.extend_type
Q.nproto_step.extend_type = "NATURAL"
rad = [np.linalg.norm(v.co[:2]) for v in Q.data.vertices]
check("the step's Type can be changed later: Natural stays on the circle", shown == "LINEAR"
      and features.stack(Q)[-1]["params"]["extend_type"] == "NATURAL" and max(abs(np.array(rad) - 1)) < 2e-3
      and abs(area(Q) - a0 - 1.0) < 1e-3, f"{shown} {area(Q) - a0:.5f}")
raw = json.loads(Q[features.PROP_STACK]); del raw[-1]["params"]["extend_type"]; Q[features.PROP_STACK] = json.dumps(raw)
Q.nproto_step.extend_type = "NATURAL"
history_ui._syncing[0] = True; Q.nproto_step.extend_type = "LINEAR"; history_ui._syncing[0] = False
history_ui.sync_step(Q, 0)
check("a step made before Type existed shows Natural", Q.nproto_step.extend_type == "NATURAL")

# --- Extend Surface: New Object ---------------------------------------------------------------------
S = store.new_object(ctx, "Src", freeform())
S.matrix_basis = Matrix.Translation((3, 1, 2)) @ Matrix.Rotation(0.7, 4, 'X') @ Matrix.Scale(2.0, 4)
ctx.view_layer.update()
def world_surf(o):
    s = store.get_surfaces(o)[0]
    d = ext.surface_cvs(s)
    M = np.array(geom.world_matrix(o), float)
    return ext.surface_from_cvs(d["degree_u"], d["degree_v"],
                                [tuple(map(float, M[:3, :3] @ np.array(q) + M[:3, 3])) for q in np.reshape(d["points"], (-1, 3))],
                                list(d["knots_u"]), list(d["knots_v"]), list(d["weights"]) if d.get("weights") else None)
def joint(src, new, iso):
    a, b = world_surf(src), world_surf(new)
    g = t = 0.0
    for f in FS:
        p, n, _ = side_frame(a, iso, f)
        q, m, _ = side_frame(b, OPP[iso], f)
        g, t = max(g, np.linalg.norm(p - q)), max(t, np.linalg.norm(n - m))
    L = np.mean([np.linalg.norm(side_frame(b, iso, f)[0] - side_frame(b, OPP[iso], f)[0]) for f in (0.1, 0.3, 0.5, 0.7, 0.9)])
    return g, t, L
text0 = S[store.PROP_BREP]
for kind in ("LINEAR", "NATURAL"):
    n0 = len(bpy.data.objects)
    r = bpy.ops.nproto.extend(inputs=ins((S, "V1")), distance=0.5, extend_type=kind, new_object=True)
    N = ctx.active_object
    h = features.history(N)
    g, t, L = joint(S, N, "V1")
    check(f"New Object, {kind.lower()}: the source is untouched, one new surface meets it G1 on the same side up",
          r == {'FINISHED'} and len(bpy.data.objects) == n0 + 1 and N != S and N.name.startswith("Src_extension")
          and S[store.PROP_BREP] == text0 and features.PROP_STACK not in S and store.is_natural(N)
          and h["op"] == "extension" and g < 1e-5 and t < 1e-5 and (kind == "NATURAL" or abs(L - 0.5) < 1e-5),
          f"{r} gap {g:.1e} normals {t:.1e} length {L:.6f}")
# it follows the source, and its settings are editable
S.matrix_basis = Matrix.Translation((0, 0, 5)) @ S.matrix_basis
ctx.view_layer.update()
features.rebuild(N, ctx)
check("New Object follows the source when it moves", joint(S, N, "V1")[0] < 1e-5, f"{joint(S, N, 'V1')}")
feature_ui.sync_from_history(N)
N.nproto_feature.extend_type = "LINEAR"; N.nproto_feature.distance = 0.8
g, t, L = joint(S, N, "V1")
check("New Object: Type and Distance change in the Feature panel", abs(L - 0.8) < 1e-5 and g < 1e-5, f"{L:.6f} {g:.1e}")
n0 = len(bpy.data.objects)
r = bpy.ops.nproto.extend(inputs=ins((S, "V1")), distance=-0.2, new_object=True)
check("New Object refuses a negative distance", r == {'CANCELLED'} and len(bpy.data.objects) == n0)
ctx.scene.nproto_settings.construction_history = False
r = bpy.ops.nproto.extend(inputs=ins((S, "U0")), distance=0.3, extend_type="LINEAR", new_object=True)
check("New Object without construction history", r == {'FINISHED'} and joint(S, ctx.active_object, "U0")[0] < 1e-5
      and features.history(ctx.active_object) is None)
ctx.scene.nproto_settings.construction_history = True

# --- a trimmed surface: only the picked piece of the side ------------------------------------------
bpy.ops.nproto.add_primitive(kind="PLANE", width=4, depth=4, pl_degree_u=3, pl_degree_v=3, spans_u=4, spans_v=4)
T = ctx.active_object; T.location = (0, 40, 0); ctx.view_layer.update()
xe = max(SIDES, key=lambda w: np.mean([p[0] for p in geom.boundary_points(store.get_surfaces(T)[0], w, 8)]))
bpy.ops.curve.primitive_bezier_circle_add(radius=1.0, location=(2, 40, 1)); C = ctx.active_object
bpy.ops.nproto.trim(target=T.name, cutters=ins((C, "S0")), ref_point=(2, 40, 0), normal=(0, 0, 1), view_dir=(0, 0, -1), action="DELETE")
eb = store.get_brep(T).edges()
mid = lambda i: np.array(eb[i].point_at(sum(eb[i].parameter_range()) / 2))
up = "E%d" % max([i for i, v in ex.boundary_edges(T).items() if v[0] == xe], key=lambda i: mid(i)[1])
aT = area(T)
for kind in ("NATURAL", "LINEAR"):
    r = bpy.ops.nproto.extend(inputs=ins((T, up)), distance=1.0, extend_type=kind, new_object=True)
    N = ctx.active_object
    M = np.array(geom.world_matrix(N), float)
    P = np.array([M[:3, :3] @ np.array(v.co) + M[:3, 3] for v in N.data.vertices])
    check(f"trimmed, New Object, {kind.lower()}: only the picked piece of the side, 1 x 1", r == {'FINISHED'}
          and abs(area(N) - 1) < 1e-5 and np.abs(P.min(0) - (2, 41, 0)).max() < 1e-4 and np.abs(P.max(0) - (3, 42, 0)).max() < 1e-4
          and abs(area(T) - aT) < 1e-9, f"{r} {area(N):.6f} {P.min(0)} {P.max(0)}")
r = bpy.ops.nproto.extend(inputs=ins((T, up)), distance=1.0, extend_type="LINEAR")
check("trimmed, Linear in place: + 1 x 1, still trimmed", r == {'FINISHED'} and abs(area(T) - aT - 1) < 2e-3
      and not store.is_natural(T), f"{area(T) - aT:.5f}")

# a trimmed cylinder: the old part stays, the new one is flat (a joint knot with a kink in the curvature)
Q2 = store.new_object(ctx, "Quarter2", quarter); Q2.location = (0, 60, 0); ctx.view_layer.update()
bpy.ops.curve.primitive_bezier_circle_add(radius=0.5, location=(-3, 61, 2), rotation=(0, math.pi / 2, 0)); C = ctx.active_object
r0 = bpy.ops.nproto.trim(target=Q2.name, cutters=ins((C, "S0")), ref_point=(0, 61, 2), normal=(1, 0, 0), view_dir=(1, 0, 0), action="DELETE")
bd = [i for i, v in ex.boundary_edges(Q2).items() if v[0] == "U1"]
a2 = area(Q2)
r = bpy.ops.nproto.extend(inputs=ins((Q2, f"E{bd[0]}")), distance=0.5, extend_type="LINEAR") if len(bd) == 1 else None
check("trimmed cylinder, Linear in place: the flat piece is as high as what is left of the side",
      r0 == {'FINISHED'} and r == {'FINISHED'} and abs(area(Q2) - a2 - 0.75) < 2e-3 and not store.is_natural(Q2),
      f"{r0} {r} {bd} {area(Q2) - a2:.5f}")

# --- the live stage: T switches the type, N the new object; the preview band is the result ----------
from blender_nurbs import valuedrag as vd
from blender_nurbs.ops_sweep import NPROTO_OT_extend as Op
body = {k: v for k, v in Op.__dict__.items() if not k.startswith(("__", "bl_"))}
x = type("PlainExtend", (vd.ValueDrag,), body)()
x.inputs, x.distance, x.extend_type, x.new_object = ins((S, "V1")), 0.5, "NATURAL", False
ready = x.drag_setup(ctx, None)
nat = x._strip()[0][-1]
keys = x.drag_key(ctx, None, "t"), x.drag_key(ctx, None, "n"), x.drag_key(ctx, None, "q")
lin = x._strip()[0]
check("live stage: T and N switch, other keys pass", ready and keys == (True, True, False) and x.extend_type == "LINEAR"
      and x.new_object and len(x.drag_rows()) == 2, f"{keys} {x.extend_type} {x.new_object}")
bpy.ops.nproto.extend(inputs=ins((S, "V1")), distance=0.5, extend_type="LINEAR", new_object=True)
f = world_surf(ctx.active_object)
off = max(np.linalg.norm(lin[-1][j] - side_frame(f, "V1", j / 32)[0]) for j in range(33))
check("live stage: the Linear preview ends where the result does (and is not the Natural one)",
      off < 1e-6 and np.linalg.norm(nat - lin[-1], axis=1).max() > 1e-3, f"{off:.1e}")
x.distance = -0.2
check("live stage: New Object can't be applied while shrinking", x.drag_check() != "")
x.drag_key(ctx, None, "n")
check("live stage: without it, it can", x.drag_check() == "")

# --- Extend Curve ------------------------------------------------------------------------------------
def curve(name, pts, order=4):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new('NURBS'); sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts): p.co = (*c, 1.0)
    sp.order_u = order; sp.use_endpoint_u = True
    o = bpy.data.objects.new(name, cu); ctx.collection.objects.link(o); return o
def wspans(o, k=0): return cj.transform_spans(cj.spline_spans(o.data.splines[k]), geom.world_matrix(o))
def pick(o):
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); ctx.view_layer.objects.active = o
PTS = [(0, 0, 0), (1, 1, 0), (2, 0, 1), (3, 1, 0), (4, 0, 0), (5, 1, 0.5)]
CV = curve("Crv", PTS)
CV.matrix_basis = Matrix.Translation((1, 2, 3)) @ Matrix.Rotation(0.5, 4, 'Z') @ Matrix.Scale(2.0, 4)
ctx.view_layer.update()
for kind in ("NATURAL", "LINE", "ARC"):
    before = [tuple(p.co) for p in CV.data.splines[0].points]
    pick(CV)
    r = bpy.ops.nproto.extend_curve(ec_type=kind, ec_to="DISTANCE", ec_end="BOTH", distance=0.6, new_object=True)
    N = ctx.active_object
    src = wspans(CV)
    ok2 = r == {'FINISHED'} and N != CV and len(N.data.splines) == 2 and before == [tuple(p.co) for p in CV.data.splines[0].points]
    info = []
    if ok2:
        s0, s1 = wspans(N, 0), wspans(N, 1)
        A, Ta, Ka = cv.end_frame(cj._reverse(src)[-1]); B, Tb, Kb = cv.end_frame(src[-1])
        a, ta, ka = cv.end_frame(s0[-1]); b, tb, kb = cv.end_frame(cj._reverse(s1)[-1])
        info = [np.linalg.norm(A - a), np.linalg.norm(B - b), np.linalg.norm(Ta + ta), np.linalg.norm(Tb + tb)]
        lens = [sum(cv._span_len(x) for x in s) for s in (s0, s1)]
        ok2 = max(info) < 1e-4 and max(abs(x - 0.6) for x in lens) < 1e-3
        if kind != "LINE":
            info += [np.linalg.norm(Ka - ka), np.linalg.norm(Kb - kb)]; ok2 &= max(info[4:]) < 1e-2
        else:
            ok2 &= all(cv.is_straight(s[0], 1e-6) and len(s) == 1 for s in (s0, s1))
        info += lens
    check(f"extend curve, New Object, {kind.lower()}, both ends: the curve untouched, two pieces that start on its ends, "
          "tangent, running its way", ok2, " ".join(f"{x:.1e}" for x in info))
LN = curve("Ln", [(0, 10, 0), (1, 10, 0)], 2); WALL = curve("Wall", [(3, 9, 0), (3, 11, 0)], 2)
bpy.ops.object.select_all(action='DESELECT'); LN.select_set(True); WALL.select_set(True); ctx.view_layer.objects.active = WALL
r = bpy.ops.nproto.extend_curve(ec_type="LINE", ec_to="ACTIVE", ec_end="NEAREST", new_object=True)
xs = [p.co[0] for p in ctx.active_object.data.splines[0].points]
check("extend curve, New Object, up to the active curve", r == {'FINISHED'} and len(LN.data.splines[0].points) == 2
      and np.allclose(sorted(xs), [1, 3], atol=1e-5), f"{xs}")
n0 = len(bpy.data.objects); pick(LN)
r = bpy.ops.nproto.extend_curve(ec_type="LINE", ec_to="DISTANCE", ec_end="END", distance=0.0, new_object=True)
check("extend curve, New Object: nothing at distance 0", r == {'CANCELLED'} and len(bpy.data.objects) == n0)
pick(LN); bpy.ops.object.mode_set(mode='EDIT')
for p in LN.data.splines[0].points: p.select = True
r = bpy.ops.nproto.extend_curve(ec_type="LINE", ec_to="DISTANCE", ec_end="END", distance=0.5, new_object=True)
bpy.ops.object.mode_set(mode='OBJECT')
xs = [[p.co[0] for p in s.points] for s in LN.data.splines]
check("extend curve in Edit Mode, New Object: a new spline of the same curve", r == {'FINISHED'} and len(xs) == 2
      and len(bpy.data.objects) == n0 and np.allclose(xs, [[0, 1], [1, 1.5]], atol=1e-6), f"{xs}")

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
