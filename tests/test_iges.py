"""IGES export and import:
    blender -b --factory-startup --python tests/test_iges.py

Round trips (trimmed surfaces and MSBO solids, mm and inch), the file's
fixed format, UV trim curves against the 3D trims, the reader on entity
types our writer doesn't use (100, 102, 104, 106, 108, 110, 112, 120, 122,
124), offset faces (140), and two files written by another CAD program
(tests/data)."""
import math, os, sys, tempfile
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import curvejoin, iges_export as ie, iges_import as ii, store
from blender_nurbs.curvetools import _seg_dist

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
ctx.scene.unit_settings.scale_length = 1.0
sm, ext = store._k()
TMP = tempfile.mkdtemp()
DATA = os.path.join(ROOT, "tests", "data")


def obj_of(name, brep, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    me = bpy.data.meshes.new(name)
    o = bpy.data.objects.new(name, me)
    ctx.scene.collection.objects.link(o)
    store.set_geometry_text(o, store.brep_to_text(brep), ctx)
    o.location, o.rotation_euler, o.scale = loc, rot, scale
    return o


def area(brep):
    return sum(f.area(1e-6) for f in brep.faces())


# --- test bodies (Blender units = metres, the parts about 20-40 mm) -----------------------
holed = sm.boolean_difference(sm.create_box((0, 0, 0), 0.04, 0.03, 0.01),
                              sm.create_cylinder((0.02, 0.015, -0.005), 0.006, 0.02))
slot = sm.boolean_union(sm.create_box((0, -0.01, 0), 0.02, 0.02, 0.008), sm.create_cylinder((0.02, 0, 0), 0.01, 0.008))
G = [(0.01 * i, 0.01 * j, 0.004 * math.sin(i + 0.7 * j)) for i in range(4) for j in range(5)]
sheet = ext.brep_from_surface(ext.surface_from_cvs(3, 3, G, [0, 0, 0, 0, 1, 1, 1, 1],
                                                   [0, 0, 0, 0, 0.5, 1, 1, 1, 1], None))
bpy.ops.nproto.add_primitive(kind='SPHERE', radius=0.015)
sph = ctx.active_object
sph.location = (0.1, 0, 0)
bpy.ops.nproto.add_primitive(kind='CYLINDER', radius=0.01, height=0.03, caps=True)
cyl = ctx.active_object
cyl.location = (0.0, -0.1, 0.0)
cyl.rotation_euler = (0.3, 0.2, 0.1)
o_holed = obj_of("Holed", holed, loc=(0.05, 0.05, 0))
o_slot = obj_of("Slot", slot, loc=(-0.05, 0.05, 0), scale=(-1, 1, 1))           # mirrored
o_sheet = obj_of("Sheet", sheet, loc=(0, 0.1, 0.02), rot=(0.4, 0, 0))
cu = bpy.data.curves.new("Sketch", 'CURVE')
cu.dimensions = '3D'
sp = cu.splines.new('BEZIER')
sp.bezier_points.add(2)
for bp, (co, hl, hr) in zip(sp.bezier_points, [((0, 0, 0), (-0.01, 0, 0), (0.01, 0, 0)),
                                                ((0.03, 0.01, 0), (0.02, 0.01, 0), (0.04, 0.01, 0)),
                                                ((0.05, 0.03, 0.01), (0.045, 0.02, 0.01), (0.055, 0.04, 0.01))]):
    bp.co, bp.handle_left, bp.handle_right = co, hl, hr
sp2 = cu.splines.new('NURBS')
sp2.points.add(4)
for p, c in zip(sp2.points, [(0, 0, 0, 1), (0.01, 0.02, 0, 0.7), (0.03, 0.02, 0, 1), (0.04, 0, 0.01, 1.3), (0.05, 0, 0, 1)]):
    p.co = c
sp2.order_u = 3
sp2.use_endpoint_u = True
o_curve = bpy.data.objects.new("Sketch", cu)
ctx.scene.collection.objects.link(o_curve)
o_curve.location = (0, -0.2, 0)
ctx.view_layer.update()
bodies = [sph, cyl, o_holed, o_slot, o_sheet]


def world_brep(o):
    from blender_nurbs import geom
    return store.moved_copy(store.get_brep(o), np.array(geom.world_matrix(o)))


ref = {o.name: world_brep(o) for o in bodies}
for k in ref:
    sm.scale(ref[k], (1000.0, 1000.0, 1000.0))              # millimetres


def bbox(b):
    return np.array(sm.brep_bounding_box(b, True), float).reshape(2, 3)


def file_ok(path):
    """The fixed format: 80 columns, sections in order, numbered, the T record's counts."""
    L = open(path).read().rstrip("\n").split("\n")
    if any(len(x) != 80 for x in L):
        return False, "line not 80 columns"
    order = "SGDPT"
    secs = [x[72] for x in L]
    if any(order.index(a) > order.index(b) for a, b in zip(secs, secs[1:])):
        return False, "sections out of order"
    counts = {c: secs.count(c) for c in "SGDP"}
    for c in "SGDP":
        nums = [int(x[73:]) for x in L if x[72] == c]
        if nums != list(range(1, len(nums) + 1)):
            return False, f"{c} numbering"
    t = L[-1]
    want = f"S{counts['S']:7d}G{counts['G']:7d}D{counts['D']:7d}P{counts['P']:7d}"
    if not t.startswith(want):
        return False, f"T record {t[:32]} vs {want}"
    # every DE's parameter pointer and line count matches the P section
    ig = ii.IgesFile(open(path).read())
    pl = {int(x[73:]): int(x[64:72]) for x in L if x[72] == "P"}
    for de, e in ig.ents.items():
        if pl.get(e.pstart) != de:
            return False, f"DE {de} parameter pointer"
    return True, ""


def uv_report(path):
    """Worst distance of the UV trim curves (on their surface) from the 3D trims, and
    whether every UV loop closes and stays in its surface's domain."""
    ig = ii.IgesFile(open(path).read())
    R = ii.Faces(ig, 1.0)
    worst, closes, inside, n = 0.0, True, True, 0
    for de, e in ig.ents.items():
        if e.etype != 142 or not e.params[2]:
            continue
        n += 1
        data, uvmap = R.surface(e.params[1])
        du, dv, Gs, Uu, Uv = data
        pieces = R.uv_components(e.params[2])
        Q = np.vstack([ii._eval_spans(p, 33) for p in pieces])[:, :2]
        inside &= bool(Q[:, 0].min() >= Uu[0] - 1e-12 and Q[:, 0].max() <= Uu[-1] + 1e-12
                       and Q[:, 1].min() >= Uv[0] - 1e-12 and Q[:, 1].max() <= Uv[-1] + 1e-12)
        for a, b in zip(pieces, pieces[1:] + pieces[:1]):
            closes &= bool(np.linalg.norm(ii._ends(a)[1][:2] - ii._ends(b)[0][:2]) < 1e-9)
        P3 = np.array([uvmap(u, v) for u, v in Q])
        # about 2000 points per trim piece (per span on curves of few spans, fewer on many)
        dense = np.vstack([ii._eval_spans(p, max(17, 2049 // max(1, len(p)))) for p in R.components(e.params[3])])
        worst = max(worst, float(_seg_dist(P3, dense).max()))
    return n, worst, closes, inside


def round_trip(mode, unit, uv=True):
    path = os.path.join(TMP, f"rt_{mode}_{unit}.igs")
    st = ie.export_iges(path, bodies + [o_curve], unit=unit, mode=mode, uv_curves=uv)
    check(f"{mode}/{unit}: everything written", not st["failed"] and st["bodies"] == 5 and st["curves"] == 2,
          f"{st}")
    good, why = file_ok(path)
    check(f"{mode}/{unit}: fixed format sound", good, why)
    res, wires, rep = ii.read_iges(path, scale=1000.0)          # Blender units = millimetres
    check(f"{mode}/{unit}: read back without failures", rep["failed"] == 0 and len(res) == 5, f"{rep}")
    got = {}
    for name, brep, info in res:
        c = bbox(brep).mean(axis=0)
        k = min(ref, key=lambda n: np.linalg.norm(bbox(ref[n]).mean(axis=0) - c))
        got[k] = (brep, info)
    for k, rb in ref.items():
        if k not in got:
            check(f"{mode}/{unit}: {k} came back", False)
            continue
        brep, info = got[k]
        a0, a1 = area(rb), area(brep)
        solid = bool(rb.is_manifold_solid())
        check(f"{mode}/{unit}: {k} same faces, area, box{', closed' if solid else ''}",
              brep.face_count() == rb.face_count() and abs(a1 - a0) <= 1e-5 * a0
              and np.abs(bbox(brep) - bbox(rb)).max() < 1e-4 and info["solid"] == solid,
              f"faces {brep.face_count()}/{rb.face_count()} area {a1:.6f}/{a0:.6f} solid {info['solid']}")
    # curves: the same points as Blender's own
    spl = wires[0][1] if wires else []
    if len(spl) == 2:
        dense = [ii._eval_spans(s, 2049) for s in spl]
        from blender_nurbs.step_export import spline_nurbs
        from blender_nurbs import geom
        Mw = np.array(o_curve.matrix_world)
        dmax = 0.0
        for s in o_curve.data.splines:
            deg, Pc, W, U, closed = spline_nurbs(s)
            for t in np.linspace(U[deg], U[len(Pc)], 50):
                q = geom.eval_bspline(Pc, W, U, deg, float(t))
                q = (Mw[:3, :3] @ q + Mw[:3, 3]) * 1000.0
                dmax = max(dmax, min(float(_seg_dist(q[None], d)[0]) for d in dense))
        check(f"{mode}/{unit}: curves exact", dmax < 1e-5, f"{dmax:.2e} mm")
    else:
        check(f"{mode}/{unit}: curves exact", False, f"{len(spl)} splines")
    return path


p1 = round_trip("SURFACES", "MM")
n, worst, closes, inside = uv_report(p1)
check("UV trim curves on every loop", n >= 19, f"{n} loops")
check("UV trim curves on the 3D trims", worst < 1e-3, f"{worst:.2e} mm")
check("UV loops close and stay in their surface's domain", closes and inside)
round_trip("SOLIDS", "MM")
round_trip("SURFACES", "IN", uv=False)

# --- the operators -------------------------------------------------------------------------
for o in ctx.selected_objects:
    o.select_set(False)
for o in bodies:
    o.select_set(True)
path = os.path.join(TMP, "op.igs")
r = bpy.ops.nproto.export_iges(filepath=path, mode='SOLIDS')
check("export operator", r == {'FINISHED'} and os.path.getsize(path) > 1000)
before = set(bpy.data.objects)
r = bpy.ops.nproto.import_iges(filepath=path, origin='CENTRE')
new = [o for o in bpy.data.objects if o not in before]
check("import operator: five NURBS objects", r == {'FINISHED'} and len(new) == 5 and all(store.is_nurbs(o) for o in new),
      f"{[o.name for o in new]}")
c = [o for o in new if o.name.startswith("Holed")]
if c:
    from mathutils import Vector
    w = np.array([c[0].matrix_world @ Vector(v) for v in c[0].bound_box])
    check("import operator: origin at the body's centre, body in place",
          np.abs(np.array(c[0].matrix_world.translation) - (w.min(0) + w.max(0)) / 2).max() < 1e-6
          and np.abs((w.min(0) + w.max(0)) / 2 - (0.07, 0.065, 0.005)).max() < 1e-6,
          f"{np.array(c[0].matrix_world.translation)}")

# --- entities our writer doesn't use ---------------------------------------------------------
W = ie.IgesWriter()
D, P2 = ie.ST_DEPENDENT, ie.ST_DEPENDENT_2D
# a half cylinder r 10, h 20 as a surface of revolution, trimmed by arcs (100) and lines (110) in a composite
axis = W.add(110, [0., 0., 0., 0., 0., 1.], 0, D)
gen = W.add(110, [10., 0., 0., 10., 0., 20.], 0, D)
rev = W.add(120, [axis, gen, 0.0, math.pi], 0, D)
arc0 = W.add(100, [0., 0., 0., 10., 0., -10., 0.], 0, D)
up = W.add(110, [-10., 0., 0., -10., 0., 20.], 0, D)
h = math.sqrt(0.5)
top = W.add(126, [4, 2, 1, 0, 0, 0, 0., 0., 0., 0.5, 0.5, 1., 1., 1., 1., h, 1., h, 1.,
                  -10., 0., 20., -10., 10., 20., 0., 10., 20., 10., 10., 20., 10., 0., 20.,
                  0., 1., 0., 0., 1.], 0, D)
down = W.add(110, [10., 0., 20., 10., 0., 0.], 0, D)
comp = W.add(102, [4, arc0, up, top, down], 0, D)
cos = W.add(142, [0, rev, 0, comp, 2], 0, D)
W.add(144, [rev, 1, 0, cos], 0, ie.ST_INDEPENDENT)
# a quarter ellipse (104) moved by a transformation matrix (124), swept 15 up (122, untrimmed)
tr = W.add(124, [1., 0., 0., 100., 0., 1., 0., 0., 0., 0., 1., 0.], 0, D)
ell = W.add(104, [1 / 400., 0., 1 / 100., 0., 0., -1., 0., 20., 0., 0., 10.], 1, D)
tab = W.add(122, [ell, 120., 0., 15.], 0, ie.ST_INDEPENDENT)
# a bounded plane (108 form 1) cut by a closed polyline (106 form 12)
sq = W.add(106, [2, 5, 0., 0., -5., 30., 0., -5., 30., 30., -5., 0., 30., -5., 0., 0., -5.], 12, D)
W.add(108, [0., 0., 1., -5., sq, 15., 15., -5., 0.], 1, ie.ST_INDEPENDENT)
# free curves: a parabola (104 form 3), a cubic parametric spline (112), a polyline (106 form 11)
W.add(104, [1., 0., 0., 0., -1., 0., 0., -2., 4., 2., 4.], 3, ie.ST_INDEPENDENT)
W.add(112, [3, 3, 3, 1, 0., 2., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0.5, 0., 0.], 0, ie.ST_INDEPENDENT)
W.add(106, [1, 3, 7., 0., 0., 1., 1., 2., 0.], 11, ie.ST_INDEPENDENT)
text = W.text("test", ["1H,", "1H;", "4Htest", "4Htest", "4Htest", "4Htest", "32", "38", "6", "308", "15",
                       "4Htest", "1.", "2", "2HMM", "1", "1.", "15H20261211.000000", "1.E-6", "200.", "0H", "0H",
                       "11", "0", "15H20261211.000000"])
# put the transform on the ellipse (DE field 7 of its first line)
lines = text.split("\n")
i = next(j for j, x in enumerate(lines) if x[72:73] == "D" and int(x[73:80]) == ell)
lines[i] = lines[i][:48] + f"{tr:>8}" + lines[i][56:]
path = os.path.join(TMP, "entities.igs")
open(path, "w").write("\n".join(lines))
good, why = file_ok(path)
check("hand-made file: fixed format sound", good, why)
res, wires, rep = ii.read_iges(path, scale=1000.0, join=False)
check("entities: three faces, no failures", len(res) == 3 and rep["failed"] == 0, f"{rep}")
areas = sorted(area(b) for _, b, _ in res)
# quarter ellipse arc length x 15
t = np.linspace(0, math.pi / 2, 200001)
quarter = float(np.trapezoid(np.hypot(20 * np.sin(t), 10 * np.cos(t)), t))
want = sorted([math.pi * 10 * 20, quarter * 15, 900.0])
check("entities: revolution (120) trimmed by 100/110/126 in a 102, tabulated cylinder (122) on a moved "
      "ellipse (104 + 124), bounded plane (108 + 106)",
      all(abs(a - w) <= 1e-5 * w for a, w in zip(areas, want)), f"{areas} vs {want}")
bb = [bbox(b) for _, b, _ in res]
check("entities: the ellipse sweep where the matrix puts it",
      any(np.abs(b - [[100, 0, 0], [120, 10, 15]]).max() < 1e-6 for b in bb), f"{bb}")
spl = wires[0][1] if wires else []
check("entities: free curves (parabola, parametric spline, polyline)", len(spl) == 3, f"{len(spl)}")
par = [s for s in spl if np.allclose(ii._ends(s)[0], [-2, 4, 0])]
if par:
    Q = ii._eval_spans(par[0], 33)
    check("entities: the parabola y = x^2 exactly", np.abs(Q[:, 1] - Q[:, 0] ** 2).max() < 1e-9)
pspl = [s for s in spl if np.allclose(ii._ends(s)[0], [0, 0, 0]) and np.allclose(ii._ends(s)[1], [2, 4, 1])]
check("entities: the parametric spline from its polynomial", bool(pspl),
      f"{[np.round(ii._ends(s), 3).tolist() for s in spl]}")

# inch file: units converted
st = ie.export_iges(os.path.join(TMP, "in.igs"), [o_holed], unit="IN")
res, _, _ = ii.read_iges(os.path.join(TMP, "in.igs"), scale=1000.0)
check("inch file read back in millimetres", np.abs(bbox(res[0][1]) - bbox(ref["Holed"])).max() < 1e-6)

# --- files from another CAD program (MSBO solids with planes, cylinders, a sphere) ---------
for f, n_plate in (("iges_solidcraft.igs", 8), ("iges_cadmpeg.igs", 8)):
    res, _, rep = ii.read_iges(os.path.join(DATA, f), scale=1000.0)
    faces = sorted(b.face_count() for _, b, _ in res)
    check(f"{f}: three closed solids", len(res) == 3 and all(i["solid"] for _, _, i in res) and rep["failed"] == 0,
          f"{rep}")
    A = sorted(area(b) for _, b, _ in res)
    # sphere r 15, cylinder r 20 h 50, plate 60 x 40 x 10 with a 10 mm hole and one 3 mm fillet
    plate = 2 * (60 * 40 + 60 * 10 + 40 * 10) - 2 * math.pi * 25 + math.pi * 10 * 10 \
        - (3 * 60 + 3 * 60) + 0.5 * math.pi * 3 * 60 - 2 * (9 - math.pi * 9 / 4)
    want = sorted([4 * math.pi * 225, 2 * math.pi * 20 * 50 + 2 * math.pi * 400, plate])
    check(f"{f}: areas", all(abs(a - w) <= 1e-5 * w for a, w in zip(A, want)), f"{A} vs {want}")

# --- offset faces: the kernel's exact offset surface has no CV net; written as an offset (140) of
# its basis, its edges refitted onto the exact offset (the kernel's own are ~1e-4 of the size off),
# edges along the surface's border put on it exactly
import json
from blender_nurbs.square import _foot


def nurbs_curve(name, pts):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new('NURBS'); sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts):
        p.co = (*c, 1.0)
    sp.order_u = 4; sp.use_endpoint_u = True
    o = bpy.data.objects.new(name, cu); ctx.collection.objects.link(o)
    return o


def offset_of(o, d, name):
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); ctx.view_layer.objects.active = o
    r = bpy.ops.nproto.offset(distance=d)
    ctx.active_object.name = name
    return r, ctx.active_object


def exact_area_mm2(o, n=60):
    """The whole (untrimmed) surface's area by Gauss-Legendre, in mm^2."""
    s_ = list(store.get_brep(o).faces())[0].surface()
    (u0, v0), (u1, v1) = s_.uv_domain()
    M = np.array(o.matrix_world, float)[:3, :3] * 1000.0
    xg, wg = np.polynomial.legendre.leggauss(n)
    tot = 0.0
    for u, wu in zip(u0 + (xg + 1) / 2 * (u1 - u0), wg):
        for v, wv in zip(v0 + (xg + 1) / 2 * (v1 - v0), wg):
            _, su, sv = s_.derivatives(u, v)
            tot += wu * wv * np.linalg.norm(np.cross(M @ np.array(su), M @ np.array(sv)))
    return tot * (u1 - u0) * (v1 - v0) / 4


la = nurbs_curve("off_a", [(0, 0, 0), (0.01, 0, 0.004), (0.02, 0, -0.002), (0.03, 0, 0.003)])
lb = nurbs_curve("off_b", [(0, 0.02, 0.002), (0.01, 0.02, -0.003), (0.02, 0.02, 0.004), (0.03, 0.02, 0)])
bpy.ops.nproto.loft(inputs=json.dumps([[la.name, "S0"], [lb.name, "S0"]]))
lo = ctx.active_object
lo.location, lo.rotation_euler = (0.01, 0.3, 0.03), (0.3, 0.2, 0.1)
ctx.view_layer.update()
r1, of1 = offset_of(lo, 0.0015, "Offset Loft")
r2, of2 = offset_of(of1, -0.0005, "Offset Twice")              # an offset of an offset: 1 mm off the loft
r3, of3 = offset_of(lo, 0.001, "Offset Mirror")
of3.scale = (-1, 1, 1)                                          # mirrored: the offset's sign turns round
ctx.view_layer.update()
offs = [of1, of2, of3]
check("offsets: three Offset faces made", all(r == {'FINISHED'} for r in (r1, r2, r3)))
want_d = {"Offset Loft": 1.5, "Offset Twice": 1.0, "Offset Mirror": 1.0}
for omode, unit, mm in (("FITTED", "MM", 1.0), ("FITTED", "IN", 25.4), ("EXACT", "MM", 1.0), ("EXACT", "IN", 25.4)):
    tag = f"offsets {omode}/{unit}"
    path = os.path.join(TMP, f"offsets_{omode}_{unit}.igs")
    st = ie.export_iges(path, offs, unit=unit, mode="SURFACES", offsets=omode)
    ig = ii.IgesFile(open(path).read())
    n140 = sum(1 for e in ig.ents.values() if e.etype == 140)
    if omode == "EXACT":
        check(f"{tag}: written as offset surfaces (140) with UV trims",
              st["offsets"] == 3 and n140 == 3 and st["uv_faces"] == 3 and st["uv_missing"] == 0 and not st["failed"],
              f"{st}")
        ds = sorted(abs(float(e.params[3])) * mm for e in ig.ents.values() if e.etype == 140)
        check(f"{tag}: the 140 distances in the file's unit", np.allclose(ds, sorted(want_d.values()), atol=1e-9),
              f"{ds}")
        surf_tol = 1e-6
    else:
        # fitted within 1e-7 of the body's size (about 37 mm here)
        check(f"{tag}: written as fitted B-splines (128, no 140) with UV trims, within 1e-7 of the size",
              st["offsets_fitted"] == 3 and n140 == 0 and st["uv_faces"] == 3 and st["uv_missing"] == 0
              and not st["failed"] and st["offset_fit_dev"] <= 1e-7 * 40 / mm, f"{st}")
        surf_tol = 1e-7 * 40
        n, worst, closes, inside = uv_report(path)
        check(f"{tag}: UV trims on the fitted surface lie on the 3D trims, close, stay in the domain",
              n == 3 and worst * mm < 1e-5 and closes and inside, f"{n} loops, {worst * mm:.2e} mm")
    res, _, rep = ii.read_iges(path, scale=1000.0)
    got = {n: b for n, b, _ in res}
    check(f"{tag}: read back by name, no failures", rep["failed"] == 0 and set(got) == set(want_d), f"{list(got)}")
    for o in offs:
        b = got.get(o.name)
        if b is None:
            continue
        # the read surface through the exact offset's points (the side of the offset right, mirrored too)
        s_ = list(store.get_brep(o).faces())[0].surface()
        sr = list(b.faces())[0].surface()
        M = np.array(o.matrix_world, float)
        (u0, v0), (u1, v1) = s_.uv_domain()
        dev, uv = 0.0, None
        for u in np.linspace(u0, u1, 7):
            for v in np.linspace(v0, v1, 7):
                P = (M[:3, :3] @ np.array(s_.evaluate(u, v), float) + M[:3, 3]) * 1000.0
                uv = _foot(sr, P, uv)
                dev = max(dev, float(np.linalg.norm(np.array(sr.evaluate(*uv), float) - P)))
        # its edges on the exact offset (the kernel's own edges are 2.5e-3 mm off it)
        Mi = np.linalg.inv(M)
        edev = 0.0
        for e in b.edges():
            t0, t1 = e.parameter_range()
            q = None
            for tt in np.linspace(t0, t1, 15):
                pl = Mi[:3, :3] @ (np.array(e.point_at(tt), float) / 1000.0) + Mi[:3, 3]
                q = _foot(s_, pl, q)
                edev = max(edev, float(np.linalg.norm(M[:3, :3] @ (np.array(s_.evaluate(*q), float) - pl))) * 1000.0)
        a1, a0 = area(b), exact_area_mm2(o)
        check(f"{tag}: {o.name} the same surface, edges and area as the exact offset",
              dev < surf_tol and edev < 1e-6 and abs(a1 - a0) <= 1e-6 * a0,
              f"surface {dev:.1e} mm, edges {edev:.1e} mm, area {a1:.6f}/{a0:.6f}")

print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
