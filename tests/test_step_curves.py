"""STEP export and import of curve objects: each spline an exact wireframe curve (B-spline,
or a trimmed LINE / CIRCLE / ELLIPSE when it is one), per object a
GEOMETRIC_CURVE_SET in a GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION:
    blender -b --factory-startup --python tests/test_step_curves.py
Set STEP_CURVES_OUT=<path> to keep the file (e.g. to open it in FreeCAD)."""
import math, os, sys, tempfile
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import geom, primitives, step_export
from blender_nurbs.step_import import Ref, StepFile, Typed
from blender_nurbs import step_import as si

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

def curve_obj(name, specs, loc=(0, 0, 0), rot=(0, 0, 0)):
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    o = bpy.data.objects.new(name, cu)
    ctx.scene.collection.objects.link(o)
    for sp in specs:
        primitives._add_spline(cu, sp)
    o.location, o.rotation_euler = loc, rot
    return o

S = primitives.spec
objs = {
    "Line": curve_obj("Line", [S([(0, 0, 0), (2, 1, 0.5)], order=2)], loc=(1, 2, 3)),
    "Circle": curve_obj("Circle", [primitives.exact_circle_spec(0.75)], loc=(0, 0, 1), rot=(0.3, 0.2, 0.1)),
    "Ellipse": curve_obj("Ellipse", [primitives.exact_circle_spec(1.0, 0.4)], loc=(-2, 0, 0)),
    "Arc": curve_obj("Arc", [primitives.exact_arc_spec(0.5, 250.0)], loc=(3, -1, 0), rot=(0, 0.7, 0)),
    "Free": curve_obj("Free", [S([(0, 0, 0), (1, 1, 0), (2, -1, 0.3), (3, 0.5, 0), (4, 0, 0)], order=4),
                               S([(0, 0, 1), (1, 1, 1), (2, 0, 1.4), (1, -1, 1)], order=4, cyclic=True,
                                 endpoint=False)]),
}
bz = bpy.data.curves.new("Bez", 'CURVE'); bz.dimensions = '3D'
sp = bz.splines.new('BEZIER'); sp.bezier_points.add(2)
for p, (co, hl, hr) in zip(sp.bezier_points, [((0, 0, 0), (-0.5, 0, 0), (0.5, 0.5, 0)),
                                              ((1, 1, 0), (0.6, 1.2, 0), (1.4, 0.8, 0.2)),
                                              ((2, 0, 0.5), (1.8, 0.4, 0.5), (2.2, -0.4, 0.5))]):
    p.handle_left_type = p.handle_right_type = 'FREE'
    p.co, p.handle_left, p.handle_right = co, hl, hr
sp.use_cyclic_u = True
objs["Bez"] = bpy.data.objects.new("Bez", bz); ctx.scene.collection.objects.link(objs["Bez"])
pl = bpy.data.curves.new("Poly", 'CURVE'); pl.dimensions = '3D'
sp = pl.splines.new('POLY'); sp.points.add(3)
for p, co in zip(sp.points, [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0.2)]):
    p.co = (*co, 1.0)
sp.use_cyclic_u = True
objs["Poly"] = bpy.data.objects.new("Poly", pl); ctx.scene.collection.objects.link(objs["Poly"])
bpy.ops.nproto.add_primitive(kind="BOX")
box = ctx.active_object
ctx.view_layer.update()

out = os.environ.get("STEP_CURVES_OUT") or os.path.join(tempfile.mkdtemp(), "curves.step")
scale = 1000.0                                           # metres -> millimetres


def file_curves(sf, gcs):
    """[(kind, sampled world points in metres)] of the curves in a GEOMETRIC_CURVE_SET."""
    res = []
    for c in sf.args(gcs)[1]:
        e = sf[c]
        if isinstance(e, Typed) and e.name == "TRIMMED_CURVE":
            a = e.args
            basis = sf[a[1]]
            t0 = next(v.args[0] for v in a[2] if isinstance(v, Typed))
            t1 = next(v.args[0] for v in a[3] if isinstance(v, Typed))
            ts = np.linspace(t0, t1, 4001)
            if basis.name == "LINE":
                o = sf.point(basis.args[1])
                v = sf[basis.args[2]].args
                d = sf.direction(v[1]) * v[2]
                Q = o + ts[:, None] * d
            else:
                pa = sf[basis.args[1]].args
                C, z, x = sf.point(pa[1]), sf.direction(pa[2]), sf.direction(pa[3])
                y = np.cross(z, x)
                ra = basis.args[2]
                rb = basis.args[3] if basis.name == "ELLIPSE" else ra
                Q = C + np.cos(ts)[:, None] * ra * x + np.sin(ts)[:, None] * rb * y
            res.append((basis.name, Q / scale))
            continue
        if isinstance(e, Typed):
            a = e.args
            deg, cps, mults, knots, W = int(a[1]), a[2], a[6], a[7], None
        else:
            deg, cps = int(e["B_SPLINE_CURVE"][0]), e["B_SPLINE_CURVE"][1]
            mults, knots = e["B_SPLINE_CURVE_WITH_KNOTS"][:2]
            W = list(e["RATIONAL_B_SPLINE_CURVE"][0])
        P = [sf.point(p) / scale for p in cps]
        U = [float(u) for u, m in zip(knots, mults) for _ in range(int(m))]
        ts = np.unique(np.r_[np.linspace(U[deg], U[len(P)], 4001), U[deg:len(P) + 1]])   # kinks at knots
        res.append(("B_SPLINE" if W is None else "RATIONAL_B_SPLINE",
                    np.array([geom.eval_bspline(P, W, U, deg, float(t)) for t in ts])))
    return res


def seg_dist(Q, X):
    """Distance from each point X to the polyline Q."""
    A, B = Q[:-1], Q[1:]
    D = B - A
    L2 = np.maximum((D * D).sum(axis=1), 1e-30)
    out = []
    for x in X:
        t = np.clip(((x - A) * D).sum(axis=1) / L2, 0, 1)
        out.append(float(np.linalg.norm(A + t[:, None] * D - x, axis=1).min()))
    return np.array(out)


def blender_points(o):
    """World points Blender evaluates on each spline of o (at its resolution).
    Bezier splines from their handles by the Bernstein formula instead:
    Blender's forward differencing in single precision is ~1e-4 off."""
    M = np.array(o.matrix_world)
    sp = o.data.splines[0]
    if sp.type == 'BEZIER':
        bp = list(sp.bezier_points)
        t = np.linspace(0, 1, 65)[:, None]
        P = []
        for k in range(len(bp) - (0 if sp.use_cyclic_u else 1)):
            a, b = bp[k], bp[(k + 1) % len(bp)]
            c = [np.array(v) for v in (a.co, a.handle_right, b.handle_left, b.co)]
            P += list((1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[1] + 3 * (1 - t) * t * t * c[2] + t ** 3 * c[3])
        return np.array(P) @ M[:3, :3].T + M[:3, 3]
    for sp in o.data.splines:
        sp.resolution_u = 64
    dg = ctx.evaluated_depsgraph_get()
    me = o.evaluated_get(dg).to_mesh()
    P =np.array([M[:3, :3] @ np.array(v.co) + M[:3, 3] for v in me.vertices])
    o.evaluated_get(dg).to_mesh_clear()
    if len(o.data.splines) == 1 and o.data.splines[0].use_cyclic_u:
        P = np.vstack([P, P[:1]])                         # the closing segment
    return P


for analytic in (True, False):
    stats = step_export.export_step(out, list(objs.values()) + [box], unit="MM", scale=1.0, analytic=analytic)
    sf = StepFile(open(out).read())
    reps = sf.of_type("GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION")
    names = {sf.args(r)[0]: r for r in reps}
    check(f"[analytic {analytic}] one wireframe representation per curve object, body still a solid",
          sorted(names) == sorted(objs) and stats["solids"] == 1 and stats["wires"] == len(objs)
          and stats["curves"] == 8 and not stats["failed"] and not stats.get("open_loops"),
          f"{sorted(names)} {stats['solids']} {stats['wires']} {stats['curves']} {stats['failed']}")
    # several objects are an assembly: each wireframe is a part in its object's frame, placed once
    up = {}                                     # child rep -> [(parent rep, child -> parent in metres)]
    for r in sf.of_type("REPRESENTATION_RELATIONSHIP"):
        e = sf[r]
        if isinstance(e, dict) and e.get("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"):
            rr, idt = e["REPRESENTATION_RELATIONSHIP"], sf.args(e["REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"][0])
            T = si.placement_matrix(sf, idt[3], 1 / scale) @ np.linalg.inv(si.placement_matrix(sf, idt[2], 1 / scale))
            up.setdefault(rr[2], []).append((rr[3], T))

    def to_world(rep):
        M = np.eye(4)
        while rep in up:
            (rep, T), = up[rep]                 # exactly one parent: no part is read twice
            M = T @ M
        return M
    check(f"[analytic {analytic}] wireframes placed once each in the assembly",
          all(len(up.get(r, [])) == 1 for r in reps) and not [r for r in sf.of_type("SHAPE_REPRESENTATION_RELATIONSHIP") if not isinstance(sf[r], dict)])
    kinds = {}
    for name, r in names.items():
        gcs = sf.args(r)[1][0]
        check(f"[analytic {analytic}] {name}: a GEOMETRIC_CURVE_SET of the object's name",
              sf.type(gcs) == "GEOMETRIC_CURVE_SET" and sf.args(gcs)[0] == name)
        Mp = to_world(r)
        fc = [(k, Q @ Mp[:3, :3].T + Mp[:3, 3]) for k, Q in file_curves(sf, gcs)]
        kinds[name] = [k for k, _ in fc]
        X = blender_points(objs[name])
        size = float(np.linalg.norm(np.ptp(X, axis=0)))
        d = np.min([seg_dist(Q, X) for _, Q in fc], axis=0)
        # and the other way: every file curve point on Blender's curve (the curve is not longer)
        back = max(float(seg_dist(X, Q[::40]).max()) for _, Q in fc) if len(objs[name].data.splines) == 1 else 0.0
        check(f"[analytic {analytic}] {name} exact: Blender's points on the file curves", d.max() < 1e-6 * size
              and back < 2e-3 * size, f"{kinds[name]} {d.max():.2e} back {back:.2e} size {size:.2f}")
    if analytic:
        check("analytic: line, circle, ellipse, arc as trimmed LINE / CIRCLE / ELLIPSE, the rest B-splines",
              kinds["Line"] == ["LINE"] and kinds["Circle"] == ["CIRCLE"] and kinds["Ellipse"] == ["ELLIPSE"]
              and kinds["Arc"] == ["CIRCLE"] and kinds["Free"] == ["B_SPLINE", "B_SPLINE"]
              and kinds["Bez"] == ["B_SPLINE"] and kinds["Poly"] == ["B_SPLINE"], str(kinds))
        # the 250 degree arc: its trims span 250 degrees
        gcs = sf.args(names["Arc"])[1][0]
        tc = sf.args(sf.args(gcs)[1][0])
        span = next(v.args[0] for v in tc[3] if isinstance(v, Typed)) - next(v.args[0] for v in tc[2] if isinstance(v, Typed))
        check("arc trimmed over its 250 degrees (Blender keeps its CVs in single precision)", abs(math.degrees(span) - 250.0) < 1e-5, f"{math.degrees(span)}")
    else:
        check("analytic off: everything B-splines", all(k[0].endswith("B_SPLINE") for k in kinds.values()),
              str(kinds))

# Curves off: only the body
stats = step_export.export_step(out, list(objs.values()) + [box], curves=False)
check("Curves off leaves curve objects out", stats["wires"] == 0 and stats["bodies"] == 1, str(stats["wires"]))
# only curves: a file without bodies
stats = step_export.export_step(out, [objs["Line"]])
check("curves alone make a file", stats["wires"] == 1 and stats["bodies"] == 0 and os.path.getsize(out) > 0)
# the operator
for o in ctx.scene.objects:
    o.select_set(o.name in ("Circle", "Arc") or o == box)
r = bpy.ops.nproto.export_step(filepath=out, use_selection=True)
sf = StepFile(open(out).read())
check("operator exports the selected curves with the body", r == {'FINISHED'}
      and len(sf.of_type("GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION")) == 2
      and len(sf.of_type("MANIFOLD_SOLID_BREP")) == 1)

# ---------------------------------------------------------------------------
# Import: the curves come back as curve objects, exact
# ---------------------------------------------------------------------------
from blender_nurbs import step_import as si


def exact_points(o, n=4001):
    """[world points along each spline of o, by exact NURBS evaluation]."""
    M = np.array(o.matrix_world)
    out = []
    for sp in o.data.splines:
        deg, P, W, U, closed = step_export.spline_nurbs(sp)
        ts = np.unique(np.r_[np.linspace(U[deg], U[len(P)], n), U[deg:len(P) + 1]])     # kinks at knots
        Q = np.array([geom.eval_bspline(P, W, U, deg, float(t)) for t in ts])
        out.append(Q @ M[:3, :3].T + M[:3, 3])
    return out


for analytic in (True, False):
    step_export.export_step(out, list(objs.values()) + [box], unit="MM", scale=1.0, analytic=analytic)
    before = set(bpy.data.objects)
    r = bpy.ops.nproto.import_step(filepath=out)
    new_objs = [o for o in bpy.data.objects if o not in before]
    got = {o.name.split(".")[0]: o for o in new_objs if o.type == 'CURVE'}
    check(f"[import, analytic {analytic}] one curve object per exported curve object, the body too",
          r == {'FINISHED'} and sorted(got) == sorted(objs) and sum(o.type != 'CURVE' for o in new_objs) == 1,
          f"{sorted(got)} {[o.name for o in new_objs]}")
    for name, src in objs.items():
        o = got.get(name)
        if o is None:
            continue
        X = blender_points(src)
        size = float(np.linalg.norm(np.ptp(X, axis=0)))
        Qs = exact_points(o)
        d = np.min([seg_dist(Q, X) for Q in Qs], axis=0)            # source points on the imported curves
        back = max(float(seg_dist(X, Q[::40]).max()) for Q in Qs) if len(src.data.splines) == 1 else 0.0
        check(f"[import, analytic {analytic}] {name}: {len(src.data.splines)} splines, exact",
              len(o.data.splines) == len(src.data.splines) and d.max() < 1e-6 * size and back < 2e-3 * size,
              f"{len(o.data.splines)} {d.max():.2e} back {back:.2e}")
    for o in new_objs:
        bpy.data.objects.remove(o)

# Centered origin: the curve object sits at its curves' centre, the curves stay put
out_c = os.path.join(os.path.dirname(out), "circle.step")
step_export.export_step(out_c, [objs["Circle"]], unit="MM", scale=1.0)
before = set(bpy.data.objects)
bpy.ops.nproto.import_step(filepath=out_c, origin='CENTRE')
new_objs = [o for o in bpy.data.objects if o not in before]
c_obj = new_objs[0] if len(new_objs) == 1 else None
if c_obj is not None:
    Q = exact_points(c_obj)[0]
    d = float(seg_dist(Q, blender_points(objs["Circle"])).max())
check("Centered origin: curve object at the circle's centre, the circle where it was",
      c_obj is not None and np.abs(np.array(c_obj.matrix_world.translation) - [0, 0, 1]).max() < 1e-6 and d < 1e-6,
      str(c_obj and tuple(c_obj.matrix_world.translation)))
for o in new_objs:
    bpy.data.objects.remove(o)

# Curves off: only the body
before = set(bpy.data.objects)
bpy.ops.nproto.import_step(filepath=out, curves=False)
new_objs = [o for o in bpy.data.objects if o not in before]
check("import with Curves off leaves the curves out", [o.type for o in new_objs] == ['MESH'],
      str([o.type for o in new_objs]))
for o in new_objs:
    bpy.data.objects.remove(o)
# a file of curves alone imports
step_export.export_step(out, [objs["Arc"]])
res, rep = si.read_step(out, 1.0)
check("curves-only file imports its curves", not res and rep["curves"] == 1 and len(rep["wires"]) == 1, str(rep["curves"]))

# Forms other writers use: point trims against the basis sense, parameter trims
# on a B-spline, composite curves, unbounded lines, edge-based wireframes and
# PMI annotation curves (left out)
hand = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('hand.step','',(''),(''),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.));
#2=(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.));
#3=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1,#2)) REPRESENTATION_CONTEXT('',''));
#10=CARTESIAN_POINT('',(0.,0.,0.));
#11=DIRECTION('',(0.,0.,1.));
#12=DIRECTION('',(1.,0.,0.));
#13=AXIS2_PLACEMENT_3D('',#10,#11,#12);
#14=CIRCLE('',#13,10.);
#15=CARTESIAN_POINT('',(10.,0.,0.));
#16=CARTESIAN_POINT('',(0.,10.,0.));
#17=TRIMMED_CURVE('cw arc',#14,(#15),(#16),.F.,.CARTESIAN.);
#20=CARTESIAN_POINT('',(0.,0.,5.));
#21=CARTESIAN_POINT('',(10.,10.,5.));
#22=CARTESIAN_POINT('',(20.,0.,5.));
#23=CARTESIAN_POINT('',(30.,10.,5.));
#24=B_SPLINE_CURVE_WITH_KNOTS('',2,(#20,#21,#22,#23),.UNSPECIFIED.,.F.,.F.,(3,1,3),(0.,1.,2.),.UNSPECIFIED.);
#25=TRIMMED_CURVE('',#24,(PARAMETER_VALUE(0.5)),(PARAMETER_VALUE(1.5)),.T.,.PARAMETER.);
#30=CARTESIAN_POINT('',(0.,0.,-5.));
#31=VECTOR('',#12,1.);
#32=LINE('',#30,#31);
#33=TRIMMED_CURVE('',#32,(PARAMETER_VALUE(0.)),(PARAMETER_VALUE(20.)),.T.,.PARAMETER.);
#34=CARTESIAN_POINT('',(20.,10.,-5.));
#35=CARTESIAN_POINT('',(20.,0.,-5.));
#36=POLYLINE('',(#34,#35));
#37=COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.T.,#33);
#38=COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.F.,#36);
#39=COMPOSITE_CURVE('',(#37,#38),.F.);
#40=GEOMETRIC_CURVE_SET('Sketch',(#17,#25,#39,#32,#10));
#41=GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION('Sketch rep',(#40,#13),#3);
#50=CARTESIAN_POINT('',(0.,0.,20.));
#51=CARTESIAN_POINT('',(10.,0.,20.));
#52=CARTESIAN_POINT('',(10.,10.,20.));
#53=VERTEX_POINT('',#50);
#54=VERTEX_POINT('',#51);
#55=VERTEX_POINT('',#52);
#56=DIRECTION('',(0.,1.,0.));
#57=VECTOR('',#56,1.);
#58=LINE('',#51,#57);
#59=LINE('',#50,#31);
#60=EDGE_CURVE('',#53,#54,#59,.T.);
#61=EDGE_CURVE('',#54,#55,#58,.T.);
#62=CONNECTED_EDGE_SET('',(#60,#61));
#63=EDGE_BASED_WIREFRAME_MODEL('Frame',(#62));
#64=EDGE_BASED_WIREFRAME_SHAPE_REPRESENTATION('',(#63,#13),#3);
#70=POLYLINE('',(#10,#15));
#71=GEOMETRIC_CURVE_SET('pmi',(#70));
#72=ANNOTATION_CURVE_OCCURRENCE('',(),#71);
ENDSEC;
END-ISO-10303-21;
"""
hp = os.path.join(os.path.dirname(out), "hand.step")
open(hp, "w").write(hand)
res, rep = si.read_step(hp, 1.0)
W = {name: (sps, M) for name, sps, M in rep["wires"]}
check("hand file: the Sketch set and the Frame wireframe, no PMI curves", sorted(W) == ["Frame", "Sketch"], str(sorted(W)))
check("hand file: the unbounded line is reported, not imported",
      any("unbounded LINE" in k for k in rep["reasons"]) and len(W.get("Sketch", ([],))[0]) == 3, str(rep["reasons"]))


def spline_pts(sp, n=401):
    from blender_nurbs import curvejoin
    return np.vstack([curvejoin.eval_span(s, np.linspace(0, 1, n)) for s, _, _ in sp])


if "Sketch" in W:
    arc, bs, comp = (spline_pts(sp) for sp in W["Sketch"][0])
    r_ = np.linalg.norm(arc[:, :2], axis=1)
    ang = np.degrees(np.arctan2(arc[:, 1], arc[:, 0]))
    check("point-trimmed arc against the circle's sense: clockwise 270 degrees on r 10 mm",
          np.abs(r_ - 0.010).max() < 1e-12 and np.abs(arc[0] - [0.010, 0, 0]).max() < 1e-12
          and np.abs(arc[-1] - [0, 0.010, 0]).max() < 1e-12 and (ang < -170).any() and not ((ang > 5) & (ang < 85)).any(),
          f"{np.abs(r_ - 0.010).max():.1e}")
    P = [np.array(p) * 0.001 for p in ((0, 0, 5), (10, 10, 5), (20, 0, 5), (30, 10, 5))]
    Ub = [0, 0, 0, 1, 2, 2, 2]
    e0, e1 = (geom.eval_bspline(P, None, Ub, 2, t) for t in (0.5, 1.5))
    mid = geom.eval_bspline(P, None, Ub, 2, 1.0)
    check("parameter-trimmed B-spline: ends at its parameters 0.5 and 1.5, exact",
          np.abs(bs[0] - e0).max() < 1e-12 and np.abs(bs[-1] - e1).max() < 1e-12
          and np.linalg.norm(bs - mid, axis=1).min() < 1e-12)
    check("composite curve: line then the reversed polyline, one spline",
          np.abs(comp[0] - [0, 0, -0.005]).max() < 1e-12 and np.abs(comp[-1] - [0.020, 0.010, -0.005]).max() < 1e-12
          and np.linalg.norm(comp - [0.020, 0, -0.005], axis=1).min() < 1e-12)
if "Frame" in W:
    fr = W["Frame"][0]
    check("edge-based wireframe: its connected edges chained into one spline",
          len(fr) == 1 and np.abs(spline_pts(fr[0])[-1] - [0.010, 0.010, 0.020]).max() < 1e-12, str(len(fr)))

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
