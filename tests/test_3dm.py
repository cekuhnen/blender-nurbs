"""Rhino .3dm import and export (openNURBS in the kernel module):
    blender -b --factory-startup --python tests/test_3dm.py

Round trips the add-on's own objects through .3dm (every brep openNURBS writes
must be valid, solids stay closed, surfaces keep their CVs, the geometry stays
where it was) and reads Rhino-style data written here (singular trims at a
sphere's poles, periodic curves, layers, units). With Rhino's own sample files
in third_party/opennurbs/example_files (see docs/DEVELOPMENT.md) it also
imports and re-exports those."""
import glob, gzip, json, math, os, sys, tempfile, time
import bpy
import numpy as np
from mathutils import Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import rhino_export as rx, rhino_import as ri, store
from blender_nurbs.kernel import load

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
ext = load().blender_ext
TMP = tempfile.mkdtemp()

def clear():
    # one batch: removing objects one by one from a scene of many is slow
    bpy.data.batch_remove(list(bpy.data.objects) + list(bpy.data.collections))

def add(kind, **kw):
    bpy.ops.nproto.add_primitive(kind=kind, **kw)
    return ctx.active_object

def world_samples(o, n=150):
    """World points on an object's surfaces (its display mesh vertices)."""
    M = np.array(o.matrix_world, float)
    V = np.array([v.co for v in o.data.vertices], float)
    V = V[np.linspace(0, len(V) - 1, min(n, len(V))).astype(int)]
    return V @ M[:3, :3].T + M[:3, 3]

def gap(points, o):
    """Largest distance from world points to object o's brep."""
    b = store.get_brep(o)
    Mi = np.linalg.inv(np.array(o.matrix_world, float))
    worst = 0.0
    for p in points:
        q = Mi[:3, :3] @ p + Mi[:3, 3]
        d = min(float(np.linalg.norm(np.array(f.closest_point(tuple(map(float, q)))[0], float) - q)) for f in b.faces())
        worst = max(worst, d)
    return worst * float(np.linalg.norm(np.array(o.matrix_world, float)[:3, :3], 2))

def roundtrip(objs, name, **kw):
    p = os.path.join(TMP, name + ".3dm")
    st = rx.export_3dm(ctx, p, objs, **kw)
    before = set(bpy.data.objects)
    back, rep = ri.import_into_scene(ctx, p)
    return st, rep, [o for o in bpy.data.objects if o not in before], p

# --- solids and surfaces made here -------------------------------------------------------
clear()
box = add("BOX", width=2, depth=1.5, height=1)
cyl = add("CYLINDER", radius=0.5, height=1.2, caps=True, degree="0")
cyl.location, cyl.rotation_euler = (3, 1, 0.5), (0.4, 0.2, 0.3)
sph = add("SPHERE", radius=0.6, degree="0"); sph.location = (0, 3, 0)
tor = add("TORUS", radius=1.0, radius2=0.3, degree="0"); tor.location = (3, 3, 0)
cone = add("CONE", radius=0.5, radius2=0.2, height=1.0, caps=True, degree="0"); cone.location = (6, 0, 0)
pln = add("PLANE", width=1, length=2); pln.location = (-3, 0, 0)
bx = add("BOX", width=2, depth=2, height=1); bx.location = (0, -4, 0)
dr = add("CYLINDER", radius=0.4, height=3, caps=True, degree="0"); dr.location = (0.3, -4, 0)
ctx.view_layer.update()
bpy.ops.nproto.boolean(operation="DIFFERENCE", names=json.dumps([bx.name, dr.name]))
drill = ctx.active_object
sp2 = add("SPHERE", radius=0.8, degree="0"); sp2.location = (6, 3, 0)
hole = add("CYLINDER", radius=0.3, height=3, caps=True, degree="0"); hole.location = (6.2, 3, 0)
ctx.view_layer.update()
bpy.ops.nproto.boolean(operation="DIFFERENCE", names=json.dumps([sp2.name, hole.name]))
holed = ctx.active_object
ctx.view_layer.update()

src = [box, cyl, sph, tor, cone, pln, drill, holed]
for o, nm in zip(src, ("box", "cyl", "sph", "tor", "cone", "pln", "drill", "holed")):
    o.name = nm
info = {o.name: (store.get_brep(o).face_count(), bool(store.get_brep(o).is_manifold_solid()), store.is_natural(o),
                 world_samples(o)) for o in src}
st, rep, back, path = roundtrip(src, "solids", unit="MM")
check("export: every object written, no brep openNURBS finds invalid",
      st["breps"] == len(src) and not st["failed"] and not st["problems"], f"{st['failed']} {st['problems'][:1]}")
m = ri.read_3dm(path)
B = {o["name"]: o["geometry"] for o in m["objects"] if o["kind"] == "brep"}
check("read back: openNURBS's own check on every brep", all(b["valid"] for b in B.values()),
      str([n for n, b in B.items() if not b["valid"]]))
check("read back: closed bodies are Rhino solids",
      all(B[n]["solid"] == info[n][1] for n in info), str({n: (B[n]["solid"], info[n][1]) for n in info}))
check("the sphere's poles are singular trims (Rhino's form of a sphere)",
      sum(1 for t in B[sph.name]["trims"] if t["type"] == ri.TRIM_SINGULAR) == 2)
check("units: millimetres", abs(m["settings"]["meters_per_unit"] - 0.001) < 1e-12)
check("import: nothing failed", rep["failed"] == 0, str(rep["reasons"]))
for n, (nf, solid, nat, P) in info.items():
    o = next((b for b in back if store.is_nurbs(b) and b.name.split(".")[0] == n), None)
    if o is None:
        check(f"{n}: read back", False)
        continue
    b = store.get_brep(o)
    g = gap(P, o)
    check(f"{n}: {nf} faces, {'closed' if solid else 'open'}, within 1e-6 of where it was",
          b.face_count() == nf and bool(b.is_manifold_solid()) == solid and g < 1e-6, f"faces {b.face_count()} gap {g:.2e}")
    if nat:
        check(f"{n}: comes back a natural surface", store.is_natural(o))

# a natural surface keeps its CV net exactly
o = next(b for b in back if b.name.split(".")[0] == "pln")
a, c = ext.surface_cvs(store.get_surfaces(pln)[0]), ext.surface_cvs(store.get_surfaces(o)[0])
Ma, Mc = np.array(pln.matrix_world, float), np.array(o.matrix_world, float)
Pa = np.array(a["points"]) @ Ma[:3, :3].T + Ma[:3, 3]
Pc = np.array(c["points"]) @ Mc[:3, :3].T + Mc[:3, 3]
check("plane: same degrees, CV count and CVs", (a["degree_u"], a["degree_v"], a["count_u"], a["count_v"]) ==
      (c["degree_u"], c["degree_v"], c["count_u"], c["count_v"]) and np.abs(Pa - Pc).max() < 1e-9)

# --- kernel-made fillet bodies ------------------------------------------------------------
clear()
fil = []
for nm in ("fillet_coiled_base", "fillet_ply_corner", "shell_corner_blend", "split_tube_frame"):
    with gzip.open(os.path.join(ROOT, "tests", "data", nm + ".sm.gz"), "rt") as f:
        fil.append(store.new_object_text(ctx, nm, f.read()))
p = os.path.join(TMP, "fillets.3dm")
st = rx.export_3dm(ctx, p, fil, unit="MM")
m = ri.read_3dm(p)
check("fillet / shell / split bodies: written, every brep valid", st["breps"] == len(fil) and not st["problems"]
      and all(o["geometry"]["valid"] for o in m["objects"]), f"{st['failed']} {[q['log'][:120] for q in st['problems']]}")
check("... and their faces all there", sum(len(o["geometry"]["faces"]) for o in m["objects"]) ==
      sum(store.get_brep(o).face_count() for o in fil) - st["skipped_faces"])

# --- curves ------------------------------------------------------------------------------
clear()
circ = add("CIRCLE", radius=0.6, degree="0")            # exact: rational, cyclic
circ.name = "circ"
cv = bpy.data.curves.new("cv", 'CURVE'); cv.dimensions = '3D'
sp = cv.splines.new('NURBS'); sp.points.add(5)
for i, q in enumerate(sp.points):
    q.co = (i * 0.5, math.sin(i), 0.2 * i, 1.0)
sp.order_u = 4; sp.use_endpoint_u = True
cvo = bpy.data.objects.new("cv", cv); ctx.scene.collection.objects.link(cvo)
ctx.view_layer.update()
st, rep, back, p = roundtrip([circ, cvo], "curves", unit="MM")
check("curves: both written and read", st["curves"] == 2 and rep["curves"] == 2)
for o0 in (circ, cvo):
    o1 = next(b for b in back if b.name.split(".")[0] == o0.name.split(".")[0] and b is not o0)
    s0, s1 = o0.data.splines[0], o1.data.splines[0]
    P0 = np.array([tuple(q.co) for q in s0.points]); P1 = np.array([tuple(q.co) for q in s1.points])
    M0, M1 = np.array(o0.matrix_world), np.array(o1.matrix_world)
    W0 = P0[:, :3] @ M0[:3, :3].T + M0[:3, 3]; W1 = P1[:, :3] @ M1[:3, :3].T + M1[:3, 3]
    same = (len(P0) == len(P1) and s0.order_u == s1.order_u and np.abs(W0 - W1).max() < 1e-6
            and np.abs(P0[:, 3] - P1[:, 3]).max() < 1e-6)
    check(f"{o0.name}: same order, CVs and weights", same, f"{len(P0)} vs {len(P1)} CVs, order {s0.order_u}/{s1.order_u}")

# --- Rhino-style data written here: periodic curve, a non-uniform one, layers, inches ---------
clear()
K = [float(k) for k in range(-3, 9)]                          # periodic cubic, 8 CVs (3 repeat): uniform knots
ang = [2 * math.pi * i / 5 for i in range(5)]
P = [(math.cos(a), math.sin(a), 0.0) for a in ang]
P = P + P[:3]
per = {"degree": 3, "points": P, "weights": [], "knots": K}
nonu = {"degree": 2, "points": [(0, 0, 0), (1, 2, 0), (3, 2, 0), (4, 0, 0)], "weights": [],
        "knots": [0, 0, 0, 0.3, 1, 1, 1]}
data = {"settings": {"unit_system": 8, "tolerance": 0.001},           # inches
        "layers": [{"name": "Parts", "parent": -1}, {"name": "Rims", "parent": 0}],
        "objects": [{"name": "loop", "kind": "curve", "layer": 1, "geometry": per},
                    {"name": "arcish", "kind": "curve", "layer": 0, "geometry": nonu}]}
p = os.path.join(TMP, "rhino_style.3dm")
ext.write_3dm(p, data, 0)
objs, rep = ri.import_into_scene(ctx, p)
loop = bpy.data.objects.get("loop"); arc = bpy.data.objects.get("arcish")
check("periodic uniform cubic: a cyclic spline with its 5 CVs", loop is not None and loop.data.splines[0].use_cyclic_u
      and len(loop.data.splines[0].points) == 5 and loop.data.splines[0].order_u == 4)
check("inches: 1 in is 0.0254 m", loop is not None and abs(max(abs(q.co[0]) for q in loop.data.splines[0].points) - 0.0254) < 1e-7)
from blender_nurbs import geom
if arc is not None:
    s = arc.data.splines[0]
    deg, Pc, Wc, Uc = geom.blender_nurbs_to_clamped([tuple(q.co[:3]) for q in s.points], [q.co[3] for q in s.points],
                                                    s.order_u, s.use_cyclic_u, s.use_endpoint_u, s.use_bezier_u)
    ts = np.linspace(0, 1, 21)
    A = np.array([geom.eval_bspline(Pc, Wc, Uc, deg, t) for t in ts])
    Bq = np.array([geom.eval_bspline(nonu["points"], None, nonu["knots"], 2, t) for t in np.linspace(0, 1, 401)]) * 0.0254
    d = max(np.min(np.linalg.norm(Bq - a, axis=1)) for a in A)
    check("non-uniform knots: a spline of the same shape", d < 2e-4 * 0.0254 * 4, f"{d:.2e}")
else:
    check("non-uniform curve read", False)
rims = bpy.data.collections.get("Rims"); parts = bpy.data.collections.get("Parts")
check("layers: nested collections, objects on their layers", rims is not None and parts is not None
      and rims.name in parts.children and loop is not None and loop.name in rims.objects)

# a Rhino-style trimmed sphere: four trims round its outer loop (two singular), a hole through it
def rat_circle_rows(R, z, n=9):
    w = math.sqrt(0.5)
    pts = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0)]
    return [((R * x, R * y, z), (1.0 if i % 2 == 0 else w)) for i, (x, y) in enumerate(pts)]
w2 = math.sqrt(0.5)
merid = [((0, -1), 1.0), ((1, -1), w2), ((1, 0), 1.0), ((1, 1), w2), ((0, 1), 1.0)]   # (r, z): south pole to north
ring = rat_circle_rows(1.0, 0.0)
S = {"degree_u": 2, "degree_v": 2, "count_u": 9, "count_v": 5, "points": [], "weights": [],
     "knots_u": [0, 0, 0, .25, .25, .5, .5, .75, .75, 1, 1, 1], "knots_v": [0, 0, 0, .5, .5, 1, 1, 1]}
for (q, wu) in ring:
    for (r_, z), wv in merid:
        S["points"].append((q[0] * r_, q[1] * r_, z))
        S["weights"].append(wu * wv)
line = lambda a, b: {"degree": 1, "points": [(*a, 0.0), (*b, 0.0)], "weights": [], "knots": [0, 0, 1, 1]}
# u: round the axis (9 CVs), v: pole to pole (5 CVs), u-major
# 3D edges: the seam meridian from south pole to north pole (x >= 0, y = 0)
seam3 = {"degree": 2, "points": [(r_ * 1.0, 0.0, z) for (r_, z), _ in merid], "weights": [wv for _, wv in merid],
         "knots": [0, 0, 0, .5, .5, 1, 1, 1]}
# a small circle hole near the equator on the far side: in (u, v) round (0.5, 0.5)
hole_uv = {"degree": 1, "points": [(0.5 + 0.05 * math.cos(-t), 0.5 + 0.05 * math.sin(-t), 0.0) for t in np.linspace(0, 2 * math.pi, 33)],
           "weights": [], "knots": [0.0] + list(np.linspace(0, 1, 33)) + [1.0]}
def lift(c, n=33):
    from blender_nurbs import geom as g
    U = c["knots"]
    out = []
    for t in np.linspace(0, 1, n):
        u, v = g.eval_bspline(c["points"], None, U, c["degree"], min(t, 1 - 1e-12))[:2]
        # evaluate the sphere at (u, v) by its own definition: angle 2 pi u round, -pi/2 + pi v up
        th, ph = 2 * math.pi * u, -math.pi / 2 + math.pi * v
        out.append((math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph)))
    return out
hole3 = lift(hole_uv)
hole3_c = {"degree": 1, "points": hole3, "weights": [], "knots": [0.0] + list(np.linspace(0, 1, 33)) + [1.0]}
brep = {"surfaces": [S], "vertices": [(0, 0, -1), (0, 0, 1), hole3[0]],
        "edges": [{"curve": seam3, "v": (0, 1), "tol": 1e-6}, {"curve": hole3_c, "v": (2, 2), "tol": 2e-2}],
        "faces": [{"surface": 0, "rev": False, "loops": [
            {"outer": True, "trims": [{"curve": line((0, 0), (1, 0)), "edge": -1, "vertex": 0},
                                      {"curve": line((1, 0), (1, 1)), "edge": 0, "rev3d": False},
                                      {"curve": line((1, 1), (0, 1)), "edge": -1, "vertex": 1},
                                      {"curve": line((0, 1), (0, 0)), "edge": 0, "rev3d": True}]},
            {"outer": False, "trims": [{"curve": hole_uv, "edge": 1, "rev3d": False}]}]}]}
r = ext.check_3dm_brep(brep)
check("hand-made Rhino-style sphere with a hole is a valid openNURBS brep", r["valid"], r["log"][:300])
clear()
p = os.path.join(TMP, "sphere_hole.3dm")
ext.write_3dm(p, {"settings": {"unit_system": 4, "tolerance": 0.001},
                  "objects": [{"name": "holed sphere", "kind": "brep", "geometry": brep}]}, 0)
objs, rep = ri.import_into_scene(ctx, p)
o = bpy.data.objects.get("holed sphere")
check("... imports through its singular and seam trims: one trimmed face", o is not None and rep["failed"] == 0
      and store.get_brep(o).face_count() == 1 and not store.is_natural(o), str(rep["reasons"]))
if o is not None:
    b = store.get_brep(o)
    P = world_samples(o, 300)
    rr = np.linalg.norm(P, axis=1)
    check("... on the unit sphere, the hole cut out (no point near its middle)", np.abs(rr - 1).max() < 1e-6
          and np.min(np.linalg.norm(P - np.array([-1.0, 0.0, 0.0]), axis=1)) > 0.05, f"{np.abs(rr - 1).max():.1e}")

# --- blocks: collection instances out, block instances back in -----------------------------------
clear()
bolt = bpy.data.collections.new("Bolt")
ctx.scene.collection.children.link(bolt)
shank = add("CYLINDER", radius=0.1, height=0.8, caps=True, degree="0")
shank.location = (1.0, 2.0, 0.4)
for c in list(shank.users_collection):
    c.objects.unlink(shank)
bolt.objects.link(shank)
bolt.instance_offset = (1.0, 2.0, 0.0)
ctx.view_layer.layer_collection.children["Bolt"].exclude = True     # the source is not in the scene itself
insts = []
for i, (loc, rot) in enumerate((((5, 0, 0), (0, 0, 0)), ((0, 5, 1), (0.5, 0.2, 0.0)))):
    e = bpy.data.objects.new(f"bolt{i}", None)
    e.instance_type = 'COLLECTION'; e.instance_collection = bolt
    e.location, e.rotation_euler = loc, rot
    ctx.scene.collection.objects.link(e)
    insts.append(e)
ctx.view_layer.update()
def placed_box(M, verts):
    V = np.array(verts, float) @ M[:3, :3].T + M[:3, 3]
    return np.r_[V.min(axis=0), V.max(axis=0)]
shank_v = [tuple(v.co) for v in shank.data.vertices]
want = sorted([placed_box(np.array(e.matrix_world, float) @ np.array([[1, 0, 0, -1.0], [0, 1, 0, -2.0], [0, 0, 1, 0],
              [0, 0, 0, 1]]) @ np.array(shank.matrix_world, float), shank_v) for e in insts], key=lambda b: b[0])
p = os.path.join(TMP, "blocks.3dm")
st = rx.export_3dm(ctx, p, [o for o in ctx.scene.objects if o.visible_get()], unit="MM")
m = ri.read_3dm(p)
idefs = m["definitions"]
check("export: one block definition (the bolt), two instances", st["blocks"] == 1 and st["instances"] == 2
      and len(idefs) == 1 and len(idefs[0]["objects"]) == 1
      and sum(1 for o in m["objects"] if o["kind"] == "instance") == 2, f"{st['blocks']} {st['instances']}")
clear()
objs, rep = ri.import_into_scene(ctx, p)
es = [o for o in bpy.data.objects if o.instance_type == 'COLLECTION']
check("import: two collection instances of one block collection", rep["instances"] == 2 and len(es) == 2
      and len({e.instance_collection.name for e in es}) == 1, str(rep))
if len(es) == 2:
    blk = es[0].instance_collection
    member = next(o for o in blk.all_objects if store.is_nurbs(o))
    mv = [tuple(v.co) for v in member.data.vertices]
    got = sorted([placed_box(np.array(e.matrix_world, float) @ np.array(member.matrix_world, float), mv) for e in es],
                 key=lambda b: b[0])
    err = max(float(np.abs(g - w).max()) for g, w in zip(got, want))
    check("... each placed where the bolt was (the block's own origin at the collection's instance offset)",
          err < 1e-6, f"{err:.1e}")
    check("... the block's collection kept in the file, out of the view layer",
          blk.name in bpy.data.collections and blk.users > 0)

# --- the File menu operators -----------------------------------------------------------------
clear()
a = add("BOX", width=1, depth=1, height=1)
b = add("SPHERE", radius=0.4, degree="0"); b.location = (2, 0, 0)
ctx.view_layer.update()
for o in ctx.selected_objects:
    o.select_set(False)
a.select_set(True)
p = os.path.join(TMP, "op.3dm")
r = bpy.ops.nproto.export_3dm(filepath=p, use_selection=True, unit='CM', version='70')
m = ri.read_3dm(p)
check("Export operator: the selection only, in centimetres, a Rhino 7 file", r == {'FINISHED'}
      and len(m["objects"]) == 1 and abs(m["settings"]["meters_per_unit"] - 0.01) < 1e-12
      and m["settings"]["archive_version"] == 70, str(m["settings"]))
r = bpy.ops.nproto.import_3dm(filepath=p)
new = [o for o in ctx.selected_objects if store.is_nurbs(o)]
check("Import operator: the box back, selected, 1 m wide", r == {'FINISHED'} and len(new) == 1 and
      abs(new[0].dimensions.x - 1.0) < 1e-6, str([o.dimensions[:] for o in new]))

# --- export of tolerant / unusual kernel breps (found checking exports in Rhino 8) -----------------
# A user's boot model: a trimmed upright cylinder whose edge ranges run past their vertices
# (the kernel bounds an edge by its vertices, Rhino by its curve, which the trims must meet),
# and an elbow joined to it. Each, and both joined, must be valid Rhino breps.
clear()
with gzip.open(os.path.join(ROOT, "tests", "data", "join_tangent_elbow.json.gz"), "rt") as f:
    tg = json.load(f)
parts = [store.new_object_text(ctx, "TG_" + k, t) for k, t in tg.items()]
for o in parts:
    st = rx.export_3dm(ctx, os.path.join(TMP, o.name + ".3dm"), [o], unit="MM")
    check(f"{o.name}: a valid Rhino brep (its edges end where its trims do)", not st["problems"] and not st["failed"],
          str([q["log"][:160] for q in st["problems"]]))
bpy.ops.object.select_all(action='DESELECT')
for o in parts:
    o.select_set(True)
ctx.view_layer.objects.active = parts[-1]
bpy.ops.nproto.join()
st = rx.export_3dm(ctx, os.path.join(TMP, "tg_joined.3dm"), [ctx.active_object], unit="MM")
check("tangent elbow joined to it: a valid Rhino brep", not st["problems"] and not st["failed"] and
      st["max_edge_tol"] < 5.0, f"{[q['log'][:160] for q in st['problems']]} tol {st['max_edge_tol']} mm")

# a sliver face: its domain is 1 wide in u and 6.4e-5 in v -- the side snapping works per
# direction, so the two long sides do not collapse onto one
dom = ((0.0, 1.0), (0.249873, 0.249937))
line = lambda a, b: {"degree": 1, "points": [(*a, 0.0), (*b, 0.0)], "weights": [], "knots": [0.0, 0.0, 1.0, 1.0]}
sl = [{"curve": line((0, 0.249873), (1, 0.249873)), "edge": 0, "rev3d": False},
      {"curve": line((1, 0.249873), (1, 0.249937)), "edge": 1, "rev3d": False},
      {"curve": line((1, 0.249937), (0, 0.249937)), "edge": 2, "rev3d": False},
      {"curve": line((0, 0.249937), (0, 0.249873)), "edge": 3, "rev3d": False}]
E4 = [{"v": (k, (k + 1) % 4)} for k in range(4)]
out = rx.BrepWriter._repair_loop(sl, None, E4, 1.0, dom)
check("sliver face: its trims keep both long sides", len(out) == 4 and
      abs(out[1]["curve"]["points"][-1][1] - 0.249937) < 1e-12 and abs(out[3]["curve"]["points"][0][1] - 0.249937) < 1e-12,
      str([t["curve"]["points"] for t in out]))
# points (a Rhino point or point cloud comes in as a mesh of vertices only) go back out as points
clear()
pts = [(0.1, 0.2, 0.3), (1.0, -2.0, 0.5), (3.0, 0.0, -1.0)]
for nm, P in (("pt_cloud", pts), ("pt_one", pts[:1])):
    me = bpy.data.meshes.new(nm)
    me.from_pydata(P, [], [])
    ob = bpy.data.objects.new(nm, me)
    ctx.scene.collection.objects.link(ob)
p = os.path.join(TMP, "points.3dm")
st = rx.export_3dm(ctx, p, list(ctx.scene.objects), unit="MM")
m = ri.read_3dm(p)
got = {o["name"]: o["geometry"] for o in m["objects"] if o["kind"] == "points"}
check("points: a point cloud and a single point written as Rhino points, in place", st["points"] == 2 and
      set(got) == {"pt_cloud", "pt_one"} and len(got["pt_cloud"]) == 3 and
      np.abs(np.array(got["pt_cloud"]) - 1000 * np.array(pts)).max() < 1e-3, str(got))

# a block of a mesh keeps its mesh with Meshes off (the File menu's default): SpaceMusic's particle
# exports are blocks of meshes, and an empty block makes every instance of it invisible in Rhino
clear()
me = bpy.data.meshes.new("cube")
me.from_pydata([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], [],
               [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
part = bpy.data.collections.new("particle")
part.objects.link(bpy.data.objects.new("cube", me))
for i in range(3):
    e = bpy.data.objects.new(f"p{i}", None)
    e.instance_type, e.instance_collection, e.location = 'COLLECTION', part, (2 * i, 0, 0)
    ctx.scene.collection.objects.link(e)
ctx.view_layer.update()
p = os.path.join(TMP, "mesh_block.3dm")
st = rx.export_3dm(ctx, p, rx.export_objects(ctx), unit="MM", meshes=False)
m = ri.read_3dm(p)
check("block of a mesh with Meshes off: the block holds its mesh, three instances",
      st["instances"] == 3 and len(m["definitions"]) == 1 and len(m["definitions"][0]["objects"]) == 1
      and sum(1 for o in m["objects"] if o["kind"] == "mesh" and o.get("definition_object")) == 1,
      str([len(d["objects"]) for d in m["definitions"]]))

# hidden collections go out as hidden layers and come back hidden; objects hidden on their own
# and collections excluded from the view layer (where imported blocks live) stay out
clear()
def mesh_obj(name, coll):
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob
shown, off, eye, gone = (bpy.data.collections.new(n) for n in ("Shown", "Off", "Eye", "Excluded"))
for c in (shown, off, eye, gone):
    ctx.scene.collection.children.link(c)
off.hide_viewport = True                                   # its own monitor icon
lcs = rx._layer_collections(ctx.view_layer)
lcs["Eye"].hide_viewport = True                            # its eye in the view layer
lcs["Excluded"].exclude = True
mesh_obj("in_shown", shown); mesh_obj("in_off", off); mesh_obj("in_eye", eye); mesh_obj("in_gone", gone)
mesh_obj("hidden_self", shown).hide_set(True)
ctx.view_layer.update()
names = sorted(o.name for o in rx.export_objects(ctx))
check("export objects: hidden collections in, excluded collections and hidden objects out",
      names == ["in_eye", "in_off", "in_shown"], str(names))
p = os.path.join(TMP, "hidden_layers.3dm")
st = rx.export_3dm(ctx, p, rx.export_objects(ctx), unit="MM", meshes=True)
m = ri.read_3dm(p)
vis = {L["name"]: L["visible"] for L in m["layers"]}
check("hidden collections are hidden layers, the shown one visible",
      vis.get("Shown") is True and vis.get("Off") is False and vis.get("Eye") is False and "Excluded" not in vis, str(vis))
clear()
ri.import_into_scene(ctx, p)
back = {c.name.split(".")[0]: c for c in bpy.data.collections}
check("read back: the hidden layers' collections hidden, their objects there",
      "Off" in back and back["Off"].hide_viewport and "Eye" in back and back["Eye"].hide_viewport
      and not back["Shown"].hide_viewport and {"in_off", "in_eye"} <= {o.name.split(".")[0] for o in bpy.data.objects},
      str({k: c.hide_viewport for k, c in back.items()}))

# many block instances: the export and the scene update after an import stay quick (both used to
# scan the whole scene once per object: 20k instances took 16 s to export, 9 s to update)
clear()
N = 20000
part = bpy.data.collections.new("particle")
part.objects.link(bpy.data.objects.new("cube", me))
for i in range(N):
    e = bpy.data.objects.new(f"q{i}", None)
    e.instance_type, e.instance_collection, e.location = 'COLLECTION', part, (i % 200, i // 200, 0)
    ctx.scene.collection.objects.link(e)
t0 = time.perf_counter()
ctx.view_layer.update()
t_upd = time.perf_counter() - t0
t0 = time.perf_counter()
st = rx.export_3dm(ctx, os.path.join(TMP, "many.3dm"), rx.export_objects(ctx), unit="MM")
t_exp = time.perf_counter() - t0
check(f"{N} block instances: scene update and export each under 6 s", st["instances"] == N and t_upd < 6.0
      and t_exp < 6.0, f"update {t_upd:.1f} s, export {t_exp:.1f} s")

# --- block instancers: many instances of one block on a layer as ONE object (instancer.py) ------------
from blender_nurbs import instancer as inst
rng = np.random.default_rng(7)

def random_xforms(n, spread=3.0):
    """n affine transforms like a particle export's: rotation x non-uniform scale + translation."""
    q = rng.normal(size=(n, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                  np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                  np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
    M = np.zeros((n, 4, 4))
    M[:, :3, :3] = R * rng.uniform(0.05, 0.3, size=(n, 1, 3))
    M[:, :3, 3] = rng.uniform(-spread, spread, size=(n, 3))
    M[:, 3, 3] = 1.0
    return M

def placed(pred):
    """World matrices of the evaluated collection instances whose instancer passes pred, in a fixed order."""
    dg = ctx.evaluated_depsgraph_get()
    W = np.array([np.array(i.matrix_world) for i in dg.object_instances
                  if i.is_instance and i.parent is not None and pred(i.parent.original)])
    return W[np.lexsort(np.round(W[:, :3, 3], 4).T)] if len(W) else W

def f32(M):
    return M.astype(np.float32).astype(float)

clear()
blk = bpy.data.collections.new("particle")
blk.objects.link(bpy.data.objects.new("cube", me))
other = bpy.data.collections.new("other")
other.objects.link(bpy.data.objects.new("cube2", me))
lay = bpy.data.collections.new("Particles")
ctx.scene.collection.children.link(lay)
N = ri.AUTO_MIN + 500
M = random_xforms(N)
big = inst.make("particles", blk, M, lay)
small = []
for X in random_xforms(3):                       # a few instances of another block: stay single objects
    e = bpy.data.objects.new("o", None)
    e.instance_type, e.instance_collection, e.matrix_world = 'COLLECTION', other, Matrix(X.tolist())
    lay.objects.link(e)
    small.append(e)
ctx.view_layer.update()
check("instancer: its evaluated instances sit exactly at its transforms",
      np.abs(placed(inst.is_instancer) - f32(M)[np.lexsort(np.round(f32(M)[:, :3, 3], 4).T)]).max() < 1e-6)
p = os.path.join(TMP, "instancer.3dm")
st = rx.export_3dm(ctx, p, rx.export_objects(ctx), unit="MM")
m = ri.read_3dm(p)
got = sorted(len([o for o in m["objects"] if o["kind"] == "instance" and o["geometry"]["definition"] == d["id"]])
             for d in m["definitions"])
check("export: an instancer's instances are Rhino block instances of one block", st["instances"] == N + 3
      and st["blocks"] == 2 and got == [3, N] and not st["failed"], f"{st['instances']} {got} {st['failed'][:1]}")
clear()
objs, rep = ri.import_into_scene(ctx, p)
ins = [o for o in bpy.data.objects if inst.is_instancer(o)]
sep = [o for o in bpy.data.objects if o.instance_type == 'COLLECTION']
check(f"import (Auto): over {ri.AUTO_MIN} instances of a block on a layer -> one instancer, 3 -> 3 objects",
      len(ins) == 1 and inst.count(ins[0]) == N and len(sep) == 3 and rep["instances"] == N + 3
      and len(bpy.data.objects) < 20, f"{len(ins)} {len(sep)} {rep['instances']}")
if ins:
    gotm = np.array(ins[0].matrix_world, float)[None] @ inst.matrices(ins[0])
    want = f32(M)                                 # out in millimetres and back in metres
    k1, k2 = np.lexsort(np.round(want[:, :3, 3], 4).T), np.lexsort(np.round(gotm[:, :3, 3], 4).T)
    check("round trip: every instance's transform back as it was", np.abs(want[k1] - gotm[k2]).max() < 1e-5,
          f"{np.abs(want[k1] - gotm[k2]).max():.1e}")
    ctx.view_layer.update()
    A = placed(inst.is_instancer)
    clear()
    ri.import_into_scene(ctx, p, block_instances='SEPARATE')
    ctx.view_layer.update()
    B = placed(lambda o: o.instance_type == 'COLLECTION' and o.instance_collection.name.startswith("particle"))
    check("an instancer places its block exactly where separate objects do",
          A.shape == B.shape and np.abs(A - B).max() < 1e-6, f"{A.shape} {B.shape}")
    check("Separate Objects: one object per instance",
          sum(1 for o in bpy.data.objects if o.instance_type == 'COLLECTION') == N + 3)
clear()
ri.import_into_scene(ctx, p, block_instances='ONE_OBJECT')
check("One Object per Block: the 3 instances of the other block are one instancer too",
      sorted(inst.count(o) for o in bpy.data.objects if inst.is_instancer(o)) == [3, N])

# hidden layer, mixed scene, Separate Instances, points in the viewport
clear()
blk = bpy.data.collections.new("particle")
blk.objects.link(bpy.data.objects.new("cube", me))
lay, hid = bpy.data.collections.new("Shown"), bpy.data.collections.new("Hidden")
for c in (lay, hid):
    ctx.scene.collection.children.link(c)
hid.hide_viewport = True
M1, M2 = random_xforms(ri.AUTO_MIN + 10), random_xforms(ri.AUTO_MIN + 20)
inst.make("a", blk, M1, lay)
inst.make("b", blk, M2, hid)
e = bpy.data.objects.new("single", None)
e.instance_type, e.instance_collection = 'COLLECTION', blk
lay.objects.link(e)
ctx.view_layer.update()
p = os.path.join(TMP, "instancer_hidden.3dm")
st = rx.export_3dm(ctx, p, rx.export_objects(ctx), unit="MM")
check("mixed scene: two instancers and a single instance of one block -> one block, all instances",
      st["blocks"] == 1 and st["instances"] == len(M1) + len(M2) + 1, f"{st['blocks']} {st['instances']}")
clear()
ri.import_into_scene(ctx, p)
hidden = [o for o in bpy.data.objects if inst.is_instancer(o) and any(c.hide_viewport for c in o.users_collection)]
check("an instancer on a hidden layer comes back on a hidden layer",
      len(hidden) == 1 and inst.count(hidden[0]) == len(M2))
shown = next(o for o in bpy.data.objects if inst.is_instancer(o) and o not in hidden)
inst.set_input(shown, inst.IN_POINTS, True)
ctx.view_layer.update()
n_inst = sum(1 for i in ctx.evaluated_depsgraph_get().object_instances if i.is_instance and i.parent
             and i.parent.original == shown and i.object.type != 'POINTCLOUD')      # (the points are one)
check("Points in Viewport: the viewport shows points, no block instances", n_inst == 0, f"{n_inst} instances")
inst.set_input(shown, inst.IN_POINTS, False)
W0 = np.array(shown.matrix_world, float)[None] @ inst.matrices(shown)
blockname = inst.block_of(shown).name
made = inst.separate(shown)
W1 = np.array([np.array(o.matrix_world) for o in made])
check("Separate Instances: one collection instance per instance, each where it was",
      len(made) == len(W0) and all(o.instance_collection.name == blockname for o in made)
      and np.abs(W0 - W1).max() < 1e-6 and sum(1 for o in bpy.data.objects if inst.is_instancer(o)) == 1)

# n-gons: written as their triangles, triangles and quads as they are
clear()
ng_me = bpy.data.meshes.new("ngon")
ng_me.from_pydata([(0, 0, 0), (1, 0, 0), (1.5, 1, 0), (0.5, 1.6, 0), (-0.5, 1, 0), (2, 0, 0), (2, 1, 0)], [],
                  [(0, 1, 2, 3, 4), (1, 5, 6, 2), (2, 6, 3)])
ctx.scene.collection.objects.link(bpy.data.objects.new("ngon", ng_me))
ctx.view_layer.update()
p = os.path.join(TMP, "ngon.3dm")
rx.export_3dm(ctx, p, rx.export_objects(ctx), unit="MM", meshes=True)
mm = next(o for o in ri.read_3dm(p)["objects"] if o["kind"] == "mesh")["geometry"]
check("mesh export: a pentagon as 3 triangles, a quad and a triangle as they are",
      len(mm["vertices"]) == 7 and len(mm["faces"]) == 5, str(mm["faces"]))

# many instances: import and export stay quick
clear()
blk = bpy.data.collections.new("particle")
blk.objects.link(bpy.data.objects.new("cube", me))
N = 300000
big = inst.make("many", blk, random_xforms(N, 20.0), ctx.scene.collection)
ctx.view_layer.update()
t0 = time.perf_counter()
st = rx.export_3dm(ctx, os.path.join(TMP, "many_inst.3dm"), rx.export_objects(ctx), unit="MM")
t_exp = time.perf_counter() - t0
clear()
t0 = time.perf_counter()
objs, rep = ri.import_into_scene(ctx, os.path.join(TMP, "many_inst.3dm"))
ctx.view_layer.update()
t_imp = time.perf_counter() - t0
check(f"{N} instances: export and import (with the first scene update) each under 15 s",
      st["instances"] == N and rep["instances"] == N and t_exp < 15.0 and t_imp < 15.0,
      f"export {t_exp:.1f} s, import {t_imp:.1f} s")

check("file tolerance rounded up to 1, 2 or 5 x 10^k",
      [rx._nice_up(x) for x in (0.001, 0.0403, 0.0021)] == [0.001, 0.05, 0.005])

# --- summary, size, progress and stopping ----------------------------------------------------
clear()
box = add("BOX", width=2, depth=2, height=2)   # 2 m: written in centimetres it is 200 cm across
p = os.path.join(TMP, "summary_cm.3dm")
rx.export_3dm(ctx, p, [box], unit="CM")
d = ext.peek_3dm(p)
size = [d["bbox"][1][i] - d["bbox"][0][i] for i in range(3)] if d["bbox"] else None
check("peek: a centimetre file's units, counts and size without reading its geometry",
      d["unit_system"] == 3 and abs(d["meters_per_unit"] - 0.01) < 1e-12 and d["counts"].get("brep") == 1
      and d["faces"] == len(store.get_brep(box).faces()) and size is not None
      and max(abs(x - 200.0) for x in size) < 1e-3, str(d))
clear()
steps = []
objs, rep = ri.import_into_scene(ctx, p, progress=lambda f, t: steps.append((f, t)))
level, msg = ri.report_message(rep)
check("import report: the file's units and its size, in the file and in the scene",
      "in centimeters" in msg and "200 x 200 x 200 cm" in msg and "(2 x 2 x 2 m here)" in msg, msg)
fr = [f for f, _ in steps]
check("import progress: from reading to meshing, fractions rising from 0 to below 1",
      steps and steps[0][1].startswith("Reading") and any(t.startswith("Meshing") for _, t in steps)
      and all(b >= a for a, b in zip(fr, fr[1:])) and 0.0 <= fr[0] and fr[-1] < 1.0, str(steps[:3]))
# a stopped import keeps what it made: two bodies, stopped while meshing the second
clear()
b1, b2 = add("BOX", width=2, depth=2, height=2), add("BOX", width=1, depth=1, height=1)
b2.location.x = 5.0
p2 = os.path.join(TMP, "two.3dm")
rx.export_3dm(ctx, p2, [b1, b2], unit="MM")
clear()
out = {}
gen = ri.import_steps(ctx, p2, out=out)
seen = 0
for f, t, *rest in gen:
    if t.startswith("Meshing"):
        seen += 1
        if seen == 2:
            break
gen.close()
check("a stopped import keeps the objects made before it stopped",
      len(out["objects"]) == 1 and out["report"]["bodies"] == 1 and store.is_nurbs(out["objects"][0]),
      str(out.get("report", {}).get("bodies")))
# the kernel's face of each triangle (sharp-edge normals use it)
clear()
s = add("CYLINDER", radius=0.5, height=1.2, caps=True, degree="0")
b = store.get_brep(s)
pb, _ = b.tessellate(chord_height_tolerance=0.01, curve_angle_tolerance_deg=10, surface_angle_tolerance_deg=15,
                     max_edge_length=0.0, allow_partial=True, return_failures=True)
ids = np.asarray(ext.poly_face_ids(pb, b))
nf = len(np.asarray(pb.to_numpy_arrays()["faces"])) // 4
runs = int((np.diff(ids) != 0).sum() + 1) if len(ids) else 0
check("poly_face_ids: one label per triangle, one run per face, every face labelled",
      len(ids) == nf and runs == b.face_count() and set(ids.tolist()) == set(range(b.face_count())),
      f"{len(ids)} {nf} runs {runs} faces {b.face_count()}")

# --- bodies built on demand (Exact Bodies: When Needed) ---------------------------------------------
# Rhino's sample files carry the meshes Rhino saved: their bodies come in unbuilt and are built when needed
from blender_nurbs import iojobs, measureinfo, pivot
from blender_nurbs.ops import STAND_IN, _pick_candidates

ex118 = os.path.join(ROOT, "third_party", "opennurbs", "example_files")
lazy_files = [p for p in (os.path.join(ex118, *s) for s in (("V5", "v5_ring.3dm"), ("V4", "v4_RhinoPhone.3dm"),
                                                             ("V4", "v4_Prarie settle.3dm")))
              if os.path.isfile(p)]
if not lazy_files:
    print("SKIP bodies built on demand: no Rhino example files in", ex118)
small_fp = os.path.join(ex118, "V5", "v5_extrusions.3dm")      # saved without Rhino's meshes
if os.path.isfile(small_fp):
    clear()
    _, rep_s = ri.import_into_scene(ctx, small_fp, exact_bodies='WHEN_NEEDED')
    check("v5_extrusions.3dm: a file saved without Rhino's meshes: its bodies are built at import (to be meshed)",
          rep_s["unbuilt"] == 0 and rep_s["bodies"] + rep_s["surfaces"] > 0
          and not any(store.is_unbuilt(o) for o in bpy.data.objects), str(rep_s["unbuilt"]))


def body_counts():
    """Sorted (faces, closed) of every NURBS object, its body built."""
    sm = load()
    out = []
    for o in bpy.data.objects:
        if store.is_nurbs(o):
            b = store.get_brep(o)
            out.append((b.face_count(), bool(sm.is_manifold_solid(b))))
    return sorted(out)


for fp in lazy_files:
    nm = os.path.basename(fp)
    clear()
    _, rep_e = ri.import_into_scene(ctx, fp, exact_bodies='AT_IMPORT')
    eager = body_counts()
    clear()
    t0 = time.perf_counter()
    _, rep_l = ri.import_into_scene(ctx, fp, exact_bodies='WHEN_NEEDED')
    t_lazy = time.perf_counter() - t0
    un = [o for o in bpy.data.objects if store.is_unbuilt(o)]
    check(f"{nm}: bodies come in unbuilt, as NURBS objects, with Rhino's mesh and edges",
          rep_l["unbuilt"] > 0 and len(un) == rep_l["unbuilt"] and all(store.is_nurbs(o) for o in un)
          and all(len(o.data.polygons) > 0 and store.draw_display(o).get("edges") for o in un),
          f"{rep_l['unbuilt']} unbuilt in {t_lazy:.2f} s")
    check(f"{nm}: the lazy report counts the bodies and faces the full import does",
          (rep_l["bodies"] + rep_l["surfaces"], rep_l["faces"]) == (rep_e["bodies"] + rep_e["surfaces"], rep_e["faces"]),
          f"{rep_l['bodies']}+{rep_l['surfaces']} / {rep_l['faces']} vs {rep_e['bodies']}+{rep_e['surfaces']} / {rep_e['faces']}")
    check(f"{nm}: the selection readout leaves unbuilt bodies out (measuring would build them)",
          not any(measureinfo.measurable(o) for o in un))
    sc = _pick_candidates(ctx, True, stand_ins=True)
    check(f"{nm}: a hover picker gets stand-ins and builds nothing",
          any(c[1] == STAND_IN for c in sc) and all(store.is_unbuilt(o) for o in un))
    built, failed = iojobs.run_sync(ri.build_steps(un))
    check(f"{nm}: Build Exact Body builds them all, as the full import does (faces, closed)",
          not failed and built == len(un) and not any(store.is_unbuilt(o) for o in bpy.data.objects)
          and body_counts() == eager, f"{failed[:2]}")

if lazy_files:
    # a tool on an unbuilt body builds it first (Flip Normal, through the history: on an open one, as it
    # refuses closed solids)
    o = None
    for fp in lazy_files:
        clear()
        ri.import_into_scene(ctx, fp, exact_bodies='WHEN_NEEDED')
        o = next((o for o in bpy.data.objects if store.is_unbuilt(o) and not store.unbuilt_info(o)["solid"]), None)
        if o is not None:
            break
    if o is None:
        print("SKIP a tool on an unbuilt body: no open Rhino body in the sample files")
    else:
        nm = os.path.basename(fp)
        for x in ctx.selected_objects:
            x.select_set(False)
        o.select_set(True)
        ctx.view_layer.objects.active = o
        try:
            r = bpy.ops.nproto.flip_normal()
        except RuntimeError as exc:
            r = str(exc)
        check(f"{nm}: a tool on an unbuilt body builds it and runs (Flip Normal)",
              r == {'FINISHED'} and not store.is_unbuilt(o) and store.PROP_BREP in o
              and not any(k in o for k in store.RHINO_PROPS), str(r))
    fp = lazy_files[0]
    nm = os.path.basename(fp)

    # Apply Scale before it is built: the body follows the mesh when it is built
    clear()
    ri.import_into_scene(ctx, fp, exact_bodies='WHEN_NEEDED')
    o = next(o for o in bpy.data.objects if store.is_unbuilt(o))
    o.matrix_world = Matrix.Diagonal((2.0, 3.0, 2.0, 1.0)) @ o.matrix_world
    ctx.view_layer.update()
    for x in ctx.selected_objects:
        x.select_set(False)
    o.select_set(True)
    ctx.view_layer.objects.active = o
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    pivot.check(o)
    V = np.array([v.co[:] for v in o.data.vertices])
    T = store._tessellate(store.get_brep(o), 0.0005, 5)[0]         # (the kernel's box holds the CVs: looser)
    lo, hi = T.min(axis=0), T.max(axis=0)
    size = float(np.ptp(V, axis=0).max())
    check(f"{nm}: Apply Scale before the build: the body built later lies where the mesh is",
          np.abs(lo - V.min(axis=0)).max() < 0.01 * size and np.abs(hi - V.max(axis=0)).max() < 0.01 * size,
          f"{lo} {hi} vs {V.min(axis=0)} {V.max(axis=0)}")

    # export of unbuilt bodies: Rhino's own, unchanged; the same bodies read back
    clear()
    ri.import_into_scene(ctx, fp, exact_bodies='WHEN_NEEDED')
    un = [o for o in bpy.data.objects if store.is_unbuilt(o)]
    ctx.view_layer.update()                       # (the view layer lists the new objects once it syncs)
    q = os.path.join(TMP, "lazy_" + nm)
    st = rx.export_3dm(ctx, q, rx.export_objects(ctx), unit="MM")
    src = ext.read_3dm(fp)
    back = ext.read_3dm(q)

    def topo(m):
        return sorted((len(o["geometry"]["faces"]), len(o["geometry"]["edges"]), bool(o["geometry"]["solid"]))
                      for o in m["objects"] if o["kind"] == "brep")

    mpu = src["settings"]["meters_per_unit"] or 0.001
    bb_src = np.array(src["bbox"], float) * mpu
    bb_back = np.array(back["bbox"], float) * 0.001
    check(f"{nm}: unbuilt bodies export unchanged (same faces, edges, solids, place) and nothing is built",
          not st["failed"] and not st["problems"] and topo(back) == topo(src)
          and np.abs(bb_back - bb_src).max() <= 1e-6 * max(1.0, np.abs(bb_src).max())
          and all(store.is_unbuilt(o) for o in un), f"{st['failed'][:1]} {bb_src} {bb_back}")

    # a copy (Duplicate) waits too, and builds on its own
    c = un[0].copy()
    c.data = un[0].data.copy()
    ctx.scene.collection.objects.link(c)
    check(f"{nm}: a copy of an unbuilt body is unbuilt too, and builds on its own",
          store.is_unbuilt(c) and store.get_brep(c) is not None and not store.is_unbuilt(c) and store.is_unbuilt(un[0]))

    # saved in a .blend, it stays unbuilt (Rhino's body inside the file)
    blend = os.path.join(TMP, "lazy.blend")
    keep = un[1] if len(un) > 1 else un[0]
    bpy.ops.wm.save_as_mainfile(filepath=blend, copy=True)
    with bpy.data.libraries.load(blend) as (src_lib, dst_lib):
        dst_lib.objects = [keep.name]
    got = dst_lib.objects[0]
    check(f"{nm}: saved in a .blend, an unbuilt body comes back unbuilt with Rhino's body",
          got is not None and store.is_unbuilt(got) and bytes(got[store.PROP_RHINO]) == bytes(keep[store.PROP_RHINO])
          and store.unbuilt_info(got) == store.unbuilt_info(keep))

# --- materials, textures, lights and named views -------------------------------------------------------
# tests/data/3dm_look: a scene made in Rhino 8 (look_*.3dm: the same file with its textures inside and by
# path), and where Rhino projects eight points in each named view (views_ndc.json)
from blender_nurbs import facetex, pivot, rhino_materials as rmat
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
LOOK = os.path.join(ROOT, "tests", "data", "3dm_look")


def clear_look():
    clear()
    for c in (bpy.data.materials, bpy.data.images, bpy.data.lights, bpy.data.cameras, bpy.data.meshes):
        bpy.data.batch_remove(list(c))


def obj_named(name):
    return next((o for o in bpy.data.objects if o.name.split(".")[0] == name), None)


def links_into(mat, socket):
    b = rmat.principled(mat)
    return [l.from_node.type for l in b.inputs[socket].links] if b else []


def poly_materials(o):
    mi = np.zeros(len(o.data.polygons), np.int32)
    o.data.polygons.foreach_get("material_index", mi)
    return {o.data.materials[i].name.split(".")[0] for i in set(mi.tolist())}


def corner_uvs(o):
    me = o.data
    uv = np.zeros(len(me.loops) * 2, np.float32)
    me.uv_layers["UVMap"].data.foreach_get("uv", uv)
    return uv.reshape(-1, 2)


def mapped_uvs(o):
    """What Rhino's mapping gives the object's corners now (in the .3dm's coordinates, through the kernel)."""
    import base64
    m = json.loads(o[facetex.PROP])["rhino"]["mapping"]
    me = o.data
    lv = np.zeros(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", lv)
    co = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    N = np.zeros(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", N)
    M = np.array(o.matrix_world, float)
    W = co.reshape(-1, 3)[lv] @ M[:3, :3].T + M[:3, 3]
    f = 0.001 / (ctx.scene.unit_settings.scale_length or 1.0)
    NW = N.reshape(-1, 3).astype(float) @ np.linalg.inv(M[:3, :3])
    NW /= np.linalg.norm(NW, axis=1)[:, None]
    return np.asarray(ext.texture_coords(base64.b64decode(m["bytes"]), m["xform"], W / f, NW))


if not os.path.isfile(os.path.join(LOOK, "look_embedded.3dm")):
    print("SKIP materials, lights and named views: no", LOOK)
else:
    clear_look()
    objs, rep = ri.import_into_scene(ctx, os.path.join(LOOK, "look_embedded.3dm"), exact_bodies='WHEN_NEEDED')
    names = sorted({m.name.split(".")[0] for m in bpy.data.materials})
    check("look: one material per Rhino material (copies of one become one)",
          names == ["Base Grey", "Blue Metal", "Checker", "Glass", "Green", "Red Paint"] and len(bpy.data.materials) == 6,
          str(names))
    chk = bpy.data.materials.get("Checker")
    check("look: colour texture and bump map in the material", chk is not None
          and links_into(chk, "Base Color") == ['TEX_IMAGE'] and links_into(chk, "Normal") == ['BUMP'])
    check("look: textures inside the .3dm packed into the .blend",
          rep.get("textures_where", {}).get("inside") == 2 and all(i.packed_file for i in bpy.data.images),
          str(rep.get("textures_where")))
    pb = {m.name.split(".")[0]: rmat.principled(m).inputs for m in bpy.data.materials}
    check("look: glass lets light through, metal is metal, varnish is a coat",
          abs(pb["Glass"]["Transmission Weight"].default_value - 0.9) < 1e-6
          and abs(pb["Glass"]["IOR"].default_value - 1.5) < 1e-6
          and abs(pb["Blue Metal"]["Metallic"].default_value - 0.8) < 1e-6
          and abs(pb["Red Paint"]["Coat Weight"].default_value - 0.3) < 1e-6)
    ext_obj = obj_named("Extrusion")
    check("look: a layer's material on its objects", ext_obj is not None and ext_obj.active_material is not None
          and ext_obj.active_material.name.startswith("Blue Metal"))
    check("look: Rhino's texture coordinates on textured bodies and meshes",
          all(obj_named(n) is not None and "UVMap" in obj_named(n).data.uv_layers
              for n in ("Box", "Sphere", "Cylinder", "Mesh")))
    faces_obj = obj_named("Faces")
    check("look: per-face materials", faces_obj is not None
          and poly_materials(faces_obj) == {"Base Grey", "Red Paint", "Green"}, str(poly_materials(faces_obj)))
    kinds = sorted(o.data.type for o in bpy.data.objects if o.type == 'LIGHT')
    check("look: lights", kinds == ['AREA', 'POINT', 'SPOT', 'SUN'], str(kinds))
    msg = ri.report_message(rep)[1]
    check("look: the report names materials, lights and cameras",
          "6 materials" in msg and "4 lights" in msg and "3 cameras" in msg, msg)

    # named views: where Rhino shows each point is where the camera shows it, in a wide and a tall scene frame.
    # Rhino shows a view in a frame of another shape with the angle of its shorter side on the frame's shorter
    # side (ON_Viewport::SetFrustumAspect): a, b = the view's width and height, fw, fh = the frame's, in units
    # of that side
    VN = json.load(open(os.path.join(LOOK, "views_ndc.json")))
    for res in ((1920, 1080), (900, 1600)):
        clear_look()
        ctx.scene.render.resolution_x, ctx.scene.render.resolution_y = res
        ri.import_into_scene(ctx, os.path.join(LOOK, "look_embedded.3dm"), exact_bodies='WHEN_NEEDED')
        asp = res[0] / res[1]
        worst = 0.0
        for name, v in VN["views"].items():
            cam = obj_named(name)
            ra = v["aspect"]
            a, b = max(ra, 1.0), max(1.0 / ra, 1.0)
            fw, fh = max(asp, 1.0), max(1.0 / asp, 1.0)
            for p, (nx, ny) in zip(VN["points"], v["ndc"]):
                q = world_to_camera_view(ctx.scene, cam, Vector(p) * 0.001)
                bx, by = 0.5 + (nx - 0.5) * a / fw, 0.5 + (ny - 0.5) * b / fh
                worst = max(worst, abs(q.x - bx), abs(q.y - by))
        check(f"look: named views as cameras, {res[0]} x {res[1]} frame (worst {worst:.1e})", worst < 1e-5)
    ctx.scene.render.resolution_x, ctx.scene.render.resolution_y = 1920, 1080

    # bodies built later keep Rhino's look: the sphere's planar mapping, also after Set Origin; per-face
    # materials; the box's faces in their parts of the texture square
    sph = obj_named("Sphere")
    sph.select_set(True)
    ctx.view_layer.objects.active = sph
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY')
    pivot.check(sph)
    store.ensure_built(sph)
    facetex.rewrite(sph)
    check("look: a built body keeps its planar mapping after Set Origin",
          np.abs(corner_uvs(sph) - mapped_uvs(sph)).max() < 1e-5)
    faces_obj = obj_named("Faces")
    store.ensure_built(faces_obj)
    facetex.rewrite(faces_obj)
    check("look: per-face materials on the built body", poly_materials(faces_obj) == {"Base Grey", "Red Paint", "Green"})
    box = obj_named("Box")
    store.ensure_built(box)
    facetex.rewrite(box)
    uv = corner_uvs(box)
    check("look: a built body's faces in Rhino's texture square", uv.min() > -1e-6 and uv.max() < 1 + 1e-6
          and np.ptp(uv, axis=0).min() > 0.5, f"{uv.min(axis=0)} {uv.max(axis=0)}")

    # back to Rhino: materials (physically based), textures inside, per-face materials, mapping, lights,
    # named views
    clear_look()
    ri.import_into_scene(ctx, os.path.join(LOOK, "look_embedded.3dm"), exact_bodies='WHEN_NEEDED')
    ctx.view_layer.update()
    for mode in ('WHEN_NEEDED', 'BUILT'):
        if mode == 'BUILT':
            for o in bpy.data.objects:
                if store.is_unbuilt(o):
                    store.ensure_built(o)
        q = os.path.join(TMP, f"look_rt_{mode}.3dm")
        st = rx.export_3dm(ctx, q, rx.export_objects(ctx), unit="MM", meshes=True)
        m = ext.read_3dm(q, lazy_breps=True)
        mats = {x["index"]: x for x in m["materials"]}
        chk_d = next(x for x in m["materials"] if x["name"] == "Checker")
        check(f"round trip ({mode}): materials physically based, textures inside the file",
              "pbr" in chk_d and sorted(t["type"] for t in chk_d["textures"]) == [1, 2] and len(m["files"]) == 2,
              f"{sorted(t['type'] for t in chk_d['textures'])} {list(m['files'])}")
        fo = next(o for o in m["objects"] if o["name"].startswith("Faces"))
        fm = sorted({mats[i]["name"] for i in fo.get("face_materials") or [] if i >= 0})
        check(f"round trip ({mode}): per-face materials", fm == ["Green", "Red Paint"], str(fm))
        so = next(o for o in m["objects"] if o["name"].startswith("Sphere"))
        check(f"round trip ({mode}): the planar mapping", (so.get("mapping") or {}).get("type") == 2)
        check(f"round trip ({mode}): lights with Rhino's intensities",
              sorted(round(L["intensity"], 6) for L in m["lights"]) == [0.5, 0.8, 1.0, 1.5])
        check(f"round trip ({mode}): named views", sorted(v["name"] for v in m["views"])
              == ["Front Parallel", "Persp 50", "Two Point"])
        pv = next(v for v in m["views"] if v["name"] == "Persp 50")
        check(f"round trip ({mode}): a named view keeps its lens", abs(pv["lens"] - 50.0) < 1e-3, str(pv["lens"]))
        mo = next(o for o in m["objects"] if o["kind"] == "mesh")
        check(f"round trip ({mode}): a mesh keeps its texture coordinates", len(mo["geometry"]["uvs"]) > 0)
    clear_look()
    objs, rep = ri.import_into_scene(ctx, q, exact_bodies='WHEN_NEEDED')
    check("round trip: read back, per-face materials and packed textures again",
          poly_materials(obj_named("Faces")) == {"Base Grey", "Red Paint", "Green"}
          and rep.get("textures_where", {}).get("inside") == 2)

    # Materials off: colours only; textures by path; a texture whose folder moved
    clear_look()
    ri.import_into_scene(ctx, os.path.join(LOOK, "look_embedded.3dm"), materials=False, lights=False, cameras=False)
    check("look off: colours only, no textures, lights or cameras",
          not bpy.data.images and not any(o.type in ('LIGHT', 'CAMERA') for o in bpy.data.objects)
          and all(rmat.principled(m) is None or not rmat.principled(m).inputs["Base Color"].links
                  for m in bpy.data.materials))
    clear_look()
    objs, rep = ri.import_into_scene(ctx, os.path.join(LOOK, "look_linked.3dm"))
    check("textures by path: loaded from disk", rep.get("textures_where", {}).get("disk") == 2
          and not any(i.packed_file for i in bpy.data.images), str(rep.get("textures_where")))
    proj = os.path.join(TMP, "proj")
    os.makedirs(os.path.join(proj, "textures"), exist_ok=True)
    os.makedirs(os.path.join(proj, "rhino"), exist_ok=True)
    import shutil
    shutil.copy(os.path.join(LOOK, "look_color.png"), os.path.join(proj, "textures", "look_color.png"))
    finder = rmat.TextureFinder(os.path.join(proj, "rhino", "model.3dm"), {})
    hit = finder.locate(r"J:\Studio Dropbox\SERVER\proj\textures\look_color.png")
    check("textures: found by the end of their path under a folder above the .3dm (a moved drive)",
          hit is not None and hit[0] == "moved" and os.path.samefile(hit[1], os.path.join(proj, "textures",
                                                                                         "look_color.png")))
    clear_look()


# --- Rhino's own files (optional) ------------------------------------------------------------
ex = os.path.join(ROOT, "third_party", "opennurbs", "example_files")
# the twelve the workflow fetches (.github/workflows/kernel.yml), so a full checkout tests the same files
CI_FILES = ["V4/v4_Gear.3dm", "V4/v4_SolidHandle.3dm", "V4/v4_MechPartA.3dm", "V4/v4_DinerMug.3dm",
            "V5/v5_extrusions.3dm", "V5/v5_teapot.3dm", "V5/v5_ring.3dm", "V5/v5_teacup.3dm",
            "V7/v7_rhino_logo_nurbs.3dm", "V7/v7_my_brep.3dm", "V7/v7_rhino_logo_subd.3dm", "V7/v7_my_curves.3dm"]
files = sorted(p for p in (os.path.join(ex, *f.split("/")) for f in CI_FILES) if os.path.isfile(p))
if not files:
    files = sorted(glob.glob(os.path.join(ex, "V[4-8]", "*.3dm")))[:12]
if not files:
    print("SKIP Rhino example files: none in", ex)
for fp in files:
    clear()
    try:
        objs, rep = ri.import_into_scene(ctx, fp)
    except Exception as exc:
        check(f"{os.path.basename(fp)}: imports", False, str(exc))
        continue
    check(f"{os.path.basename(fp)}: every face built", rep["failed"] == 0, str(rep["reasons"]))
    if rep["subd"]:
        cages = [o for o in bpy.data.objects if any(m.type == 'SUBSURF' for m in o.modifiers)]
        check(f"{os.path.basename(fp)}: SubD as cages with a Subdivision modifier", len(cages) == rep["subd"])
    nurbs = [o for o in bpy.data.objects if store.is_nurbs(o)]
    if nurbs:
        q = os.path.join(TMP, "re_" + os.path.basename(fp))
        st = rx.export_3dm(ctx, q, nurbs, unit="MM")
        check(f"{os.path.basename(fp)}: re-exports valid", not st["failed"] and not st["problems"],
              f"{st['failed'][:1]} {[x['log'][:100] for x in st['problems'][:1]]}")

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
