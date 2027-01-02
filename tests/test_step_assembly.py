"""STEP export structure: names, colours, collections / parents as assemblies,
parts in their own frames, repeated bodies as one part, up axis -- and every
object read back exactly once:
    python3 tools/run_headless.py tests/test_step_assembly.py
Set STEP_ASSEMBLY_OUT=<folder> to keep the files (e.g. to open them in FreeCAD)."""
import math, os, re, sys, tempfile
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import facetex, geom, primitives, step_export as se, step_import as si, store

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
ctx.scene.unit_settings.scale_length = 1.0
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
for c in list(bpy.data.collections):
    bpy.data.collections.remove(c)


def new_col(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or ctx.scene.collection).children.link(c)
    return c


def move_to(o, col):
    for c in list(o.users_collection):
        c.objects.unlink(o)
    col.objects.link(o)


def material(name, rgb):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1.0)
    return m


frame = new_col("Frame")
legs = new_col("Legs", frame)
new_col("Empty Collection")                      # nothing exported in it: no sub-assembly
other = new_col("Unrelated")

bpy.ops.nproto.add_primitive(kind="BOX")
box = ctx.active_object
box.name = "Plate"
box.location, box.rotation_euler = (1.0, 2.0, 0.5), (0.3, -0.2, 0.9)
move_to(box, frame)
red, green = material("Red", (0.8, 0.05, 0.05)), material("Green", (0.05, 0.6, 0.05))
box.data.materials.append(red)
box.data.materials.append(green)
facetex.put(box, {"faces": [[1, facetex.anchor_of(store.get_brep(box), 0)]]})
facetex.rewrite(box, ctx)

bpy.ops.nproto.add_primitive(kind='CYLINDER', radius=0.1, height=0.8, caps=True)
leg = ctx.active_object
leg.name = "Leg"
leg.color = (0.1, 0.2, 0.9, 1.0)
move_to(leg, legs)
legs_objs = [leg]
for k, (x, y) in enumerate([(0.5, 0.5), (-0.5, 0.5), (0.5, -0.5)]):
    o = leg if k == 0 else leg.copy()
    if k:
        o.data = leg.data.copy()
        legs.objects.link(o)
        legs_objs.append(o)
    o.location, o.rotation_euler = (x, y, -0.4), (0.0, 0.0, 0.4 * k)

bpy.ops.nproto.add_primitive(kind='CYLINDER', radius=0.2, height=0.3, caps=True)
squash = ctx.active_object
squash.name = "Squashed"
squash.location, squash.scale = (-2.0, 0.0, 0.0), (1.0, 2.0, 0.5)
move_to(squash, ctx.scene.collection)

cu = bpy.data.curves.new("Sketch", 'CURVE')
cu.dimensions = '3D'
primitives._add_spline(cu, primitives.exact_circle_spec(0.3))
sketch = bpy.data.objects.new("Sketch", cu)
sketch.location = (0.0, -2.0, 0.1)
frame.objects.link(sketch)

bpy.ops.nproto.add_primitive(kind="BOX")
lone = ctx.active_object
lone.name = "Not Exported"
move_to(lone, other)
ctx.view_layer.update()

objs = [box, *legs_objs, squash, sketch]
bodies = [box, *legs_objs, squash]
outdir = os.environ.get("STEP_ASSEMBLY_OUT") or tempfile.mkdtemp()
os.makedirs(outdir, exist_ok=True)


def world_vertices(brep, M):
    """Sorted vertex positions of a brep moved by M (metres)."""
    b = store.moved_copy(brep, np.asarray(M, float)) if np.abs(np.asarray(M) - np.eye(4)).max() > 0 else brep
    P = np.array([si_v(v) for v in b.vertices()], float)
    return P[np.lexsort(P.T[::-1].round(6))]


def si_v(v):
    q = v.point()
    return (q.x, q.y, q.z) if hasattr(q, "x") else tuple(q)


def source_vertices(o, C=np.eye(4)):
    return world_vertices(store.get_brep(o), C @ np.array(geom.world_matrix(o), float))


def entities(text, kind):
    return re.findall(rf"^#\d+=\(?{kind}\((.*)\);$", text, re.M)


def export(name, objects, **kw):
    path = os.path.join(outdir, name)
    stats = se.export_step(path, objects, unit="MM", **kw)
    with open(path, encoding="utf-8") as fh:
        return path, stats, fh.read()


def read_back(path):
    res, rep = si.read_step(path, 1.0, True)
    return res, rep


def match_bodies(res, objects, C=np.eye(4)):
    """Each source body found once among the read ones, at its place."""
    left = list(range(len(res)))
    worst = 0.0
    for o in objects:
        V = source_vertices(o, C)
        best = None
        for i in left:
            _, brep, M, _ = res[i]
            W = world_vertices(brep, M)
            if W.shape == V.shape:
                d = float(np.abs(W - V).max())
                if best is None or d < best[0]:
                    best = (d, i)
        if best is None:
            return False, f"{o.name}: no match"
        worst = max(worst, best[0])
        left.remove(best[1])
    return not left and worst < 1e-6, f"worst {worst:.2e}, left over {len(left)}"


# ---- Collections (default) ---------------------------------------------------
path, stats, text = export("collections.step", objs)
res, rep = read_back(path)
check("collections: every body read back exactly once", len(res) == len(bodies), f"{len(res)} for {len(bodies)}")
good, msg = match_bodies(res, bodies)
check("collections: every body where it was", good, msg)
check("collections: free curve read back once", len(rep["wires"]) == 1 and rep["curves"] == 1,
      f"{len(rep['wires'])} wires")
names = sorted(n for n, *_ in res)
check("collections: parts named after objects", names == sorted(["Plate", "Squashed"] + ["Leg"] * 3), names)
check("collections: no flat links beside the tree", not entities(text, "SHAPE_REPRESENTATION_RELATIONSHIP"))
check("collections: three legs share one solid", len(entities(text, "MANIFOLD_SOLID_BREP")) == 3,
      f"{len(entities(text, 'MANIFOLD_SOLID_BREP'))} solids; instances {stats['instances']}")
check("collections: stats", stats["parts"] == 4 and stats["instances"] == 2 and stats["assemblies"] == 3, stats)
prods = [re.match(r"'((?:[^']|'')*)'", a).group(1) for a in entities(text, "PRODUCT")]
check("collections: products of root, Frame, Legs, parts", sorted(prods) ==
      sorted(["collections", "Frame", "Legs", "Plate", "Leg", "Squashed", "Sketch"]), prods)
nauos = [re.findall(r"'((?:[^']|'')*)'", a)[1] for a in entities(text, "NEXT_ASSEMBLY_USAGE_OCCURRENCE")]
check("collections: one occurrence per object and collection",
      sorted(nauos) == sorted(["Frame", "Legs", "Plate", "Leg", "Leg.001", "Leg.002", "Squashed", "Sketch"]), nauos)
# the parts are in their objects' frames: the placement read back is the object's rigid frame
for n, brep, M, _ in res:
    if n == "Plate":
        F, _ = se.rigid_frame(np.array(geom.world_matrix(box), float))
        check("collections: Plate placed by its own frame (origin and axes kept)",
              np.abs(np.asarray(M) - F).max() < 1e-9, f"{np.abs(np.asarray(M) - F).max():.2e}")
    if n == "Squashed":
        check("collections: scale stays in the geometry, placement rigid",
              abs(abs(np.linalg.det(np.asarray(M)[:3, :3])) - 1.0) < 1e-9)

# colours (sRGB)
cols = sorted(tuple(float(x) for x in a.split(",")[1:]) for a in entities(text, "COLOUR_RGB"))
want = sorted(tuple(se._srgb(c) for c in rgb) for rgb in ((0.8, 0.05, 0.05), (0.05, 0.6, 0.05), (0.1, 0.2, 0.9)))
check("colours: material, face material and object colour written in sRGB",
      len(cols) == 3 and np.abs(np.array(cols) - np.array(want)).max() < 1e-3, f"{cols} vs {want}")
styled = entities(text, "STYLED_ITEM")
check("colours: Plate body + one face, legs once, no colour on the rest", len(styled) == 3, f"{len(styled)}")
check("colours: styles beside the shape, not in it",
      len(entities(text, "MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION")) == 2)
face_styled = [a for a in styled if re.search(r"(#\d+)\)?$", a)]
ids = dict(re.findall(r"^(#\d+)=([A-Z_]+)\(", text, re.M))
targets = sorted(ids.get(re.findall(r"#\d+", a)[-1]) for a in styled)
check("colours: styled items are the solid, a face and the legs' solid",
      targets == ["ADVANCED_FACE", "MANIFOLD_SOLID_BREP", "MANIFOLD_SOLID_BREP"], targets)

# ---- Object colour mode / none ---------------------------------------------------
_, _, t2 = export("objcol.step", objs, colours="OBJECT")
check("object colours: every part styled", len(entities(t2, "STYLED_ITEM")) == 4, len(entities(t2, "STYLED_ITEM")))
_, _, t3 = export("nocol.step", objs, colours="NONE")
check("no colours: none written", not entities(t3, "STYLED_ITEM") and not entities(t3, "COLOUR_RGB"))

# ---- Flat ---------------------------------------------------------------------
path, stats, text = export("flat.step", objs, structure="FLAT")
res, rep = read_back(path)
good, msg = match_bodies(res, bodies)
check("flat: every body once, in place", len(res) == len(bodies) and good, msg)
check("flat: one assembly", stats["assemblies"] == 1 and len(entities(text, "NEXT_ASSEMBLY_USAGE_OCCURRENCE")) == 6)

# ---- Parents: an empty holding the plate, the plate holding a leg ------------------
emp = bpy.data.objects.new("Table", None)
ctx.scene.collection.objects.link(emp)
emp.location, emp.rotation_euler = (0.5, 0.0, 1.0), (0.0, 0.0, 0.5)
ctx.view_layer.update()
for child, par in ((box, emp), (legs_objs[0], box)):
    mw = child.matrix_world.copy()
    child.parent = par
    child.matrix_parent_inverse = par.matrix_world.inverted()
ctx.view_layer.update()
path, stats, text = export("parents.step", objs, structure="PARENTS")
res, rep = read_back(path)
good, msg = match_bodies(res, bodies)
check("parents: every body once, in place", len(res) == len(bodies) and good, msg)
prods = [re.match(r"'((?:[^']|'')*)'", a).group(1) for a in entities(text, "PRODUCT")]
check("parents: Table and Plate are sub-assemblies", prods.count("Table") == 1 and prods.count("Plate") == 2, prods)

# ---- Y up -----------------------------------------------------------------------
path, stats, text = export("yup.step", objs, up="Y")
res, rep = read_back(path)
C = se.UP_AXES["Y"]
good, msg = match_bodies(res, bodies, C)
check("Y up: every body once, turned so Blender's Z is Y", len(res) == len(bodies) and good, msg)
check("Y up: Z maps to Y", np.allclose(C[:3, :3] @ (0, 0, 1), (0, 1, 0)) and np.allclose(C[:3, :3] @ (0, -1, 0), (0, 0, 1)))

# ---- one object: a plain part ------------------------------------------------------
for up in ("Z", "Y"):
    path, stats, text = export(f"single_{up}.step", [squash], up=up)
    res, rep = read_back(path)
    good, msg = match_bodies(res, [squash], se.UP_AXES[up])
    check(f"single ({up} up): a plain part in place", len(res) == 1 and good and res[0][0] == "Squashed"
          and not entities(text, "NEXT_ASSEMBLY_USAGE_OCCURRENCE") and len(entities(text, "PRODUCT")) == 1, msg)

# ---- part names stay unique when repeated bodies share a base name --------------------
objs_by = {o.name: o for o in legs_objs}
objs_by["Leg"].scale = (1.0, 1.0, 1.5)          # Leg alone; Leg.001 and Leg.002 one part ("Leg" too)
ctx.view_layer.update()
_, _, t4 = export("names.step", [box, *legs_objs])
prods = [re.match(r"'((?:[^']|'')*)'", a).group(1) for a in entities(t4, "PRODUCT")]
parts_n = [n for n in prods if n.startswith("Leg") and n != "Legs"]
check("part names unique", len(parts_n) == 2 and len(set(parts_n)) == 2, parts_n)
objs_by["Leg"].scale = (1.0, 1.0, 1.0)
ctx.view_layer.update()

# ---- collection instances ------------------------------------------------------------
from mathutils import Matrix
chair = new_col("Chair")
back = new_col("Back", chair)
chair.instance_offset = (0.0, 0.0, 0.2)
bpy.ops.nproto.add_primitive(kind="BOX")
seat = ctx.active_object; seat.name = "Seat"; seat.location = (0.0, 0.0, 0.5); seat.scale = (1.0, 1.0, 0.1)
move_to(seat, chair)
bpy.ops.nproto.add_primitive(kind='CYLINDER', radius=0.05, height=0.5, caps=True)
post = ctx.active_object; post.name = "Post"; post.location = (0.3, 0.2, 0.0)
move_to(post, chair)
bpy.ops.nproto.add_primitive(kind="BOX")
backrest = ctx.active_object; backrest.name = "Backrest"; backrest.location = (0.0, -0.9, 1.0)
backrest.rotation_euler = (0.2, 0.0, 0.0)
move_to(backrest, back)
pair = new_col("Pair")
inner = bpy.data.objects.new("Inner Chair", None)
inner.instance_type, inner.instance_collection = 'COLLECTION', chair
inner.location, inner.rotation_euler = (0.0, 3.0, 0.0), (0.0, 0.0, 1.2)
pair.objects.link(inner)
for name in ("Chair", "Pair"):
    ctx.view_layer.layer_collection.children[name].exclude = True     # sources hidden, as usual


def instancer(name, coll, loc, rot=(0, 0, 0), scale=(1, 1, 1)):
    e = bpy.data.objects.new(name, None)
    e.instance_type, e.instance_collection = 'COLLECTION', coll
    e.location, e.rotation_euler, e.scale = loc, rot, scale
    ctx.scene.collection.objects.link(e)
    return e


e1 = instancer("Chair A", chair, (5.0, 0.0, 0.0), (0.0, 0.0, 0.7))
e2 = instancer("Chair Big", chair, (-5.0, 0.0, 0.0), scale=(2.0, 2.0, 2.0))
e3 = instancer("Pair 1", pair, (0.0, 6.0, 1.0), (0.3, 0.0, 0.0))
ctx.view_layer.update()


def T(v):
    M = np.eye(4); M[:3, 3] = v
    return M


def wm(o):
    return np.array(geom.world_matrix(o), float)


off = T(-np.array(chair.instance_offset))
pair_off = T(-np.array(pair.instance_offset))
expect = []                              # (object, world matrix Blender draws it at)
for e in (e1, e2):
    for o in (seat, post, backrest):
        expect.append((o, wm(e) @ off @ wm(o)))
for o in (seat, post, backrest):
    expect.append((o, wm(e3) @ pair_off @ wm(inner) @ off @ wm(o)))

path, stats, text = export("instances.step", [e1, e2, e3])
res, rep = read_back(path)
left, worst = list(range(len(res))), 0.0
for o, M in expect:
    V = world_vertices(store.get_brep(o), M)
    best = None
    for i in left:
        W = world_vertices(res[i][1], res[i][2])
        if W.shape == V.shape:
            d = float(np.abs(W - V).max())
            if best is None or d < best[0]:
                best = (d, i)
    if best is None:
        worst = 1.0
        break
    worst = max(worst, best[0])
    left.remove(best[1])
check("instances: every instanced body once, where Blender draws it", len(res) == 9 and not left and worst < 1e-6,
      f"{len(res)} bodies, worst {worst:.2e}, left {len(left)}")
prods = [re.match(r"'((?:[^']|'')*)'", a).group(1) for a in entities(text, "PRODUCT")]
check("instances: Chair written once per scale (plain and doubled), names unique, Pair once",
      sorted(n for n in prods if n.startswith("Chair") and " " not in n) == ["Chair", "Chair.001"]
      and prods.count("Back") == 1 and prods.count("Back.001") == 1 and prods.count("Pair") == 1, prods)
check("instances: three bodies per chair version", len(entities(text, "MANIFOLD_SOLID_BREP")) == 6,
      len(entities(text, "MANIFOLD_SOLID_BREP")))
nauos = [re.findall(r"'((?:[^']|'')*)'", a)[1] for a in entities(text, "NEXT_ASSEMBLY_USAGE_OCCURRENCE")]
check("instances: occurrences named after the empties",
      {"Chair A", "Chair Big", "Pair 1", "Inner Chair"} <= set(nauos), nauos)
check("instances: stats", stats["collection_instances"] == 3, stats["collection_instances"])
for o in ctx.view_layer.objects:
    o.select_set(o == e1)
r = bpy.ops.nproto.export_step(filepath=os.path.join(outdir, "op_instance.step"), use_selection=True)
res, rep = read_back(os.path.join(outdir, "op_instance.step"))
check("instances: operator exports a selected instance empty", r == {'FINISHED'} and len(res) == 3, len(res))

# ---- the operator -------------------------------------------------------------------
for o in ctx.view_layer.objects:
    o.select_set(o in objs)
r = bpy.ops.nproto.export_step(filepath=os.path.join(outdir, "op.step"), use_selection=True,
                               structure="COLLECTIONS", up_axis="Y", colors="MATERIAL")
check("operator runs", r == {'FINISHED'}, r)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
