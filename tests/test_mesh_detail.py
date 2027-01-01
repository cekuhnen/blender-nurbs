"""Mesh Detail of an object, the levels by size on screen, and the full mesh for a save, without a window:
    python3 tools/run_headless.py tests/test_mesh_detail.py"""
import os, sys, tempfile
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import importmesh, meshdetail as md, store

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
s = ctx.scene.nproto_settings


def add(**kw):
    bpy.ops.nproto.add_primitive(**kw)
    return ctx.active_object


def select(*objs):
    for o in ctx.view_layer.objects:
        o.select_set(o in objs)
    ctx.view_layer.objects.active = objs[0]


tris = lambda o: len(o.data.polygons)
a = add(kind='CYLINDER', radius=0.5, height=1.0, caps=True)
b = add(kind='TORUS')
check("a new body: the scene's tolerances, noted on its mesh", md.same(store.made_with(a), store.scene_settings()),
      store.made_with(a))

# -- the object's own detail
auto, other = tris(a), tris(b)
rev = a[store.PROP_REV]
n = {}
select(a)
for d in ("COARSE", "MEDIUM", "FINE"):
    r = bpy.ops.nproto.mesh_detail(detail=d)
    n[d] = tris(a)
check("Coarse < Medium < Fine; Medium is the default", n["COARSE"] < n["MEDIUM"] < n["FINE"] and n["MEDIUM"] == auto, n)
check("the others keep theirs", tris(b) == other)
s.display_quality = 'FAST'
check("the scene's quality leaves a body with its own alone", tris(a) == n["FINE"] and tris(b) < other, (tris(a), tris(b)))
s.display_quality = 'MEDIUM'
bpy.ops.nproto.mesh_detail(detail='CUSTOM')
check("Custom starts from what the body had", tris(a) == n["FINE"], tuple(a.nproto_mesh.settings()))
a.nproto_mesh.angle_tolerance = 30.0
a.nproto_mesh.edge_angle_tolerance = 30.0
check("a custom value meshes again", tris(a) < n["FINE"], tris(a))
select(a, b)
bpy.ops.nproto.mesh_detail(detail='CUSTOM')
a.nproto_mesh.chord_tolerance = 0.01
check("... on all selected Custom bodies", abs(b.nproto_mesh.chord_tolerance - 0.01) < 1e-6
      and abs(store.made_with(b)[0] - 0.01) < 1e-6)
check("the edge lines' pull follows the chord height", abs(store.chord_scale(a) - 20.0) < 1e-3, store.chord_scale(a))
bpy.ops.nproto.mesh_detail(detail='AUTO')
check("back to Auto", tris(a) == auto and tris(b) == other and store.chord_scale(a) == 1.0)
check("the exact shape was never touched", rev == a[store.PROP_REV])

# -- levels
full = store.scene_settings()
L = [md.level_settings(k, full) for k in range(4)]
check("each level is finer than the one before", all(md.coarser(x, y) and not md.coarser(y, x) for x, y in zip(L, L[1:])), L)
check("no level loosens the chord height", all(x[0] <= full[0] for x in L))
bolt = (full[0], 10.0, 10.0, 0.5)
check("a small part of a large model gets its own size's tolerances from near", md.same(md.level_settings(md.OWN, bolt), full))
check("no edge limit stays none", md.level_settings(md.FAR, (*full[:3], 0.0))[3] == 0.0
      and md.coarser((*full[:3], 0.0), full))
p = md.pick_level
check("the level by pixels", [p(x) for x in (0, 249, 250, 699, 700, 1599, 1600)] == [0, 0, 1, 1, 2, 2, 3])
check("... with slack on the way down only", (p(690, 2), p(480, 2), p(690, 0), p(100, 3), p(1200, 3)) == (2, 1, 1, 0, 3))
counts = []
for x in L:
    store.write_at(a, store.get_brep(a), x)
    counts.append(tris(a))
check("triangles by level", counts == sorted(counts) and counts[0] < counts[2] / 3, counts)

# -- size in a view
import mathutils
V = mathutils.Matrix.Translation((0, 0, -10.0))
P = np.array([[2.0, 0, 0, 0], [0, 2.0, 0, 0], [0, 0, -1.0, -0.2], [0, 0, -1.0, 0]])
box = lambda *c: (np.array(c, float) - 0.5, np.array(c, float) + 0.5)
bx = [box(0, 0, 0), box(0, 0, -50), box(100, 0, 0), box(0, 0, 20), box(0, 0, 10)]
px = md.spans(np.array([x[0] for x in bx]), np.array([x[1] for x in bx]), P, V, 1000)
check("pixels: by distance; none beside or behind the view; very many around the eye",
      abs(px[0] - 3 ** 0.5 * 1000 / 9.5) < 1e-6 and 0 < px[1] < px[0] / 5 and px[2] == 0 and px[3] == 0 and px[4] > 1e5, px)
O = np.diag([0.5, 0.5, -0.01, 1.0])
px = md.spans(np.array([x[0] for x in bx]), np.array([x[1] for x in bx]), O, V, 1000)
check("... orthographic: the same at any depth", abs(px[0] - 3 ** 0.5 * 250) < 1e-6 and px[1] == px[0] and px[2] == 0, px)

# -- the full mesh before a save, from workers and from here
for o in (a, b):
    store.write_at(o, store.get_brep(o), L[0])
far = tris(a), tris(b)
store._exact_cost[a.session_uid] = (3, 5.0)                 # (known to take long: made by a worker)
path = os.path.join(tempfile.mkdtemp(), "x.blend")
bpy.ops.wm.save_as_mainfile(filepath=path)
check("a save writes the full meshes", (tris(a), tris(b)) == (auto, other) and far[0] < auto, (far, tris(a), tris(b)))
check("... one of them by a worker", md._run["n"] == 1, md._run["n"])
co = lambda o: np.array([v.co for v in o.data.vertices])
nr = lambda o: np.array([c.vector for c in o.data.corner_normals])
w = co(a), nr(a)
store.swap_mesh(a, store.kernel_mesh(store.brep_from_text(a[store.PROP_BREP]), full), full)
check("... the same mesh as made here", np.array_equal(w[0], co(a)) and np.abs(w[1] - nr(a)).max() < 1e-6)
store.write_at(a, store.get_brep(a), L[0])
md._cache.clear()
store._exact_cost[a.session_uid] = (3, 5.0)
send, md._send = md._send, lambda slot, key, text, st: send(slot, key, text, "none")
md.make_full([a])
md._send = send
check("a worker that can't: made here", tris(a) == auto, tris(a))

# -- a piece taken from a larger body keeps its mesh as it was in the body, also when a worker makes it
ext = store._k()[1]
t = np.linspace(0.0, 1.0, 4)
net = [(u, v, 0.6 * (0 < i < 3) * (0 < j < 3)) for i, u in enumerate(t) for j, v in enumerate(t)]
k = [0, 0, 0, 0, 1, 1, 1, 1]
text = store.brep_to_text(ext.brep_from_surface(ext.surface_from_cvs(3, 3, net, k, k, None)))
c = store.new_object_text(ctx, "piece", text, size=20.0)
c[store.PROP_NATURAL] = 0
store.write_mesh(c, store.get_brep(c), exact=True)
piece = tris(c)
store.write_at(c, store.get_brep(c), md.level_settings(md.FAR, store.body_settings(c)))
store._exact_cost[c.session_uid] = (1, 5.0)
before, sent = tris(c), md._run["n"]
md.make_full([c])
check("a piece of a body: a worker makes the same mesh", tris(c) == piece and md._run["n"] == sent + 1
      and md.same(store.made_with(c), store.body_settings(c)), (before, piece, tris(c)))
del c[store.PROP_PIECE]
check("... without the note: its own size again", store.chord_scale(c) == 1.0)

# -- faces taken off a body seen from far keep its coarse mesh, known as coarse: a save has the full one
from blender_nurbs import meshkeep, ops_trim
for lv in (md.FAR, md.CLOSE):
    select(a)
    bpy.ops.nproto.mesh_detail(detail='AUTO')
    d = store.new_object_text(ctx, "cut", a[store.PROP_BREP])
    lv_set = md.level_settings(lv, store.body_settings(d))
    store.swap_mesh(d, store.kernel_mesh(store.brep_from_text(d[store.PROP_BREP]), lv_set), lv_set)
    body = meshkeep.of(d)
    rest = list(range(1, store.get_brep(d).face_count()))
    text, fine = ops_trim.keep_faces(d, rest), store.mesh_detail(d)
    store.set_geometry_text(d, text, ctx, keep_untrimmed=False, mesh=ops_trim.face_meshes(d, [rest])[0], **fine)
    kept, want = tris(d), store.body_settings(d)
    m = store.made_with(d)
    right = md.coarser(m, want) if lv == md.FAR else md.coarser(want, m)
    check(f"level {lv}: the rest keeps the mesh shown, noted as made so", body is not None and kept < len(body.T)
          and right, (kept, m, want))
    if lv == md.FAR:
        md.make_full([d])
        check("... and is made full for a save", md.same(store.made_with(d), want) and tris(d) > kept, (kept, tris(d)))

a.data.uv_layers.new(name="mine")
store.note_settings(a, L[0])
check("a mesh with UVs made by hand is left alone", md.make_full([a]) == 0 and len(a.data.uv_layers) == 1)
md.stop()

bpy.ops.wm.open_mainfile(filepath=path)
check("nothing is kept about the old file", not (md._cache or md._level or md._want or md._run["servers"]))
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
