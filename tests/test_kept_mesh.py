"""Faces an edit leaves alone keep their mesh, and refining a thin fold:
    python3 tools/run_headless.py tests/test_kept_mesh.py"""
import json, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import fileload, meshkeep, store, subsel

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


ctx = bpy.context
sm, ext = store._k()
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
ctx.view_layer.update()


def select(*objs):
    for o in ctx.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    ctx.view_layer.objects.active = objs[-1]


def arrays(o):
    me = o.data
    P, T, L = np.empty(3 * len(me.vertices), np.float32), np.empty(len(me.loops), np.int32), np.empty(3 * len(me.loops), np.float32)
    me.vertices.foreach_get("co", P)
    me.loops.foreach_get("vertex_index", T)
    me.corner_normals.foreach_get("vector", L)
    return P.reshape(-1, 3).astype(float), T.reshape(-1, 3), L.reshape(-1, 3, 3).astype(float)


def area(o):
    P, T, _ = arrays(o)
    return 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1).sum()


meshed = [0]
_tess = store._tessellate
def counted(*a, **k):
    meshed[0] += 1
    return _tess(*a, **k)
store._tessellate = counted


def solid():
    """A box with a bored hole, its upright edges rounded: 11 faces, flat and curved."""
    bpy.ops.nproto.add_primitive(kind="BOX", width=4.0, depth=3.0, height=2.0)
    b = ctx.active_object
    bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=0.6, height=6.0, caps=True)
    c = ctx.active_object
    bpy.ops.nproto.boolean(operation="DIFFERENCE", keep_tools=False, names=json.dumps([b.name, c.name]))
    o = ctx.active_object
    up = []
    for i, e in enumerate(store.get_brep(o).edges()):
        t0, t1 = e.parameter_range()
        p, q = np.array(e.point_at(t0)), np.array(e.point_at(t1))
        if np.allclose(p[:2], q[:2]) and abs(p[2] - q[2]) > 1.0 and abs(p[0]) > 1.9:
            up.append(i)
    bpy.ops.nproto.edge_fillet(inputs=json.dumps([[o.name, f"E{i}"] for i in up]), radius=0.4)
    return ctx.active_object


ctx.scene.nproto_settings.construction_history = False
S = solid()
text, n = S[store.PROP_BREP], store.get_brep(S).face_count()
check("the test body", n >= 10, n)
copy = lambda name: store.new_object_text(ctx, name, text)

A = copy("A")
body, b = meshkeep.of(A), store.get_brep(A)
check("a meshed body is noted", body is not None and len(body.T) == len(A.data.polygons))
exact = np.array([f.area(1e-6) for f in b.faces()])
check("its triangles are told apart by face", np.allclose(body.areas(b), exact, rtol=0.01), np.abs(body.areas(b) / exact - 1).max())

# a face deleted, and another: nothing meshed, the others as they were
P0, T0, L0 = arrays(A)
lab = body.labels(b).copy()
for _ in range(2):
    k = int(np.argmax([f.area() for f in store.get_brep(A).faces()]))
    was = meshkeep.of(A).labels(store.get_brep(A)).copy()
    P0, T0, L0 = arrays(A)
    select(A)
    subsel.set_picks(A, "FACE", [k])
    meshed[0] = 0
    r = bpy.ops.nproto.delete_faces()
    P1, T1, L1 = arrays(A)
    check("delete a face: nothing is meshed", r == {'FINISHED'} and meshed[0] == 0, meshed[0])
    check("... the other faces' triangles are the same", np.array_equal(P1[T1], P0[T0[was != k]]))
    check("... and shaded the same", np.abs(L1 - L0[was != k]).max() < 2e-3, np.abs(L1 - L0[was != k]).max())
    bb = store.get_brep(A)
    check("... each on its face", np.allclose(meshkeep.of(A).areas(bb), [f.area(1e-6) for f in bb.faces()], rtol=0.01))

# unjoin, whole and picked; duplicate
B = copy("B")
select(B)
meshed[0] = 0
bpy.ops.nproto.unjoin()
parts = list(ctx.selected_objects)
check("unjoin: nothing is meshed, every piece on its surface", meshed[0] == 0 and len(parts) == n and
      all(abs(area(o) / store.get_brep(o).area(1e-6) - 1) < 0.01 for o in parts), (meshed[0], len(parts)))
check("... the largest keeps the name", store.get_brep(B).area() >= max(store.get_brep(o).area() for o in parts) * 0.999)
C = copy("C")
select(C)
subsel.set_picks(C, "FACE", [0, 3])
meshed[0] = 0
bpy.ops.nproto.unjoin()
check("unjoin picked faces: nothing is meshed", meshed[0] == 0 and len(ctx.selected_objects) == 3, meshed[0])
D = copy("D")
select(D)
subsel.set_picks(D, "FACE", [0, 3])
meshed[0] = 0
bpy.ops.nproto.duplicate_faces()
check("duplicate faces of a body whose triangles are not told apart: meshed, not all sorted", meshed[0] == 1 and
      meshkeep.of(D).label is None and abs(area(ctx.active_object) / (exact[0] + exact[3]) - 1) < 0.01, meshed[0])
meshkeep.of(D).labels(store.get_brep(D))
select(D)
subsel.set_picks(D, "FACE", [0, 3])
meshed[0] = 0
bpy.ops.nproto.duplicate_faces()
check("... once they are, nothing is meshed", meshed[0] == 0 and
      abs(area(ctx.active_object) / (exact[0] + exact[3]) - 1) < 0.01, meshed[0])

# the same shape written again; another one; other tolerances
E = copy("E")
before = arrays(E)
meshed[0] = 0
store.set_geometry_text(E, text, ctx, keep_untrimmed=False)
check("the same shape again keeps its mesh", meshed[0] == 0 and np.array_equal(before[0][before[1]], arrays(E)[0][arrays(E)[1]]))
store._meshes.clear()
bpy.ops.nproto.add_primitive(kind="BOX", width=1.0, depth=1.0, height=1.0)
box = ctx.active_object
box.location = (2.0, 1.5, 1.0)
ctx.view_layer.update()
meshed[0] = 0
bpy.ops.nproto.boolean(operation="DIFFERENCE", keep_tools=True, names=json.dumps([E.name, box.name]))
check("a cut body is meshed", meshed[0] > 0 and abs(area(E) / store.get_brep(E).area(1e-6) - 1) < 0.01)
F = copy("F")
store._meshes.clear()
meshed[0] = 0
store.set_detail(F, 1.0)
ctx.scene.nproto_settings.display_quality = 'FINE'
fine = len(F.data.polygons)
check("another display quality is meshed", meshed[0] > 0 and fine > len(before[1]), (len(before[1]), fine))
ctx.scene.nproto_settings.display_quality = 'MEDIUM'

# a moved object: joined pieces land where they were
G = copy("G")
G.location, G.rotation_euler = (5.0, -2.0, 1.0), (0.3, 0.2, 0.9)
ctx.view_layer.update()
H = store.new_object_text(ctx, "H", store.get_brep(G) and text, G.matrix_world.copy(), like=[G])
check("a copy in the same place takes the mesh over", np.allclose(arrays(H)[0].max(0), arrays(G)[0].max(0), atol=1e-6))

fileload.flush()
check("opening a file forgets the meshes", not meshkeep._bodies and not store._bends and meshkeep.of(D) is None)
select(D)
subsel.set_picks(D, "FACE", [1])
meshed[0] = 0
check("... and a body not noted is meshed as before", bpy.ops.nproto.delete_faces() == {'FINISHED'} and meshed[0] > 0)

# edge angles remembered are those measured
b = store.brep_from_text(text)
store._bends.clear()
one = store._edge_bends(b)
two = store._edge_bends(store.brep_from_text(text))
check("remembered edge angles are the same", len(store._bends) > 0 and [x[1:] for x in one] == [x[1:] for x in two])

# thin cambered sections, as a wing's: across the thin edge the nearest grid point can be on the other side
def section(seed, n=12):
    r = np.random.default_rng(seed)
    g, a = 0.01 + 0.03 * r.random(), np.linspace(0, 1, n)
    x = np.abs(2 * a - 1) ** 1.5
    z = np.sign(a - 0.5) * g * np.sqrt(x) * (1 - 0.7 * x) + 0.25 * np.sin(3 * x + seed)
    cv = [(p + 0.4 * j / 3, j / 3, q * (1 - 0.4 * j / 3) + 0.1 * j / 3) for p, q in zip(x, z) for j in range(4)]
    ku = [0] * 4 + np.linspace(0, 1, n - 2)[1:-1].tolist() + [1] * 4
    return ext.surface_from_cvs(3, 3, cv, ku, [0] * 4 + [1] * 4, None), r.uniform(0, 1, (400, 2))


for seed in (24, 11, 2):
    srf, uv = section(seed)
    Q = np.array([srf.evaluate(*x) for x in uv.tolist()], float)
    off = lambda feet: np.linalg.norm(np.array([srf.evaluate(*x) for x in feet.tolist()], float) - Q, axis=1)
    plain, kept = off(store._Feet(srf)(Q)), off(store._Feet(srf, on=True)(Q))
    check(f"feet on a thin section are on the right side ({seed})", kept.max() < 1e-6 and (plain > 1e-3).sum() > 50,
          (int((plain > 1e-3).sum()), plain.max(), kept.max()))

# _relax_folds never leaves more folds than it found
Pn = np.array([srf.evaluate(u, v) for u in np.linspace(0, 1, 12) for v in np.linspace(0, 1, 12)], float)
Tn = np.array([t for i in range(11) for j in range(11) for a in [12 * i + j] for t in ((a, a + 12, a + 13), (a, a + 13, a + 1))])
Nn = np.zeros_like(Pn)
fn = np.cross(Pn[Tn[:, 1]] - Pn[Tn[:, 0]], Pn[Tn[:, 2]] - Pn[Tn[:, 0]])
for c in range(3):
    np.add.at(Nn, Tn[:, c], fn)
Pn[12 * 5 + 5], Pn[12 * 5 + 6] = Pn[12 * 5 + 6].copy(), Pn[12 * 5 + 5].copy()
n0 = len(store._folded(Pn, Nn / np.linalg.norm(Nn, axis=1)[:, None], Tn))
p_, n_ = store._relax_folds(srf, Pn, Nn, Tn)
n1 = len(store._folded(np.asarray(p_, float), np.asarray(n_, float) / np.linalg.norm(n_, axis=1)[:, None], Tn))
check("relaxing folds leaves no more of them", n1 <= n0, (n0, n1))

print("ALL OK" if ok else "FAILED")
if not ok:
    sys.exit(1)
