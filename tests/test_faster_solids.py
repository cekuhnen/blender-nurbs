"""Meshes remembered for identical shapes, Split's cheaper measurements, SubD to BREP's earlier stop:
    python3 tools/run_headless.py tests/test_faster_solids.py"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bpy
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, fileload, store, subd_brep
from blender_nurbs import subd_core, subd_g2
sys.path.insert(0, os.path.join(ROOT, "blender_nurbs", "kernel"))
import worker

ctx = bpy.context
ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


def mesh_of(o):
    me = o.data
    co, n = np.empty(3 * len(me.vertices), np.float32), np.empty(3 * len(me.loops), np.float32)
    vi = np.empty(len(me.loops), np.int32)
    me.vertices.foreach_get("co", co)
    me.loops.foreach_get("vertex_index", vi)
    me.corner_normals.foreach_get("vector", n)
    return co, vi, n


def same(a, b):
    return all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(a, b))


calls = [0]
_tess = store._tessellate
def counted(*a, **k):
    calls[0] += 1
    return _tess(*a, **k)
store._tessellate = counted


# -- remembered meshes -----------------------------------------------------------------------
cu = bpy.data.curves.new("R", 'CURVE'); cu.dimensions = '3D'
sp = cu.splines.new('NURBS'); sp.points.add(7)
for q, a in zip(sp.points, np.linspace(0, 2 * np.pi, 8, endpoint=False)):
    q.co = (float(np.cos(a)), 0.7 * float(np.sin(a)), 0.0, 1.0)
sp.use_cyclic_u, sp.order_u = True, 4
R = bpy.data.objects.new("R", cu); ctx.collection.objects.link(R)
bpy.ops.nproto.extrude(inputs=json.dumps([["R", "S0"]]), distance=1.0, direction="Z", body="NEW")
body = ctx.active_object
text, brep = body[store.PROP_BREP], store.get_brep(body)

store._meshes.clear(); calls[0] = 0
store.write_mesh(body, brep, ctx)
first = mesh_of(body)
check("a new shape is meshed by the kernel", calls[0] == 1 and len(store._meshes) == 1, calls)
store.write_mesh(body, brep, ctx)
check("the same shape again: the same mesh, not meshed again", calls[0] == 1 and same(first, mesh_of(body)))
twin = store.new_object_text(ctx, "Twin", text, body.matrix_world.copy())
check("another object with the same B-rep: the same mesh and corner normals", calls[0] == 1
      and same(first, mesh_of(twin)))

other = store.new_object_text(ctx, "Noise", text.replace(" 0.0000000000000000", " -0.0000000000000001"),
                              body.matrix_world.copy())
check("... also when numbers differ by rounding", other[store.PROP_BREP] != text and calls[0] == 1
      and same(first, mesh_of(other)))
sm, _ = store._k()
moved = store.brep_to_text(sm.translate(store.brep_from_text(text), (1e-6, 0.0, 0.0)))
calls[0] = 0
off = store.new_object_text(ctx, "Moved", moved, body.matrix_world.copy())
check("a shape a millionth off is meshed anew", calls[0] == 1)
bpy.data.objects.remove(off)
check("the crease at the rim is shaded sharp in both", len(np.unique(np.round(first[2].reshape(-1, 3), 3), axis=0)) > 3)

s = ctx.scene.nproto_settings
angle = s.angle_tolerance
calls[0] = 0
s.angle_tolerance = 0.5 * angle              # (the setting meshes every NURBS object again)
store.write_mesh(body, brep, ctx)
store.write_mesh(twin, store.get_brep(twin), ctx)
check("a finer tolerance is meshed anew, once for both", calls[0] == 1 and len(first[0]) < 3 * len(twin.data.vertices)
      and same(mesh_of(body), mesh_of(twin)))
s.angle_tolerance = angle
store.write_mesh(twin, store.get_brep(twin), ctx)

store.DRAFT[0] = True
calls[0] = 0
store.write_mesh(twin, store.get_brep(twin), ctx)
store.DRAFT[0] = False
coarse = len(twin.data.vertices)
store.write_mesh(twin, store.get_brep(twin), ctx)
check("a draft is never taken for the exact mesh", calls[0] == 1 and coarse < len(twin.data.vertices)
      and same(first, mesh_of(twin)))

cost = store._exact_cost[twin.session_uid][1]
check("a remembered mesh counts with what it took to make", cost == store._meshes[next(reversed(store._meshes))][4]
      and cost > 0, f"{1e3 * cost:.1f} ms")

keep = store.MESH_MEMORY
store.MESH_MEMORY = 1
store._meshes.clear()
store.write_mesh(twin, store.get_brep(twin), ctx)
check("the memory is bounded", not store._meshes)
store.MESH_MEMORY = keep
store.write_mesh(twin, store.get_brep(twin), ctx)
full = len(store._meshes)
fileload.flush()
check("another file: nothing remembered", full == 1 and not store._meshes)
store._tessellate = _tess


# -- the largest face ------------------------------------------------------------------------
class Fake:
    def __init__(self, area, rough):
        self.a, self.rough, self.asked = area, rough, 0
    def area(self, acc=None):
        if acc == worker.ROUGH_ACC:
            return self.rough
        self.asked += 1
        return self.a


f = [Fake(1.0, 1.01), Fake(3.0, 2.9), Fake(2.0, 2.1)]
check("a clearly largest face needs no proper area", worker._largest(f, 1e-3) is f[1] and not sum(x.asked for x in f))
f = [Fake(1.0, 0.97), Fake(1.01, 0.96), Fake(0.2, 0.2)]
check("close ones are measured properly", worker._largest(f, 1e-3) is f[1] and [x.asked for x in f] == [1, 1, 0])
f = [Fake(1.0, 1.0), Fake(1.0, 1.0)]
check("of equal ones the first", worker._largest(f) is f[0])
f = [Fake(1.0, 1.02), Fake(1.01, 1.0), Fake(5.0, 5.1)]
check("areas to sort by: only close ones measured properly", worker._areas_to_sort(f) == [1.0, 1.01, 5.1]
      and [x.asked for x in f] == [1, 1, 0])


# -- SubD to BREP: the solve stops earlier, as close to the SubD and well within G2 --------------
def cage(faces_out):
    """A cube refined once with boxes pulled out of it: star points of 3 and 5 edges."""
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
    bm.faces.ensure_lookup_table()
    for i in faces_out:
        f = bm.faces[i]
        n = f.normal.copy()
        r = bmesh.ops.extrude_discrete_faces(bm, faces=[f])["faces"][0]
        bmesh.ops.translate(bm, verts=r.verts[:], vec=0.8 * n)
        bm.faces.ensure_lookup_table()
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)
    bm.verts.index_update()
    V = np.array([v.co[:] for v in bm.verts], float)
    F = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    return V, F


def solved(V, F, tol):
    old, subd_g2.TOL = subd_g2.TOL, tol
    try:
        st, conv = subd_core.build(V, F, set(), True)[2:]
    finally:
        subd_g2.TOL = old
    return st, 1.0 / conv.size


for k, out in enumerate(((0,), (0, 9, 14))):
    V, F = cage(out)
    st, inv = solved(V, F, subd_g2.TOL)
    st0, _ = solved(V, F, 5e-5)
    check(f"cage {k + 1}: G1, G2 and the distance hold", st["fallback"] is None and st["normal_all"] < 1e-3
          and st["curvature"] < 1e-4 and st["deviation"] <= 1.02 * st0["deviation"],
          f"G2 {100 * st['curvature']:.1e} % (was {100 * st0['curvature']:.1e}), distance {100 * inv * st['deviation']:.4f} %"
          f" (was {100 * inv * st0['deviation']:.4f}), steps {len(st['solver']['newton'])} (were {len(st0['solver']['newton'])})")

print("ALL PASS" if ok else "SOME FAILED")
if not ok:
    sys.exit(1)
