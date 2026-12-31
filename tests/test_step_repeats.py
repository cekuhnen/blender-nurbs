"""STEP import: mesh detail by the size of the whole model, meshes shared between repeated parts:
    python3 tools/run_headless.py tests/test_step_repeats.py"""
import os, sys, tempfile
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import repeats, step_export as se, step_import as si, store

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


ctx = bpy.context
sm, ext = store._k()
calls = [0]
_tess = store._tessellate
def counted(*a, **k):
    calls[0] += 1
    return _tess(*a, **k)
store._tessellate = counted


def arrays(o):
    me = o.data
    co, n = np.empty(3 * len(me.vertices), np.float32), np.empty(3 * len(me.loops), np.float32)
    vi = np.empty(len(me.loops), np.int32)
    me.vertices.foreach_get("co", co)
    me.loops.foreach_get("vertex_index", vi)
    me.corner_normals.foreach_get("vector", n)
    return co.reshape(-1, 3).astype(float), vi.reshape(-1, 3), n.reshape(-1, 3).astype(float)


def volume(o):
    P, T, _ = arrays(o)
    P = P - P.mean(axis=0)
    return float(np.einsum("ij,ij->i", P[T[:, 0]], np.cross(P[T[:, 1]], P[T[:, 2]])).sum() / 6.0)


def off(o):
    """Farthest mesh vertex from the object's own B-rep, relative to its size."""
    P = arrays(o)[0]
    F = store.get_brep(o).faces()
    return max(min(f.closest_point(tuple(p))[1] for f in F) for p in P[::7]) / float(np.linalg.norm(np.ptp(P, axis=0)))


def turned(axis, deg, shift):
    a = np.array(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.radians(deg)
    M = np.eye(4)
    M[:3, :3] = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    M[:3, 3] = shift
    return M


def primitive(**kw):
    bpy.ops.nproto.add_primitive(**kw)
    o = ctx.active_object
    ctx.view_layer.update()
    b = store.moved_copy(store.get_brep(o), np.array(o.matrix_world))
    bpy.data.objects.remove(o)
    return b


def place(items, **kw):
    """Import made-up bodies [(B-rep, 4x4)] as if read from a file."""
    info = {"faces": 1, "failed": 0, "solid": True}
    keep = si.read_step
    si.read_step = lambda *a, **k: ([(f"b{i}", b, M, info) for i, (b, M) in enumerate(items)],
                                    {"bodies": len(items), "faces": 0, "failed": 0, "solids": 0, "seconds": 0})
    calls[0] = 0
    store._meshes.clear()
    try:
        objs, rep = si.import_into_scene(ctx, "made_up.step", **kw)
    finally:
        si.read_step = keep
    return objs, rep


cyl = primitive(kind='CYLINDER', radius=0.02, height=0.1, caps=True)
hull = primitive(kind='CYLINDER', radius=1.0, height=6.0, caps=True)
I = np.eye(4)
repeats.WORTH = 0.0                       # (however fast this machine is)

# -- repeats ---------------------------------------------------------------------------------
Ms = [I, turned((1, 2, 3), 77, (3, 1, 2)), turned((0, 1, 0), 180, (-4, 0, 1))]
objs, rep = place([(cyl, M) for M in Ms], detail='BODY')
check("a part placed three times is meshed once", calls[0] == 1 and rep["repeats"] == 2, (calls, rep["repeats"]))
v = [volume(o) for o in objs]
check("its copies face outwards and lie on their own B-reps", min(v) > 0 and np.ptp(v) < 1e-4 * v[0]
      and max(off(o) for o in objs) < 2e-5, (v, [off(o) for o in objs]))
P, T, N = arrays(objs[1])
flat = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
flat /= np.linalg.norm(flat, axis=1)[:, None]
check("... with the corner normals turned along (the rims stay sharp)",
      np.sum(N.reshape(-1, 3, 3) * flat[:, None], axis=2).min() > 0.95)
objs, rep = place([(cyl, M) for M in Ms], detail='BODY', origin='CENTRE')
check("... also with centred origins", calls[0] == 1, calls)

# -- not repeats -----------------------------------------------------------------------------
near = primitive(kind='CYLINDER', radius=0.02, height=0.1002, caps=True)
objs, rep = place([(cyl, I), (near, Ms[1])], detail='BODY')
check("a part 0.2 % longer is another part", rep["repeats"] == 0 and calls[0] == 2)

def prism(outline):
    """A closed solid over an outline of points in the plane."""
    P = np.array(outline, float)
    lines = lambda z: [ext.curve_from_cvs(1, [(*a, z), (*b, z)], [0, 0, 1, 1], None) for a, b in zip(P, np.roll(P, -1, 0))]
    size = 3.0
    def cap(z, up):
        q = [(-size, -size, z), (-size, size, z), (size, -size, z), (size, size, z)]
        q = q if up else [q[2], q[3], q[0], q[1]]
        return sm.trim_surface_with_3d_curves(ext.surface_from_cvs(1, 1, q, [0, 0, 1, 1], [0, 0, 1, 1], None),
                                              [len(P)], lines(z))
    b = cap(1.0, True)
    ext.append_brep(b, cap(0.0, False))
    for a, c in zip(P, np.roll(P, -1, 0)):
        ext.append_brep(b, ext.brep_from_surface(ext.surface_from_cvs(
            1, 1, [(*a, 0.0), (*a, 1.0), (*c, 0.0), (*c, 1.0)], [0, 0, 1, 1], [0, 0, 1, 1], None)))
    sm.stitch_advanced(b, 1e-6, True, True, True, False)
    return b

L = [(0, 0), (2, 0), (2, 0.5), (0.7, 0.5), (0.7, 1.2), (0, 1.2)]
ell, mirror = prism(L), prism([(-x, y) for x, y in L][::-1])
shifted = prism(L[2:] + L[:2])             # the same corners from another one on: every edge at another place
objs, rep = place([(ell, I), (shifted, Ms[1])], detail='BODY')
check("the same part with its edges listed in another order is found", rep["repeats"] == 1 and off(objs[1]) < 2e-5
      and abs(volume(objs[1]) - volume(objs[0])) < 1e-4, (rep["repeats"], [volume(o) for o in objs]))
G = np.diag([1.0, 1.0, 1.0, 1.0])
objs, rep = place([(ell, I), (mirror, G)], detail='BODY')
check("a mirrored prism is one turned over: the same part", rep["repeats"] == 1 and volume(objs[1]) > 0, rep["repeats"])
def skewed(top):
    """A box with one top corner lifted: a shape with no symmetry."""
    P = {(i, j, k): (i * 2.0, j * 1.3, k * (top[i][j])) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    quads = [[(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0)], [(0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)],
             [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1)], [(0, 1, 0), (0, 1, 1), (1, 1, 0), (1, 1, 1)],
             [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1)], [(1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1)]]
    b = None
    for q in quads:
        f = ext.brep_from_surface(ext.surface_from_cvs(1, 1, [P[c] for c in q], [0, 0, 1, 1], [0, 0, 1, 1], None))
        if b is None:
            b = f
        else:
            ext.append_brep(b, f)
    sm.stitch_advanced(b, 1e-6, True, True, True, False)
    return b
one, other = skewed([[1.0, 1.4], [0.8, 1.0]]), skewed([[1.4, 1.0], [1.0, 0.8]])       # y mirrored
objs, rep = place([(one, I), (one, Ms[1]), (other, I)], detail='BODY')
check("a mirror image of a part without symmetry gets its own mesh", rep["repeats"] == 1 and calls[0] == 2,
      (rep["repeats"], calls))

# the same corners and lengths, one arc bulging out, one in
def tab(sag):
    w = np.sqrt(0.5)
    arc = ext.curve_from_cvs(2, [(1, 0, 0), (1 + sag, 0.5, 0), (1, 1, 0)], [0, 0, 0, 1, 1, 1], [1.0, w, 1.0])
    line = lambda a, b: ext.curve_from_cvs(1, [(*a, 0), (*b, 0)], [0, 0, 1, 1], None)
    s = ext.surface_from_cvs(1, 1, [(-3, -3, 0), (-3, 3, 0), (3, -3, 0), (3, 3, 0)], [0, 0, 1, 1], [0, 0, 1, 1], None)
    return sm.trim_surface_with_3d_curves(s, [4], [line((0, 0), (1, 0)), arc, line((1, 1), (0, 1)), line((0, 1), (0, 0))])
objs, rep = place([(tab(0.4), I), (tab(-0.4), I)], detail='BODY')
check("outlines that differ only in which way an arc bulges are told apart", rep["repeats"] == 0)
check("outside an import nothing is looked for", store.REPEATS[0] is None)

# -- detail ----------------------------------------------------------------------------------
tris = lambda o: len(o.data.polygons)
full, _ = place([(hull, I), (cyl, Ms[1])], detail='BODY')
objs, rep = place([(hull, I), (cyl, Ms[1])])
check("a small part of a large model gets fewer triangles, the large one hardly", tris(objs[1]) < 0.5 * tris(full[1])
      and tris(objs[0]) > 0.6 * tris(full[0]), [(tris(a), tris(b)) for a, b in zip(objs, full)])
check("... and still looks round", 0.985 < volume(objs[1]) / (np.pi * 0.02 ** 2 * 0.1) < 1.0,
      volume(objs[1]) / (np.pi * 0.02 ** 2 * 0.1))
check("the exact surfaces are the same", objs[1][store.PROP_BREP] == full[1][store.PROP_BREP])
alone, _ = place([(cyl, Ms[1])])
check("a part on its own gets its full detail", tris(alone[0]) == tris(full[1]) and store.PROP_DETAIL not in alone[0])
s = ctx.scene.nproto_settings
n = tris(objs[1])
s.display_quality = 'FINE'
fine = tris(objs[1])
s.display_quality = 'MEDIUM'
check("Display Quality still counts", fine > 1.3 * n and tris(objs[1]) == n, (n, fine))
for o in ctx.selected_objects:
    o.select_set(False)
objs[1].select_set(True)
ctx.view_layer.objects.active = objs[1]
bpy.ops.nproto.rebuild()
check("Rebuild / Re-tessellate gives a selected part its full detail", tris(objs[1]) == tris(full[1]))
objs, _ = place([(hull, I), (cyl, Ms[1])])
store.set_geometry_text(objs[1], objs[1][store.PROP_BREP], ctx, keep_untrimmed=False)
check("... and so does an edit", tris(objs[1]) == tris(full[1]) and store.PROP_DETAIL not in objs[1])

# -- through a file --------------------------------------------------------------------------
path = os.path.join(tempfile.mkdtemp(), "parts.step")
src, _ = place([(hull, I)] + [(cyl, M) for M in Ms], detail='BODY')
se.export_step(path, src, unit="MM")
calls[0] = 0
store._meshes.clear()
bpy.ops.nproto.import_step(filepath=path)
got = list(ctx.selected_objects)
check("a file written and read back: four bodies, two meshed", len(got) == 4 and calls[0] == 2
      and max(off(o) for o in got) < 2e-5, (len(got), calls))
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
