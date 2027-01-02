"""Corner normals of a body's mesh taken from the kernel's mesh (store._own_normals), and the repairs' shortcuts:
    python3 tools/run_headless.py tests/test_own_normals.py"""
import json, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import store

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


ctx = bpy.context
sm, ext = store._k()
ctx.scene.nproto_settings.construction_history = False
deg = lambda a, b: np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", a, b), -1, 1)))
unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1), 1e-300)[:, None]


def body(op, second, **size):
    bpy.ops.nproto.add_primitive(kind="BOX", width=4.0, depth=3.0, height=2.0)
    a = ctx.active_object
    bpy.ops.nproto.add_primitive(kind=second, **size)
    b = ctx.active_object
    bpy.ops.nproto.boolean(operation=op, keep_tools=False, names=json.dumps([a.name, b.name]))
    return store.brep_from_text(ctx.active_object[store.PROP_BREP])


def mesh(b, angle=5.0):
    P, N, T = store._tessellate(b, 0.0005, angle, 2.0, 1 / 30)
    T = np.asarray(T)
    good = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])
    raw = store._kept_corners(good)
    return P, N, T[good], int(good[:store.LAST_RAW[0]].sum()), raw


asked = [0]
_scp = sm.surface_closest_point
def counted(*a):
    asked[0] += 1
    return _scp(*a)


bodies = {"hole": body("DIFFERENCE", "CYLINDER", radius=0.6, height=6.0, caps=True),
          "ball on a box": body("UNION", "SPHERE", radius=1.7),
          "pocket": body("DIFFERENCE", "BOX", width=1.0, depth=1.0, height=5.0)}
for name, b in bodies.items():
    P, N, T, n_raw, raw = mesh(b)
    check(f"{name}: the kernel gives a normal per corner", raw is not None and len(raw[0]) == n_raw)
    sm.surface_closest_point = counted
    asked[0] = 0
    new = store._corner_normals(b, P, N, T, n_raw, raw=raw)
    n_new, asked[0] = asked[0], 0
    old = store._corner_normals(b, P, N, T, n_raw)
    sm.surface_closest_point = _scp
    new, old = unit(np.array(new, float)), unit(np.array(old, float))
    check(f"... sharp and smooth as point by point, nothing asked", n_new == 0 and deg(new, old).max() < 0.1,
          (n_new, asked[0], deg(new, old).max()))
    check("... a list, as Blender reads quickest", isinstance(store._corner_normals(b, P, N, T, n_raw, raw=raw), list))

b = bodies["pocket"]
P, N, T, n_raw, raw = mesh(b)
want = np.array(store._corner_normals(b, P, N, T, n_raw, raw=raw), float).reshape(-1, 3, 3)
tn = unit(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]).astype(float))

# a whole region whose normals stand against its triangles: no crease among them, still turned
back = store._own_normals(b, P, -N, T, (raw[0], -raw[1]))
check("normals all the wrong way round are turned like the triangles", np.abs(back - want).max() < 1e-5)

# a repaired triangle takes the fitting normal at its vertices; one of a face that gave no triangles asks for it
k = int(np.argmax(np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)))
T2 = T.copy()
T2[k] = np.roll(T[k], 1)
got = store._own_normals(b, P, N, T2, raw)
check("a triangle the repairs changed keeps its face's normal", np.abs(got[k] - np.roll(want[k], 1, axis=0)).max() < 1e-4)
up = np.abs(tn[:, 2] - 1.0) < 1e-6                     # all the triangles of the faces that look up: as if left out
T0 = raw[0].copy()
T0[up] = 0
N0 = raw[1].copy()
N0[up] = [1.0, 0.0, 0.0]
got = store._own_normals(b, P, N, T, (T0, N0))
check("a face without triangles of its own: its exact normal", got is not False and
      np.einsum("ijk,ik->ij", got[up], tn[up]).min() > 0.999, np.einsum("ijk,ik->ij", got[up], tn[up]).min())

# polygons in the kernel's stream: fans, the corners with them
f = np.array([4, 0, 1, 2, 3, 3, 4, 5, 6], np.int32)
t, n = store._raw_corners(f, np.arange(21, dtype=float).reshape(7, 3))
check("larger polygons become fans", t.tolist() == [[0, 1, 2], [0, 2, 3], [4, 5, 6]]
      and (n[:, :, 0] / 3).astype(int).tolist() == [[0, 1, 2], [0, 2, 3], [4, 5, 6]]
      and np.array_equal(t, store._tri_array([[0, 1, 2, 3], [4, 5, 6]])))

# a crease inside a face is not to be seen in the kernel's normals: point by point
cv = [(x, y, z) for x, z in ((0, 0), (1, 0), (1, 1)) for y in (0, 1)]
fold = ext.surface_from_cvs(1, 1, cv, [0, 0, 1, 2, 2], [0, 0, 1, 1], None)
flat = ext.surface_from_cvs(1, 1, [(0, 1, 0), (0, 2, 0), (1, 1, 0), (1, 2, 0)], [0, 0, 1, 1], [0, 0, 1, 1], None)
m = ext.brep_from_surface(fold)
ext.append_brep(m, ext.brep_from_surface(flat))
P, N, T, n_raw, raw = mesh(m)
check("a fold inside a face: left to the exact way", store._own_normals(m, P, N, T, raw) is False
      and store._crease_pieces(fold, 30.0, only_ask=True) is True and store._crease_pieces(flat, 30.0, only_ask=True) is False)

# the repairs: untouched meshes come back as they are, a crack is closed
P, N, T, _, _ = mesh(bodies["hole"])
check("a closed mesh is not touched", store._zip(P, N, T) is T and store._unfold(P, N, T) is T)
g = np.array([(0, 0, 0), (1, 0, 0), (0.2, 0.2, 0), (0, 1, 0), (-1, 0, 0)], float)    # bent in at the third point:
G = np.array([(0, 1, 3), (1, 2, 3), (0, 3, 4)])                                     # the second triangle lies over
fixed = store._unfold(g, np.tile([0.0, 0.0, 1.0], (5, 1)), G)
area = np.cross(g[fixed[:, 1]] - g[fixed[:, 0]], g[fixed[:, 2]] - g[fixed[:, 0]])[:, 2]
check("a fold is flipped away, the other triangles stay", area.min() > 0 and len(fixed) == 3
      and fixed[2].tolist() == [0, 3, 4] and G.tolist()[1] == [1, 2, 3], fixed.tolist())
Z = store._zip(P, N, np.delete(T, 5, axis=0))
check("a mesh with a hole: its open edges are found", Z is not None and len(Z) >= len(T) - 1)

print("ALL OK" if ok else "FAILED")
if not ok:
    sys.exit(1)
