"""Unjoin keeps the mesh tolerances of the body the pieces come from:
    python3 tools/run_headless.py tests/test_unjoin_detail.py"""
import os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import store, subsel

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
    ctx.view_layer.objects.active = objs[0]


def patch(x, size, bulge):
    """A bicubic patch, size wide, its middle raised."""
    t = np.linspace(0.0, size, 4)
    c = [(x + u, v, bulge * size * (0 < i < 3) * (0 < j < 3)) for i, u in enumerate(t) for j, v in enumerate(t)]
    k = [0, 0, 0, 0, 1, 1, 1, 1]
    return ext.brep_from_surface(ext.surface_from_cvs(3, 3, c, k, k, None))


def body():
    """One large curved face and three small ones."""
    b = patch(0.0, 10.0, 0.3)
    for i in range(3):
        ext.append_brep(b, patch(11.0 + i, 0.5, 0.6))
    return store.new_object(ctx, "Body", b)


def diag(o):
    lo, hi = (np.array(v, float) for v in store.get_brep(o).bounding_box())
    return float(np.linalg.norm(hi - lo))


def absolute(o):
    """obj's settings with chord and edge length in units."""
    c, a, e, m = store.body_settings(o, ctx)
    return np.array([c * diag(o), a, e, m * diag(o)])


tris = lambda o: len(o.data.polygons)

B = body()
want, n_body = absolute(B), tris(B)
select(B)
r = bpy.ops.nproto.unjoin()
parts = list(ctx.selected_objects)
check("one object per face", r == {'FINISHED'} and len(parts) == 4, len(parts))
check("the pieces have the body's tolerances", all(np.allclose(absolute(o), want, rtol=1e-9) for o in parts))
n = sum(map(tris, parts))
check("... and together about its triangles", abs(n - n_body) <= 0.05 * n_body, (n_body, n))
small = min(parts, key=diag)
coarse = tris(small)
check("the overlay knows of the coarser chord", abs(store.chord_scale(small) * diag(small) * store.tess_settings(ctx)[0]
                                                    - want[0]) < 1e-9)
select(small)
bpy.ops.nproto.rebuild()
check("Rebuild / Re-tessellate gives a piece its full detail", tris(small) > 2 * coarse
      and store.PROP_PIECE not in small, (coarse, tris(small)))
other = sorted(parts, key=diag)[1]
store.set_geometry_text(other, other[store.PROP_BREP], ctx, keep_untrimmed=False)
check("... and so does an edit", store.PROP_PIECE not in other and tris(other) > 2 * coarse)

# picked faces only
B = body()
select(B)
faces = store.get_brep(B).faces()
idx = [i for i, f in enumerate(faces) if f.area() < 2.0][:2]
subsel.set_picks(B, "FACE", idx)
r = bpy.ops.nproto.unjoin()
parts = list(ctx.selected_objects)
check("picked faces come off with the body's tolerances", r == {'FINISHED'} and len(parts) == 3
      and all(np.allclose(absolute(o), want, rtol=1e-9) for o in parts), len(parts))

# a piece of a piece, and a body that came with a large model
b = patch(0.0, 2.0, 0.3)
ext.append_brep(b, patch(3.0, 0.2, 0.6))
B = store.new_object_text(ctx, "Part", store.brep_to_text(b), None, detail=4.0, size=20.0)
want = absolute(B)
select(B)
bpy.ops.nproto.unjoin()
check("widened tolerances are passed on", all(np.allclose(absolute(o), want, rtol=1e-9) for o in ctx.selected_objects)
      and len(ctx.selected_objects) == 2)

print("ALL OK" if ok else "FAILED")
if not ok:
    sys.exit(1)
