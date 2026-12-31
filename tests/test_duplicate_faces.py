"""Duplicate Faces: copies of picked faces of a stitched body, the body left alone:
    python3 tools/run_headless.py tests/test_duplicate_faces.py"""
import os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import geom, store, subsel

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
vw = ctx.window_manager.nproto_view
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)


def select(*objs):
    for o in ctx.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    ctx.view_layer.objects.active = objs[-1] if objs else None


def areas(o):
    return [f.area(1e-6) for f in store.get_brep(o).faces()]


def world_box(o):
    lo, hi = (np.array(v, float) for v in store.get_brep(o).bounding_box())
    M = np.array(geom.world_matrix(o))
    c = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    w = (M @ c.T).T[:, :3]
    return w.min(0), w.max(0)


vw.sel_mode = {"BODY"}
bpy.ops.nproto.add_primitive(kind="BOX")
bx = ctx.active_object
bx.location = (3.0, -2.0, 1.5)
bx.rotation_euler = (0.3, 0.2, 0.7)
ctx.view_layer.update()
mat = bpy.data.materials.new("DupMat")
bx.data.materials.append(mat)
b0 = store.get_brep(bx)
n0, vol0, a0 = b0.face_count(), abs(b0.volume(1e-6)), areas(bx)
check("start: a closed box of 6 faces", n0 == 6 and b0.is_manifold_solid(), f"{n0}")

# nothing picked: nothing to copy
select(bx)
vw.sel_mode = {"FACE"}
subsel.set_picks(bx, "FACE", [])
try:
    r = bpy.ops.nproto.duplicate_faces()
except RuntimeError:
    r = {'CANCELLED'}
check("no faces picked: cancelled, nothing made", r == {'CANCELLED'} and len(bpy.data.objects) == 1)
check("Shift+D key operator stands aside with no faces picked (Blender's Duplicate runs)",
      not bpy.types.NPROTO_OT_duplicate_faces_key.poll(ctx))

# two faces: one new object holding both, at the same place, the box untouched
subsel.set_picks(bx, "FACE", [0, 2])
check("Shift+D key operator takes over with faces picked", bpy.types.NPROTO_OT_duplicate_faces_key.poll(ctx))
r = bpy.ops.nproto.duplicate_faces()
made = [o for o in ctx.selected_objects if o is not bx]
b1 = store.get_brep(bx)
cp = made[0] if made else None
check("two picked faces: one new object with both faces, selected alone",
      r == {'FINISHED'} and len(made) == 1 and not bx.select_get()
      and store.get_brep(cp).face_count() == 2, f"{r} {len(made)}")
check("the body keeps all its faces, still a closed solid of the same volume, picks cleared",
      b1.face_count() == n0 and b1.is_manifold_solid() and abs(abs(b1.volume(1e-6)) - vol0) < 1e-9 * max(1, vol0)
      and subsel.picks(bx, "FACE") == [])
check("the copy has the picked faces' areas and its materials",
      cp is not None and np.allclose(sorted(areas(cp)), sorted([a0[0], a0[2]]), rtol=1e-9)
      and list(cp.data.materials) == [mat])
# the copy lies where the faces were: each copied face's world bounding box sits inside the box's
lo, hi = world_box(bx)
clo, chi = world_box(cp)
check("the copy sits on the body in world space (moved and turned body)",
      np.all(clo >= lo - 1e-6) and np.all(chi <= hi + 1e-6) and np.linalg.norm(chi - clo) > 1e-3,
      f"{clo} {chi} in {lo} {hi}")

# all six faces together: they stay stitched, so the copy is a closed solid again
select(bx)
subsel.set_picks(bx, "FACE", list(range(6)))
r = bpy.ops.nproto.duplicate_faces()
cp6 = ctx.active_object
b6 = store.get_brep(cp6)
check("faces that meet stay stitched in the copy (all six: a closed solid of the same volume)",
      r == {'FINISHED'} and cp6 is not bx and b6.face_count() == 6 and b6.is_manifold_solid()
      and abs(abs(b6.volume(1e-6)) - vol0) < 1e-6 * max(1, vol0), f"{b6.face_count()}")

# One Object per Face
select(bx)
subsel.set_picks(bx, "FACE", [1, 3, 4])
r = bpy.ops.nproto.duplicate_faces(separate=True)
made = [o for o in ctx.selected_objects]
check("One Object per Face: an object for each picked face",
      r == {'FINISHED'} and len(made) == 3 and bx not in made
      and all(store.get_brep(o).face_count() == 1 for o in made)
      and store.get_brep(bx).face_count() == 6, f"{len(made)}")

# the Shift+D key operator copies too (executed here: its move needs a window)
select(bx)
subsel.set_picks(bx, "FACE", [5])
n_before = len(bpy.data.objects)
r = bpy.ops.nproto.duplicate_faces_key('EXEC_DEFAULT')
check("Shift+D in Face mode copies the picked face",
      r == {'FINISHED'} and len(bpy.data.objects) == n_before + 1
      and store.get_brep(ctx.active_object).face_count() == 1 and store.get_brep(bx).face_count() == 6)

kc = ctx.window_manager.keyconfigs.addon
if kc is not None:
    km = kc.keymaps.get("Object Mode")
    hit = [k for k in km.keymap_items if k.idname == "nproto.duplicate_faces_key"] if km else []
    check("Shift+D is bound in Object Mode", len(hit) == 1 and hit[0].type == 'D' and hit[0].shift)

from blender_nurbs import toolgroups, toolpopup
check("listed in the panel's Join section and the F popup's Edit Faces",
      any(t[0] == "nproto.duplicate_faces" for t in toolgroups.tools())
      and any("nproto.duplicate_faces" in ops for _, ops in toolpopup.SUGGEST["FACES"]))
vw.sel_mode = {"BODY"}

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
