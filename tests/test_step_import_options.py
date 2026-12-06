"""STEP import Placement / Origin options:
blender -b --factory-startup --python tests/test_step_import_options.py"""
import os, sys, tempfile
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import step_export as se, step_import as si, store

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
ctx.scene.unit_settings.scale_length = 1.0
bpy.ops.nproto.add_primitive(kind='CYLINDER', radius=0.5, height=1.2, caps=True)
cyl = ctx.active_object
cyl.location = (3.0, 2.0, 1.0)
ctx.view_layer.update()
path = os.path.join(tempfile.mkdtemp(), "off.step")
se.export_step(path, [cyl], unit="MM")

def world_centre(o):
    bb = np.array([o.matrix_world @ __import__("mathutils").Vector(c) for c in o.bound_box])
    return (bb.min(axis=0) + bb.max(axis=0)) / 2

def run(placement, origin):
    for o in list(bpy.data.objects):
        if o.name != cyl.name:
            bpy.data.objects.remove(o)
    r = bpy.ops.nproto.import_step(filepath=path, placement=placement, origin=origin)
    o = ctx.active_object
    return o, np.array(o.matrix_world.translation), world_centre(o)

o, loc, c = run('ORIGINAL', 'KEEP')
ref = c.copy()
check("original/keep: body sits where the file put it", np.abs(ref - (3, 2, 1)).max() < 0.02, f"{ref}")
o, loc, c = run('ORIGINAL', 'CENTRE')
check("original/centred: same place, origin at the body centre",
      np.abs(c - ref).max() < 0.02 and np.abs(loc - ref).max() < 0.02, f"{loc} {c}")
o, loc, c = run('WORLD', 'KEEP')
check("world/keep: origin at world centre, body stays in its file frame",
      np.abs(loc).max() < 1e-9 and np.abs(c - ref).max() < 0.02, f"{loc} {c}")
o, loc, c = run('WORLD', 'CENTRE')
check("world/centred: body centred on the world origin", np.abs(loc).max() < 1e-9 and np.abs(c).max() < 0.02, f"{loc} {c}")
# --- assembly: a part in its own frame, placed twice with a rotation and a shift
res0, _ = si.read_step(path, 1.0)
nm, br, M0, inf = res0[0]
Rz = np.array([[0, -1, 0, 5.0], [1, 0, 0, 0], [0, 0, 1, 2.0], [0, 0, 0, 1]])
orig_read = si.read_step
si.read_step = lambda *a, **k: ([(nm, br, np.eye(4), inf), (nm + "b", br, Rz, inf)], {"bodies": 2, "faces": 0, "failed": 0, "solids": 2, "seconds": 0})
def run2(placement, origin):
    for o in list(bpy.data.objects):
        if o.name != cyl.name:
            bpy.data.objects.remove(o)
    bpy.ops.nproto.import_step(filepath=path, placement=placement, origin=origin)
    return [o for o in ctx.selected_objects]
a, b = run2('ORIGINAL', 'KEEP')
check("assembly original/keep: origins at world origin", np.abs(np.array(b.matrix_world)-np.eye(4)).max() < 1e-9)
cb = world_centre(b)
exp = (Rz @ np.append(ref_local := world_centre(a), 1))[:3]
check("assembly original/keep: placed part sits where the assembly puts it", np.abs(cb - exp).max() < 0.02, f"{cb} {exp}")
a2, b2 = run2('ORIGINAL', 'CENTRE')
check("assembly original/centred: same place, origin at centre",
      np.abs(world_centre(b2) - exp).max() < 0.02 and np.abs(np.array(b2.matrix_world.translation) - exp).max() < 0.02)
a3, b3 = run2('WORLD', 'CENTRE')
check("assembly world/centred: both at world origin", all(np.abs(world_centre(o)).max() < 0.02 and np.abs(np.array(o.matrix_world.translation)).max() < 1e-9 for o in (a3, b3)))
si.read_step = orig_read
print("ALL PASS" if ok else "FAILURES")
sys.exit(0 if ok else 1)
