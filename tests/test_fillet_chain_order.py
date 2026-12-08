"""Edge fillet of a tangent chain picked out of order (Proto_nurbs-01.blend:
a bent tube of 13 joined lofts, the chain of three edges along its top
corner). One click on the chain's middle edge picks [middle, one side, other
side], and the kernel failed with SM_ERR 1001; it also takes some chains one
way round and not the other. The worker sorts the edges along the chain and
retries it reversed. A chain that runs out at the sheet's open rim had its
fillet carried on far past the rim; the worker cuts it back there:
    blender -b --factory-startup --python tests/test_fillet_chain_order.py"""
import gzip, json, os, sys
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
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
ctx.scene.nproto_settings.construction_history = False
with gzip.open(os.path.join(ROOT, "tests", "data", "fillet_chain_order.sm.gz"), "rt") as f:
    text = f.read()
n0 = store.get_brep(store.new_object_text(ctx, "Tube", text)).face_count()

# E10-E6-E27 and E13-E4-E26: the two top corner chains, bottom to top
for chain in ([6, 10, 27], [6, 27, 10], [26, 4, 13], [4, 13, 26], [10, 6, 27], [6, 27]):
    o = store.new_object_text(ctx, "Tube", text)
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    ctx.view_layer.objects.active = o
    try:
        res = bpy.ops.nproto.edge_fillet(inputs=json.dumps([[o.name, f"E{i}"] for i in chain]),
                                         shape="CIRCULAR", radius=0.4258, continuity="2")
    except RuntimeError as exc:
        res = str(exc)
    b = store.get_brep(o)
    check(f"E{chain} at 42.58 cm: filleted", res == {'FINISHED'} and b.face_count() > n0, f"{res} {b.face_count()}")

# the same tube joined again (other edge numbers): the chain E12-E3-E25 runs out at the
# open bottom rim (z 0.863); the kernel carried its fillet on 12.7 m past it
with gzip.open(os.path.join(ROOT, "tests", "data", "fillet_open_end.sm.gz"), "rt") as f:
    text2 = f.read()
b2 = store.get_brep(store.new_object_text(ctx, "Tube2", text2))
o = store.new_object_text(ctx, "Tube2", text2)
bpy.ops.object.select_all(action='DESELECT')
o.select_set(True)
ctx.view_layer.objects.active = o
res = bpy.ops.nproto.edge_fillet(inputs=json.dumps([[o.name, f"E{i}"] for i in (25, 3, 12)]),
                                 shape="CIRCULAR", radius=0.4566, continuity="2")
b = store.get_brep(o)
ctx.view_layer.update()
V = np.array([v.co[:] for v in o.data.vertices], float)    # (the brep's box holds the surfaces' CVs)
check("open-end chain: filleted", res == {'FINISHED'} and b.face_count() > b2.face_count(), b.face_count())
check("open-end chain: the fillet stops at the open rim", float(V[:, 2].min()) > 0.863 - 2e-3, float(V[:, 2].min()))
rim = [e for e in b.edges() if len(e.faces()) == 1]
zs = [float(e.point_at(t)[2]) for e in rim for t in np.linspace(*e.parameter_range(), 9)]
check("open-end chain: the open edges stay on the rim plane", max(abs(z - 0.863) for z in zs) < 2e-3,
      max(abs(z - 0.863) for z in zs))

print("ALL OK" if ok else "SOME FAILED")
if not ok:
    sys.exit(1)
