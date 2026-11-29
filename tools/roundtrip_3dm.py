"""Round trip .3dm files through the add-on: import each file, export what it made.

    blender -b --factory-startup --python tools/roundtrip_3dm.py -- OUT_DIR a.3dm [b.3dm ...]

Each file goes through the same import and export as File > Import / Export >
NURBS (.3dm), in an empty scene, and comes out as OUT_DIR/<name>.rt.3dm in
millimetres, meshes and blocks included. For each file it prints the import report,
what the export wrote and any brep that openNURBS's own check rejected. Then let a
real Rhino compare the pairs:

    python3 tools/rhino_check.py compare a.3dm OUT_DIR/a.rt.3dm

The exit code is 1 when a file failed or an exported brep was invalid.
"""

import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy  # noqa: E402
import blender_nurbs  # noqa: E402

blender_nurbs.register()
from blender_nurbs import rhino_export, rhino_import  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) < 2:
    sys.exit(__doc__)
out_dir, files = os.path.abspath(argv[0]), [os.path.abspath(p) for p in argv[1:]]
os.makedirs(out_dir, exist_ok=True)
ctx = bpy.context


def clear():
    for coll in (bpy.data.objects, bpy.data.collections, bpy.data.meshes, bpy.data.curves):
        for x in list(coll):
            coll.remove(x)


fail = 0
for path in files:
    name = os.path.splitext(os.path.basename(path))[0]
    print("\n==", os.path.basename(path))
    try:
        clear()
        t0 = time.time()
        objs, rep = rhino_import.import_into_scene(ctx, path)
        print("  import (%.1f s): %s" % (time.time() - t0, rhino_import.report_message(rep)[1]))
        ctx.view_layer.update()
        dst = os.path.join(out_dir, name + ".rt.3dm")
        t0 = time.time()
        st = rhino_export.export_3dm(ctx, dst, [o for o in ctx.scene.objects if o.visible_get()],
                                     unit="MM", meshes=True)
        print("  export (%.1f s): %d breps (%d faces), %d curves, %d meshes, %d points, %d blocks, %d instances,"
              " largest edge tolerance %.3g mm -> %s"
              % (time.time() - t0, st["breps"], st["faces"], st["curves"], st["meshes"], st["points"],
                 st["blocks"], st["instances"], st["max_edge_tol"], dst))
        for msg in st["failed"]:
            print("   not exported:", msg)
        for p in st["problems"]:
            print("   INVALID %s: %s" % (p.get("name") or p.get("object"), p.get("log", "").strip().splitlines()[:1]))
        fail |= bool(st["failed"] or st["problems"])
    except Exception:
        traceback.print_exc()
        fail = 1
sys.exit(fail)
