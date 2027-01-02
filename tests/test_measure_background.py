"""Many bodies measured in worker processes for the selection readout (measurebg.py): the same numbers as in Blender,
and what happens when a worker dies:
    python3 tools/run_headless.py tests/test_measure_background.py"""
import os, sys, time
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import draw, fileload, measurebg as mb, measureinfo as mi, store

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


ctx = bpy.context
objs = []
for k in range(12):
    bpy.ops.nproto.add_primitive(kind=('CYLINDER', 'BOX', 'SPHERE', 'CONE')[k % 4], radius=0.2 + 0.05 * k)
    o = ctx.active_object
    o.location = k, 0.5 * k, 0.0
    objs.append(o)
for o in objs:
    o.select_set(True)
ctx.view_layer.update()


def run(limit=60.0):
    end = time.monotonic() + limit
    while mb._step() is not None:
        if time.monotonic() > end:
            return False
        time.sleep(0.01)
    return True


def apart(a, b):
    """The largest relative difference of two bodies' measures (centroids: against the size)."""
    if a["solid"] != b["solid"]:
        return 1.0
    d = [abs(a[k] - b[k]) / abs(b[k]) for k in ("area", "volume") if k in b]
    if a["solid"]:
        d.append(float(np.abs(np.subtract(a["centroid"], b["centroid"])).max()) / b["area"] ** 0.5)
    return max(d)


want = mi.gather(ctx)
here = [mb.known(o) for o in objs]                                       # measured in Blender, on its own B-reps
mi._cache.clear()
mb.flush()
check("nothing is known at first", all(mb.known(o) is None for o in objs))
mb.want(objs)
check("the workers finish and end", run() and not mb.busy() and mb._run["dir"] is None)
check("every body is measured", all(mb.known(o) is not None and "error" not in mb.known(o) for o in objs))
# the kernel's numbers depend a little on what was done with a B-rep before (up to some 1e-6 of them, more on Linux
# and Windows): the workers' are those of a B-rep just read, and Blender's within that accuracy
fresh_ = [mi.measures(store.brep_from_text(o[store.PROP_BREP]), mi.ACC) for o in objs]
d = [apart(mb.known(o), f) for o, f in zip(objs, fresh_)]
check("the same numbers as in Blender on a B-rep just read", max(d) < 1e-9, max(d))
d = [apart(mb.known(o), h) for o, h in zip(objs, here)]
check("... and on the one in use, within the kernel's accuracy", max(d) < 2e-5, max(d))
calls = []
orig = mi.measures
mi.measures = lambda *a: calls.append(1) or orig(*a)
got = mi.gather(ctx)
check("the readout takes their numbers, the kernel isn't asked again", not calls
      and len(got["solids"]) == len(want["solids"]) and len(got["sheets"]) == len(want["sheets"])
      and np.allclose(sum(s[0] for s in got["solids"]), sum(mb.known(o).get("volume", 0.0) for o in objs), rtol=1e-12), len(calls))
objs[0].location.x += 2.0
ctx.view_layer.update()
moved = mi.gather(ctx)
check("nor for a body that was moved", not calls and len(moved["solids"]) == len(want["solids"]))
objs[1].scale = 1.0, 2.0, 1.0
ctx.view_layer.update()
mi.gather(ctx)
check("one stretched unevenly is measured as it stands", len(calls) == 1, len(calls))
objs[1].scale = 1.0, 1.0, 1.0
ctx.view_layer.update()
mi.measures = orig

# -- a worker dies, a body is gone -------------------------------------------------------------
from blender_nurbs import jobs
mb.flush()
mb.want(objs)
mb._step()
mb._run["servers"][0][0].proc.kill()
mb._run["servers"][0][0].proc.wait()
check("a worker dies: the others are measured all the same", run()
      and sum("error" in mb.known(o) for o in objs) <= 1 and all(mb.known(o) is not None for o in objs),
      [mb.known(o).get("error") for o in objs if mb.known(o) and "error" in mb.known(o)])
mb.flush()
mb.want(objs)
o = objs.pop()
bpy.data.objects.remove(o)
check("a body deleted meanwhile is left out", run() and len(mb.DONE) == len(objs), len(mb.DONE))
mb.want(objs)
mb.DONE.clear()
mb._step()
fileload.flush()
check("another file: all is dropped", not mb.busy() and not mb.DONE and not draw._edge_state)

# -- more than mi.ASK bodies wait for the button; the eye off: nothing is measured --------------------
class Lay:
    """A layout that notes what is drawn."""
    def __init__(self, out): self.out = out
    def row(self, **k): return Lay(self.out)
    box = column = row
    def label(self, text="", **k): self.out.append(text)
    def prop(self, ob, name, **k): self.out.append(name)
    def operator(self, op, **k): self.out.append(op)


def panel():
    out = []
    mi.draw_panel(Lay(out), ctx)
    return out


def bodies(info):
    return len(info["solids"]) + len(info["sheets"])


def fresh():
    mi._cache.clear(); mi._cost.clear(); mi._seen.clear(); mi._asked.clear(); mb.flush()


calls.clear()
mi.measures = lambda *a: calls.append(1) or orig(*a)
ctx.view_layer.objects.active = objs[1]        # (a box: closed)
ask0, mi.ASK = mi.ASK, 10
fresh()
check("the limit is 50 bodies", ask0 == 50)
info = mi.current(ctx)
check("over the limit: only their number", info.get("ask") == len(objs) == 11 and not calls and not mb._wanted
      and mi.rows(ctx, info)[0][0] == "11 bodies", (info.get("ask"), len(calls), mi.rows(ctx, info)))
p = panel()
check("the panel has the Measure button, and the material", "nproto.measure_selection" in p and "nproto_material" in p and not calls, p)
def copy():
    try:
        return bpy.ops.nproto.measure_copy()
    except RuntimeError:                       # (a warning is no error; an error report raises)
        return None
check("Copy doesn't measure them either", copy() == {'CANCELLED'} and not calls)
check("Measure runs", bpy.ops.nproto.measure_selection() == {'FINISHED'})
info = mi.current(ctx)
check("... and all are measured", not info.get("ask") and bodies(info) == 11 and len(calls) == 11, len(calls))
check("... the panel shows the totals, no button", "nproto.measure_selection" not in panel() and any(" solids" in x for x in panel()), panel())
objs[2].select_set(False)
objs[2].select_set(True)
check("the same bodies aren't asked about again", not mi.current(ctx).get("ask"))
fresh()
objs[0].select_set(False)
calls.clear()
info = mi.current(ctx)
check("at the limit: by itself", not info.get("ask") and bodies(info) == 10 and len(calls) == 10, len(calls))
objs[0].select_set(True)
info = mi.current(ctx)
check("one body more, not measured yet: asks", info.get("ask") == 11 and len(calls) == 10)
mi._asked.add(objs[0].session_uid)
objs[1].scale = 1.0, 2.0, 1.0
ctx.view_layer.update()
mi.current(ctx)
objs[1].scale = 1.0, 3.0, 1.0
ctx.view_layer.update()
check("a stretched body counts as not measured once its shape changes", mi.current(ctx).get("ask") == 11)
objs[1].scale = 1.0, 1.0, 1.0
ctx.view_layer.update()
mi.ASK = ask0

from types import SimpleNamespace
from blender_nurbs import hints, measurefield
fresh()
calls.clear()
prefs0 = hints._prefs
off = SimpleNamespace(selection_readout=False, selection_centroid=False, centroid_style='CROSS')
hints._prefs = lambda: off
mb.want(objs)
mb._step()
check("(bodies are being measured)", mb.busy())
hints._readout_switched(off, ctx)
check("the eye off: the workers end", not mb.busy() and not mb._wanted and mb._step() is None)
p = panel()
check("... the panel measures nothing", mi.current(ctx) is None and not calls and not mb._wanted
      and "Off: nothing is measured" in p and "nproto_material" in p, p)
check("... nor a number field's menu, Copy or Measure", measurefield.selection_values(ctx, "NONE") == []
      and copy() == {'CANCELLED'} and bpy.ops.nproto.measure_selection() == {'CANCELLED'} and not calls)
off.selection_readout = True
check("on again: it measures", bodies(mi.current(ctx)) == 11 and len(calls) == 11 and "Off: nothing is measured" not in panel())
hints._prefs = prefs0
mi.measures = orig
fileload.flush()
check("another file: nobody has asked", not mi._asked)

# -- the batch many bodies' edges share ----------------------------------------------------------
P = [[[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [1.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [0.5, 0.2, 0.0], [1.0, 0.0, 0.0]], []]
from mathutils import Matrix
W = draw._group_points({"edges": P}, Matrix.Translation((1.0, 2.0, 3.0)))
check("a straight edge is one line, a bent one keeps its points", len(W) == 6
      and np.allclose(W[:2], [(1, 2, 3), (2, 2, 3)]) and np.allclose(W[3], (1.5, 2.2, 3)), W.tolist())
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
