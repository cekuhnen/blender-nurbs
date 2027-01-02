"""Live rebuilds put off what is built on other results, and show a SubD body
without its steps, until the inputs are still (history.py):
    python3 tools/run_headless.py tests/test_live_defer.py"""
import json, os, sys, tempfile, time
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, history, step_export, store, subd_brep

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
TMP = tempfile.mkdtemp(prefix="nproto_defer_")
ins = lambda *a: json.dumps([[o.name, r] for o, r in a])
obj = lambda n: bpy.data.objects[n]

def clear():
    if ctx.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    for s in (history._dirty, history._deferred, history._drafted, history._g1, history._cost, history._touched,
              history._built, history._results, history._lived, history._held, history._just_built):
        s.clear()
    ctx.scene.nproto_settings.construction_history = True
    ctx.scene.nproto_settings.live_update = True
    ctx.scene.nproto_settings.subd_background = False
    ctx.scene.nproto_settings.subd_delay = 0.0

def curve(name, pts):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new('NURBS'); sp.points.add(len(pts) - 1)
    for p, q in zip(sp.points, pts):
        p.co = (*q, 1.0)
    sp.order_u = min(4, len(pts)); sp.use_endpoint_u = True
    o = bpy.data.objects.new(name, cu); ctx.collection.objects.link(o)
    ctx.view_layer.update()
    return o

def loft(name, a, b):
    assert bpy.ops.nproto.loft(inputs=ins(a, b)) == {'FINISHED'}
    ctx.active_object.name = name
    return ctx.active_object

def chain():
    """curves A B C D; L1 = A-B, L2 = L1's start edge (it moves with A) - C, L3 = L2's - D"""
    clear()
    c = [curve(n, [(x, y, 0.3 * np.sin(y + x)) for y in (0, 1, 2, 3)]) for x, n in enumerate("ABCD")]
    l1 = loft("L1", (c[0], "S0"), (c[1], "S0"))
    l2 = loft("L2", (l1, "V0"), (c[2], "S0"))
    loft("L3", (l2, "V0"), (c[3], "S0"))
    ctx.view_layer.update()
    fresh()

def fresh():
    """the test's own changes so far are no edits"""
    ctx.view_layer.update()
    history._dirty.clear(); history._just_built.clear()

def edit(name, dz):
    obj(name).data.splines[0].points[1].co.z += dz
    ctx.view_layer.update()

rev = lambda n: obj(n)[store.PROP_REV]
waits = lambda *ns: [store.waits(obj(n)) for n in ns]

def still():
    """time passes"""
    history._last_change[0] -= 10.0
    history._last_build[0] -= 10.0

def settle(limit=200):
    """the settle timer until nothing is left; -> how often it ran"""
    for k in range(limit):
        still()
        r = history._settle()
        while subd_brep.running():
            time.sleep(0.01); history._poll()
        if history._dirty:
            history._process(); continue
        if r is None or (history._g1 and r == history.SETTLE):
            return k + 1
    raise RuntimeError("never settles")

def mesh(o):
    return np.array([v.co for v in o.data.vertices])

def same_as_full(*names):
    """Is each object what a full rebuild of everything gives?"""
    had = {n: mesh(obj(n)) for n in names}
    for n in names:
        features.rebuild(obj(n), force=True)
    out = []
    for n, P in had.items():
        Q = mesh(obj(n))
        out.append(float(np.abs(P - Q).max()) if len(P) == len(Q) else f"{len(P)} / {len(Q)} vertices")
    return all(isinstance(x, float) and x < 1e-6 for x in out), out

# --- a chain of lofts
chain()
r = {n: rev(n) for n in ("L1", "L2", "L3")}
edit("A", 0.2)
history._process()
check("the loft on the edited curve is rebuilt at once, what is built on it waits",
      rev("L1") != r["L1"] and rev("L2") == r["L2"] and rev("L3") == r["L3"] and history._deferred == {"L2", "L3"},
      history._deferred)
check("noted on the objects", waits("L1", "L2", "L3") == [store.W_DRAFT, store.W_STALE, store.W_STALE],
      waits("L1", "L2", "L3"))
wait = history._settle()
check("not before the inputs are still", isinstance(wait, float) and 0 < wait <= history.SETTLE
      and rev("L2") == r["L2"], wait)
order = []
_rb = features.rebuild
def spy(o, *a, **k):
    order.append(o.name)
    return _rb(o, *a, **k)
features.rebuild = spy
n = settle()
features.rebuild = _rb
check("then one object per timer call, upstream first", order == ["L2", "L3"] and n == 3, (order, n))
check("settled: nothing waits", not history._deferred and not history._drafted and waits("L1", "L2", "L3") == [0, 0, 0])
check("the settled result is the full rebuild's", *same_as_full("L1", "L2", "L3"))

fresh()
history._cost.update(L2=0.001, L3=0.001)
r = {n: rev(n) for n in ("L1", "L2", "L3")}
edit("A", 0.1); history._process()
check("quick ones follow at once", all(rev(n) != r[n] for n in r) and not history._deferred)
settle()
history._cost.update(L2=0.001, L3=5.0)
r = {n: rev(n) for n in r}
edit("A", 0.1); history._process()
check("a slow one does not", rev("L2") != r["L2"] and rev("L3") == r["L3"] and history._deferred == {"L3"})
history._cost.update(L2=5.0, L3=0.001)
settle()
history._cost.update(L2=5.0, L3=0.001)
r = {n: rev(n) for n in r}
edit("A", 0.1); history._process()
check("nor a quick one behind a slow one (never built on an old input)", rev("L3") == r["L3"]
      and history._deferred == {"L2", "L3"})
half = rev("L2")
still(); history._settle(); still(); history._settle()          # L1's mesh, L2
edit("A", 0.1)                                                    # an edit between the settled rebuilds
check("an edit while it settles comes first", history._settle() == history.RELEASED and rev("L3") == r["L3"]
      and rev("L2") != half)
history._process(); settle()
check("and it ends at the newest input", *same_as_full("L1", "L2", "L3"))

# a loft's own settings change: what is built on it waits; the loft moved with G is an input like any other
fresh(); settle(); history._cost.clear()
r = {n: rev(n) for n in r}
def settings(v):
    h = json.loads(obj("L1")[features.PROP_HIST]); h["params"]["samples"] = v
    obj("L1")[features.PROP_HIST] = json.dumps(h)
    features.edit_rebuild(obj("L1"), ctx)
    ctx.view_layer.update()
settings(30); history._process()
check("a loft's settings change: what is built on it waits", rev("L1") != r["L1"] and rev("L2") == r["L2"] and history._deferred == {"L2", "L3"})
settle()
check("and follows", rev("L2") != r["L2"] and rev("L3") != r["L3"] and waits("L1", "L2", "L3") == [0, 0, 0])
r = {n: rev(n) for n in r}; history._cost.clear()
obj("L1").location.z += 0.1
ctx.view_layer.update(); history._process()
check("the loft is moved: what is directly on it follows at once", rev("L2") != r["L2"] and rev("L3") == r["L3"]
      and history._deferred == {"L3"})
obj("L1").location.z -= 0.1
ctx.view_layer.update(); history._process(); settle()

# moved back before it settled: nothing to rebuild
fresh(); history._cost.clear()
settle()
p = obj("A").data.splines[0].points[1]
z0 = p.co.z
r = {n: rev(n) for n in r}
edit("A", 0.1); history._process()
p.co.z = z0; ctx.view_layer.update(); history._process()
settle()
check("moved back before it settled: the dependents are left as they were", rev("L2") == r["L2"]
      and rev("L3") == r["L3"] and waits("L1", "L2", "L3") == [0, 0, 0])

# --- save and export finish everything, also a change no timer has seen yet
history._cost.clear()
edit("A", 0.1); history._process(); edit("A", 0.1)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(TMP, "a.blend"), copy=True)
check("save: everything built first", not history._deferred and not history._dirty and not history._drafted
      and waits("L1", "L2", "L3") == [0, 0, 0])
check("and it is the full rebuild's", *same_as_full("L1", "L2", "L3"))
fresh(); history._cost.clear()
edit("A", 0.1); history._process()
assert history._deferred
bpy.ops.nproto.export_step(filepath=os.path.join(TMP, "a.step"))
check("STEP export: everything built first", not history._deferred and waits("L1", "L2", "L3") == [0, 0, 0])
check("and it is the full rebuild's", *same_as_full("L1", "L2", "L3"))

# --- Pause Rebuild holds everything; switching it off builds all of it
fresh(); history._cost.clear()
s = ctx.scene.nproto_settings
s.pause_rebuild = True
r = {n: rev(n) for n in r}
edit("A", 0.1); history._process()
check("Pause Rebuild: nothing is built or put off", all(rev(n) == r[n] for n in r) and not history._deferred
      and history.waiting(ctx.scene) == {"L1"})
s.pause_rebuild = False
check("the pause ends: all of it", all(rev(n) != r[n] for n in r) and not history._deferred)
fresh(); history._cost.clear()
edit("A", 0.1); history._process()
s.pause_rebuild = True
settle()
check("what was put off before the pause is still finished", waits("L1", "L2", "L3") == [0, 0, 0])
s.pause_rebuild = False
check("as the full rebuild", *same_as_full("L1", "L2", "L3"))

# --- an operator worked on an object whose rebuild is put off: it is still rebuilt
fresh(); history._cost.clear()
edit("A", 0.1); history._process()
features.mark_built(obj("L2"))
settle()
check("marked as built while it waited: rebuilt all the same", *same_as_full("L1", "L2", "L3"))

# a failing dependent does not block the rest or stay flagged
fresh(); history._cost.clear()
edit("A", 0.1); history._process()
def fails(o, *a, **k):
    if o.name == "L2":
        raise RuntimeError("no")
    return _rb(o, *a, **k)
features.rebuild = fails
n = settle()
features.rebuild = _rb
check("a rebuild that fails once things settled is not tried for ever", n < 6 and waits("L1", "L2", "L3") == [0, 0, 0])

# --- an autosaved file in the middle of an edit (no save handler runs for those)
chain()
edit("A", 0.2); history._process()
assert history._deferred == {"L2", "L3"}
bpy.app.handlers.save_pre.remove(history._on_save)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(TMP, "auto.blend"), copy=True)
bpy.app.handlers.save_pre.append(history._on_save)
bpy.ops.wm.open_mainfile(filepath=os.path.join(TMP, "auto.blend"))
check("opened: the old file's state is gone, the put-off rebuilds are known again",
      history._deferred == {"L2", "L3"} and history._drafted == {"L1"} and not history._cost and not history._touched
      and not history._lived and bpy.app.timers.is_registered(history._settle), history._deferred)
settle()
check("and finished", *same_as_full("L1", "L2", "L3"))
bpy.ops.wm.read_homefile(use_empty=True)
check("File > New: nothing kept", not (history._deferred or history._drafted or history._cost or history._lived
                                        or history._dirty or store.PREVIEWS))

def same_body():
    """Is the SubD body what a conversion from scratch gives? (Local Re-solve keeps the far faces of the last
    solve: equal to the solver's tolerance, not to the bit.)"""
    b = store.get_brep(obj("Body"))
    a0, box0, n0 = b.area(1e-7), np.array(b.bounding_box()), b.face_count()
    subd_brep._LAST.clear()
    features.rebuild(obj("Body"), force=True)
    b = store.get_brep(obj("Body"))
    d = abs(b.area(1e-7) / a0 - 1.0), float(np.abs(np.array(b.bounding_box()) - box0).max())
    return d[0] < 1e-4 and d[1] < 1e-3 and b.face_count() == n0, d

# --- SubD to BREP with a step
import bmesh
def subd():
    clear()
    me = bpy.data.meshes.new("Cage"); bm = bmesh.new(); bmesh.ops.create_cube(bm, size=2.0); bm.to_mesh(me); bm.free()
    cage = bpy.data.objects.new("Cage", me); ctx.collection.objects.link(cage)
    cage.modifiers.new("Subdivision", 'SUBSURF').levels = 2
    ctx.view_layer.update()
    body = subd_brep.convert(ctx, cage, live=True)[0]
    body.name = "Body"
    ln = curve("Ln", [(-3, -3, 0.3), (3, -3, 0.3)])
    bpy.ops.nproto.extrude(inputs=ins((ln, "S0")), distance=6.0, direction="Y")
    cut = ctx.active_object; cut.name = "Cut"
    r_ = bpy.ops.nproto.trim(target="Body", cutters=json.dumps([["Cut", "SURF"]]), ref_point=(0, 0, -0.7),
                             normal=(0, 0, 1), action="KEEP")
    assert r_ == {'FINISHED'} and [e["op"] for e in features.stack(body)] == ["trim"]
    ctx.view_layer.update()
    fresh()

def cage_edit(dz, v=0):
    obj("Cage").data.vertices[v].co.z += dz
    obj("Cage").data.update()
    ctx.view_layer.update()

top = lambda n="Body": float(mesh(obj(n))[:, 2].max())
subd()
cut_top = top()
t0, r0, d0 = obj("Body")[store.PROP_BREP], rev("Body"), obj("Body")[store.PROP_DISP]
cage_edit(-0.4)
history._process()
check("while the cage is edited the body is shown without its Trim", top() > cut_top + 0.1
      and store.waits(obj("Body")) == store.W_STALE | store.W_PREVIEW, (cut_top, top(), waits("Body")))
check("but it IS the last finished one to everything else", obj("Body")[store.PROP_BREP] == t0 and rev("Body") == r0
      and obj("Body")[store.PROP_DISP] == d0 and store.get_brep(obj("Body")).face_count() > 0
      and store.display(obj("Body")) is not store.shown(obj("Body")) and "Body" in history._deferred)
sh = store.shown(obj("Body"))
E = np.vstack([np.array(e) for e in sh["edges"]])
P = mesh(obj("Body"))
check("the preview's edges lie on its mesh", max(np.linalg.norm(P - q, axis=1).min() for q in E) < 0.06
      and len(sh["nets"]) * 4 == len(sh["edges"]))
NP = np.array([p.normal for p in obj("Body").data.polygons]); CP = np.array([p.center for p in obj("Body").data.polygons])
check("the preview faces out", (np.einsum("ij,ij->i", NP, CP) > 0).mean() > 0.99)
cage_edit(0.1); history._process()
settle()
check("settled: with the Trim again, following the cage", abs(top() - cut_top) < 1e-4 and waits("Body") == [0]
      and obj("Body")[store.PROP_BREP] != t0 and not store.PREVIEWS, (top(), waits("Body")))
check("as the full rebuild", *same_body())

# the cage back where it was: the body's own mesh again
fresh()
history._built.clear()
co = obj("Cage").data.vertices[0].co.copy()
t0 = obj("Body")[store.PROP_BREP]
cage_edit(-0.3); history._process()
assert store.waits(obj("Body"), store.W_PREVIEW)
obj("Cage").data.vertices[0].co = co; obj("Cage").data.update(); ctx.view_layer.update()
settle() if not history._dirty else (history._process(), settle())
check("the cage moved back: the trimmed mesh is back", abs(top() - cut_top) < 1e-4 and waits("Body") == [0])

# the cutter moves: the Trim is what matters, so no preview
fresh(); settle()
obj("Cut").location.z -= 0.1
ctx.view_layer.update(); history._process()
check("the Trim's cutter moves: the body is built with its Trim, not shown without", abs(top() - cut_top + 0.1) < 1e-3
      and not store.waits(obj("Body"), store.W_PREVIEW), (top(), waits("Body")))
settle()

# built on the body: waits for the body, never built on the preview
fresh()
sel = obj("Body")
bpy.ops.object.select_all(action='DESELECT'); sel.select_set(True); ctx.view_layer.objects.active = sel
n0 = len(bpy.data.objects)
off = store.new_object_text(ctx, "Off", sel[store.PROP_BREP])
features.record(off, "thicken", [(sel, "")], {"thickness": 0.1})
seen = []
_run0 = features.run
def run_spy(op, inputs, params):
    if op == "thicken":
        seen.append((store.waits(inputs[0][0]), inputs[0][0][store.PROP_BREP]))
    return _run0(op, inputs, params)
features.run = run_spy
history._cost["Off"] = 0.0001
cage_edit(0.2); history._process()
check("built on a body shown as a preview: waits, however quick", not seen and "Off" in history._deferred)
settle()
features.run = _run0
check("then it is built on the finished body", len(seen) >= 1 and all(w & (store.W_STALE | store.W_PREVIEW) == 0
      and t == obj("Body")[store.PROP_BREP] for w, t in seen), [w for w, _ in seen])
bpy.data.objects.remove(off)

# save, export, Bake and Delete History while the preview is shown
for what in ("save", "export", "bake", "delete history"):
    fresh()
    cage_edit(-0.1); history._process()
    was = store.waits(obj("Body"), store.W_PREVIEW)
    bpy.ops.object.select_all(action='DESELECT'); obj("Body").select_set(True)
    ctx.view_layer.objects.active = obj("Body")
    if what == "save":
        f = os.path.join(TMP, "b.blend")
        bpy.ops.wm.save_as_mainfile(filepath=f, copy=True)
        with bpy.data.libraries.load(f) as (src, dst):
            dst.objects = ["Body"]
        z = max(v.co.z for v in dst.objects[0].data.vertices)
        good = store.PROP_WAITS not in dst.objects[0] and abs(z - (cut_top - 0.1)) < 1e-3
        for o in [o for o in bpy.data.objects if not o.users_scene]:
            bpy.data.objects.remove(o)
    elif what == "export":
        f = os.path.join(TMP, "b.step")
        bpy.ops.nproto.export_step(filepath=f, use_selection=True)
        good = os.path.isfile(f)
    elif what == "bake":
        dup = obj("Body").copy(); dup.data = obj("Body").data.copy(); ctx.collection.objects.link(dup)
        dup.name = "Dup"
        bpy.ops.nproto.bake_feature(name="Dup", step=0)
        good = True
    else:
        bpy.ops.nproto.delete_history()
        good = not features.has_history(obj("Body"))
    check(f"{what} while the preview is shown: the trimmed body, finished", was and good and waits("Body") == [0]
          and abs(top() - (cut_top - 0.1)) < 1e-3, (was, good, top(), waits("Body")))

# Edit in G1 with a step: preview, then G1 with the Trim while still in Edit Mode, G2 after it
def deg():
    from blender_nurbs.kernel import load as _kl
    return max(int(_kl().blender_ext.surface_cvs(f.surface())["degree_u"]) for f in store.get_brep(obj("Body")).faces())
for bg in (False, True):
    subd()
    s = ctx.scene.nproto_settings
    s.subd_background = bg
    def pump():
        for _ in range(3000):
            history._process()
            if not subd_brep.running():
                if not history._dirty:
                    return
            time.sleep(0.005); history._poll()
            history._last_change[0] = time.monotonic()
    d0 = deg()
    for o in ctx.view_layer.objects:
        o.select_set(o.name == "Cage")
    obj("Cage").hide_set(False); ctx.view_layer.objects.active = obj("Cage")
    bpy.ops.object.mode_set(mode='EDIT')
    bm = bmesh.from_edit_mesh(obj("Cage").data); bm.verts.ensure_lookup_table(); bm.verts[0].co.z -= 0.3
    bmesh.update_edit_mesh(obj("Cage").data)
    history._dirty.add("Body"); history._touched.add("Cage"); history._last_change[0] = time.monotonic()
    pump()
    w1 = store.waits(obj("Body"))
    settle()
    w2, d1, z1 = store.waits(obj("Body")), deg(), top()
    bpy.ops.object.mode_set(mode='OBJECT'); ctx.view_layer.update()
    settle()
    check(f"Edit in G1 with a Trim (background {bg}): shown without it, then G1 with it, then G2 out of Edit Mode",
          w1 == store.W_STALE | store.W_PREVIEW | store.W_G1 and w2 == store.W_G1 and d1 < d0 and deg() == d0
          and abs(z1 - cut_top) < 1e-3 and abs(top() - cut_top) < 1e-3 and waits("Body") == [0],
          (w1, w2, d0, d1, deg(), z1, top(), waits("Body")))
    check("as the full rebuild", *same_body())

# SubD Wait still holds the preview back too
subd()
ctx.scene.nproto_settings.subd_delay = 0.3
cage_edit(-0.2)
w = history._process()
check("SubD Wait: nothing is shown before the wait is over", isinstance(w, float) and waits("Body") == [0]
      and "Body" in history._dirty)
ctx.scene.nproto_settings.subd_delay = 0.0
history._process(); settle()

print("ALL OK" if ok else "SOME FAILED")
sys.stdout.flush()
if not ok:
    raise SystemExit(1)
