"""Mesh to BREP's live stage with simulated input in a real window: the keys of CV Patch Fit and of meshes of
edges change what is previewed, and only when a fit is shown; Enter makes it, Esc leaves the mesh as it was:
    python3 tools/run_headless.py tests/test_mesh_fit_gui.py
The background run writes an empty .blend, starts a GUI Blender with --enable-event-simulate on it (a window opens
for ~10 s), and reads back what that run found."""
import json, math, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--meshfit-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_meshfit_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--meshfit-gui", out]
    try:
        r = subprocess.run(cmd, timeout=240, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        print("FAIL the GUI run did not finish in 240 s")
        os._exit(1)
    if not os.path.isfile(out):
        print("FAIL the GUI run wrote no results\n" + (r.stdout or "")[-3000:] + (r.stderr or "")[-3000:])
        os._exit(1)
    res = json.load(open(out))
    ok = True
    for name, (good, extra) in res["checks"].items():
        print(("PASS " if good else "FAIL ") + name, extra if not good else "")
        ok &= bool(good)
    if res.get("error"):
        print("FAIL the GUI run raised\n" + res["error"])
        ok = False
    print("ALL OK" if ok else "SOME FAILED")
    sys.stdout.flush()
    os._exit(0 if ok else 1)


def gui():
    import traceback
    from mathutils import Vector
    from bpy_extras import view3d_utils
    sys.path.insert(0, ROOT)
    import blender_nurbs
    blender_nurbs.register()
    from blender_nurbs import mesh_brep, store

    out = sys.argv[sys.argv.index("--meshfit-gui") + 1]
    checks = {}
    res = {"checks": checks}

    def check(name, cond, extra=""):
        checks[name] = (bool(cond), str(extra))

    ctx = bpy.context
    win = ctx.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == 'VIEW_3D')
    region = next(r for r in area.regions if r.type == 'WINDOW')
    vw = ctx.window_manager.nproto_view

    def wpx(P):
        q = view3d_utils.location_3d_to_region_2d(region, area.spaces.active.region_3d, Vector(P))
        return int(round(region.x + q[0])), int(round(region.y + q[1]))

    at = [0, 0]

    def move(p):
        for k in (3, 2, 1, 0):
            win.event_simulate('MOUSEMOVE', 'NOTHING', x=p[0] + k, y=p[1] + k)
        at[:] = p

    def key(k, **kw):
        win.event_simulate(k, 'PRESS', x=at[0], y=at[1], **kw)
        win.event_simulate(k, 'RELEASE', x=at[0], y=at[1], **kw)

    def click(button='LEFTMOUSE'):
        win.event_simulate(button, 'PRESS', x=at[0], y=at[1])
        win.event_simulate(button, 'RELEASE', x=at[0], y=at[1])

    def cage(name, nu, nv):
        vs = [(i, j, 3.0 * math.sin(i / 7.0) * math.cos(j / 6.0)) for i in range(nu) for j in range(nv)]
        fs = [(i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1)
              for i in range(nu - 1) for j in range(nv - 1)]
        return link(name, vs, [], fs)

    def link(name, vs, es, fs):
        me = bpy.data.meshes.new(name)
        me.from_pydata(vs, es, fs)
        o = bpy.data.objects.new(name, me)
        ctx.scene.collection.objects.link(o)
        o.modifiers.new("Subdivision", 'SUBSURF').boundary_smooth = 'PRESERVE_CORNERS'
        return o

    def select(o):
        for x in bpy.data.objects:
            x.select_set(x is o)
        ctx.view_layer.objects.active = o

    def start(o):
        select(o)
        with ctx.temp_override(window=win, area=area, region=region):
            bpy.ops.nproto.mesh_to_brep('INVOKE_DEFAULT')

    def running():
        return [m for m in win.modal_operators if m.bl_idname == "NPROTO_OT_mesh_to_brep"]

    def prop(name):
        m = running()
        return getattr(m[0].properties, name) if m else None

    def made():
        return [o for o in bpy.data.objects if store.is_nurbs(o)]

    def net(o):
        """(CVs along u, along v) of a one-face body."""
        d = store._k()[1].surface_cvs(store.get_brep(o).faces()[0].surface())
        return int(d["count_u"]), int(d["count_v"])

    def steps():
        move((region.x + region.width // 2, region.y + region.height // 2))
        g = cage("Cage", 13, 10)
        start(g)
        yield 0.6
        check("the live stage runs and shows one patch", len(running()) == 1 and len(made()) == 1, [o.name for o in made()])
        tol, deg, by = prop("fit_tolerance"), prop("degree_u"), prop("fit_by")
        for k in ('NUMPAD_PLUS', 'T', 'D'):
            key(k)
            yield 0.2
        check("Match SubD: + T D change no fit setting", (prop("fit_tolerance"), prop("degree_u"), prop("fit_by")) == (tol, deg, by),
              (prop("fit_tolerance"), prop("degree_u"), prop("fit_by")))
        key('C')
        yield 0.3
        key('C')
        yield 0.5
        check("C twice: Fit, one patch again", prop("patch_fit") == 'FIT' and len(made()) == 1, prop("patch_fit"))
        key('DOWN_ARROW')
        yield 0.4
        check("Down: twice the tolerance", abs(prop("fit_tolerance") / (2 * tol) - 1) < 1e-5, prop("fit_tolerance"))
        key('D')
        yield 0.4
        check("D: the next degree, both ways", (prop("degree_u"), prop("degree_v")) == (deg + 1, deg + 1), prop("degree_u"))
        key('T')
        yield 0.4
        s0 = prop("spans_u")
        key('NUMPAD_PLUS')
        yield 0.5
        check("T then +: one span more each way", prop("fit_by") == 'SPANS' and (prop("spans_u"), prop("spans_v")) == (s0 + 1, s0 + 1),
              (prop("fit_by"), prop("spans_u"), prop("spans_v")))
        want = deg + 1 + s0 + 1
        key('RET')
        yield 0.5
        check("Enter makes it: one patch, the mesh hidden", not running() and len(made()) == 1 and g.hide_get(),
              (len(running()), [o.name for o in made()], g.hide_get()))
        check("with the degree and spans chosen", net(made()[0]) == (want, want), (net(made()[0]), want))

        for o in made():
            store._discard(o)
        g.hide_set(False)
        start(g)
        yield 0.5
        key('ESC')
        yield 0.4
        check("Esc: nothing made, the cage shown again", not running() and not made() and not g.hide_get()
              and g.display_type == 'TEXTURED', ([o.name for o in made()], g.hide_get(), g.display_type))

        # a mesh of edges: a curve, its fit settings by key in any mode
        e = link("Edges", [(i, math.sin(0.8 * i), 0.2 * i) for i in range(9)], [(i, i + 1) for i in range(8)], [])
        names = {o.name for o in bpy.data.objects}
        start(e)
        yield 0.5
        t0 = prop("fit_tolerance")
        key('NUMPAD_PLUS')
        yield 0.4
        check("edges: the live stage runs, one curve shown", len(running()) == 1,
              ([m.bl_idname for m in win.modal_operators], [(o.name, o.type) for o in bpy.data.objects if o.name not in names]))
        check("edges: + halves the tolerance", t0 and abs(prop("fit_tolerance") / (0.5 * t0) - 1) < 1e-5, prop("fit_tolerance"))
        key('ESC')
        yield 0.4
        check("edges: Esc leaves no curve behind", not running() and {o.name for o in bpy.data.objects} == names
              and not bpy.data.curves and not e.hide_get(), (len(running()), [o.name for o in bpy.data.objects], list(bpy.data.curves)))
        start(e)
        yield 0.5
        key('RET')
        yield 0.5
        new = [o for o in bpy.data.objects if o.name not in names]
        check("edges: Enter makes one curve", not running() and [o.type for o in new] == ['CURVE'], [(o.name, o.type) for o in new])

    it = steps()

    def tick():
        try:
            return next(it)
        except StopIteration:
            pass
        except Exception:
            res["error"] = traceback.format_exc()
        with open(out, "w") as f:
            json.dump(res, f)
        bpy.ops.wm.quit_blender()
        return None

    bpy.app.timers.register(tick, first_interval=1.0)


if GUI:
    gui()
else:
    background()
