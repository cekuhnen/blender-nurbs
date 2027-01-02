"""A coarse mesh of a solid first, the exact one once things settle, in a window with its timers (a window opens
for ~20 s): after a fillet command, with undo / redo in the middle of the wait, and an orbit during it:
    blender -b --factory-startup --python tests/test_coarse_first_gui.py
Screenshots go next to the results (the path is printed)."""
import json, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--coarse-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_coarse_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--coarse-gui", out]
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
        print(("PASS " if good else "FAIL ") + name, extra)
        ok &= bool(good)
    if res.get("error"):
        print("FAIL the GUI run raised\n" + res["error"])
        ok = False
    for line in (r.stdout or "").splitlines():
        if line.startswith("NURBS") or "Error" in line:
            print("  gui:", line)
    print("screenshots in", tmp)
    print("ALL OK" if ok else "SOME FAILED")
    sys.stdout.flush()
    os._exit(0 if ok else 1)


def gui():
    import time
    import traceback
    import numpy as np
    from mathutils import Euler, Vector
    from bpy_extras import view3d_utils
    sys.path.insert(0, ROOT)
    import blender_nurbs
    blender_nurbs.register()
    from blender_nurbs import features, history, meshdetail, meshkeep, store

    out = sys.argv[sys.argv.index("--coarse-gui") + 1]
    shots = os.path.dirname(out)
    checks = {}
    res = {"checks": checks}

    def check(name, cond, extra=""):
        checks[name] = (bool(cond), str(extra))

    ctx = bpy.context
    win = ctx.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == 'VIEW_3D')
    region = next(r for r in area.regions if r.type == 'WINDOW')
    r3 = area.spaces.active.region_3d
    over = lambda: ctx.temp_override(window=win, area=area, region=region)
    obj = lambda n: bpy.data.objects[n]
    at = [0, 0]

    def wpx(P):
        q = view3d_utils.location_3d_to_region_2d(region, r3, Vector(P))
        return int(round(region.x + q[0])), int(round(region.y + q[1]))

    def move(p):
        win.event_simulate('MOUSEMOVE', 'NOTHING', x=int(p[0]), y=int(p[1]))
        at[:] = [int(p[0]), int(p[1])]

    def key(t, **mod):
        win.event_simulate(t, 'PRESS', x=at[0], y=at[1], **mod)
        win.event_simulate(t, 'RELEASE', x=at[0], y=at[1], **mod)

    def click():
        win.event_simulate('LEFTMOUSE', 'PRESS', x=at[0], y=at[1])
        win.event_simulate('LEFTMOUSE', 'RELEASE', x=at[0], y=at[1])

    CMD = {"oskey": True} if sys.platform == "darwin" else {"ctrl": True}
    undo = lambda: key('Z', **CMD)
    redo = lambda: key('Z', shift=True, **CMD)

    def shot(name):
        area.tag_redraw()
        with over():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
        with ctx.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.screenshot(filepath=os.path.join(shots, name + ".png"))

    tris = lambda n: len(obj(n).data.polygons)
    waits = lambda n: store.waits(obj(n), store.W_DRAFT)

    def settled():
        for _ in range(100):
            yield 0.1
            if not (history._dirty or history._deferred or history._drafted) and meshdetail.settled():
                return

    def steps():
        ctx.scene.nproto_settings.construction_history = True
        with over():
            bpy.ops.nproto.add_primitive(kind='BOX', width=4.0, depth=3.0, height=2.0)
            ctx.view_layer.objects.active.name = "Box"
            r3.view_perspective = 'ORTHO'
            r3.view_rotation = Euler((0.95, 0.0, 0.6)).to_quaternion()
            r3.view_location = Vector(np.array([o for o in obj("Box").bound_box]).mean(axis=0))
            r3.view_distance = 5.0      # (large enough on screen for its full mesh: meshdetail)
            bpy.ops.ed.undo_push(message="box")
        yield 0.6
        yield from settled()
        flat = tris("Box")
        check("a box is meshed exactly at once", waits("Box") == 0 and not history._drafted, flat)
        n = len(store.get_brep(obj("Box")).edges())
        with over():
            t = time.perf_counter()
            r = bpy.ops.nproto.edge_fillet('EXEC_DEFAULT', True, shape="CIRCULAR", radius=0.4,
                                               inputs=json.dumps([["Box", f"E{i}"] for i in range(n)]))
            took = time.perf_counter() - t
        coarse = tris("Box")
        rev = obj("Box")[store.PROP_REV]
        check("a fillet shows a coarse mesh first", 'FINISHED' in r and waits("Box") and coarse > flat / 50,
              (r, coarse, f"{took:.2f} s"))
        shot("1_coarse")
        t0 = time.perf_counter()
        yield from settled()
        full = tris("Box")
        check("the exact mesh follows by itself", not waits("Box") and full > 2 * coarse
              and obj("Box")[store.PROP_REV] == rev, (coarse, full, f"after {time.perf_counter() - t0:.2f} s"))
        shot("2_exact")
        runs, _wm = [], store.write_mesh
        def spy(o, *a, **k):
            runs.append(o.name)
            return _wm(o, *a, **k)
        store.write_mesh = spy
        yield 1.5
        check("... once: nothing keeps meshing", not runs and tris("Box") == full, runs)
        store.write_mesh = _wm

        move((region.x + region.width // 2, region.y + region.height // 2))
        undo(); yield 0.4
        yield from settled()
        check("Ctrl+Z: the box", tris("Box") == flat and store.get_brep(obj("Box")).face_count() == 6
              and not waits("Box"), tris("Box"))
        redo()
        for _ in range(20):
            yield 0.02
            if store.get_brep(obj("Box")).face_count() > 6:
                break
        yield from settled()
        check("Ctrl+Shift+Z: the fillet, its exact mesh again", tris("Box") == full and not waits("Box"),
              (tris("Box"), full))

        # an undo step made while the coarse mesh shows
        with over():
            bpy.ops.ed.undo_push(message="a")
            store._meshes.clear()               # (a remembered exact mesh would show at once)
            meshkeep._bodies.clear()
            features.rebuild(obj("Box"), ctx, force=True)
            first = waits("Box")
            bpy.ops.ed.undo_push(message="rebuilt")
            obj("Box").location.x = 1.0
            bpy.ops.ed.undo_push(message="moved")
        check("a body known to take long: coarse at once", first and tris("Box") == coarse, tris("Box"))
        undo(); yield 0.1
        yield from settled()
        check("Ctrl+Z to a step holding the coarse mesh: the exact one follows", tris("Box") == full
              and not waits("Box") and abs(obj("Box").location.x) < 1e-6, (tris("Box"), obj("Box").location.x))

        # changes one after another: only the last is meshed exactly
        runs.clear()
        store.write_mesh = spy
        _wk, exact = store._write_kernel_mesh, []
        def spy2(o, b, c, a, e, m, draft):
            exact.append(not draft)
            return _wk(o, b, c, a, e, m, draft)
        store._write_kernel_mesh = spy2
        _sw = store.swap_mesh                   # (the exact one comes from meshdetail: a worker's, or kept)
        def spy3(o, e, s):
            exact.append(True)
            return _sw(o, e, s)
        store.swap_mesh = spy3
        for k in range(5):
            store._meshes.clear()
            meshkeep._bodies.clear()
            with over():
                features.rebuild(obj("Box"), ctx, force=True)
            yield 0.15
        yield from settled()
        store.write_mesh, store._write_kernel_mesh, store.swap_mesh = _wm, _wk, _sw
        check("five changes in a row: one exact mesh", exact.count(True) == 1 and exact.count(False) == 5
              and tris("Box") == full, exact)

    g = steps()

    def tick():
        try:
            return next(g)
        except StopIteration:
            pass
        except Exception:
            res["error"] = traceback.format_exc()
        json.dump(res, open(out, "w"), indent=1, default=str)
        bpy.ops.wm.quit_blender()
        return None

    bpy.app.timers.register(tick, first_interval=1.0)


if GUI:
    gui()
else:
    background()
