"""Detail by Zoom in a window (it opens for ~30 s): meshes by size on screen, made by workers; saves, renders and
export dialogs with the full ones; undo; edits of a far body; an import, coarse first:
    python3 tools/run_headless.py tests/test_mesh_detail_gui.py
Screenshots go next to the results (the path is printed)."""
import json, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--detail-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_detail_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--detail-gui", out]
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
    from blender_nurbs import features, history, store

    out = sys.argv[sys.argv.index("--detail-gui") + 1]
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

    from blender_nurbs import meshdetail as md, step_import
    tris = lambda n: len(obj(n).data.polygons)
    step_file = os.path.join(shots, "parts.step")
    longest = [0.0]
    NEAR = 5.5                  # the box fills most of this small window
    md.RETIRE = 2.0
    _tick = md._step

    def timed():
        t = time.perf_counter()
        try:
            return _tick()
        finally:
            longest[0] = max(longest[0], time.perf_counter() - t)
    md._step = timed

    def still(least=0.4):
        """Until the meshes are as wanted."""
        yield least
        for _ in range(200):
            if md.settled() and not (history._dirty or history._deferred or history._drafted):
                return
            yield 0.05
        check("settles", False, (md._want, md._must, md._run["scan"], history._drafted))

    def steps():
        s = ctx.scene.nproto_settings
        s.construction_history = True
        with over():
            bpy.ops.nproto.add_primitive(kind='BOX', width=4.0, depth=3.0, height=2.0)
            ctx.view_layer.objects.active.name = "Box"
            n = len(store.get_brep(obj("Box")).edges())
            bpy.ops.nproto.edge_fillet('EXEC_DEFAULT', True, shape="CIRCULAR", radius=0.4,
                                       inputs=json.dumps([["Box", f"E{i}"] for i in range(n)]))
            r3.view_perspective = 'PERSP'
            r3.view_rotation = Euler((0.95, 0.0, 0.6)).to_quaternion()
            r3.view_location = Vector((0.0, 0.0, 0.0))
            area.spaces.active.clip_end = 1e5
            obj("Box").location = (0.0, 0.0, 0.0)
            bpy.ops.ed.undo_push(message="box")
        full = store.scene_settings()
        size = {}
        for name, d in (("own", NEAR), ("far", 300.0), ("coarse", 12.0), ("own again", NEAR), ("close", 2.0)):
            r3.view_distance = d
            yield from still()
            size[name] = tris("Box"), md._level.get(obj("Box").session_uid), store.made_with(obj("Box"))
            shot("zoom_" + name.replace(" ", "_"))
        check("coarser from far away, finer from near", size["far"][0] < size["coarse"][0] < size["own"][0] < size["close"][0]
              and [size[k][1] for k in ("far", "coarse", "own", "close")] == [0, 1, 2, 3], size)
        check("the same mesh on the way back", size["own"] == size["own again"])
        check("workers made them", md._run["n"] > 0, md._run["n"])
        for d in (NEAR, 300.0, NEAR):
            n0 = md._run["n"]
            r3.view_distance = d
            yield from still()
        check("known meshes are not made again", md._run["n"] == n0, (n0, md._run["n"]))

        # out of view: as it is
        r3.view_location = Vector((500.0, 0.0, 0.0))
        yield from still()
        check("out of view it keeps its mesh", tris("Box") == size["own"][0], tris("Box"))
        r3.view_location = Vector((0.0, 0.0, 0.0))
        r3.view_distance = 300.0
        yield from still()
        far = tris("Box")

        # an edit of a far body, and the ones after it
        check("far again", far == size["far"][0], far)
        with over():
            bpy.ops.ed.undo_push(message="before")
            store._meshes.clear()
            obj("Box").select_set(True)
            features.rebuild(obj("Box"), ctx, force=True)
            direct = tris("Box")
            bpy.ops.ed.undo_push(message="rebuilt")
        yield from still()
        check("a far body is rebuilt with its far mesh at once", direct == far == tris("Box") and not store.waits(obj("Box")),
              (direct, far, tris("Box")))
        r3.view_distance = NEAR
        yield from still()
        move((region.x + region.width // 2, region.y + region.height // 2))
        undo(); yield 0.3
        yield from still()
        check("undo: still as fine as it is seen", tris("Box") == size["own"][0]
              and md.same(store.made_with(obj("Box")), size["own"][2]), (tris("Box"), size["own"]))

        # the object's own detail
        r3.view_distance = 300.0
        yield from still()
        with over():
            for o in ctx.view_layer.objects:
                o.select_set(o.name == "Box")
            ctx.view_layer.objects.active = obj("Box")
            r = bpy.ops.nproto.mesh_detail('EXEC_DEFAULT', True, detail='FINE')
        yield from still()
        fine = tris("Box")
        check("Fine stays fine from far away", 'FINISHED' in r and fine > size["own"][0], fine)
        undo(); yield 0.3
        yield from still()
        check("... undone: Auto, far", obj("Box").nproto_mesh.detail == 'AUTO' and tris("Box") == far,
              (obj("Box").nproto_mesh.detail, tris("Box")))

        # the switch
        ctx.scene.nproto_settings.zoom_detail = False
        yield from still()
        check("Detail by Zoom off: the full mesh", tris("Box") == size["own"][0], tris("Box"))
        ctx.scene.nproto_settings.zoom_detail = True
        yield from still()
        check("... on again: far", tris("Box") == far, tris("Box"))

        # a save
        path = os.path.join(shots, "saved.blend")
        with over():
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
        with bpy.data.libraries.load(path) as (src, dst):
            dst.meshes = list(src.meshes)
        saved = [len(m.polygons) for m in dst.meshes]
        for m in dst.meshes:
            bpy.data.meshes.remove(m)
        check("the file has the full mesh", saved == [size["own"][0]], saved)
        yield from still()
        check("... which stays until the zoom changes", tris("Box") == size["own"][0], tris("Box"))
        r3.view_distance = 12.0
        yield from still()
        r3.view_distance = 300.0
        yield from still()
        check("... then by size again", tris("Box") == far, tris("Box"))

        # an export dialog of Blender's
        with over():
            bpy.ops.wm.obj_export('INVOKE_DEFAULT', filepath=os.path.join(shots, "x.obj"))
        yield 1.5
        check("an export dialog gets the full mesh", tris("Box") == size["own"][0], (tris("Box"), md._run["export"]))
        for w in list(ctx.window_manager.windows):
            for a in w.screen.areas:
                if a.type == 'FILE_BROWSER':
                    with ctx.temp_override(window=w, area=a, region=next(x for x in a.regions if x.type == 'WINDOW')):
                        bpy.ops.file.cancel()
        yield 0.5
        r3.view_distance = 12.0
        yield from still()
        r3.view_distance = 300.0
        yield from still()
        check("... after it by size", tris("Box") == far and md._export_dialog() is None, tris("Box"))

        # F12
        import threading
        seen = []
        def note(*_):
            seen.append((tris("Box"), threading.current_thread() is threading.main_thread()))
        bpy.app.handlers.render_init.append(note)
        cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
        ctx.scene.collection.objects.link(cam)
        ctx.scene.camera = cam
        ctx.scene.render.engine = 'BLENDER_WORKBENCH'
        ctx.scene.render.resolution_x = ctx.scene.render.resolution_y = 64
        t = time.perf_counter()
        with over():
            bpy.ops.render.render('INVOKE_DEFAULT')
        for _ in range(80):
            yield 0.1
            if seen and not bpy.app.is_job_running('RENDER'):
                break
        check("a render gets the full mesh", seen and seen[0][0] == size["own"][0], (seen, f"{time.perf_counter() - t:.1f} s"))
        bpy.app.handlers.render_init.remove(note)
        for w in list(ctx.window_manager.windows)[1:]:
            with ctx.temp_override(window=w):
                bpy.ops.wm.window_close()
        yield 0.5
        ctx.scene.camera = None
        bpy.data.objects.remove(cam)

        # an import: coarse at once, then by size
        r3.view_distance = NEAR
        yield from still()
        with over():
            for k in range(12):
                o = obj("Box").copy()
                o.data = obj("Box").data.copy()
                o.location.x = 5.0 * (k + 1)
                ctx.scene.collection.objects.link(o)
                o.select_set(True)
            ctx.view_layer.update()
            bpy.ops.nproto.export_step('EXEC_DEFAULT', filepath=step_file)
            for o in list(bpy.data.objects):
                bpy.data.objects.remove(o)
            md._cache.clear()
            store._meshes.clear()
            longest[0] = 0.0
            t = time.perf_counter()
            bpy.ops.nproto.import_step('EXEC_DEFAULT', filepath=step_file)
            took = time.perf_counter() - t
        objs = [o for o in bpy.data.objects if store.is_nurbs(o)]
        first = [len(o.data.polygons) for o in objs]
        check("an import is coarse at first", len(objs) == 13 and max(first) < size["own"][0] / 3, (first, f"{took:.2f} s"))
        t = time.perf_counter()
        yield from still()
        near = {o.name: md._level.get(o.session_uid) for o in objs}
        check("... then sharpens by itself", max(len(o.data.polygons) for o in objs) > 2 * max(first)
              and all(md.same(store.made_with(o), md.level_settings(near[o.name], store.body_settings(o)))
                      for o in objs if near[o.name] is not None), (near, f"{time.perf_counter() - t:.2f} s"))
        check("Blender was never held up for long meanwhile", longest[0] < 0.15, f"{longest[0]:.3f} s")
        shot("import")
        spare = lambda: any(x[1] for x in md._run["servers"])
        yield 0.3
        for _ in range(100):
            if not spare():
                break
            yield 0.05
        ready = [(md._text_id(o), store.body_settings(o)) in md._cache for o in objs
                 if md.coarser(store.made_with(o), store.body_settings(o))]
        check("the full meshes a save needs are made meanwhile", ready and all(ready), ready)
        runs, n0 = [], md._run["n"]
        sw = store.swap_mesh
        store.swap_mesh = lambda *a: (runs.append(a[0].name), sw(*a))
        yield 1.5
        check("then nothing keeps meshing", not runs and md._run["n"] == n0, runs)
        store.swap_mesh = sw
        yield 3.5
        check("the workers end when idle", not md._run["servers"] and not bpy.app.timers.is_registered(md._tick))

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
