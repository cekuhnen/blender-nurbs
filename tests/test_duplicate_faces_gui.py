"""Shift+D in Face mode with simulated input in a real window: the picked faces
are copied and the copy follows the mouse; right-click leaves it in place;
with no faces picked Shift+D is Blender's own Duplicate:
    python3 tools/run_headless.py tests/test_duplicate_faces_gui.py
The background run writes an empty .blend, starts a GUI Blender with
--enable-event-simulate on it (a window opens for ~10 s), and reads back what
that run found."""
import json, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--dupfaces-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_dupfaces_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--dupfaces-gui", out]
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
    from blender_nurbs import store, subsel

    out = sys.argv[sys.argv.index("--dupfaces-gui") + 1]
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

    def select(*objs):
        for o in bpy.data.objects:
            o.select_set(False)
        for o in objs:
            o.select_set(True)
        ctx.view_layer.objects.active = objs[0] if objs else None

    def steps():
        with ctx.temp_override(window=win, area=area, region=region):
            bpy.ops.nproto.add_primitive(kind="BOX")
        box = ctx.active_object
        r3 = area.spaces.active.region_3d
        r3.view_perspective = 'ORTHO'
        r3.view_rotation = Vector((0, 0, 1)).to_track_quat('Z', 'Y')
        r3.view_location = Vector((0, 0, 0))
        r3.view_distance = 12.0
        vw.sel_mode = {"FACE"}
        select(box)
        subsel.set_picks(box, "FACE", [0, 1])
        with ctx.temp_override(window=win, area=area, region=region):
            bpy.ops.ed.undo_push(message="test scene")      # (script operators make no undo step)
        yield 0.5

        # Shift+D with faces picked: a copy of those faces, moving with the mouse
        names0 = {o.name for o in bpy.data.objects}
        move(wpx((0, 0, 0)))
        yield 0.2
        key('D', shift=True)
        yield 0.4
        mods = [o.bl_idname for o in win.modal_operators]
        new = [o for o in bpy.data.objects if o.name not in names0]
        check("Shift+D with faces picked: one new object of the two faces",
              len(new) == 1 and store.get_brep(new[0]).face_count() == 2, [o.name for o in new])
        check("the move starts right away", any("translate" in m.lower() for m in mods), mods)
        move(wpx((3, 0, 0)))
        yield 0.3
        click()
        yield 0.4
        cp = new[0] if new else None
        dx = cp.matrix_world.translation.x if cp else 0.0
        check("the copy follows the mouse and stays where it is clicked", cp is not None and dx > 2.0, f"{dx:.3f}")
        check("the body keeps its six faces, where it was",
              store.get_brep(box).face_count() == 6 and box.matrix_world.translation.length < 1e-9)
        cname = cp.name if cp else ""
        key('Z', ctrl=True)
        yield 0.5
        c1 = bpy.data.objects.get(cname)
        check("Ctrl+Z once takes back the move: the copy is on the body again",
              c1 is not None and c1.matrix_world.translation.length < 1e-6,
              tuple(c1.matrix_world.translation) if c1 else "gone")
        key('Z', ctrl=True)
        yield 0.5
        box = next((o for o in bpy.data.objects if store.is_nurbs(o)), None)
        check("Ctrl+Z twice takes back the copy, the body keeps its faces",
              cname not in bpy.data.objects and box is not None and store.get_brep(box).face_count() == 6,
              [o.name for o in bpy.data.objects])

        # right-click during the move: the copy stays on the body
        vw.sel_mode = {"FACE"}
        select(box)
        subsel.set_picks(box, "FACE", [2])
        names1 = {o.name for o in bpy.data.objects}
        move(wpx((0, 0, 0)))
        yield 0.2
        key('D', shift=True)
        yield 0.4
        move(wpx((0, 3, 0)))
        yield 0.3
        click('RIGHTMOUSE')
        yield 0.4
        new = [o for o in bpy.data.objects if o.name not in names1]
        check("right-click cancels the move, the copy stays in place",
              len(new) == 1 and new[0].matrix_world.translation.length < 1e-9
              and store.get_brep(new[0]).face_count() == 1,
              [tuple(o.matrix_world.translation) for o in new])

        # no faces picked: Blender's own Duplicate (the whole body)
        select(box)
        subsel.set_picks(box, "FACE", [])
        names2 = {o.name for o in bpy.data.objects}
        move(wpx((0, 0, 0)))
        yield 0.2
        key('D', shift=True)
        yield 0.4
        key('ESC')
        yield 0.4
        new = [o for o in bpy.data.objects if o.name not in names2]
        check("no faces picked: Shift+D is Blender's Duplicate of the whole body",
              len(new) == 1 and store.is_nurbs(new[0]) and store.get_brep(new[0]).face_count() == 6,
              [o.name for o in new])
        vw.sel_mode = {"BODY"}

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
