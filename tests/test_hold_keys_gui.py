"""G / R / S then X / Y / Z typed fast, in a real window with simulated keys:
the add-on's hold keys (tap = Blender's transform, hold = by Points) must give
the same result as Blender's own G / R / S, also when the axis key goes down
before G is up (it used to leak to the 3D view: X = Delete), and holding G
must still start Move by Points.
    blender -b --factory-startup --python tests/test_hold_keys_gui.py
The background run writes an empty .blend, starts a GUI Blender with
--enable-event-simulate on it (a window opens for ~25 s) and compares."""
import json, os, subprocess, sys, tempfile
import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--hold-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_hold_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--hold-gui", out]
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

    def check(name, good, extra=""):
        nonlocal ok
        print(("PASS " if good else "FAIL ") + name, "" if good else extra)
        ok &= bool(good)

    check("the GUI run raised nothing", "error" not in res, res.get("error"))
    for name in [k[len("addon "):] for k in res if k.startswith("addon ")]:
        a, n = res["addon " + name], res["native " + name]
        check(f"{name}: the transform started", a["modal_after_keys"], a)
        check(f"{name}: same result as Blender's own key", a["mat"] == n["mat"] and a["mat"] is not None
              and not a["cube_deleted"] and not a["coll_toggled"], (a, n))
    h = res.get("hold G")
    check("holding G still starts Move by Points", h and any("move" in m.lower() and "nproto" in m.lower()
                                                            for m in h), h)
    print("ALL OK" if ok else "SOME FAILED")
    sys.stdout.flush()
    os._exit(0 if ok else 1)


def gui():
    import traceback
    sys.path.insert(0, ROOT)
    import blender_nurbs
    blender_nurbs.register()
    from blender_nurbs import movetool
    out = sys.argv[sys.argv.index("--hold-gui") + 1]
    res = {}
    ctx = bpy.context
    win = ctx.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == 'VIEW_3D')
    region = next(r for r in area.regions if r.type == 'WINDOW')
    cx, cy = region.x + region.width // 2, region.y + region.height // 2
    at = [cx, cy]

    def ev(k, v, **kw):
        win.event_simulate(k, v, x=at[0], y=at[1], **kw)

    def move(dx, dy):
        for i in range(1, 11):
            win.event_simulate('MOUSEMOVE', 'NOTHING', x=at[0] + dx * i // 10, y=at[1] + dy * i // 10)
        at[0] += dx
        at[1] += dy

    bpy.ops.mesh.primitive_cube_add()

    def case(name, seq, hold=True):
        prefs = movetool.hints._prefs()
        for _km, kmi in movetool._keymaps:
            kmi.active = hold
        cube = bpy.data.objects.get("Cube")
        if cube is None:
            bpy.ops.mesh.primitive_cube_add()
            cube = ctx.active_object
        for o in bpy.data.objects:
            o.select_set(o == cube)
        ctx.view_layer.objects.active = cube
        cube.location = (0, 0, 0)
        cube.rotation_euler = (0, 0, 0.7853981)
        cube.scale = (1, 1, 1)
        hid0 = [c.hide_viewport for c in bpy.data.collections] + [lc.hide_viewport for lc in ctx.view_layer.layer_collection.children]
        n0 = len(bpy.data.objects)
        at[:] = [cx, cy]
        win.event_simulate('MOUSEMOVE', 'NOTHING', x=cx, y=cy)
        yield 0.1
        for item in seq:
            if item == "yield":
                yield 0.05
            elif len(item) == 3:
                ev(item[0], item[1], **item[2])
            else:
                ev(*item)
        yield 0.3
        mods = [o.bl_idname for o in win.modal_operators]
        move(120, 90)
        yield 0.3
        ev('RET', 'PRESS'); ev('RET', 'RELEASE')
        yield 0.4
        mods2 = [o.bl_idname for o in win.modal_operators]
        ev('ESC', 'PRESS'); ev('ESC', 'RELEASE')
        yield 0.3
        alive = "Cube" in bpy.data.objects
        hid1 = [c.hide_viewport for c in bpy.data.collections] + [lc.hide_viewport for lc in ctx.view_layer.layer_collection.children]
        res[name] = {"modal_after_keys": mods, "modal_after_enter": mods2, "cube_deleted": not alive,
                     "mat": [round(v, 3) for row in cube.matrix_world for v in row] if alive else None, "coll_toggled": hid0 != hid1, "objects": len(bpy.data.objects), "before": n0,
                     "hold_pref_found": prefs is not None}

    def steps():
        yield 0.5
        P, R = 'PRESS', 'RELEASE'
        seqs = {
            "G-X rollover": [('G', P), ('X', P), ('G', R), ('X', R)],
            "G-X rollover, X again": [('G', P), ('X', P), ('G', R), ('X', R), "yield", ('X', P), ('X', R)],
            "G-Shift+Z rollover": [('G', P), ('Z', P, {"shift": True}), ('G', R), ('Z', R, {"shift": True})],
            "R-X rollover": [('R', P), ('X', P), ('R', R), ('X', R)],
            "S-Z rollover": [('S', P), ('Z', P), ('S', R), ('Z', R)],
            "G-X tap": [('G', P), ('G', R), ('X', P), ('X', R)],
            "G-1 rollover": [('G', P), ('ONE', P, {"unicode": "1"}), ('G', R), ('ONE', R)],
        }
        try:
            for hold in (True, False):
                for name, seq in seqs.items():
                    seq = [it if it == "yield" else (it[0], it[1], it[2]) if len(it) == 3 else it for it in seq]
                    yield from case(("addon " if hold else "native ") + name, seq, hold)
            # held past the Hold Time: the add-on's Move by Points
            yield from case("hold-probe", [], True)
            res.pop("addon hold-probe", None)
            at[:] = [cx, cy]
            ev('G', 'PRESS')
            yield 0.2 + movetool.hold_ms() / 1000.0
            res["hold G"] = [o.bl_idname for o in win.modal_operators]
            ev('G', 'RELEASE')
            ev('ESC', 'PRESS'); ev('ESC', 'RELEASE')
            yield 0.3
        except Exception:
            res["error"] = traceback.format_exc()
        json.dump(res, open(out, "w"))
        bpy.ops.wm.quit_blender()

    it = steps()

    def tick():
        try:
            return next(it)
        except StopIteration:
            return None
    bpy.app.timers.register(tick, first_interval=1.0)


if GUI:
    gui()
else:
    background()
