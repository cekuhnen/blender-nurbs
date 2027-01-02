"""Trim with simulated input in a real window: the trim is worked out while its regions are previewed, so Enter
only puts the result in place:
    blender -b --factory-startup --python tests/test_trim_gui.py
The background run writes an empty .blend, starts a GUI Blender with --enable-event-simulate on it (a window opens
for ~15 s), and reads back what that run found. Screenshots go next to the results (the path is printed)."""
import json, math, os, subprocess, sys, tempfile, time

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--trim-regions-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_trim_regions_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--trim-regions-gui", out]
    try:
        subprocess.run(cmd, timeout=240, capture_output=True)
    except subprocess.TimeoutExpired:
        print("FAIL the GUI run did not finish in 240 s")
        os._exit(1)
    if not os.path.isfile(out):
        print("FAIL the GUI run wrote no results")
        os._exit(1)
    res = json.load(open(out))
    ok = True
    for name, (good, extra) in res["checks"].items():
        print(("PASS " if good else "FAIL ") + name, extra)
        ok &= bool(good)
    if res.get("error"):
        print("FAIL the GUI run raised\n" + res["error"])
        ok = False
    print("screenshots in", tmp)
    print("ALL OK" if ok else "SOME FAILED")
    sys.stdout.flush()
    os._exit(0 if ok else 1)


def gui():
    import traceback
    import numpy as np
    from mathutils import Euler, Vector
    from bpy_extras import view3d_utils
    sys.path.insert(0, ROOT)
    import blender_nurbs
    blender_nurbs.register()
    from blender_nurbs import draw, features, jobs, store

    out = sys.argv[sys.argv.index("--trim-regions-gui") + 1]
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

    def wpx(P):
        q = view3d_utils.location_3d_to_region_2d(region, r3, Vector(P))
        return int(round(region.x + q[0])), int(round(region.y + q[1]))

    at = [0, 0]

    def move(p):
        for k in (3, 2, 1, 0):
            win.event_simulate('MOUSEMOVE', 'NOTHING', x=p[0] + k, y=p[1] + k)
        at[:] = p

    def key(t):
        win.event_simulate(t, 'PRESS', x=at[0], y=at[1])
        win.event_simulate(t, 'RELEASE', x=at[0], y=at[1])

    def click(p):
        move(p)
        win.event_simulate('LEFTMOUSE', 'PRESS', x=p[0], y=p[1])
        win.event_simulate('LEFTMOUSE', 'RELEASE', x=p[0], y=p[1])

    def shot(name):
        area.tag_redraw()
        with over():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
        with ctx.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.screenshot(filepath=os.path.join(shots, name + ".png"))

    running = lambda: "NPROTO_OT_trim" in [op.bl_idname for op in win.modal_operators]

    def line(name, a, b):
        cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
        sp = cu.splines.new('NURBS'); sp.points.add(1)
        for p, c in zip(sp.points, (a, b)):
            p.co = (*c, 1.0)
        sp.order_u = 2; sp.use_endpoint_u = True
        o = bpy.data.objects.new(name, cu); ctx.collection.objects.link(o)
        return o

    def world_spans(o):
        return [curvejoin.transform_spans(curvejoin.spline_spans(sp), geom.world_matrix(o)) for sp in o.data.splines]

    def walk():
        sent = []
        send0 = jobs._Server.send
        def send(self, jpath):
            with open(jpath) as f:
                sent.append(json.load(f)["op"])
            return send0(self, jpath)
        jobs._Server.send = send
        with over():
            bpy.ops.nproto.add_primitive(kind="PLANE")
        sheet = ctx.view_layer.objects.active
        sheet.scale = (2.0, 2.0, 1.0)
        lo, hi = (np.array(v, float) for v in store.get_brep(sheet).bounding_box())
        ctx.view_layer.update()
        mid = np.array(sheet.matrix_world @ Vector(0.5 * (lo + hi)))
        with over():
            bpy.ops.curve.primitive_nurbs_circle_add(radius=0.4, location=tuple(mid + (0, 0, 0.5)))
        ring = ctx.view_layer.objects.active
        r3.view_perspective = 'ORTHO'
        r3.view_rotation = Euler((0.0, 0.0, 0.0)).to_quaternion()
        r3.view_location = Vector(mid)
        r3.view_distance = 4.0
        with over():
            bpy.ops.object.select_all(action='DESELECT')
            bpy.ops.ed.undo_push(message="setup")
        yield 0.8
        whole = store.get_brep(sheet).area()
        hole = math.pi * 0.16
        inside, outside = wpx(mid), wpx(mid + (0.7, 0.0, 0.0))
        rim = wpx(mid + (0.4, 0.0, 0.5))
        for n, flip_it in ((1, False), (2, True)):
            jobs.forget()
            del sent[:]
            with over():
                bpy.ops.nproto.trim('INVOKE_DEFAULT')
            yield 0.4
            check(f"{n}: Trim runs", running())
            click(outside)
            yield 0.4
            click(rim)
            yield 0.4
            key('RET')
            yield 1.2
            regs = draw.pick_overlay["regions"]
            check(f"{n}: two regions are shown, and the trim has been started", len(regs) == 2 and sent == ["split", "trim"],
                  (len(regs), sent))
            if flip_it:
                click(inside)                 # the disc too: marked keep ...
                yield 0.3
                click(outside)                # ... and the rest discard
                yield 0.5
                check("2: each click starts the trim of the new marks", sent == ["split", "trim", "trim", "trim"], sent)
            shot(f"{n}_regions")
            before = len(sent)
            t = time.perf_counter()
            key('RET')
            while running() and time.perf_counter() - t < 5:
                yield 0.02
            yield 0.3
            a = store.get_brep(sheet).area() * 4.0
            want = hole if flip_it else whole * 4.0 - hole
            check(f"{n}: Enter trims without another job", not running() and len(sent) == before and abs(a - want) < 2e-3,
                  (sent, a, want))
            check(f"{n}: the overlay is gone, the step is in the history", not draw.pick_overlay["regions"]
                  and [e["op"] for e in features.stack(sheet)] == ["trim"], features.stack(sheet))
            with over():
                bpy.ops.ed.undo()
            yield 0.4
            sheet = bpy.data.objects[[o.name for o in bpy.data.objects if store.is_nurbs(o)][0]]
            check(f"{n}: undo gives the whole sheet back", abs(store.get_brep(sheet).area() - whole) < 1e-9)
        with over():
            bpy.ops.nproto.trim('INVOKE_DEFAULT')
        yield 0.3
        click(outside)
        yield 0.3
        click(rim)
        yield 0.3
        jobs.forget()
        key('RET')
        yield 0.8
        key('ESC')
        yield 0.4
        check("Escape ends the tool and the job started", not running() and jobs._ahead[0] is None)

    def runner():
        it = walk()

        def tick():
            try:
                return next(it)
            except StopIteration:
                pass
            except Exception:
                res["error"] = traceback.format_exc()
            json.dump(res, open(out, "w"), default=str)
            bpy.ops.wm.quit_blender()
            return None
        return tick

    bpy.app.timers.register(runner(), first_interval=1.0)


if GUI:
    gui()
else:
    background()
