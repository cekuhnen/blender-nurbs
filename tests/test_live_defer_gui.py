"""Live rebuilds during a real drag, with simulated input in a window: G on a
loft's curve (the loft follows the mouse, what is built on it waits for the
release), Ctrl+Z / Ctrl+Shift+Z also in the middle of the wait, and a SubD
cage vertex dragged in Edit Mode (the body without its Trim, then with it):
    blender -b --factory-startup --python tests/test_live_defer_gui.py
The background run writes an empty .blend, starts a GUI Blender with
--enable-event-simulate on it (a window opens for ~25 s), and reads back what
that run found. Screenshots go next to the results (the path is printed)."""
import json, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--defer-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_defer_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--defer-gui", out]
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
    import bmesh
    import numpy as np
    from mathutils import Euler, Vector
    from bpy_extras import view3d_utils
    sys.path.insert(0, ROOT)
    import blender_nurbs
    blender_nurbs.register()
    from blender_nurbs import features, history, store, subd_brep

    out = sys.argv[sys.argv.index("--defer-gui") + 1]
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
        bpy.ops.nproto.loft(inputs=json.dumps([[o.name, r] for o, r in (a, b)]))
        ctx.view_layer.objects.active.name = name
        return obj(name)

    def mesh(n):
        return np.array([v.co for v in obj(n).data.vertices])

    def same(n, P, tol=1e-5):
        Q = mesh(n)
        return len(P) == len(Q) and float(np.abs(P - Q).max()) < tol

    L = ("L1", "L2", "L3")
    snap = lambda: {n: mesh(n) for n in L}
    like = lambda S: [same(n, S[n]) for n in L]
    waits = lambda *ns: [store.waits(obj(n)) for n in ns]

    def select(name):
        for o in ctx.view_layer.objects:
            o.select_set(o.name == name)
        ctx.view_layer.objects.active = obj(name)

    def settled():
        """waits (as a generator) until nothing is left to do"""
        for _ in range(100):
            yield 0.1
            if not (history._dirty or history._deferred or history._drafted or subd_brep.running()):
                return

    def steps():
        history.LIVE_BUDGET = 0.0                     # (these lofts are quick: they would all follow at once)
        with over():
            c = [curve(n, [(x, y, 0.3 * np.sin(y + x)) for y in (0, 1, 2, 3)]) for x, n in enumerate("ABCD")]
            l1 = loft("L1", (c[0], "S0"), (c[1], "S0"))
            l2 = loft("L2", (l1, "V0"), (c[2], "S0"))
            loft("L3", (l2, "V0"), (c[3], "S0"))
            select("A")
            bpy.ops.ed.undo_push(message="setup")
        r3.view_perspective = 'ORTHO'
        r3.view_rotation = Euler((0.9, 0.0, 0.5)).to_quaternion()
        r3.view_location = Vector((1.5, 1.5, 0.0))
        r3.view_distance = 7.0
        yield 1.0
        yield from settled()
        S0 = snap()

        # G: the loft follows the mouse, the others stay until the release
        runs, _run = [], features.rebuild
        def spy(o, *a, **k):
            t = time.perf_counter()
            r = _run(o, *a, **k)
            runs.append((o.name, history._dragging(), time.perf_counter() - t))
            return r
        features.rebuild = spy
        p = wpx((0.0, 1.5, 0.0))
        move(p)
        yield 0.2
        key('G')
        yield 0.1
        check("G runs", history._dragging(), [o.bl_idname for o in win.modal_operators])
        lag = []
        for k in range(1, 16):
            move((p[0] - 6 * k, p[1] + 4 * k))
            yield 0.1
            # the loft's rim lies on the curve as it is now (one timer step behind at most)
            A = obj("A")
            e = np.array(A.matrix_world @ Vector(A.data.splines[0].points[0].co[:3]))
            lag.append(float(np.linalg.norm(mesh("L1") - e, axis=1).min()))
        live = [n for n, d, _ in runs if d]
        step = float(np.linalg.norm(np.array(obj("A").location))) / 15
        check("the loft follows the curve during the drag", live.count("L1") >= 8 and max(lag) < 2.5 * step,
              f"{live.count('L1')} rebuilds in 15 moves, at most {max(lag):.4f} behind (a move: {step:.4f})")
        check("what is built on it waits", set(live) == {"L1"} and like(S0)[1:] == [True, True]
              and waits(*L)[1:] == [1, 1], (set(live), waits(*L)))
        shot("1_dragging")
        t0 = time.perf_counter()
        click()
        for _ in range(60):
            yield 0.02
            if not (history._deferred or history._dirty or history._drafted) and not history._dragging():
                break
        check("let go: the rest is built", waits(*L) == [0, 0, 0] and like(S0) == [False] * 3,
              f"after {time.perf_counter() - t0:.2f} s {waits(*L)}")
        features.rebuild = _run
        S1 = snap()
        shot("2_released")
        check("nothing keeps rebuilding by itself", True)
        n0 = len(runs)
        features.rebuild = spy
        yield 1.2
        check("nothing keeps rebuilding by itself", len(runs) == n0, runs[n0:])
        features.rebuild = _run

        def drag(dx, dy):
            q = tuple(at)
            key('G')
            yield 0.08
            for k in range(1, 5):
                move((q[0] + dx * k / 4, q[1] + dy * k / 4))
                yield 0.05
            click()

        yield from drag(80, 20)
        yield 0.3
        yield from settled()
        S2 = snap()
        check("a second drag", like(S1) == [False] * 3 and waits(*L) == [0, 0, 0])
        undo(); yield 0.4; yield from settled()
        check("Ctrl+Z: every loft as after the first drag", like(S1) == [True] * 3 and waits(*L) == [0, 0, 0], like(S1))
        undo(); yield 0.4; yield from settled()
        check("Ctrl+Z: as before the first", like(S0) == [True] * 3 and waits(*L) == [0, 0, 0], like(S0))
        redo(); yield 0.4; yield from settled()
        check("redo: the first drag", like(S1) == [True] * 3 and waits(*L) == [0, 0, 0], like(S1))
        redo(); yield 0.4; yield from settled()
        check("redo: the second", like(S2) == [True] * 3 and waits(*L) == [0, 0, 0], like(S2))

        # undo steps saved while rebuilds wait: two drags and a Ctrl+Z right after each other
        history.RELEASED, old = 5.0, history.RELEASED
        history.SETTLE, old2 = 5.0, history.SETTLE
        yield from drag(-40, 30)
        yield 0.3
        w = waits(*L)
        with over():
            bpy.ops.ed.undo_push(message="while waiting")
        yield from drag(-40, -50)
        yield 0.3
        undo(); yield 0.3
        wu = waits(*L)
        history.RELEASED, history.SETTLE = old, old2
        history._last_change[0] = 0.0
        yield from settled()
        yield 0.6
        yield from settled()
        good = [obj(n).get(features.PROP_KEY) == features.build_key(obj(n)) for n in L]
        P = snap()
        with over():
            for n in L:
                features.rebuild(obj(n), force=True)
        check("undo to a step saved while rebuilds waited: they are finished after it", w[1:] == [1, 1]
              and all(good) and waits(*L) == [0, 0, 0] and like(P) == [True] * 3, (w, wu, good, waits(*L), like(P)))

        # Esc: everything as it was
        yield 1.0
        yield from settled()
        P = snap()
        q = tuple(at)
        key('G'); yield 0.1
        for k in range(1, 5):
            move((q[0] + 15 * k, q[1])); yield 0.1
        moved = not like(P)[0]
        key('ESC'); yield 0.3
        yield from settled()
        check("Esc during the drag: all as before", moved and like(P) == [True] * 3 and waits(*L) == [0, 0, 0],
              (moved, like(P)))

        # a SubD body with a Trim: a cage vertex dragged in Edit Mode
        with over():
            for o in list(bpy.data.objects):
                bpy.data.objects.remove(o)
            me = bpy.data.meshes.new("Cage"); bm = bmesh.new(); bmesh.ops.create_cube(bm, size=2.0)
            bm.to_mesh(me); bm.free()
            cage = bpy.data.objects.new("Cage", me); ctx.collection.objects.link(cage)
            cage.modifiers.new("Subdivision", 'SUBSURF').levels = 2
            cage.display_type = 'WIRE'
            ctx.view_layer.update()
            subd_brep.convert(ctx, cage, live=True)[0].name = "Body"
            ln = curve("Ln", [(-3, -3, 0.3), (3, -3, 0.3)])
            bpy.ops.nproto.extrude(inputs=json.dumps([["Ln", "S0"]]), distance=6.0, direction="Y")
            cut = ctx.view_layer.objects.active; cut.name = "Cut"
            bpy.ops.nproto.trim(target="Body", cutters=json.dumps([["Cut", "SURF"]]), ref_point=(0, 0, -0.7),
                                normal=(0, 0, 1), action="KEEP")
            cut.hide_set(True); ln.hide_set(True)
            select("Cage")
            bpy.ops.ed.undo_push(message="subd")
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action='DESELECT')
            bm = bmesh.from_edit_mesh(cage.data); bm.verts.ensure_lookup_table()
            v = min(bm.verts, key=lambda v_: (v_.co - Vector((1, -1, -1))).length)
            v.select_set(True); bm.select_flush(True); bmesh.update_edit_mesh(cage.data)
            bpy.ops.ed.undo_push(message="picked")
        ctx.scene.nproto_settings.subd_delay = 0.0     # (read again: undo replaced the scene)
        r3.view_location = Vector((0, 0, 0))
        yield 1.0
        yield from settled()
        top = lambda: float(mesh("Body")[:, 2].max())
        box = lambda: np.concatenate([mesh("Body").min(0), mesh("Body").max(0)])
        z0, B0, text0 = top(), box(), obj("Body")[store.PROP_BREP]
        p = wpx((1, -1, -1))
        move(p); yield 0.2
        key('G'); yield 0.1
        seen, shapes = [], set()
        for k in range(1, 16):
            move((p[0] + 5 * k, p[1] - 5 * k))
            yield 0.1
            seen.append((store.waits(obj("Body"), store.W_PREVIEW) > 0, obj("Body")[store.PROP_BREP] == text0))
            shapes.add(tuple(np.round(box(), 5)))
        check("a cage vertex dragged: the body follows without its Trim, its B-rep untouched",
              sum(a for a, _ in seen) >= 10 and all(b for _, b in seen) and len(shapes) >= 6 and top() > z0 + 0.1,
              f"{len(shapes)} shapes in 15 moves; top {z0:.3f} -> {top():.3f}")
        shot("3_subd_dragging")
        click()
        yield 0.5
        yield from settled()
        check("let go: with the Trim again (still G1 in Edit Mode)", abs(top() - z0) < 1e-3
              and waits("Body") == [store.W_G1] and obj("Body")[store.PROP_BREP] != text0
              and np.abs(box() - B0).max() > 0.05, (top(), waits("Body"), np.abs(box() - B0).max()))
        shot("4_subd_released")
        undo(); yield 0.5
        yield from settled()
        check("Ctrl+Z in Edit Mode: the body as before", np.abs(box() - B0).max() < 2e-3, np.abs(box() - B0).max())
        with over():
            bpy.ops.object.mode_set(mode='OBJECT')
        yield 1.0
        yield from settled()
        yield 1.0
        yield from settled()
        check("out of Edit Mode: G2 with the Trim, nothing waits", waits("Body") == [0] and abs(top() - z0) < 1e-3
              and not history._g1, (waits("Body"), top()))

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
