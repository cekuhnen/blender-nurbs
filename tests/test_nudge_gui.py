"""Nudge CVs with simulated input in a real window: on a curve in Edit Mode
(pick a CV, pick a reference with R, drag, arrow keys, Project, typed
distances, Cancel) and on a surface's cage (a hull line, a flat face):
    python3 tools/run_headless.py tests/test_nudge_gui.py
The background run writes an empty .blend, starts a GUI Blender with
--enable-event-simulate on it (a window opens for ~15 s), and reads back what
that run found. Screenshots go next to the results (the path is printed)."""
import json, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--nudge-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_nudge_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--nudge-gui", out]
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
    print("screenshots in", tmp)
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
    import numpy as np
    from blender_nurbs import cvnudge, cvref, geom, store

    out = sys.argv[sys.argv.index("--nudge-gui") + 1]
    shots = os.path.dirname(out)
    checks = {}
    res = {"checks": checks}

    def check(name, cond, extra=""):
        checks[name] = (bool(cond), str(extra))

    ctx = bpy.context
    win = ctx.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == 'VIEW_3D')
    region = next(r for r in area.regions if r.type == 'WINDOW')
    over = lambda: ctx.temp_override(window=win, area=area, region=region)
    v = ctx.window_manager.nproto_view

    def wpx(P):
        q = view3d_utils.location_3d_to_region_2d(region, area.spaces.active.region_3d, Vector(P))
        return int(round(region.x + q[0])), int(round(region.y + q[1]))

    at = [0, 0]

    def move(p):
        for k in (3, 2, 1, 0):
            win.event_simulate('MOUSEMOVE', 'NOTHING', x=p[0] + k, y=p[1] + k)
        at[:] = p

    def click(shift=False):
        if shift:
            win.event_simulate('LEFT_SHIFT', 'PRESS', x=at[0], y=at[1])
        win.event_simulate('LEFTMOUSE', 'PRESS', x=at[0], y=at[1], shift=shift)
        win.event_simulate('LEFTMOUSE', 'RELEASE', x=at[0], y=at[1], shift=shift)
        if shift:
            win.event_simulate('LEFT_SHIFT', 'RELEASE', x=at[0], y=at[1])

    def key(k, uni=None, **mods):
        kw = {"unicode": uni} if uni else {}
        win.event_simulate(k, 'PRESS', x=at[0], y=at[1], **kw, **mods)
        win.event_simulate(k, 'RELEASE', x=at[0], y=at[1], **mods)

    def drag(a, b):
        win.event_simulate('LEFTMOUSE', 'PRESS', x=a[0], y=a[1])
        for k in range(1, 9):
            q = (int(a[0] + (b[0] - a[0]) * k / 8), int(a[1] + (b[1] - a[1]) * k / 8))
            win.event_simulate('MOUSEMOVE', 'NOTHING', x=q[0], y=q[1])
            at[:] = q
        win.event_simulate('LEFTMOUSE', 'RELEASE', x=at[0], y=at[1])

    def shot(name):
        area.tag_redraw()
        with over():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
        with ctx.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.screenshot(filepath=os.path.join(shots, name + ".png"))

    def curve(name, pts):
        cu = bpy.data.curves.new(name, 'CURVE')
        cu.dimensions = '3D'
        s = cu.splines.new('NURBS')
        s.points.add(len(pts) - 1)
        for p, c in zip(s.points, pts):
            p.co = (*c, 1.0)
        s.order_u, s.use_endpoint_u = min(4, len(pts)), True
        ob = bpy.data.objects.new(name, cu)
        ctx.scene.collection.objects.link(ob)
        return ob

    def steps():
        import math
        near = lambda a, b, t=1e-5: np.abs(np.asarray(a, float) - np.asarray(b, float)).max() < t
        ob = curve("Edited", [(-4, 0, 0), (-2, 1, 0), (0, 1.5, 0), (2, 1, 0), (4, 0, 0)])
        rail = curve("Rail", [(-4, -3, 0), (4, -1, 0)])
        bow = curve("Bow", [(-4, 3, 0), (-2, 4.5, 0), (2, 4.5, 0), (4, 3, 0)])
        P = lambda: np.array([p.co[:3] for p in ob.data.splines[0].points], float)
        X = P()
        ob.select_set(True)
        ctx.view_layer.objects.active = ob
        r3 = area.spaces.active.region_3d
        r3.view_perspective = 'ORTHO'
        r3.view_rotation = Vector((0, 0, 1)).to_track_quat('Z', 'Y')
        r3.view_location = Vector((0, 0, 0))
        r3.view_distance = 13.0
        with over():
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.curve.select_all(action='DESELECT')
        v.cv_step, v.cv_axis, v.cv_ref_mode, v.cv_sensitivity = 0.1, "N", "PARA", 1.0
        yield 0.5
        move(wpx((0, 0, 0)))
        with over():
            r = bpy.ops.nproto.cv_nudge('INVOKE_DEFAULT')
        check("Nudge starts on a curve in Edit Mode", r == {'RUNNING_MODAL'}, r)
        yield 0.3
        move(wpx(X[2])); click()
        yield 0.3
        check("a click picks the CV", [p.select for p in ob.data.splines[0].points] == [False, False, True, False, False],
              [p.select for p in ob.data.splines[0].points])
        key('UP_ARROW')
        yield 0.3
        check("an arrow key moves it along its normal by the Step", near(np.abs(P()[2] - X[2]), (0, .1, 0)), P()[2] - X[2])
        key('BACK_SPACE')
        yield 0.2
        check("Backspace takes it back", near(P(), X))

        # a straight curve as the reference, Parallel
        u = np.array([8, 2, 0]) / math.sqrt(68)
        key('R')
        yield 0.2
        move(wpx((2, -1.5, 0)))
        yield 0.3
        check("the reference lights up under the mouse", len(cvnudge.overlay["ref_hover"]) > 0)
        shot("1_pick_reference")
        click()
        yield 0.3
        check("R + click: the straight curve is the direction", v.cv_axis == "REF" and cvref.CURRENT.get("kind") == "LINE"
              and near(abs(cvref.CURRENT["d"] @ u), 1), dict(cvref.CURRENT))
        d = cvref.CURRENT.get("d", u)
        drag(wpx(X[2]), wpx(X[2] + 1.5 * u + 0.6 * np.array([-u[1], u[0], 0])))
        yield 0.3
        D = P()[2] - X[2]
        check("a drag moves it parallel to the reference, as far as the mouse went along it", near(np.cross(D, u), 0)
              and abs(D @ u - 1.5) < .05, D)
        key('BACK_SPACE')
        yield 0.2
        # typed, with a unit whose letter is also a tool's key
        key('TWO', "2"); key('M', "m"); key('RET')
        yield 0.3
        check("2m + Enter: typed as a length, M does not switch the mode", near(P()[2], X[2] + 2 * d)
              and v.cv_ref_mode == "PARA", (P()[2] - X[2], v.cv_ref_mode))
        key('BACK_SPACE')
        yield 0.2
        key('M')
        yield 0.2
        check("M: Project", v.cv_ref_mode == "PROJ")
        key('RIGHT_ARROW')
        yield 0.3
        foot = np.array([-4, -3, 0]) + ((X[2] - (-4, -3, 0)) @ u) * u
        check("Project: onto the line, then one Step along it", near(P()[2], foot + .1 * d), P()[2])
        shot("2_project_line")
        key('BACK_SPACE')
        yield 0.2

        # a curve, O
        key('R')
        yield 0.2
        move(wpx((0, 4.125, 0)))
        yield 0.3
        click()
        yield 0.3
        check("a curved one is picked as a curve", cvref.CURRENT.get("kind") == "CURVE", cvref.CURRENT.get("kind"))
        key('O')
        yield 0.3
        check("O puts the CV onto it", near(P()[2], (0, 4.125, 0), 1e-4), P()[2])
        shot("3_onto_curve")
        key('ESC')
        yield 0.3
        check("Esc: everything back, the tool is gone", near(P(), X) and not cvnudge.overlay["on"]
              and "NPROTO_OT_cv_nudge" not in [op.bl_idname for op in win.modal_operators], P())
        with over():
            bpy.ops.object.mode_set(mode='OBJECT')
        for o in (ob, bow):
            bpy.data.objects.remove(o)

        # a surface's cage: a hull line, then a flat face seen at an angle
        _, ext = store._k()
        kn = geom.clamped_uniform_knots(4, 3)
        G = np.array([(2 * i - 3 + .4 * j, 2 * j - 3, .5) for i in range(4) for j in range(4)], float)
        s = store.new_object(ctx, "S", ext.surface_from_cvs(3, 3, [tuple(map(float, g)) for g in G], kn, kn, None))
        s[store.PROP_NATURAL] = 1
        with over():
            bpy.ops.object.select_all(action='DESELECT')
            s.select_set(True)
            ctx.view_layer.objects.active = s
            bpy.ops.nproto.edit_cvs()
        yield 0.5
        with over():
            bpy.ops.nproto.cv_nudge('INVOKE_DEFAULT')
        yield 0.3
        C = lambda: cvnudge.cvs.cage_points(ctx.view_layer.objects.active)
        move(wpx(G[5])); click()
        yield 0.3
        v.cv_ref_mode = "PARA"
        key('R')
        yield 0.2
        move(wpx((G[9] + G[10]) / 2))
        yield 0.3
        click()
        yield 0.3
        w = np.array([.4, 2, 0]) / np.linalg.norm([.4, 2, 0])
        check("cage: a hull line is the direction", cvref.CURRENT.get("label") == "Hull line"
              and near(abs(cvref.CURRENT["d"] @ w), 1), dict(cvref.CURRENT))
        key('UP_ARROW', ctrl=True)
        yield 0.5
        check("cage: ten Steps along it", near(np.abs(np.array(C())[5] - G[5]), np.abs(w)), np.array(C())[5] - G[5])
        shot("4_cage_hull_line")
        key('BACK_SPACE')
        yield 0.3
        key('RET')
        yield 0.3
        with over():
            bpy.ops.nproto.cvs_cancel()
            me = bpy.data.meshes.new("Wedge")
            me.from_pydata([(5, -3, 0), (9, -3, 2), (9, 3, 2), (5, 3, 0)], [], [(0, 1, 2, 3)])
            ctx.scene.collection.objects.link(bpy.data.objects.new("Wedge", me))
            r3.view_distance = 20.0
            ctx.view_layer.objects.active = s
            bpy.ops.nproto.edit_cvs()
        yield 0.5
        with over():
            bpy.ops.nproto.cv_nudge('INVOKE_DEFAULT')
        yield 0.3
        move(wpx(G[5])); click()
        yield 0.2
        key('X')                            # another direction in between: R goes back to the reference,
        yield 0.2
        key('R')
        yield 0.2
        check("R takes the reference up again", v.cv_axis == "REF" and not cvnudge.overlay["ref_hover"])
        key('R')                            # R again picks another one
        yield 0.2
        move(wpx((6.5, 1.1, .75)))
        yield 0.3
        click()
        yield 0.3
        n = np.array([-2, 0, 4]) / math.sqrt(20)
        check("cage: a flat face is a plane", cvref.CURRENT.get("kind") == "PLANE" and near(abs(cvref.CURRENT["d"] @ n), 1),
              dict(cvref.CURRENT))
        drag(wpx(G[5]), wpx(G[5] + np.array([1.0, .5, 0])))
        yield 0.4
        D = np.array(C())[5] - G[5]
        check("a drag moves it in a plane parallel to the face, under the mouse", abs(D @ n) < 1e-5
              and near(D[:2], (1, .5), .06), D)
        shot("5_in_plane")
        key('RET')
        yield 0.4
        with over():
            bpy.ops.nproto.cvs_done()
        yield 0.3
        Y = np.array(ext.surface_cvs(store.get_surfaces(s)[0])["points"], float)
        check("Enter, Done: the surface has it", near(Y[5] - G[5], D, 1e-5) and near(np.delete(Y, 5, 0), np.delete(G, 5, 0)), Y[5])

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
