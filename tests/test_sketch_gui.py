"""Constrained Sketch with simulated input in a real window (Top view):
Constrain with nothing selected starts an empty sketch; Draw Line (Polyline,
Ctrl on the grid) draws a rectangle into it from the sketch's origin, and
its snaps are kept as relations (on the origin, horizontal, vertical); the
header counts the freedoms. The Sketch tool drags a corner (the rectangle
stays one), makes two sides Equal, and a Linear dimension placed with
Annotate drives it: its label is clicked, 5 typed, the square is 5 m.
Ctrl-click turns it into a reference and back; a Horizontal put on an
upright side conflicts (red, the relation to remove marked) and a click on
its glyph removes it; a click on the Equal glyph removes that. Constrain
again switches the sketch off: the curves stay.
A wavy free-form curve and a line: T with the curve clicked in a valley
makes the line touch it there, K with it clicked at an inflection lays the
line along it there. Reference with T on a tilted tube gives its section,
with S its silhouette.
    python3 tools/run_headless.py tests/test_sketch_gui.py
The background run writes an empty .blend, starts a GUI Blender with
--enable-event-simulate on it, and reads back what that run found."""
import json, math, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--sketch-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_sketch_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--sketch-gui", out]
    try:
        r = subprocess.run(cmd, timeout=300, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        print("FAIL the GUI run did not finish in 300 s")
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
    errs = [ln for ln in (r.stdout or "").splitlines() + (r.stderr or "").splitlines()
            if "NURBS sketch" in ln or "NURBS annotation" in ln or "Traceback" in ln or "Error:" in ln]
    if errs:
        print("FAIL errors while drawing:\n" + "\n".join(errs[:10]))
        ok = False
    print("screenshots in", tmp)
    print("ALL OK" if ok else "SOME FAILED")
    sys.stdout.flush()
    os._exit(0 if ok else 1)


def gui():
    import traceback
    import numpy as np
    from mathutils import Quaternion, Vector
    from bpy_extras import view3d_utils
    sys.path.insert(0, ROOT)
    import blender_nurbs
    blender_nurbs.register()
    from blender_nurbs import annotate as an, measurepin as pn, sketch as sko, sketchui as su

    out = sys.argv[sys.argv.index("--sketch-gui") + 1]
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
    r3 = area.spaces.active.region_3d

    def wpx(P):
        q = view3d_utils.location_3d_to_region_2d(region, r3, Vector(P))
        return int(round(region.x + q[0])), int(round(region.y + q[1]))

    at = [0, 0]

    def move(p, **mod):
        for k in (3, 2, 1, 0):
            win.event_simulate('MOUSEMOVE', 'NOTHING', x=p[0] + k, y=p[1] + k, **mod)
        at[:] = p

    def key(t, **mod):
        win.event_simulate(t, 'PRESS', x=at[0], y=at[1], **mod)
        win.event_simulate(t, 'RELEASE', x=at[0], y=at[1], **mod)

    def click(**mod):
        win.event_simulate('LEFTMOUSE', 'PRESS', x=at[0], y=at[1], **mod)
        win.event_simulate('LEFTMOUSE', 'RELEASE', x=at[0], y=at[1], **mod)

    def shot(name):
        area.tag_redraw()
        with over():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
        with ctx.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.screenshot(filepath=os.path.join(shots, name + ".png"))

    def running(idname):
        return any(op.bl_idname == idname for op in win.modal_operators)

    def label_px(p):
        h = an.HITS.get(pn._data(p)["id"])
        if h is None:
            return None
        return int(round(region.x + 0.5 * (h[1] + h[3]))), int(round(region.y + 0.5 * (h[2] + h[4])))

    def glyph_px(rid):
        for r, x0, y0, x1, y1 in su.GLYPHS.get(region.as_pointer(), []):
            if r == rid:
                return int(round(region.x + 0.5 * (x0 + x1))), int(round(region.y + 0.5 * (y0 + y1)))
        return None

    def sk_():
        return sko.load(ctx.view_layer.objects.active)

    def corners():
        sk = sk_()
        return sorted({(round(p[0], 6), round(p[1], 6)) for p in sk.points.values()})

    def rels(kind=None):
        return [r for r in sk_().relations if kind is None or r["t"] == kind]

    def line_between(a, b):
        """The sketch line whose ends are at the (u, v) points a and b."""
        sk = sk_()
        for cid, c in sk.curves.items():
            e = {tuple(np.round(sk.pos(p), 6)) for p in c["p"]}
            if e == {tuple(np.round(a, 6)), tuple(np.round(b, 6))}:
                return cid
        return None

    def steps_gen():
        r3.view_perspective = 'ORTHO'
        r3.view_rotation = Quaternion((1, 0, 0, 0))            # Top
        r3.view_location = Vector((2.0, 1.5, 0.0))
        r3.view_distance = 12.0
        yield 0.5

        # --- Constrain with nothing selected: an empty sketch on the work plane ------------------------
        move(wpx((2, 1, 0)))
        with over():
            r = bpy.ops.nproto.sketch_constrain()
        yield 0.3
        S = ctx.view_layer.objects.active
        check("Constrain on nothing: an empty sketch, active and selected", r == {'FINISHED'} and S is not None
              and sko.is_sketch(S) and S.select_get() and su.current(ctx) is S and len(S.data.splines) == 0,
              S and S.name)

        # --- Draw Line into it: a rectangle from the origin, Ctrl on the grid ---------------------------
        with over():
            bpy.ops.nproto.draw_line('INVOKE_DEFAULT', polyline=True)
        yield 0.3
        check("Draw Line runs", running("NPROTO_OT_draw_line"))
        move(wpx((0.03, 0.02, 0))); yield 0.3               # near the sketch's origin: it snaps
        click(); yield 0.3
        for P in ((3, 0, 0), (3, 2, 0), (0, 2, 0)):
            move(wpx(P), ctrl=True); yield 0.2
            click(ctrl=True); yield 0.2
        move(wpx((0.03, 0.02, 0))); yield 0.3
        click(); yield 0.3                                    # on the first point: closed
        key('RET'); yield 0.5
        check("... and ends", not running("NPROTO_OT_draw_line"))
        S = ctx.view_layer.objects.active
        check("the rectangle went into the sketch: one object, one closed spline of 4 points",
              len(bpy.data.objects) == 1 and sko.is_sketch(S) and len(S.data.splines) == 1
              and len(S.data.splines[0].points) == 4 and S.data.splines[0].use_cyclic_u,
              ([o.name for o in bpy.data.objects], [len(s.points) for s in S.data.splines]))
        check("... exactly 3 x 2 from the origin", corners() == [(0, 0), (0, 2), (3, 0), (3, 2)], corners())
        kinds = sorted(r["t"] for r in rels())
        check("its snaps kept: on the origin, 2 horizontal, 2 vertical",
              kinds == ["coincident", "horizontal", "horizontal", "vertical", "vertical"]
              and any(r["on"][1] == "O" for r in rels("coincident")), kinds)
        check("2 freedoms left (width, height)", su.status(S)[0] == "2 DOF", su.status(S))
        area.tag_redraw(); yield 0.5
        shot("1_rectangle")
        check("glyphs are on screen", sorted(g[0] for g in su.GLYPHS.get(region.as_pointer(), [])) == sorted(r["id"] for r in rels()),
              su.GLYPHS.get(region.as_pointer()))

        # --- the Sketch tool: drag a corner ---------------------------------------------------------------
        move(wpx((1.5, 1, 0)))
        with over():
            bpy.ops.nproto.sketch_edit('INVOKE_DEFAULT')
        yield 0.3
        check("the Sketch tool runs", running("NPROTO_OT_sketch_edit"))
        q = wpx((3, 2, 0))
        move(q); yield 0.2
        check("hover: the corner", su._tool["hover"] is not None and su._tool["hover"][0] == "point", su._tool["hover"])
        win.event_simulate('LEFTMOUSE', 'PRESS', x=q[0], y=q[1]); yield 0.2
        for P in ((3.4, 2.3, 0), (3.8, 2.8, 0), (4, 3, 0)):
            move(wpx(P)); yield 0.15
        win.event_simulate('LEFTMOUSE', 'RELEASE', x=at[0], y=at[1]); yield 0.3
        c = np.array(corners())
        tgt = np.array(view3d_utils.region_2d_to_location_3d(region, r3, (at[0] - region.x, at[1] - region.y),
                                                             Vector((0, 0, 0))))[:2]
        check("dragged: the corner is under the mouse, still a rectangle from the origin",
              abs(c[:, 0].max() - tgt[0]) < 1e-6 and abs(c[:, 1].max() - tgt[1]) < 1e-6
              and len({round(x, 6) for x in c[:, 0]}) == 2 and len({round(y, 6) for y in c[:, 1]}) == 2
              and abs(c.min()) < 1e-9, (c.tolist(), tgt.tolist()))
        W, H = float(c[:, 0].max()), float(c[:, 1].max())

        # --- pick two sides, E: equal ---------------------------------------------------------------------
        bottom, left = line_between((0, 0), (W, 0)), line_between((0, 0), (0, H))
        move(wpx((0.6 * W, 0, 0))); yield 0.2
        click(); yield 0.2
        move(wpx((0, 0.6 * H, 0))); yield 0.2
        click(); yield 0.2
        check("two sides picked", sorted(su._tool["picks"]) == sorted([("curve", bottom), ("curve", left)]), su._tool["picks"])
        key('E'); yield 0.3
        c = np.array(corners())
        check("E: a square, 1 freedom", len(rels("equal")) == 1 and abs(c[:, 0].max() - c[:, 1].max()) < 1e-9
              and su.status(S)[0] == "1 DOF", (c.tolist(), su.status(S)))
        key('ESC'); yield 0.3
        check("Esc ends the tool", not running("NPROTO_OT_sketch_edit"))

        # --- a Linear dimension with Annotate: it drives -----------------------------------------------------
        W = float(np.array(corners())[:, 0].max())
        move(wpx((0.5 * W, 0.5 * W, 0)))
        with over():
            bpy.ops.nproto.annotate('INVOKE_DEFAULT', kind='LINEAR')
        yield 0.3
        for P in ((0, 0, 0), (W, 0, 0)):
            move(wpx(P)); yield 0.25
            click(); yield 0.25
        move(wpx((0.5 * W, -0.8, 0))); yield 0.3
        click(); yield 0.3
        key('ESC'); yield 0.3
        ps = list(ctx.scene.nproto_pins)
        d = pn._data(ps[-1]) if ps else {}
        check("Linear across the bottom: D1 drives the sketch", len(ps) == 1 and d.get("drive") is not None
              and su.drive_of(d) is not None and len(rels("distance")) == 1, (len(ps), d, su.bind(ctx.scene, ps[-1]) if ps else None))
        check("... which is fully defined", su.status(S)[0] == "Fully defined", su.status(S))
        area.tag_redraw(); yield 0.5
        shot("2_dimension")

        # --- click the dimension in the Sketch tool, type 5 -----------------------------------------------------
        with over():
            bpy.ops.nproto.sketch_edit('INVOKE_DEFAULT')
        yield 0.3
        area.tag_redraw(); yield 0.4
        q = label_px(ps[-1])
        check("D1's label is on screen", q is not None, q)
        if q is not None:
            move(q); yield 0.3
            check("hover: the dimension", su._tool["hover"] == ("pin", d["id"]), su._tool["hover"])
            click(); yield 0.3
            check("a click on it: typing", su._tool["typing"] is not None, su._tool["typing"])
            win.event_simulate('FIVE', 'PRESS', x=at[0], y=at[1], unicode="5")
            win.event_simulate('FIVE', 'RELEASE', x=at[0], y=at[1])
            yield 0.2
            area.tag_redraw(); yield 0.3
            shot("3_typing")
            key('RET'); yield 0.4
            c = np.array(corners())
            check("typed 5: the square is 5 x 5 from the origin", corners() == [(0, 0), (0, 5), (5, 0), (5, 5)], corners())
            check("... and D1 reads 5 m", pn.text(ctx, ps[-1])[0] == "5 m", pn.text(ctx, ps[-1]))
            sp = S.data.splines[0]
            check("... the spline too", sorted((round(p.co[0], 5), round(p.co[1], 5)) for p in sp.points)
                  == [(0, 0), (0, 5), (5, 0), (5, 5)], [tuple(p.co)[:2] for p in sp.points])
            # Ctrl-click: a reference, and back
            area.tag_redraw(); yield 0.4
            q = label_px(ps[-1])
            move(q); yield 0.3
            click(ctrl=True); yield 0.3
            check("Ctrl-click: a reference dimension, 1 freedom again", su.drive_of(pn._data(ps[-1])) is None
                  and not rels("distance") and su.status(S)[0] == "1 DOF", su.status(S))
            area.tag_redraw(); yield 0.4
            click(ctrl=True); yield 0.3
            check("Ctrl-click again: driving", su.drive_of(pn._data(ps[-1])) is not None
                  and su.status(S)[0] == "Fully defined", su.status(S))

        # --- a relation that conflicts: Horizontal on an upright side ------------------------------------------
        left = line_between((0, 0), (0, 5))
        move(wpx((0, 3.4, 0))); yield 0.2
        click(); yield 0.2
        key('H'); yield 0.4
        rep = su.reading(S)["rep"]
        bad = rep["suggest"]
        check("H on an upright side: conflict, the new relation is the one to remove",
              su.status(S)[0] == "Conflict" and bad is not None and sk_().relation(bad)["t"] == "horizontal"
              and corners() == [(0, 0), (0, 5), (5, 0), (5, 5)], (su.status(S), rep["conflicting"], rep["unsolved"], bad))
        area.tag_redraw(); yield 0.5
        shot("4_conflict")
        q = glyph_px(bad)
        check("its glyph is on screen", q is not None, su.GLYPHS.get(region.as_pointer()))
        if q is not None:
            move(q); yield 0.3
            check("hover: the glyph", su._tool["hover"] == ("glyph", bad), su._tool["hover"])
            click(); yield 0.4
            check("a click on the glyph removes it: fully defined again", su.status(S)[0] == "Fully defined"
                  and len(rels("horizontal")) == 2, su.status(S))
        # the Equal glyph
        area.tag_redraw(); yield 0.4
        eq = rels("equal")[0]["id"]
        q = glyph_px(eq)
        if q is not None:
            move(q); yield 0.3
            click(); yield 0.4
        check("a click on the = glyph: Equal is gone, 1 freedom", not rels("equal") and su.status(S)[0] == "1 DOF",
              (q, su.status(S)))
        # drag the top side up: the width stays 5 (the dimension), the height follows
        q = wpx((2.5, 5, 0))
        move(q); yield 0.2
        win.event_simulate('LEFTMOUSE', 'PRESS', x=q[0], y=q[1]); yield 0.2
        for P in ((2.5, 4.5, 0), (2.5, 4, 0), (2.6, 3, 0)):
            move(wpx(P)); yield 0.15
        win.event_simulate('LEFTMOUSE', 'RELEASE', x=at[0], y=at[1]); yield 0.3
        c = np.array(corners())
        check("the top side dragged down: 5 wide still, about 3 high", abs(c[:, 0].max() - 5) < 1e-9
              and abs(c[:, 1].max() - 3) < 0.05 and abs(c.min()) < 1e-9, c.tolist())
        area.tag_redraw(); yield 0.5
        shot("5_dragged")
        key('ESC'); yield 0.3
        check("Esc ends the tool again", not running("NPROTO_OT_sketch_edit"))

        # --- undo steps back through the drag -------------------------------------------------------------------
        with over():
            bpy.ops.ed.undo()
        yield 0.4
        S = ctx.view_layer.objects.active
        check("Ctrl+Z: the drag is undone (5 x 5 again)", S is not None and sko.is_sketch(S)
              and corners() == [(0, 0), (0, 5), (5, 0), (5, 5)], S and corners())

        # --- Edit Mode: G on a corner, the sketch solves while it moves ------------------------------------------------
        with over():
            bpy.ops.object.mode_set(mode='EDIT')
        yield 0.3
        for q_ in S.data.splines[0].points:
            q_.select = abs(q_.co[0] - 5.0) < 1e-4 and abs(q_.co[1] - 5.0) < 1e-4
        move(wpx((5, 5, 0))); yield 0.3
        key('G'); yield 0.3
        mid_ok = None
        for P in ((5.2, 4.6, 0), (5.4, 4.0, 0), (5.5, 3.5, 0)):
            move(wpx(P)); yield 0.2
            if P[1] == 4.0:                             # half way: the neighbours are with it already
                co = sorted((round(q_.co[0], 4), round(q_.co[1], 4)) for q_ in S.data.splines[0].points)
                mid_ok = co[1][1] == co[3][1] and abs(co[3][1] - 4.0) < 0.05 and co[3][0] == 5.0
        check("Edit Mode, G on a corner: while it moves the top side comes along and the width stays 5 (D1 drives)", mid_ok)
        area.tag_redraw(); yield 0.3
        shot("5b_edit_drag")
        click(); yield 0.4
        co = sorted((round(q_.co[0], 4), round(q_.co[1], 4)) for q_ in S.data.splines[0].points)
        check("... dropped: 5 wide, about 3.5 high, a rectangle from the origin",
              co[0] == (0.0, 0.0) and co[3][0] == 5.0 and abs(co[3][1] - 3.5) < 0.05 and co[1] == (0.0, co[3][1])
              and co[2] == (5.0, 0.0), co)
        check("... the header reads the sketch in Edit Mode", su.editing(ctx) is S and su.status(S)[0] == "1 DOF", su.status(S))
        with over():
            bpy.ops.object.mode_set(mode='OBJECT')
        yield 0.3
        check("back in Object Mode: the record is where the points are", abs(np.array(corners())[:, 1].max() - co[3][1]) < 1e-4, corners())

        # --- Reference: another object's line held in the sketch ------------------------------------------------------
        cu = bpy.data.curves.new("post", 'CURVE')
        cu.dimensions = '3D'
        sp_ = cu.splines.new('POLY')
        sp_.points.add(1)
        sp_.points[0].co, sp_.points[1].co = (0, 0, 0, 1), (0, 4, 0, 1)
        post = bpy.data.objects.new("post", cu)
        ctx.collection.objects.link(post)
        post.location = (7.0, 0.0, 0.0)
        yield 0.4
        with over():
            bpy.ops.nproto.sketch_reference('INVOKE_DEFAULT')
        yield 0.3
        check("the Reference tool runs", running("NPROTO_OT_sketch_reference"))
        move(wpx((7, 2.3, 0))); yield 0.4
        area.tag_redraw(); yield 0.3
        shot("5c_reference_hover")
        click(); yield 0.4
        key('ESC'); yield 0.3
        sk = sk_()
        check("a click on the other object's line: a reference line in the sketch at x = 7, held, not one of its splines",
              not running("NPROTO_OT_sketch_reference") and len(sk.refs) == 1 and sk.refs[0]["t"] == "line"
              and all(abs(sk.pos(q_)[0] - 7.0) < 1e-6 for q_ in sk.refs[0]["p"]) and len(S.data.splines) == 1
              and su.status(S)[0] == "1 DOF", (sk.refs, su.status(S)))
        if sk.refs:
            ref = sk.refs[0]
            right = line_between((5, 0), (5, round(co[3][1], 6))) or next(
                c_ for c_, cc in sk.curves.items() if not cc.get("cons") and all(abs(sk.pos(q_)[0] - 5.0) < 1e-6 for q_ in cc["p"]))
            D = an.add(ctx.scene, {"kind": "linear", "a": pn.point_ref(sko.to_world(S, (5.0, 0.0)), S),
                                   "b": pn.point_ref((7.0, 0.0, 0.0), post), "mode": "h", "off": -0.6,
                                   "frame": {"obj": "", "x": [1.0, 0, 0], "y": [0, 1.0, 0]}})
            how = su.adopt(ctx, D)
            check("a Linear dimension from the sketch to the post: a reference dimension here (D1 holds the width already), no error",
                  how.startswith("a reference") or how == "driving", how)
            post.location.x = 8.0
            yield 0.4
            sk = sk_()
            check("the post moved to x = 8: its reference follows", all(abs(sk.pos(q_)[0] - 8.0) < 1e-6 for q_ in ref["p"]),
                  [sk.pos(q_).tolist() for q_ in ref["p"]])
            ctx.scene.nproto_pins.remove(len(ctx.scene.nproto_pins) - 1)
            with over():
                bpy.ops.nproto.sketch_edit('INVOKE_DEFAULT')
            yield 0.3
            area.tag_redraw(); yield 0.4
            shot("5d_reference")
            move(wpx((8, 3.0, 0))); yield 0.3
            check("in the Sketch tool the reference line is under the mouse like a curve",
                  su._tool["hover"] == ("curve", ref["c"]), su._tool["hover"])
            q = glyph_px(("ref", ref["id"]))
            check("its Ref mark is on screen", q is not None, su.GLYPHS.get(region.as_pointer()))
            if q is not None:
                move(q); yield 0.3
                click(); yield 0.4
                check("a click on the mark removes the reference (the point the dimension referred to stays one)",
                      [e["t"] for e in sk_().refs] in ([], ["point"]) and len(sk_().curves) == 4, sk_().refs)
            key('ESC'); yield 0.3
        # --- Reference modes: P a pierce point, T a plane's trace ----------------------------------------------------------
        def poly(name, pts, loc=(0, 0, 0), rot=(0, 0, 0)):
            cu_ = bpy.data.curves.new(name, 'CURVE')
            cu_.dimensions = '3D'
            s_ = cu_.splines.new('POLY')
            s_.points.add(len(pts) - 1)
            for q_, P_ in zip(s_.points, pts):
                q_.co = (*P_, 1.0)
            o_ = bpy.data.objects.new(name, cu_)
            ctx.collection.objects.link(o_)
            o_.location, o_.rotation_euler = loc, rot
            return o_
        rail = poly("rail", [(9.0, 1.0, -2.0), (10.0, 3.0, 2.0)])
        wall = poly("wall", [(0, 0, 0), (3, 0, 0), (3, 2, 0)], loc=(6.0, 5.5, 0.0), rot=(1.5707963267948966, 0, 0))
        yield 0.4
        n0 = len(sk_().refs)
        with over():
            bpy.ops.nproto.sketch_reference('INVOKE_DEFAULT')
        yield 0.3
        move(wpx((9.25, 1.5, -1.0))); yield 0.3
        key('P'); yield 0.3
        shot("5e_reference_pierce")
        click(); yield 0.4
        key('P'); yield 0.2
        key('T'); yield 0.3
        move(wpx((7.5, 5.5, 0.0))); yield 0.4
        shot("5f_reference_trace")
        click(); yield 0.4
        key('ESC'); yield 0.3
        new = sk_().refs[n0:]
        pc = next((e for e in new if e["t"] == "pierce"), None)
        tr = next((e for e in new if e["t"] == "trace"), None)
        check("Reference with P: a click on a curve that goes through the sketch's plane gives its pierce point (9.5, 2)",
              pc is not None and np.allclose(sk_().pos(pc["p"][0]), (9.5, 2.0), atol=1e-6), [(e["t"], e["ref"]) for e in new])
        check("Reference with T: a click on a curve standing in another plane gives that plane's trace (y = 5.5)",
              tr is not None and tr["ref"] == {"t": "obj", "obj": "wall"}
              and all(abs(sk_().pos(q_)[1] - 5.5) < 1e-6 for q_ in tr["p"]), [(e["t"], e["ref"]) for e in new])
        for e in new:
            sko.remove_reference(S, e["id"])
        bpy.data.objects.remove(rail)
        bpy.data.objects.remove(wall)
        bpy.data.objects.remove(post)
        yield 0.3

        # --- touching a curve's middle: T and K on a line and a wavy curve, the click's place picks where ---------
        r3.view_location = Vector((5.5, -3.0, 0.0))
        r3.view_distance = 26.0
        cu = bpy.data.curves.new("wave", 'CURVE')
        cu.dimensions = '3D'
        s_ = cu.splines.new('NURBS')
        s_.points.add(5)
        for q_, P_ in zip(s_.points, [(0, -5, 0), (1, -2, 0), (2, -8, 0), (3, -2, 0), (4, -8, 0), (5, -5, 0)]):
            q_.co = (*P_, 1.0)
        s_.use_endpoint_u, s_.order_u = True, 4
        wave = bpy.data.objects.new("wave", cu)
        ctx.collection.objects.link(wave)
        bar = poly("bar", [(0.0, -2.6, 0.0), (5.0, -2.9, 0.0)])
        yield 0.5
        sko.absorb(S, [wave, bar], auto=False)
        bpy.data.objects.remove(wave, do_unlink=True)
        bpy.data.objects.remove(bar, do_unlink=True)
        yield 0.3
        sk = sk_()
        cw = next(c_ for c_, cc in sk.curves.items() if cc["t"] == "spline" and not cc.get("cons"))
        lb = next(c_ for c_, cc in sk.curves.items() if cc["t"] == "line" and not cc.get("cons")
                  and all(sk.pos(q_)[1] < -1.0 for q_ in cc["p"]))
        for q_ in sk.curves[cw]["p"]:
            su.relate(S, "fix", [("point", q_)])
        sk = sk_()
        b_ = sk.basis(cw)
        ts_ = np.linspace(b_.t0, b_.t1, 601)
        ys_ = np.array([sk.curve_at(cw, t_)[1] for t_ in ts_])
        u_val = float(ts_[int(np.argmin(np.where(ts_ < 0.5 * (b_.t0 + b_.t1), ys_, 1e9)))])      # the first valley
        ks_ = np.array([sk.curvature(cw, t_) for t_ in ts_])
        # (the inflection after the next crest: the one before it is under the Tangent's own mark)
        u_inf = float(next(ts_[k_] for k_ in range(len(ts_) - 1) if ts_[k_] > u_val + 0.6 and ks_[k_] * ks_[k_ + 1] < 0.0))
        scr = lambda uv: wpx(sko.to_world(S, uv))
        inside = lambda q_: region.x + 20 < q_[0] < region.x + region.width - 20 and region.y + 20 < q_[1] < region.y + region.height - 20
        with over():
            bpy.ops.nproto.sketch_edit('INVOKE_DEFAULT')
        yield 0.4

        def pick_line():
            """Move onto the bar where nothing else is under the mouse."""
            A_, B_ = sk_()._seg(lb)
            for f_ in (0.06, 0.94, 0.5, 0.25, 0.75):
                move(scr(A_ + f_ * (B_ - A_)))
                yield 0.25
                if su._tool["hover"] == ("curve", lb):
                    return
        move(scr(sk.curve_at(cw, u_val))); yield 0.3
        check("the wavy curve's valley is on screen and under the mouse", inside(at) and su._tool["hover"] == ("curve", cw),
              (at, su._tool["hover"]))
        click(); yield 0.2
        yield from pick_line()
        click(); yield 0.2
        check("the curve and the line picked", sorted(su._tool["picks"]) == sorted([("curve", cw), ("curve", lb)]), su._tool["picks"])
        key('T'); yield 0.4
        sk = sk_()
        tg = [r for r in sk.relations if r["t"] == "tangent" and r.get("mid")]
        cr_ = lambda a_, b_: float(a_[0] * b_[1] - a_[1] * b_[0])
        un_ = lambda v_: np.asarray(v_, float) / np.linalg.norm(v_)

        def lies(u_):
            A_, B_ = sk._seg(lb)
            C_, T_ = sk.curve_at(cw, u_, 1)
            return abs(cr_(un_(B_ - A_), C_ - A_)), abs(cr_(un_(B_ - A_), un_(T_)))
        check("T: the line touches the curve in the valley that was clicked, not at the crest it was nearer to",
              len(tg) == 1 and max(lies(tg[0]["u"])) < 1e-8 and abs(tg[0]["u"] - u_val) < 0.05
              and sk.curve_at(cw, tg[0]["u"])[1] < -5.5, (tg, u_val, tg and lies(tg[0]["u"])))
        area.tag_redraw(); yield 0.4
        shot("5g_touch_valley")
        move(scr(sk.curve_at(cw, u_inf))); yield 0.3
        dbg = [su._tool["hover"]]
        click(); yield 0.2
        yield from pick_line()
        click(); yield 0.2
        dbg.append(list(su._tool["picks"]))
        key('K'); yield 0.4
        sk = sk_()
        kv = [r for r in sk.relations if r["t"] == "curvature" and r.get("mid")]
        check("K on the two, the curve clicked where it changes its bend: the line lies along the curve at that inflection, "
              "and the Tangent is replaced", len(kv) == 1 and kv[0].get("slide") and not [r for r in sk.relations if r["t"] == "tangent"
                                                                                       and r.get("mid")]
              and max(lies(kv[0]["u"])) < 1e-8 and abs(sk.curvature(cw, kv[0]["u"])) < 1e-8 and abs(kv[0]["u"] - u_inf) < 0.05,
              (kv, u_inf, kv and lies(kv[0]["u"]), kv and sk.curvature(cw, kv[0]["u"]), dbg))
        q = glyph_px(kv[0]["id"]) if kv else None
        check("its G2 mark is on screen", q is not None and inside(q), q)
        area.tag_redraw(); yield 0.4
        shot("5h_along_inflection")
        key('ESC'); yield 0.3

        # --- Reference with T on a curved face: its section ------------------------------------------------------
        from blender_nurbs import store
        with over():
            bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=1.0, height=8.0, caps=False)
        tube = ctx.active_object
        tube.rotation_euler = (0.0, 1.2, 0.0)
        tube.location = (10.0, -5.0, 0.0)
        with over():
            ctx.view_layer.objects.active = S
            for o_ in ctx.selected_objects:
                o_.select_set(o_ is S)
            S.select_set(True)
        yield 0.5
        n0 = len(sk_().refs)
        with over():
            bpy.ops.nproto.sketch_reference('INVOKE_DEFAULT')
        yield 0.3
        move(wpx((10.0 + math.sin(1.2), -5.0, 0.0))); yield 0.4    # over its axis, clear of its origin and rims: the wall facing the view
        key('T'); yield 0.3
        area.tag_redraw(); yield 0.3
        shot("5i_reference_section")
        click(); yield 0.5
        key('ESC'); yield 0.3
        sk = sk_()
        se = next((e for e in sk.refs[n0:] if e["t"] == "section"), None)
        offs = []
        if se is not None:
            b_ = sk.basis(se["c"])
            for t_ in np.linspace(b_.t0, b_.t1, 97):
                W_ = np.asarray(sko.to_world(S, sk.curve_at(se["c"], t_)), float)
                offs.append(abs(math.hypot((W_[0] - 10.0) * math.cos(1.2), W_[1] + 5.0) - 1.0) + abs(W_[2]))
        check("Reference with T on a tilted tube's wall: its section with the sketch's plane, the exact ellipse "
              "(rational arcs from the tube's own circle)", se is not None and sk.curves[se["c"]]["order"] == 3
              and len(sk.curves[se["c"]]["p"]) <= 21 and sk.curves[se["c"]].get("w") and max(offs) < 1e-6,
              ([(e["t"], e["ref"]) for e in sk.refs[n0:]], offs and max(offs),
               se and (sk.curves[se["c"]]["order"], len(sk.curves[se["c"]]["p"]), bool(sk.curves[se["c"]].get("w")))))
        if se is not None:
            with over():
                bpy.ops.nproto.sketch_edit('INVOKE_DEFAULT')
            yield 0.3
            move(wpx((10.0, -4.0, 0.0))); yield 0.3
            check("in the Sketch tool the section is under the mouse like a curve", su._tool["hover"] == ("curve", se["c"]),
                  su._tool["hover"])
            check("its Section mark is on screen", glyph_px(("ref", se["id"])) is not None, su.GLYPHS.get(region.as_pointer()))
            area.tag_redraw(); yield 0.3
            shot("5j_section")
            key('ESC'); yield 0.3
            sko.remove_reference(S, se["id"])

        # --- Reference with S on a curved face: its silhouette as the sketch sees it ---------------------------
        n0 = len(sk_().refs)
        with over():
            bpy.ops.nproto.sketch_reference('INVOKE_DEFAULT')
        yield 0.3
        move(wpx((10.0 + math.sin(1.2), -4.4, 0.0))); yield 0.4    # the wall, towards its +Y side
        key('S'); yield 0.3
        area.tag_redraw(); yield 0.3
        shot("5k_reference_silhouette")
        click(); yield 0.5
        key('ESC'); yield 0.3
        sk = sk_()
        si = next((e for e in sk.refs[n0:] if e["t"] == "silhouette"), None)
        ends = [np.asarray(sko.to_world(S, sk.pos(q_)), float) for q_ in (sk.curves[si["c"]]["p"] if si is not None else [])]
        check("Reference with S on the tube's wall: its silhouette, the straight line the sketch sees the tube end in on "
              "the side that was clicked, as long as the tube is seen", si is not None and sk.curves[si["c"]]["order"] == 2
              and len(ends) == 2 and max(abs(e_[1] + 4.0) + abs(e_[2]) for e_ in ends) < 1e-5
              and abs(abs(ends[1][0] - ends[0][0]) - 8.0 * math.sin(1.2)) < 1e-5,
              ([(e["t"], e["ref"]) for e in sk.refs[n0:]], ends))
        if si is not None:
            with over():
                bpy.ops.nproto.sketch_edit('INVOKE_DEFAULT')
            yield 0.3
            check("its Silhouette mark is on screen", glyph_px(("ref", si["id"])) is not None, su.GLYPHS.get(region.as_pointer()))
            area.tag_redraw(); yield 0.3
            shot("5l_silhouette")
            key('ESC'); yield 0.3
            sko.remove_reference(S, si["id"])
        bpy.data.objects.remove(tube)
        yield 0.3

        # --- Constrain again: off, the curves stay ---------------------------------------------------------------
        with over():
            r = bpy.ops.nproto.sketch_constrain()
        yield 0.3
        S = ctx.view_layer.objects.active
        ps = list(ctx.scene.nproto_pins)
        check("Constrain off: the curves stay, no sketch, D1 measures on (5 m, a plain dimension)",
              not sko.is_sketch(S) and len(S.data.splines[0].points) == 4 and len(ps) == 1
              and "drive" not in pn._data(ps[0]) and pn.text(ctx, ps[0])[0] == "5 m",
              (sko.is_sketch(S), ps and pn.text(ctx, ps[0])))
        area.tag_redraw(); yield 0.4
        shot("6_off")

    def driver():
        try:
            for dt in steps_gen():
                yield dt
        except Exception:
            res["error"] = traceback.format_exc()
        with open(out, "w") as f:
            json.dump(res, f)
        bpy.ops.wm.quit_blender()

    gen = driver()

    def tick():
        try:
            return next(gen)
        except StopIteration:
            return None

    bpy.app.timers.register(tick, first_interval=1.0)


if GUI:
    gui()
else:
    background()
