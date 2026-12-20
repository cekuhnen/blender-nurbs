"""Annotate with simulated input in a real window: a box in the Top view;
a Linear dimension across two top corners placed below them (horizontal,
2 m) and one beside them (vertical, 1.5 m); a Note on the top face typed
"lid"; the first dimension's label dragged further out; E over the note
adds "x" to its text; X over the vertical dimension removes it. Then a
radius, an angle and a volume are added and the view turned, for the
screenshots; labels are clicked and Shift+clicked to select them, moved to
a collection and hidden with its Annotations eye, A / Alt+A select all /
none, X over nothing removes the selection; a Name's label is dragged off
its point, and a dimension's anchor handle dragged onto another corner
(Esc puts one back):
    python3 tools/run_headless.py tests/test_annotate_gui.py
The background run writes an empty .blend, starts a GUI Blender with
--enable-event-simulate on it, and reads back what that run found."""
import json, math, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--annotate-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_annotate_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0",
           "1400", "900", blend, "--python", os.path.abspath(__file__), "--", "--annotate-gui", out]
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
            if "NURBS annotation" in ln or "Annotate:" in ln or "Traceback" in ln or "Error:" in ln]
    if errs:
        print("FAIL errors drawing annotations:\n" + "\n".join(errs[:10]))
        ok = False
    print("screenshots in", tmp)
    print("ALL OK" if ok else "SOME FAILED")
    sys.stdout.flush()
    os._exit(0 if ok else 1)


def gui():
    import traceback
    import numpy as np
    from mathutils import Euler, Quaternion, Vector
    from bpy_extras import view3d_utils
    sys.path.insert(0, ROOT)
    import blender_nurbs
    blender_nurbs.register()
    from blender_nurbs import annotate as an, measurepin as pn, store

    out = sys.argv[sys.argv.index("--annotate-gui") + 1]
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

    def move(p):
        for k in (3, 2, 1, 0):
            win.event_simulate('MOUSEMOVE', 'NOTHING', x=p[0] + k, y=p[1] + k)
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

    def pins():
        return list(ctx.scene.nproto_pins)

    def label_px(p):
        """The middle of a pin's label on screen (window pixels), from the last draw."""
        h = an.HITS.get(pn._data(p)["id"])
        if h is None:
            return None
        return int(round(region.x + 0.5 * (h[1] + h[3]))), int(round(region.y + 0.5 * (h[2] + h[4])))

    def running():
        return any(op.bl_idname == "NPROTO_OT_annotate" for op in win.modal_operators)

    def steps_gen():
        with over():
            bpy.ops.nproto.add_primitive(kind="BOX", width=2, depth=1.5, height=1)
        B = ctx.active_object
        B.location = (0, 0, 0)
        ctx.view_layer.update()
        bb = np.array([list(v) for v in B.bound_box]); lo, hi = bb.min(0), bb.max(0)
        r3.view_perspective = 'ORTHO'
        r3.view_rotation = Quaternion((1, 0, 0, 0))            # Top
        r3.view_location = Vector((0.0, 0.0, 0.0))
        r3.view_distance = 6.0
        yield 0.5
        c0, c1 = (lo[0], lo[1], hi[2]), (hi[0], hi[1], hi[2])

        # --- Linear: two corners, placed below them -> horizontal 2 m ---------------------------------
        move(wpx((0, 0, hi[2])))
        with over():
            bpy.ops.nproto.annotate('INVOKE_DEFAULT', kind='LINEAR')
        yield 0.3
        check("Annotate runs", running())
        for P in (c0, c1):
            move(wpx(P)); yield 0.2
            click(); yield 0.2
        move(wpx((0.0, lo[1] - 0.6, hi[2]))); yield 0.3
        area.tag_redraw(); yield 0.5
        shot("1_linear_placing")
        click(); yield 0.3
        ps = pins()
        d = pn._data(ps[-1]) if ps else {}
        check("Linear below the corners: horizontal, 2 m, 0.6 below", len(ps) == 1 and d.get("mode") == "h"
              and pn.text(ctx, ps[-1]) == ("2 m", False) and abs(abs(d.get("off", 0)) - 0.6) < 0.02,
              (len(ps), d.get("mode"), d.get("off"), ps and pn.text(ctx, ps[-1])))

        # --- the same corners, placed beside them -> vertical 1.5 m -----------------------------------
        for P in (c0, c1):
            move(wpx(P)); yield 0.2
            click(); yield 0.2
        move(wpx((hi[0] + 0.5, 0.0, hi[2]))); yield 0.3
        click(); yield 0.3
        ps = pins()
        check("beside them: vertical, 1.5 m", len(ps) == 2 and pn._data(ps[-1]).get("mode") == "v"
              and pn.text(ctx, ps[-1])[0] == "1.5 m", ps and pn.text(ctx, ps[-1]))
        key('ESC'); yield 0.3
        check("Esc ends it", not running())

        # --- a Note on the top face, typed --------------------------------------------------------------
        move(wpx((0.3, 0.2, hi[2])))
        with over():
            bpy.ops.nproto.annotate('INVOKE_DEFAULT', kind='NOTE')
        yield 0.3
        click(); yield 0.2
        move(wpx((1.6, 1.3, hi[2]))); yield 0.2
        click(); yield 0.2
        for ch in "lid":
            win.event_simulate(ch.upper(), 'PRESS', x=at[0], y=at[1], unicode=ch)
            win.event_simulate(ch.upper(), 'RELEASE', x=at[0], y=at[1])
        yield 0.2
        area.tag_redraw(); yield 0.5
        shot("2_note_typing")
        key('RET'); yield 0.3
        ps = pins()
        check("Note typed: lid, named N1", len(ps) == 3 and ps[-1].label == "N1" and ps[-1].text == "lid"
              and pn._data(ps[-1]).get("a", {}).get("t") == "F", [(p.label, p.text) for p in ps])

        # --- drag the first dimension's label further down -------------------------------------------------
        area.tag_redraw(); yield 0.4
        D1 = next(p for p in pins() if p.label == "D1")
        q = label_px(D1)
        check("D1's label is on screen", q is not None, q)
        if q is not None:
            off0 = pn._data(D1)["off"]
            move(q); yield 0.2
            win.event_simulate('LEFTMOUSE', 'PRESS', x=q[0], y=q[1]); yield 0.2
            move(wpx((0.3, lo[1] - 1.2, hi[2]))); yield 0.2
            win.event_simulate('LEFTMOUSE', 'RELEASE', x=at[0], y=at[1]); yield 0.3
            D1 = next(p for p in pins() if p.label == "D1")
            check("dragged: D1's line now 1.2 below, still 2 m", abs(abs(pn._data(D1)["off"]) - 1.2) < 0.03
                  and pn.text(ctx, D1)[0] == "2 m" and len(pins()) == 3, (off0, pn._data(D1)["off"]))

        # --- E over the note: edit its text; X over D2: remove it ------------------------------------------
        area.tag_redraw(); yield 0.4
        N1 = next(p for p in pins() if p.label == "N1")
        q = label_px(N1)
        if q is not None:
            move(q); yield 0.2
            key('E'); yield 0.2
            win.event_simulate('X', 'PRESS', x=q[0], y=q[1], unicode="x")
            win.event_simulate('X', 'RELEASE', x=q[0], y=q[1])
            yield 0.1
            key('RET'); yield 0.3
        N1 = next(p for p in pins() if p.label == "N1")
        check("E edits the note: lidx", N1.text == "lidx", N1.text)
        area.tag_redraw(); yield 0.4
        D2 = next(p for p in pins() if p.label == "D2")
        q = label_px(D2)
        if q is not None:
            move(q); yield 0.2
            key('X'); yield 0.3
        check("X over D2's label removes it", [p.label for p in pins()] == ["D1", "D3", "N1"]
              or [p.label for p in pins()] == ["D1", "N1"], [p.label for p in pins()])
        key('ESC'); yield 0.3

        # --- Ordinate: the datum once, then points; up from a point -> its X, sideways -> its Y --------------
        top = float(hi[2])
        move(wpx(c0))
        with over():
            bpy.ops.nproto.annotate('INVOKE_DEFAULT', kind='ORDINATE')
        yield 0.3
        click(); yield 0.2
        check("Ordinate: the first click is the datum, nothing placed yet", len(pins()) == 2
              and len(an._tool["picks"]) == 1, (len(pins()), an._tool["picks"]))
        move(wpx(c1)); yield 0.2
        click(); yield 0.2
        move(wpx((hi[0], hi[1] + 0.6, top))); yield 0.3
        click(); yield 0.3
        q = pins()[-1]; dq = pn._data(q)
        check("up from the far corner: its X from the datum, 2 m, leader 0.6", len(pins()) == 3
              and dq.get("kind") == "ordinate" and dq.get("mode") == "h" and pn.text(ctx, q)[0] == "2 m"
              and abs(dq.get("off", 0) - 0.6) < 0.03 and dq.get("shift") == 0.0, (dq, pn.text(ctx, q)))
        move(wpx((lo[0], hi[1], top))); yield 0.2
        click(); yield 0.2
        move(wpx((lo[0] - 0.7, hi[1] + 0.05, top))); yield 0.3
        click(); yield 0.3
        q = pins()[-1]; dq = pn._data(q)
        check("sideways from the other corner: its Y, 1.5 m, the same datum", len(pins()) == 4
              and dq.get("mode") == "v" and pn.text(ctx, q)[0] == "1.5 m" and dq.get("shift") == 0.0,
              (dq, pn.text(ctx, q)))
        area.tag_redraw(); yield 0.5
        shot("5_ordinate")
        key('B'); yield 0.2
        check("B drops the datum", an._tool["picks"] == [], an._tool["picks"])
        key('ESC'); yield 0.3

        # --- Deviation: curve to curve, then a scan (mesh) to the box's top face -------------------------------
        def poly(name, pts):
            cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
            sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
            for k, q in enumerate(pts):
                sp.points[k].co = (*q, 1)
            o = bpy.data.objects.new(name, cu); ctx.collection.objects.link(o)
            return o
        poly("DevA", [(-1, -2.2, top), (1, -2.2, top)])
        poly("DevB", [(-1, -2.5, top), (1, -2.7, top)])
        ctx.view_layer.update(); yield 0.3
        move(wpx((0.3, -2.2, top)))
        with over():
            bpy.ops.nproto.annotate('INVOKE_DEFAULT', kind='DEVIATION')
        yield 0.3
        click(); yield 0.2
        move(wpx((0.3, -2.63, top))); yield 0.2
        click(); yield 0.3
        move(wpx((1.6, -1.6, top))); yield 0.3
        click(); yield 0.3
        q = pins()[-1]; dq = pn._data(q)
        B0, dB = np.array([-1.0, -2.5]), np.array([2.0, -0.2])
        def dist(x):
            r = np.array([x, -2.2]) - B0
            t = np.clip(r @ dB / (dB @ dB), 0, 1)
            return float(np.linalg.norm(r - t * dB))
        want = max(dist(x) for x in np.linspace(-1, 1, 200))
        v = an.pin_value(q)
        check("Deviation clicked on two curves: the largest gap, 0.4975", dq.get("kind") == "deviation"
              and dq["a"].get("obj") == "DevA" and dq["b"].get("obj") == "DevB" and v is not None
              and abs(v - want) < 1e-6, (dq.get("a"), dq.get("b"), v, want))
        area.tag_redraw(); yield 0.5
        shot("6_deviation")
        with over():
            bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=1.0, location=(-2.6, 0.0, top + 0.1))
        Sm = ctx.active_object
        ctx.view_layer.update(); yield 0.3
        move(wpx((-2.47, 0.07, top + 0.1))); yield 0.2
        click(); yield 0.2
        dbg = [running(), [list(np.round(x, 3)) for x in an._tool["picks"]]]
        move(wpx((0.4, 0.3, top))); yield 0.2
        click(); yield 0.3
        dbg += [[list(np.round(x, 3)) for x in an._tool["picks"]], an._tool["draft"] is not None]
        move(wpx((1.4, 1.6, top))); yield 0.2
        click(); yield 0.3
        q = pins()[-1]; dq = pn._data(q)
        check("a click on a mesh (a scan), then on a face: scan to face", dq.get("kind") == "deviation"
              and dq["a"] == {"t": "obj", "obj": Sm.name} and dq["b"].get("t") == "F" and an.pin_value(q) is not None,
              (dq.get("a"), dq.get("b"), dbg))
        key('ESC'); yield 0.3

        # --- more kinds, for the picture: radius, angle, volume, a name; a turned view ---------------------
        with over():
            bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=0.5, height=1.0, caps=True)
        C = ctx.active_object
        C.location = (3.2, 0, 0)
        ctx.view_layer.update()
        es = store.get_brep(C).edges()
        rim = min(range(len(es)), key=lambda k: es[k].closest_point((0.5, 0, 0.5))[2])
        an.add(ctx.scene, {"kind": "radius", "a": pn.element_ref(("E", C.name, rim), at=np.array([3.2 + 0.35, 0.35, 0.5])),
                           "lead": [0.5, 0.5, 0.4], "dia": True})
        es = store.get_brep(B).edges()
        e1 = min(range(len(es)), key=lambda k: es[k].closest_point((0.0, lo[1], hi[2]))[2])
        e2 = min(range(len(es)), key=lambda k: es[k].closest_point((hi[0], 0.0, hi[2]))[2])
        an.add(ctx.scene, {"kind": "angle", "a": pn.element_ref(("E", B.name, e1)), "b": pn.element_ref(("E", B.name, e2)),
                           "off": 0.5, "sides": [-1.0, 1.0]})
        an.add(ctx.scene, {"kind": "volume", "a": an.obj_ref(B), "lead": [-1.6, -0.8, 1.2]})
        an.add(ctx.scene, {"kind": "dot", "a": pn.point_ref((3.2, 0, 0.5), C)}, text="{name}")
        an.add(ctx.scene, {"kind": "linear", "a": pn.point_ref((lo[0], lo[1], lo[2]), B),
                           "b": pn.point_ref((lo[0], lo[1], hi[2]), B),
                           "frame": {"obj": B.name, "x": [0, 0, 1.0], "y": [-1.0, 0, 0]}, "mode": "aligned", "off": 0.4})
        r3.view_perspective = 'PERSP'
        r3.view_rotation = Euler((1.05, 0.0, 0.6)).to_quaternion()
        r3.view_location = Vector((1.4, 0.0, 0.3))
        r3.view_distance = 9.0
        area.tag_redraw(); yield 0.8
        shot("3_turned_view")

        # --- select by clicking labels, a collection's eye, A / Alt+A, X on the selection ---------------------
        Parts = bpy.data.collections.new("Parts"); ctx.scene.collection.children.link(Parts)
        byl = lambda lab: next((p for p in pins() if p.label == lab), None)
        kinds = {pn._data(p).get("kind"): p.label for p in pins()}
        R, Nm, Vo, An = kinds["radius"], kinds["dot"], kinds["volume"], kinds["angle"]
        empty = (region.x + 40, region.y + 40)
        move(empty)
        with over():
            bpy.ops.nproto.annotate('INVOKE_DEFAULT', kind='LINEAR')
        yield 0.3
        area.tag_redraw(); yield 0.4
        q = label_px(byl(R)); data0 = byl(R).data
        if q is not None:
            move(q); yield 0.2
            click(); yield 0.3
        sel = lambda: sorted(p.label for p in pins() if p.select)
        check("a click on a label selects it alone and leaves it where it was", sel() == [R] and byl(R).data == data0,
              (q, sel()))
        q = label_px(byl(Nm))
        if q is not None:
            move(q); yield 0.2
            click(shift=True); yield 0.3
        check("Shift+click adds the name", sel() == sorted([R, Nm]), sel())
        with over():
            bpy.ops.nproto.annot_move(collection="Parts")
        area.tag_redraw(); yield 0.4
        check("Move to Collection: both in Parts", byl(R).collection == Parts and byl(Nm).collection == Parts)
        shot("7_selected")
        Parts.nproto_annot_show = False
        area.tag_redraw(); yield 0.4
        check("Parts' Annotations eye off: those two gone from the view, the rest drawn",
              label_px(byl(R)) is None and label_px(byl(Nm)) is None and label_px(byl(Vo)) is not None)
        Parts.nproto_annot_show = True
        area.tag_redraw(); yield 0.4
        move(empty); yield 0.2
        key('A'); yield 0.3
        check("A selects every shown one", sel() == sorted(p.label for p in pins()), sel())
        key('A', alt=True); yield 0.3
        check("Alt+A none", sel() == [], sel())
        for lab in (Vo, An):
            q = label_px(byl(lab))
            if q is not None:
                move(q); yield 0.2
                click(shift=True); yield 0.3
        check("Shift+click two labels", sel() == sorted([Vo, An]), sel())
        n0 = len(pins())
        move(empty); yield 0.2
        key('X'); yield 0.3
        check("X over nothing removes the selection", len(pins()) == n0 - 2 and byl(Vo) is None and byl(An) is None,
              [p.label for p in pins()])
        key('ESC'); yield 0.3

        # --- drag a Name off its point; move a dimension's anchor by its handle; Esc puts one back -------------
        move(empty)
        with over():
            bpy.ops.nproto.annotate('INVOKE_DEFAULT', kind='LINEAR')
        yield 0.3
        area.tag_redraw(); yield 0.4
        q = label_px(byl(Nm))
        if q is not None:
            move(q); yield 0.2
            win.event_simulate('LEFTMOUSE', 'PRESS', x=q[0], y=q[1]); yield 0.2
            move((q[0] + 60, q[1] + 50)); yield 0.2
            win.event_simulate('LEFTMOUSE', 'RELEASE', x=at[0], y=at[1]); yield 0.3
        evn = an.evaluate_pin(byl(Nm))
        lead = pn._data(byl(Nm)).get("lead", [0, 0, 0])
        check("a Name's label dragged off its point: a leader back to it", q is not None and sum(x * x for x in lead) > 1e-6
              and evn is not None and len(evn["lines"]) == 1, (q, lead))
        H = next(p for p in pins() if pn._data(p).get("kind") == "linear" and pn._data(p).get("mode") == "aligned"
                 and pn.text(ctx, p)[0] == "1 m")
        Hl = H.label
        area.tag_redraw(); yield 0.4
        q = label_px(H)
        if q is not None:
            move(q); yield 0.2
            click(); yield 0.3
        area.tag_redraw(); yield 0.4
        hd = an.HANDLES.get(pn._data(byl(Hl))["id"])
        check("selected: its two anchor handles drawn", hd is not None and sorted(k for k, *_ in hd[1]) == ["a", "b"],
              hd)
        shot("9_handles")
        hb = next(((x, y) for k, x, y in hd[1] if k == "b"), None) if hd else None
        corner = (hi[0], lo[1], hi[2])
        if hb is not None:
            hb = (int(round(region.x + hb[0])), int(round(region.y + hb[1])))
            move(hb); yield 0.2
            win.event_simulate('LEFTMOUSE', 'PRESS', x=hb[0], y=hb[1]); yield 0.2
            tgt = wpx(corner)
            for t in (0.3, 0.7, 1.0):
                move((int(hb[0] + t * (tgt[0] - hb[0])), int(hb[1] + t * (tgt[1] - hb[1])))); yield 0.15
            area.tag_redraw(); yield 0.3
            shot("10_anchor_drag")
            win.event_simulate('LEFTMOUSE', 'RELEASE', x=at[0], y=at[1]); yield 0.3
        Hp = byl(Hl)
        bco = pn._data(Hp)["b"].get("co")
        want = float(np.linalg.norm(np.array(corner) - np.array(lo)))
        v = an.pin_value(Hp)
        check("its top anchor dragged onto the far top corner: snapped there, now the diagonal",
              bco is not None and np.allclose(bco, corner, atol=1e-6) and v is not None and abs(v - want) < 1e-6,
              (bco, v, want))
        area.tag_redraw(); yield 0.4
        hd = an.HANDLES.get(pn._data(Hp)["id"])
        ha = next(((x, y) for k, x, y in hd[1] if k == "a"), None) if hd else None
        d0 = Hp.data
        if ha is not None:
            ha = (int(round(region.x + ha[0])), int(round(region.y + ha[1])))
            move(ha); yield 0.2
            win.event_simulate('LEFTMOUSE', 'PRESS', x=ha[0], y=ha[1]); yield 0.2
            move(wpx((lo[0], hi[1], hi[2]))); yield 0.3
            moved = byl(Hl).data != d0
            key('ESC'); yield 0.3
            win.event_simulate('LEFTMOUSE', 'RELEASE', x=at[0], y=at[1]); yield 0.3
        check("dragging the other anchor moves it live; Esc puts it back", ha is not None and moved
              and byl(Hl).data == d0 and running(), (ha, byl(Hl).data == d0))
        key('ESC'); yield 0.3
        check("Esc then ends the tool", not running())
        from blender_nurbs import annotmanage as am
        am.click(ctx.scene, pn._data(byl(R))["id"])
        # --- the sidebar: Annotate, the style's settings, the Measurements list ---------------------------
        from blender_nurbs import ui
        drew, drew2, mode = [], [], ["analyze"]

        class NPROTO_PT_annot_test(bpy.types.Panel):
            bl_space_type, bl_region_type, bl_category, bl_label = 'VIEW_3D', 'UI', "Item", "Analyze (test)"

            def draw(self, context):
                if mode[0] == "list":                   # the Measurements list alone, for its picture
                    pn.draw_panel(self.layout.column(), context)
                    drew2.append(1)
                    return
                ui.draw_analyze(self.layout.column(), context)
                drew.append(1)
        bpy.utils.register_class(NPROTO_PT_annot_test)
        ctx.window_manager.nproto_annot_style_open = True
        sp = area.spaces.active
        if not sp.show_region_ui:
            with over():
                bpy.ops.wm.context_toggle(data_path="space_data.show_region_ui")
        yield 0.5
        ureg = next(r for r in area.regions if r.type == 'UI')
        for a in win.screen.areas:
            a.tag_redraw()
        yield 1.0
        shot("4_sidebar")
        check("the sidebar is open and drawn", sp.show_region_ui and ureg.width > 50, (sp.show_region_ui, ureg.width))
        check("the test panel drew", drew, drew)
        mode[0] = "list"
        for a in win.screen.areas:
            a.tag_redraw()
        yield 1.0
        shot("8_list")
        yield 0.5
        shot("8_list")                                  # (the first can still show the last frame)
        check("the Measurements list drew, grouped by collection", drew2, drew2)
        # --- Export Drawing from the view: an orthographic Front view, SVG and DXF; then the perspective one --------
        r3.view_perspective = 'ORTHO'
        r3.view_rotation = Euler((math.pi / 2, 0.0, 0.0)).to_quaternion()      # Front: looking along +Y
        r3.view_location = Vector((1.4, 0.0, 0.3))
        r3.view_distance = 9.0
        fz = [float(np.asarray(fc.centroid())[2]) for fc in store.get_brep(B).faces()]
        pm = pn.add(ctx.scene, pn.element_ref(("F", B.name, int(np.argmax(fz)))), pn.element_ref(("F", B.name, int(np.argmin(fz)))))
        pc = pn.add(ctx.scene, pn.element_ref(("E", C.name, 0)), comb=True)
        pm_id, pc_id, pm_lab, pc_lab = pn._data(pm)["id"], pn._data(pc)["id"], pm.label, pc.label
        area.tag_redraw(); yield 0.5
        shot("11_front")
        check("a pinned reading and a comb draw in the view (their labels where a click finds them)",
              pm_id in an.HITS and pc_id in an.HITS, (pm_id in an.HITS, pc_id in an.HITS))
        p_svg, p_dxf = os.path.join(shots, "front.svg"), os.path.join(shots, "front.dxf")
        with over():
            r1 = bpy.ops.nproto.export_drawing(filepath=p_svg, format='SVG', hidden='DASHED')
            r2 = bpy.ops.nproto.export_drawing(filepath=p_dxf, format='DXF', hidden='DASHED')
        import xml.etree.ElementTree as ET
        svg = open(p_svg, encoding="utf-8").read() if os.path.isfile(p_svg) else ""
        root = ET.fromstring(svg) if svg else None
        ns = "{http://www.w3.org/2000/svg}"
        tx = [t.text for t in root.iter(ns + "text")] if root is not None else []
        check("Export Drawing from the Front view: an SVG with the model's lines and the labels' texts",
              r1 == {'FINISHED'} and len(list(root.iter(ns + "polyline"))) > 10 and "Ø 1 m" in tx and "lidx" in tx, (r1, tx))
        check("... with the pinned reading and the comb (hairs on their own group)",
              any(t.startswith(pm_lab + "  ") for t in tx) and any(t.startswith(pc_lab + "  R ") for t in tx)
              and root.find(f".//{ns}g[@id='combs']") is not None and root.find(f".//{ns}g[@id='measure']") is not None, tx)
        dxf = open(p_dxf, encoding="ascii").read() if os.path.isfile(p_dxf) else ""
        check("... and a DXF of it", r2 == {'FINISHED'} and dxf.count("  0\nTEXT\n") == len(tx) and dxf.endswith("EOF\n"),
              (r2, dxf.count("  0\nTEXT\n"), len(tx)))
        p_a4 = os.path.join(shots, "front_a4.svg")
        with over():
            r4 = bpy.ops.nproto.export_drawing(filepath=p_a4, format='SVG', hidden='DASHED', page='A4')
        ra4 = ET.fromstring(open(p_a4, encoding="utf-8").read()) if os.path.isfile(p_a4) else None
        note = ra4.find(f".//{ns}text[@id='scale']") if ra4 is not None else None
        check("Fit to Page A4: an A4 landscape SVG at a standard scale, noted", r4 == {'FINISHED'}
              and ra4.get("width") == "297.000mm" and ra4.get("height") == "210.000mm"
              and note is not None and note.text.startswith("1:"), (r4, note is not None and note.text))
        from blender_nurbs import drawexport as dx
        a3, rg, rv = dx.view3d(ctx)
        dr = dx.build(ctx, dx.View.from_rv3d(rg, rv), dx.objects(ctx), scale=1.0)
        hb = [L for ly, _, L in dr["lines"] if ly == "VISIBLE"]
        xs = np.concatenate([L[:, 0] for L in hb]); zs = np.concatenate([L[:, 1] for L in hb])
        bw = float(B.dimensions[0]) * 1000.0
        check("... to scale: the box 2 m wide is 2000 mm across in it", any(abs((L[:, 0].max() - L[:, 0].min()) - bw) < 1e-3
                                                                          for L in hb), bw)
        r3.view_perspective = 'PERSP'
        area.tag_redraw(); yield 0.3
        with over():
            r3_ = bpy.ops.nproto.export_drawing(filepath=os.path.join(shots, "persp.svg"))
        check("a perspective view exports too (not to scale)", r3_ == {'FINISHED'} and os.path.isfile(os.path.join(shots, "persp.svg")))
        for lab in (pm_lab, pc_lab):
            ctx.scene.nproto_pins.remove(next(i for i, q in enumerate(ctx.scene.nproto_pins) if q.label == lab))
        texts = {p.label: pn.text(ctx, p) for p in pins()}
        check("all annotations read, none stale", all(not s and t for t, s in texts.values()), texts)
        check("the box's height dimension, its anchor moved: the diagonal 2.23607 m",
              any(t == "2.23607 m" for t, s in texts.values()), texts)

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
