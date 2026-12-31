"""Many bodies in the view, in a window (it opens for ~20 s): the edges of bodies that stand still are drawn from one
batch per look and look as they did drawn point by point; many selected bodies are measured in the background:
    python3 tools/run_headless.py tests/test_many_bodies_gui.py
Screenshots go next to the results (the path is printed)."""
import json, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--many-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_many_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--window-geometry", "0", "0", "1400", "900", blend,
           "--python", os.path.abspath(__file__), "--", "--many-gui", out]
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
    print("screenshots in", tmp)
    print("ALL OK" if ok else "SOME FAILED")
    sys.stdout.flush()
    os._exit(0 if ok else 1)


def gui():
    import time
    import traceback
    import numpy as np
    from mathutils import Euler, Vector
    sys.path.insert(0, ROOT)
    import blender_nurbs
    blender_nurbs.register()
    from blender_nurbs import draw, sections

    out = sys.argv[sys.argv.index("--many-gui") + 1]
    shots = os.path.dirname(out)
    checks = {}
    res = {"checks": checks}

    def check(name, cond, extra=""):
        checks[name] = (bool(cond), str(extra))

    ctx = bpy.context
    ctx.preferences.view.smooth_view = 0
    win = ctx.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == 'VIEW_3D')
    region = next(r for r in area.regions if r.type == 'WINDOW')
    r3 = area.spaces.active.region_3d
    over = lambda: ctx.temp_override(window=win, area=area, region=region)

    def old_edges(c, obj, d, chord, color, width):          # as it was drawn before: every point, every redraw
        draw._draw_lines(sections.keep_segments(
            draw._lines_from_polylines(d.get("edges", []), obj.matrix_world, draw._edge_bias(c, obj, chord)),
            sections.clip_planes(obj)), color, width)

    def pixels(name):
        path = os.path.join(shots, name + ".png")
        with ctx.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.screenshot(filepath=path)
        im = bpy.data.images.load(path)
        a = np.empty(len(im.pixels), np.float32)
        im.pixels.foreach_get(a)
        a = a.reshape(im.size[1], im.size[0], 4)[:, :, :3]
        bpy.data.images.remove(im)
        x0, y0 = region.x, region.y
        return a[y0 + 4:y0 + region.height - 4, x0 + 4:x0 + region.width - 4]

    def steps():
        with over():
            objs = []
            for k in range(40):
                bpy.ops.nproto.add_primitive(kind=('BOX', 'CYLINDER', 'CONE', 'SPHERE')[k % 4])
                o = ctx.view_layer.objects.active
                o.location, o.rotation_euler, o.scale = (3.0 * (k % 8), 3.0 * (k // 8), 0.2 * k), (0.1 * k, 0.3, 0.0), (1.0, 1.0, 1.0)
                objs.append(o)
            for k, o in enumerate(objs):
                o.select_set(k < 20)
        yield 2.5
        kept_draw = draw._draw_all_edges

        def old_all(c, items, chord):                   # as it was drawn before: every point, every redraw
            for o, d, look in items:
                old_edges(c, o, d, chord, *look)
        centre = Vector((10.0, 6.0, 4.0))
        ctx.preferences.view.show_tooltips = False
        from blender_nurbs import store
        corner = objs[0].matrix_world @ Vector(max((p for e in store.display(objs[0])["edges"] for p in e), key=lambda p: p[2] - p[1] + p[0]))
        for name, kind, dist, loc in (("afar", 'PERSP', 40.0, centre), ("close", 'PERSP', 0.05, corner),
                                      ("ortho", 'ORTHO', 30.0, centre), ("ortho_close", 'ORTHO', 0.02, corner)):
            r3.view_perspective, r3.view_distance, r3.view_location = kind, dist, loc
            r3.view_rotation = Euler((1.05, 0.0, 0.7)).to_quaternion()
            got = {}
            for label, fn in (("none", lambda *a: None), ("old", old_all), ("new", kept_draw)):
                draw._draw_all_edges = fn
                area.tag_redraw()
                yield 0.5
                area.tag_redraw()
                yield 0.4
                got[label] = pixels(f"{name}_{label}")
            d = np.abs(got["old"] - got["new"]).max(axis=2)
            seen = int((np.abs(got["old"] - got["none"]).max(axis=2) > 0.25).sum())
            n = int((d > 0.25).sum())                    # (a batch in float32 world space: smoothed line rims differ a little)
            check(f"{name}: the same picture as point by point", n <= 60 and seen > 300 and len(draw._edge_groups) == 2,
                  (n, "pixels differ of", seen, "edge pixels", "batches", len(draw._edge_groups)))
        r3.view_perspective, r3.view_location, r3.view_distance = 'PERSP', centre, 40.0
        area.tag_redraw()
        yield 0.4
        batches = [g["batch"] for g in draw._edge_groups.values()]
        with over():
            t = time.perf_counter()
            bpy.ops.wm.redraw_timer(type='DRAW', iterations=20)
            per = (time.perf_counter() - t) / 20
        check("redraws keep the batches", batches == [g["batch"] for g in draw._edge_groups.values()], f"{1e3 * per:.2f} ms a redraw")
        o, alone, one = objs[3], [], draw._draw_edges
        draw._draw_edges = lambda c, ob, *a: alone.append(ob.name) or one(c, ob, *a)
        o.location.z += 1.0
        area.tag_redraw()
        yield 0.1
        check("a body just moved is drawn on its own", set(alone) == {o.name}, alone)
        yield 0.8
        alone.clear()
        area.tag_redraw()
        yield 0.3
        moved = pixels("moved_new")
        check("... and with the others once it stands still", not alone, alone)
        draw._draw_all_edges = old_all
        area.tag_redraw()
        yield 0.5
        n = int((np.abs(moved - pixels("moved_old")).max(axis=2) > 0.25).sum())
        check("... where it stands now", n <= 60, n)
        draw._draw_all_edges = kept_draw
        o.hide_set(True)
        objs[30].select_set(True)
        area.tag_redraw()
        yield 0.5
        check("hiding and picking bodies remake the batches", sorted(len(g["lo"]) for g in draw._edge_groups.values()) == [19, 20],
              [len(g["lo"]) for g in draw._edge_groups.values()])
        from blender_nurbs import measurebg, measureinfo
        for ob in objs:
            ob.hide_set(False)
            ob.select_set(True)
        measureinfo._cache.clear()
        measurebg.flush()
        with over():
            first = measureinfo.current(ctx)
        seen = first.get("measuring")
        for _ in range(100):
            yield 0.1
            with over():
                now = measureinfo.current(ctx)
            if not now.get("measuring"):
                break
        with over():
            measureinfo._cache.clear()
            want = measureinfo.gather(ctx)
        V = lambda i: sum(v for v, _, _ in i["solids"])
        check("many selected bodies are measured in the background", seen == (0, 40) and not now.get("measuring")
              and len(now["solids"]) + len(now["sheets"]) == 40 and abs(V(now) - V(want)) < 1e-6 * V(want), (seen, len(now["solids"]), V(now), V(want)))
        measureinfo._cache.clear()
        measurebg.flush()
        ask0, measureinfo.ASK = measureinfo.ASK, 30
        area.tag_redraw()
        yield 1.0
        with over():
            info = measureinfo.current(ctx)
            idle = not measurebg.DONE and not measurebg.busy()
            pressed = bpy.ops.nproto.measure_selection()
        check("over the limit nothing is measured before the button", info.get("ask") == 40 and idle and pressed == {'FINISHED'},
              (info.get("ask"), idle, pressed))
        for _ in range(100):
            yield 0.1                          # (only the view's redraws ask for it)
            if len(measurebg.DONE) == 40 and not measurebg.busy():
                break
        with over():
            now = measureinfo.current(ctx)
        check("... after it all are, in the background", not now.get("ask") and not now.get("measuring")
              and abs(V(now) - V(want)) < 1e-6 * V(want), (now.get("ask"), now.get("measuring"), len(measurebg.DONE)))
        measureinfo.ASK = ask0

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
