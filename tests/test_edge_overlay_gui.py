"""The edge overlay drawn from kept batches looks as it did drawn point by point, in a window (it opens for
~15 s): perspective from afar (one matrix), from close up (the chord pull: each point moved), orthographic;
a batch is made once per shape, and again after an edit:
    python3 tools/run_headless.py tests/test_edge_overlay_gui.py
Screenshots go next to the results (the path is printed)."""
import json, os, subprocess, sys, tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = "--edge-gui" in sys.argv


def background():
    tmp = tempfile.mkdtemp(prefix="nproto_edge_gui_")
    blend, out = os.path.join(tmp, "empty.blend"), os.path.join(tmp, "results.json")
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cmd = [bpy.app.binary_path, "--factory-startup", "--window-geometry", "0", "0", "1400", "900", blend,
           "--python", os.path.abspath(__file__), "--", "--edge-gui", out]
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
    from blender_nurbs import draw, features, sections, store

    out = sys.argv[sys.argv.index("--edge-gui") + 1]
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

    new_edges, pull = draw._draw_edges, draw._pull_matrix
    used = {"matrix": 0, "points": 0}

    def counted(obj, bias):
        T = pull(obj, bias)
        used["matrix" if T is not None else "points"] += 1
        return T
    draw._pull_matrix = counted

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
        ctx.scene.nproto_settings.construction_history = True
        with over():
            bpy.ops.nproto.add_primitive(kind='BOX', width=4.0, depth=3.0, height=2.0)
            box = ctx.view_layer.objects.active
            n = len(store.get_brep(box).edges())
            bpy.ops.nproto.edge_fillet('EXEC_DEFAULT', True, shape="CIRCULAR", radius=0.4,
                                       inputs=json.dumps([[box.name, f"E{i}"] for i in range(n)]))
            bpy.ops.nproto.add_primitive(kind='CYLINDER')
            cyl = ctx.view_layer.objects.active
            cyl.location, cyl.rotation_euler, cyl.scale = (3.5, 1.0, 0.5), (0.4, 0.3, 0.2), (1.0, 1.4, 0.7)
        yield 2.5                                           # (the exact meshes are in)
        store.write_mesh(box, store.get_brep(box), ctx, exact=True)
        centre = Vector((1.5, 0.5, 0.5))
        views = (("afar", 'PERSP', 16.0, "matrix"), ("close", 'PERSP', 0.05, "points"), ("ortho", 'ORTHO', 12.0, "matrix"))
        for name, kind, dist, how in views:
            r3.view_perspective = kind
            r3.view_rotation = Euler((1.05, 0.0, 0.7)).to_quaternion()
            r3.view_location = centre if name != "close" else Vector((2.0, -1.5, 1.0)) + Vector((-0.3, 0.2, -0.2))
            r3.view_distance = dist
            got = {}
            for label, fn in (("old", old_edges), ("new", new_edges)):
                draw._draw_edges = fn
                area.tag_redraw()
                yield 0.5
                used.update(matrix=0, points=0)
                area.tag_redraw()
                yield 0.4
                got[label] = pixels(f"{name}_{label}")
                if label == "new":
                    check(f"{name}: drawn by {how}", used[how] > 0 and used["matrix" if how == "points" else "points"] == 0,
                          dict(used))
            d = np.abs(got["old"] - got["new"]).max(axis=2)      # (a few pixels: the matrix rounds in float32)
            dark = int((got["new"].max(axis=2) < 0.2).sum())
            check(f"{name}: the same picture as point by point", int((d > 0.1).sum()) <= 20 and dark > 300,
                  (int((d > 0.1).sum()), "pixels differ;", dark, "dark pixels"))
        draw._draw_edges = new_edges
        r3.view_perspective, r3.view_location, r3.view_distance = 'PERSP', centre, 16.0
        area.tag_redraw()
        yield 0.4
        kept = draw._edge_batches[box.session_uid]
        with over():
            t = time.perf_counter()
            bpy.ops.wm.redraw_timer(type='DRAW', iterations=20)
            per = (time.perf_counter() - t) / 20
        check("redraws keep the batch", draw._edge_batches[box.session_uid][2] is kept[2], f"{1e3 * per:.2f} ms a redraw")
        with over():
            features.rebuild(box, ctx, force=True)
        area.tag_redraw()
        yield 0.6
        now = draw._edge_batches[box.session_uid]
        check("a rebuilt body gets a new batch", now[0] is not kept[0] and now[2] is not kept[2] and len(now[1]) == len(kept[1]),
              (len(now[1]), len(kept[1])))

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
