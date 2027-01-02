"""Split into Bezier Patches (isodetach.py): a surface cut exactly at every
span line, as separate surfaces or one joined body:
    python3 tools/run_headless.py tests/test_split_bezier.py"""
import math, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, geom, isodetach as iso, steps, store
from blender_nurbs.kernel import load as _kl
sm = _kl(); ext = sm.blender_ext

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
history = lambda on: setattr(ctx.scene.nproto_settings, "construction_history", on)

def select(*objs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    ctx.view_layer.objects.active = objs[-1]

def wavy(name, du, dv, su, sv, weights=False, seed=3):
    nu, nv = du + su, dv + sv
    rng = np.random.default_rng(seed)
    pts = [(i + 0.15 * rng.standard_normal(), j + 0.15 * rng.standard_normal(), 0.5 * rng.standard_normal())
           for i in range(nu) for j in range(nv)]
    w = [float(0.6 + rng.random()) for _ in pts] if weights else None
    o = store.new_object(ctx, name, ext.surface_from_cvs(du, dv, pts, geom.clamped_uniform_knots(nu, du),
                                                         geom.clamped_uniform_knots(nv, dv), w))
    o[store.PROP_NATURAL] = 1
    return o

def shape(s):
    d = ext.surface_cvs(s)
    return int(d["degree_u"]), int(d["degree_v"]), int(d["count_u"]), int(d["count_v"])

def is_bezier(s):
    a, b, m, n = shape(s)
    return m == a + 1 and n == b + 1

def off(src, s, n=7):
    """Largest distance of a piece's points from the source surface."""
    (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
    worst = 0.0
    for a in np.linspace(0, 1, n):
        for b in np.linspace(0, 1, n):
            q = tuple(s.evaluate(u0 + (u1 - u0) * a, v0 + (v1 - v0) * b))
            f = sm.surface_closest_point(src, q)[0]
            f = f[0] if isinstance(f, (list, tuple)) and not isinstance(f[0], float) else f
            foot = np.array([f.x, f.y, f.z] if hasattr(f, "x") else f, float)
            worst = max(worst, float(np.linalg.norm(foot - np.array(q, float))))
    return worst

area = lambda o: store.get_brep(o).area(1e-7)
surf = lambda o: store.get_surfaces(o)[0]

# --- separate, no history
history(False)
for label, kw in (("degree 5 x 5, 4 x 2 spans", dict(du=5, dv=5, su=4, sv=2)),
                  ("rational degree 3 x 2, 3 x 3 spans", dict(du=3, dv=2, su=3, sv=3, weights=True))):
    o = wavy("W", **kw)
    src, A = iso.copy(surf(o)), area(o)
    want = kw["su"] * kw["sv"]
    select(o)
    r = bpy.ops.nproto.split_bezier()
    made = list(ctx.selected_objects)
    e = max(off(src, surf(m)) for m in made)
    check(f"{label}: {want} single-span patches of the same degrees, exact",
          r == {'FINISHED'} and len(made) == want and all(store.is_natural(m) and is_bezier(surf(m)) for m in made)
          and all(shape(surf(m))[:2] == (kw["du"], kw["dv"]) for m in made) and e < 1e-9
          and abs(sum(map(area, made)) - A) < 1e-6 * A, f"{len(made)} patches, off {e:.1e}")
    for m in made:
        bpy.data.objects.remove(m)

# one direction only; a single-span surface has nothing to split
o = wavy("OneWay", 3, 3, 3, 1); select(o)
bpy.ops.nproto.split_bezier()
check("3 x 1 spans: three patches", len(ctx.selected_objects) == 3 and all(is_bezier(surf(m)) for m in ctx.selected_objects))
o = wavy("Single", 4, 3, 1, 1); select(o)
txt, n0 = o[store.PROP_BREP], len(bpy.data.objects)
check("a single-span surface is left alone", bpy.ops.nproto.split_bezier() == {'CANCELLED'}
      and o[store.PROP_BREP] == txt and len(bpy.data.objects) == n0)

# closed (rational cylinder): no patch runs across the seam
bpy.ops.nproto.add_primitive(kind="CYLINDER"); cyl = ctx.active_object
src, A = iso.copy(surf(cyl)), area(cyl)
spans = len(iso.bezier_cuts(src)[0]), len(iso.bezier_cuts(src)[1]) + 1     # u closed (a cut at the seam), v open
select(cyl); r = bpy.ops.nproto.split_bezier(); made = list(ctx.selected_objects)
check("a closed cylinder splits at its seam too: every patch single-span",
      r == {'FINISHED'} and len(made) == spans[0] * spans[1] and all(is_bezier(surf(m)) for m in made)
      and abs(sum(map(area, made)) - A) < 1e-5 and max(off(src, surf(m)) for m in made) < 1e-9,
      f"{len(made)} patches from spans {spans}")

# several at once, a box among them is refused
a, b = wavy("A", 3, 3, 2, 1), wavy("B", 3, 3, 1, 2)
bpy.ops.nproto.add_primitive(kind="BOX"); box = ctx.active_object
select(a, b, box); bpy.ops.nproto.split_bezier()
check("two surfaces and a box: four patches, the box left as it is",
      len(ctx.selected_objects) == 4 and box not in ctx.selected_objects and store.get_brep(box).face_count() == 6)

# --- trimmed
def holed(name, su=4, sv=4):
    nu = 3 + su; nv = 3 + sv
    pts = [(-1 + 2 * i / (nu - 1), -1 + 2 * j / (nv - 1), 0.15 * math.sin(2.0 * i) * math.cos(j)) for i in range(nu) for j in range(nv)]
    o = store.new_object(ctx, name, ext.surface_from_cvs(3, 3, pts, geom.clamped_uniform_knots(nu, 3),
                                                         geom.clamped_uniform_knots(nv, 3), None))
    o[store.PROP_NATURAL] = 1
    bpy.ops.curve.primitive_bezier_circle_add(radius=0.45, location=(0.2, 0.1, 1)); c = ctx.active_object
    import json
    bpy.ops.nproto.trim(target=o.name, cutters=json.dumps([[c.name, "S0"]]), ref_point=(0.2, 0.1, 0), normal=(0, 0, 1),
                        view_dir=(0, 0, -1), action="DELETE")
    bpy.data.objects.remove(c)
    return o

h = holed("Holed"); A = area(h); select(h)
check("(the plane is trimmed)", not store.is_natural(h) and store.get_brep(h).face_count() == 1)
r = bpy.ops.nproto.split_bezier(); made = list(ctx.selected_objects)
nat = [m for m in made if store.is_natural(m)]
check("a trimmed surface: patches add up to it, the ones off the hole untrimmed, every carrier single-span",
      r == {'FINISHED'} and 12 <= len(made) <= 16 and abs(sum(map(area, made)) - A) < 1e-5
      and 0 < len(nat) < len(made) and all(is_bezier(surf(m)) for m in made), f"{len(made)} patches, {len(nat)} untrimmed")

# --- joined
o = wavy("Joined", 3, 3, 3, 2); A = area(o); select(o); n0 = len(bpy.data.objects)
r = bpy.ops.nproto.split_bezier(result_as="JOINED")
br = store.get_brep(o)
check("joined, no history: one body, six faces stitched along the span lines",
      r == {'FINISHED'} and len(bpy.data.objects) == n0 and br.face_count() == 6 and len(br.edges()) == 17
      and abs(area(o) - A) < 1e-6 * A, f"{br.face_count()} faces {len(br.edges())} edges")
h = holed("HoledJ"); A = area(h); select(h)
bpy.ops.nproto.split_bezier(result_as="JOINED")
check("joined, trimmed: one body with the same area", 12 <= store.get_brep(h).face_count() <= 17
      and abs(area(h) - A) < 1e-5, f"{store.get_brep(h).face_count()} faces")

# --- history
history(True)
o = wavy("Hist", 3, 3, 2, 2); select(o)
r = bpy.ops.nproto.split_bezier(); made = list(ctx.selected_objects)
check("history: four patches follow the hidden source", r == {'FINISHED'} and len(made) == 4 and o.hide_get()
      and all(features.history(m)["op"] == "iso_detach" for m in made))
o = wavy("HistJ", 3, 3, 2, 2); select(o)
r = bpy.ops.nproto.split_bezier(result_as="JOINED")
st = features.stack(o)
check("history, joined: a Bezier Patches step", r == {'FINISHED'} and [e["op"] for e in st] == ["split_bezier"]
      and steps.LABEL["split_bezier"](st[0]["params"]) == "Bezier Patches" and store.get_brep(o).face_count() == 4)
st.insert(0, {"op": "rebuild_surface", "inputs": [], "params": {"degree_u": 4, "degree_v": 3, "spans_u": 3, "spans_v": 2}})
features._write_stack(o, st); features.rebuild(o, ctx, force=True)
fs = store.get_brep(o).faces()
check("the step splits again at the new spans when a step before it changes them",
      len(fs) == 6 and all(is_bezier(f.surface()) and shape(f.surface())[:2] == (4, 3) for f in fs), f"{len(fs)} faces")
features.remove_step(o, 1); features.rebuild(o, ctx, force=True)
check("the step deleted: one untrimmed surface again", store.get_brep(o).face_count() == 1 and store.is_natural(o))

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
