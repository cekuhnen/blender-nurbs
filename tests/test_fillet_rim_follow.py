"""An edge fillet round a whole smooth rim follows the rim when the cut that
makes it moves and crosses the seams between the body's patches elsewhere
(kernel/rimpick.py; Blend Files/FILLET BREAD.blend: 14 edges picked, 16 after the
cutting curve moved up -- two left out, SM_ERR 1001, or a seam rounded instead).
A SubD to BREP body cut at one height, its rim filleted, then the base put at
other heights, as an upstream edit does:
    python3 tools/run_headless.py tests/test_fillet_rim_follow.py"""
import json, math, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, jobs, repick, steps, store
from blender_nurbs.kernel import rimpick

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra, flush=True)
    ok &= bool(cond)

ctx = bpy.context
S = ctx.scene.nproto_settings
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
S.subd_background, S.subd_delay = False, 0.0
R = 0.04


def body():
    """A lumpy block of 54 quads as a solid."""
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    o = ctx.active_object
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.subdivide(number_cuts=2)
    bpy.ops.object.mode_set(mode='OBJECT')
    for v in o.data.vertices:
        x, y, z = v.co
        v.co = (1.5 * x + 0.25 * math.sin(2.0 * y + z), y + 0.3 * math.sin(2.5 * x) * (1.0 + 0.3 * z),
                z * (1.0 + 0.2 * math.sin(1.7 * x + y)))
    o.data.update()
    bpy.ops.nproto.subd_to_brep()
    return store.brep_to_text(store.get_brep(ctx.active_object))


def cut(text, h):
    """The body without what is above z = h."""
    a = store.new_object_text(ctx, "Body", text)
    bpy.ops.nproto.add_primitive(kind="BOX", width=18.0, depth=18.0, height=9.0)
    box = ctx.active_object
    box.location = (0.0, 0.0, h + 4.5)
    ctx.view_layer.update()
    bpy.ops.nproto.boolean(operation="DIFFERENCE", names=json.dumps([a.name, box.name]))
    return store.brep_to_text(store.get_brep(ctx.active_object))


def rim(b, h):
    P = [np.array([e.point_at(t) for t in np.linspace(*e.parameter_range(), 5)], float) for e in b.edges()]
    return [i for i, p in enumerate(P) if np.abs(p[:, 2] - h).max() < 1e-5]


def filleted(text, idx=None, h=None, radius=R):
    S.construction_history = True
    o = store.new_object_text(ctx, "Cut", text)
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    ctx.view_layer.objects.active = o
    ids = rim(store.get_brep(o), h) if idx is None else idx
    r = bpy.ops.nproto.edge_fillet(inputs=json.dumps([[o.name, f"E{i}"] for i in ids]), radius=radius)
    assert r == {'FINISHED'}, r
    return o


def moved(o, text):
    """o rebuilt on another base; the error or None."""
    o[features.PROP_BASE] = text
    try:
        features.rebuild(o, ctx, force=True)
    except Exception as exc:
        return str(exc)


def as_older(o):
    """o's fillet step as saved before its rims were kept."""
    d = json.loads(o[steps.PROP_RIMS])
    for e in d.values():
        del e["rims"]
    o[steps.PROP_RIMS] = json.dumps(d)


vol = lambda b: abs(b.volume(1e-5))
mids_of = lambda o: json.loads(o[features.PROP_STACK])[0]["params"]["mids_local"]

S.construction_history = False
B = body()
H0 = 0.25
heights = [H0, 0.35, 0.45, 0.55, 0.65, 0.1, -0.1]
bases = {h: cut(B, h) for h in heights}
count = {h: len(rim(store.brep_from_text(t), h)) for h, t in bases.items()}
check("the case: the rim has more edges at another height", max(count.values()) > count[H0], count)

ref = {h: store.get_brep(filleted(bases[h], h=h)) for h in heights}
o = filleted(bases[H0], h=H0)
rims = steps.picked_rims(o, mids_of(o))
check("the picks are kept as one whole rim", [len(r["picks"]) for r in rims] == [count[H0]], len(rims))

for h in heights[1:] + [H0]:
    err = moved(o, bases[h])
    b = store.get_brep(o)
    check(f"cut at {h}: the whole rim ({count[h]} edges) filleted, as when picked there",
          err is None and b.is_manifold_solid() and b.face_count() == ref[h].face_count()
          and abs(vol(b) - vol(ref[h])) < 1e-5 * vol(ref[h]) and not steps.doubtful_steps(o),
          (err, b.face_count(), ref[h].face_count(), vol(b), vol(ref[h]), steps.doubtful_steps(o)))

# what Re-pick shows is what the rebuild takes
for h in heights:
    t = store.new_object_text(ctx, "T", bases[h])
    got = repick.resolve(t, features.stack(o)[0], steps.picked_rims(o, mids_of(o)))
    check(f"Re-pick at {h} shows the whole rim", {i for i, _, _ in got} == set(rim(store.get_brep(t), h)), len(got))

# a step from before rims were kept (no "rims" beside its fillet faces)
other = next(h for h in heights if count[h] != count[H0])
o = filleted(bases[H0], h=H0)
as_older(o)
err = moved(o, bases[other])
check("an older step: its closed ring of fillet faces tells the whole rim",
      err is None and abs(vol(store.get_brep(o)) - vol(ref[other])) < 1e-5 * vol(ref[other]), err)
check("... and it is kept from then on", all(e.get("rims") for e in json.loads(o[steps.PROP_RIMS]).values()))

# part of a rim stays part of it
b = store.brep_from_text(bases[H0])
part = rim(b, H0)[:3]
check("some edges of a rim are no whole rim", rimpick.rims_among(b, b.edges(), part) == [])

# distances to an outline 16 points at a time: the same numbers, bit for bit, as point by point
def dist_one_by_one(P, Q):
    a, ab = Q, np.roll(Q, -1, axis=0) - Q
    den = np.maximum((ab * ab).sum(axis=1), 1e-300)
    return np.array([np.linalg.norm(a + np.clip(((p - a) * ab).sum(axis=1) / den, 0.0, 1.0)[:, None] * ab - p,
                                    axis=1).min() for p in P])
rng = np.random.default_rng(7)
same = [np.array_equal(rimpick._dist(P, Q), dist_one_by_one(P, Q))
        for P, Q in ((rng.normal(size=(n, 3)), rng.normal(size=(m, 3))) for n, m in ((96, 96), (5, 96), (37, 12), (96, 3)))]
check("distances to an outline in chunks: the same as point by point", all(same), same)

# corners: a box's top edges are picked one by one
bpy.ops.nproto.add_primitive(kind="BOX", width=2.0, depth=1.0, height=1.0)
b = store.get_brep(ctx.active_object)
check("the edges round a box's top are no smooth rim", rimpick.rims_among(b, b.edges(), list(range(12))) == [])

# both rims of a cylinder, then a taller, wider one: each its own
def cylinder(r, h):
    S.construction_history = False
    bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=r, height=h, caps=True)
    return store.brep_to_text(store.get_brep(ctx.active_object))
c0, c1 = cylinder(1.0, 1.0), cylinder(1.2, 3.0)
b = store.brep_from_text(c0)
circ = sorted({i for q in rimpick.outlines(b) for i in q.ids})
o = filleted(c0, idx=circ, radius=0.1)
check("a cylinder's two rims", len(steps.picked_rims(o, mids_of(o))) == 2, circ)
want = vol(store.get_brep(filleted(c1, idx=circ, radius=0.1)))
err = moved(o, c1)
check("both follow a taller, wider cylinder", err is None and abs(vol(store.get_brep(o)) - want) < 1e-5 * want,
      (err, vol(store.get_brep(o)), want))
o = filleted(c0, idx=circ, radius=0.1)
as_older(o)
check("an older step with two rims: a pick for each", sorted(r["picks"] for r in steps.picked_rims(o, mids_of(o))) == [[0], [1]])
err = moved(o, c1)
check("... and both follow", err is None and abs(vol(store.get_brep(o)) - want) < 1e-5 * want, (err, vol(store.get_brep(o)), want))

# Set Origin moves the kept rims with the picks
from mathutils import Vector
p0 = np.array(steps.picked_rims(o, mids_of(o))[0]["pts"])
steps.move_rims(o, [mids_of(o)], lambda q: [q[0] + 1.0, q[1], q[2]])
new = [[q[0] + 1.0, q[1], q[2]] for q in mids_of(o)]
p1 = steps.picked_rims(o, new)
check("the kept rims move with the body's origin", p1 and np.allclose(np.array(p1[0]["pts"]) - p0, [1.0, 0.0, 0.0]))

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
