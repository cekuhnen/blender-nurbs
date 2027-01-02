"""Edge Fillet on part of a tangent chain, Ends Cap / Run-out / Set Back
(kernel/partialfillet.py), on the joined Loft Rails body of
test_fillet_loft_band.py (fillet_loft_band.sm.gz: back plate, a band split
into eight pieces of one surface, eight wall patches, a domed front; every
rim crossed by tangent seams at its joints).

Picked alone, parts of its rims failed in the kernel (SM_ERR 1001: [27, 38, 18],
[18], [26], [7], ...) or came back open (the kernel carried the fillet a radius
past the vertex and closed nothing: [21], [27]). Each Ends mode has to give a
closed solid on every one of them from r = 0.01 to 0.03, tangent to both faces
away from the ends, its Run-out and Set Back ends meeting the sharp edge at the
vertex where it carries on; the step history replays the option.
    python3 tools/run_headless.py tests/test_fillet_partial_ends.py"""
import gzip, json, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, store
from blender_nurbs.ops_trim import partial_picks
from blender_nurbs.square import _foot

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
S = ctx.scene.nproto_settings
S.construction_history = False
with gzip.open(os.path.join(ROOT, "tests", "data", "fillet_loft_band.sm.gz"), "rt") as f:
    text = f.read()
b0 = store.get_brep(store.new_object_text(ctx, "Body", text))
V0 = b0.volume(1e-6)
lo, hi = (np.array(v, float) for v in b0.bounding_box())
SIZE = float(np.linalg.norm(hi - lo))
E0 = b0.edges()
PLATE = max(f.area(1e-6) for f in b0.faces() if f.surface().is_planar())     # the back plate
MID = [21, 30, 18, 38, 27, 36, 24, 32]           # band | walls
FRONT = [20, 28, 16, 37, 26, 34, 22, 31]         # walls | domed front
BACK = [0, 2, 3, 5, 7, 9, 10, 11]                # back plate | band
# kernel: these went through (open at their ends) / these failed with SM_ERR 1001
PICKS = [[27, 38], [38, 18], [21], [27], [38],
         [27, 38, 18], [24, 36, 27, 38, 18], [18, 30], [30, 21], [18], [26], [7]]
MODES = ("CAP", "RUNOUT", "SETBACK")


def pts(e, n=9):
    return np.array([e.point_at(t) for t in np.linspace(*e.parameter_range(), n)], float)


def chain_ends(idx):
    """The pick's two end vertices (the points only one picked edge reaches)."""
    allp = [p for i in idx for p in pts(E0[i], 2)]
    return [p for p in allp if sum(np.linalg.norm(p - q) < 1e-6 for q in allp) == 1]


def carried_on(idx):
    """The rim edges that carry the pick on past its ends (the sharp edge beyond each end)."""
    rim = next(r for r in (MID, FRONT, BACK) if idx[0] in r)
    out = []
    for v in chain_ends(idx):
        out += [i for i in rim if i not in idx and min(np.linalg.norm(p - v) for p in pts(E0[i], 2)) < 1e-6]
    return out


def fillet(o, idx, radius, ends, **kw):
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    ctx.view_layer.objects.active = o
    try:
        return bpy.ops.nproto.edge_fillet(inputs=json.dumps([[o.name, f"E{i}"] for i in idx]),
                                          shape="CIRCULAR", radius=radius, ends=ends, **kw)
    except RuntimeError as exc:
        return str(exc)


def normal(face, p):
    Sf = face.surface()
    u, v = _foot(Sf, np.array(p, float), None)
    (u0, u1), (v0, v1) = Sf.u_domain(), Sf.v_domain()
    n = np.array(face.outward_normal_at_uv(min(max(u, u0), u1), min(max(v, v0), v1)), float)
    return n / np.linalg.norm(n)


def on_input(f):
    q = f.interior_point()
    q = (q.x, q.y, q.z) if hasattr(q, "x") else tuple(q)
    return min(g.closest_point(q)[1] for g in b0.faces()) < 1e-6


def measure(b, ends_pts, ex):
    """(new faces: curved, flat; rail edges; worst angle (deg) between a curved new face and
    the face beside it, farther than ex from the pick's ends)"""
    curved = flat = nr = 0
    worst = 0.0
    for f in b.faces():
        if f.surface().is_planar():
            flat += f.area(1e-6) < 1e-3 * PLATE   # (a cap so small its middle lies by a face: by its size)
            continue
        if on_input(f):
            continue
        curved += 1
        for e in f.edges():
            fs = e.faces()
            if len(fs) != 2:
                continue
            other = fs[0] if fs[1] == f else fs[1]
            if not on_input(other):
                continue
            nr += 1
            for t in np.linspace(*e.parameter_range(), 25)[1:-1]:
                p = np.array(e.point_at(t), float)
                if min(np.linalg.norm(p - q) for q in ends_pts) < ex:
                    continue
                c = abs(float(normal(f, p) @ normal(other, p)))
                worst = max(worst, float(np.degrees(np.arccos(min(1.0, c)))))
    return curved, flat, nr, worst


def meets_at(b, v):
    """Does a new (fillet) face have a corner at the vertex v (its end reaches the sharp edge)?"""
    for f in b.faces():
        if on_input(f):
            continue
        for e in f.edges():
            if min(np.linalg.norm(p - v) for p in pts(e, 2)) < 1e-6 * SIZE:
                return True
    return False


def kept_edge(b, i):
    """The edge carrying the pick on is still there, whole and where it was."""
    P = pts(E0[i], 17)
    L0 = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    for e in b.edges():
        Q = pts(e, 17)
        if len(e.faces()) == 2 and abs(float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()) - L0) < 1e-6 * SIZE \
                and max(min(np.linalg.norm(P - q, axis=1)) for q in Q) < 1e-6 * SIZE:
            return True
    return False


# the option applies to part of a chain only
o = store.new_object_text(ctx, "Body", text)
check("partial pick seen: one edge of the band rim", partial_picks(json.dumps([[o.name, "E27"]])))
check("partial pick seen: three edges of the band rim", partial_picks(json.dumps([[o.name, f"E{i}"] for i in (27, 38, 18)])))
check("the whole band rim is no partial pick", not partial_picks(json.dumps([[o.name, f"E{i}"] for i in MID])))
bpy.data.objects.remove(o)

runs = [(idx, m, 0.02) for idx in PICKS for m in MODES]
runs += [(idx, m, r) for idx in ([27, 38, 18], [18], [21], [26], [7]) for m in MODES for r in (0.01, 0.03)]
removed = {}
for idx, mode, radius in runs:
    tag = f"{idx} {mode.lower()} r={radius}"
    o = store.new_object_text(ctx, "Body", text)
    res = fillet(o, idx, radius, mode)
    if res != {'FINISHED'}:
        check(f"{tag}: filleted", False, res)
        bpy.data.objects.remove(o)
        continue
    b = store.get_brep(o)
    ends = chain_ends(idx)
    curved, flat, nr, worst = measure(b, ends, 2.0 * radius)
    good = b.is_manifold_solid() and worst < 0.1 and nr >= 2
    if mode == "CAP":
        good &= flat == 2                                  # a flat cap at each end
    else:
        good &= flat == 0 and all(meets_at(b, v) for v in ends)    # down to the vertex: no cap, no gap
    good &= all(kept_edge(b, i) for i in carried_on(idx))  # the sharp edge past the ends as it was
    dv = V0 - b.volume(1e-6)
    good &= dv > 0
    removed[(tuple(idx), mode, radius)] = dv
    check(f"{tag}: closed, tangent away from the ends, joined at the vertex", good,
          f"solid {b.is_manifold_solid()}, {curved} fillet faces, {flat} caps, {worst:.4f} deg, dV {dv:.3e}")
    bpy.data.objects.remove(o)

# the cap keeps the full radius to the vertex, set back stops short, run-out tapers over the edge
for idx in ([27, 38, 18], [21], [26]):
    k = lambda m: removed.get((tuple(idx), m, 0.02))
    if None not in (k("CAP"), k("SETBACK"), k("RUNOUT")):
        check(f"{idx}: material taken off cap > set back > run-out", k("CAP") > k("SETBACK") > k("RUNOUT"),
              f"{k('CAP'):.3e} {k('SETBACK'):.3e} {k('RUNOUT'):.3e}")

# too large a ball for the body (it cuts the band's far wall, as on the whole rim): refused,
# not handed to the kernel, which would carry the fillet on past the ends
for mode in MODES:
    o = store.new_object_text(ctx, "Body", text)
    v = store.get_brep(o).volume(1e-6)
    try:
        res = fillet(o, [27, 38, 18], 0.05, mode)
    except RuntimeError as exc:
        res = str(exc)
    check(f"r=0.05, {mode.lower()}: refused, body left as it was", res != {'FINISHED'}
          and abs(store.get_brep(o).volume(1e-6) - v) <= 1e-12 * abs(v), res)
    bpy.data.objects.remove(o)

# Set Back: its distance in radii; bridges of their own (G2 to the fillet: one surface cut there)
o = store.new_object_text(ctx, "Body", text)
res = fillet(o, [21], 0.02, "SETBACK", end_setback=6.0)
check("set back 6 radii: filleted", res == {'FINISHED'}, res)
if res == {'FINISHED'}:
    d6 = V0 - store.get_brep(o).volume(1e-6)
    d3 = removed.get(((21,), "SETBACK", 0.02))
    check("set back 6 radii takes off less than 3", d3 is not None and d6 < d3, f"{d6:.3e} < {d3}")
    curved, flat, _, _ = measure(store.get_brep(o), chain_ends([21]), 0.04)
    check("set back: fillet + two bridges", curved == 3 and flat == 0, f"{curved} curved, {flat} flat")
bpy.data.objects.remove(o)

# the step history replays Ends
S.construction_history = True
for mode in MODES:
    o = store.new_object_text(ctx, "Body", text)
    res = fillet(o, [27, 38, 18], 0.02, mode)
    if res != {'FINISHED'}:
        check(f"history, {mode.lower()}: filleted", False, res)
        continue
    st = features.stack(o)
    p = st[-1]["params"] if st else {}
    check(f"history, {mode.lower()}: the step keeps Ends", p.get("ends") == mode and p.get("ends_setback"), p.get("ends"))
    v1 = store.get_brep(o).volume(1e-6)
    try:
        features.rebuild(o, ctx, force=True)
        err = None
    except Exception as exc:
        err = str(exc)
    b = store.get_brep(o)
    v2 = b.volume(1e-6)
    check(f"history, {mode.lower()}: replayed the same", err is None and b.is_manifold_solid()
          and abs(v2 - v1) <= 1e-9 * abs(v1), f"{err or ''} {v1:.9e} -> {v2:.9e}")

# the Feature box: Ends and Set Back of the step just made (Set Back, 3 radii)
from blender_nurbs import history_ui, steps


def last():
    return features.stack(o)[-1]["params"]


def vol():
    return store.get_brep(o).volume(1e-6)


history_ui.sync_step(o, len(features.stack(o)) - 1)
pg = o.nproto_step
check("box: shows the step's Ends", pg.ends == "SETBACK" and abs(pg.ends_setback - 3.0) < 1e-5, (pg.ends, pg.ends_setback))
v3 = vol()
pg.ends_setback = 1.5
v15 = vol()
check("box: a shorter set back takes off more", pg.error == "" and v15 < v3 and abs(last()["ends_setback"] - 0.03) < 1e-7,
      (pg.error, v3, v15, last()["ends_setback"]))
pg.radius = 0.01
check("box: Set Back stays in radii when the radius changes", pg.error == "" and abs(last()["ends_setback"] - 0.015) < 1e-7,
      (pg.error, last()["ends_setback"]))
pg.radius = 0.02
pg.ends = "CAP"
vc = vol()
check("box: Cap takes off the most", pg.error == "" and last()["ends"] == "CAP" and vc < v15
      and store.get_brep(o).is_manifold_solid(), (pg.error, vc, v15))
name = lambda p: steps.LABEL["edge_fillet"](p)
check("label: cap, but not on a chamfer", "cap" in name(last()) and "cap" not in name(dict(last(), shape="CHAMFER")), name(last()))

# a step without Ends (a whole rim) does not get them from the box
bpy.data.objects.remove(o)
o = store.new_object_text(ctx, "Body", text)
res = fillet(o, MID, 0.02, "CAP")
check("whole rim: filleted, no Ends kept", res == {'FINISHED'} and not last().get("ends"), res)
if res == {'FINISHED'}:
    history_ui.sync_step(o, len(features.stack(o)) - 1)
    o.nproto_step.radius = 0.015
    check("whole rim: the box adds no Ends", o.nproto_step.error == "" and not last().get("ends")
          and abs(last()["radius"] - 0.015) < 1e-7, (o.nproto_step.error, last().get("ends")))
S.construction_history = False

print("ALL OK" if ok else "SOME FAILED")
if not ok:
    sys.exit(1)
