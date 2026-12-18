"""Edge fillet of the rim between the band and the walls of a joined Loft Rails
body (fillet_loft_band.sm.gz, from Test_fillet_ClassA-ProtoNurbs.blend: a
closed solid 0.8 m wide, back plate, band round it, walls up to a domed front).
Join split the band into eight pieces of one surface wherever a wall seam meets
it, so at each of the rim's eight joints two tangent seams cross it at once.
The kernel's fillet failed there with SM_ERR 1001 from r = 0.02 on and kinked
the corners by up to 13 deg once the band was merged. The worker merges the
band's pieces (exact) and rolls its own ball round the rim (rimfillet.py),
the band now one closed face trimmed in the kernel's seam form.
    python3 tools/run_headless.py tests/test_fillet_loft_band.py"""
import gzip, json, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import store
from blender_nurbs.square import _foot

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
ctx.scene.nproto_settings.construction_history = False
with gzip.open(os.path.join(ROOT, "tests", "data", "fillet_loft_band.sm.gz"), "rt") as f:
    text = f.read()
b0 = store.get_brep(store.new_object_text(ctx, "Body", text))
V0 = b0.volume(1e-6)
MID = [21, 30, 18, 38, 27, 36, 24, 32]           # band | walls
FRONT = [20, 28, 16, 37, 26, 34, 22, 31]         # walls | domed front
BACK = [0, 2, 3, 5, 7, 9, 10, 11]                # back plate | band


def rim_points(idx):
    """A fixed number of points along each of the rim's edges (picks on later bodies)."""
    E = b0.edges()
    return [np.array([E[i].point_at(t) for t in np.linspace(*E[i].parameter_range(), 3000)], float) for i in idx]


def edges_on(o, pts, tol=5e-4):
    out = []
    for j, e in enumerate(store.get_brep(o).edges()):
        if len(e.faces()) != 2:
            continue
        qs = [np.array(e.point_at(t), float) for t in np.linspace(*e.parameter_range(), 7)[1:-1]]
        if all(min(float(np.linalg.norm(P - q, axis=1).min()) for P in pts) <= tol for q in qs):
            out.append(j)
    return out


def fillet(o, idx, radius):
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    ctx.view_layer.objects.active = o
    try:
        return bpy.ops.nproto.edge_fillet(inputs=json.dumps([[o.name, f"E{i}"] for i in idx]),
                                          shape="CIRCULAR", radius=radius, continuity="2")
    except RuntimeError as exc:
        return str(exc)


def normal(face, p):
    S = face.surface()
    u, v = _foot(S, np.array(p, float), None)
    (u0, u1), (v0, v1) = S.u_domain(), S.v_domain()
    n = np.array(face.outward_normal_at_uv(min(max(u, u0), u1), min(max(v, v0), v1)), float)
    return n / np.linalg.norm(n)


def new_faces(before, after):
    inputs = list(before.faces())
    def on_input(f):
        q = f.interior_point()
        q = (q.x, q.y, q.z) if hasattr(q, "x") else tuple(q)
        return min(g.closest_point(q)[1] for g in inputs) < 1e-6
    return [f for f in after.faces() if not on_input(f)], on_input


def rails(before, after):
    """(fillet faces, rail edges against the input faces, worst angle between fillet and face there)"""
    fil, on_input = new_faces(before, after)
    worst, n = 0.0, 0
    for f in fil:
        for e in f.edges():
            fs = e.faces()
            if len(fs) != 2:
                continue
            other = fs[0] if fs[1] == f else fs[1]
            if not on_input(other):
                continue
            n += 1
            for t in np.linspace(*e.parameter_range(), 9)[1:-1]:
                p = np.array(e.point_at(t), float)
                worst = max(worst, float(np.degrees(np.arccos(np.clip(normal(f, p) @ normal(other, p), -1, 1)))))
    return len(fil), n, worst


# the rim alone, at the reported radius and twice it
dv = {}
for radius in (0.02, 0.04):
    o = store.new_object_text(ctx, "Body", text)
    res = fillet(o, MID, radius)
    check(f"band rim at {radius}: filleted", res == {'FINISHED'}, res)
    if res != {'FINISHED'}:
        continue
    b = store.get_brep(o)
    check(f"band rim at {radius}: a closed solid", b.is_manifold_solid())
    nf, nr, worst = rails(b0, b)
    check(f"band rim at {radius}: one strip per wall patch", nf == 8, nf)
    check(f"band rim at {radius}: tangent along its rails (< 0.1 deg)", nr >= 16 and worst < 0.1,
          f"{nr} rail edges, {worst:.4f} deg")
    dv[radius] = V0 - b.volume(1e-6)
if len(dv) == 2:
    # a rolling ball: what it takes off grows as r squared (exactly: the section scales)
    check("volume taken off grows as r^2", abs(dv[0.04] / dv[0.02] - 4.0) < 0.05, f"{dv[0.04] / dv[0.02]:.4f}")
    # the section between two faces at angle th: r^2 (tan(th/2) - th/2); 34-44 deg along 2.4 m of rim
    check("volume taken off as the section says", 1.1e-5 < dv[0.02] < 1.45e-5, f"{dv[0.02]:.4e}")

# too large: refused with a clear reason, the object as it was
o = store.new_object_text(ctx, "Body", text)
res = fillet(o, MID, 0.05)
check("at 0.05: refused, smaller radius suggested", isinstance(res, str) and "smaller radius" in res, res)
check("at 0.05: the object unchanged", store.get_brep(o).face_count() == b0.face_count(), store.get_brep(o).face_count())

# the band rim first, then the front and back rims
o = store.new_object_text(ctx, "Body", text)
seq = [fillet(o, MID, 0.02)]
for rim in (FRONT, BACK):
    seq.append(fillet(o, edges_on(o, rim_points(rim)), 0.02))
check("band, front, back rims in turn: all filleted", all(r == {'FINISHED'} for r in seq), seq)
check("band, front, back rims in turn: a closed solid", store.get_brep(o).is_manifold_solid())

# the front and back rims first, then the band rim (its wall seams now bend 0.2 deg)
o = store.new_object_text(ctx, "Body", text)
seq = [fillet(o, BACK, 0.02), fillet(o, edges_on(o, rim_points(FRONT)), 0.02)]
pre = store.get_brep(o).copy()
seq.append(fillet(o, edges_on(o, rim_points(MID)), 0.02))
check("back, front, band rims in turn: all filleted", all(r == {'FINISHED'} for r in seq), seq)
if seq[-1] == {'FINISHED'}:
    b = store.get_brep(o)
    check("back, front, band rims in turn: a closed solid", b.is_manifold_solid())
    nf, nr, worst = rails(pre, b)
    check("band rim last: tangent along its rails (< 0.1 deg)", nf == 8 and worst < 0.1,
          f"{nf} faces, {worst:.4f} deg")

print("ALL OK" if ok else "SOME FAILED")
if not ok:
    sys.exit(1)
