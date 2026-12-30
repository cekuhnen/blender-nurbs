"""Thicken and Offset: the side on mirrored objects, walls of a smooth sheet that
stay on it, a wall thicker than the surface's radius refused with the reason:
    python3 tools/run_headless.py tests/test_thicken.py"""
import gzip, json, math, os, sys, time
import bpy
import numpy as np
from mathutils import Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, geom, ops, store, subsel

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
bpy.context.scene.unit_settings.system = 'METRIC'
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
MIRROR = Matrix.Rotation(math.pi, 4, 'X') @ Matrix.Diagonal((-1, -1, -1, 1))      # as the user's file has it: x -> -x

def sel(*obs):
    for o in list(ctx.selected_objects): o.select_set(False)
    for o in obs: o.hide_set(False); o.select_set(True)
    ctx.view_layer.objects.active = obs[0]; ctx.view_layer.update()

def run(op, o, **kw):
    """(result object or None, the error text)"""
    c = o.copy(); c.data = o.data.copy(); ctx.collection.objects.link(c)      # Thicken hides what it was made from
    before = set(bpy.data.objects); sel(c)
    try: getattr(bpy.ops.nproto, op)(**kw)
    except RuntimeError as exc: return None, str(exc)
    made = [x for x in bpy.data.objects if x not in before]
    return (made[0] if made else None), ""

def brep(o): return store.get_brep(o)
MESH_TOL = 1.5e-4      # the preview goes by the mesh's normals: ~0.1 mm off where the panel bends at 1.2 mm
def solid(o): return bool(brep(o).is_manifold_solid())
def vol(o): return abs(brep(o).volume(1e-5)) * abs(geom.world_matrix(o).to_3x3().determinant())

def dists(o, P):
    """Distance of the world points P from o (placed by a rigid or mirrored, evenly scaled matrix)."""
    M = np.array(geom.world_matrix(o), float); A = np.linalg.inv(M); k = abs(np.linalg.det(M[:3, :3])) ** (1 / 3)
    F = brep(o).faces()
    return np.array([min(f.closest_point(tuple(map(float, A[:3, :3] @ p + A[:3, 3])))[1] for f in F) * k for p in P])

def preview(o, n=40):
    """n points of o's mesh and the directions the preview moves them in."""
    V, W, _, sharp = ops.offset_frame(o)
    i = np.nonzero(~sharp)[0]; i = i[::max(1, len(i) // n)]
    return V[i], W[i]

def side_ok(src, res, d, tol):
    P, W = preview(src)
    e = float(dists(res, P + d * W).max())
    if e >= tol: print("   off by", e)
    return e < tol

def runs_wild(src, res, t):
    """The farthest the result's mesh goes from the sheet, less t."""
    M = np.array(geom.world_matrix(res), float); me = res.data
    V = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    return float(dists(src, V[::max(1, len(V) // 300)]).max()) - t

# -- the user's lofted panel, mirrored, 11.2 mm radius at its lower corners ----
TEXT = gzip.open(os.path.join(ROOT, "tests", "data", "thicken_mirrored.sm.gz"), "rt").read()
def panel(name, M):
    o = store.new_object_text(ctx, name, TEXT, M); o["nproto_natural"] = 1
    ctx.view_layer.update(); return o

src = panel("panel", MIRROR)
off, err = run("offset", src, distance=-0.01)
check("offset 10 mm inward of the mirrored panel", off is not None and side_ok(src, off, -0.01, 1e-5), err)
t0 = time.perf_counter()
out, err = run("thicken", off, distance=0.01)
check("+10 mm on it: a closed solid of 6 faces on the side the preview shows (was SM_ERR 1001)",
      out is not None and solid(out) and brep(out).face_count() == 6 and side_ok(off, out, 0.01, MESH_TOL), err)
check("... back on the panel it came from, no spikes", out is not None and dists(out, preview(src)[0]).max() < 2e-5
      and runs_wild(off, out, 0.01) < 1e-4, out and runs_wild(off, out, 0.01))
bad, err = run("thicken", off, distance=-0.01)
check("-10 mm (inward): refused, with the 1.2 mm radius and where", bad is None and "too thick for this side" in err
      and ("1.2 mm" in err or "1.19 mm" in err or "0.0012 m" in err) and "-1.8" in err, err.strip())
bad, err = run("thicken", off, distance=-0.003)
check("-3 mm: refused at once (the kernel never came back)", bad is None and "too thick" in err, err.strip()[:60])
thin, err = run("thicken", off, distance=-0.001)
check("-1 mm fits under the radius: a solid", thin is not None and solid(thin) and side_ok(off, thin, -0.001, MESH_TOL), err)
sym, err = run("thicken", off, distance=0.002, symmetric=True)
check("symmetric 2 mm: both skins there", sym is not None and solid(sym) and side_ok(off, sym, 0.001, MESH_TOL)
      and side_ok(off, sym, -0.001, MESH_TOL), err)
bad, err = run("thicken", off, distance=0.01, symmetric=True)
check("symmetric 10 mm: refused (5 mm go inward)", bad is None and "too thick" in err, err.strip()[:60])
for d in (0.01, -0.01):
    r, err = run("thicken", src, distance=d)
    check(f"the panel itself {d * 1000:+.0f} mm: right side, no spikes (was up to 578 mm off)",
          r is not None and solid(r) and side_ok(src, r, d, MESH_TOL) and runs_wild(src, r, 0.01) < 1e-4,
          r and runs_wild(src, r, 0.01) or err)

# -- their loft, not mirrored: a spike at a corner (11 mm at -20 mm) in a "closed solid" of 6 faces --
loft = store.new_object_text(ctx, "loft", gzip.open(os.path.join(ROOT, "tests", "data", "thicken_loft_corner.sm.gz"), "rt").read())
loft["nproto_natural"] = 1; ctx.view_layer.update()
CORNERS = [np.array(e.point_at(t), float) for e in brep(loft).faces()[0].edges() for t in e.parameter_range()]
for d in (0.01, -0.01, -0.02):
    r, err = run("thicken", loft, distance=d)
    far = 9.0
    if r is not None:
        Q = np.array([v.co for v in r.data.vertices])
        far = float(dists(loft, Q[np.min([np.linalg.norm(Q - c, axis=1) for c in CORNERS], axis=0) < 0.05]).max()) - abs(d)
    check(f"loft {d * 1000:+.0f} mm: right side, every corner clean", r is not None and solid(r)
          and side_ok(loft, r, d, MESH_TOL) and far < 5e-5, err or far)

# -- history: an edited step keeps its side; one saved before keeps the old one --
if out is not None:
    out.nproto_feature.distance = 0.02; features.rebuild(out, ctx)
    check("feature edit to 20 mm keeps the side", solid(out) and side_ok(off, out, 0.02, MESH_TOL)
          and features.history(out)["params"].get("by_normal") is True, features.history(out)["params"])
old = store.new_object_text(ctx, "old", features.run("thicken", [(src, "SURF")], {"distance": 0.01})[1],
                            geom.world_matrix(src))
check("a step saved without by_normal keeps the side it was made on", solid(old) and side_ok(src, old, -0.01, MESH_TOL))

# -- other placements, trimmed / flipped / joined faces -------------------------
def sheet(name, pts, M=Matrix()):
    from blender_nurbs.kernel import ext, sm
    s = ext.surface_from_cvs(1, 1, [tuple(map(float, p)) for p in pts], [0, 0, 1, 1], [0, 0, 1, 1], None)
    o = store.new_object(ctx, name, s, M); ctx.view_layer.update(); return o

FLAT = [(0, 0, 0), (0, 3, 0), (2, 0, 0), (2, 3, 0)]
S2 = Matrix.Translation((5, 4, 3)) @ Matrix.Rotation(0.7, 4, 'Y') @ Matrix.Diagonal((-2, 2, 2, 1))
UNEVEN = Matrix.Translation((1, 2, 3)) @ Matrix.Diagonal((-2, 1, 1, 1))
def dist_flat(src, res, d):
    """Do the flat sheet's points, moved d along the preview, lie on res (world space, any matrix)?"""
    P, W = preview(src); M = np.array(geom.world_matrix(res), float)
    V = np.array([v.co for v in res.data.vertices]) @ M[:3, :3].T + M[:3, 3]
    h = (V - P[0]) @ W[0]
    return abs((h.max() if d > 0 else h.min()) - d) < 1e-5
for name, M, v in (("mirrored, scale 2, turned", S2, 24.0), ("mirrored, uneven scale", UNEVEN, 12.0), ("plain", Matrix(), 6.0)):
    for natural in (1, 0):
        for op in ("thicken", "offset"):
            o = sheet("flat", FLAT, M); o["nproto_natural"] = natural
            if op == "offset" and natural:
                continue
            r, err = run(op, o, distance=0.1)
            check(f"{op} {'plain' if natural else 'trimmed'} face, {name}: side and distance", r is not None
                  and dist_flat(o, r, 0.1) and (op == "offset" or (solid(r) and abs(vol(r) - 0.1 * v) < 1e-3)), err)

bpy.ops.nproto.add_primitive(kind="BOX"); box = ctx.active_object
v0 = vol(box)
for name, M in (("mirrored", Matrix.Diagonal((-1, 1, 1, 1))), ("mirrored, uneven scale", Matrix.Diagonal((-1.5, 1, 1, 1)))):
    box.matrix_basis = M; ctx.view_layer.update()
    r, err = run("offset", box, distance=0.1)
    check(f"offset +0.1 of a {name} solid still grows it", r is not None and vol(r) > 1.05 * vol(box), err)
    old = features.run("offset", [(box, "U0")], {"distance": 0.1})
    old = store.new_object_text(ctx, "oldbox", old[1], M)
    check(f"... and so does an older step", vol(old) > 1.05 * vol(box))

# an L with a sharp corner: still extended to a mitred corner
def joined(*pts):
    obs = [sheet(f"p{i}", p) for i, p in enumerate(pts)]
    sel(*obs); bpy.ops.nproto.join(); return ctx.active_object
L = joined([(0, 0, 0), (0, 3, 0), (2, 0, 0), (2, 3, 0)], [(0, 0, 2), (0, 3, 2), (0, 0, 0), (0, 3, 0)])
vs = []
for d in (0.1, -0.1):
    r, err = run("thicken", L, distance=d)
    vs.append(vol(r) if r is not None and solid(r) else err)
check("sharp L both ways: corner closed (3 (4 -+ 0.1) 0.1)", all(isinstance(v, float) for v in vs)
      and np.allclose(sorted(vs), [3 * 0.39, 3 * 0.41], atol=1e-3), vs)

# an exact cylinder sheet: thicker than its radius only inward
bpy.ops.nproto.add_primitive(kind="CYLINDER"); cyl = ctx.active_object
if store.get_brep(cyl).is_manifold_solid() is False:
    res = {d: run("thicken", cyl, distance=d) for d in (0.2, -0.2, 30.0, -30.0)}
    fine = [d for d, (r, e) in res.items() if r is not None and solid(r)]
    check("cylinder: 0.2 both ways, 30 only away from the axis", len(fine) == 3 and 0.2 in fine and -0.2 in fine,
          {d: e.strip()[:70] for d, (r, e) in res.items()})

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
