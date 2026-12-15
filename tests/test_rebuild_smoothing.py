"""Rebuild Surface: Smoothing (fairing of the CV net) and the deviation readout.
A bumped plane rebuilt to one span throws its CVs far off the surface with a
plain fit; smoothing keeps them near it, the deviation says what that costs:
    blender -b --factory-startup --python tests/test_rebuild_smoothing.py"""
import os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, geom, history_ui, store, sweeps
from blender_nurbs.kernel import load as _kl
ext = _kl().blender_ext

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

# a 6 x 4 cubic plane, 4 x 3 spans, with a bump near one end (like a plane
# from Mesh to BREP whose cage was pulled up on one side)
P = np.zeros((7, 6, 3))
P[..., 0] = np.linspace(0, 6, 7)[:, None]
P[..., 1] = np.linspace(0, 4, 6)[None, :]
for (i, j), z in {(1, 4): 1.2, (2, 4): 1.0, (2, 3): 0.8, (1, 3): 0.6, (3, 5): 0.4}.items():
    P[i, j, 2] = z
BUMP = float(P[..., 2].max())

def bumped(name):
    pts = [tuple(map(float, P[i, j])) for i in range(7) for j in range(6)]
    o = store.new_object(ctx, name, ext.surface_from_cvs(3, 3, pts, geom.clamped_uniform_knots(7, 3),
                                                         geom.clamped_uniform_knots(6, 3), None))
    o[store.PROP_NATURAL] = 1
    return o

def select(o):
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    ctx.view_layer.objects.active = o

def cv_z(o):
    d = ext.surface_cvs(store.get_surfaces(o)[0])
    z = np.array([p[2] for p in d["points"]])
    return float(z.min()), float(z.max()), (d["degree_u"], d["degree_v"], d["count_u"], d["count_v"])

ctx.scene.nproto_settings.construction_history = False

# plain fit (Smoothing 0): the old behaviour, CVs far off
plain = bumped("Plain"); select(plain)
r = bpy.ops.nproto.rebuild_surface(degree_u=5, degree_v=3, spans_u=1, spans_v=1, smoothing=0.0)
lo0, hi0, shape0 = cv_z(plain)
dev0 = sweeps.REBUILD_INFO[plain.name]["deviation"]
check("plain 1-span fit: 6 x 4 CVs, CVs far off the bump", r == {'FINISHED'} and shape0 == (5, 3, 6, 4)
      and max(hi0, -lo0) > 3 * BUMP, f"z {lo0:.2f}..{hi0:.2f} dev {dev0:.3f}")

# smoothing 1: calm net, honest (larger) deviation
fair = bumped("Fair"); select(fair)
bpy.ops.nproto.rebuild_surface(degree_u=5, degree_v=3, spans_u=1, spans_v=1, smoothing=1.0)
lo1, hi1, _ = cv_z(fair)
dev1 = sweeps.REBUILD_INFO[fair.name]["deviation"]
check("smoothing 1: CVs within ~1.5x the bump", hi1 < 1.5 * BUMP and lo1 > -0.5 * BUMP,
      f"z {lo1:.2f}..{hi1:.2f}")
check("smoothing costs deviation, and it is reported", dev1 > dev0 > 0.05, f"{dev0:.3f} -> {dev1:.3f}")

# the deviation readout is a true distance: compare with the kernel's closest points
face = store.get_brep(fair).faces()[0]
src = bumped("Src")
sf = store.get_brep(src).faces()[0].surface()
(u0, u1), (v0, v1) = sf.u_domain(), sf.v_domain()
far = max(face.closest_point(tuple(sf.evaluate(u0 + (u1 - u0) * a, v0 + (v1 - v0) * b)))[1]
          for a in np.linspace(0, 1, 25) for b in np.linspace(0, 1, 25))
check("readout matches the kernel's closest-point distance", abs(far - dev1) < 0.05 * dev1 + 1e-4,
      f"readout {dev1:.4f} kernel {far:.4f}")
bpy.data.objects.remove(src)

# a layout that holds the source (its own, spans split, a higher degree over
# one span): the refit is exact, with any smoothing, and its CVs are the
# source's own where the layout is the same
def exact_case(name, **kw):
    o = bumped(name); select(o)
    bpy.ops.nproto.rebuild_surface(**kw)
    inf = sweeps.REBUILD_INFO[o.name]
    return o, inf["deviation"], inf.get("exact")

ex, d1, e1 = exact_case("Exact", degree_u=3, degree_v=3, spans_u=4, spans_v=3, smoothing=0.0)
_, d2, e2 = exact_case("ExactSmooth", degree_u=3, degree_v=3, spans_u=4, spans_v=3)          # default smoothing
got = np.array(ext.surface_cvs(store.get_surfaces(ex)[0])["points"]).reshape(7, 6, 3)
check("own layout: exact, the source's own CVs, smoothing not applied", e1 and e2 and d1 < 1e-9 and d2 < 1e-9
      and np.abs(got - P).max() < 1e-9, f"{d1:.1e} {d2:.1e} CVs off {np.abs(got - P).max():.1e}")
_, d3, e3 = exact_case("Split", degree_u=3, degree_v=3, spans_u=8, spans_v=6)
check("spans split in two: exact", e3 and d3 < 1e-9, f"{d3:.1e}")
_, d4, e4 = exact_case("Fewer", degree_u=3, degree_v=3, spans_u=3, spans_v=3, smoothing=0.0)
check("fewer spans: a fit, not exact", not e4 and d4 > 1e-3, f"{d4:.1e}")
bez = store.new_object(ctx, "Bez", ext.surface_from_cvs(3, 3, [tuple(map(float, P[i, j])) for i in (0, 2, 4, 6) for j in (0, 2, 3, 5)],
                                                        geom.clamped_uniform_knots(4, 3), geom.clamped_uniform_knots(4, 3), None))
bez[store.PROP_NATURAL] = 1; select(bez)
bpy.ops.nproto.rebuild_surface(degree_u=5, degree_v=4, spans_u=2, spans_v=3)
check("one-span cubic to degree 5 x 4, more spans: exact", sweeps.REBUILD_INFO[bez.name].get("exact")
      and sweeps.REBUILD_INFO[bez.name]["deviation"] < 1e-9, f"{sweeps.REBUILD_INFO[bez.name]['deviation']:.1e}")

# a flat evenly spaced plane is unbiased by smoothing (fairing energy 0)
bpy.ops.nproto.add_primitive(kind="PLANE", width=3, depth=3, pl_degree_u=3, pl_degree_v=3, spans_u=5, spans_v=5)
pl = ctx.active_object
bpy.ops.nproto.rebuild_surface(degree_u=3, degree_v=3, spans_u=2, spans_v=2, smoothing=1.0)
d_ = ext.surface_cvs(store.get_surfaces(pl)[0])
xs = sorted({round(p[0], 4) for p in d_["points"]})
# (CVs of a flat clamped cubic at the Greville points: -1.5, -1, 0, 1, 1.5)
check("plane at smoothing 1: flat, CVs at the Greville points, exact", max(abs(p[2]) for p in d_["points"]) < 1e-9
      and np.allclose(xs, [-1.5, -1.0, 0.0, 1.0, 1.5], atol=1e-6) and sweeps.REBUILD_INFO[pl.name]["deviation"] < 1e-6, str(xs))

# history step: smoothing stored, editable from the step row, readout drawn
hs = bumped("Hist"); select(hs)
ctx.scene.nproto_settings.construction_history = True
features.push_step(hs, "rebuild_surface", [], {"degree_u": 5, "degree_v": 3, "spans_u": 1, "spans_v": 1,
                                               "smoothing": 0.0})
features.rebuild(hs, ctx, force=True)
h0 = max(abs(z) for z in cv_z(hs)[:2])
k = len(history_ui._raw_stack(hs)) - 1
history_ui.sync_step(hs, k)
pg = hs.nproto_step
pg.rebuild_smoothing = 1.0
h1 = max(abs(z) for z in cv_z(hs)[:2])
check("history step: Smoothing edit refits calmer", h0 > 3 * BUMP and h1 < 1.5 * BUMP, f"{h0:.2f} -> {h1:.2f}")
old = {"degree_u": 3, "degree_v": 3, "spans_u": 1, "spans_v": 1}
check("older steps (no smoothing key) keep the plain fit", sweeps.rebuild_fair_weight(old.get("smoothing", 0.0)) == 0.0)

# the panels draw
class _L:
    def __getattr__(self, n):
        return lambda *a, **k: self
    alert = False
lay = _L()
try:
    sweeps.draw_rebuild_deviation(lay, ctx, [plain, fair]); drew = True
except Exception as exc:
    drew = exc
check("deviation readout draws", drew is True, str(drew))

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
