"""Edge fillet of the whole rim where a plane cuts a SubD to BREP body: one
flat face on one side, many patches joined by tangent seams on the other. The
kernel's fillet fails there with SM_ERR 1001 on radii that fit, and kinks by
4-37 deg along its rails where it does not. rimfillet.py rolls its own ball
round the rim, across the seams, and mitres it where the rim turns too tightly
for the ball.
    blender -b --factory-startup --python tests/test_fillet_cut_subd.py"""
import json, math, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import jobs, store, subd_brep
sys.path.insert(0, os.path.join(ROOT, "blender_nurbs", "kernel"))
import worker as W            # (before anything loads the kernel: it registers once)
import rimfillet as rf

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra, flush=True)
    ok &= bool(cond)

ctx = bpy.context
S = ctx.scene.nproto_settings
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
S.construction_history = False
S.subd_background, S.subd_delay = False, 0.0
jobs.KEEP[0] = False
CUT = 0.35


def cage():
    """A lumpy block of 54 quads."""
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
    return o


def cut(body, union=False):
    """The text of the body without what is above CUT, or (union) of the body standing out of a slab up
    to there."""
    w, z = (4, CUT - 3.0) if union else (9, CUT)
    cu = bpy.data.curves.new("sq", 'CURVE')
    cu.dimensions = '3D'
    sp = cu.splines.new('POLY')
    sp.points.add(3)
    sp.use_cyclic_u = True
    for q, (x, y) in zip(sp.points, ((-w, -w), (w, -w), (w, w), (-w, w))):
        q.co = (x, y, z, 1)
    sq = bpy.data.objects.new("sq", cu)
    ctx.collection.objects.link(sq)
    ctx.view_layer.update()
    bpy.ops.nproto.extrude(inputs=json.dumps([[sq.name, "S0"]]), distance=3.0 if union else 9.0, direction="Z", body="NEW")
    box = ctx.active_object
    bpy.ops.nproto.boolean(operation="UNION" if union else "DIFFERENCE", names=json.dumps([body.name, box.name]))
    return store.brep_to_text(store.get_brep(ctx.active_object))


def rim(b):
    """The edges at the cut's height (without the slab's own outline)."""
    P = [np.array([e.point_at(t) for t in np.linspace(*e.parameter_range(), 5)], float) for e in b.edges()]
    return [i for i, p in enumerate(P) if np.abs(p[:, 2] - CUT).max() < 1e-5 and np.abs(p[:, :2]).max() < 3.9]


def fillet(text, radius):
    o = store.new_object_text(ctx, "Cut", text)
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    ctx.view_layer.objects.active = o
    ids = rim(store.get_brep(o))
    try:
        res = bpy.ops.nproto.edge_fillet(inputs=json.dumps([[o.name, f"E{i}"] for i in ids]), shape="CIRCULAR",
                                         radius=radius, continuity="2")
    except RuntimeError as exc:
        res = str(exc)
    return o, res


def normal(face, p):
    s = face.surface()
    _, uvs, _ = store._k()[0].surface_closest_point(s, tuple(map(float, p)))
    u, v = (uvs[0].x, uvs[0].y) if hasattr(uvs[0], "x") else (uvs[0][0], uvs[0][1])
    (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
    n = np.array(face.outward_normal_at_uv(min(max(u, u0), u1), min(max(v, v0), v1)), float)
    return n / np.linalg.norm(n)


def inspect(before, o, label, r, side=-1.0):
    """Closed, tangent to the faces along the rails, the ball's centres r below the flat face (side 1: above)."""
    b = store.get_brep(o)
    check(f"{label}: a closed solid", b.is_manifold_solid() and all(len(e.faces()) == 2 for e in b.edges()),
          f"{before.face_count()} -> {b.face_count()} faces")
    # the fillet's faces hold arcs (rational), the body's patches and the cut's flat face do not
    ws = [store._k()[1].surface_cvs(f.surface()).get("weights") for f in b.faces()]
    inside = [not w or max(w) - min(w) < 1e-9 for w in ws]
    faces, worst, rails, off = list(b.faces()), 0.0, 0, 0.0
    ix = lambda f: next(i for i, g in enumerate(faces) if g == f)
    for e in b.edges():
        i, j = (ix(f) for f in e.faces())
        if inside[i] == inside[j]:
            continue
        rails += 1
        for t in np.linspace(*e.parameter_range(), 9)[1:-1]:
            p = np.array(e.point_at(float(t)), float)
            n = normal(faces[i], p)
            worst = max(worst, math.degrees(math.acos(max(-1.0, min(1.0, float(n @ normal(faces[j], p)))))))
            off = max(off, abs(float((p + side * r * n)[2]) - (CUT + side * r)))
    check(f"{label}: tangent along its rails (< 0.15 deg)", rails >= 20 and worst < 0.15,
          f"{rails} rail edges, {worst:.4f} deg")
    check(f"{label}: the ball's radius is {r:.4f}", off < 5e-3 * r, f"{off / r:.2e} of it")


for g2 in (False, True):
    mode = "G2" if g2 else "G1"
    c = cage()
    text = cut(subd_brep.convert(ctx, c, g2=g2, live=True)[0])
    b0 = store.get_brep(store.new_object_text(ctx, "Cut", text))
    print(mode, b0.face_count(), "faces, rim of", len(rim(b0)), "edges", flush=True)
    for r in (0.005, 0.02, 0.1, 0.25, 0.4):
        o, res = fillet(text, r)
        check(f"{mode} r {r}: filleted", res == {'FINISHED'}, res)
        if res == {'FINISHED'}:
            inspect(b0, o, f"{mode} r {r}", r)
    o, res = fillet(text, 2.0)              # (a ball wider than the body)
    check(f"{mode} r 2: refused, saying why", isinstance(res, str) and "smaller radius" in res, res)
    check(f"{mode} r 2: the object unchanged", store.get_brep(o).face_count() == b0.face_count())
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)

# the inner corner where the body stands on a flat face
text = cut(subd_brep.convert(ctx, cage(), g2=False, live=True)[0], union=True)
b0 = store.get_brep(store.new_object_text(ctx, "Cut", text))
for r in (0.02, 0.2):
    o, res = fillet(text, r)
    check(f"inner corner, r {r}: filleted", res == {'FINISHED'}, res)
    if res == {'FINISHED'}:
        inspect(b0, o, f"inner corner, r {r}", r, 1.0)

# sections only where the surface misses them. By a fold another layer of the surface lies within the tolerance,
# and the kernel's nearest point there was taken for the section's own place: up to 100 sections in a strip
# (102 here; 73 with the section looked for where it belongs, each one held to the tolerance)
text = cut(subd_brep.convert(ctx, cage(), g2=True, live=True)[0])
b = store.brep_from_text(text)
most, skinned, last = [0], rf._skinned, []


def counted(sm, ext, nodes, between, r, tol):
    srf, nodes = skinned(sm, ext, nodes, between, r, tol)
    most[0] = max(most[0], len(nodes))
    last[:] = [srf, nodes, r, tol]
    return srf, nodes


rf._skinned = counted
lo, hi = (np.array(v, float) for v in b.bounding_box())
edges = b.edges()
res, info = rf.build(W, b, [edges[i] for i in rim(b)], 0.4, float(np.linalg.norm(hi - lo)))
check("a rim with mitres: a closed solid", res.is_manifold_solid() and info["mitres"] == 4, info)
check("no strip filled up with sections", most[0] <= 80, f"at most {most[0]}")


class Astray:
    """The kernel module, its nearest point always at the surface's far corner."""
    def surface_closest_point(self, srf, q):
        return None, [(srf.u_domain()[1], srf.v_domain()[1])], 0.0


srf, nodes, r, tol = last
us = rf._node_params(nodes)
u0, u1 = srf.u_domain()
at = tuple(float(u0 + (u1 - u0) * us[k] / us[-1]) for k in (1, 0, 2))
H, n = nodes[1][1]
check("a section is looked for at its own place", rf._holds(Astray(), srf, H, n, r, tol, at=at))
check("a section off the surface is still refused", not rf._holds(W.sm, srf, H + np.outer(H[:, 3], [*(50 * tol * n), 0.0]),
                                                               n, r, tol, at=at))
for name, f, x in (("a cubic", lambda t: t ** 3 - 0.2, 0.2 ** (1 / 3)), ("falling", lambda t: math.exp(-3 * t) - 0.5, math.log(2) / 3),
                   ("a jump", lambda t: 1.0 if t > 0.7 else -2.0, 0.7)):
    check(f"root of {name}", abs(rf._zero(f, 0.0, 1.0, f(0.0), f(1.0), 1e-12) - x) < 1e-11)

# a top rail that never turns back, whose straight stretches still cross themselves: segments in line on
# one side meet with a zero cross product, and those short stretches are passed over, so no fold is left.
# That raised IndexError (both of rimfillet's tries lost, and the kernel's fitted fillet taken instead, kinked
# by 9.5 deg on a dashboard-like panel). An octagon with sides along the axes, 24 points round it
class _Flat:
    flat, an, tol = True, np.array([0.0, 0.0, 1.0]), 1e-9


class _Octagon:
    rim, n = _Flat(), 1
    P = np.array([(-1, -2), (-0.5, -2), (0, -2), (0.5, -2), (1, -2), (1.5, -1.5), (2, -1), (2, -0.5), (2, 0),
                  (2, 0.5), (2, 1), (1.5, 1.5), (1, 2), (0.5, 2), (0, 2), (-0.5, 2), (-1, 2), (-1.5, 1.5),
                  (-2, 1), (-2, 0.5), (-2, 0), (-2, -0.5), (-2, -1), (-1.5, -1.5)], float)

    def at(self, u, v):
        k = len(self.P)
        x = u * k
        i = int(math.floor(x)) % k
        a, b = self.P[i], self.P[(i + 1) % k]
        p = a + (x - math.floor(x)) * (b - a)
        return np.array([p[0], p[1], 0.0]), np.array([*(k * (b - a)), 0.0]), None

    def pace(self, u, v):
        return 1.0


try:
    got = rf._folds(_Octagon())
except Exception as exc:
    got = f"{type(exc).__name__}: {exc}"
check("a rail that never turns back: no fold", got == [], got)

jobs.shutdown()
print("ALL OK" if ok else "SOME FAILED")
if not ok:
    sys.exit(1)
