"""Edge fillet of a chain crossed by tangent seams (fillet_open_end.sm.gz: a
bent tube of 13 joined lofts, an open sheet). The underside chain E20-E0-E17
on the inside of the bend: at its joints two loft seams (bend 0 deg) cross
it slanted and four faces meet, and the kernel's fillet fails there with
SM_ERR 1001 at every radius. The worker rolls its own ball across the seams
(_seam_chain_fillet): one strip tangent to the faces along both rails,
stopping at the open bottom rim and against the face at the top. Past about
0.4 the ball runs over the next corner beside the chain (the side faces are
too narrow there): a clear error, no broken surface.
    blender -b --factory-startup --python tests/test_fillet_seam_chain.py"""
import gzip, json, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import store

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
ctx.scene.nproto_settings.construction_history = False
with gzip.open(os.path.join(ROOT, "tests", "data", "fillet_open_end.sm.gz"), "rt") as f:
    text = f.read()
b0 = store.get_brep(store.new_object_text(ctx, "Tube", text))
n0 = b0.face_count()
RIM_Z = 0.863


def normal(face, p):
    S = face.surface()
    _, uvs, _ = store._k()[0].surface_closest_point(S, tuple(map(float, p)))
    uv = uvs[0]
    u, v = (uv.x, uv.y) if hasattr(uv, "x") else (uv[0], uv[1])
    (u0, u1), (v0, v1) = S.u_domain(), S.v_domain()
    n = np.array(face.outward_normal_at_uv(min(max(u, u0), u1), min(max(v, v0), v1)), float)
    return n / np.linalg.norm(n)


def fillet(chain, radius):
    o = store.new_object_text(ctx, "Tube", text)
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    ctx.view_layer.objects.active = o
    try:
        res = bpy.ops.nproto.edge_fillet(inputs=json.dumps([[o.name, f"E{i}"] for i in chain]),
                                         shape="CIRCULAR", radius=radius, continuity="2")
    except RuntimeError as exc:
        res = str(exc)
    return o, res


def inspect(o, label):
    b = store.get_brep(o)
    # the fillet: the one face not on an input face
    inputs = list(b0.faces())
    def on_input(f):
        q = f.interior_point()
        q = (q.x, q.y, q.z) if hasattr(q, "x") else tuple(q)
        return min(g.closest_point(q)[1] for g in inputs) < 1e-6
    fil = [f for f in b.faces() if not on_input(f)]
    check(f"{label}: one new fillet face", res_ok(o) and len(fil) == 1 and b.face_count() == n0 + 1,
          f"{b.face_count()} faces, {len(fil)} new")
    if len(fil) != 1:
        return
    worst, rails = 0.0, 0
    end_face = None
    for e in fil[0].edges():
        fs = e.faces()
        if len(fs) != 2:
            continue
        other = fs[0] if fs[1] == fil[0] else fs[1]
        t0, t1 = e.parameter_range()
        P = [np.array(e.point_at(t), float) for t in np.linspace(t0, t1, 41)]
        k = max(float(np.degrees(np.arccos(min(1.0, abs(normal(fil[0], p) @ normal(other, p)))))) for p in P)
        if k > 5.0:          # the end against the top face: a corner, not a rail
            end_face = k
            continue
        rails += 1
        worst = max(worst, k)
    check(f"{label}: tangent to the faces along its rails (< 0.1 deg)", rails >= 4 and worst < 0.1,
          f"{rails} rail edges, {worst:.4f} deg")
    check(f"{label}: ends against the top face", end_face is not None, end_face)
    # one sheet: every face reachable, open edges only on the bottom rim
    faces = list(b.faces())
    seen, todo = {0}, [0]
    while todo:
        for e in faces[todo.pop()].edges():
            for g in e.faces():
                j = next(i for i, h in enumerate(faces) if h == g)
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
    check(f"{label}: one sheet", len(seen) == len(faces), f"{len(seen)}/{len(faces)}")
    opn = [e for e in b.edges() if len(e.faces()) == 1]
    off = max(abs(float(e.point_at(t)[2]) - RIM_Z) for e in opn for t in np.linspace(*e.parameter_range(), 9))
    check(f"{label}: open only at the bottom rim, the fillet cut there", off < 2e-3 and len(opn) == 5,
          f"{len(opn)} open edges, {off:.2e} off the rim plane")


RES = {}
res_ok = lambda o: RES.get(o.name) == {'FINISHED'}
for chain, radius in (((20, 0, 17), 0.4), ((17, 0, 20), 0.25), ((20, 0, 17), 0.05)):
    o, res = fillet(chain, radius)
    RES[o.name] = res
    check(f"E{list(chain)} at {radius}: filleted", res == {'FINISHED'}, res)
    if res == {'FINISHED'}:
        inspect(o, f"E{list(chain)} at {radius}")

# 45.66 cm: the ball runs over the corner beside the chain -- refused, the object unchanged
o, res = fillet((20, 0, 17), 0.4566)
check("at 0.4566: refused with the radius that fits", isinstance(res, str) and "fits up to about" in res, res)
check("at 0.4566: the object unchanged", store.get_brep(o).face_count() == n0, store.get_brep(o).face_count())

print("ALL OK" if ok else "SOME FAILED")
if not ok:
    sys.exit(1)
