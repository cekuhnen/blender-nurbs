"""SubD to BREP with semi-sharp creases (subd_semi.py): on Blender's own surface, light for strong creases, G1/G2 at
star points, on cages with triangles and n-gons:
    python3 tools/run_headless.py tests/test_subd_semi.py"""
import math, os, sys, time, types
import bmesh, bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, store, subd_brep as sb, subd_core as sc, subd_semi as ss

ctx = bpy.context
sm = store._k()[0]
ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra, flush=True)
    ok &= bool(cond)


def obj(name, make, noise=0.03, levels=2):
    bm = bmesh.new()
    make(bm)
    rng = np.random.default_rng(1)
    for v in bm.verts:
        v.co += Vector(rng.normal(0, noise, 3))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    ctx.scene.collection.objects.link(o)
    o.modifiers.new("Subdivision", 'SUBSURF').levels = levels
    return o


def crease(o, value):
    """Each edge's crease: value(mesh, edge)."""
    me = o.data
    at = me.attributes.get("crease_edge") or me.attributes.new("crease_edge", 'FLOAT', 'EDGE')
    for e in me.edges:
        at.data[e.index].value = value(me, e)
    me.update()
    ctx.view_layer.update()


def cube(bm, cuts=2):
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)


def gons(bm):
    """A cube cage with a corner cut off (a triangle, three pentagons) and two quads joined to a hexagon."""
    cube(bm)
    v = max(bm.verts, key=lambda v: v.co.x + v.co.y + v.co.z)
    bmesh.ops.bevel(bm, geom=[v], offset=0.3, affect='VERTICES', segments=1)
    e = min(bm.edges, key=lambda e: (e.verts[0].co / 2 + e.verts[1].co / 2 + Vector((0, 0, 1))).length)
    bmesh.ops.dissolve_edges(bm, edges=[e])


def torus(bm, n=12, m=8):
    vs = [[bm.verts.new(((1 + .25 * math.cos(2 * math.pi * j / m)) * math.cos(2 * math.pi * i / n),
                         (1 + .25 * math.cos(2 * math.pi * j / m)) * math.sin(2 * math.pi * i / n),
                         .25 * math.sin(2 * math.pi * j / m))) for j in range(m)] for i in range(n)]
    for i in range(n):
        for j in range(m):
            bm.faces.new((vs[i][j], vs[(i + 1) % n][j], vs[(i + 1) % n][(j + 1) % m], vs[i][(j + 1) % m]))


def along(c):
    """Crease c along one edge of the cube, corner to corner."""
    return lambda me, e: c if all(abs(me.vertices[i].co.y + 1) < .2 and abs(me.vertices[i].co.z + 1) < .2
                                  for i in e.vertices) else 0.0


def state(V, F, sharp, semi):
    nv = len(V)
    key = lambda es: np.array([min(e) * nv + max(e) for e in es], np.int64)
    sk = key(semi)
    o = np.argsort(sk)
    quads = all(len(f) == 4 for f in F)
    return types.SimpleNamespace(V=np.asarray(V, float), F=np.array(F, int) if quads else F,
                                 K=np.sort(key(sc.with_borders(F, sharp))), S=(sk[o], np.array(list(semi.values()))[o]),
                                 pin=None, uv=np.zeros((len(F), 4, 2)))


def steps(V, F, sharp, semi, n):
    """The whole cage after n steps."""
    M = state(V, F, sharp, semi)
    for _ in range(n):
        V, F, K, uv, pin, S = ss._step(M)
        M = types.SimpleNamespace(V=V, F=F, K=K, S=S, pin=pin, uv=uv)
    return M


def off(body, P):
    """How far the points P are from a body's faces, at most."""
    surfs = [f.surface() for f in body.faces()]
    boxes = []
    for f in surfs:
        c = np.array(store._k()[1].surface_cvs(f)["points"], float)[:, :3]
        boxes.append((c.min(0), c.max(0)))
    worst = 0.0
    for p in P:
        best = 1e9
        gap = [float(np.linalg.norm(np.maximum(0, np.maximum(a - p, p - b)))) for a, b in boxes]
        for i in np.argsort(gap):
            if gap[i] >= best:
                break
            q = sm.surface_closest_point(surfs[i], tuple(p))[0]
            q = np.array((q.x, q.y, q.z) if hasattr(q, "x") else q, float)
            best = min(best, float(np.linalg.norm(q - p)))
        worst = max(worst, best)
    return worst


def seams(body):
    """(largest angle between the faces' normals along the edges, degrees; open edges)."""
    worst, open_ = 0.0, 0
    for e in body.edges():
        fs = e.faces()
        if len(fs) != 2:
            open_ += 1
            continue
        for t in np.linspace(*e.parameter_range(), 7):
            q = e.point_at(t)
            q = (q.x, q.y, q.z) if hasattr(q, "x") else tuple(q)
            ns = []
            for f in fs:
                w = sm.surface_closest_point(f.surface(), q)[1][0]
                n = np.array(f.outward_normal_at_uv(float(w.x), float(w.y)), float)
                ns.append(n / np.linalg.norm(n))
            worst = max(worst, math.degrees(math.acos(max(-1.0, min(1.0, float(ns[0] @ ns[1]))))))
    return worst, open_


# ---- the rules are Blender's: its level 3 == three steps here, on quads and with triangles and n-gons
for name, make in (("quads", cube), ("triangles and n-gons", gons)):
    o = obj("Rules", make, 0.1, levels=3)
    o.modifiers[0].use_limit_surface = False
    crease(o, lambda me, e: 0.1 + 0.05 * (e.index % 12) if e.index % 5 == 0 else 0.0)
    B = [v.co for v in o.evaluated_get(ctx.evaluated_depsgraph_get()).to_mesh().vertices]
    kd = KDTree(len(B))
    for i, p in enumerate(B):
        kd.insert(p, i)
    kd.balance()
    V, F, sharp = sb.live_cage(o)
    X = steps(V, F, sharp, sb.semi_creases(o), 3).V
    d = max(kd.find(p)[2] for p in X)
    check(f"three steps are Blender's level 3: {name}", len(X) == len(B) and d < 2e-6, f"{d:.1e}")
    bpy.data.objects.remove(o)

# ---- without star points: one face per cage face, each on the surface itself, for any crease
tor = obj("Torus", torus, 0.02)
top = lambda c: (lambda me, e: c if all(me.vertices[i].co.z > .2 for i in e.vertices) else 0.0)
for c, most in ((0.3, 2200), (0.5, 3200), (0.97, 9000)):
    crease(tor, top(c))
    V, F, sharp = sb.live_cage(tor)
    semi, _ = ss.limited(V, F, sb.semi_creases(tor))
    nets, knots, st, _ = sc.build(V, F, sharp, semi=semi)
    K = math.ceil(max(semi.values()))
    worst = 0.0
    if K <= 4:                                                     # the whole cage refined: its limit points
        M = state(V, F, sharp, semi)
        M.uv = np.tile(ss._QUV, (len(F), 1, 1))
        for _ in range(K + 1):
            V2, F2, K2, uv, pin, S2 = ss._step(M)
            M = types.SimpleNamespace(V=V2, F=F2, K=K2, S=S2, pin=pin, uv=uv)
        L = sc.cc_limit(M.V, M.F, M.K)
        for q in range(0, len(M.F), 7):
            f = q // 4 ** (K + 1)
            E = sc.derivs(nets[f], *knots[f], M.uv[q, :, 0], M.uv[q, :, 1], ((0, 0),))[(0, 0)]
            worst = max(worst, float(np.linalg.norm(E - L[M.F[q]], axis=1).max()))
    check(f"a torus, crease {c}: {len(nets)} faces on the SubD, {st['cvs']} CVs",
          len(nets) == 96 and st["cvs"] < most and worst < 1e-9 and not st.get("semi_ignored"), f"{worst:.1e}")
crease(tor, top(0.5))
b, text, note = sb.convert(ctx, tor)
w, n_open = seams(store.get_brep(b))
check("its summary and seams", "semi-sharp edges · bicubic" in text and note is None and w < 1e-3 and not n_open
      and store.get_brep(b).is_manifold_solid(), text)

# ---- star points: split towards them only; on the surface within what it says; G1/G2 exact on every seam
cu = obj("Cube", cube)
for c, faces in ((0.3, 72), (0.5, 108), (0.7, 144), (0.9, 216)):
    crease(cu, along(c))
    for g2 in (True, False):
        t = time.time()
        b, text, note = sb.convert(ctx, cu, g2=g2, reuse=False)
        t = time.time() - t
        body = store.get_brep(b)
        w, n_open = seams(body)
        check(f"a cube, crease {c} corner to corner, {'G2' if g2 else 'G1'}: {faces} faces, {t:.1f} s",
              body.face_count() == faces and "6 cage faces split" in text and note is None and w < 1e-3
              and body.is_manifold_solid() and t < 20, f"{w:.1e} deg, {body.face_count()}")
V, F, sharp = sb.live_cage(cu)
for c in (0.3, 0.45):                                              # the true surface: the whole cage refined
    crease(cu, along(c))
    semi = sb.semi_creases(cu)
    K = math.ceil(max(semi.values()))
    M = steps(V, F, sharp, semi, K)
    L = sc.cc_limit(M.V, M.F, M.K)
    b, text, _ = sb.convert(ctx, cu, reuse=False)
    st = sc.build(V, F, sharp, semi=semi)[2]
    P = L[np.random.default_rng(2).choice(len(L), min(len(L), 600), replace=False)]
    d = off(store.get_brep(b), P)
    check(f"... crease {c}: no farther from the true surface than it says ({st['deviation']:.1e})",
          d < 1.05 * st["deviation"] + 1e-6 and st["deviation"] < 1.5e-3, f"{d:.1e}")

# ---- ends, a crossing, unequal creases, open borders, a full crease meeting a semi-sharp one
near = lambda me, i, ax, v: abs(me.vertices[i].co[ax] - v) < .2
def mixed(me, e):
    return 0.2 + 0.5 * ((e.index * 7) % 5) / 4 if all(near(me, i, 2, 1) for i in e.vertices) or e.index % 9 == 0 else 0.0
def crossing(me, e):
    if not all(near(me, i, 2, 1) for i in e.vertices):
        return 0.0
    return 0.6 if all(near(me, i, 1, -1 / 3) for i in e.vertices) or all(near(me, i, 0, 1 / 3) for i in e.vertices) else 0.0
def sharp_and_semi(me, e):
    if not all(near(me, i, 2, 1) for i in e.vertices):
        return 0.0
    return 1.0 if all(near(me, i, 1, -1 / 3) for i in e.vertices) else 0.6 if all(near(me, i, 0, 1 / 3) for i in e.vertices) else 0.0
def grid(bm):
    bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=1)
def middle(me, e):
    return 0.6 if all(near(me, i, 0, 0) for i in e.vertices) else 0.0
for name, make, value, solid in (("unequal creases", cube, mixed, True), ("a crossing", cube, crossing, True),
                                 ("a full crease crossed", cube, sharp_and_semi, True),
                                 ("an open sheet, border to border", grid, middle, False),
                                 ("triangles and n-gons", gons, mixed, True)):
    o = obj("Other", make)
    crease(o, value)
    V, F, sharp = sb.live_cage(o)
    semi = sb.semi_creases(o)
    K = math.ceil(max(semi.values()))
    b, text, note = sb.convert(ctx, o)
    body = store.get_brep(b)
    st = sc.build(V, F, sharp, semi=semi)[2]
    M = steps(V, F, sharp, semi, min(K, 4))
    for _ in range(0 if K <= 4 else K - 4):
        M = types.SimpleNamespace(**dict(zip(("V", "F", "K", "uv", "pin", "S"), ss._step(M))))
    L = sc.cc_limit(M.V, M.F, M.K)
    d = off(body, L[np.random.default_rng(2).choice(len(L), min(len(L), 400), replace=False)])
    w, n_open = seams(body) if not sharp - sc.with_borders(F, set()) else (0.0, 0)
    size = float(np.linalg.norm(np.ptp(V, 0)))
    check(f"{name}: on the surface, smooth, {body.face_count()} faces",
          note is None and w < 1e-3 and body.is_manifold_solid() == solid and d < 1.05 * st["deviation"] + 1e-6 * size
          and st["deviation"] < 1e-2 * size and st["normal"] < 1e-3, f"{d:.1e} off, says {st['deviation']:.1e}; {w:.1e} deg; {note}")
    bpy.data.objects.remove(o)

# ---- the display mesh: lines where the rounding is, not everywhere
crease(cu, along(0.9))
b = sb.convert(ctx, cu, reuse=False)[0]
P, N, T = sb._nets_mesh(b[store.PROP_BREP], store.get_brep(b), *store.tess_settings(ctx), store.max_edge_setting(ctx))
turn = max(float(np.degrees(np.arccos(np.clip((N[T[:, i]] * N[T[:, i - 1]]).sum(1), -1, 1))).max()) for i in range(3))
check("the display mesh follows a tight rounding", len(T) < 45000 and turn < 12, f"{len(T)} triangles, {turn:.1f} deg")

# ---- a vertex moved: only near it solved again, the same body as from scratch
crease(cu, along(0.5))
sb.convert(ctx, cu)
cu.data.vertices[0].co.x += 0.05
cu.data.update()
b1, t1, _ = sb.convert(ctx, cu)
b2, _, _ = sb.convert(ctx, cu, reuse=False)
w, _ = seams(store.get_brep(b1))
v1, v2 = store.get_brep(b1).volume(1e-6), store.get_brep(b2).volume(1e-6)
check("a vertex moved: the same body as solved from scratch", w < 1e-3 and abs(v1 - v2) < 2e-3 * v2, f"{v1:.6f} {v2:.6f} {t1}")

# ---- Refine Cage: up to two steps, Local Split beyond; faces too small to halve that often
crease(cu, along(0.4))
b, text, note = sb.convert(ctx, cu, semi_mode="REFINE")
check("Refine Cage: two steps", store.get_brep(b).face_count() == 54 * 16 and "subdivided 2 times first" in text and note is None)
crease(cu, along(0.7))
b, text, note = sb.convert(ctx, cu, semi_mode="REFINE")
check("Refine Cage: too many steps, Local Split instead", store.get_brep(b).face_count() == 144 and "Local Split used" in (note or ""), note)
fine = obj("Fine", lambda bm: cube(bm, 23), 0.001)
crease(fine, along(0.97))
V, F, sharp = sb.live_cage(fine)
semi, n = ss.limited(V, F, sb.semi_creases(fine))
b, text, note = sb.convert(ctx, fine)
check("small faces: rounded as finely as can be sewn, and it says so", n and max(semi.values()) < 9
      and store.get_brep(b).is_manifold_solid() and "rounded a little more" in (note or ""), note)

# ---- a live body follows the crease, and the background worker solves the same
live = sb.convert(ctx, tor, live=True)[0]
was = live[store.PROP_BREP]
ctx.scene.nproto_settings.subd_background = False
crease(tor, top(0.7))
check("a live body is built again when a crease changes", features.rebuild(live) is True and live[store.PROP_BREP] != was)
args, key, _ = sb.request(cu, {})
sb.start("Body", key, args)
done, t = [], time.time()
while not done and time.time() - t < 120:
    done = sb.take_done()
    time.sleep(0.05)
here = sb.solve_text(*args[:11], semi=args[11], semi_mode=args[12])
check("the background worker solves it too", bool(done) and done[0][2] and len(sb._NETS[sb._READY[key]][0]) == len(here[1]), done)

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
