"""Faster surface tools give the same answers: plain surfaces meshed from their control points, crease shading
by runs of triangles, soft fillets' radii at once, Surface Fillet's side attempts in one process, Network's
early stop:
    python3 tools/run_headless.py tests/test_faster_surfaces.py"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bpy
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, jobs, network, square, store, surfeval
from blender_nurbs.primitives import write_spline_object

ctx = bpy.context
P = bpy.ops.nproto
ctx.scene.nproto_settings.construction_history = True
ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


def crv(name, pts, kind="NURBS", cyclic=False):
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    sp = cu.splines.new(kind)
    sp.points.add(len(pts) - 1)
    for q, c in zip(sp.points, pts):
        q.co = (*c, 1.0)
    if kind == 'NURBS':
        sp.order_u, sp.use_endpoint_u = 4, not cyclic
    sp.use_cyclic_u = cyclic
    o = bpy.data.objects.new(name, cu)
    ctx.collection.objects.link(o)
    return o


def ins(*objs):
    return json.dumps([[o.name, "S0"] for o in objs])


def made():
    ctx.view_layer.update()
    return ctx.active_object


# -- plain surfaces: meshed from their control points ------------------------------------------
def revolve(pts, kind="NURBS"):
    P.revolve(inputs=ins(crv("profile", pts, kind)), angle=360.0, axis="Z", pivot="WORLD")
    return made()


def open_edges(T):
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    return u[c == 1], int((c > 2).sum())


def mesh(o, grid):
    chord, angle = store.tess_settings()
    Q, N, T = store._tessellate(store.get_brep(o), chord, angle, store.edge_angle_setting(),
                                store.max_edge_setting(), natural=True, grid=grid)
    return np.asarray(Q, float), np.asarray(N, float), store._tri_array(T)


def off_surface(E, Q):
    uv = E.feet(Q)
    return float(np.linalg.norm(E.at(uv[:, 0], uv[:, 1], 0)[0, 0] - Q, axis=1).max())


def rings(edges):
    """How many separate loops the open edges make (every vertex on one of exactly two)."""
    at = {}
    for a, b in edges.tolist():
        at.setdefault(a, []).append(b)
        at.setdefault(b, []).append(a)
    if any(len(v) != 2 for v in at.values()):
        return -1
    n, left = 0, set(at)
    while left:
        n, stack = n + 1, [left.pop()]
        while stack:
            for w in at[stack.pop()]:
                if w in left:
                    left.discard(w)
                    stack.append(w)
    return n


vase = revolve([(0.3, 0, 0), (0.9, 0, 0.1), (0.4, 0, 0.6), (0.7, 0, 0.8), (1.0, 0, 1.0)])
bowl = revolve([(0.0, 0, 0), (0.5, 0, 0.0), (1.0, 0, 0.3), (1.0, 0, 0.8)])
P.extrude(inputs=ins(crv("wave", [(x, math.sin(x), 0) for x in range(8)])), distance=2.0, direction="Z")
wall = made()
P.extrude(inputs=ins(crv("line", [(0, 0, 0), (3, 0, 0)], 'POLY')), distance=2.0, direction="Z")
flat = made()
for o, name, loops in ((vase, "vase", 2), (bowl, "bowl, closed at its pole", 1), (wall, "wall", 1), (flat, "flat", 1)):
    check(f"{name}: one untrimmed surface", store.is_natural(o) and store.get_brep(o).face_count() == 1)
    E = surfeval.Surf(store.get_brep(o).faces()[0].surface())
    (Q, N, T), (Qk, _, Tk) = mesh(o, True), mesh(o, False)
    size = float(np.linalg.norm(np.ptp(Q, axis=0)))
    rim, many = open_edges(T)
    check(f"{name}: seam and pole joined, {loops} open border(s)", rings(rim) == loops and many == 0,
          (rings(rim), many))
    mid, midk = Q[T].mean(axis=1), Qk[Tk].mean(axis=1)
    d, dk = off_surface(E, mid), off_surface(E, midk)
    check(f"{name}: as close to the surface as the kernel's mesh", d <= max(1.6 * dk, 1e-9 * size), (d, dk))
    check(f"{name}: the border within the kernel's closeness", off_surface(E, Q[rim].mean(axis=1))
          <= max(2.0 * off_surface(E, Qk[open_edges(Tk)[0]].mean(axis=1)), 1e-9 * size))
    check(f"{name}: no more triangles", len(T) <= max(1.1 * len(Tk), 8), (len(T), len(Tk)))
    fn = np.cross(Q[T[:, 1]] - Q[T[:, 0]], Q[T[:, 2]] - Q[T[:, 0]])
    fn /= np.linalg.norm(fn, axis=1)[:, None]
    worst = math.degrees(math.acos(min(1.0, float(np.einsum("ij,ikj->ik", fn, N[T]).min()))))
    check(f"{name}: every triangle faces as its normals", worst < 12.0, worst)
    f = store.get_brep(o).faces()[0]
    uv = E.feet(Q[:1] * 0.5 + Q[T[0]].mean(axis=0)[None] * 0.5)
    n = np.array(f.outward_normal_at_uv(*map(float, uv[0])), float)
    check(f"{name}: normals point outwards", float(n @ N[T[0]].mean(axis=0)) > 0.5)
    r = 2.0 * math.radians(store.edge_angle_setting())
    ends = {}
    for a, b in rim.tolist():
        ends.setdefault(a, []).append(b)
        ends.setdefault(b, []).append(a)
    turns = []
    for v, (a, b) in ends.items():
        x, y = Q[v] - Q[a], Q[b] - Q[v]
        turns.append(math.acos(min(1.0, max(-1.0, float(x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))))))
    check(f"{name}: the border turns by the edge angle at most (corners aside)",
          all(t <= r or t > math.radians(60) for t in turns), math.degrees(max(t for t in turns if t < 1.0)))

# a fold across the surface (an extruded polyline) stays sharp, each side with its own normals
P.extrude(inputs=ins(crv("roof", [(0, 0, 0), (1, 0, 1), (2, 0, 0)], 'POLY')), distance=2.0, direction="Y")
roof = made()
check("a fold inside one surface", store.is_natural(roof) and store.get_brep(roof).face_count() == 1)
if ok:
    Q, N, T = mesh(roof, True)
    ridge = np.nonzero(np.abs(Q[:, 0] - 1.0) < 1e-6)[0]
    check("a fold keeps both normals", len({tuple(np.round(n, 3)) for n in N[ridge].tolist()}) == 2)
    check("a folded flat sheet takes a few triangles", len(T) <= 32, len(T))
    check("a fold's triangles shade flat", float(np.abs(np.einsum("ijk,ijk->ij", N[T], N[T][:, [1, 2, 0]]) - 1).max()) < 1e-5)
tex = len(vase.data.polygons)
check("the object's own mesh is this one", tex == len(mesh(vase, True)[2]), tex)


# -- creases: the same normals as asking for each corner -----------------------------------------
def one_by_one(brep, pts, nrm, F):
    """_corner_normals with a closest point and a foot per triangle and corner, as it was."""
    keep = store._triangle_faces, store._crease_normals

    def faces_(faces, lo, hi, C, ks, n_raw):
        out = []
        for c in C:
            cand = np.nonzero(((lo <= c) & (c <= hi)).all(axis=1))[0].tolist() or range(len(faces))
            out.append(min(cand, key=lambda i: faces[i].closest_point(tuple(map(float, c)))[1]))
        return np.array(out)

    def normals_(sm, faces, fi, sc, fl, Q, vs, tn):
        return np.array([store._crease_normal(sm, faces, fi, sc, fl, Q[v], t) for v, t in zip(vs.tolist(), tn)])
    store._triangle_faces, store._crease_normals = faces_, normals_
    try:
        return np.asarray(store._corner_normals(brep, pts, nrm, F), float)
    finally:
        store._triangle_faces, store._crease_normals = keep


P.add_primitive(kind='BOX', width=4, depth=3, height=2)
box = made()
ring = crv("ring", [(1, 0, 0), (2, 0, 0), (2, 0, 1), (1.5, 0, 1), (1.5, 0, 2), (1, 0, 2)], 'POLY', True)
P.revolve(inputs=ins(ring), angle=360.0, axis="Z", pivot="WORLD", body="NEW")
solid = made()
blob = crv("blob", [(math.cos(a) * (2 + .5 * math.cos(3 * a)), math.sin(a) * (2 + .5 * math.cos(3 * a)), 0)
                    for a in np.linspace(0, 2 * math.pi, 14, endpoint=False)], cyclic=True)
P.extrude(inputs=ins(blob), distance=2.0, direction="Z", body="NEW")
prism = made()
for o, name in ((box, "box"), (solid, "turned solid"), (prism, "free prism")):
    b = store.get_brep(o)
    chord, angle = store.tess_settings()
    Q, N, T = store._tessellate(b, chord, angle, store.edge_angle_setting(), store.max_edge_setting())
    T = store._tri_array(T)
    good = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])
    raw = int(good[:store.LAST_RAW[0]].sum())
    F = T[good].tolist()
    old = one_by_one(b, Q, N, F)
    for how, n_raw in (("in runs", raw), ("runs not known", None)):
        new = np.asarray(store._corner_normals(b, Q, N, F, n_raw), float)
        x, y = (a / np.linalg.norm(a, axis=1)[:, None] for a in (old, new))
        d = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(x - y, axis=1) / 2, 0, 1))).max()
        check(f"{name} ({b.face_count()} faces), {how}: the same corner normals", d < 0.02, d)
    check(f"{name}: one normal per corner in the mesh", len(o.data.loops) == 3 * len(o.data.polygons))


# -- the radii of many soft sections at once -------------------------------------------------------
sys.path.insert(0, os.path.join(ROOT, "blender_nurbs", "kernel"))
import softfillet
rng = np.random.default_rng(5)
for m in (5, 7):
    secs = [np.cumsum(rng.random((m + 1, 3)), axis=0) for _ in range(40)]
    one, many = [softfillet.peak_radius(s) for s in secs], softfillet.peak_radii(secs)
    check(f"smallest radii of degree {m} sections: as one by one", np.allclose(one, many, rtol=1e-12), len(many))


# -- a command's attempts --------------------------------------------------------------------------
used = []
ask0 = jobs._Server.ask
def ask(self, *a, **k):
    used.append(self.proc.pid)
    return ask0(self, *a, **k)
jobs._Server.ask = ask
P.extrude(inputs=ins(crv("a", [(0, 0, 0), (4, 0, 0)], 'POLY')), distance=5.0, direction="Y")
fa = made()
P.extrude(inputs=ins(crv("b", [(0, 0, 0), (0, 0, 3)], 'POLY')), distance=5.0, direction="Y")
fb = made()
SIDES = [(x, y) for x in (0.4, -0.4) for y in (0.4, -0.4)]
def side(x, y):
    jobs.forget()
    try:
        return jobs.run("fillet", {"a": fa, "b": fb}, ["fillet", "a", "b"], radius_a=x, radius_b=y, xsect=2,
                        chord=None, blend=0, tolerance=1e-4, trim_bases=True, ends="NOTCH")[1], None
    except jobs.JobError as exc:
        return None, exc
alone = [side(*s) for s in SIDES]
check("sides tried alone: a process each, none shared", len(set(used)) == 4
      and not any(e.shared for _, e in alone if e))
used.clear()
with jobs.attempts():
    together = [side(*s) for s in SIDES]
fails = [e is not None for _, e in alone]
want = 1 + sum(not f for f in fails[:-1])              # (a finished job's process ends; a failed one's is used again)
check("attempts: a failed one leaves its process to the next", len(set(used)) == want and 0 < sum(fails) < 4,
      (used, fails))
check("attempts: the same results and errors", [(b, str(e)) for b, e in alone] == [(b, str(e)) for b, e in together])
check("attempts: an error from a used process says so", [e.shared for _, e in together if e]
      == [i > 0 and fails[i - 1] for i in range(4) if fails[i]])
check("attempts: no process left behind", jobs._attempts[0] is None)
used.clear()
r = P.fillet(surf_a=fa.name, surf_b=fb.name, radius=0.4)
check("Surface Fillet finds its side", r == {'FINISHED'} and ctx.active_object is not None, used)
fil = next(o for o in bpy.data.objects if o.name.startswith("Fillet"))
area = store.get_brep(fil).area(1e-6)
own = [store.brep_from_text(b["fillet"]).area(1e-6) for b, _ in alone if b]
check("Surface Fillet: one of the sides' own results", min(abs(x - area) for x in own) < 1e-6 * area, (area, own))   # (Blender's 0.4 is a 32-bit one)
try:
    r = P.fillet(surf_a=fa.name, surf_b=fb.name, radius=40.0)
    said = ""
except RuntimeError as exc:
    said = str(exc)
check("Surface Fillet: no side works -> all tried, then an error", "all four side" in said or "Fillet" in said, said[:90])
jobs._Server.ask = ask0


# -- Network: curves that miss each other ------------------------------------------------------------
def net(dx):
    """Four curves and three iso curves of the loft through them, one of the four moved by dx."""
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    along = [crv(f"u{k}", [(x, y, 0.4 * math.sin(1.3 * x + 0.8 * y)) for x in np.linspace(-2, 2, 7)])
             for k, y in enumerate((-2.0, -0.7, 0.7, 2.0))]
    P.loft(inputs=ins(*along))
    sheet, across = made(), []
    for k, t in enumerate((0.0, 0.5, 1.0)):
        cu = bpy.data.curves.new(f"v{k}", 'CURVE')
        o = bpy.data.objects.new(f"v{k}", cu)
        ctx.collection.objects.link(o)
        write_spline_object(o, features.run("iso_curve", [(sheet, "SURF")], {"iso_dir": "V", "param": t})[1])
        across.append(o)
    bpy.data.objects.remove(sheet)
    along[1].location.x = dx
    ctx.view_layer.update()
    P.network(inputs=ins(*along, *across))
    return dict(network.LAST_INFO)


solves = [0]
build0 = square._build_knots
def counted(*a, **k):
    solves[0] += 1
    return build0(*a, **k)
square._build_knots = counted
for dx in (0.001, 0.003):
    solves[0] = 0
    off = net(dx)
    few = solves[0]
    solve0 = network._solve
    network._solve = lambda *a: solve0(*a[:8])      # (not told about the curves' own misses: every layout tried)
    solves[0] = 0
    full = net(dx)
    network._solve = solve0
    check(f"Network, a curve {dx} off: far fewer solves", 3 * few < solves[0] and off["crossing_gap"] > 0.5 * dx,
          (few, solves[0], off["crossing_gap"]))
    check(f"Network, a curve {dx} off: the net every layout tried ends with", off["cvs"] == full["cvs"]
          and abs(off["gap"] - full["gap"]) < 1e-9 and off["gap"] <= off["crossing_gap"],
          (off["cvs"], full["cvs"], off["gap"], full["gap"]))
    check(f"Network, a curve {dx} off: said to miss its tolerance", off.get("tolerance_reached") is False)
square._build_knots = build0

print("\nALL PASSED" if ok else "\nFAILED")
sys.stdout.flush()
jobs.shutdown()
if not ok:
    sys.exit(1)
