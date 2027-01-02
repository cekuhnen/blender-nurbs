"""Soft fillet corners solved quicker, with the same result, and a coarse mesh of a solid first:
    python3 tools/run_headless.py tests/test_coarse_first.py
(test_coarse_first_gui.py: the same mesh handling in a window, with its timers.)"""
import json, os, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, geom, history, jobs, meshkeep, pattern, square, steps, store

ctx = bpy.context
P = bpy.ops.nproto
ctx.scene.nproto_settings.construction_history = True
ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


def brep_mids(o):
    """A point on every edge of o, in the world."""
    out = []
    for e in store.get_brep(o).edges():
        t0, t1 = e.parameter_range()
        out.append(list(o.matrix_world @ Vector(e.point_at(0.5 * (t0 + t1)))))
    return out


# -- the corner solve ---------------------------------------------------------------------------
# Three quarter-round strips round a box corner, as sampled sides: each is an arc of radius r about one axis,
# its neighbour the cylinder carrying on from it.
def arc_side(R, T, r, m=48):
    """An arc in the plane z = 0 of a frame (R, T), the neighbour cylinder running off along -z."""
    a = np.linspace(0.0, 0.5 * np.pi, m)
    n = np.stack([np.cos(a), np.sin(a), 0 * a], axis=1)
    P_ = r * n
    B = np.tile([0.0, 0.0, 1.0], (m, 1))
    tan = np.stack([-np.sin(a), np.cos(a), 0 * a], axis=1)
    Q = -np.einsum("ki,kj->kij", tan, tan) / r
    sd = square.Side(P_ @ R.T + T, B @ R.T, n @ R.T, np.zeros(m), a / a[-1], np.zeros((m, 3)))
    sd.Q = R @ Q @ R.T
    sd.Nout = n @ R.T
    return sd


def corner(G=np.eye(3), t=np.zeros(3), r=0.3):
    """The three sides of a ball corner (exact answer: the octant of a sphere), moved by G, t."""
    X, Y, Z = np.eye(3)
    frames = [np.stack(f, axis=1) for f in ((X, Y, Z), (Y, Z, X), (Z, X, Y))]
    return [arc_side(G @ F, t, r) for F in frames]


def surf_points(s, n=13):
    (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
    return np.array([s.evaluate(u, v) for u in np.linspace(u0, u1, n) for v in np.linspace(v0, v1, n)], float)


p = {f"e{k}": "G2" for k in range(4)}
solved = []
runs, solve0 = [], square._ls_solve
square._ls_solve = lambda *a: runs.append(1) or solve0(*a)
s0, i0 = square.surface_from_sides(corner(), p, solved)
n0 = len(runs)
A0 = surf_points(s0)
check("a corner of three round strips is met", n0 > 0 and i0["gap"] < 1e-5 and i0["angle"] < 0.1,
      (n0, i0["gap"], i0["angle"], i0["cvs"]))
c, s = np.cos(0.7), np.sin(0.7)
turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])
quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
for name, G in (("a quarter turn", quarter), ("mirrored", np.diag([1.0, 1.0, -1.0])), ("turned anyhow", turn),
                ("turned anyhow and mirrored", turn @ np.diag([1.0, 1.0, -1.0]))):
    t = np.array([1.0, -2.0, 0.5])
    runs.clear()
    s1, i1 = square.surface_from_sides(corner(G, t), p, solved)
    again = len(runs)
    A = surf_points(s1)
    back = (A - t) @ G
    flipped = back.reshape(13, 13, 3)[::-1].reshape(-1, 3)          # (its normal out again: u runs the other way)
    d = min(np.abs(back - A0).max(), np.abs(flipped - A0).max()) / 0.3
    check(f"the same corner, {name}: the one solved, moved there", again == 0 and d < 1e-9 and i1["cvs"] == i0["cvs"]
          and i1["corner_notes"] == i0["corner_notes"], d)
    _, su, sv = (np.array(x, float) for x in s1.derivatives(0.5, 0.5))
    n = np.cross(su, sv)
    check("... facing out", n @ (np.array(s1.evaluate(0.5, 0.5)) - t) > 0)
    if G is not turn and "anyhow" not in name:     # (the solver's weights go by the box along the axes: turned
        s2, i2 = square.surface_from_sides(corner(G, t), p)         # otherwise it gives a slightly different one)
        check("... and what it gets solved on its own", np.abs(A - surf_points(s2)).max() < 1e-6 * 0.3
              and i1["cvs"] == i2["cvs"], np.abs(A - surf_points(s2)).max() / 0.3)
runs.clear()
square.surface_from_sides(corner(r=0.31), p, solved)
check("a corner of another size is solved", len(runs) > 0)
runs.clear()
square.surface_from_sides(corner(), {**p, "e0": "G1", "e1": "G1", "e2": "G1"}, solved)
check("a corner with other settings is solved", len(runs) > 0)
bent = corner()
bent[1].Q = bent[1].Q * 1.01
runs.clear()
square.surface_from_sides(bent, p, solved)
check("a corner whose neighbour curves otherwise is solved", len(runs) > 0)
square._ls_solve = solve0


# the solver against a plain one: the same weighted equations written out one by one, G0 first, by lstsq
def plain_solve(X0, sides, ks, weights, prefs, Uu, dp, Uv, dq, size):
    """G0 / G1 nets only (no curvature rows): what _ls_solve's equations say, literally."""
    nu, nv = X0.shape[:2]
    rows0, to0, rows, to = [], [], [], []
    S_at = lambda u, v, ru, rv: np.outer(basis(Uu, dp, nu, u, ru), basis(Uv, dq, nv, v, rv)).ravel()

    def basis(U, d, n, t, r):
        if r == 0:
            return geom.interp_matrix([t], U, d, n)[0]
        d1, _ = square._end_stencil(U, d, t > 0.5)
        out = np.zeros(n)
        out[[0, 1] if t < 0.5 else [-1, -2]] = d1[:2]
        return out
    ends = ((lambda t: (t, 0.0), 0, 1), (lambda t: (1.0, t), 1, 0), (lambda t: (t, 1.0), 0, 1), (lambda t: (0.0, t), 1, 0))
    I = np.eye(3)
    for sd, k, w, (at, ru, rv) in zip(sides, ks, weights, ends):
        c0 = np.array([S_at(*at(t), ru, rv) @ X0.reshape(-1, 3) for t in sd.t]) if k else None
        if k:
            nn = sd.N / np.linalg.norm(sd.N, axis=1, keepdims=True)
            D1 = c0 - np.sum(c0 * nn, axis=1, keepdims=True) * nn
            s1 = np.mean(np.linalg.norm(D1, axis=1))
        for m, t in enumerate(sd.t):
            b0 = S_at(*at(t), 0, 0)
            for c_ in range(3):
                rows0.append(np.kron(b0, I[c_]))
                to0.append(sd.P[m, c_])
            if not k:
                continue
            b1 = S_at(*at(t), ru, rv)
            rows.append(sd.fade1[m] * square.W_G1 / s1 * np.kron(b1, sd.N[m]))
            to.append(0.0)
            for c_ in range(3):
                rows.append(sd.fade1[m] * square.W_PREF1 / s1 * np.kron(b1, I[c_]))
                to.append(sd.fade1[m] * square.W_PREF1 / s1 * D1[m, c_])
    idx = np.arange(nu * nv).reshape(nu, nv)
    for a, b, c_ in [(idx[:-2], idx[1:-1], idx[2:]), (idx[:, :-2], idx[:, 1:-1], idx[:, 2:])]:
        for i, j, l in zip(a.ravel(), b.ravel(), c_.ravel()):
            r = np.zeros(nu * nv)
            r[[i, j, l]] = 1.0, -2.0, 1.0
            for x in range(3):
                rows.append(square.W_FAIR / size * np.kron(r, I[x]))
                to.append(square.W_FAIR / size * (r @ X0.reshape(-1, 3))[x])
    for i in range(nu * nv * 3):
        rows.append(np.eye(nu * nv * 3)[i] * square.W_FILL / size)
        to.append(X0.ravel()[i] * square.W_FILL / size)
    A0, b0, A1, b1 = map(np.array, (rows0, to0, rows, to))
    x0 = np.linalg.lstsq(A0, b0, rcond=1e-10)[0]
    _, sv, Vt = np.linalg.svd(A0)
    Z = Vt[np.sum(sv > 1e-10 * sv[0]):].T
    return (x0 + Z @ np.linalg.lstsq(A1 @ Z, b1 - A1 @ x0, rcond=None)[0]).reshape(nu, nv, 3)


calls = []
def spy(X0, sides, ks, *a):
    r = solve0(X0, sides, ks, *a)
    calls.append((X0, sides, list(ks), a, r))
    return r
square._ls_solve = spy
fair0, square.FAIR_STEPS = square.FAIR_STEPS, (1.0,)      # (one solve: not again with more fairness)
raw = corner()
square.surface_from_sides(raw, {**{f"e{k}": "G1" for k in range(4)}, "sq_degree_u": 5, "sq_degree_v": 5,
                                "sq_spans_u": 2, "sq_spans_v": 1})
square.FAIR_STEPS, square._ls_solve = fair0, solve0
X0, sides, ks, a, got = calls[-1]
want = plain_solve(X0, sides, ks, *a)
check("the solver gives what its equations written out one by one give", max(ks) == 1
      and np.abs(got - want).max() < 1e-7 * a[-1], (got.shape, np.abs(got - want).max() / a[-1]))

# a real soft box: its eight corners
P.add_primitive(kind='BOX', width=4.0, depth=3.0, height=2.0)
box = ctx.active_object
mids = brep_mids(box)
text = box[store.PROP_BREP]
sides_calls, sample0 = [], square.surface_from_sides
square.surface_from_sides = lambda raw, p, known=None: sides_calls.append(1) or sample0(raw, p, known)
runs.clear()
square._ls_solve = lambda *a: runs.append(1) or solve0(*a)
info, breps = jobs.run("edge_fillet", {"target": (text, jobs.xform(box))}, ["result"], edge_mids=mids, shape="SOFT",
                       radius=0.3, continuity=3, thumbweight=1.0, loose=True, smoothing=0.6)
out = steps.soft_corners(box, breps["result"], info, {"shape": "SOFT", "fill_corners": True})
square._ls_solve, square.surface_from_sides = solve0, sample0
b = store.brep_from_text(out)
check("a soft box: eight corners filled, closed", info["corners_filled"] == 8 and info["solid"],
      (info["corners_filled"], info["openings"], info["solid"]))
check("a soft box: one corner solved for all eight", len(sides_calls) == 8 and 0 < len(runs) <= 12,
      (len(sides_calls), len(runs)))
square.surface_from_sides = lambda raw, p, known=None: sample0(raw, p)        # each solved on its own
try:
    each, own_n, own_left = steps.fill_soft_corners(breps["result"], {"openings": info["corners_filled"],
                                                    "new_faces_local": info["new_faces_local"]})
finally:
    square.surface_from_sides = sample0
fa, fb = b.faces(), store.brep_from_text(each).faces()
d = max(np.abs(surf_points(f.surface(), 7) - surf_points(g.surface(), 7)).max() for f, g in zip(fa, fb)) / 0.3
check("a soft box: the same surfaces as with every corner solved", own_n == 8 and len(fa) == len(fb) and d < 1e-5, d)


# -- a coarse mesh first ------------------------------------------------------------------------
tris = lambda o: len(o.data.polygons)
P.add_primitive(kind='BOX', width=4.0, depth=3.0, height=2.0)
o = ctx.active_object
store.set_geometry_text(o, out, ctx)
full = tris(o)
check("a background Blender: the exact mesh at once", not store.waits(o) and not history._drafted)
timers0, store._timers = store._timers, lambda: True
started = []
soon0, history._settle_soon = history._settle_soon, lambda first=None: started.append(1)


def anew(o):
    """o given its shape as one never meshed before (a remembered exact mesh would show at once)."""
    store._meshes.clear()
    meshkeep._bodies.clear()
    store.set_geometry_text(o, out, ctx)


store._exact_cost.clear()
anew(o)
coarse = tris(o)
check("in a window: a coarse mesh first", store.waits(o, store.W_DRAFT) and o.name in history._drafted and started
      and coarse < 0.5 * full, (coarse, full))
N = np.array([c_.vector for c_ in o.data.corner_normals])
check("the coarse mesh is shaded smoothly (unit normals)", np.abs(np.linalg.norm(N, axis=1) - 1).max() < 1e-3)


def settle():
    history._last_build[0] = history._last_change[0] = -1e9
    for _ in range(20):
        r = history._settle()
        if r is None:
            return True
        history._last_build[0] = -1e9
    return False


dup = o.copy()                                 # a copy made meanwhile, as Shift+D makes it
dup.data = o.data.copy()
ctx.collection.objects.link(dup)
pat = pattern._new_copy(ctx, o, np.eye(4), 1)
done = settle()
check("the exact one once things settle", done and tris(o) == full and not store.waits(o), (tris(o), full))
check("... also on copies made meanwhile", tris(dup) == full and tris(pat) == full and not store.waits(dup)
      and not store.waits(pat), (tris(dup), tris(pat)))
check("nothing waits any more", not history._drafted)
anew(o)
history._on_save()
check("saving writes the exact one first", tris(o) == full and not store.waits(o))
anew(o)
store.retessellate(o, ctx)
check("a changed tolerance shows at once, exactly", tris(o) == full and not store.waits(o))
anew(o)
ctx.view_layer.objects.active = o
bpy.ops.object.mode_set(mode='EDIT')
history._last_build[0] = -1e9
r = history._settle()
check("in Edit Mode the mesh is left alone", r is not None and r > 0 and store.waits(o, store.W_DRAFT))
bpy.ops.object.mode_set(mode='OBJECT')
check("... and written after it", settle() and tris(o) == full and not store.waits(o), (tris(o), full))
store.set_waits(o, store.W_DRAFT | store.W_PREVIEW)        # a preview drawn over a coarse mesh
history._drafted.add(o.name)
check("a preview over a coarse mesh: left to its rebuild, the timer ends", settle() and not history._drafted)
store.set_waits(o, 0xff, False)
P.add_primitive(kind='BOX', width=1.0, depth=1.0, height=1.0)
small = ctx.active_object
history._drafted.clear()
store.set_waits(small, store.W_DRAFT, False)
store._exact_cost[small.session_uid] = (6, 0.004)
store.write_mesh(small, store.get_brep(small), ctx)
check("a body known to mesh quickly: exactly at once", not store.waits(small) and not history._drafted)
store.set_geometry_text(o, out, ctx)
check("a shape meshed before: its exact mesh at once", tris(o) == full and not store.waits(o))
store._meshes.clear()
store.COARSE_FIRST[0] = False
store.set_geometry_text(o, out, ctx)
check("switched off: exactly at once", tris(o) == full and not store.waits(o))
store.COARSE_FIRST[0] = True

# the draft's shading: a cylinder's wall round up to its sharp rims, a fold inside a face kept
P.add_primitive(kind="CYLINDER", radius=1.0, height=2.0, caps=True)
cy = ctx.active_object
store.DRAFT[0] = True
store.write_mesh(cy, store.get_brep(cy), ctx)
store.DRAFT[0] = False
me = cy.data
worst = 0.0
for poly in me.polygons:
    wall = abs(poly.normal.z) < 0.5
    for li in poly.loop_indices:
        q, n = me.vertices[me.loops[li].vertex_index].co, me.corner_normals[li].vector
        want = np.array([q.x, q.y, 0.0]) / np.hypot(q.x, q.y) if wall else np.array([0, 0, np.sign(poly.normal.z)])
        worst = max(worst, np.degrees(np.arccos(np.clip(abs(float(np.array(n) @ want)), -1, 1))))
check("a draft cylinder: round wall, flat caps, sharp rims", worst < 1.5, f"worst {worst:.2f} deg")
cu = bpy.data.curves.new("prof", 'CURVE')
cu.dimensions = '3D'
sp = cu.splines.new('POLY')
prof = [(0, 0, 0), (2.0, 0, 0), (2.0, 0, 0.25), (0.5, 0, 0.5), (0.5, 0, 3.0), (0, 0, 3.0)]
sp.points.add(len(prof) - 1)
for q, c_ in zip(sp.points, prof):
    q.co = (*c_, 1.0)
co = bpy.data.objects.new("prof", cu)
ctx.collection.objects.link(co)
P.revolve(inputs=json.dumps([[co.name, "S0"]]), angle=360.0, axis="Z", pivot="WORLD")
rv = ctx.active_object
b = store.get_brep(rv)
if b.face_count() < 2:                          # (one face with folds: give it company, so that it is a body)
    _, breps = jobs.run("join", {"a": (rv[store.PROP_BREP], steps.IDENT), "b": (cy[store.PROP_BREP],
                        {**steps.IDENT, "loc": [9.0, 0.0, 0.0]})}, ["joined"], order=["a", "b"], into="a", tolerance=1e-6)
    store.set_geometry_text(rv, breps["joined"], ctx)
    b = store.get_brep(rv)
store.DRAFT[0] = True
store.write_mesh(rv, b, ctx)
store.DRAFT[0] = False
bv = BVHTree.FromPolygons([tuple(v.co) for v in rv.data.vertices], [tuple(q.vertices) for q in rv.data.polygons])
rim = max(bv.find_nearest((2.0 * np.cos(a_), 2.0 * np.sin(a_), z))[3] for a_ in np.linspace(0, 6.2, 40)
          for z in (0.02, 0.12, 0.23))
check("a draft keeps a thin plate's side (a fold inside one face)", rim < 0.02, f"{rim:.4f} off")

# it all goes through a command and a file
store._timers, history._settle_soon = timers0, soon0
history._drafted.clear()
path = os.path.join(tempfile.mkdtemp(), "t.blend")
bpy.ops.wm.save_as_mainfile(filepath=path)
store._exact_cost[1] = (2, 1.0)
bpy.ops.wm.open_mainfile(filepath=path)
check("another file: no cost kept", 1 not in store._exact_cost)

print("\nALL PASSED" if ok else "\nFAILED")
sys.stdout.flush()
jobs.shutdown()
if not ok:
    sys.exit(1)
