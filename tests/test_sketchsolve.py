"""Constrained Sketch solver (sketchsolve.py, pure numpy) and the sketch on a
curve object (sketch.py):
    python3 tools/run_headless.py tests/test_sketchsolve.py
The solver part needs only numpy (the module is loaded straight from its
file); the object part runs when bpy is there."""
import importlib.util, json, math, os, sys, tempfile, time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("sketchsolve", os.path.join(ROOT, "blender_nurbs", "sketchsolve.py"))
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)
Sketch, System, Plane = ss.Sketch, ss.System, ss.Plane

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

close = lambda a, b, tol=1e-10: bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0.0, atol=tol))
rng = np.random.default_rng(7)
PI = math.pi
pos = lambda sk, *ps: np.array([sk.points[p] for p in ps])


# --- every row's gradient against finite differences (2D, and 3D points in a tilted plane) -------
def fd_error(row, z, h=1e-6):
    ix, fn = row
    g = np.zeros(len(z))
    np.add.at(g, ix, fn(z)[1])
    num = np.zeros(len(z))
    for k in set(int(i) for i in ix):
        zp, zm = z.copy(), z.copy()
        zp[k] += h
        zm[k] -= h
        num[k] = (fn(zp)[0] - fn(zm)[0]) / (2 * h)
    return float(np.abs(g - num).max())

def all_rows(pl, d, z):
    P = [np.arange(d * k, d * k + d) for k in range(4)]
    s = len(z) - 2
    return {"coord": ss.row_coord(P[0], pl.ey, 0.3), "axis": ss.row_axis(P[0], P[1], pl.ex, 0.2),
            "dist": ss.row_dist(P[0], P[1], 0.7, pl.ex), "circle": ss.row_circle(P[0], P[1], s, pl.ex),
            "value": ss.row_value(s, 0.4), "sin": ss.row_sin(pl, *P), "cos": ss.row_cos(*P),
            "angle": ss.row_angle(pl, *P, 0.6), "ptline": ss.row_ptline(pl, P[0], P[1], P[2], 0.1),
            "ptline+r": ss.row_ptline(pl, P[0], P[1], P[2], 0.0, s, -1.0),
            "tan_at": ss.row_tan_at(P[0], P[1], P[2], P[3]), "tan_at shared": ss.row_tan_at(P[2], P[1], P[2], P[3]),
            "cc": ss.row_cc(P[0], s, P[1], s + 1, 1.0, -1.0, pl.ex), "sin shared": ss.row_sin(pl, P[0], P[2], P[1], P[2]),
            "mid": ss.row_mid(P[0], P[1], P[2], pl.ey), "equal len": ss.row_equal_len(*P), "diff": ss.row_diff(s, s + 1),
            "sym perp": ss.row_sym_perp(*P), "sym mid": ss.row_sym_mid(pl, *P)}

worst = {}
for trial in range(20):
    z2 = np.concatenate([rng.normal(size=8), rng.uniform(0.5, 2.0, size=2)])
    for name, row in all_rows(Plane(), 2, z2).items():
        worst[name] = max(worst.get(name, 0.0), fd_error(row, z2))
    # 3D: points in a tilted plane (the relations' plane), so the planar formulas apply
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    pl3 = Plane(q[:, 0], q[:, 1])
    uv = rng.normal(size=(4, 2))
    z3 = np.concatenate([(np.outer(uv[:, 0], q[:, 0]) + np.outer(uv[:, 1], q[:, 1])).ravel(), rng.uniform(0.5, 2.0, size=2)])
    for name, row in all_rows(pl3, 3, z3).items():
        worst["3D " + name] = max(worst.get("3D " + name, 0.0), fd_error(row, z3))
bad = {k: v for k, v in worst.items() if v > 2e-8}
check("gradients match finite differences (19 rows, 2D and 3D)", not bad, f"worst {max(worst.values()):.1e} {bad}")

# --- the factorisation: least-norm step, rank, the rows a dependent row leans on ------------------
A = rng.normal(size=(5, 9))
A[3] = 2.0 * A[0] - 0.5 * A[2]                 # row 3 depends on rows 0 and 2
F = ss._Factor(A)
b = rng.normal(size=4)
x = F.least_norm(b)
ref = np.linalg.lstsq(A[F.indep], b, rcond=None)[0]
check("factor: rank, dependent row", F.rank == 4 and F.indep == [0, 1, 2, 4] and [i for i, _ in F.dep] == [3])
check("factor: least-norm step equals the pseudo-inverse's", close(x, ref, 1e-12) and close(A[F.indep] @ x, b, 1e-12))
check("factor: the dependent row's group", F.group(F.dep[0][1]) == [0, 2], F.group(F.dep[0][1]))
check("factor: Q orthonormal", close(F.Q.T @ F.Q, np.eye(4), 1e-14))


# --- a rectangle: freedoms as relations are added, exact values, states ---------------------------
def rectangle(at=((0.3, 0.2), (19, 1), (21, 9), (-1, 11))):
    sk = Sketch()
    P = [sk.point(*p) for p in at]
    L = [sk.line(P[i], P[(i + 1) % 4]) for i in range(4)]
    return sk, P, L

sk, P, L = rectangle()
dofs = [sk.check()["dof"]]
for kind, ln in (("horizontal", L[0]), ("vertical", L[1]), ("horizontal", L[2]), ("vertical", L[3])):
    sk.add(kind, ln)
    dofs.append(sk.solve()["dof"])
check("rectangle: 4 free lines 8 freedoms (ends shared), then 7, 6, 5, 4", dofs == [8, 7, 6, 5, 4], dofs)
w, h = sk.add("length", L[0], value=20.0), sk.add("length", L[1], value=10.0)
r = sk.solve()
check("rectangle: width and height leave 2 (its position)", r["dof"] == 2 and r["ok"], r["dof"])
check("rectangle: still free, every line", set(r["state"].values()) == {"free"})
sk.add("coincident", P[0], "O")
r = sk.solve()
check("rectangle: on the origin: fully defined", r["dof"] == 0 and r["ok"] and set(r["state"].values()) == {"fixed"})
check("rectangle: exact corners", close(pos(sk, *P), [(0, 0), (20, 0), (20, 10), (0, 10)], 1e-13), pos(sk, *P).ravel())
check("rectangle: no problems reported", r["problems"] == [] and r["suggest"] is None)
rect_record = json.dumps(sk.to_dict())

# from the same record: the same answer, to the bit; and the record round trip
a, b = Sketch.from_dict(json.loads(rect_record)), Sketch.from_dict(json.loads(rect_record))
a.set_value(w, 33.0); b.set_value(w, 33.0)
ra, rb = a.solve(), b.solve()
check("record: round trip, the same solve to the bit", a.to_dict() == b.to_dict() and ra == rb
      and json.loads(json.dumps(a.to_dict())) == a.to_dict())
check("rectangle: width edited to 33", close(pos(a, *P), [(0, 0), (33, 0), (33, 10), (0, 10)], 1e-13))

# --- redundant and conflicting relations: reported, the same suggestion every run ------------------
def with_extra(kind, *on, **kw):
    s = Sketch.from_dict(json.loads(rect_record))
    before = s.to_dict()["points"]
    k = s.add(kind, *on, **kw)
    return s, k, s.solve(), before

s, k, r, before = with_extra("perpendicular", L[0], L[1])
check("redundant: a square corner on a rectangle", r["redundant"] == [k] and r["conflicting"] == [] and r["ok"]
      and r["suggest"] == k, r["problems"])
hv = [rel["id"] for rel in s.relations if rel["t"] in ("horizontal", "vertical")]
check("redundant: names the two it repeats", r["problems"][0]["with"] == hv[:2], (r["problems"], hv))
check("redundant: nothing moved", s.to_dict()["points"] == before)
s, k, r, before = with_extra("distance", P[0], P[2], value=30.0)       # the diagonal is sqrt(500)
check("conflict: a diagonal that can't be", r["conflicting"] == [k] and not r["ok"] and r["solved"]
      and r["suggest"] == k, r["problems"])
check("conflict: the older relations win, nothing moved", s.to_dict()["points"] == before)
check("conflict: names what it clashes with",
      set(r["problems"][0]["with"]) >= {w, h} and k not in r["problems"][0]["with"], r["problems"])
s, k, r, _ = with_extra("length", L[2], value=20.0)                    # the opposite side: already 20
check("redundant: a dimension that repeats", r["redundant"] == [k] and r["ok"])
s.set_value(k, 21.0)
r2 = s.solve()
check("conflict: the repeated dimension given another value", r2["conflicting"] == [k] and r2["suggest"] == k)
s, k, r, _ = with_extra("coincident", P[1], P[1])
check("redundant: a point joined to itself", r["redundant"] == [k])

seen = set()
for trial in range(12):
    s = Sketch.from_dict(json.loads(rect_record))
    for p in s.points.values():                      # start elsewhere each time
        p[0] += rng.normal() * 0.5
        p[1] += rng.normal() * 0.5
    k1 = s.add("perpendicular", L[2], L[3])
    k2 = s.add("distance", P[1], P[3], value=40.0)
    k3 = s.add("parallel", L[0], L[2])
    order = rng.permutation(len(s.relations))        # the list's order must not matter, only the ids
    s.relations = [s.relations[i] for i in order]
    r = s.solve()
    seen.add((tuple(r["redundant"]), tuple(r["conflicting"]), r["suggest"], r["dof"],
              json.dumps(r["problems"])))
check("diagnosis: the same report from 12 different starts and list orders", len(seen) == 1
      and next(iter(seen))[:3] == ((k1, k3), (k2,), k2), seen)

# a target that can't be reached: the sketch stays, the dimension is named
s = Sketch()
A, B, C = s.point(0, 0), s.point(4, 0), s.point(2, 3)
la, lb, lc = s.line(A, B), s.line(B, C), s.line(C, A)
da, db, dc = (s.add("length", ln, value=v) for ln, v in ((la, 4.0), (lb, 3.0), (lc, 3.0)))
r = s.solve()
tri = s.to_dict()["points"]
s.set_value(da, 9.0)                                  # 3 + 3 < 9
r = s.solve()
check("unreachable: a triangle 9, 3, 3 is refused, the sketch left as it was",
      not r["solved"] and not r["ok"] and r["unsolved"] == [da] and r["suggest"] == da and s.to_dict()["points"] == tri,
      r["problems"])
s.set_value(da, 5.0)
r = s.solve()
check("unreachable: and solves again with 5", r["ok"] and close(s.measure(da), 5.0) and close(s.measure(db), 3.0))


# --- a slot: two lines, two arcs, tangent at shared ends -------------------------------------------
def slot():
    sk = Sketch()
    A, B, C, D = sk.point(0.2, 5.1), sk.point(19, 5.5), sk.point(20, -5), sk.point(0, -4.6)
    Cl, Cr = sk.point(0.3, 0.1), sk.point(20.2, 0.3)
    top, bot = sk.line(A, B), sk.line(C, D)
    right, left = sk.arc(Cr, C, B), sk.arc(Cl, A, D)    # counter-clockwise: bottom to top, top to bottom
    return sk, (A, B, C, D, Cl, Cr), (top, bot, right, left)

sk, (A, B, C, D, Cl, Cr), (top, bot, right, left) = slot()
check("slot: free, 10 freedoms (14 unknowns, 4 arc rows)", sk.check()["dof"] == 10)
tans = [sk.add("tangent", ln, ar) for ln, ar in ((top, right), (bot, right), (top, left), (bot, left))]
r = sk.solve()
check("slot: 4 tangencies leave 6 (a tapered slot)", r["dof"] == 6 and r["ok"], r["dof"])
sk.add("horizontal", top)
sk.add("parallel", top, bot)
rr, ll = sk.add("radius", right, value=5.0), sk.add("length", top, value=20.0)
check("slot: level, parallel, radius, length leave 2", sk.solve()["dof"] == 2)
sk.add("coincident", Cl, "O")
r = sk.solve()
check("slot: fully defined, no problems", r["dof"] == 0 and r["ok"] and r["problems"] == [], r["problems"])
want = [(0, 5), (20, 5), (20, -5), (0, -5), (0, 0), (20, 0)]
check("slot: exact points", close(pos(sk, A, B, C, D, Cl, Cr), want, 1e-13), np.abs(pos(sk, A, B, C, D, Cl, Cr) - want).max())
check("slot: both radii 5, both arcs half circles", close([sk.radius(left), sk.radius(right)], 5.0, 1e-13)
      and close([sk.sweep(left), sk.sweep(right)], PI, 1e-13))
slot_record = json.dumps(sk.to_dict())
SA, SB = A, B                                           # (A, B, C are used again below)

# dimension edits: nothing turns over
def slot_sound(s, R, Lg):
    pts = pos(s, A, B, C, D, Cl, Cr)
    return (close(pts, [(0, R), (Lg, R), (Lg, -R), (0, -R), (0, 0), (Lg, 0)], 1e-11)
            and close([s.sweep(left), s.sweep(right)], PI, 1e-11) and close([s.radius(left), s.radius(right)], R, 1e-11))

steps = []
good = True
for R, Lg in ((12.0, 20.0), (12.0, 2.0), (0.25, 2.0), (0.25, 300.0), (40.0, 1.0), (5.0, 20.0)):
    sk.set_value(rr, R)
    sk.set_value(ll, Lg)
    r = sk.solve()
    steps.append(r["substeps"])
    good &= r["ok"] and slot_sound(sk, R, Lg)
check("slot: radius 5 -> 12 -> 0.25 -> 40, length 20 -> 2 -> 300 -> 1: no arc or tangency flips", good, steps)

# an S of two arcs, tangent at the shared end, and its tangent lead-in line
s = Sketch()
p0, p1, p2 = s.point(0, 0), s.point(4.1, 0.2), s.point(8, 0)
c1, c2 = s.point(2, -0.1), s.point(6.1, 0)
a1 = s.arc(c1, p1, p0)          # over the top: from p1 counter-clockwise to p0
a2 = s.arc(c2, p1, p2)          # under: from p1 counter-clockwise to p2
check("S: free, 8 freedoms", s.check()["dof"] == 8)
t12 = s.add("tangent", a1, a2)
s.add("coincident", p0, "O")
s.add("on", c1, "X")
r1, r2 = s.add("radius", a1, value=2.0), s.add("radius", a2, value=2.0)
r = s.solve()
check("S: arcs tangent at their shared end", r["ok"] and r["dof"] == 2 and s.relation(t12)["signs"] == [1, 1], r["dof"])
s.add("on", c2, "X")
s.add("on", p2, "X")
r = s.solve()
check("S: fully defined, exact", r["ok"] and r["dof"] == 0
      and close(pos(s, p0, p1, p2, c1, c2), [(0, 0), (4, 0), (8, 0), (2, 0), (6, 0)], 1e-12), pos(s, p0, p1, p2, c1, c2).ravel())
good = True
for Ra, Rb in ((0.5, 7.0), (30.0, 0.1), (2.0, 2.0)):
    s.set_value(r1, Ra)
    s.set_value(r2, Rb)
    r = s.solve()
    good &= r["ok"] and close(pos(s, p1, p2, c2), [(2 * Ra, 0), (2 * Ra + 2 * Rb, 0), (2 * Ra + Rb, 0)], 1e-10) \
        and close([s.sweep(a1), s.sweep(a2)], PI, 1e-10)
check("S: radii 2 -> 0.5 / 7 -> 30 / 0.1: stays an S (outside tangency, half circles)", good)

# two circles, tangent without a shared point: outside stays outside, inside stays inside
for name, x2, signs in (("outside", 9.0, [1, 1]), ("inside", 2.5, [1, -1])):
    s = Sketch()
    k1, k2 = s.circle((0, 0), 5.0), s.circle((x2, 1.0), 3.0)
    t = s.add("tangent", k1, k2)
    s.add("coincident", s.end(k1, 0), "O")
    s.add("on", s.end(k2, 0), "X")
    ra, rb = s.add("radius", k1, value=5.0), s.add("radius", k2, value=3.0)
    r = s.solve()
    good = r["ok"] and r["dof"] == 0 and s.relation(t)["signs"] == signs
    for Ra, Rb in ((5.0, 30.0), (40.0, 30.0), (40.0, 1.0)) if name == "outside" else ((5.0, 0.5), (50.0, 4.9), (6.0, 5.5)):
        s.set_value(ra, Ra)
        s.set_value(rb, Rb)
        r = s.solve()
        d = float(pos(s, s.end(k2, 0))[0, 0])
        good &= r["ok"] and close(d, Ra + Rb if name == "outside" else Ra - Rb, 1e-10) and d > 0
    check(f"circles tangent {name}: stay {name} through radius edits", good, d)

# a belt: two lines tangent to two circles, their ends on the circles (4 such lines exist: these stay the outer two)
s = Sketch()
k1, k2 = s.circle((0, 0), 3.0), s.circle((10, 0.5), 2.0)
up, dn = s.line((0.5, 3.2), (10.3, 2.4)), s.line((0.4, -2.9), (10.2, -1.6))
s.add("coincident", s.end(k1, 0), "O")
s.add("on", s.end(k2, 0), "X")
dd = s.add("distance", s.end(k1, 0), s.end(k2, 0), value=10.0)
ra, rb = s.add("radius", k1, value=3.0), s.add("radius", k2, value=2.0)
for ln in (up, dn):
    s.add("on", s.end(ln, 0), k1); s.add("on", s.end(ln, 1), k2)
    s.add("tangent", ln, k1); s.add("tangent", ln, k2)
def belt_sound(R1, R2, d):
    nx = (R1 - R2) / d
    ny = math.sqrt(1.0 - nx * nx)
    return (close(pos(s, s.end(up, 0), s.end(up, 1)), [(R1 * nx, R1 * ny), (d + R2 * nx, R2 * ny)], 1e-10)
            and close(pos(s, s.end(dn, 0), s.end(dn, 1)), [(R1 * nx, -R1 * ny), (d + R2 * nx, -R2 * ny)], 1e-10))
r = s.solve()
good = r["ok"] and r["dof"] == 0 and r["problems"] == [] and belt_sound(3.0, 2.0, 10.0)
for R1, R2, d in ((3.0, 6.0, 10.0), (0.5, 6.0, 7.0), (4.0, 0.1, 30.0), (3.0, 2.0, 5.5)):
    for rid, v in ((ra, R1), (rb, R2), (dd, d)):
        s.set_value(rid, v)
    r = s.solve()
    good &= r["ok"] and belt_sound(R1, R2, d)
check("belt: lines touching two circles at their ends stay the outer tangents through radius and distance edits", good,
      (r["ok"], r["dof"], r["problems"]))

# a rounded corner: fillet arc between two lines, tangent at shared ends; an angle dimension swings one line
s = Sketch()
O_, E1, E2, T1, T2, Cc = s.point(0, 0), s.point(10, 0), s.point(7.1, 7.0), s.point(2.4, 0), s.point(1.7, 1.7), s.point(2.4, 1.0)
l1, l2 = s.line(T1, E1), s.line(T2, E2)
ax = s.line(O_, T1)                                  # the first line's run-in from the corner
fil = s.arc(Cc, T2, T1)                              # counter-clockwise from the second line round to the first
s.add("coincident", O_, "O")
s.add("horizontal", ax)
s.add("horizontal", l1)
tA, tB = s.add("tangent", l1, fil), s.add("tangent", l2, fil)
s.add("on", O_, l2)                                  # the second line runs through the corner too
ang = s.add("angle", l1, l2, value=45.0)
rad = s.add("radius", fil, value=1.0)
s.add("length", l1, value=6.0)
s.add("length", l2, value=6.0)
r = s.solve()
sides = (s.relation(tA)["side"], s.relation(tB)["side"])
def corner_sound(a_deg, R):
    a = math.radians(a_deg)
    d = R / math.tan(a / 2)                          # corner to each tangent point
    bis = np.array([math.cos(a / 2), math.sin(a / 2)])
    return (close(pos(s, T1), [(d, 0)], 1e-9) and close(pos(s, T2), [(d * math.cos(a), d * math.sin(a))], 1e-9)
            and close(pos(s, Cc), [bis * R / math.sin(a / 2)], 1e-9) and close(s.sweep(fil), PI - a, 1e-9))
check("fillet corner: fully defined at 45 degrees", r["ok"] and r["dof"] == 0 and corner_sound(45, 1.0), (r["dof"], r["problems"]))
good, steps = True, []
for a_deg, R in ((150.0, 1.0), (10.0, 1.0), (90.0, 4.0), (170.0, 0.2), (45.0, 30.0), (45.0, 1.0)):
    s.set_value(ang, a_deg)
    s.set_value(rad, R)
    r = s.solve()
    steps.append(r["substeps"])
    good &= r["ok"] and corner_sound(a_deg, R) and (s.relation(tA)["side"], s.relation(tB)["side"]) == sides
check("fillet corner: angle 45 -> 150 -> 10 -> 90 -> 170, radius 1 -> 4 -> 0.2 -> 30: the fillet stays in its corner", good, steps)

# a triangle keeps its handedness through angle edits
s = Sketch()
A, B, C = s.point(0, 0), s.point(10, 0), s.point(3, 4)
ab, ac, bc = s.line(A, B), s.line(A, C), s.line(B, C)
s.add("coincident", A, "O"); s.add("horizontal", ab); s.add("length", ab, value=10.0); s.add("length", ac, value=5.0)
ang = s.add("angle", ab, ac, value=60.0)
good = s.solve()["dof"] == 0
for a_deg in (60.0, 120.0, 179.0, 10.0, 0.5, 90.0):
    s.set_value(ang, a_deg)
    r = s.solve()
    a = math.radians(a_deg)
    good &= r["ok"] and close(pos(s, C), [(5 * math.cos(a), 5 * math.sin(a))], 1e-10)
check("triangle: angle 60 -> 120 -> 179 -> 10 -> 0.5 -> 90 stays on its side", good)


# --- relations to the sketch's own frame -----------------------------------------------------------
s = Sketch()
ln = s.line((1.0, 2.0), (4.0, 3.5))
k = s.circle((3.0, 3.0), 1.2)
p, q, c = s.end(ln, 0), s.end(ln, 1), s.end(k, 0)
s.add("on", p, "Y")
s.add("distance", p, "X", value=2.5)                  # above the X axis: stays above
s.add("perpendicular", ln, "Y")
s.add("distance", p, q, value=4.0, axis="x")
s.add("tangent", "X", k)
s.add("tangent", "Y", k)
s.add("radius", k, value=1.5)
r = s.solve()
check("frame: on axis, distance from axis, square to axis, circle tangent to both axes",
      r["ok"] and r["dof"] == 0 and close(pos(s, p, q, c), [(0, 2.5), (4, 2.5), (1.5, 1.5)], 1e-12), pos(s, p, q, c).ravel())


# --- independent pieces: one conflicts, the other still solves --------------------------------------
s = Sketch()
l1, l2 = s.line((0, 0), (5, 1)), s.line((10, 10), (14, 12))
s.add("length", l1, value=5.0)
bad = s.add("length", l1, value=6.0)
s.add("horizontal", l2)
k2 = s.add("length", l2, value=3.0)
r = s.solve()
check("pieces: 2 pieces, the conflict in one, the other solved", r["pieces"] == 2 and r["conflicting"] == [bad]
      and close(s.measure(k2), 3.0) and abs(pos(s, s.end(l2, 0))[0, 1] - pos(s, s.end(l2, 1))[0, 1]) < 1e-13)

# --- joining points that are apart: brought together, then one unknown ------------------------------
s = Sketch()
l1, l2 = s.line((0, 0), (5, 0)), s.line((6, 1), (6, 5))
j = s.add("coincident", s.end(l1, 1), s.end(l2, 0))
s.add("length", l1, value=5.0); s.add("length", l2, value=4.0)
r = s.solve()
check("join: ends apart are brought together and are then identical", r["ok"] and r["dof"] == 4
      and s.points[s.end(l1, 1)] == s.points[s.end(l2, 0)], (r["dof"], s.points))
r = s.solve()
check("join: the same freedoms once merged", r["dof"] == 4 and r["ok"])


# --- dragging ---------------------------------------------------------------------------------------
sk = Sketch.from_dict(json.loads(slot_record))          # fully defined: nothing gives
before = sk.to_dict()["points"]
r = sk.drag({B: (30.0, 40.0)})
check("drag: a fully defined slot does not move", close(pos(sk, A, B, C, D), [(0, 5), (20, 5), (20, -5), (0, -5)], 1e-9),
      np.abs(pos(sk, A, B, C, D) - [(0, 5), (20, 5), (20, -5), (0, -5)]).max())

s, P, L = rectangle(((0, 0), (20, 0), (20, 10), (0, 10)))
for kind, ln in (("horizontal", L[0]), ("vertical", L[1]), ("horizontal", L[2]), ("vertical", L[3])):
    s.add(kind, ln)
wid = s.add("length", L[0], value=20.0)
far = s.line((50, 50), (60, 55))                        # another piece
far_pts = [list(s.points[s.end(far, 0)]), list(s.points[s.end(far, 1)])]
s.solve()
t0 = time.perf_counter()
r = s.drag({P[2]: (26.0, 14.0)})
drag_ms = (time.perf_counter() - t0) * 1e3
check("drag: the corner is under the mouse, exactly", close(pos(s, P[2]), [(26, 14)], 1e-13) and r["solved"],
      np.abs(pos(s, P[2]) - (26, 14)).max())
check("drag: relations hold (width 20, square)", close(s.measure(wid), 20.0, 1e-10)
      and abs(pos(s, P[0])[0, 1] - pos(s, P[1])[0, 1]) < 1e-12 and abs(pos(s, P[1])[0, 0] - pos(s, P[2])[0, 0]) < 1e-12)
check("drag: the rest moved the least it could (the bottom edge stayed level at 0)",
      close(pos(s, *P), [(6, 0), (26, 0), (26, 14), (6, 14)], 1e-12), pos(s, *P).ravel())
check("drag: the other piece is untouched, to the bit", [s.points[s.end(far, 0)], s.points[s.end(far, 1)]] == far_pts)

s = Sketch()                                            # a point held on the X axis slides to the mouse's foot
p = s.point(1.0, 0.0)
s.add("on", p, "X")
r = s.drag({p: (3.0, 2.0)})
check("drag: a point on the X axis goes to the foot of the mouse", close(pos(s, p), [(3.0, 0.0)], 1e-6), pos(s, p))

s = Sketch()                                            # a line of fixed length follows its dragged end
ln = s.line((0, 0), (5, 0))
s.add("length", ln, value=5.0)
a, b = s.end(ln, 0), s.end(ln, 1)
good, path = True, []
for k in range(1, 41):                                  # the mouse runs up from (5, 0) to (5, 8)
    r = s.drag({b: (5.0, 0.2 * k)})
    good &= r["solved"] and close(pos(s, b), [(5.0, 0.2 * k)], 1e-13) and close(s.measure(s.relations[0]["id"]), 5.0, 1e-12)
    path.append(pos(s, a)[0])
path = np.array(path)
check("drag: fixed-length line, dragged end under the mouse on every move", good)
check("drag: the other end trails behind (moves up, less than the mouse, and never back)",
      bool(np.all(np.diff(path[:, 1]) > 0) and path[-1, 1] < 8.0 and np.all(np.diff(path[:, 0]) > -1e-9)), path[-1])

s = Sketch()                                            # a circle's rim: the radius follows, the centre stays
k = s.circle((2.0, 1.0), 3.0)
s.add("coincident", s.end(k, 0), "O")
r = s.drag(radii={k: 4.5})
check("drag: a circle's radius", close(s.radius(k), 4.5, 1e-9) and close(pos(s, s.end(k, 0)), [(0, 0)], 1e-12))

s = Sketch()                                            # an arc's end can't be dragged across its other end
arc = s.arc((0, 0), (5, 0), (0, 5))
s.add("coincident", s.end(arc, 2), "O")
s.add("radius", arc, value=5.0)
s.add("on", s.end(arc, 0), "X")
r = s.solve()
r = s.drag({s.end(arc, 1): (5.0, -3.0)})                # past the start, the other way round
check("drag: an arc's end stops before it crosses the start (no flip), sketch consistent",
      r["reached"] < 1.0 and 0.0 < s.sweep(arc) < PI and close(np.linalg.norm(pos(s, s.end(arc, 1))), 5.0, 1e-9),
      (r["reached"], s.sweep(arc)))


def more_relations():
    # --- midpoint, equal, fix, symmetric, lines given as two points -------------------------------------
    s = Sketch()
    ln = s.line((0, 0), (4, 0.3)); mp = s.point(1.5, 1.0)
    s.add("midpoint", mp, ln)
    r = s.solve()
    check("midpoint: the point halves the line", r["ok"] and close(s.pos(mp), 0.5 * (s.pos(s.end(ln, 0)) + s.pos(s.end(ln, 1)))), r["dof"])
    s.drag({s.end(ln, 1): (6, 2)})
    check("... and stays its middle when an end is dragged", close(s.pos(mp), 0.5 * (s.pos(s.end(ln, 0)) + s.pos(s.end(ln, 1))))
          and close(s.pos(s.end(ln, 1)), (6, 2)))
    l2 = s.line((0, 2), (1, 3))
    s.add("equal", ln, l2)
    r = s.solve()
    lens = [float(np.linalg.norm(s.pos(s.end(k, 1)) - s.pos(s.end(k, 0)))) for k in (ln, l2)]
    check("equal: two lines of one length", r["ok"] and abs(lens[0] - lens[1]) < 1e-12, lens)
    c1 = s.circle((5, 5), 1.0); c2 = s.circle((8, 5), 2.0)
    s.add("equal", c1, c2)
    r = s.solve()
    check("equal: two circles of one radius (the least change: both 1.5)", r["ok"] and close([s.radius(c1), s.radius(c2)], [1.5, 1.5]))
    rr = s.add("radius", c1, value=0.75); s.solve()
    check("... a radius on one sets both", close([s.radius(c1), s.radius(c2)], [0.75, 0.75]))
    fx = s.point(2.0, -3.0)
    s.add("fix", fx)
    r = s.drag({fx: (9, 9)})
    check("fix: a fixed point does not follow a drag", close(s.pos(fx), (2, -3)), s.pos(fx))
    check("... and has no freedom", r["free"][fx] == [False, False], r["free"][fx])
    q1, q2 = s.point(1, 2), s.point(-1.2, 2.5)
    sy = s.add("symmetric", q1, q2, "Y")
    r = s.solve()
    check("symmetric about the Y axis: mirror images (the least change)", r["ok"] and close(s.pos(q1), (1.1, 2.25))
          and close(s.pos(q2), (-1.1, 2.25)), (s.pos(q1), s.pos(q2)))
    s.drag({q1: (3, 1)})
    check("... dragging one moves its twin", close(s.pos(q1), (3, 1)) and close(s.pos(q2), (-3, 1)))
    ax = s.line((0, -1), (2, 1)); t1, t2 = s.point(2, 0), s.point(0.3, 1.9)
    s.add("symmetric", t1, t2, ax); r = s.solve()
    A_, B_ = s.pos(s.end(ax, 0)), s.pos(s.end(ax, 1)); u_ = (B_ - A_) / np.linalg.norm(B_ - A_)
    m_ = 0.5 * (s.pos(t1) + s.pos(t2)) - A_
    check("symmetric about a line of the sketch", r["ok"] and abs(float((s.pos(t2) - s.pos(t1)) @ u_)) < 1e-10
          and abs(float(u_[0] * m_[1] - u_[1] * m_[0])) < 1e-10)
    dq = s.add("distance", q1, q2, value=4.0); r = s.solve()
    check("a distance across the twins: 2 on each side", r["ok"] and close(s.pos(q1)[0], 2.0) and close(s.pos(q2)[0], -2.0))
    s = Sketch()
    a_, b_, c_ = s.point(0, 0), s.point(3, 0.2), s.point(1, 2)
    s.add("horizontal", [a_, b_])
    an_ = s.add("angle", [a_, b_], [a_, c_], value=45.0)
    ln_ = s.add("length", [a_, c_], value=2.0)
    r = s.solve()
    check("lines given as two points: horizontal, angle 45, length 2", r["ok"] and abs(s.pos(b_)[1] - s.pos(a_)[1]) < 1e-12
          and abs(s.measure(an_) - 45.0) < 1e-9 and abs(float(np.linalg.norm(s.pos(c_) - s.pos(a_))) - 2.0) < 1e-11, r["dof"])
    check("... kept in the record", Sketch.from_dict(json.loads(json.dumps(s.to_dict()))).to_dict() == s.to_dict())

    # --- check(loose): what depends on older relations, before the sketch is solved -----------------------
    s = Sketch()
    A, B, C, D = s.point(0, 0), s.point(4, 0), s.point(4, 2), s.point(0, 2)
    la, lb, lc, ld = s.line(A, B), s.line(B, C), s.line(C, D), s.line(D, A)
    for k_, l_ in (("horizontal", la), ("vertical", lb), ("horizontal", lc), ("vertical", ld)):
        s.add(k_, l_)
    pp = s.add("perpendicular", la, lb)
    ln5 = s.add("length", la, value=5.0)            # not reached yet: the sketch is not solved
    rep0, rep1 = s.check(), s.check(loose=True)
    check("check() on an unsolved sketch: the relation that does not hold is unsolved, nothing told redundant yet",
          rep0["redundant"] == [] and rep0["conflicting"] == [] and rep0["unsolved"] == [ln5] and not rep0["ok"], rep0["problems"])
    check("check(loose) also names the repeated relation (square to: both are level / upright)",
          rep1["redundant"] == [pp] and rep1["unsolved"] == [ln5], rep1["problems"])
    s.solve()
    check("... solved: check() holds and names the repeated one", s.check()["redundant"] == [pp] and s.check()["unsolved"] == [])

more_relations()

# --- free-form curves: G1 / G2 ends, rigid and scalable, an arc's length --------------------------------
def free_form():
    # the new rows against finite differences
    def rows6(pl, d, z):
        P = [np.arange(d * k, d * k + d) for k in range(6)]
        s = len(z) - 2
        out = {"curv line": ss.row_curv(pl, P[0], P[1], P[2], 0.6), "curv arc": ss.row_curv(pl, P[0], P[1], P[2], 0.6, ir=s, side=-1.0),
               "curv curve": ss.row_curv(pl, P[0], P[1], P[2], 0.6, other=(P[3], P[4], P[5], -0.4)),
               "curv joined": ss.row_curv(pl, P[0], P[1], P[2], 0.6, other=(P[0], P[4], P[5], 0.7)),
               "arc length": ss.row_arclen(pl, P[0], P[1], P[2], s, 0.9)}
        if d == 2:
            M = np.array([[0.4, -1.3], [1.3, 0.4]])
            out["similar x"] = ss.row_similar(P[0], P[1], P[2], M, pl.ex)
            out["similar y"] = ss.row_similar(P[0], P[1], P[2], M, pl.ey)
        return out
    worst = {}
    for trial in range(20):
        z2 = np.concatenate([rng.normal(size=12), rng.uniform(0.5, 2.0, size=2)])
        for name, row in rows6(Plane(), 2, z2).items():
            scale = max(1.0, float(np.abs(row[1](z2)[1]).max()))
            worst[name] = max(worst.get(name, 0.0), fd_error(row, z2) / scale)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        pl3 = Plane(q[:, 0], q[:, 1])
        uv = rng.normal(size=(6, 2))
        z3 = np.concatenate([(np.outer(uv[:, 0], q[:, 0]) + np.outer(uv[:, 1], q[:, 1])).ravel(), rng.uniform(0.5, 2.0, size=2)])
        for name, row in rows6(pl3, 3, z3).items():
            scale = max(1.0, float(np.abs(row[1](z3)[1]).max()))
            worst["3D " + name] = max(worst.get("3D " + name, 0.0), fd_error(row, z3) / scale)
    bad = {k: v for k, v in worst.items() if v > 1e-6}
    check("free-form rows: gradients match finite differences (curvature, similar, arc length; 2D and 3D)", not bad,
          f"worst {max(worst.values()):.1e} {bad}")
    check("knots of an open Endpoint spline: uniform and Bezier",
          ss._knots(6, 4, False) == [0, 0, 0, 0, 1, 2, 3, 3, 3, 3] and ss._knots(4, 4, False) == [0, 0, 0, 0, 1, 1, 1, 1]
          and ss._knots(7, 4, True) == [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2] and ss._knots(5, 3, True) == [0, 0, 0, 1, 1, 2, 2, 2])

    # a line, then a free-form curve from its end
    s = Sketch()
    A, B = s.point(0, 0), s.point(2, 0)
    ln = s.line(A, B)
    cv = s.spline([(2, 0), (3, 0.5), (4, 1.0), (5, 0.0)], order=4)
    c = s.curves[cv]
    check("a free-form curve: its CVs are points of the sketch, 8 freedoms + the line's 4", s.solve()["dof"] == 12
          and len(c["p"]) == 4 and s.end(cv, 0) == c["p"][0] and s.end(cv, 1) == c["p"][3])
    r_mid = s.add("tangent", cv, ln)
    check("tangent before the curve ends on the line: the line is to touch the curve in its middle (see mid_tangent)",
          s.relation(r_mid).get("mid") == 1 and "end" not in s.relation(r_mid), s.relation(r_mid))
    s.remove(r_mid)
    s.add("coincident", c["p"][0], B)
    g1 = s.add("tangent", cv, ln)
    rep = s.solve()
    cr = lambda u, v: float(u[0] * v[1] - u[1] * v[0])
    a = pos(s, c["p"][1])[0] - pos(s, c["p"][0])[0]
    u = pos(s, B)[0] - pos(s, A)[0]
    check("G1 with the line: the curve leaves along it, the same way on (one freedom less)",
          rep["ok"] and rep["dof"] == 9 and abs(cr(a, u)) < 1e-10 and float(a @ u) > 0.5 and s.relation(g1)["end"] == [0], (rep["dof"], a, u))
    s.remove(g1)
    g2 = s.add("curvature", ln, cv)                 # (either order)
    rep = s.solve()
    P = pos(s, *c["p"])
    u = pos(s, B)[0] - pos(s, A)[0]
    check("G2 with the line: the first three CVs in line with it (two freedoms less), no curvature at the end",
          rep["ok"] and rep["dof"] == 8 and abs(cr(P[1] - P[0], u)) < 1e-10 and abs(cr(P[2] - P[0], u)) < 1e-9
          and float(np.abs(P - [(2, 0), (3, 0.5), (4, 1.0), (5, 0.0)]).max()) < 0.75
          and abs(s.end_bend(cv, 0)[1]) < 1e-9 and s.relation(g2)["on"] == [cv, ln], (rep["dof"], P))
    s.add("fix", A)
    s.add("fix", B)
    s.solve()
    rep = s.drag({c["p"][2]: (4.0, 2.0)})
    P = pos(s, *c["p"])
    check("... the line fixed, CV 3 dragged off it: it can only slide along the line, the curve stays G2",
          abs(cr(P[2] - P[0], u)) < 1e-9 and abs(cr(P[1] - P[0], u)) < 1e-9 and close(pos(s, A, B), [pos(s, A)[0], P[0]])
          and abs(s.end_bend(cv, 0)[1]) < 1e-9 and float(np.linalg.norm(P[2] - (4.0, 2.0))) > 0.5, (P, rep["reached"]))
    d2 = Sketch.from_dict(json.loads(json.dumps(s.to_dict())))
    check("the record round-trips with a free-form curve and its end relation", d2.to_dict() == s.to_dict()
          and d2.solve()["dof"] == 4)

    # an arc, then a curve from its end: tangent, then the arc's curvature
    s = Sketch()
    O, S_, E = s.point(0, 0), s.point(1, 0), s.point(0, 1)
    arc = s.arc(O, S_, E)
    for q in (O, S_, E):
        s.add("fix", q)
    cv = s.spline([(0, 1), (-0.5, 1.3), (-1.2, 0.9), (-1.5, 0.0)], order=4)
    c = s.curves[cv]
    s.add("coincident", c["p"][0], E)
    g1 = s.add("tangent", cv, arc)
    rep = s.solve()
    P = pos(s, *c["p"])
    check("G1 with an arc: the curve leaves square to the radius, away from the arc",
          rep["ok"] and abs(P[1, 1] - 1.0) < 1e-10 and P[1, 0] < -0.1 and s.relation(g1)["side"] == 1, P)
    s.remove(g1)
    g2 = s.add("curvature", cv, arc)
    rep = s.solve()
    t, k = s.end_bend(cv, 0)
    check("G2 with an arc: the curve starts with the arc's curvature (1 / r), bending the arc's way",
          rep["ok"] and close(t, (-1, 0)) and abs(k - 1.0) < 1e-9 and rep["dof"] == 4, (t, k, rep["dof"]))
    s.add("radius", arc, value=1.0)
    rep = s.solve()
    check("... a radius on the fixed arc repeats what is held (redundant)", rep["redundant"] != [] and rep["ok"], rep["problems"])

    # two free-form curves meeting end to start
    s = Sketch()
    a_ = s.spline([(-3, 1), (-2, 2), (-1, 1.5), (0, 0)], order=4)
    b_ = s.spline([(0, 0), (1, 0.3), (2, 1), (3, 0), (4, 1)], order=4)
    ca, cb = s.curves[a_], s.curves[b_]
    s.add("coincident", cb["p"][0], ca["p"][-1])
    g1 = s.add("tangent", a_, b_)
    rep = s.solve()
    (ta, ka), (tb, kb) = s.end_bend(a_, 1), s.end_bend(b_, 0)
    check("G1 between two curves: their end tangents in line, opposite ways in (a smooth joint)",
          rep["ok"] and abs(ta[0] * tb[1] - ta[1] * tb[0]) < 1e-10 and float(ta @ tb) < -0.99
          and s.relation(g1)["end"] == [1, 0] and s.relation(g1)["sense"] == 1 and rep["dof"] == 15, (ta, tb, rep["dof"]))
    s.remove(g1)
    s.add("curvature", a_, b_)
    rep = s.solve()
    (ta, ka), (tb, kb) = s.end_bend(a_, 1), s.end_bend(b_, 0)
    check("G2 between two curves: the same curvature through the joint (their inward bends cancel)",
          rep["ok"] and abs(ka + kb) < 1e-9 and abs(ka) > 1e-3 and float(ta @ tb) < -0.99 and rep["dof"] == 14, (ka, kb, rep["dof"]))
    rep = s.drag({cb["p"][2]: (2.0, 2.5)})
    (ta, ka), (tb, kb) = s.end_bend(a_, 1), s.end_bend(b_, 0)
    check("... still G2 after dragging a CV next to the joint", rep["ok"] and abs(ka + kb) < 1e-9
          and abs(ta[0] * tb[1] - ta[1] * tb[0]) < 1e-10, (ka, kb))

    # rigid and scalable
    s = Sketch()
    cv = s.spline([(0, 0), (1, 2), (3, 2.5), (4, 0.5), (6, 1)], order=4)
    c = s.curves[cv]
    P0 = pos(s, *c["p"])
    shape = lambda P: np.linalg.norm(P[:, None] - P[None], axis=2)
    s.set_mode(cv, "rigid")
    rep = s.solve()
    check("a rigid curve: 3 freedoms, not 10", rep["dof"] == 3 and rep["ok"], rep["dof"])
    rep = s.drag({c["p"][4]: (5.0, 4.0)})
    P1 = pos(s, *c["p"])
    check("... dragged by its last CV: it moves and turns as one piece", close(shape(P1), shape(P0), 1e-9)
          and float(np.abs(P1 - P0).max()) > 0.5, float(np.abs(shape(P1) - shape(P0)).max()))
    s.set_mode(cv, "scalable")
    rep = s.solve()
    check("a scalable curve: 4 freedoms", rep["dof"] == 4, rep["dof"])
    f0 = s.add("fix", c["p"][0])
    rep = s.drag({c["p"][4]: tuple(2.0 * (P1[4] - P1[0]) + P1[0])})
    P2 = pos(s, *c["p"])
    check("... its first CV fixed, the last dragged twice as far out: every distance doubles",
          close(shape(P2), 2.0 * shape(P1), 1e-8) and close(P2[0], P1[0]), float(np.abs(shape(P2) - 2 * shape(P1)).max()))
    s.set_mode(cv, "free")
    check("free again: 10 freedoms less the fixed CV's 2", s.solve()["dof"] == 8 and "ref" not in s.curves[cv])
    s.set_mode(cv, "rigid")
    s.add("distance", c["p"][0], c["p"][4], value=1.0)
    rep = s.solve()
    check("a dimension across a rigid curve that asks for another size: a conflict, the dimension named",
          not rep["ok"] and rep["suggest"] == s.relations[-1]["id"], rep["problems"])

    # an arc's length drives
    s = Sketch()
    O, S_, E = s.point(0, 0), s.point(1, 0), s.point(0, 1)
    arc = s.arc(O, S_, E)
    s.add("fix", O)
    s.add("fix", S_)
    s.add("radius", arc, value=1.0)
    ln = s.add("length", arc, value=2.0)
    rep = s.solve()
    check("an arc's length as a dimension: radius 1, length 2 -> a sweep of 2 radians", rep["ok"] and rep["dof"] == 0
          and abs(s.sweep(arc) - 2.0) < 1e-10 and abs(s.measure(ln) - 2.0) < 1e-10, (s.sweep(arc), rep["dof"]))
    s.set_value(ln, 4.0)
    rep = s.solve()
    check("... 4: past half a turn (a sweep of 4 radians), not flipped", rep["ok"] and abs(s.sweep(arc) - 4.0) < 1e-9, s.sweep(arc))


def on_free_form():
    """A point on a free-form curve, a curve's length and its radius at a point."""
    # the basis: partition of unity, derivatives against differences, a rational arc stays a circle
    worst = 0.0
    for n, order, cyc, endp, bez, w in ((6, 4, False, True, False, None), (7, 4, False, True, True, None),
                                        (5, 3, True, False, False, None), (8, 4, True, False, False, None),
                                        (6, 4, False, False, False, None), (5, 3, False, True, True, [1, .7, 1, .7, 1]),
                                        (4, 6, False, True, False, None)):
        b = ss.Basis(n, order, cyc, endp, bez, w)
        for t in np.linspace(b.t0 + 1e-3, b.t1 - 1e-3, 23):
            if float(np.abs(b.U - t).min()) < 1e-3:
                continue                                # (not across a knot: derivatives may jump there)
            R0, R1, R2 = b.rows(t, 2)
            h = 1e-5
            Rp, Rm = b.rows(t + h, 1), b.rows(t - h, 1)
            worst = max(worst, abs(R0.sum() - 1.0), float(np.abs((Rp[0] - Rm[0]) / (2 * h) - R1).max()) / (1 + abs(R1).max()),
                        float(np.abs((Rp[1] - Rm[1]) / (2 * h) - R2).max()) / (1 + abs(R2).max()))
    check("the curve basis: sums to 1, derivatives match differences (open, Bezier, closed, rational, degree 5)", worst < 1e-6, worst)
    w45 = math.sqrt(0.5)
    b = ss.Basis(3, 3, False, True, True, [1, w45, 1])
    A = np.array([(1, 0), (1, 1), (0, 1)], float)
    rad = [float(np.linalg.norm(b.rows(t)[0] @ A)) for t in np.linspace(0, 1, 9)]
    g, D = b.gauss()
    k = [abs(float(np.cross(*[r @ A for r in b.rows(t, 2)[1:]])) / np.linalg.norm(b.rows(t, 2)[1] @ A) ** 3) for t in (0.0, 0.3, 1.0)]
    check("a rational quarter arc through the basis: on the unit circle, length pi/2, curvature 1",
          close(rad, 1.0, 1e-12) and abs(float(g @ np.linalg.norm(D @ A, axis=1)) - PI / 2) < 1e-9 and close(k, 1.0, 1e-9),
          (max(abs(np.array(rad) - 1)), float(g @ np.linalg.norm(D @ A, axis=1)) - PI / 2, k))

    # the rows against differences
    worst = {}
    for trial in range(12):
        for d in (2, 3):
            if d == 2:
                pl, P = Plane(), np.array([(0, 0), (1, 1.5), (2.5, -0.5), (4, 1), (5, 0.2)], float) + 0.2 * rng.normal(size=(5, 2))
                q = np.array([2.2, 1.4]) + 0.3 * rng.normal(size=2)
            else:
                fr, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                pl = Plane(fr[:, 0], fr[:, 1])
                uv = np.array([(0, 0), (1, 1.5), (2.5, -0.5), (4, 1), (5, 0.2)], float) + 0.2 * rng.normal(size=(5, 2))
                P = np.outer(uv[:, 0], fr[:, 0]) + np.outer(uv[:, 1], fr[:, 1])
                q = 2.2 * fr[:, 0] + 1.4 * fr[:, 1]
            z = np.concatenate([P.ravel(), q])
            cv = np.arange(5 * d).reshape(5, d)
            ip = np.arange(5 * d, 6 * d)
            b = ss.Basis(5, 4)
            g, D = b.gauss()
            _, r1, r2 = b.rows(1.3, 2)
            rows = {"on curve": ss.row_on_spline(pl, ip, cv, b), "length": ss.row_spline_len(cv, g, D, 5.0),
                    "radius": ss.row_spline_radius(pl, cv, r1, r2, 1.0, 0.8)}
            for name, row in rows.items():
                scale = max(1.0, float(np.abs(row[1](z)[1]).max()))
                key = ("3D " if d == 3 else "") + name
                worst[key] = max(worst.get(key, 0.0), fd_error(row, z) / scale)
    bad = {k_: v for k_, v in worst.items() if v > 1e-6}
    check("on a curve, a curve's length, its radius at a point: gradients match differences (2D and 3D)", not bad,
          f"worst {max(worst.values()):.1e} {bad}")

    def curve():
        s = Sketch()
        c = s.spline([(0, 0), (1, 2), (3, 2.5), (5, 1), (6, -1)], order=4)
        return s, c
    s, c = curve()
    p = s.point(2.0, 0.5)
    r_on = s.add("on", p, c)
    rep = s.solve()
    u = s.nearest_u(c, s.pos(p))
    check("a point put on a free-form curve: it lands on it, 11 freedoms (10 CV coordinates + 1 along the curve)",
          rep["ok"] and float(np.linalg.norm(s.curve_at(c, u) - s.pos(p))) < 1e-10 and rep["dof"] == 11, (rep["dof"], s.pos(p)))
    for q_ in s.curves[c]["p"]:
        s.add("fix", q_)
    Q0 = pos(s, *s.curves[c]["p"])
    rep = s.drag({p: (4.5, 3.0)})
    u = s.nearest_u(c, s.pos(p))
    check("... the curve fixed and the point dragged: it slides along the curve (1 freedom)",
          rep["dof"] == 1 and float(np.linalg.norm(s.curve_at(c, u) - s.pos(p))) < 1e-10 and s.pos(p)[0] > 3.5
          and close(pos(s, *s.curves[c]["p"]), Q0), (rep["dof"], s.pos(p)))
    rep = s.drag({p: (9.0, -6.0)})
    e_, t_ = s.curve_at(c, s.basis(c).t1, 1)
    w_ = s.pos(p) - e_
    check("... dragged past the end: it stays on the curve's straight run-on",
          abs(float(t_[0] * w_[1] - t_[1] * w_[0])) / np.linalg.norm(t_) < 1e-9 and float(w_ @ t_) > 0.0, s.pos(p))
    try:
        s.add("on", s.curves[c]["p"][2], c)
        own = ""
    except ss.SketchError as exc:
        own = str(exc)
    check("a curve's own CV can't be put on it", "own" in own, own)
    s2 = Sketch.from_dict(json.loads(json.dumps(s.to_dict())))
    check("the record round-trips with the point on the curve", s2.check()["dof"] == 1 and s2.relation(r_on)["on"] == [p, c])

    # its length drives
    s, c = curve()
    L0 = s.spline_length(c)
    num = float(np.linalg.norm(np.diff(np.array([s.curve_at(c, t) for t in np.linspace(0, 2, 4001)]), axis=0), axis=1).sum())
    d = s.add("length", c, value=L0)
    check("a free-form curve's length: the quadrature matches a fine polyline, and holds as a dimension (9 freedoms)",
          abs(L0 - num) < 1e-6 * L0 and s.solve()["dof"] == 9 and abs(s.measure(d) - L0) < 1e-12, (L0, num))
    s.set_value(d, 1.25 * L0)
    rep = s.solve()
    check("... driven to 1.25 times: the curve is that long", rep["ok"] and abs(s.spline_length(c) - 1.25 * L0) < 1e-9, s.spline_length(c))
    s, c = curve()
    s.set_mode(c, "scalable")
    s.add("fix", s.curves[c]["p"][0])
    d = s.add("length", c, value=2.0 * L0)
    rep = s.solve()
    Q = pos(s, *s.curves[c]["p"])
    ang = math.atan2(*(Q[-1] - Q[0])[::-1]) - math.atan2(-1, 6)
    check("a Scalable curve with its start fixed and its length doubled: the same shape twice the size (1 freedom: the turn)",
          rep["ok"] and rep["dof"] == 1 and abs(np.linalg.norm(Q[-1] - Q[0]) - 2 * math.hypot(6, 1)) < 1e-8, (rep["dof"], Q))
    s, c = curve()
    s.set_mode(c, "rigid")
    d = s.add("length", c, value=L0)
    rep = s.solve()
    check("a Rigid curve's length is its own: the dimension is redundant, and another value conflicts",
          d in rep["redundant"] and rep["ok"], rep["problems"])
    s.set_value(d, 1.3 * L0)
    rep = s.solve()
    check("...", not rep["ok"] and (d in rep["conflicting"] or d in rep["unsolved"]), rep["problems"])

    # its radius at a point drives
    s, c = curve()
    u = 0.8
    k0 = s.curvature(c, u)
    C_, D1, D2 = s.curve_at(c, u, 2)
    h = 1e-4
    a_, b_, c_ = s.curve_at(c, u - h), s.curve_at(c, u), s.curve_at(c, u + h)
    tri = 2.0 * float(np.cross(b_ - a_, c_ - b_)) / (np.linalg.norm(b_ - a_) * np.linalg.norm(c_ - b_) * np.linalg.norm(c_ - a_))
    d = s.add("radius", c, value=1.0 / abs(k0), u=u)
    check("a free-form curve's radius at a parameter: matches the circle through three near points, and holds as a dimension",
          abs(tri - k0) < 1e-5 * abs(k0) and s.solve()["dof"] == 9 and abs(s.measure(d) - 1.0 / abs(k0)) < 1e-9, (k0, tri))
    s.set_value(d, 5.0)
    rep = s.solve()
    check("... driven to 5: the curve bends with radius 5 there, the same way",
          rep["ok"] and abs(abs(s.curvature(c, u)) - 0.2) < 1e-9 and s.curvature(c, u) * k0 > 0, s.curvature(c, u))
    ln = Sketch()
    c2 = ln.spline([(0, 0), (1, 0), (2, 0), (3, 0)], order=4)
    try:
        ln.add("radius", c2, value=2.0, u=0.5)
        flat = ""
    except ss.SketchError as exc:
        flat = str(exc)
    check("a straight stretch has no radius to hold", "straight" in flat, flat)
    cy = Sketch()
    c3 = cy.spline([(2, 0), (2, 2), (0, 2), (-2, 2), (-2, 0), (-2, -2), (0, -2), (2, -2)], order=4, cyclic=True, endpoint=False)
    p3 = cy.point(3.0, 0.5)
    cy.add("on", p3, c3)
    rep = cy.solve()
    u3 = cy.nearest_u(c3, cy.pos(p3))
    check("a point on a closed curve, and the closed curve's length",
          rep["ok"] and float(np.linalg.norm(cy.curve_at(c3, u3) - cy.pos(p3))) < 1e-10 and 11.0 < cy.spline_length(c3) < 16.0,
          (cy.pos(p3), cy.spline_length(c3)))


on_free_form()
free_form()


def mid_tangent():
    """Tangent and Curvature in a free-form curve's middle."""
    cross = lambda a, b: float(a[0] * b[1] - a[1] * b[0])
    unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
    b = ss.Basis(5, 4)
    R = b.rows(1.3, 3)
    h = 1e-4
    num3 = (b.rows(1.3 + h, 2)[2] - b.rows(1.3 - h, 2)[2]) / (2 * h)
    br = ss.Basis(5, 3, False, True, True, [1, .7, 1, .7, 1])
    num3r = (br.rows(0.4 + h, 2)[2] - br.rows(0.4 - h, 2)[2]) / (2 * h)
    check("the curve basis: third derivatives match differences (also rational)",
          float(np.abs(R[3] - num3).max()) < 1e-6 and float(np.abs(br.rows(0.4, 3)[3] - num3r).max()) < 1e-5,
          (float(np.abs(R[3] - num3).max()), float(np.abs(br.rows(0.4, 3)[3] - num3r).max())))

    # the rows against differences
    worst = {}
    for trial in range(12):
        for d in (2, 3):
            uv = np.array([(0, 0), (1, 1.5), (2.5, -0.5), (4, 1), (5, 0.2)], float) + 0.15 * rng.normal(size=(5, 2))
            uv2 = np.array([(2.0, -2), (2.4, -1), (2.2, 0.5), (3, 1.5), (2.5, 3)], float) + 0.15 * rng.normal(size=(5, 2))
            C, T = (r @ uv for r in b.rows(1.3, 1))
            t, n = T / np.linalg.norm(T), np.array([-T[1], T[0]]) / np.linalg.norm(T)
            turn = lambda v, a: np.array([v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)])
            q = C + 0.05 * n + 0.1 * rng.normal() * t
            la = C - 2.0 * t + 0.3 * n
            lb = la + turn(4.0 * t, 0.1 * rng.normal())
            c0 = C + (2.5 + 0.2 * rng.normal()) * n + 0.2 * rng.normal() * t
            e1, e2 = q + turn(t, 0.2), q + turn(t, 0.2) + turn(t, 0.5)
            if d == 2:
                pl, lift = Plane(), lambda X: np.asarray(X, float)
            else:
                fr, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                pl = Plane(fr[:, 0], fr[:, 1])
                lift = lambda X: np.outer(np.atleast_2d(X)[:, 0], fr[:, 0]) + np.outer(np.atleast_2d(X)[:, 1], fr[:, 1])
            z = np.concatenate([lift(uv).ravel(), lift(uv2).ravel()] + [lift(x).ravel() for x in (q, la, lb, c0, e1, e2)] + [[2.0]])
            cv, cv2 = np.arange(5 * d).reshape(5, d), np.arange(5 * d, 10 * d).reshape(5, d)
            iq, ia, ib, ic, i1, i2 = (np.arange(10 * d + k * d, 10 * d + (k + 1) * d) for k in range(6))
            ir = 16 * d
            S1, S2 = ss.dir_spline(iq, cv, b), ss.dir_spline(iq, cv2, b)
            rows = {"line along a curve at a point": ss.row_sin_dirs(pl, ss.dir_line(ia, ib), S1),
                    "circle along a curve at a point": ss.row_sin_dirs(pl, ss.dir_round(pl, iq, ic), S1),
                    "two curves at a point": ss.row_sin_dirs(pl, S1, S2),
                    "end bend = curve's bend there": ss.row_kappa(ss.kap_end(pl, iq, i1, i2, 0.6), ss.kap_spline(pl, iq, cv, b), -1.0),
                    "a curve's centre of curvature": ss.row_osculate(pl, iq, ic, cv, b),
                    "line touching a curve": ss.row_tan_line_spline(pl, ia, ib, cv, b, [1.3]),
                    "circle touching a curve": ss.row_tan_round_spline(ic, ir, cv, b, [1.3], pl.ex)}
            for name, row in rows.items():
                scale = max(1.0, float(np.abs(row[1](z)[1]).max()))
                key = ("3D " if d == 3 else "") + name
                worst[key] = max(worst.get(key, 0.0), fd_error(row, z) / scale)
    bad = {k_: v for k_, v in worst.items() if v > 2e-6}
    check("tangent and curvature in a curve's middle: gradients match differences (2D and 3D)", not bad,
          f"worst {max(worst.values()):.1e} {bad}")

    def curve(fixed=False):
        s = Sketch()
        c = s.spline([(0, 0), (1, 2), (3, 2.5), (5, 1), (6, -1)], order=4)
        if fixed:
            for q_ in s.curves[c]["p"]:
                s.add("fix", q_)
        return s, c

    def touch(s, c, ln):
        """(the line's distance from the curve where the curve runs along it, the sine between them there)."""
        A, B = s._seg(ln)
        u = s._mid_u(c, ln, s.relation(rt)["u"])
        C, T = s.curve_at(c, u, 1)
        d = unit(B - A)
        return abs(cross(d, C - A)), abs(cross(d, unit(T))), u

    # a line touching the curve in its middle
    s, c = curve()
    ln = s.line((1.0, 4.0), (5.0, 4.3))
    rt = s.add("tangent", ln, c)
    rel = s.relation(rt)
    rep = s.solve()
    off, sin, u0 = touch(s, c, ln)
    check("a line Tangent to a free-form curve it does not end on: it touches the curve in its middle (13 freedoms: 10 + 4 - 1)",
          rep["ok"] and rep["dof"] == 13 and rel["on"] == [c, ln] and rel.get("mid") and off < 1e-10 and sin < 1e-9
          and 0.0 < rel["u"] < 2.0, (rep["dof"], off, sin, rel))
    s, c = curve(True)
    ln = s.line((1.0, 4.0), (5.0, 4.3))
    rt = s.add("tangent", c, ln)
    s.solve()
    u0 = s.relation(rt)["u"]
    rep = s.drag({s.end(ln, 1): (6.0, 1.5)})
    off, sin, u1 = touch(s, c, ln)
    check("... the curve fixed and the line's end dragged down: the line rolls along the curve, touching further on",
          rep["solved"] and rep["dof"] == 3 and off < 1e-10 and sin < 1e-9 and s.relation(rt)["u"] > u0 + 0.1
          and abs(s.relation(rt)["u"] - u1) < 1e-9, (rep["dof"], off, sin, u0, s.relation(rt)["u"]))
    rep = s.drag({s.end(ln, 0): (7.5, 3.0), s.end(ln, 1): (7.6, -3.0)})
    off, sin, u2 = touch(s, c, ln)
    check("... dragged to stand upright past the curve's end: it stops while it still touches (never past the end)",
          rep["reached"] < 1.0 and off < 1e-9 and sin < 1e-8 and s.relation(rt)["u"] <= 2.0, (rep["reached"], off, sin, s.relation(rt)["u"]))
    s, c = curve()
    up = s.line((8.0, -1.0), (8.0, 3.0))
    try:
        s.add("tangent", up, c)
        why = ""
    except ss.SketchError as exc:
        why = str(exc)
    check("a line the curve runs along nowhere is refused, with the reason", "nowhere" in why, why)
    wv = Sketch()
    cw = wv.spline([(0, 0), (1, 3), (2, -3), (3, 3), (4, -3), (5, 0)], order=4)
    for q_ in wv.curves[cw]["p"]:
        wv.add("fix", q_)
    lw = wv.line((0.0, 2.0), (5.0, 2.0))
    wv.add("horizontal", lw)
    ra = wv.add("tangent", lw, cw)
    ua = wv.relation(ra)["u"]
    wv.remove(ra)
    valley = min(np.linspace(0.8, 2.2, 141), key=lambda t: wv.curve_at(cw, t)[1])
    rb = wv.add("tangent", lw, cw, u=float(valley))
    rep = wv.solve()
    ub = wv.relation(rb)["u"]
    ya, yb = wv.curve_at(cw, ua)[1], wv.curve_at(cw, ub)[1]
    check("of several places the curve runs along the line: the one nearest touching, or the one near a given parameter",
          rep["ok"] and ya > 0.5 and yb < -0.2 and abs(wv.pos(wv.end(lw, 0))[1] - yb) < 1e-10 and abs(ub - valley) < 0.02,
          (ua, ub, ya, yb, wv.pos(wv.end(lw, 0))))

    # ... at a point they share
    s, c = curve()
    ln = s.line((2.0, 3.0), (4.0, 4.5))
    p = s.end(ln, 0)
    s.add("on", p, c)
    rt = s.add("tangent", ln, c)
    rep = s.solve()
    u = s.nearest_u(c, s.pos(p))
    C, T = s.curve_at(c, u, 1)
    A, B = s._seg(ln)
    check("a line that ends on the curve's middle, Tangent: it leaves the curve along it (12 freedoms, nothing repeated)",
          rep["ok"] and rep["dof"] == 12 and not rep["redundant"] and float(np.linalg.norm(C - s.pos(p))) < 1e-10
          and abs(cross(unit(B - A), unit(T))) < 1e-9, (rep["dof"], rep["problems"], cross(unit(B - A), unit(T))))
    rep = s.drag({p: (4.6, 0.5)})
    u = s.nearest_u(c, s.pos(p))
    C, T = s.curve_at(c, u, 1)
    A, B = s._seg(ln)
    check("... its end dragged along: still on the curve and along it",
          rep["solved"] and float(np.linalg.norm(C - s.pos(p))) < 1e-9 and abs(cross(unit(B - A), unit(T))) < 1e-8, s.pos(p))

    # a circle touching the curve
    s, c = curve(True)
    ci = s.circle((3.0, 4.5), 1.0)
    rt = s.add("tangent", ci, c)
    rep = s.solve()
    near = lambda: float(np.linalg.norm(s.curve_at(c, s.nearest_u(c, s.pos(s.curves[ci]["c"]))) - s.pos(s.curves[ci]["c"])))
    check("a circle Tangent to the curve: the curve's nearest point is one radius from its centre (2 freedoms left)",
          rep["ok"] and rep["dof"] == 2 and abs(near() - s.radius(ci)) < 1e-10, (rep["dof"], near(), s.radius(ci)))
    rep = s.drag({s.curves[ci]["c"]: (4.5, 3.0)})
    check("... its centre dragged: it stays touching", rep["solved"] and abs(near() - s.radius(ci)) < 1e-10
          and float(np.linalg.norm(s.pos(s.curves[ci]["c"]) - (4.5, 3.0))) < 1e-9, (near(), s.radius(ci)))
    s.add("radius", ci, value=0.6)
    rep = s.solve()
    check("... and with a radius: still touching, 1 freedom", rep["ok"] and rep["dof"] == 1 and abs(near() - 0.6) < 1e-10, (rep["dof"], near()))
    big = s.circle((3.0, -4.0), 5.0)
    rb = s.add("tangent", big, c)
    rep = s.solve()
    Cb = s.pos(s.curves[big]["c"])
    far = max(float(np.linalg.norm(s.curve_at(c, t) - Cb)) for t in np.linspace(0, 2, 401))
    ub = s.relation(rb)["u"]
    check("a circle the curve lies inside of: it touches from outside (the curve's farthest point is one radius from the centre)",
          rep["ok"] and abs(float(np.linalg.norm(s.curve_at(c, ub) - Cb)) - s.radius(big)) < 1e-10 and far <= s.radius(big) + 1e-6,
          (far, s.radius(big), ub))

    # an arc that starts on the curve: tangent, then the curve's own circle there
    s, c = curve(True)
    ar = s.arc((3.2, 0.9), (2.2, 2.3), (4.6, 1.5))
    try:
        up_ = s.arc((3.5, 4.0), (4.8, 3.0), (2.5, 2.6))
        s.add("on", s.curves[up_]["e"], c)
        s.add("curvature", up_, c)
        why = ""
    except ss.SketchError as exc:
        why = str(exc)
    s.drop(curves=[up_])
    check("an arc that bends the other way than the curve can't be its circle of curvature", "other way" in why, why)
    p = s.curves[ar]["s"]
    s.add("on", p, c)
    rt = s.add("tangent", ar, c)
    rep = s.solve()
    u = s.nearest_u(c, s.pos(p))
    C, T = s.curve_at(c, u, 1)
    w = s.pos(s.curves[ar]["c"]) - s.pos(p)
    check("an arc starting on the curve's middle, Tangent: its radius there is square to the curve",
          rep["ok"] and s.relation(rt).get("mid") and abs(float(unit(w) @ unit(T))) < 1e-9
          and float(np.linalg.norm(C - s.pos(p))) < 1e-10, (rep["dof"], float(unit(w) @ unit(T))))
    s.remove(rt)
    rk = s.add("curvature", ar, c)
    rep = s.solve()
    u = s.nearest_u(c, s.pos(p))
    C, T = s.curve_at(c, u, 1)
    w = s.pos(s.curves[ar]["c"]) - s.pos(p)
    k = s.curvature(c, u)
    check("... Curvature: the arc is the curve's circle of curvature there (same radius, centre on the side it bends to)",
          rep["ok"] and abs(float(unit(w) @ unit(T))) < 1e-9 and abs(1.0 / s.radius(ar) - abs(k)) < 1e-9 and cross(T, w) * k > 0.0,
          (rep["problems"], s.radius(ar), 1.0 / abs(k)))
    try:
        s2, c2 = curve()
        s2.add("curvature", s2.line((1.0, 4.0), (5.0, 4.3)), c2)
        why = ""
    except ss.SketchError as exc:
        why = str(exc)
    check("Curvature between a line and a curve with no inflection is refused, with the reason", "inflection" in why, why)

    # another free-form curve's end on the curve's middle
    s, c = curve(True)
    c2 = s.spline([(2.4, 3.0), (2.0, 4.0), (3.0, 5.0), (4.5, 5.0)], order=4)
    e = s.end(c2, 0)
    s.add("on", e, c)
    rt = s.add("tangent", c, c2)
    rel = s.relation(rt)
    rep = s.solve()
    u = s.nearest_u(c, s.pos(e))
    C, T = s.curve_at(c, u, 1)
    t2, k2 = s.end_bend(c2, 0)
    check("a free-form curve's end on another's middle, Tangent (picked in either order): it leaves along the other curve",
          rep["ok"] and rel["on"] == [c2, c] and rel["end"] == [0] and abs(cross(t2, unit(T))) < 1e-9
          and float(np.linalg.norm(C - s.pos(e))) < 1e-10 and rep["dof"] == 6, (rep["dof"], rel, cross(t2, unit(T))))
    sense = rel["sense"]
    s.remove(rt)
    rk = s.add("curvature", c2, c)
    rep = s.solve()
    u = s.nearest_u(c, s.pos(e))
    C, T = s.curve_at(c, u, 1)
    t2, k2 = s.end_bend(c2, 0)
    check("... Curvature: it leaves with the other curve's bend there (G2 in a curve's middle)",
          rep["ok"] and rep["dof"] == 5 and abs(cross(t2, unit(T))) < 1e-9 and abs(k2 - sense * s.curvature(c, u)) < 1e-8
          and abs(k2) > 1e-3 and float(t2 @ unit(T)) * sense > 0.0, (rep["dof"], k2, s.curvature(c, u), sense))
    rep = s.drag({e: (4.2, 1.2)})
    u = s.nearest_u(c, s.pos(e))
    C, T = s.curve_at(c, u, 1)
    t2, k2 = s.end_bend(c2, 0)
    check("... its end dragged along the other curve: on it, along it, with its bend, all the way",
          rep["solved"] and float(np.linalg.norm(C - s.pos(e))) < 1e-9 and abs(cross(t2, unit(T))) < 1e-8
          and abs(k2 - sense * s.curvature(c, u)) < 1e-7 and float(np.linalg.norm(s.pos(e) - (4.2, 1.2))) < 0.7,
          (s.pos(e), k2, s.curvature(c, u)))

    # two curves' middles
    s, c = curve(True)
    c2 = s.spline([(1.0, 4.0), (2.0, 3.0), (3.5, 3.2), (5.0, 4.5)], order=4)
    p = s.point(2.8, 2.7)
    o1, o2 = s.add("on", p, c), s.add("on", p, c2)
    rt = s.add("tangent", c, c2)
    rep = s.solve()
    T1 = s.curve_at(c, s.nearest_u(c, s.pos(p)), 1)[1]
    T2 = s.curve_at(c2, s.nearest_u(c2, s.pos(p)), 1)[1]
    why = ""
    check("two free-form curves' middles: Tangent at a point put on both",
          not s.relation(rt).get("slide") and rep["ok"] and abs(cross(unit(T1), unit(T2))) < 1e-9
          and float(np.linalg.norm(s.curve_at(c2, s.nearest_u(c2, s.pos(p))) - s.pos(p))) < 1e-10, (why, rep["problems"]))
    s2 = Sketch.from_dict(json.loads(json.dumps(s.to_dict())))
    check("the record round-trips with the relations in a curve's middle", s2.check()["ok"] and s2.relation(rt).get("mid") == 1)
    s.remove(o2)
    rep = s.solve()
    check("... the point taken off one curve: the Tangent has lost what it stood on and says so (a conflict to remove)",
          not rep["ok"] and rt in rep["conflicting"] and rep["suggest"] == rt, rep["problems"])

    # a touching line pulled away by hand
    s, c = curve(True)
    ln = s.line((1.0, 4.0), (5.0, 4.3))
    rt = s.add("tangent", ln, c)
    s.solve()
    s.points[s.end(ln, 0)], s.points[s.end(ln, 1)] = [8.0, -1.0], [8.0, 3.0]
    rep = s.check()
    check("a touching line stood upright by hand, where the curve runs along it nowhere: the relation is reported unsolved",
          not rep["solved"] and rt in rep["unsolved"], rep["problems"])


mid_tangent()


def mid_slide():
    """Relations in a curve's middle with no point on both: two free-form
    curves touching, a line along a curve's inflection, a circle as a
    curve's circle of curvature."""
    cross = lambda a, b: float(a[0] * b[1] - a[1] * b[0])
    unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
    b = ss.Basis(5, 4)
    worst, seen = {}, {}
    for trial in range(12):
        for d in (2, 3):
            uv = np.array([(0, 0), (1, 1.5), (2.5, -0.5), (4, 1), (5, 0.2)], float) + 0.1 * rng.normal(size=(5, 2))
            uv2 = np.array([(0.5, 3), (1.5, 1.2), (2.5, 3.5), (3.5, 1.4), (4.5, 3)], float) + 0.1 * rng.normal(size=(5, 2))
            if d == 2:
                pl, lift = Plane(), lambda X: np.asarray(X, float)
            else:
                fr, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                pl = Plane(fr[:, 0], fr[:, 1])
                lift = lambda X: np.outer(np.atleast_2d(X)[:, 0], fr[:, 0]) + np.outer(np.atleast_2d(X)[:, 1], fr[:, 1])
            ts = b.samples()[0]
            T, B = b.slopes() @ uv, b.bends() @ uv
            ks = np.array([cross(x, y) for x, y in zip(T, B)]) / np.linalg.norm(T, axis=1) ** 3
            infl = [float(ts[k]) for k in range(len(ts) - 1) if ks[k] * ks[k + 1] < 0.0]
            kk = int(np.argmin(np.abs(np.abs(ks) - 0.5 * np.abs(ks).max())))
            r0, side = 1.0 / abs(ks[kk]), 1.0 if ks[kk] > 0.0 else -1.0
            tn = T[kk] / np.linalg.norm(T[kk])
            c0 = b.rows(ts[kk])[0] @ uv + side * r0 * np.array([-tn[1], tn[0]]) + 0.05 * rng.normal(size=2)
            la, lb = np.array([0.0, 1.0]) + 0.1 * rng.normal(size=2), np.array([5.0, 0.2]) + 0.1 * rng.normal(size=2)
            z = np.concatenate([lift(uv).ravel(), lift(uv2).ravel()] + [lift(x).ravel() for x in (la, lb, c0)] + [[r0 * 1.03]])
            cv, cv2 = np.arange(5 * d).reshape(5, d), np.arange(5 * d, 10 * d).reshape(5, d)
            ia, ib, ic = (np.arange(10 * d + k * d, 10 * d + (k + 1) * d) for k in range(3))
            rows = {}
            (s0, t0), okp = ss._touch_pair(pl, b, z[cv], b, z[cv2], 1.0, 1.0)
            if okp:
                rows["two curves touching"] = ss.row_tan_splines(pl, cv, b, cv2, b, [s0, t0])
            if infl:
                rows["line at an inflection: on it"], rows["line at an inflection: along it"] = \
                    ss.rows_curv_line_spline(pl, ia, ib, cv, b, [infl[0]])
            two = ss.rows_curv_round_spline(pl, ic, 13 * d, cv, b, [float(ts[kk])], side)
            if two[0][1].locate(z)[1]:
                rows["circle of curvature: across"], rows["circle of curvature: along"] = two
            for name, row in rows.items():
                scale = max(1.0, float(np.abs(row[1](z)[1]).max()))
                key = ("3D " if d == 3 else "") + name
                worst[key] = max(worst.get(key, 0.0), fd_error(row, z) / scale)
                seen[key] = seen.get(key, 0) + 1
    bad = {k_: v for k_, v in worst.items() if v > 2e-6}
    check("touching places that slide along a curve: gradients match differences (2D and 3D, all 5 rows)", not bad and len(worst) == 10
          and min(seen.values()) >= 6, f"worst {max(worst.values()):.1e} {bad} {seen}")

    def gap(s, rel):
        (A, Ta), (B, Tb) = s.curve_at(rel["on"][0], rel["u"], 1), s.curve_at(rel["on"][1], rel["v"], 1)
        return float(np.linalg.norm(A - B)), abs(cross(unit(Ta), unit(Tb)))

    # two curves, nothing on both
    s = Sketch()
    a = s.spline([(0, 0), (1, 2), (3, 2.5), (5, 1), (6, -1)], order=4)
    for q_ in s.curves[a]["p"]:
        s.add("fix", q_)
    c2 = s.spline([(1, 5), (2, 3.2), (3.5, 3.0), (5, 4), (6, 6)], order=4)
    before = pos(s, *s.curves[c2]["p"]).copy()
    rt = s.add("tangent", c2, a)
    rel = s.relation(rt)
    rep = s.solve()
    g, sn = gap(s, rel)
    check("two free-form curves with no point on both, Tangent: they touch where they ran side by side (9 freedoms: 10 - 1), "
          "in the middle of both", rep["ok"] and rep["dof"] == 9 and rel.get("slide") and g < 1e-10 and sn < 1e-9
          and 0.0 < rel["u"] < 2.0 and 0.0 < rel["v"] < 2.0 and float(np.abs(pos(s, *s.curves[c2]["p"]) - before).max()) < 1.5,
          (rep["dof"], g, sn, rel))
    u0 = rel["u"]
    rep = s.drag({s.curves[c2]["p"][0]: (0.0, 3.0)})
    g, sn = gap(s, rel)
    check("... a CV dragged: still touching, the place moved along both",
          rep["solved"] and g < 1e-10 and sn < 1e-9 and abs(rel["u"] - u0) > 0.01, (g, sn, u0, rel["u"]))
    s2 = Sketch.from_dict(json.loads(json.dumps(s.to_dict())))
    r2 = s2.relation(rt)
    check("... the record round-trips with the two parameters", s2.check()["ok"] and r2.get("slide") == 1
          and abs(r2["u"] - rel["u"]) < 1e-12 and abs(r2["v"] - rel["v"]) < 1e-12, r2)
    s = Sketch()
    a = s.spline([(0, 0), (1, 2), (3, 2.5), (5, 1), (6, -1)], order=4)
    c2 = s.spline([(1, 5), (2, 3.2), (3.5, 3.0), (5, 4), (6, 6)], order=4)
    rt = s.add("tangent", a, c2)
    rep = s.solve()
    g, sn = gap(s, s.relation(rt))
    check("... both curves free: 19 freedoms (20 - 1)", rep["ok"] and rep["dof"] == 19 and g < 1e-10 and sn < 1e-9, (rep["dof"], g, sn))
    s = Sketch()
    a = s.spline([(0, 0), (1, 0.2), (2, 0.1), (3, 0.3), (4, 0)], order=4)
    c2 = s.spline([(6, 0), (6.2, 1), (6.1, 2), (6.3, 3), (6, 4)], order=4)
    try:
        s.add("tangent", a, c2)
        why = ""
    except ss.SketchError as exc:
        why = str(exc)
    check("two curves that run side by side nowhere are refused, with the reason", "side by side nowhere" in why, why)
    s = Sketch()
    a = s.spline([(0, 0), (1, 2), (3, 2.5), (5, 1), (6, -1)], order=4)
    c2 = s.spline([(1, 5), (2, 3.2), (3.5, 3.0), (5, 4), (6, 6)], order=4)
    try:
        s.add("curvature", a, c2)
        why = ""
    except ss.SketchError as exc:
        why = str(exc)
    check("Curvature between two curves that bend against each other everywhere is refused, with the reason",
          "bent alike nowhere" in why, why)

    # two curves that kiss in their middles: the place's two parameters are unknowns of the system
    A0 = np.array([(0, 0), (1, 2), (3, 2.5), (5, 1), (6, -1)], float)
    B0 = np.array([(0.3, 1.2), (1.4, 3.4), (3.0, 3.1), (4.6, 2.4), (5.6, 0.2)], float)
    worst, seen = {}, 0
    for trial in range(12):
        for d in (2, 3):
            uv, uv2 = A0 + 0.1 * rng.normal(size=(5, 2)), B0 + 0.1 * rng.normal(size=(5, 2))
            sk = Sketch()
            got = sk._kiss_u(sk.spline([tuple(x) for x in uv], order=4), sk.spline([tuple(x) for x in uv2], order=4))
            if got is None or not (0.1 < got[0] < 1.9 and 0.1 < got[1] < 1.9):
                continue
            seen += 1
            if d == 2:
                pl, lift = Plane(), lambda X: np.asarray(X, float)
            else:
                fr, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                pl = Plane(fr[:, 0], fr[:, 1])
                lift = lambda X: np.outer(np.atleast_2d(X)[:, 0], fr[:, 0]) + np.outer(np.atleast_2d(X)[:, 1], fr[:, 1])
            z = np.concatenate([lift(uv).ravel(), lift(uv2).ravel(), [got[0] + 0.05, got[1] - 0.04]])
            cv, cv2 = np.arange(5 * d).reshape(5, d), np.arange(5 * d, 10 * d).reshape(5, d)
            for name, row in zip(("x", "y", "along", "bend"), ss.rows_kiss(pl, cv, b, cv2, b, 10 * d, 10 * d + 1, float(got[2]))):
                scale = max(1.0, float(np.abs(row[1](z)[1]).max()))
                key = ("3D " if d == 3 else "") + name
                worst[key] = max(worst.get(key, 0.0), fd_error(row, z) / scale)
    bad = {k_: v for k_, v in worst.items() if v > 2e-6}
    check("two kissing curves' rows: gradients match differences (2D and 3D, the place's parameters among the unknowns)",
          not bad and len(worst) == 8 and seen >= 10, f"worst {max(worst.values()):.1e} {bad} {seen}")

    def kiss(s, rel):
        a_, c_ = rel["on"]
        (A, Ta), (B, Tb) = s.curve_at(a_, rel["u"], 1), s.curve_at(c_, rel["v"], 1)
        return (float(np.linalg.norm(A - B)), abs(cross(unit(Ta), unit(Tb))),
                abs(s.curvature(a_, rel["u"]) - rel["sense"] * s.curvature(c_, rel["v"])))
    s = Sketch()
    a = s.spline([tuple(x) for x in A0], order=4)
    for q_ in s.curves[a]["p"]:
        s.add("fix", q_)
    c2 = s.spline([tuple(x) for x in B0], order=4)
    rk = s.add("curvature", c2, a)
    rel = s.relation(rk)
    rep = s.solve()
    check("two free-form curves with no point on both, Curvature: they kiss -- one point, one direction, one curvature -- "
          "in the middle of both (8 freedoms: 10 - 2)", rep["ok"] and rep["dof"] == 8 and rel.get("slide") and max(kiss(s, rel)) < 1e-9
          and 0.0 < rel["u"] < 2.0 and 0.0 < rel["v"] < 2.0 and abs(s.curvature(a, rel["v"])) > 0.1, (rep["dof"], kiss(s, rel), rel))
    u0 = rel["u"]
    rep = s.drag({s.curves[c2]["p"][2]: (3.4, 3.6)})
    check("... a CV dragged: they still kiss, the place moved along both", rep["solved"] and max(kiss(s, rel)) < 1e-9
          and abs(rel["u"] - u0) > 0.01, (kiss(s, rel), u0, rel["u"]))
    s2 = Sketch.from_dict(json.loads(json.dumps(s.to_dict())))
    rep2 = s2.solve()
    check("... the record round-trips and solves to the same place", rep2["ok"] and abs(s2.relation(rk)["u"] - rel["u"]) < 1e-9
          and abs(s2.relation(rk)["v"] - rel["v"]) < 1e-9, (s2.relation(rk), rel))
    s = Sketch()
    a = s.spline([tuple(x) for x in A0], order=4)
    c2 = s.spline([tuple(x) for x in B0], order=4)
    p = s.point(2.8, 2.6)
    s.add("on", p, a)
    s.add("on", p, c2)
    rk = s.add("curvature", a, c2)
    rep = s.solve()
    ua, uc = s.nearest_u(a, s.pos(p)), s.nearest_u(c2, s.pos(p))
    check("two curves with a point on both, Curvature: one direction and one curvature at that point (18 freedoms: 20 + 2 - 4)",
          rep["ok"] and rep["dof"] == 18 and not s.relation(rk).get("slide")
          and abs(cross(unit(s.curve_at(a, ua, 1)[1]), unit(s.curve_at(c2, uc, 1)[1]))) < 1e-9
          and abs(s.curvature(a, ua) - s.curvature(c2, uc)) < 1e-9, (rep["dof"], s.curvature(a, ua), s.curvature(c2, uc)))

    # a line along a curve's inflection
    wave = [(0, 0), (1, 2), (3, 2.5), (4, 0.5), (5, -1.5), (7, -1), (8, 1)]
    s = Sketch()
    c = s.spline(wave, order=4)
    for q_ in s.curves[c]["p"]:
        s.add("fix", q_)
    ln = s.line((2.0, 3.0), (6.0, -1.0))
    rk = s.add("curvature", ln, c)
    rel = s.relation(rk)
    rep = s.solve()

    def flat(s, c, ln, rel):
        A, B = s._seg(ln)
        C, T = s.curve_at(c, rel["u"], 1)
        return abs(s.curvature(c, rel["u"])), abs(cross(unit(B - A), C - A)), abs(cross(unit(B - A), unit(T)))
    k, off, sn = flat(s, c, ln, rel)
    check("a line, Curvature with a free-form curve it does not end on: it lies along the curve at its inflection "
          "(2 freedoms: its two ends along itself)", rep["ok"] and rep["dof"] == 2 and rel["on"] == [c, ln] and rel.get("slide")
          and k < 1e-9 and off < 1e-10 and sn < 1e-9, (rep["dof"], k, off, sn, rel))
    s = Sketch()
    c = s.spline(wave, order=4)
    ln = s.line((2.0, 1.0), (6.0, 1.0))
    for q_ in s.curves[ln]["p"]:
        s.add("fix", q_)
    rk = s.add("curvature", c, ln)
    rel = s.relation(rk)
    rep = s.solve()
    k, off, sn = flat(s, c, ln, rel)
    check("... the line fixed instead: the curve brings its inflection onto the line, along it (12 freedoms: 14 - 2)",
          rep["ok"] and rep["dof"] == 12 and k < 1e-9 and off < 1e-10 and sn < 1e-9, (rep["dof"], k, off, sn))
    u0 = rel["u"]
    rep = s.drag({s.curves[c]["p"][3]: (4.5, 2.0)})
    k, off, sn = flat(s, c, ln, rel)
    check("... a CV dragged: the inflection stays on the line and along it, and has moved along the curve",
          rep["solved"] and k < 1e-9 and off < 1e-10 and sn < 1e-9 and abs(rel["u"] - u0) > 0.01, (k, off, sn, u0, rel["u"]))
    s = Sketch()
    c = s.spline(wave, order=4)
    ln = s.line((3.5, 1.5), (6.0, -2.0))
    p = s.end(ln, 0)
    s.add("on", p, c)
    rk = s.add("curvature", ln, c)
    rep = s.solve()
    u = s.nearest_u(c, s.pos(p))
    A, B = s._seg(ln)
    C, T = s.curve_at(c, u, 1)
    check("a line that ends on the curve's middle, Curvature: the curve has no curvature there and runs along the line "
          "(15 freedoms: 14 + 4 - 3)", rep["ok"] and rep["dof"] == 15 and not s.relation(rk).get("slide")
          and abs(s.curvature(c, u)) < 1e-9 and abs(cross(unit(B - A), unit(T))) < 1e-9
          and float(np.linalg.norm(C - s.pos(p))) < 1e-10, (rep["dof"], s.curvature(c, u), rep["problems"]))

    # a circle as the curve's circle of curvature somewhere along it
    s = Sketch()
    c = s.spline([(0, 0), (1, 2), (3, 2.5), (5, 1), (6, -1)], order=4)
    for q_ in s.curves[c]["p"]:
        s.add("fix", q_)
    ci = s.circle((3.0, 0.0), 2.0)
    rk = s.add("curvature", ci, c)
    rel = s.relation(rk)
    rep = s.solve()

    def osc():
        C, T = s.curve_at(c, rel["u"], 1)
        k = s.curvature(c, rel["u"])
        N = np.array([-T[1], T[0]]) / np.linalg.norm(T)
        return float(np.linalg.norm(C + N / k - s.pos(s.curves[ci]["c"]))), abs(1.0 / abs(k) - s.radius(ci))
    check("a circle, Curvature with a free-form curve: it is the curve's circle of curvature somewhere along it "
          "(1 freedom: which place)", rep["ok"] and rep["dof"] == 1 and rel.get("slide") and rel["side"] == -1
          and max(osc()) < 1e-9, (rep["dof"], osc(), rel))
    u0, r0 = rel["u"], s.radius(ci)
    rep = s.drag({s.curves[ci]["c"]: (4.0, -0.5)})
    check("... its centre dragged: it rolls along the curve, its radius following the curve's bend",
          rep["solved"] and max(osc()) < 1e-9 and abs(rel["u"] - u0) > 0.01 and abs(s.radius(ci) - r0) > 0.01,
          (osc(), u0, rel["u"], r0, s.radius(ci)))
    rr = s.add("radius", ci, value=2.5)
    rep = s.solve()
    check("... with a radius the curve is bent to somewhere: there, no freedom left",
          rep["ok"] and rep["dof"] == 0 and max(osc()) < 1e-9 and abs(s.radius(ci) - 2.5) < 1e-10, (rep["dof"], osc(), s.radius(ci)))
    s.set_value(rr, 1.5)
    rep = s.solve()
    check("... with a radius the curve is bent to nowhere: not solved, and said so", not rep["ok"] and rep["problems"], rep["problems"])
    s = Sketch()
    c = s.spline([(0, 0), (1, 2), (3, 2.5), (5, 1), (6, -1)], order=4)
    ci = s.circle((3.0, 0.0), 0.3)
    s.add("radius", ci, value=0.3)
    try:
        s.add("curvature", ci, c)
        why = ""
    except ss.SketchError as exc:
        why = str(exc)
    check("a circle smaller than the curve bends anywhere is refused, with the reason", "bent like the circle nowhere" in why, why)

mid_slide()


def held_points():
    """Held points (references to other objects' geometry) are given, not solved for."""
    dist = lambda p, q: float(np.linalg.norm(np.asarray(p, float) - np.asarray(q, float)))
    s = Sketch()
    a, b = s.point(1.0, 2.0), s.point(3.0, 2.5)
    s.hold(a)
    s.add("distance", a, b, value=3.0)
    r = s.solve()
    check("a held point is given to the solver: the other end of a distance moves, it does not, and it has no freedoms",
          r["ok"] and close(s.pos(a), (1.0, 2.0), 0.0) and abs(dist(s.pos(a), s.pos(b)) - 3.0) < 1e-10 and r["dof"] == 1
          and r["free"][a] == [False, False] and any(r["free"][b]), (r["dof"], r["free"]))
    r = s.drag({a: (5.0, 5.0)})
    check("... dragged: it stays", r["solved"] and close(s.pos(a), (1.0, 2.0), 0.0), s.pos(a))
    c = s.point(4.0, 6.0)
    s.hold(c)
    k = s.add("distance", a, c, value=5.0)
    r = s.solve()
    check("a dimension between two held points that already holds repeats what is given", r["redundant"] == [k] and r["ok"], r["problems"])
    s.remove(k)
    k = s.add("distance", a, c, value=4.0)
    r = s.solve()
    check("... one that does not clashes, and nothing moved", r["conflicting"] == [k] and not r["ok"]
          and close(s.pos(c), (4.0, 6.0), 0.0), r["problems"])
    s.remove(k)
    # a held curve of many CVs: a point on it is a 2-unknown piece, not one with every CV in it
    n = 201
    cv = [s.point(0.05 * i, math.sin(0.05 * i)) for i in range(n)]
    for q in cv:
        s.hold(q)
    sp = s.spline(cv, order=4)
    s.curves[sp]["cons"] = True
    e = s.point(2.0, 1.5)
    s.add("on", e, sp)
    S, m = s._build()
    r = s.solve()
    check("a point On a held curve of 201 CVs: the system has 4 unknowns (the two free points), solved in one small piece",
          S.n == 4 and r["ok"] and r["dof"] == 2 and abs(dist(s.pos(e), s.curve_at(sp, s.nearest_u(sp, s.pos(e))))) < 1e-9,
          (S.n, r["dof"]))


held_points()

def joint():
    """Several sketches in one system: a reference onto another sketch follows that sketch's unknowns."""
    dist = lambda p, q: float(np.linalg.norm(np.asarray(p, float) - np.asarray(q, float)))
    # A: a line whose end is Coincident with a reference onto B's point, its other end fixed, its length given.
    # B: a free point (with one relation: on its own Y axis). The reference is B's point dropped: u = 0.6 x + 1,
    # v = 0.8 y - 2 (another plane, turned and moved). Alone A can't hold: the reference is given. Together B moves.
    A, B = Sketch(), Sketch()
    b = B.point(0.0, 5.0)
    kb = B.add("on", b, "Y")
    drop = lambda q: (0.6 * q[0] + 1.0, 0.8 * q[1] - 2.0)
    ln = A.line((4.0, 0.0), (1.0, 2.0))
    a0, a1 = A.curves[ln]["p"]
    A.add("fix", a0)
    r_ = A.point(*drop(B.pos(b)))
    A.hold(r_)
    A.add("coincident", a1, r_)
    kd = A.add("distance", a0, a1, value=3.5)
    alone = A.solve()
    check("a line's end on a reference, its length another than the reference allows: alone the sketch can't hold it",
          not alone["ok"], alone["problems"])
    cb = ss.columns(B)
    col = cb["points"][cb["of"][b]]
    link = {"a": 0, "p": r_, "b": 1, "at": drop(B.pos(b)), "d": {col: (0.6, 0.0), col + 1: (0.0, 0.8)}}
    rep = ss.solve_joint([A, B], [link])
    check("... solved together with the sketch the reference is on: that sketch's point moves (along its Y axis, its own "
          "relation) until the length holds, and the reference is where the point is seen",
          rep["ok"] and rep["dof"] == 0 and abs(dist(A.pos(a0), A.pos(a1)) - 3.5) < 1e-10 and close(A.pos(a1), A.pos(r_), 1e-12)
          and close(A.pos(r_), drop(B.pos(b)), 1e-10) and abs(B.pos(b)[0]) < 1e-12 and close(A.pos(a0), (4.0, 0.0), 0.0)
          and all(r["ok"] for r in rep["reports"]), (rep["dof"], A.pos(a1), B.pos(b), rep["broken"],
                                                   [r["problems"] for r in rep["reports"]]))
    check("... each sketch's own report: its relations hold, the reference has no freedom of its own",
          rep["reports"][0]["free"][r_] == [False, False] and rep["reports"][1]["unsolved"] == [], rep["reports"][0]["free"])
    # what can't be: B's point fixed as well -> the length clashes, named in A (the newer relation), nothing torn
    B.add("fix", b)
    A.relation(kd)["value"] = 9.0
    before = (A.pos(a1), B.pos(b))
    link["at"] = drop(B.pos(b))
    rep = ss.solve_joint([A, B], [link])
    named = [r["conflicting"] + r["unsolved"] for r in rep["reports"]]
    check("... the other sketch's point fixed too and the length changed: it clashes, the length is named (the relation in "
          "the sketch that refers to the other), and nothing is torn", not rep["ok"] and named == [[kd], []]
          and close(B.pos(b), before[1], 1e-9)
          and close(A.pos(a1), before[0], 1e-9), (before, A.pos(a1), B.pos(b), rep["solved"]) + (rep["reports"][0]["problems"], rep["reports"][1]["problems"], rep["broken"]))
    # three sketches in a row, a reference with a curve between: C's CV moves B's point through a curve reference
    A, B = Sketch(), Sketch()
    sp = B.spline([(0, 0), (1, 2), (3, 2.5), (5, 1)], order=4)
    P = B.curves[sp]["p"]
    for q in (P[0], P[1], P[3]):
        B.add("fix", q)
    ref = [A.point(*B.pos(q)) for q in P]               # the same plane: the CVs as they are
    for q in ref:
        A.hold(q)
    rs = A.spline(ref, order=4)
    A.curves[rs]["cons"] = True
    e = A.point(3.0, 3.2)
    A.add("fix", e)
    A.add("on", e, rs)
    cb = ss.columns(B)
    links = [{"a": 0, "p": q, "b": 1, "at": B.pos(pb), "d": {cb["points"][cb["of"][pb]]: (1.0, 0.0),
                                                           cb["points"][cb["of"][pb]] + 1: (0.0, 1.0)}}
             for q, pb in zip(ref, P) if cb["of"][pb] in cb["points"]]
    alone = A.solve()
    rep = ss.solve_joint([A, B], links)
    on_b = dist(B.curve_at(sp, B.nearest_u(sp, (3.0, 3.2))), (3.0, 3.2))
    check("a fixed point On a reference curve it is not on: alone it can't hold; together the other sketch's one free CV "
          "moves until its curve runs through the point (1 freedom left: the CV's two less the one relation)",
          not alone["ok"] and rep["ok"] and rep["dof"] == 1 and on_b < 1e-9 and close(B.pos(P[0]), (0, 0), 1e-12)
          and all(close(A.pos(q), B.pos(pb), 1e-12) for q, pb in zip(ref, P)), (rep["dof"], on_b, B.pos(P[2]), alone["ok"], rep["ok"], rep["broken"],
                                                                         [r["problems"] for r in rep["reports"]]))


joint()

# --- the core on 3D points: the same rectangle on a tilted plane ------------------------------------
q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
pl3, nrm, org = Plane(q[:, 0], q[:, 1]), q[:, 2], np.array([0.3, -0.2, 0.5])
uv = np.array([(0.03, 0.02), (1.9, 0.1), (2.1, 0.9), (-0.1, 1.1)])
z = np.concatenate([(org + np.outer(uv[:, 0], q[:, 0]) + np.outer(uv[:, 1], q[:, 1])).ravel(), org])
S = System(z, 12)
I = [np.arange(3 * k, 3 * k + 3) for k in range(5)]     # 4 corners (unknown), the origin (constant)
for k in range(4):
    S.row((0, k), "plane", ss.row_coord(I[k], nrm, float(org @ nrm)))
for k, a in enumerate((pl3.ey, pl3.ex, pl3.ey, pl3.ex)):
    S.row((1, k), "hv", ss.row_axis(I[k], I[(k + 1) % 4], a))
info0 = S.solve()
S.row((2, 0), "w", ss.row_dist(I[0], I[1], 2.0, pl3.ex))
S.row((2, 1), "h", ss.row_dist(I[1], I[2], 1.0, pl3.ex))
S.row((3, 0), "o", ss.row_axis(I[4], I[0], pl3.ex))
S.row((3, 1), "o", ss.row_axis(I[4], I[0], pl3.ey))
info = S.solve()
X3 = S.z[:12].reshape(4, 3)
loc = np.stack([(X3 - org) @ q[:, 0], (X3 - org) @ q[:, 1], (X3 - org) @ nrm], axis=1)
check("3D core: a rectangle of 3D points held on a tilted plane: 4 freedoms, then 0, exact",
      info0["dof"] == 4 and info["dof"] == 0 and info["solved"]
      and close(loc, [(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)], 1e-13), (info0["dof"], info["dof"]))


# --- numbers ------------------------------------------------------------------------------------------
def timed(fn, n=20):
    best = 1e9
    for _ in range(n):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best * 1e3

def edit_solve(record, rid, value):
    s = Sketch.from_dict(json.loads(record))
    s.set_value(rid, value)
    return s.solve()

def chain(n):
    """n rectangles in a row, each sharing a side with the next: one piece."""
    s = Sketch()
    bot = [s.point(1.1 * k, 0.05 * (k % 3)) for k in range(n + 1)]
    top = [s.point(1.05 * k, 1.0 + 0.04 * (k % 2)) for k in range(n + 1)]
    for k in range(n + 1):
        s.add("vertical", s.line(bot[k], top[k]))
    dims = []
    for k in range(n):
        b, t = s.line(bot[k], bot[k + 1]), s.line(top[k], top[k + 1])
        s.add("horizontal", b); s.add("horizontal", t)
        dims.append(s.add("length", b, value=1.0))
    s.add("coincident", bot[0], "O")
    return s, dims, bot, top

rect_ms = timed(lambda: edit_solve(rect_record, w, 25.0))
slot_ms = timed(lambda: edit_solve(slot_record, rr, 6.0))
print(f"INFO rectangle (8 unknowns, 9 rows): dimension edit and solve {rect_ms:.2f} ms")
print(f"INFO slot (14 unknowns, 14 rows): dimension edit and solve {slot_ms:.2f} ms")
print(f"INFO rectangle corner drag, one mouse move: {drag_ms:.2f} ms")
for n in (25, 100):
    s, dims, bot, top = chain(n)
    t = time.perf_counter()
    r = s.solve()
    first = (time.perf_counter() - t) * 1e3
    rec = json.dumps(s.to_dict())
    edit = timed(lambda: edit_solve(rec, dims[n // 2], 1.5), 3)
    s2 = Sketch.from_dict(json.loads(rec))
    t = time.perf_counter()
    rd = s2.drag({top[n]: (s2.points[top[n]][0] + 0.3, s2.points[top[n]][1] + 0.2)}, diagnose=False)
    dr = (time.perf_counter() - t) * 1e3
    nu = 2 * len(s.points)
    print(f"INFO chain of {n} rectangles ({nu} unknowns, {len(s.relations)} relations, one piece): first solve "
          f"{first:.0f} ms ({r['iterations']} iterations), edit {edit:.0f} ms, drag move {dr:.0f} ms; dof {r['dof']}")
    check(f"chain of {n}: solved, 1 freedom left (its height)", r["ok"] and r["dof"] == 1 and rd["solved"], r["dof"])


# --- the sketch on a curve object (Blender) ---------------------------------------------------------
try:
    import bpy
except ImportError:
    bpy = None
if bpy is not None:
    sys.path.insert(0, ROOT)
    from mathutils import Euler, Matrix, Vector
    from blender_nurbs import sketch as sko

    def local_points(obj):
        return [tuple(round(x, 6) for x in p.co) for sp in obj.data.splines for p in sp.points]

    ctx = bpy.context
    slot_sk = Sketch.from_dict(json.loads(slot_record))
    home = sko.new_object(ctx, "SlotHome", slot_sk.copy())
    moved = sko.new_object(ctx, "SlotMoved", slot_sk.copy())
    check("object: one closed spline of lines and arcs", len(home.data.splines) == 1 and home.data.splines[0].use_cyclic_u
          and home.data.splines[0].order_u == 3 and len(home.data.splines[0].points) == 12, len(home.data.splines[0].points))
    M = Matrix.Translation((3.0, -2.0, 7.0)) @ Euler((0.7, -1.1, 2.3)).to_matrix().to_4x4()
    moved.matrix_world = M
    ctx.view_layer.update()
    ra, rb = sko.solve(home), sko.solve(moved)
    check("object: moved and turned in space: the same record, to the bit, and nothing re-solved",
          home.data[sko.PROP] == moved.data[sko.PROP] and rb["iterations"] == 0 and rb["dof"] == 0)
    ra, rb = sko.set_value(home, rr, 8.0), sko.set_value(moved, rr, 8.0)
    check("object: a dimension edit gives the same local sketch wherever the object is",
          home.data[sko.PROP] == moved.data[sko.PROP] and ra == rb and local_points(home) == local_points(moved)
          and close(sko.load(moved).radius(left), 8.0, 1e-12),
          (home.data[sko.PROP] == moved.data[sko.PROP], ra == rb, local_points(home) == local_points(moved), sko.load(moved).radius(left)))
    wB = moved.matrix_world @ Vector((*sko.load(moved).points[SB], 0.0))
    check("object: world points are the local sketch through the object's matrix",
          close(sko.to_world(moved, sko.load(moved).points[SB]), wB, 1e-6)
          and close(M @ Vector(home.data.splines[0].points[0].co[:3]), moved.matrix_world @ Vector(moved.data.splines[0].points[0].co[:3]), 1e-5),
          (sko.to_world(moved, sko.load(moved).points[SB]), wB))
    # H / V are the sketch's own axes: the top line is level in the sketch, tilted in the world
    skm = sko.load(moved)
    a3, b3 = sko.to_world(moved, skm.points[SA]), sko.to_world(moved, skm.points[SB])
    xw = np.array(M.to_3x3().col[0])
    check("object: horizontal is the sketch's X axis, not the world's",
          close((b3 - a3) / np.linalg.norm(b3 - a3), xw, 1e-6) and abs((b3 - a3)[2]) > 1.0, (b3 - a3, xw))
    # a drag given in world space
    free = Sketch()
    fl = free.line((0, 0), (4, 0))
    free.add("length", fl, value=4.0)
    fo = sko.new_object(ctx, "FreeLine", free, world=np.array(M))
    ctx.view_layer.update()
    target = np.array(M @ Vector((4.0, 2.0, 0.0)))
    r = sko.drag(fo, {free.end(fl, 1): target})
    f2 = sko.load(fo)
    check("object: a drag in world space", r["solved"] and close(sko.to_world(fo, f2.points[f2.end(fl, 1)]), target, 1e-6)
          and close(f2.measure(f2.relations[0]["id"]), 4.0, 1e-9))
    # uniform scale: the dimension shows scaled, typing a value is in world units
    moved.scale = (2.0, 2.0, 2.0)
    ctx.view_layer.update()
    check("object: scaled by 2, the radius dimension shows 16", close(sko.value(moved, rr), 16.0, 1e-9))
    r = sko.set_value(moved, rr, 10.0)
    check("object: typing 10 gives a local radius of 5", r["ok"] and close(sko.load(moved).radius(right), 5.0, 1e-12),
          (r["ok"], sko.load(moved).radius(right), r["problems"]))
    moved.scale = (2.0, 1.0, 2.0)
    ctx.view_layer.update()
    try:
        sko.solve(moved)
        refused = False
    except sko.SketchError as e:
        refused = "scale" in str(e)
    check("object: an uneven scale is refused", refused)
    moved.scale = (1.0, 1.0, 1.0)
    # arcs that change their sweep get more or fewer CVs: the splines are rebuilt
    corner = Sketch()
    c1 = corner.arc((0, 0), (3, 0), (0, 3))
    corner.add("coincident", corner.end(c1, 2), "O")
    corner.add("on", corner.end(c1, 0), "X")
    corner.add("radius", c1, value=3.0)
    corner.line(corner.end(c1, 1), (-4.0, 3.0))           # a free line on from the arc's end: one spline with it
    spoke = corner.line(corner.end(c1, 2), corner.end(c1, 1))
    ca = corner.add("angle", "X", spoke, value=90.0)
    co = sko.new_object(ctx, "Corner", corner)
    n0 = [len(sp.points) for sp in co.data.splines]
    r = sko.set_value(co, ca, 200.0)
    n1 = [len(sp.points) for sp in co.data.splines]
    check("object: an arc swung from 90 to 200 degrees gets its extra pieces", r["ok"] and n1[0] > n0[0]
          and close(sko.load(co).sweep(c1), math.radians(200.0), 1e-10) and close(sko.value(co, ca), 200.0)
          and close(sko.load(co).measure(ca), 200.0, 1e-9), (n0, n1))
    # a copy keeps its relations; a saved file opens with the sketch as it was
    dup = home.copy()
    dup.data = home.data.copy()
    ctx.collection.objects.link(dup)
    r = sko.set_value(dup, ll, 44.0)
    check("object: a copy has its own relations", r["ok"] and close(sko.load(dup).measure(ll), 44.0)
          and close(sko.load(home).measure(ll), 20.0))
    path = os.path.join(tempfile.mkdtemp(), "sketch.blend")
    rec, pts = home.data[sko.PROP], local_points(home)
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=path)
    home = bpy.data.objects["SlotHome"]
    r = sko.solve(home)
    check("file: saved and opened: the same record, splines and report, nothing to re-solve",
          home.data[sko.PROP] == rec and local_points(home) == pts and r["ok"] and r["dof"] == 0 and r["iterations"] == 0)
    r = sko.set_value(home, ll, 30.0)
    check("file: and it still drives", r["ok"] and close(sko.load(home).points[SB], (30.0, 8.0), 1e-12), sko.load(home).points[SB])
else:
    print("SKIP object tests (no bpy)")

print("ALL OK" if ok else "SOME FAILED")
sys.stdout.flush()
os._exit(0 if ok else 1)
