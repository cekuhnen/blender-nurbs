"""Smooth CVs: calmer control points at the same degree, spans and CV count
(Alias' Smooth).

Every CV between two others is pulled toward the straight line between them,
weighed by the CVs' places along the curve (Greville abscissae), so an evenly
run line or plane does not move at all. One pass solves

    |D|^2 + 4 s^2 |K (X + D)|^2 -> min      (K: each CV's distance from that line)

for the moves D of the free CVs: kinks from CV to CV go first, long waves
hardly change, and it cannot overshoot however large the Strength s is.

What has to stay stays exactly, because the CVs that make it do not move:
- an end or edge holds G0 / G1 / G2 with its first 1 / 2 / 3 CV rows,
- corners (a full knot whose two CVs do not line up) are never rounded,
- a full knot that is smooth (a Bezier curve's point between its handles, a
  patch seam) is not a CV of its own: it follows its two neighbours at the
  ratio it had, so the curve stays smooth there,
- the seam of a closed surface and a pole keep the rows that make them smooth.

Curves are written in place; a surface gets a "smooth_cvs" history step.
"""

import json

import numpy as np

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from . import curvejoin, curvetools, curvetrim, cvs, cvtweak, draw as draw_mod, features, geom, merge, store
from .kernel import load as load_kernel

OP = "smooth_cvs"
SIDES = merge.SIDES                  # u0, u1, v0, v1
LEVEL = {"FREE": -1, "G0": 0, "G1": 1, "G2": 2}
KINK = 1e-3                          # rad: below, the CVs on both sides of a full knot line up
RATIO_TOL = 1e-4                     # a seam's ratio is the same along it
INFO = {}                            # object name -> {"deviation", "size", "moved"} of the last smoothing


# --------------------------------------------------------------------------
# One direction (pure)
# --------------------------------------------------------------------------

class Line:
    """CVs along one direction: n, their abscissae g (cyclic: one more, g[n] =
    g[0] + period), the smooth full knots {CV: ratio}, corners {CV}, and rows
    that must not move at all (a seam that is smooth at a changing ratio)."""

    def __init__(self, n, g, cyclic=False):
        self.n, self.g, self.cyclic = n, np.asarray(g, float), cyclic
        self.smooth, self.corners, self.still = {}, set(), set()

    def around(self, j):
        a, b = j - 1, j + 1
        if self.cyclic:
            return a % self.n, b % self.n
        return (a, b) if a >= 0 and b < self.n else None

    def classify(self, knots_at, X):
        """Sort the full knots (CV indices) by the CVs X (n, m, 3) beside them."""
        for j in knots_at:
            ab = self.around(j)
            if ab is None:
                continue
            p, q = X[j] - X[ab[0]], X[ab[1]] - X[j]
            lp, lq = np.linalg.norm(p, axis=1), np.linalg.norm(q, axis=1)
            eps = 1e-7 * max(float(np.abs(X).max()), 1e-300)
            use = (lp > eps) & (lq > eps)
            if not use.any():
                if max(lp.max(), lq.max()) > eps:
                    self.corners.add(j)          # a handle of no length: the point is a corner
                continue
            p, q, lp, lq = p[use], q[use], lp[use], lq[use]
            kink = np.linalg.norm(p / lp[:, None] - q / lq[:, None], axis=1) > KINK
            r = lp / (lp + lq)
            if kink.all():
                self.corners.add(j)
            elif not kink.any() and np.ptp(r) < RATIO_TOL:
                self.smooth[j] = float(r.mean())
            else:
                self.still |= {ab[0], j, ab[1]}
        return self

    def closed_over(self, held):
        """The rows held, with the CV beyond a smooth knot that ends them (it
        could not move without breaking the knot)."""
        held = set(held)
        for j in self.smooth:
            a, b = self.around(j)
            if j in held and (a in held) != (b in held):
                held |= {a, b}
        return held

    def follow(self, D):
        """Moves D (n, ...) with the smooth knots following their neighbours."""
        for j, r in self.smooth.items():
            a, b = self.around(j)
            D[j] = D[a] + r * (D[b] - D[a])
        return D

    def matrix(self, free, strength):
        """(n x n) S: the moves are S X. free: which CVs may move."""
        n = self.n
        own = [j for j in range(n) if j not in self.smooth]
        pos = {j: k for k, j in enumerate(own)}
        E = np.zeros((n, len(own)))
        for j, k in pos.items():
            E[j, k] = 1.0
        for j, r in self.smooth.items():
            a, b = self.around(j)
            if a in pos and b in pos:
                E[j, pos[a]], E[j, pos[b]] = 1.0 - r, r
        mv = [k for k, j in enumerate(own) if free[j] and j not in self.corners and j not in self.still]
        if not mv:
            return np.zeros((n, n))
        period = float(self.g[n] - self.g[0]) if self.cyclic else 0.0
        rows, can = [], set(mv)
        m = len(own)
        for k, j in enumerate(own):
            if j in self.corners or (not self.cyclic and k in (0, m - 1)) or m < 3:
                continue
            a, b = (k - 1) % m, (k + 1) % m
            if not {a, k, b} & can:
                continue
            ga = self.g[own[a]] - (period if a > k else 0.0)
            gb = self.g[own[b]] + (period if b < k else 0.0)
            w = (gb - self.g[j]) / (gb - ga) if gb - ga > 1e-12 else 0.5
            row = np.zeros(m)
            row[k] += 1.0
            row[a] -= w
            row[b] -= 1.0 - w
            rows.append(row)
        if not rows:
            return np.zeros((n, n))
        K = np.array(rows)
        lam = 4.0 * float(strength) ** 2
        Kf = K[:, mv]
        Y = np.zeros((m, m))
        Y[mv] = -lam * np.linalg.solve(np.eye(len(mv)) + lam * Kf.T @ Kf, Kf.T @ K)
        pick = np.zeros((m, n))
        pick[np.arange(m), own] = 1.0
        return E @ Y @ pick


def greville(U, p, count):
    U = np.asarray(U, float)
    return np.array([U[j + 1:j + p + 1].mean() for j in range(count)])


def full_knots(U, p, n):
    """CVs the curve or surface passes through at a full knot (degree times)."""
    U = np.asarray(U, float)
    tol = 1e-9 * max(U[-1] - U[0], 1e-300)
    return [j for j in range(n) if j + p < len(U) and U[j + p] - U[j + 1] <= tol] if p >= 2 else []


def smooth_line(line, X, free, strength, passes):
    """X (n, 3) smoothed; CVs that may not move come back as they were."""
    S = line.matrix(free, strength)
    Y = np.array(X, float)
    for _ in range(max(1, int(passes))):
        Y += S @ Y
    return Y


def _grid(S_of, Y, free):
    """S Y down the first axis, every column with its own free CVs."""
    D = np.zeros_like(Y)
    masks = {}
    for c in range(Y.shape[1]):
        masks.setdefault(free[:, c].tobytes(), []).append(c)
    for key, cols in masks.items():
        D[:, cols] = np.einsum("ij,jck->ick", S_of(key), Y[:, cols])
    return D


# --------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------

def spline_cvs(sp):
    """(X (n, 3), selected (n)) of a Blender spline; a Bezier spline's handles
    are CVs like its points (open: not the two outer handles, they do nothing)."""
    if sp.type != 'BEZIER':
        return np.array([tuple(p.co[:3]) for p in sp.points], float), np.array([p.select for p in sp.points], bool)
    X, sel = [], []
    for b in sp.bezier_points:
        X += [tuple(b.handle_left), tuple(b.co), tuple(b.handle_right)]
        sel += [b.select_left_handle, b.select_control_point, b.select_right_handle]
    k = slice(None) if sp.use_cyclic_u else slice(1, -1)
    return np.array(X, float)[k], np.array(sel, bool)[k]


def put_cvs(sp, X):
    """Write the CVs back into the spline."""
    if sp.type != 'BEZIER':
        for p, q in zip(sp.points, X):
            p.co = (*map(float, q), p.co[3])
        return
    n = len(sp.bezier_points)
    full = X if sp.use_cyclic_u else np.vstack([2 * X[0] - X[1], X, 2 * X[-1] - X[-2]])
    H = full.reshape(n, 3, 3)
    for b, (l, c, r) in zip(sp.bezier_points, H):
        p, q = c - l, r - c
        lp, lq = np.linalg.norm(p), np.linalg.norm(q)
        line = min(lp, lq) > 1e-9 and np.linalg.norm(p / lp - q / lq) < KINK
        for a in ("handle_left_type", "handle_right_type"):     # (Auto / Vector handles would move again)
            setattr(b, a, 'ALIGNED' if line else 'FREE')
        b.co, b.handle_left, b.handle_right = [tuple(map(float, v)) for v in (c, l, r)]


def spline_line(sp, X):
    """The Line of a spline's CVs X."""
    n, cyc = len(X), bool(sp.use_cyclic_u)
    if sp.type == 'BEZIER':
        first = 1 if cyc else 0                          # (cyclic: the first point's left handle comes first)
        at = list(range(first, n, 3))
        points = [tuple(b.co) for b in sp.bezier_points]
        m = len(points)
        seg = [float(np.linalg.norm(np.subtract(points[(i + 1) % m], points[i]))) or 1e-9 for i in range(m)]
        t = np.concatenate([[0.0], np.cumsum(seg)])
        g = []
        for i in range(m):
            g += [t[i] - seg[i - 1] / 3.0, t[i], t[i] + seg[i] / 3.0]
        g = np.array(g + [g[0] + t[m]]) if cyc else np.array(g[1:-1])
        return Line(n, g, cyc).classify(at, X[:, None])
    if sp.type == 'POLY':
        return Line(n, np.arange(n + 1.0), cyc)
    order = max(2, min(sp.order_u, n))
    p = order - 1
    U = geom.blender_knots(n, order, cyc, sp.use_endpoint_u, sp.use_bezier_u)
    return Line(n, greville(U, p, n + (1 if cyc else 0)), cyc).classify(full_knots(U, p, n), X[:, None])


def _ends(line, X, hold):
    """The CVs an open curve keeps: hold + 1 from each end, at least two where
    it closes smoothly onto itself."""
    if line.cyclic:
        return set()
    n = line.n
    size = float(np.linalg.norm(np.ptp(X, axis=0))) or 1.0
    k = hold + 1
    if n > 3 and np.linalg.norm(X[0] - X[-1]) < 1e-6 * size:
        a, b = X[-1] - X[-2], X[1] - X[0]
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        if min(la, lb) > 1e-9 * size and np.linalg.norm(a / la - b / lb) < KINK:
            k = max(k, 2)
    return line.closed_over(set(range(min(k, n))) | set(range(max(0, n - k), n)))


def smooth_spline(sp, strength, passes, hold=0, selected_only=False):
    """Smooth one Blender spline in place. Returns how many CVs moved."""
    X, sel = spline_cvs(sp)
    if len(X) < 3:
        return 0
    line = spline_line(sp, X)
    held = _ends(line, X, hold)
    free = np.array([j not in held for j in range(len(X))])
    if selected_only and sel.any():
        free &= sel
    Y = smooth_line(line, X, free, strength, passes)
    size = float(np.linalg.norm(np.ptp(X, axis=0))) or 1.0
    moved = int((np.linalg.norm(Y - X, axis=1) > 1e-7 * size).sum())
    if moved:
        put_cvs(sp, Y)
    return moved


# --------------------------------------------------------------------------
# Surfaces
# --------------------------------------------------------------------------

def _same(A, B, size):
    return float(np.linalg.norm(A - B, axis=1).max()) < 1e-6 * size


class Net:
    """A surface's CVs (nu, nv, 3) with what holds them in both directions."""

    def __init__(self, G, knots, degs, hold):
        self.G = G = np.asarray(G, float)
        nu, nv = G.shape[:2]
        size = float(np.linalg.norm(np.ptp(G.reshape(-1, 3), axis=0))) or 1.0
        lv = [LEVEL[hold.get(s, "G0")] for s in SIDES]
        self.lines, self.keep, self.edge = [], [], []
        for d, (n, X) in enumerate(((nu, G), (nv, G.transpose(1, 0, 2)))):
            U, p = merge._norm_knots(knots[d]), int(degs[d])
            line = Line(n, greville(U, p, n)).classify(full_knots(U, p, n), X)
            l0, l1 = lv[2 * d], lv[2 * d + 1]
            closed = n > 3 and _same(X[0], X[-1], size)
            if closed:                                   # its seam is no edge: kept as smooth as it can be
                k0 = k1 = 3 if n > 6 else 2
                edge = set()
            else:
                k0, k1 = max(l0, 0) + 1, max(l1, 0) + 1
                edge = set(range(min(l0 + 1, n))) | set(range(max(0, n - l1 - 1), n))
                if _same(X[0], np.repeat(X[0, :1], X.shape[1], 0), size):
                    k0 = max(k0, 2)                      # a pole: the ring around it spans its tangent plane
                if _same(X[-1], np.repeat(X[-1, :1], X.shape[1], 0), size):
                    k1 = max(k1, 2)
            self.lines.append(line)
            # rows kept while smoothing along this direction / while smoothing along the other one
            self.keep.append(line.closed_over(set(range(min(k0, n))) | set(range(max(0, n - k1), n))) | line.still)
            self.edge.append(line.closed_over(edge) | line.still)

    def free(self, d, selected=None):
        """(n along d, m across): the CVs that may move while smoothing along d."""
        n, m = self.G.shape[d], self.G.shape[1 - d]
        F = np.ones((n, m), bool)
        F[sorted(self.keep[d])] = False
        F[:, sorted(self.edge[1 - d])] = False
        if selected is not None:
            F &= selected if d == 0 else selected.T
        return F

    def smoothed(self, strength, passes, along=(True, True), selected=None):
        """The CVs after `passes` rounds along the chosen directions (both:
        the mean of U-then-V and V-then-U, so neither is favoured)."""
        F = [self.free(d, selected) for d in (0, 1)]
        cache = {}

        def step(Y, d):
            def S_of(key):
                if (d, key) not in cache:
                    cache[(d, key)] = self.lines[d].matrix(np.frombuffer(key, bool), strength)
                return cache[(d, key)]
            Z = Y if d == 0 else Y.transpose(1, 0, 2)
            D = _grid(S_of, Z, F[d])
            return Y + (D if d == 0 else D.transpose(1, 0, 2))
        Y = self.G.copy()
        dirs = [d for d in (0, 1) if along[d] and F[d].any()]
        for _ in range(max(1, int(passes))):
            if len(dirs) == 2:
                Y = 0.5 * (step(step(Y, 0), 1) + step(step(Y, 1), 0))
            elif dirs:
                Y = step(Y, dirs[0])
        D = Y - self.G
        if selected is not None:                         # smooth knots beside picked CVs go along
            D = self.lines[0].follow(D)
            D = self.lines[1].follow(D.transpose(1, 0, 2)).transpose(1, 0, 2)
        return self.G + D


def _net(d, G):
    nu, nv = int(d["count_u"]), int(d["count_v"])
    w = d.get("weights")
    W = np.array(w, float).reshape(nu, nv, 1) if w is not None and len(w) else np.ones((nu, nv, 1))
    return {"P": np.concatenate([G * W, W], axis=2), "Uu": merge._norm_knots(d["knots_u"]),
            "Uv": merge._norm_knots(d["knots_v"]), "pu": int(d["degree_u"]), "pv": int(d["degree_v"])}


def deviation(d, G0, G1, A=None, per_dir=64):
    """(largest distance of the smoothed surface from the original one, size),
    in world units with A (the object's 3x3)."""
    a, b = _net(d, G0), _net(d, G1)
    dense = lambda U: merge._dense_params(U, max(2, per_dir // max(1, len(set(np.round(U, 12))) - 1)))
    su, sv = dense(a["Uu"])[:400], dense(a["Uv"])[:400]
    P, Q = merge.eval_net(b, su, sv).reshape(-1, 3), merge.eval_net(a, su, sv).reshape(-1, 3)
    u, v = (x.ravel() for x in np.meshgrid(su, sv, indexing="ij"))
    far = np.linalg.norm(P - Q, axis=1)
    with np.errstate(all="ignore"):
        F = merge._project(a, P, u.copy(), v.copy())
    R = P - F
    worse = ~np.isfinite(R).all(axis=1) | (np.linalg.norm(R, axis=1) > far)     # (a pole: Newton has no foot there)
    R[worse] = (P - Q)[worse]
    A = np.eye(3) if A is None else A
    return float(np.linalg.norm(R @ A.T, axis=1).max()), float(np.linalg.norm(np.ptp(Q @ A.T, axis=0))) or 1.0


def smooth_text(text, p, A=None, obj=None):
    """(brep text, untrimmed brep text or None, info): the one surface under
    the brep's faces smoothed; a trim stays where it is in UV."""
    d, natural = cvtweak.surface_of(text)
    nu, nv = int(d["count_u"]), int(d["count_v"])
    G = np.array(d["points"], float).reshape(nu, nv, 3)
    net = Net(G, (d["knots_u"], d["knots_v"]), (d["degree_u"], d["degree_v"]),
              {s: p.get("smooth_hold_" + s, "G0") for s in SIDES})
    along = (bool(p.get("smooth_u", True)), bool(p.get("smooth_v", True)))
    if not any(along):
        raise ValueError("switch on U or V")
    if not any(along[k] and net.free(k).any() for k in (0, 1)):
        raise ValueError(f"no CV is free to move ({nu} x {nv} CVs): let the edges hold less, or rebuild the "
                         "surface with more spans")
    Y = net.smoothed(p.get("smooth_strength", 0.3), p.get("smooth_passes", 1), along)
    dev, size = deviation(d, G, Y, A)
    moved = int((np.linalg.norm(Y - G, axis=2) > 1e-9 * size).sum())
    info = {"deviation": dev, "size": size, "moved": moved, "cvs": nu * nv}
    if not moved:
        return text, None, info
    pts = Y.reshape(-1, 3)
    out = cvtweak.text_with_cvs(obj, text, d, natural, pts)
    return out, None if natural else cvtweak.text_with_cvs(obj, text, d, True, pts), info


def _A(obj):
    return np.array(geom.world_matrix(obj), float)[:3, :3]


def apply_step(obj, text, inputs, p):
    out, _, info = smooth_text(text, p, _A(obj), obj)
    INFO[obj.name] = info
    return out


def step_label(p):
    along = "".join(n for n, k in (("U", "smooth_u"), ("V", "smooth_v")) if p.get(k, True))
    h = [p.get("smooth_hold_" + s, "G0") for s in SIDES]
    edges = "" if set(h) == {"G0"} else " · edges " + (h[0] if len(set(h)) == 1 else "/".join(h))
    return f"Smooth · {float(p.get('smooth_strength', 0.3)):.2f} x {int(p.get('smooth_passes', 1))}" \
        + ("" if along == "UV" else f" · {along}") + edges


def _register_step():
    from . import steps
    steps.APPLY[OP] = apply_step
    steps.LABEL[OP] = step_label
    features.KEEP_STEPS.add(OP)          # plain stays plain, trimmed stays trimmed


_register_step()


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------

HOLD_ITEMS = [("G0", "G0", "The edge stays where it is"),
              ("G1", "G1", "The next CV row stays too: the edge keeps its tangents"),
              ("G2", "G2", "The next two CV rows stay too: the edge keeps its curvature")]
EDGE_ITEMS = [("FREE", "Free", "The edge is smoothed along its own length; the corners stay")] + HOLD_ITEMS
SIDE_NAMES = {"u0": "U Start", "u1": "U End", "v0": "V Start", "v1": "V End"}


def strength_prop(**kw):
    return FloatProperty(name="Strength", default=0.3, min=0.0, max=1.0, subtype='FACTOR',
                         description="How far each CV goes toward the line between its neighbours", **kw)


def passes_prop(**kw):
    return IntProperty(name="Passes", default=1, min=1, soft_max=20, max=100,
                       description="Repeat the smoothing: more passes reach longer waves", **kw)


def draw_info(lay, context, names):
    infos = [INFO[n] for n in names if n in INFO]
    if not infos:
        return
    worst = max(infos, key=lambda i: i["deviation"])
    if not any(i["moved"] for i in infos):
        lay.label(text="Nothing moved: the CVs are even already", icon='CHECKMARK')
        return
    lay.label(text=f"Max deviation {curvetools._length_text(context, worst['deviation'])} "
                   f"({100 * worst['deviation'] / max(worst['size'], 1e-300):.2g}% of size)", icon='DRIVER_DISTANCE')


def _cage(context):
    o = context.active_object
    return o if context.mode == 'EDIT_MESH' and cvs.is_cage(o) else None


class NPROTO_OT_smooth_curve(bpy.types.Operator):
    """Smooth the CVs of the selected curves: each goes toward the line between its
    neighbours, the CV count, degree and ends stay. Edit Mode: only the picked CVs.
    Run it again for more"""
    bl_idname = "nproto.smooth_curve"
    bl_label = "Smooth Curve"
    bl_options = {'REGISTER', 'UNDO'}

    smooth_strength: strength_prop()
    smooth_passes: passes_prop()
    smooth_ends: EnumProperty(name="Ends", default="G1", items=[
        ("G0", "G0", "The end points stay"), ("G1", "G1", "The next CV stays too: the ends keep their tangents"),
        ("G2", "G2", "The next two CVs stay too: the ends keep their curvature")])
    show_cvs: draw_mod.show_cvs_prop()
    show_comb: draw_mod.show_comb_prop()
    show_deviation: BoolProperty(name="Deviation", default=True,
                                 description="Deviation comb: hairs point from the smoothed curve toward the original, "
                                             "scaled up so the largest is a seventh of the curve's size")
    result: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        lay.prop(self, "smooth_strength", slider=True)
        lay.prop(self, "smooth_passes")
        lay.row().prop(self, "smooth_ends", expand=True)
        row = lay.row(align=True)
        row.label(text="Show")
        row.prop(self, "show_cvs", toggle=True, icon='OUTLINER_DATA_LATTICE')
        row.prop(self, "show_comb", toggle=True, icon='IPO_ELASTIC')
        row.prop(self, "show_deviation", toggle=True, icon='DRIVER_DISTANCE')
        if self.result:
            lay.label(text=self.result, icon='INFO')

    def execute(self, context):
        targets = curvetools._targets(context)
        if not targets:
            self.report({'WARNING'}, "Select curves to smooth")
            return {'CANCELLED'}
        edit = curvetrim.in_edit(context)
        curvetools.DEVIATION.clear()
        moved, worst, n = 0, 0.0, 0
        for obj, idx in targets:
            M = geom.world_matrix(obj)
            got = 0
            for i in idx:
                sp = obj.data.splines[i]
                try:
                    old = curvejoin.transform_spans(curvejoin.spline_spans(sp), M)
                    k = smooth_spline(sp, self.smooth_strength, self.smooth_passes, LEVEL[self.smooth_ends], edit)
                    n += len(spline_cvs(sp)[0])
                    if not k:
                        continue
                    got += k
                    new = curvejoin.transform_spans(curvejoin.spline_spans(sp), M)
                    per = lambda s, total: max(4, -(-total // len(s)))
                    comb = curvetools.comb_between(curvetools.dense_samples(old, per(old, 4096)),
                                                   curvetools.dense_samples(new, per(new, 200)))
                    curvetools.DEVIATION.setdefault(obj.name, []).append(comb)
                    worst = max(worst, comb["max"])
                except Exception as exc:
                    self.report({'ERROR'}, f"{obj.name}: {exc}")
            if got:
                curvetrim._drop_history(self, obj)
                curvetrim.touch(obj)
                moved += got
        if not moved:
            self.result = "Nothing moved: the CVs are even already, or the ends hold all of them"
            self.report({'INFO'}, self.result)
            return {'FINISHED'}
        self.result = f"{moved} of {n} CVs moved · max deviation {curvetools._length_text(context, worst)}"
        self.report({'INFO'}, self.result)
        return {'FINISHED'}


def _set_edges(self, context):
    if not self.smooth_per_side:
        for s in SIDES:
            self["smooth_hold_" + s] = [i[0] for i in EDGE_ITEMS].index(self.smooth_edges)


class NPROTO_OT_smooth_surface(bpy.types.Operator):
    """Smooth the CVs of the selected surfaces (trimmed ones too): each goes toward the
    line between its neighbours; degrees, spans and edges stay. While editing CVs: only
    the picked ones. Run it again for more"""
    bl_idname = "nproto.smooth_surface"
    bl_label = "Smooth Surface"
    bl_options = {'REGISTER', 'UNDO'}

    smooth_strength: strength_prop()
    smooth_passes: passes_prop()
    smooth_u: BoolProperty(name="U", default=True, description="Smooth along U")
    smooth_v: BoolProperty(name="V", default=True, description="Smooth along V")
    smooth_edges: EnumProperty(name="Edges", items=EDGE_ITEMS, default="G0", update=_set_edges)
    smooth_per_side: BoolProperty(name="Each Side", default=False, description="Set the four edges apart",
                                  update=_set_edges)
    smooth_hold_u0: EnumProperty(name="U Start", items=EDGE_ITEMS, default="G0")
    smooth_hold_u1: EnumProperty(name="U End", items=EDGE_ITEMS, default="G0")
    smooth_hold_v0: EnumProperty(name="V Start", items=EDGE_ITEMS, default="G0")
    smooth_hold_v1: EnumProperty(name="V End", items=EDGE_ITEMS, default="G0")

    def _params(self):
        p = {"smooth_strength": self.smooth_strength, "smooth_passes": self.smooth_passes,
             "smooth_u": self.smooth_u, "smooth_v": self.smooth_v}
        for s in SIDES:
            p["smooth_hold_" + s] = getattr(self, "smooth_hold_" + s) if self.smooth_per_side else self.smooth_edges
        return p

    def draw(self, context):
        lay = self.layout
        col = lay.column(align=True)
        col.prop(self, "smooth_strength", slider=True)
        col.prop(self, "smooth_passes")
        row = lay.row(align=True)
        row.prop(self, "smooth_u", toggle=True)
        row.prop(self, "smooth_v", toggle=True)
        lay.label(text="Edges keep")
        if not self.smooth_per_side:
            lay.row(align=True).prop(self, "smooth_edges", expand=True)
        lay.prop(self, "smooth_per_side")
        if self.smooth_per_side:
            col = lay.column(align=True)
            for s in SIDES:
                col.prop(self, "smooth_hold_" + s)
        cage = _cage(context)
        draw_info(lay, context, [cage[cvs.CAGE_OF]] if cage is not None else [o.name for o in context.selected_objects])

    def _smooth_cage(self, context, cage):
        """Edit Mode on the CVs: the picked ones (none picked: all)."""
        import bmesh
        meta = json.loads(cage[cvs.CAGE_META])
        nu, nv = meta["nu"], meta["nv"]
        bm = bmesh.from_edit_mesh(cage.data)
        bm.verts.ensure_lookup_table()
        if len(bm.verts) != nu * nv:
            raise ValueError("the CV cage must keep its vertex count")
        G = np.array([tuple(v.co) for v in bm.verts], float).reshape(nu, nv, 3)
        sel = np.array([v.select for v in bm.verts], bool).reshape(nu, nv)
        p = self._params()
        net = Net(G, (meta["knots_u"], meta["knots_v"]), (meta["degree_u"], meta["degree_v"]),
                  {s: p["smooth_hold_" + s] for s in SIDES})
        Y = net.smoothed(self.smooth_strength, self.smooth_passes, (self.smooth_u, self.smooth_v),
                         sel if sel.any() else None)
        d = dict(meta, count_u=nu, count_v=nv)
        dev, size = deviation(d, G, Y, np.array(cage.matrix_world, float)[:3, :3])
        hit = np.linalg.norm(Y - G, axis=2).ravel() > 1e-7 * size
        for v, q, h in zip(bm.verts, Y.reshape(-1, 3), hit):
            if h:
                v.co = tuple(map(float, q))
        bmesh.update_edit_mesh(cage.data, loop_triangles=False, destructive=False)
        return {"deviation": dev, "size": size, "moved": int(hit.sum()), "cvs": nu * nv}

    def execute(self, context):
        if load_kernel() is None:
            self.report({'ERROR'}, "USD BRep kernel not available")
            return {'CANCELLED'}
        cage = _cage(context)
        if cage is not None:
            try:
                INFO[cage[cvs.CAGE_OF]] = info = self._smooth_cage(context, cage)
            except Exception as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            self.report({'INFO'}, f"{info['moved']} of {info['cvs']} CVs moved")
            return {'FINISHED'}
        objs = [o for o in context.selected_objects if store.is_nurbs(o)]
        if not objs:
            self.report({'WARNING'}, "Select NURBS surfaces to smooth")
            return {'CANCELLED'}
        p, done = self._params(), 0
        for o in objs:
            INFO.pop(o.name, None)
            why = cvs.editable_reason(o)
            if why:
                self.report({'WARNING'}, f"{o.name}: {why}")
                continue
            try:
                # first on its own: a refusal leaves neither a step nor a changed surface
                natural = store.is_natural(o)
                text, whole, info = smooth_text(o[store.PROP_BREP], p, _A(o), o)
                INFO[o.name] = info
                done += 1
                if not info["moved"]:
                    continue
                if features.history_enabled(context):
                    features.push_step(o, OP, [], p)
                    features.rebuild(o, context, force=True)
                else:
                    store.set_geometry_text(o, text, context, keep_untrimmed=False)
                    o[store.PROP_NATURAL] = 1 if natural else 0
                    if not natural and whole is not None:
                        o[store.PROP_UNTRIM] = whole
                        o[store.PROP_UNTRIM + "_natural"] = 1
            except Exception as exc:
                self.report({'ERROR'}, f"{o.name}: {exc}")
        if not done:
            return {'CANCELLED'}
        infos = [INFO[o.name] for o in objs if o.name in INFO]
        self.report({'INFO'}, f"{sum(i['moved'] for i in infos)} CVs moved · max deviation "
                    + curvetools._length_text(context, max(i["deviation"] for i in infos)))
        return {'FINISHED'}


classes = (NPROTO_OT_smooth_curve, NPROTO_OT_smooth_surface)
