"""Constraint solver for the Constrained Sketch (pure numpy, no bpy).

Design: docs/SKETCH_SOLVER.md. Three layers:

  System      the core: scalar unknowns under scalar equations ("rows"), each
              with a hand-written gradient. It splits the rows into
              independent pieces, solves each by damped Newton with the
              least-norm step (the rows are orthogonalised in priority order,
              J J^T is never formed), follows large changes in sub-steps that
              refuse a flip, holds dragged unknowns under the mouse by column
              weights, and reports freedoms (unknowns - rank), redundant and
              conflicting rows.
  row_*       the relations' rows. They work on points of any dimension: only
              dot products and the two axes of the plane the relation is
              measured in (Plane) are used.
  Sketch      the planar sketch: points, lines, arcs, circles and free-form
              curves (their CVs are points) in the sketch plane's own
              coordinates, relations between them and to the sketch's origin
              "O" and axes "X" / "Y". Held points, and curves marked "cons",
              are references to other objects' geometry: given, never moved.

    sk = Sketch()
    a = sk.line((0, 0), (20, 1))
    sk.add("horizontal", a)
    sk.add("coincident", sk.end(a, 0), "O")
    d = sk.add("length", a, value=20.0)
    res = sk.solve()            # {"solved", "dof", "redundant", "conflicting", ...}
    sk.set_value(d, 30.0); sk.solve()
    sk.drag({sk.end(a, 1): (25.0, 3.0)})

Relations (Sketch.add):
  coincident   point, point | point, "O"
  on           point, line | arc | circle | free-form curve | "X" | "Y"
  horizontal   line | point, point            (along the sketch's X)
  vertical     line | point, point
  parallel, perpendicular    line | axis, line | axis
  tangent      line | axis, arc | circle   or   arc | circle, arc | circle
               free-form curve, line | arc | circle | free-form curve     (G1 at the end that sits on it --
                                             on the other's end, or anywhere along another free-form curve;
                                             no end of it there: the line, arc or circle touches it in its
                                             middle, [u=parameter] about where; two free-form curves touch
                                             at a point on both)
  curvature    free-form curve, line | arc | circle | free-form curve     (G2 there: includes G1; in a
                                             curve's middle: another curve's end, or an arc sharing a point)
  distance     point, point [axis="x" | "y"] | point, line | axis    value
  length       line | arc (along the arc) | free-form curve          value
  angle        line | axis, line | axis      value in degrees, from the first line's direction round
                                             to the second's, the way it is turned now (0 to 180;
                                             rev=(1, 0) takes the first line backwards: the other angle)
  radius       arc | circle                                          value
               free-form curve [u=parameter]                         value: its radius of curvature there
  midpoint     point, line                   the point halves the line
  equal        line, line (lengths) | arc | circle, arc | circle (radii)
  fix          point                         stays where it is (at=(u, v): there)
  symmetric    point, point, line | axis     mirror images of each other in the line
A line can also be given as two points, [p, q].
Signs (which side, inside or outside, which way round) are read from the
geometry when the relation is added and kept in it."""

import math

import numpy as np

TOL = 1e-11             # a row is solved below this (lengths in sketch-size units, angles as sine / radians)
STALL_TOL = 1e-9        # no further progress below this still counts as solved (rounding)
RANK_TOL = 1e-8         # a row whose remainder is below this share of its length is dependent
HOLD_TOL = 1e-7         # a dependent row below this is redundant, above it conflicting
FREE_TOL = 1e-10        # an unknown is free when 1 - |row of Q|^2 is above this
GROUP_TOL = 1e-6        # share of a dependent row's gradient that makes an earlier row part of its group
STEP0 = 0.25            # the first sub-step changes the rows by about this much (a quarter of the sketch, 14 degrees)
DT_MIN = 1.0 / 4096.0   # sub-steps shorter than this: the target can't be reached
STEP_MAX = 0.5          # no Newton step longer than this (sketch sizes)
MAX_IT = 30
DRAG_WEIGHT = 1e8       # how much heavier a dragged unknown is than the rest
TINY = 1e-14            # a length below this (sketch sizes) has no direction
MERGE_TOL = 1e-9        # coincident points this close (sketch sizes) are one unknown


class Degenerate(Exception):
    """A row can't be evaluated here (a line of no length)."""


class SketchError(ValueError):
    """A relation that makes no sense for what it is put on."""


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# --------------------------------------------------------------------------
# Rows: (ix, fn). ix: the indices into the state vector z a row reads,
# fn(z) -> (value, gradient along ix). Points are index arrays of any length.
# --------------------------------------------------------------------------

class Plane:
    """The plane a relation is measured in: two unit axes (of the points' dimension)."""

    def __init__(self, ex=(1.0, 0.0), ey=(0.0, 1.0)):
        self.ex, self.ey = np.asarray(ex, float), np.asarray(ey, float)

    def perp(self, v):
        """v's part in the plane, a quarter turn from ex towards ey."""
        return float(v @ self.ex) * self.ey - float(v @ self.ey) * self.ex

    def cross(self, a, b):
        return float(a @ self.ex) * float(b @ self.ey) - float(a @ self.ey) * float(b @ self.ex)


def _dir(z, i0, i1):
    d = z[i1] - z[i0]
    n = math.sqrt(float(d @ d))
    if n < TINY:
        raise Degenerate()
    return d / n, n


def row_coord(ip, a, value=0.0):
    """P . a = value."""
    a = np.asarray(a, float)
    return np.asarray(ip), lambda z: (float(z[ip] @ a) - value, a)


def row_axis(ia, ib, a, value=0.0):
    """(B - A) . a = value."""
    a = np.asarray(a, float)
    g = np.concatenate([-a, a])
    return np.concatenate([ia, ib]), lambda z: (float((z[ib] - z[ia]) @ a) - value, g)


def row_dist(ia, ib, value, fallback):
    """|B - A| = value."""
    ix = np.concatenate([ia, ib])

    def fn(z):
        d = z[ib] - z[ia]
        n = math.sqrt(float(d @ d))
        u = d / n if n > TINY else fallback
        return n - value, np.concatenate([-u, u])
    return ix, fn


def row_circle(ip, ic, ir, fallback):
    """|P - C| = r."""
    ix = np.concatenate([ip, ic, [ir]])

    def fn(z):
        d = z[ip] - z[ic]
        n = math.sqrt(float(d @ d))
        u = d / n if n > TINY else fallback
        return n - z[ir], np.concatenate([u, -u, [-1.0]])
    return ix, fn


def row_value(i, value):
    """z[i] = value (a radius)."""
    g = np.ones(1)
    return np.array([i]), lambda z: (z[i] - value, g)


def row_mid(ip, ia, ib, a):
    """(P - (A + B) / 2) . a = 0."""
    a = np.asarray(a, float)
    g = np.concatenate([a, -0.5 * a, -0.5 * a])
    return np.concatenate([ip, ia, ib]), lambda z: (float((z[ip] - 0.5 * (z[ia] + z[ib])) @ a), g)


def row_equal_len(a0, a1, b0, b1):
    """|A1 - A0| = |B1 - B0|."""
    ix = np.concatenate([a0, a1, b0, b1])

    def fn(z):
        ua, na = _dir(z, a0, a1)
        ub, nb = _dir(z, b0, b1)
        return na - nb, np.concatenate([-ua, ua, ub, -ub])
    return ix, fn


def row_sym_perp(ip, iq, ia, ib):
    """(Q - P) . u = 0, u along A -> B: P and Q lie square across the line."""
    ix = np.concatenate([ip, iq, ia, ib])

    def fn(z):
        u, n = _dir(z, ia, ib)
        w = z[iq] - z[ip]
        r = float(w @ u)
        h = (w - r * u) / n
        return r, np.concatenate([-u, u, -h, h])
    return ix, fn


def row_sym_mid(pl, ip, iq, ia, ib):
    """The middle of P and Q lies on the line A -> B."""
    ix = np.concatenate([ip, iq, ia, ib])

    def fn(z):
        u, n = _dir(z, ia, ib)
        w = 0.5 * (z[ip] + z[iq]) - z[ia]
        pu = pl.perp(u)
        s = float(pu @ w)
        h = (-pl.perp(w) - s * u) / n
        return s, np.concatenate([0.5 * pu, 0.5 * pu, -pu - h, h])
    return ix, fn


def row_diff(i, j):
    """z[i] = z[j] (equal radii)."""
    g = np.array([1.0, -1.0])
    return np.array([i, j]), lambda z: (z[i] - z[j], g)


def row_sin(pl, a0, a1, b0, b1):
    """The sine of the angle from A0A1 to B0B1 = 0 (parallel, in line)."""
    ix = np.concatenate([a0, a1, b0, b1])

    def fn(z):
        ua, na = _dir(z, a0, a1)
        ub, nb = _dir(z, b0, b1)
        s = pl.cross(ua, ub)
        ga = (-pl.perp(ub) - s * ua) / na
        gb = (pl.perp(ua) - s * ub) / nb
        return s, np.concatenate([-ga, ga, -gb, gb])
    return ix, fn


def row_cos(a0, a1, b0, b1):
    """The cosine of the angle between A0A1 and B0B1 = 0 (perpendicular)."""
    ix = np.concatenate([a0, a1, b0, b1])

    def fn(z):
        ua, na = _dir(z, a0, a1)
        ub, nb = _dir(z, b0, b1)
        c = float(ua @ ub)
        ga = (ub - c * ua) / na
        gb = (ua - c * ub) / nb
        return c, np.concatenate([-ga, ga, -gb, gb])
    return ix, fn


def row_angle(pl, a0, a1, b0, b1, alpha):
    """The angle from A0A1 round to B0B1 (radians, ex towards ey) = alpha."""
    ix = np.concatenate([a0, a1, b0, b1])

    def fn(z):
        ua, na = _dir(z, a0, a1)
        ub, nb = _dir(z, b0, b1)
        th = math.atan2(pl.cross(ua, ub), float(ua @ ub))
        ga = -pl.perp(ua) / na
        gb = pl.perp(ub) / nb
        return _wrap(th - alpha), np.concatenate([-ga, ga, -gb, gb])
    return ix, fn


def row_ptline(pl, ip, ia, ib, value=0.0, ir=None, side=0.0):
    """P's signed distance from the line A -> B (positive on its left)
    = value + side * z[ir]: a point on a line, a distance from it, a circle
    (centre P, radius z[ir]) touching it on the given side."""
    ix = np.concatenate([ip, ia, ib] + ([[ir]] if ir is not None else []))

    def fn(z):
        u, n = _dir(z, ia, ib)
        w = z[ip] - z[ia]
        pu = pl.perp(u)
        s = float(pu @ w)
        h = (-pl.perp(w) - s * u) / n
        if ir is None:
            return s - value, np.concatenate([pu, -pu - h, h])
        return s - value - side * z[ir], np.concatenate([pu, -pu - h, h, [-side]])
    return ix, fn


def row_tan_at(ip, ic, ia, ib):
    """(P - C) . u = 0: the radius at P is square to the line A -> B (a line
    touching a circle at a point P they share)."""
    ix = np.concatenate([ip, ic, ia, ib])

    def fn(z):
        u, n = _dir(z, ia, ib)
        w = z[ip] - z[ic]
        r = float(w @ u)
        h = (w - r * u) / n
        return r, np.concatenate([u, -u, -h, h])
    return ix, fn


def row_cc(ic1, ir1, ic2, ir2, s1, s2, fallback):
    """|C2 - C1| = s1 r1 + s2 r2: two circles touching, outside (1, 1) or one
    inside the other (1, -1: the second inside the first; -1, 1)."""
    ix = np.concatenate([ic1, ic2, [ir1, ir2]])

    def fn(z):
        d = z[ic2] - z[ic1]
        n = math.sqrt(float(d @ d))
        u = d / n if n > TINY else fallback
        return n - s1 * z[ir1] - s2 * z[ir2], np.concatenate([-u, u, [-s1, -s2]])
    return ix, fn


def _kappa(pl, a, b):
    """cross(a, b) / |a|^3 -- the bend a curve leaves a point with, a its
    first leg and b its second -- and its gradients by a and b."""
    n2 = float(a @ a)
    if n2 < TINY * TINY:
        raise Degenerate()
    n3 = n2 * math.sqrt(n2)
    cr = pl.cross(a, b)
    return cr / n3, -pl.perp(b) / n3 - 3.0 * cr * a / (n3 * n2), pl.perp(a) / n3


def row_curv(pl, i0, i1, i2, fac, ir=None, side=0.0, other=None):
    """The curvature a free-form curve leaves its end with (CVs P0, P1, P2
    inwards; fac: its degree, knot and weight factor) = 0 (a line), =
    side / z[ir] (an arc; side: its centre left (1) or right (-1) of the way
    in), or + the same of another curve's end (other = (j0, j1, j2, fac2),
    both ways in from the joint: a smooth joint has them cancel)."""
    ix = [i0, i1, i2] + ([[ir]] if ir is not None else []) + (list(other[:3]) if other is not None else [])
    ix = np.concatenate(ix)

    def fn(z):
        k, ga, gb = _kappa(pl, z[i1] - z[i0], z[i2] - z[i1])
        v, g = fac * k, [-fac * ga, fac * (ga - gb), fac * gb]
        if ir is not None:
            v -= side / z[ir]
            g.append([side / (z[ir] * z[ir])])
        if other is not None:
            j0, j1, j2, f2 = other
            k2, ha, hb = _kappa(pl, z[j1] - z[j0], z[j2] - z[j1])
            v += f2 * k2
            g += [-f2 * ha, f2 * (ha - hb), f2 * hb]
        return v, np.concatenate(g)
    return ix, fn


def row_similar(ip, ia, ib, M, e):
    """(P - A - M (B - A)) . e = 0: P keeps its place in the shape A, B span
    (M: the turn and stretch that takes B - A to P - A in the kept shape)."""
    e = np.asarray(e, float)
    Me = M.T @ e
    g = np.concatenate([e, -e + Me, -Me])
    return np.concatenate([ip, ia, ib]), lambda z: (float((z[ip] - z[ia] - M @ (z[ib] - z[ia])) @ e), g)


def row_arclen(pl, ic, is_, ie, ir, value):
    """r * sweep = value: an arc's length (counter-clockwise from S to E)."""
    ix = np.concatenate([ic, is_, ie, [ir]])

    def fn(z):
        a, b = z[is_] - z[ic], z[ie] - z[ic]
        na, nb = float(a @ a), float(b @ b)
        if na < TINY * TINY or nb < TINY * TINY:
            raise Degenerate()
        th = math.atan2(pl.cross(a, b), float(a @ b)) % (2.0 * math.pi)
        ga, gb = -pl.perp(a) / na, pl.perp(b) / nb
        r = z[ir]
        return r * th - value, np.concatenate([-r * (ga + gb), r * ga, r * gb, [th]])
    return ix, fn


def _knots(n, order, bezier):
    """Blender's knots of an open spline with Endpoint on (n points)."""
    rep = max(1, order - 1) if bezier else 1
    U, cur, r = [], 0.0, order
    for _ in range(n):
        U.append(cur)
        r -= 1
        if r == 0:
            cur += 1.0
            r = rep
    return U + [cur] * order


def _all_knots(n, order, cyclic, endpoint, bezier):
    """Blender's knots of a NURBS spline of n points (as geom.blender_knots)."""
    rep = order - 1 if bezier else 1
    head = (order - (1 if cyclic else 0)) if endpoint else (min(2, rep) if bezier else 1)
    tail = 2 * order - 1 if cyclic else (order if endpoint else 0)
    count = n + order + (order - 1 if cyclic else 0)
    U, r, cur = [0.0] * count, head, 0.0
    off = 1 if (endpoint and cyclic) else 0
    if off:
        cur += 1.0
    for i in range(off, count - tail):
        U[i] = cur
        r -= 1
        if r == 0:
            cur += 1.0
            r = rep
    for i in range(tail):
        U[count - tail + i] = cur + (U[i] - U[0])
    return U


def _ders(U, p, s, t, nd):
    """The p + 1 B-spline basis functions of span s at t and their first nd
    derivatives (The NURBS Book, A2.3)."""
    ndu = np.zeros((p + 1, p + 1))
    ndu[0, 0] = 1.0
    left, right = np.zeros(p + 1), np.zeros(p + 1)
    for j in range(1, p + 1):
        left[j], right[j] = t - U[s + 1 - j], U[s + j] - t
        saved = 0.0
        for r in range(j):
            ndu[j, r] = right[r + 1] + left[j - r]
            temp = ndu[r, j - 1] / ndu[j, r]
            ndu[r, j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j, j] = saved
    out = np.zeros((nd + 1, p + 1))
    out[0] = ndu[:, p]
    a = np.zeros((2, p + 1))
    for r in range(p + 1):
        s1, s2 = 0, 1
        a[0, 0] = 1.0
        for k in range(1, min(nd, p) + 1):
            d, rk, pk = 0.0, r - k, p - k
            if r >= k:
                a[s2, 0] = a[s1, 0] / ndu[pk + 1, rk]
                d = a[s2, 0] * ndu[rk, pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = k - 1 if r - 1 <= pk else p - r
            for j in range(j1, j2 + 1):
                a[s2, j] = (a[s1, j] - a[s1, j - 1]) / ndu[pk + 1, rk + j]
                d += a[s2, j] * ndu[rk + j, pk]
            if r <= pk:
                a[s2, k] = -a[s1, k - 1] / ndu[pk + 1, r]
                d += a[s2, k] * ndu[r, pk]
            out[k, r] = d
            s1, s2 = s2, s1
    f = p
    for k in range(1, min(nd, p) + 1):
        out[k] *= f
        f *= p - k
    return out


_GAUSS = np.polynomial.legendre.leggauss(8)
_BASES = {}             # layout -> Basis (pure numbers: nothing of a scene)


class Basis:
    """A free-form curve as a matrix: its weights and knots are constants,
    so its point (and each derivative) at t is rows(t) @ CVs."""

    def __init__(self, n, order, cyclic=False, endpoint=True, bezier=False, weights=None):
        order = max(2, min(int(order), n))
        self.n, self.p, self.cyclic = n, order - 1, bool(cyclic)
        self.U = np.array(_all_knots(n, order, cyclic, endpoint, bezier), float)
        self.m = n + (order - 1 if cyclic else 0)
        self.idx = np.arange(self.m) % n
        self.w = np.asarray(weights if weights is not None else np.ones(n), float)[self.idx]
        self.t0, self.t1 = float(self.U[self.p]), float(self.U[self.m])
        if not self.t1 > self.t0:
            raise SketchError("the curve has no span")
        ks = [k for k in range(self.p, self.m) if self.U[k + 1] > self.U[k]]
        self.spans = [(float(self.U[k]), float(self.U[k + 1])) for k in ks]
        self._samples = self._gauss = self._slopes = self._bends = None
        self._at = {}

    def rows(self, t, nd=0):
        """[basis, 1st, .. nd-th derivative] at t, each over the n CVs."""
        U, p, m = self.U, self.p, self.m
        t = min(max(float(t), self.t0), self.t1)
        s = int(np.searchsorted(U, t, side="right")) - 1
        s = min(max(s, p), m - 1)
        while s > p and U[s + 1] <= U[s]:
            s -= 1
        N = _ders(U, p, s, t, nd)
        w = self.w[s - p:s + 1]
        A = N * w
        W = A.sum(axis=1)
        R = []
        for k in range(nd + 1):                         # (the quotient rule, The NURBS Book eq. 4.8)
            r = A[k].copy()
            for j in range(k):
                r -= math.comb(k, j) * R[j] * W[k - j]
            R.append(r / W[0])
        out = []
        for r in R:
            v = np.zeros(self.n)
            np.add.at(v, self.idx[s - p:s + 1], r)
            out.append(v)
        return out

    def gauss(self):
        """(weights, the 1st-derivative rows) at 8 Gauss points per span: the
        curve's length is weights @ |rows @ CVs|."""
        if self._gauss is None:
            g, D = [], []
            for a, b in self.spans:
                for x, wt in zip(*_GAUSS):
                    g.append(0.5 * (b - a) * wt)
                    D.append(self.rows(0.5 * (a + b) + 0.5 * (b - a) * x, 1)[1])
            self._gauss = (np.array(g), np.array(D))
        return self._gauss

    def samples(self):
        if self._samples is None:
            ts = np.concatenate([np.linspace(a, b, 9)[:-1] for a, b in self.spans] + [[self.t1]])
            self._samples = (ts, np.array([self.rows(t)[0] for t in ts]))
        return self._samples

    def slopes(self):
        """The 1st-derivative rows at samples()' parameters."""
        if self._slopes is None:
            self._slopes = np.array([self.rows(t, 1)[1] for t in self.samples()[0]])
        return self._slopes

    def bends(self):
        """The 2nd-derivative rows at samples()' parameters."""
        if self._bends is None:
            self._bends = np.array([self.rows(t, 2)[2] for t in self.samples()[0]])
        return self._bends

    def crossings(self, gs):
        """[(a, b, about where)] between the samples where gs (a function's
        values at samples()) changes sign, or is zero."""
        ts = self.samples()[0]
        sg = np.sign(gs)
        out = [(float(ts[k]), float(ts[k]), float(ts[k])) for k in np.nonzero(sg == 0.0)[0]]
        for k in np.nonzero(sg[:-1] * sg[1:] < 0.0)[0]:
            a, b, ga, gb = float(ts[k]), float(ts[k + 1]), abs(float(gs[k])), abs(float(gs[k + 1]))
            out.append((a, b, a + (b - a) * ga / (ga + gb)))
        return out

    def root(self, g, a, b):
        """Where g(t) -> (value, slope) is zero between a and b (it changes sign there)."""
        if b <= a:
            return a
        ga, span = g(a)[0], self.t1 - self.t0
        t = 0.5 * (a + b)
        for _ in range(80):
            v, dv = g(t)
            if v == 0.0:
                break
            if (v < 0.0) == (ga < 0.0):
                a = t
            else:
                b = t
            t2 = t - v / dv if dv != 0.0 else a
            if not a < t2 < b:
                t2 = 0.5 * (a + b)
            done = abs(t2 - t) <= 1e-15 * span or b - a <= 1e-15 * span
            t = t2
            if done:
                break
        return t

    def stationary(self, gs, g, hint):
        """(t, found): the zero of g nearest the parameter `hint` (gs: g at
        samples()). Not found -- g keeps its sign --: the open curve's end
        nearest hint, found when g all but vanishes there (gs is scaled to
        about 1)."""
        cr = self.crossings(gs)
        span = self.t1 - self.t0
        if not cr:
            end = self.t0 if hint - self.t0 <= self.t1 - hint else self.t1
            return end, abs(float(gs[0 if end == self.t0 else -1])) <= 1e-9
        far = (lambda t: min(abs(t - hint), span - abs(t - hint))) if self.cyclic else (lambda t: abs(t - hint))
        a, b, _ = min(cr, key=lambda c: far(c[2]))
        return self.root(g, a, b), True

    def nearest(self, P, q):
        """The parameter whose point is nearest q (P: the CVs, n x 2): the
        nearest of 8 samples a span, then Newton on (C - q) . C' = 0 kept
        between that sample's neighbours (bisection where Newton leaves)."""
        ts, B = self.samples()
        d = B @ P - q
        k = int(np.argmin((d * d).sum(axis=1)))
        span = self.t1 - self.t0
        last = len(ts) - 1
        if self.cyclic:
            k = k % last                                # (the first and last sample are one point)
            a, b = (ts[k - 1] if k > 0 else ts[last - 1] - span), ts[k + 1]
            wrap = lambda t: self.t0 + (t - self.t0) % span
        else:
            a, b = ts[max(k - 1, 0)], ts[min(k + 1, last)]
            wrap = lambda t: t

        def f(t):
            R0, R1, R2 = self.rows(wrap(t), 2)
            C, T = R0 @ P, R1 @ P
            return float((C - q) @ T), float(T @ T + (C - q) @ (R2 @ P))
        t = float(ts[k])
        fa, fb = f(a)[0], f(b)[0]
        if fa >= 0.0:                                   # an open curve's start is the nearest
            return wrap(a)
        if fb <= 0.0:
            return wrap(b)
        for _ in range(60):
            v, dv = f(t)
            if v < 0.0:
                a = t
            else:
                b = t
            t2 = t - v / dv if dv > 0.0 else a - 1.0
            if not a < t2 < b:
                t2 = 0.5 * (a + b)
            if abs(t2 - t) <= 1e-15 * span or b - a <= 1e-15 * span:
                t = t2
                break
            t = t2
        return wrap(t)


def row_on_spline(pl, ip, cv, basis):
    """P on a free-form curve (cv: its CVs' indices, n x 2): P's distance
    from the curve, across it, = 0. Past an open curve's end the curve runs
    on straight."""
    ix = np.concatenate([ip, cv.ravel()])

    def fn(z):
        P, q = z[cv], z[ip]
        R0, R1 = basis.rows(basis.nearest(P, q), 1)
        C, T = R0 @ P, R1 @ P
        nT = float(np.linalg.norm(T))
        if nT < TINY:
            raise Degenerate()
        n = pl.perp(T) / nT
        return float(n @ (q - C)), np.concatenate([n, -np.outer(R0, n).ravel()])
    return ix, fn


def _spline_at(basis, P, q, nd):
    """A free-form curve at its point nearest q: (t, the rows there up to
    the nd-th derivative, dt/dq, dt/dCVs) -- how the place moves along the
    curve with q and with the CVs (none at an open curve's end)."""
    key = (q.tobytes(), P.tobytes())                    # (a Tangent and a Curvature row ask for the same place)
    hit = basis._at.get(key)
    if hit is not None:
        return hit
    t = basis.nearest(P, q)
    R = basis.rows(t, 3)
    if not basis.cyclic and (t <= basis.t0 or t >= basis.t1):
        out = t, R, np.zeros(len(q)), np.zeros(P.shape)
    else:
        C, T, C2 = R[0] @ P, R[1] @ P, R[2] @ P
        gt = float(T @ T + (C - q) @ C2)
        if gt < TINY:
            raise Degenerate()
        out = t, R, T / gt, -(np.outer(R[0], T) + np.outer(R[1], C - q)) / gt
    if len(basis._at) >= 8:
        basis._at.clear()
    basis._at[key] = out
    return out


# directions: (ix, fn), fn(z) -> (the direction, its Jacobian along ix)

def dir_line(ia, ib):
    """B - A."""
    E = np.eye(len(ia))
    J = np.hstack([-E, E])
    return np.concatenate([ia, ib]), lambda z: (z[ib] - z[ia], J)


def dir_round(pl, ip, ic):
    """The way a circle about C runs at P."""
    M = np.outer(pl.ey, pl.ex) - np.outer(pl.ex, pl.ey)
    J = np.hstack([M, -M])
    return np.concatenate([ip, ic]), lambda z: (M @ (z[ip] - z[ic]), J)


def dir_spline(ip, cv, basis):
    """A free-form curve's tangent at its point nearest P."""
    def fn(z):
        P, q = z[cv], z[ip]
        t, R, dq, dQ = _spline_at(basis, P, q, 2)
        C2, d = R[2] @ P, len(q)
        JQ = R[1][None, :, None] * np.eye(d)[:, None, :] + C2[:, None, None] * dQ[None, :, :]
        return R[1] @ P, np.hstack([np.outer(C2, dq), JQ.reshape(d, -1)])
    return np.concatenate([ip, cv.ravel()]), fn


def row_sin_dirs(pl, A, B):
    """The sine of the angle between two directions = 0."""
    (ixa, fa), (ixb, fb) = A, B

    def fn(z):
        (a, Ja), (b, Jb) = fa(z), fb(z)
        na, nb = math.sqrt(float(a @ a)), math.sqrt(float(b @ b))
        if na < TINY or nb < TINY:
            raise Degenerate()
        s = pl.cross(a, b) / (na * nb)
        ga = -pl.perp(b) / (na * nb) - s * a / (na * na)
        gb = pl.perp(a) / (na * nb) - s * b / (nb * nb)
        return s, np.concatenate([ga @ Ja, gb @ Jb])
    return np.concatenate([ixa, ixb]), fn


# curvatures: (ix, fn), fn(z) -> (signed curvature, its gradient along ix)

def kap_end(pl, i0, i1, i2, fac):
    """The curvature a free-form curve leaves its end with (see row_curv)."""
    def fn(z):
        k, ga, gb = _kappa(pl, z[i1] - z[i0], z[i2] - z[i1])
        return fac * k, np.concatenate([-fac * ga, fac * (ga - gb), fac * gb])
    return np.concatenate([i0, i1, i2]), fn


def kap_spline(pl, ip, cv, basis):
    """A free-form curve's curvature at its point nearest P (signed along its parameter)."""
    def fn(z):
        P, q = z[cv], z[ip]
        t, R, dq, dQ = _spline_at(basis, P, q, 3)
        a, b = R[1] @ P, R[2] @ P
        k, ga, gb = _kappa(pl, a, b)
        kt = float(ga @ b + gb @ (R[3] @ P))            # along the curve
        return k, np.concatenate([kt * dq, (np.outer(R[1], ga) + np.outer(R[2], gb) + kt * dQ).ravel()])
    return np.concatenate([ip, cv.ravel()]), fn


def row_kappa(A, B, s):
    """Curvature A = s * curvature B."""
    (ixa, fa), (ixb, fb) = A, B

    def fn(z):
        (ka, ga), (kb, gb) = fa(z), fb(z)
        return ka - s * kb, np.concatenate([ga, -s * gb])
    return np.concatenate([ixa, ixb]), fn


def row_osculate(pl, ip, ic, cv, basis):
    """C is the centre of a free-form curve's curvature at its point nearest
    P, as far as across the curve goes: curvature * (C - P across the curve)
    = 1. With the circle's radius at P square to the curve (row_sin_dirs)
    the circle about C through P is the curve's circle of curvature there."""
    (_, fk), (_, ft) = kap_spline(pl, ip, cv, basis), dir_spline(ip, cv, basis)
    d = len(ip)

    def fn(z):
        (k, gk), (T, JT) = fk(z), ft(z)
        w = z[ic] - z[ip]
        nT = math.sqrt(float(T @ T))
        if nT < TINY:
            raise Degenerate()
        c = pl.cross(T, w) / nT
        gT = -pl.perp(w) / nT - c * T / (nT * nT)
        gw = pl.perp(T) / nT
        g = c * gk + k * (gT @ JT)
        g[:d] -= k * gw
        return k * c - 1.0, np.concatenate([g, k * gw])
    return np.concatenate([ip, cv.ravel(), ic]), fn


def row_never():
    """A row that can't hold: a relation that lost what it stood on."""
    return np.zeros(0, dtype=np.intp), lambda z: (1.0, np.zeros(0))


def row_tan_line_spline(pl, ia, ib, cv, basis, st):
    """The line A -> B touches a free-form curve in its middle: the curve's
    point where it runs along the line -- of several the one nearest the
    parameter st[0] -- is on the line. fn.locate(z) -> (that parameter,
    found); not found: the curve runs along the line nowhere, and the row is
    its end's distance from the line."""
    def locate(z):
        u, _ = _dir(z, ia, ib)
        pu, P = pl.perp(u), z[cv]
        T = basis.slopes() @ P
        gs = (T @ pu) / max(float(np.abs(T).max()), TINY)

        def g(t):
            _, R1, R2 = basis.rows(t, 2)
            return float(pu @ (R1 @ P)), float(pu @ (R2 @ P))
        return basis.stationary(gs, g, st[0])

    def fn(z):
        u, n = _dir(z, ia, ib)
        pu = pl.perp(u)
        R0 = basis.rows(locate(z)[0])[0]
        w = R0 @ z[cv] - z[ia]
        s = float(pu @ w)
        h = (-pl.perp(w) - s * u) / n
        return s, np.concatenate([-pu - h, h, np.outer(R0, pu).ravel()])
    fn.locate = locate
    return np.concatenate([ia, ib, cv.ravel()]), fn


def row_tan_round_spline(ic, ir, cv, basis, st, fallback):
    """A circle (centre C, radius z[ir]) touches a free-form curve in its
    middle: the curve's point where its distance from C stops changing --
    the one nearest the parameter st[0] -- is one radius from C. fn.locate
    as row_tan_line_spline's."""
    def locate(z):
        P, C0 = z[cv], z[ic]
        ts, B = basis.samples()
        d, T = B @ P - C0, basis.slopes() @ P
        gs = (d * T).sum(axis=1) / max(float(np.abs(d).max()) * float(np.abs(T).max()), TINY)

        def g(t):
            R0, R1, R2 = basis.rows(t, 2)
            w, T1 = R0 @ P - C0, R1 @ P
            return float(w @ T1), float(T1 @ T1 + w @ (R2 @ P))
        return basis.stationary(gs, g, st[0])

    def fn(z):
        R0 = basis.rows(locate(z)[0])[0]
        w = R0 @ z[cv] - z[ic]
        n = math.sqrt(float(w @ w))
        e = w / n if n > TINY else fallback
        return n - z[ir], np.concatenate([-e, [-1.0], np.outer(R0, e).ravel()])
    fn.locate = locate
    return np.concatenate([ic, [ir], cv.ravel()]), fn


def _touch_pair(pl, ba, P, bb, Q, s, t):
    """Where two free-form curves (bases ba, bb; CVs P, Q) run side by side:
    the parameters (s, t) with A'(s) along B'(t) and A(s) - B(t) square to
    both, by Newton from (s, t). ((s, t), found)."""
    wrap = lambda b, x: b.t0 + (x - b.t0) % (b.t1 - b.t0) if b.cyclic else min(max(x, b.t0), b.t1)
    s, t = wrap(ba, s), wrap(bb, t)
    for _ in range(40):
        (a0, a1, a2), (b0, b1, b2) = (r @ P for r in ba.rows(s, 2)), (r @ Q for r in bb.rows(t, 2))
        w = a0 - b0
        na, nb = math.sqrt(float(a1 @ a1)), math.sqrt(float(b1 @ b1))
        if na < TINY or nb < TINY:
            raise Degenerate()
        f = np.array([pl.cross(a1, b1) / (na * nb), float(w @ a1) / na])
        if abs(f[0]) <= 1e-13 and abs(f[1]) <= 1e-13:
            return (s, t), True
        J = np.array([[pl.cross(a2, b1) / (na * nb), pl.cross(a1, b2) / (na * nb)],
                      [float(a1 @ a1 + w @ a2) / na, -float(b1 @ a1) / na]])
        try:
            d = np.linalg.solve(J, -f)
        except np.linalg.LinAlgError:
            break
        k = min(1.0, 0.25 * (ba.t1 - ba.t0) / max(abs(d[0]), TINY), 0.25 * (bb.t1 - bb.t0) / max(abs(d[1]), TINY))
        s2, t2 = wrap(ba, s + k * d[0]), wrap(bb, t + k * d[1])
        if s2 == s and t2 == t:
            break                                       # (held at an open curve's end)
        s, t = s2, t2
    return (s, t), False


def row_tan_splines(pl, cva, ba, cvb, bb, st):
    """Two free-form curves touch in their middles: where they run side by
    side -- the pair of parameters nearest st -- there is no gap between
    them. (The gap, measured across B there, does not change with the two
    parameters to first order: its gradient is the two points' alone.)
    fn.locate(z) -> ((s, t), found)."""
    def locate(z):
        return _touch_pair(pl, ba, z[cva], bb, z[cvb], st[0], st[1])

    def fn(z):
        (s, t), _ = locate(z)
        Ra, (Rb, Rb1) = ba.rows(s)[0], bb.rows(t, 1)
        T = Rb1 @ z[cvb]
        nT = math.sqrt(float(T @ T))
        if nT < TINY:
            raise Degenerate()
        pn = pl.perp(T) / nT
        return float(pn @ (Ra @ z[cva] - Rb @ z[cvb])), np.concatenate([np.outer(Ra, pn).ravel(), -np.outer(Rb, pn).ravel()])
    fn.locate = locate
    return np.concatenate([cva.ravel(), cvb.ravel()]), fn


def _bent_at(pl, basis, P, k0, hint):
    """Where a free-form curve has the curvature k0 -- of several places the
    one nearest the parameter hint: (t, found, the rows there up to the 3rd
    derivative, d curvature / dt, d curvature / d CVs)."""
    T, B = basis.slopes() @ P, basis.bends() @ P
    n2 = np.maximum((T * T).sum(axis=1), TINY * TINY)
    ks = np.array([pl.cross(a, b) for a, b in zip(T, B)]) / (n2 * np.sqrt(n2)) - k0
    top = max(float(np.abs(ks).max()), abs(k0), TINY)

    def g(t):
        R = basis.rows(t, 3)
        k, ga, gb = _kappa(pl, R[1] @ P, R[2] @ P)
        return (k - k0) / top, float(ga @ (R[2] @ P) + gb @ (R[3] @ P)) / top
    t, found = basis.stationary(ks / top, g, hint)
    R = basis.rows(t, 3)
    k, ga, gb = _kappa(pl, R[1] @ P, R[2] @ P)
    return t, found, R, float(ga @ (R[2] @ P) + gb @ (R[3] @ P)), np.outer(R[1], ga) + np.outer(R[2], gb)


def rows_curv_line_spline(pl, ia, ib, cv, basis, st):
    """The line A -> B lies along a free-form curve where the curve has no
    curvature (an inflection; of several the one nearest the parameter
    st[0]): that point is on the line, and the curve runs along the line
    there. Two rows; each has .locate(z) -> (the parameter, found)."""
    def at(z):
        P = z[cv]
        t, found, R, kt, kP = _bent_at(pl, basis, P, 0.0, st[0])
        if abs(kt) < TINY:
            raise Degenerate()
        return t, R, -kP / kt                           # (how the inflection moves along the curve with the CVs)

    def locate(z):
        t, found = _bent_at(pl, basis, z[cv], 0.0, st[0])[:2]
        return t, found

    def on(z):
        t, R, tP = at(z)
        u, n = _dir(z, ia, ib)
        pu = pl.perp(u)
        w = R[0] @ z[cv] - z[ia]
        v = float(pu @ w)
        h = (-pl.perp(w) - v * u) / n
        return v, np.concatenate([-pu - h, h, (np.outer(R[0], pu) + float(pu @ (R[1] @ z[cv])) * tP).ravel()])

    def along(z):
        t, R, tP = at(z)
        a, b = z[ib] - z[ia], R[1] @ z[cv]
        na, nb = math.sqrt(float(a @ a)), math.sqrt(float(b @ b))
        if na < TINY or nb < TINY:
            raise Degenerate()
        v = pl.cross(a, b) / (na * nb)
        ga = -pl.perp(b) / (na * nb) - v * a / (na * na)
        gb = pl.perp(a) / (na * nb) - v * b / (nb * nb)
        return v, np.concatenate([-ga, ga, (np.outer(R[1], gb) + float(gb @ (R[2] @ z[cv])) * tP).ravel()])
    on.locate = along.locate = locate
    ix = np.concatenate([ia, ib, cv.ravel()])
    return (ix, on), (ix, along)


def rows_curv_round_spline(pl, ic, ir, cv, basis, st, side):
    """A circle (centre C, radius z[ir]) is a free-form curve's circle of
    curvature somewhere along it: where the curve's curvature is side /
    radius (side: the centre left (1) or right (-1) of the curve's way; of
    several places the one nearest the parameter st[0]), C is one radius
    across the curve, and not along it. Two rows, as rows_curv_line_spline."""
    def at(z):
        P, r = z[cv], float(z[ir])
        if r < TINY:
            raise Degenerate()
        t, found, R, kt, kP = _bent_at(pl, basis, P, side / r, st[0])
        if abs(kt) < TINY:
            raise Degenerate()
        return t, R, -kP / kt, -(side / (r * r)) / kt   # (the place moves with the CVs, and with the radius)

    def locate(z):
        r = float(z[ir])
        if r < TINY:
            raise Degenerate()
        t, found = _bent_at(pl, basis, z[cv], side / r, st[0])[:2]
        return t, found

    def frame(z):
        t, R, tP, tr = at(z)
        P = z[cv]
        T, T2 = R[1] @ P, R[2] @ P
        nT = math.sqrt(float(T @ T))
        if nT < TINY:
            raise Degenerate()
        return R, tP, tr, T, T2, nT, z[ic] - R[0] @ P

    def across(z):
        R, tP, tr, T, T2, nT, w = frame(z)
        c = pl.cross(T, w) / nT
        gT = -pl.perp(w) / nT - c * T / (nT * nT)
        gw = pl.perp(T) / nT
        ds = float(gT @ T2)                             # (gw . -T is nothing)
        return c - side * z[ir], np.concatenate([gw, [-side + ds * tr],
                                                 (np.outer(R[1], gT) - np.outer(R[0], gw) + ds * tP).ravel()])

    def along(z):
        R, tP, tr, T, T2, nT, w = frame(z)
        c = float(T @ w) / nT
        gT = (w - c * T / nT) / nT
        gw = T / nT
        ds = float(gT @ T2) - nT
        return c, np.concatenate([gw, [ds * tr], (np.outer(R[1], gT) - np.outer(R[0], gw) + ds * tP).ravel()])
    across.locate = along.locate = locate
    ix = np.concatenate([ic, [ir], cv.ravel()])
    return (ix, across), (ix, along)


def _kiss_h(pl, ba, P, bb, Q, sense):
    """h(s) -> (curvature of A at s - sense * curvature of B at its point
    nearest A(s), the slope of that along A)."""
    def h(s):
        Ra = ba.rows(s, 3)
        a1, a2 = Ra[1] @ P, Ra[2] @ P
        t, Rb, dq, _ = _spline_at(bb, Q, Ra[0] @ P, 3)
        b1, b2 = Rb[1] @ Q, Rb[2] @ Q
        ka, gaa, gba = _kappa(pl, a1, a2)
        kb, gab, gbb = _kappa(pl, b1, b2)
        return (ka - sense * kb,
                float(gaa @ a2 + gba @ (Ra[3] @ P)) - sense * float(gab @ b2 + gbb @ (Rb[3] @ Q)) * float(dq @ a1))
    return h


def rows_kiss(pl, cva, ba, cvb, bb, i_s, i_t, sense):
    """Two free-form curves are curvature continuous with each other in
    their middles (they kiss) at A(s) = B(t), the two parameters unknowns
    of the system themselves (z[i_s], z[i_t]): where curves kiss, the
    places they run side by side are no single ones any more, so the place
    can't be found from the curves each time as a Tangent's is. Four rows:
    the same point (2), the same direction, curvature A = sense * B."""
    memo = {}
    wrap = lambda bs, x: bs.t0 + (x - bs.t0) % (bs.t1 - bs.t0) if bs.cyclic else min(max(x, bs.t0), bs.t1)

    def at(z):
        P, Q, u, v = z[cva], z[cvb], float(z[i_s]), float(z[i_t])
        key = (u, v, P.tobytes(), Q.tobytes())
        if key not in memo:
            if len(memo) >= 4:
                memo.clear()
            Ra, Rb = ba.rows(wrap(ba, u), 3), bb.rows(wrap(bb, v), 3)
            memo[key] = (Ra, Rb, [r @ P for r in Ra], [r @ Q for r in Rb])
        return memo[key]

    def same(e):
        def fn(z):
            Ra, Rb, A, B = at(z)
            return float(e @ (A[0] - B[0])), np.concatenate([[float(e @ A[1]), -float(e @ B[1])],
                                                           np.outer(Ra[0], e).ravel(), -np.outer(Rb[0], e).ravel()])
        return fn

    def along(z):
        Ra, Rb, A, B = at(z)
        na, nb = math.sqrt(float(A[1] @ A[1])), math.sqrt(float(B[1] @ B[1]))
        if na < TINY or nb < TINY:
            raise Degenerate()
        r = pl.cross(A[1], B[1]) / (na * nb)
        ga, gb = -pl.perp(B[1]) / (na * nb) - r * A[1] / (na * na), pl.perp(A[1]) / (na * nb) - r * B[1] / (nb * nb)
        return r, np.concatenate([[float(ga @ A[2]), float(gb @ B[2])], np.outer(Ra[1], ga).ravel(), np.outer(Rb[1], gb).ravel()])

    def bend(z):
        Ra, Rb, A, B = at(z)
        ka, gaa, gba = _kappa(pl, A[1], A[2])
        kb, gab, gbb = _kappa(pl, B[1], B[2])
        return ka - sense * kb, np.concatenate([
            [float(gaa @ A[2] + gba @ A[3]), -sense * float(gab @ B[2] + gbb @ B[3])],
            (np.outer(Ra[1], gaa) + np.outer(Ra[2], gba)).ravel(), -sense * (np.outer(Rb[1], gab) + np.outer(Rb[2], gbb)).ravel()])
    ix = np.concatenate([[i_s, i_t], cva.ravel(), cvb.ravel()])
    return (ix, same(pl.ex)), (ix, same(pl.ey)), (ix, along), (ix, bend)


def row_spline_len(cv, g, D, value):
    """A free-form curve's length = value (g, D: Basis.gauss())."""
    def fn(z):
        T = D @ z[cv]
        L = np.linalg.norm(T, axis=1)
        if float(L.min()) < TINY:
            raise Degenerate()
        return float(g @ L) - value, (D.T @ (T * (g / L)[:, None])).ravel()
    return cv.ravel(), fn


def row_spline_radius(pl, cv, r1, r2, sign, value):
    """A free-form curve's radius of curvature at one parameter = value
    (r1, r2: its 1st and 2nd derivative rows there; sign: which way it bends)."""
    def fn(z):
        P = z[cv]
        k, ga, gb = _kappa(pl, r1 @ P, r2 @ P)
        return sign * k * value - 1.0, sign * value * (np.outer(r1, ga) + np.outer(r2, gb)).ravel()
    return cv.ravel(), fn


# --------------------------------------------------------------------------
# The core
# --------------------------------------------------------------------------

class _Row:
    __slots__ = ("key", "rel", "ix", "fn")

    def __init__(self, key, rel, ix, fn):
        self.key, self.rel, self.ix, self.fn = key, rel, np.asarray(ix, dtype=np.intp), fn


class _Factor:
    """The rows of A, orthogonalised one after another in the order given:
    A[indep].T = Q R. A row whose remainder after the earlier ones is below
    RANK_TOL of its length is dependent: dep = [(row, coefficients on Q's
    columns so far)]."""

    def __init__(self, A, tol=RANK_TOL):
        m, n = A.shape
        kmax = min(m, n)
        Q = np.zeros((n, kmax))
        R = np.zeros((kmax, kmax))
        self.norm = np.sqrt(np.einsum("ij,ij->i", A, A))
        indep, dep, k = [], [], 0
        for i in range(m):
            na = self.norm[i]
            if na <= 1e-300:
                dep.append((i, np.zeros(k)))
                continue
            v = A[i] / na
            c = np.zeros(k)
            if k:
                Qk = Q[:, :k]
                c = Qk.T @ v
                v = v - Qk @ c
                c2 = Qk.T @ v               # twice: as orthogonal as Householder
                v = v - Qk @ c2
                c = c + c2
            nv = math.sqrt(float(v @ v))
            if nv <= tol or k == kmax:
                dep.append((i, c))
                continue
            Q[:, k] = v / nv
            R[:k, k] = c * na
            R[k, k] = nv * na
            indep.append(i)
            k += 1
        self.indep, self.dep, self.rank = indep, dep, k
        self.Q, self.R = Q[:, :k], R[:k, :k]

    def least_norm(self, b):
        """The shortest x with A[indep] x = b."""
        return self.Q @ np.linalg.solve(self.R.T, b)

    def group(self, c):
        """The independent rows (positions in indep) a dependent row with
        coefficients c leans on."""
        k = len(c)
        if k == 0:
            return []
        w = np.abs(np.linalg.solve(self.R[:k, :k], c)) * self.norm[self.indep[:k]]
        top = float(w.max())
        return [j for j in range(k) if w[j] > GROUP_TOL * max(top, 1.0)]

    def free(self):
        """Per column: how much of it the rows leave free (0 fixed, 1 untouched)."""
        return 1.0 - np.einsum("ij,ij->i", self.Q, self.Q)


class System:
    """z: the state vector; its first n entries are unknowns, the rest constants."""

    def __init__(self, z, n):
        self.z = np.array(z, float)
        self.n = int(n)
        self.rows, self.guards = [], []

    def row(self, key, rel, row):
        """key: the row's priority (sorted; earlier rows win a conflict), rel:
        what to report it as, row: (ix, fn) of a row_* function."""
        self.rows.append(_Row(key, rel, row[0], row[1]))

    def guard(self, ix, fn):
        """fn(z_before, z_after) -> False when the sub-step flipped something."""
        self.guards.append((np.asarray(ix, dtype=np.intp), fn))

    # ----- pieces ---------------------------------------------------------

    def _pieces(self):
        n = self.n
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        const, used = [], np.zeros(n, bool)
        for row in self.rows:
            u = row.ix[row.ix < n]
            if len(u) == 0:
                const.append(row)
                continue
            used[u] = True
            a = find(int(u[0]))
            for b in u[1:]:
                b = find(int(b))
                if b != a:
                    parent[max(a, b)] = min(a, b)
                    a = min(a, b)
        pieces = {}
        for c in np.flatnonzero(used):
            pieces.setdefault(find(int(c)), {"cols": [], "rows": [], "guards": []})["cols"].append(int(c))
        for row in self.rows:
            u = row.ix[row.ix < n]
            if len(u):
                pieces[find(int(u[0]))]["rows"].append(row)
        for ix, fn in self.guards:
            u = ix[ix < n]
            if len(u) and used[u[0]]:
                pieces[find(int(u[0]))]["guards"].append(fn)
        out = []
        for root in sorted(pieces):
            p = pieces[root]
            p["cols"] = np.array(p["cols"], dtype=np.intp)
            p["rows"].sort(key=lambda r: r.key)
            local = np.full(len(self.z), -1, dtype=np.intp)
            local[p["cols"]] = np.arange(len(p["cols"]))
            p["lc"] = []
            for row in p["rows"]:
                c = local[row.ix]
                p["lc"].append((c[c >= 0], c >= 0))
            out.append(p)
        return out, const, used

    # ----- evaluation -----------------------------------------------------

    @staticmethod
    def _res(z, rows):
        return np.array([row.fn(z)[0] for row in rows], float)

    @staticmethod
    def _eval(z, p):
        rows = p["rows"]
        r = np.empty(len(rows))
        J = np.zeros((len(rows), len(p["cols"])))
        for i, row in enumerate(rows):
            r[i], g = row.fn(z)
            c, keep = p["lc"][i]
            np.add.at(J[i], c, g[keep])
        return r, J

    # ----- Newton ---------------------------------------------------------

    def _newton(self, z, p, shift, scale):
        """Solve rows(z) = shift from z. (solved, z, iterations)."""
        cols = p["cols"]
        for it in range(MAX_IT):
            try:
                r, J = self._eval(z, p)
            except Degenerate:
                return False, z, it
            f = r - shift
            fac = _Factor(J * scale)
            ind = fac.indep
            if not ind:
                return True, z, it
            fi = f[ind]
            err = float(np.abs(fi).max())
            dx = scale * fac.least_norm(-fi)
            if err <= TOL:
                if err > 0.0:                   # one more step is free: from 1e-11 to rounding
                    zz = z.copy()
                    zz[cols] += dx
                    try:
                        if float(np.abs((self._res(zz, p["rows"]) - shift)[ind]).max()) < err:
                            z = zz
                    except Degenerate:
                        pass
                return True, z, it
            top = float(np.abs(dx).max())
            if top > STEP_MAX:
                dx *= STEP_MAX / top
            e2, lam, z2 = float(fi @ fi), 1.0, None
            for _ in range(12):
                zz = z.copy()
                zz[cols] += lam * dx
                try:
                    f2 = (self._res(zz, p["rows"]) - shift)[ind]
                except Degenerate:
                    lam *= 0.5
                    continue
                if float(f2 @ f2) < e2:
                    z2 = zz
                    break
                lam *= 0.5
            if z2 is None:
                return err <= STALL_TOL, z, it + 1
            z = z2
        return False, z, MAX_IT

    def _path(self, p, drag, weight):
        """Follow the piece from its state to the solved one in sub-steps:
        rows = (1 - t) rows(start), dragged unknowns = start + t (target -
        start), t from 0 to 1. Writes the result into self.z."""
        z0 = self.z.copy()
        cols = p["cols"]
        try:
            r0 = self._res(z0, p["rows"])
        except Degenerate:
            return {"solved": False, "reached": 0.0, "iterations": 0, "substeps": 0, "r0": None}
        big = float(np.abs(r0).max()) if len(r0) else 0.0
        move = max((abs(v - z0[c]) for c, v in drag), default=0.0)
        out = {"solved": True, "reached": 1.0, "iterations": 0, "substeps": 0, "r0": r0}
        if big <= TOL and move == 0.0:
            return out
        scale = np.ones(len(cols))
        held = []
        if drag:
            local = {int(c): k for k, c in enumerate(cols)}
            held = [local[c] for c, _ in drag]
            scale[held] = 1.0 / math.sqrt(weight)
        t, dt, zc = 0.0, min(1.0, STEP0 / max(big, move, STEP0)), z0
        while t < 1.0:
            t1 = min(1.0, t + dt)
            zt = zc.copy()
            for c, v in drag:
                zt[c] = z0[c] + t1 * (v - z0[c])
            ok, zt, k = self._newton(zt, p, (1.0 - t1) * r0, scale)
            out["iterations"] += k
            if ok and all(g(zc, zt) for g in p["guards"]):
                zc, t = zt, t1
                out["substeps"] += 1
                dt *= 2.0
            else:
                dt *= 0.5
                if dt < DT_MIN:
                    break
        out["solved"], out["reached"] = t >= 1.0, t
        if t >= 1.0 and drag:
            # the weights leave the dragged unknowns a hair off the mouse: put them on it and
            # let only the rest move, which works whenever the relations allow the mouse's spot
            zt, still = zc.copy(), scale.copy()
            for c, v in drag:
                zt[c] = v
            still[held] = 0.0
            ok, zt, k = self._newton(zt, p, 0.0 * r0, still)
            out["iterations"] += k
            try:
                if ok and float(np.abs(self._res(zt, p["rows"])).max(initial=0.0)) <= STALL_TOL \
                        and all(g(zc, zt) for g in p["guards"]):
                    zc = zt
            except Degenerate:
                pass
        if t >= 1.0 or (drag and big <= HOLD_TOL):      # a drag keeps its last good sub-step
            self.z[cols] = zc[cols]
        return out

    # ----- solve ----------------------------------------------------------

    def solve(self, targets=None, weight=DRAG_WEIGHT, step=True, diagnose=True, loose=False):
        """Solve every piece (step) and diagnose it. loose (with step off): name the
        dependent rows even where the rows do not hold yet (by rank alone). targets: {unknown index:
        value} of dragged unknowns. Returns
          solved      every piece reached its target
          dof         unknowns - rank
          free        per unknown: still free
          dependent   [(row, "redundant" | "conflict", [the rows it leans on])]
          unsolved    the rows that were being moved in pieces that failed (step off:
                      the rows that do not hold where the system is)
          reached     the smallest share of the way any piece got (drags)
          pieces, iterations, substeps"""
        targets = dict(targets or {})
        pieces, const, used = self._pieces()
        info = {"solved": True, "dof": int((~used).sum()), "free": np.ones(self.n, bool), "dependent": [],
                "unsolved": [], "reached": 1.0, "pieces": len(pieces), "iterations": 0, "substeps": 0}
        for c, v in targets.items():
            if not used[c]:
                self.z[c] = v
        for row in const:
            try:
                v = abs(row.fn(self.z)[0])
            except Degenerate:
                v = 1.0
            info["dependent"].append((row, "redundant" if v <= HOLD_TOL else "conflict", []))
        for p in pieces:
            drag = [(int(c), float(targets[int(c)])) for c in p["cols"] if int(c) in targets]
            ok = True
            if step:
                res = self._path(p, drag, weight)
                ok = res["solved"]
                info["iterations"] += res["iterations"]
                info["substeps"] += res["substeps"]
                info["reached"] = min(info["reached"], res["reached"])
                if not ok:
                    info["solved"] = False
                    if res["r0"] is None:
                        info["unsolved"] += p["rows"]
                    elif not drag or float(np.abs(res["r0"]).max()) > HOLD_TOL:
                        info["unsolved"] += [row for row, v in zip(p["rows"], res["r0"]) if abs(v) > HOLD_TOL]
            if not diagnose:
                info["free"][p["cols"]] = True
                continue
            try:
                r, J = self._eval(self.z, p)
            except Degenerate:
                info["dof"] += len(p["cols"])
                continue
            fac = _Factor(J)
            info["dof"] += len(p["cols"]) - fac.rank
            info["free"][p["cols"]] = fac.free() > FREE_TOL
            if not step and any(abs(v) > HOLD_TOL for v in r):
                # only looking: the rows that do not hold where the sketch is (a relation it could not reach)
                info["solved"] = False
                info["unsolved"] += [row for row, v in zip(p["rows"], r) if abs(v) > HOLD_TOL]
            held = step and ok or not step and (loose or all(abs(r[i]) <= HOLD_TOL for i in fac.indep))
            if not held:
                continue            # (rows that don't hold yet can't be told redundant from conflicting)
            for i, c in fac.dep:
                group = [p["rows"][fac.indep[j]] for j in fac.group(c)]
                info["dependent"].append((p["rows"][i], "redundant" if abs(r[i]) <= HOLD_TOL else "conflict", group))
        return info


# --------------------------------------------------------------------------
# The planar sketch
# --------------------------------------------------------------------------

FRAME = ("O", "X", "Y")
DIMENSIONS = ("distance", "length", "angle", "radius")
KINDS = ("coincident", "on", "horizontal", "vertical", "parallel", "perpendicular", "tangent", "curvature", "midpoint",
         "equal", "fix", "symmetric") + DIMENSIONS
ROUND = ("arc", "circle")
MODES = ("free", "rigid", "scalable")


def _sign(v):
    return 1 if v >= 0 else -1


class Sketch:
    """Points, lines, arcs (counter-clockwise from start to end), circles and
    free-form curves (splines: their CVs are points) in the sketch plane's
    coordinates, and the relations between them. Points, curves and relations
    share one id counter; a relation's id is its age."""

    def __init__(self):
        self.points = {}        # id -> [u, v]
        self.curves = {}        # id -> {"t": "line", "p": [a, b]} | {"t": "arc", "c", "s", "e", "r"} | {"t": "circle", "c", "r"}
        #                               | {"t": "spline", "p": [CVs], "order", "cyclic", "endpoint", "bezier", "w"?, "mode"?, "ref"?}
        self.relations = []     # {"id", "t", "on": [...], "value", signs}
        self.splines = None     # how the curves are shown as splines (sketch.py)
        self.held = set()       # points whose place is given (references to other objects' geometry)
        self.refs = []          # what the references follow (sketch.py); the solver only holds their points
        self.next = 1

    # ----- building -------------------------------------------------------

    def _new(self):
        i = self.next
        self.next += 1
        return i

    def point(self, u, v):
        i = self._new()
        self.points[i] = [float(u), float(v)]
        return i

    def _pt(self, p):
        if isinstance(p, (int, np.integer)):
            if int(p) not in self.points:
                raise SketchError(f"no point {p}")
            return int(p)
        return self.point(*p)

    def line(self, a, b):
        a, b = self._pt(a), self._pt(b)
        i = self._new()
        self.curves[i] = {"t": "line", "p": [a, b]}
        return i

    def arc(self, c, s, e):
        """Centre, start, end; counter-clockwise from start to end. The radius
        is the start's; the solver brings the end onto it."""
        c, s, e = self._pt(c), self._pt(s), self._pt(e)
        i = self._new()
        self.curves[i] = {"t": "arc", "c": c, "s": s, "e": e, "r": float(np.linalg.norm(self.pos(s) - self.pos(c)))}
        return i

    def circle(self, c, r):
        c = self._pt(c)
        i = self._new()
        self.curves[i] = {"t": "circle", "c": c, "r": float(r)}
        return i

    def spline(self, pts, order=4, cyclic=False, endpoint=True, bezier=False, weights=None):
        """A free-form (NURBS) curve as Blender holds one: its CVs, order and
        knot flags. The CVs are points of the sketch; the weights are kept."""
        ids = [self._pt(p) for p in pts]
        if len(ids) < 2:
            raise SketchError("a curve needs two points")
        i = self._new()
        c = {"t": "spline", "p": ids, "order": int(order), "cyclic": bool(cyclic), "endpoint": bool(endpoint),
             "bezier": bool(bezier)}
        if weights is not None and any(abs(float(w) - 1.0) > 1e-12 for w in weights):
            c["w"] = [float(w) for w in weights]
        self.curves[i] = c
        return i

    def pos(self, p):
        return np.zeros(2) if p == "O" else np.array(self.points[p], float)

    def end(self, curve, k):
        """A curve's k-th point: a line's or a free-form curve's 0 / 1 (first
        / last), an arc's start / end (0 / 1) or centre (2), a circle's centre
        (any k)."""
        c = self.curves[curve]
        if c["t"] == "line":
            return c["p"][k]
        if c["t"] == "spline":
            return c["p"][-1 if k else 0]
        return c["c"] if c["t"] == "circle" or k == 2 else c["se"[k]]

    def has_ends(self, curve):
        """Does a free-form curve start and stop on its first and last CV?"""
        c = self.curves[curve]
        return c["t"] == "spline" and not c["cyclic"] and c["endpoint"] and len(c["p"]) >= 2

    def spline_end(self, curve, k):
        """(P0, P1, P2 | None, factor) of a free-form curve's end k (0: its
        start, 1: its end): the CV ids inwards from the end, and the factor f
        of its end curvature f * cross(P1 - P0, P2 - P1) / |P1 - P0|^3 (0:
        none -- a polyline, or two points only)."""
        if not self.has_ends(curve):
            raise SketchError("a closed curve, or one without Endpoint, has no ends to hold")
        c = self.curves[curve]
        P = c["p"] if k == 0 else c["p"][::-1]
        n = len(P)
        W = c.get("w") or [1.0] * n
        W = W if k == 0 else W[::-1]
        order = max(2, min(c["order"], n))
        p = order - 1
        if n < 3 or p < 2:
            return P[0], P[1], (P[2] if n >= 3 else None), 0.0
        U = _knots(n, order, c["bezier"])
        u1, u2 = (U[p + 1] - U[0], U[p + 2] - U[0]) if k == 0 else (U[-1] - U[-(p + 2)], U[-1] - U[-(p + 3)])
        if u1 <= 0.0 or u2 <= 0.0:
            return P[0], P[1], P[2], 0.0
        return P[0], P[1], P[2], (p - 1.0) / p * u1 / u2 * W[0] * W[2] / (W[1] * W[1])

    def basis(self, curve):
        """The Basis of a free-form curve (kept by its layout: point count, order, knot flags, weights)."""
        c = self.curves[curve]
        if c["t"] != "spline":
            raise SketchError("not a free-form curve")
        key = (len(c["p"]), c["order"], c["cyclic"], c["endpoint"], c["bezier"], tuple(c.get("w") or ()))
        b = _BASES.get(key)
        if b is None:
            if len(_BASES) >= 64:
                _BASES.clear()
            b = _BASES[key] = Basis(len(c["p"]), c["order"], c["cyclic"], c["endpoint"], c["bezier"], c.get("w"))
        return b

    def _cvs(self, curve):
        return np.array([self.points[p] for p in self.curves[curve]["p"]], float)

    def curve_at(self, curve, u, nd=0):
        """A free-form curve's point at parameter u (nd > 0: [point, 1st .. nd-th derivative])."""
        P = self._cvs(curve)
        R = self.basis(curve).rows(u, nd)
        return R[0] @ P if nd == 0 else [r @ P for r in R]

    def nearest_u(self, curve, uv):
        """The parameter of a free-form curve's point nearest (u, v)."""
        return self.basis(curve).nearest(self._cvs(curve), np.asarray(uv, float))

    def curvature(self, curve, u):
        """A free-form curve's signed curvature at parameter u."""
        _, a, b = self.curve_at(curve, u, 2)
        n2 = float(a @ a)
        return float(a[0] * b[1] - a[1] * b[0]) / (n2 * math.sqrt(n2)) if n2 > 0.0 else 0.0

    def spline_length(self, curve):
        g, D = self.basis(curve).gauss()
        return float(g @ np.linalg.norm(D @ self._cvs(curve), axis=1))

    def end_bend(self, curve, k):
        """(unit tangent pointing inwards, signed curvature that way) at a
        free-form curve's end."""
        p0, p1, p2, f = self.spline_end(curve, k)
        a = self.pos(p1) - self.pos(p0)
        n = float(np.linalg.norm(a))
        if n <= 0.0:
            raise SketchError(f"curve {curve}: its first two points are in one place")
        if p2 is None or f == 0.0:
            return a / n, 0.0
        b = self.pos(p2) - self.pos(p1)
        return a / n, f * float(a[0] * b[1] - a[1] * b[0]) / n ** 3

    def set_mode(self, curve, mode):
        """A free-form curve's freedom: "free" (every CV on its own), "rigid"
        (it moves and turns as one piece) or "scalable" (and may grow and
        shrink); the shape kept is the one it has now."""
        c = self.curves[curve]
        if c["t"] != "spline" or mode not in MODES:
            raise SketchError("only a free-form curve can be rigid or scalable")
        c = dict(c)
        c.pop("mode", None)
        c.pop("ref", None)
        if mode != "free":
            c["mode"] = mode
            c["ref"] = [[float(x) for x in self.points[p]] for p in c["p"]]
        self.curves[curve] = c

    def _touch(self, sp, other):
        """The ends of the free-form curve sp that sit on `other` -- joined to
        one of its ends, or held on it by a relation --: [(end of sp, end of
        other | None)]."""
        root = self.joints()
        held = {}                                   # class -> the things a relation holds it on
        for rel in self.relations:
            if rel["t"] in ("on", "midpoint") and not isinstance(rel["on"][1], list):
                held.setdefault(root[rel["on"][0]], set()).add(rel["on"][1])
            elif rel["t"] == "coincident" and rel["on"][1] == "O":
                held.setdefault(root[rel["on"][0]], set()).update(("X", "Y"))
        out = []
        for k in (0, 1):
            r = root[self.end(sp, k)]
            if other in held.get(r, ()):
                out.append((k, None))
                continue
            if not isinstance(other, list) and other in self.curves and self.curves[other]["t"] == "line" \
                    and self.curves[other].get("cons"):
                # a reference line, and the end sits on a reference point that lies on it (a pierce point on a
                # plane's trace): both are where their objects put them
                a, b = (self.pos(q) for q in self.curves[other]["p"])
                d = b - a
                L = float(np.linalg.norm(d))
                tol = 1e-9 * max(1.0, float(self.size()))
                if L > 0.0 and any(root[q] == r and abs(float(d[0] * (self.pos(q) - a)[1] - d[1] * (self.pos(q) - a)[0])) / L <= tol
                                   for q in self.held if q in self.points):
                    out.append((k, None))
                    continue
            if other in ("X", "Y"):
                continue
            if isinstance(other, list):
                if any(root[q] == r for q in other):
                    out.append((k, None))
                continue
            c = self.curves[other]
            if c["t"] == "spline":
                if self.has_ends(other):
                    out += [(k, k2) for k2 in (0, 1) if root[self.end(other, k2)] == r
                            and not (other == sp and k2 == k)]
            elif c["t"] != "circle" and any(root[self.end(other, k2)] == r for k2 in (0, 1)):
                out.append((k, None))
        return out

    def _on_both(self, a, b):
        """A point that lies on both a and b by the sketch's make-up (an end
        of the one, or held on it by a relation; b's own where it has one),
        or None."""
        root = self.joints()

        def pts(c):
            out, ps = {}, []
            if isinstance(c, list):
                ps = list(c)
            elif c in self.curves:
                k = self.curves[c]
                ps = list(k["p"]) if k["t"] == "line" else [k["s"], k["e"]] if k["t"] == "arc" else \
                    [k["p"][0], k["p"][-1]] if self.has_ends(c) else []
            for p in ps:
                out.setdefault(root[p], p)
            for rel in self.relations:
                if rel["t"] in ("on", "midpoint") and rel["on"][1] == c:
                    out.setdefault(root[rel["on"][0]], rel["on"][0])
                elif rel["t"] == "coincident" and rel["on"][1] == "O" and c in ("X", "Y"):
                    out.setdefault(root[rel["on"][0]], rel["on"][0])
            return out
        A, B = pts(a), pts(b)
        both = sorted(set(A) & set(B))
        return B[both[0]] if both else None

    def _mid_u(self, sp, other, hint=None):
        """The parameter where a line, or an arc or circle, would touch the
        free-form curve sp in its middle: where the curve runs along the
        line (its distance from the centre stops changing) -- nearest
        `hint`, or of all such places the one closest to touching. None:
        there is none."""
        b, P = self.basis(sp), self._cvs(sp)
        ts, B = b.samples()
        T = b.slopes() @ P
        if self._what(other) in ROUND:
            C0, r = self._center(other), self.radius(other)
            gs = ((B @ P - C0) * T).sum(axis=1)
            off = lambda t: abs(float(np.linalg.norm(b.rows(t)[0] @ P - C0)) - r)

            def g(t):
                R0, R1, R2 = b.rows(t, 2)
                w, T1 = R0 @ P - C0, R1 @ P
                return float(w @ T1), float(T1 @ T1 + w @ (R2 @ P))
        else:
            A, _ = self._seg(other)
            u = self._dir(other)
            nrm = np.array([-u[1], u[0]])
            gs = T @ nrm
            off = lambda t: abs(float((b.rows(t)[0] @ P - A) @ nrm))

            def g(t):
                _, R1, R2 = b.rows(t, 2)
                return float(nrm @ (R1 @ P)), float(nrm @ (R2 @ P))
        if hint is not None:
            t, found = b.stationary(gs / max(float(np.abs(gs).max()), 1e-300), g, float(hint))
            return t if found else None
        roots = [b.root(g, lo, hi) for lo, hi, _ in b.crossings(gs)]
        return min(roots, key=off) if roots else None

    def _mid_pair(self, a, b, hint=None):
        """(s, t): where the free-form curves a and b run side by side (the
        same direction, the way from one to the other square to it) --
        nearest the parameter `hint` of a, or of all such places the one
        closest to touching -- and the gap between them there. None: there
        is none."""
        ba, bb, sc, pl = self.basis(a), self.basis(b), self.size(), Plane()
        P, Q = self._cvs(a) / sc, self._cvs(b) / sc
        (ts, A), Bs = ba.samples(), bb.samples()[1] @ Q
        A = A @ P
        d = np.array([float(((Bs - x) ** 2).sum(axis=1).min()) for x in A])     # (one sample of a at a time)
        last = len(ts) - 1
        low = [k for k in range(len(ts)) if (ba.cyclic or 0 < k < last)
               and d[k] <= d[k - 1 if k else last - 1] and d[k] <= d[k + 1 if k < last else 1]]
        starts = [float(ts[k]) for k in low] or [float(t) for t in ts[::max(1, len(ts) // 64)]]
        if hint is not None:
            starts.insert(0, float(hint))
        found = {}
        for s0 in starts:
            try:
                (u, v), ok = _touch_pair(pl, ba, P, bb, Q, s0, bb.nearest(Q, ba.rows(s0)[0] @ P))
            except Degenerate:
                continue
            if ok:
                T = bb.rows(v, 1)[1] @ Q
                gap = abs(pl.cross(T, ba.rows(u)[0] @ P - bb.rows(v)[0] @ Q)) / max(float(np.linalg.norm(T)), TINY)
                found.setdefault((round(u, 9), round(v, 9)), (u, v, gap * sc))
        if not found:
            return None
        u, v, gap = min(found.values(), key=(lambda c: abs(c[0] - hint)) if hint is not None else (lambda c: c[2]))
        return float(u), float(v), float(gap)

    def _kiss_u(self, a, b, hint=None):
        """(u, v, sense): where the free-form curve a is bent like b is at
        b's point nearest it, and that point's parameter (sense 1: the two
        run the same way there, -1: against each other) -- nearest `hint`,
        or the place where the two are closest to touching. None: there is
        none."""
        ba, bb, sc, pl = self.basis(a), self.basis(b), self.size(), Plane()
        P, Q = self._cvs(a) / sc, self._cvs(b) / sc
        ts = ba.samples()[0]
        at_b = lambda u: float(bb.nearest(Q, ba.rows(u)[0] @ P))

        def look(s):
            a0, a1, a2 = (r @ P for r in ba.rows(s, 2))
            t = bb.nearest(Q, a0)
            b0, b1, b2 = (r @ Q for r in bb.rows(t, 2))
            na, nb = float(np.linalg.norm(a1)), float(np.linalg.norm(b1))
            if na < TINY or nb < TINY:
                raise Degenerate()
            sg = 1 if float(a1 @ b1) >= 0.0 else -1
            if not bb.cyclic and (t <= bb.t0 or t >= bb.t1):
                sg = 0                                  # (beside b's end: no place of b's)
            return (_kappa(pl, a1, a2)[0] - sg * _kappa(pl, b1, b2)[0], sg,
                    float(np.linalg.norm(a0 - b0)) + abs(pl.cross(a1, b1)) / (na * nb))
        try:
            vals = [look(float(x)) for x in ts]
        except Degenerate:
            return None
        out = []
        for k in range(len(ts) - 1):
            (ha, sa, _), (hb, sb, _) = vals[k], vals[k + 1]
            if sa != sb or sa == 0 or ha * hb > 0.0 or (ha == 0.0 and hb == 0.0):
                continue
            try:
                u = ba.root(_kiss_h(pl, ba, P, bb, Q, sa), float(ts[k]), float(ts[k + 1])) if ha != 0.0 and hb != 0.0 \
                    else float(ts[k] if ha == 0.0 else ts[k + 1])
                out.append((float(u), sa, look(u)[2]))
            except Degenerate:
                continue
        if not out:
            return None
        u, sg, _ = min(out, key=(lambda c: abs(c[0] - hint)) if hint is not None else (lambda c: c[2]))
        return u, at_b(u), sg

    def _bend_u(self, sp, other, hint=None):
        """(u, side): where the free-form curve sp could have a line along
        it with no curvature between them (an inflection; side 0), or an
        arc or circle as its circle of curvature (where it is bent like the
        circle, the centre on that side: 1 left, -1 right of the curve's
        way) -- nearest `hint`, or the place that is closest to it already.
        None: there is none."""
        b, sc, pl = self.basis(sp), self.size(), Plane()
        P = self._cvs(sp) / sc
        T, B = b.slopes() @ P, b.bends() @ P
        n2 = np.maximum((T * T).sum(axis=1), TINY * TINY)
        ks = np.array([pl.cross(x, y) for x, y in zip(T, B)]) / (n2 * np.sqrt(n2))
        if self._what(other) in ROUND:
            C0, r = self._center(other) / sc, self.radius(other) / sc
            sides = [(1, 1.0 / r), (-1, -1.0 / r)]
        else:
            A, _ = self._seg(other)
            u, sides = self._dir(other), [(0, 0.0)]
        out = []
        for side, k0 in sides:
            def g(t, k0=k0):
                R = b.rows(t, 3)
                k, ga, gb = _kappa(pl, R[1] @ P, R[2] @ P)
                return k - k0, float(ga @ (R[2] @ P) + gb @ (R[3] @ P))
            for lo, hi, _ in b.crossings(ks - k0):
                t = b.root(g, lo, hi)
                R0, R1 = b.rows(t, 1)
                X, D = R0 @ P, R1 @ P
                D = D / max(float(np.linalg.norm(D)), TINY)
                if side:
                    off = float(np.linalg.norm(X + side * r * np.array([-D[1], D[0]]) - C0))
                else:
                    off = abs(float((X - A / sc)[0] * u[1] - (X - A / sc)[1] * u[0])) + abs(float(D[0] * u[1] - D[1] * u[0]))
                out.append((float(t), side, off))
        if not out:
            return None
        t, side, _ = min(out, key=(lambda c: abs(c[0] - hint)) if hint is not None else (lambda c: c[2]))
        return t, side

    def radius(self, curve):
        return self.curves[curve]["r"]

    def sweep(self, curve):
        """An arc's angle in radians, in (0, 2 pi)."""
        c = self.curves[curve]
        a, b = self.pos(c["s"]) - self.pos(c["c"]), self.pos(c["e"]) - self.pos(c["c"])
        return math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b)) % (2.0 * math.pi)

    def _what(self, ref):
        if isinstance(ref, (list, tuple)):
            if len(ref) == 2 and all(r in self.points for r in ref) and ref[0] != ref[1]:
                return "pair"
            raise SketchError(f"not two points: {ref!r}")
        if ref == "O":
            return "origin"
        if ref in ("X", "Y"):
            return "axis"
        if ref in self.points:
            return "point"
        if ref in self.curves:
            return self.curves[ref]["t"]
        raise SketchError(f"nothing with id {ref!r}")

    def _seg(self, ref):
        """A line's or an axis's two points (coordinates)."""
        if ref == "X":
            return np.zeros(2), np.array([1.0, 0.0])
        if ref == "Y":
            return np.zeros(2), np.array([0.0, 1.0])
        a, b = ref if isinstance(ref, (list, tuple)) else self.curves[ref]["p"]
        return self.pos(a), self.pos(b)

    def _dir(self, ref, rev=False):
        a, b = self._seg(ref)
        d = (a - b) if rev else (b - a)
        n = float(np.linalg.norm(d))
        if n <= 0.0:
            raise SketchError(f"line {ref} has no length")
        return d / n

    def _center(self, ref):
        return self.pos(self.curves[ref]["c"])

    def add(self, kind, *on, value=None, **more):
        """Add a relation; returns its id. Signs not given in `more` are read
        from the geometry as it is now."""
        if kind not in KINDS:
            raise SketchError(f"no relation {kind!r}")
        on = [int(o) if isinstance(o, (int, np.integer)) else [int(x) for x in o] if isinstance(o, (list, tuple)) else o
              for o in on]
        what = [self._what(o) for o in on]
        rel = {"id": 0, "t": kind, "on": on}
        line = lambda w: w in ("line", "axis", "pair")
        round_ = lambda w: w in ("arc", "circle")
        point = lambda w: w in ("point", "origin")
        bad = SketchError(f"{kind} can't be put on {', '.join(what) or 'nothing'}")
        if kind in DIMENSIONS:
            if value is None:
                raise SketchError(f"{kind} needs a value")
            rel["value"] = float(value)
        if kind in ("tangent", "curvature") and "spline" in what:
            # a free-form curve's end, G1 / G2 with what it ends on
            if len(on) != 2:
                raise bad
            if what[0] != "spline":
                on.reverse()
                what.reverse()
            if not (line(what[1]) or round_(what[1]) or what[1] == "spline"):
                raise bad
            ends = None
            hint = more.get("u")                        # about where, should it touch in the curve's middle
            if hint is None and more.get("near") is not None:
                hint = self.nearest_u(on[0], np.asarray(more["near"], float))
            if "end" in more:
                ends = [int(e) for e in more["end"]]
            elif more.get("u") is None and not more.get("mid"):
                hits = self._touch(on[0], on[1]) if self.has_ends(on[0]) else []
                if not hits and what[1] == "spline" and self.has_ends(on[1]) and self._touch(on[1], on[0]):
                    on.reverse()                        # the other curve's end, on this one's middle
                    hits = self._touch(on[0], on[1])
                if hits:
                    ends = [hits[0][0]] + ([hits[0][1]] if hits[0][1] is not None else [])
            if ends is not None:
                rel["end"] = ends
                a, k1 = self.end_bend(on[0], ends[0])
                if kind == "curvature" and self.spline_end(on[0], ends[0])[3] == 0.0:
                    raise SketchError("curvature needs a curve of degree 2 or more with 3 points")
                if round_(what[1]):
                    w = self._center(on[1]) - self.pos(self.end(on[0], ends[0]))
                    rel["side"] = int(more.get("side", _sign(a[0] * w[1] - a[1] * w[0])))
                elif what[1] == "spline" and len(ends) == 2:
                    b, _ = self.end_bend(on[1], ends[1])
                    rel["sense"] = int(more.get("sense", 1 if float(a @ b) <= 0.0 else -1))
                elif what[1] == "spline":
                    # its end in the other curve's middle: along it there, the one way or the other
                    T = self.curve_at(on[1], self.nearest_u(on[1], self.pos(self.end(on[0], ends[0]))), 1)[1]
                    rel["sense"] = int(more.get("sense", 1 if float(a @ T) >= 0.0 else -1))
            else:
                # the other thing touches the free-form curve in its middle
                rel["mid"] = 1
                p = self._on_both(on[0], on[1])
                if p is not None:
                    rel["u"] = float(self.nearest_u(on[0], self.pos(p)))
                if what[1] == "spline" and kind == "curvature":
                    if p is None:
                        # nothing on both: they kiss where the one is bent like the other beside it; that place moves
                        got = self._kiss_u(on[0], on[1], hint)
                        if got is None:
                            raise SketchError("the two curves are bent alike nowhere along each other: shape them "
                                              "roughly alike first, or put a point on both (Coincident)")
                        rel["u"], rel["v"], rel["sense"], rel["slide"] = got[0], got[1], int(more.get("sense", got[2])), 1
                    else:
                        Ta, Tb = (self.curve_at(c, self.nearest_u(c, self.pos(p)), 1)[1] for c in on)
                        rel["sense"] = int(more.get("sense", 1 if float(Ta @ Tb) >= 0.0 else -1))
                elif what[1] == "spline":
                    if p is None:
                        # nothing on both: they touch where they run side by side, and that place moves along both
                        pair = self._mid_pair(on[0], on[1], hint)
                        if pair is None:
                            raise SketchError("the two curves run side by side nowhere: move them roughly tangent "
                                              "first (for a tangent at a curve's end, join the end to the other)")
                        rel["u"], rel["v"], rel["slide"] = pair[0], pair[1], 1
                elif kind == "curvature" and p is None:
                    # nothing on both: the line lies along the curve at an inflection, the circle is the curve's
                    # circle of curvature where the curve is bent like it; that place moves along the curve
                    got = self._bend_u(on[0], on[1], hint)
                    if got is None:
                        raise SketchError("the curve has no place without curvature (an inflection) for the line to "
                                          "lie along: give it one, or put a point on both (Coincident) first"
                                          if line(what[1]) else "the curve is bent like the circle nowhere: change "
                                          "the radius or the curve, or put a point on both (Coincident) first")
                    rel["u"], rel["slide"] = got[0], 1
                    if round_(what[1]):
                        rel["side"] = int(got[1])
                elif kind == "curvature" and round_(what[1]):
                    T = self.curve_at(on[0], rel["u"], 1)[1]
                    w = self._center(on[1]) - self.pos(p)
                    k = self.curvature(on[0], rel["u"])
                    if abs(k) * self.size() < 1e-9:
                        raise SketchError("the curve is straight there: no circle of curvature")
                    if k * (T[0] * w[1] - T[1] * w[0]) <= 0.0:
                        raise SketchError("the arc bends the other way than the curve does there: turn it over first")
                elif kind == "curvature":
                    pass                                # (a line through a point on both: the curve is straight there)
                elif p is None:
                    u = self._mid_u(on[0], on[1], hint)
                    if u is None:
                        raise SketchError("the curve runs along it nowhere: turn or move it roughly tangent first "
                                          "(for a tangent at the curve's end, join the end to it)"
                                          if line(what[1]) else "the curve has no point nearest or farthest from "
                                          "its centre to touch at: move it roughly tangent first")
                    rel["u"] = float(u)
        elif kind == "curvature":
            raise bad
        elif kind == "coincident":
            if not (len(on) == 2 and what[0] == "point" and point(what[1])):
                raise bad
            if on[0] in self.held and on[1] in self.held:
                raise SketchError("both points are references: they are where their objects put them")
        elif kind == "on":
            if not (len(on) == 2 and what[0] == "point" and (line(what[1]) or round_(what[1]) or what[1] == "spline")):
                raise bad
            if what[1] == "spline" and on[0] in self.curves[on[1]]["p"]:
                raise SketchError("the point is one of the curve's own CVs")
        elif kind in ("horizontal", "vertical"):
            if not (what in (["line"], ["pair"]) or (len(on) == 2 and what[0] == "point" and point(what[1]))):
                raise bad
        elif kind in ("parallel", "perpendicular"):
            if not (len(on) == 2 and line(what[0]) and line(what[1]) and what != ["axis", "axis"]):
                raise bad
        elif kind == "midpoint":
            if not (len(on) == 2 and what[0] == "point" and what[1] in ("line", "pair")):
                raise bad
        elif kind == "equal":
            if not (len(on) == 2 and (all(w in ("line", "pair") for w in what) or all(round_(w) for w in what))):
                raise bad
        elif kind == "symmetric":
            if not (len(on) == 3 and what[0] == what[1] == "point" and on[0] != on[1] and line(what[2])):
                raise bad
        elif kind == "fix":
            if what != ["point"]:
                raise bad
            rel["at"] = [float(x) for x in more.get("at", self.points[on[0]])]
        elif kind == "tangent":
            if len(on) == 2 and round_(what[0]) and line(what[1]):
                on.reverse()
                what.reverse()
            if len(on) == 2 and line(what[0]) and round_(what[1]):
                a, b = self._seg(on[0])
                u = self._dir(on[0])
                w = self._center(on[1]) - a
                rel["side"] = int(more.get("side", _sign(u[0] * w[1] - u[1] * w[0])))
            elif len(on) == 2 and round_(what[0]) and round_(what[1]):
                if "signs" in more:
                    rel["signs"] = [int(s) for s in more["signs"]]
                else:
                    d = float(np.linalg.norm(self._center(on[1]) - self._center(on[0])))
                    r1, r2 = self.radius(on[0]), self.radius(on[1])
                    if abs(d - (r1 + r2)) <= abs(d - abs(r1 - r2)):
                        rel["signs"] = [1, 1]
                    else:
                        rel["signs"] = [1, -1] if r1 >= r2 else [-1, 1]
            else:
                raise bad
        elif kind == "distance":
            if len(on) == 2 and what[0] == "point" and point(what[1]):
                axis = more.get("axis")
                if axis in ("x", "y"):
                    rel["axis"] = axis
                    d = self.pos(on[1]) - self.pos(on[0])
                    rel["sign"] = int(more.get("sign", _sign(d[0 if axis == "x" else 1])))
                elif axis is not None:
                    raise SketchError("axis is 'x' or 'y'")
            elif len(on) == 2 and what[0] == "point" and line(what[1]):
                a, _ = self._seg(on[1])
                u = self._dir(on[1])
                w = self.pos(on[0]) - a
                rel["sign"] = int(more.get("sign", _sign(u[0] * w[1] - u[1] * w[0])))
            else:
                raise bad
        elif kind == "length":
            if what not in (["line"], ["pair"], ["arc"], ["spline"]):
                raise bad
        elif kind == "angle":
            if not (len(on) == 2 and line(what[0]) and line(what[1]) and what != ["axis", "axis"]):
                raise bad
            rel["rev"] = [int(bool(x)) for x in more.get("rev", (0, 0))]
            a, b = self._dir(on[0], rel["rev"][0]), self._dir(on[1], rel["rev"][1])
            rel["sign"] = int(more.get("sign", _sign(a[0] * b[1] - a[1] * b[0])))
        elif kind == "radius" and what == ["spline"]:
            # a free-form curve's radius of curvature at one parameter (u; default: the middle)
            b = self.basis(on[0])
            rel["u"] = float(min(max(more.get("u", 0.5 * (b.t0 + b.t1)), b.t0), b.t1))
            k = self.curvature(on[0], rel["u"])
            if abs(k) * self.size() < 1e-9:
                raise SketchError("the curve is straight there: no radius to hold")
            rel["sign"] = int(more.get("sign", _sign(k)))
        elif kind == "radius":
            if not (len(on) == 1 and round_(what[0])):
                raise bad
        rel["on"] = on
        rel["id"] = self._new()
        self.relations.append(rel)
        return rel["id"]

    def relation(self, rid):
        for rel in self.relations:
            if rel["id"] == rid:
                return rel
        raise SketchError(f"no relation {rid}")

    def remove(self, rid):
        self.relations.remove(self.relation(rid))

    def hold(self, point, on=True):
        """A held point's place is given: the solver never moves it."""
        if point not in self.points:
            raise SketchError(f"no point {point}")
        (self.held.add if on else self.held.discard)(point)

    def uses(self, rel, points=(), curves=()):
        """Does the relation rel lie on one of these points or curves?"""
        pts, cvs = set(points), set(curves)
        for o in rel["on"]:
            for x in (o if isinstance(o, list) else [o]):
                if x in pts or x in cvs:
                    return True
        return False

    def drop(self, points=(), curves=()):
        """Remove curves and points, with the relations on them. Returns the
        removed relations' ids."""
        pts, cvs = set(points), set(curves)
        for cid in list(self.curves):                   # a curve goes with any of its points
            c = self.curves[cid]
            own = c["p"] if c["t"] in ("line", "spline") else [c["c"]] + ([c["s"], c["e"]] if c["t"] == "arc" else [])
            if pts & set(own):
                cvs.add(cid)
        gone = [r["id"] for r in self.relations if self.uses(r, pts, cvs)]
        self.relations = [r for r in self.relations if r["id"] not in gone]
        for cid in cvs:
            self.curves.pop(cid, None)
        for p in pts:
            self.points.pop(p, None)
            self.held.discard(p)
        return gone

    def set_value(self, rid, value):
        rel = self.relation(rid)
        if "value" not in rel:
            raise SketchError(f"{rel['t']} has no value")
        rel["value"] = float(value)

    def measure(self, rid):
        """What a dimension measures now (its value once solved)."""
        rel = self.relation(rid)
        t, on = rel["t"], rel["on"]
        if t == "radius" and "u" in rel:
            k = self.curvature(on[0], rel["u"]) * rel["sign"]
            return 1.0 / k if k > 0.0 else math.inf
        if t == "radius":
            return self.radius(on[0])
        if t == "length":
            if self._what(on[0]) == "spline":
                return self.spline_length(on[0])
            if self._what(on[0]) == "arc":
                return self.radius(on[0]) * self.sweep(on[0])
            a, b = self._seg(on[0])
            return float(np.linalg.norm(b - a))
        if t == "angle":
            a, b = self._dir(on[0], rel["rev"][0]), self._dir(on[1], rel["rev"][1])
            m = math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b))) * rel["sign"]
            return m + 360.0 * round((rel["value"] - m) / 360.0)        # the turn nearest its value (200 stays 200)
        if t == "distance":
            if self._what(on[1]) in ("line", "axis", "pair"):
                a, _ = self._seg(on[1])
                u = self._dir(on[1])
                w = self.pos(on[0]) - a
                return (u[0] * w[1] - u[1] * w[0]) * rel["sign"]
            d = self.pos(on[1]) - self.pos(on[0])
            if "axis" in rel:
                return float(d[0 if rel["axis"] == "x" else 1]) * rel["sign"]
            return float(np.linalg.norm(d))
        raise SketchError(f"{t} has no value")

    # ----- record ---------------------------------------------------------

    def to_dict(self):
        d = {"v": 1, "next": self.next,
             "points": {str(i): [float(p[0]), float(p[1])] for i, p in self.points.items()},
             "curves": {str(i): dict(c) for i, c in self.curves.items()},
             "relations": [dict(r) for r in self.relations]}
        if self.splines is not None:
            d["splines"] = self.splines
        if self.held:
            d["held"] = sorted(self.held)
        if self.refs:
            d["refs"] = [dict(r) for r in self.refs]
        return d

    @classmethod
    def from_dict(cls, d):
        sk = cls()
        sk.next = int(d["next"])
        sk.points = {int(i): [float(p[0]), float(p[1])] for i, p in d["points"].items()}
        sk.curves = {int(i): dict(c) for i, c in d["curves"].items()}
        sk.relations = [dict(r) for r in d["relations"]]
        sk.splines = d.get("splines")
        sk.held = {int(p) for p in d.get("held", ())}
        sk.refs = [dict(r) for r in d.get("refs", ())]
        return sk

    def copy(self):
        return Sketch.from_dict(self.to_dict())

    # ----- the system -----------------------------------------------------

    def size(self):
        """The sketch's size, rounded to a power of two (dividing by it is exact)."""
        lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
        for p in self.points.values():
            lo, hi = np.minimum(lo, p), np.maximum(hi, p)
        for c in self.curves.values():
            if c["t"] in ROUND:
                o = self.pos(c["c"])
                lo, hi = np.minimum(lo, o - c["r"]), np.maximum(hi, o + c["r"])
        ext = float((hi - lo).max()) if self.points else 0.0
        if not ext > 0.0:
            ext = max([abs(x) for p in self.points.values() for x in p] + [0.0])
        if not ext > 0.0:
            ext = max([abs(r.get("value", 0.0)) for r in self.relations if r["t"] != "angle"] + [0.0])
        return 2.0 ** round(math.log2(ext)) if ext > 0.0 else 1.0

    def _classes(self, scale):
        """Coincident points as classes: `logical` joins every point-to-point
        coincidence, `physical` only those already in one place (one unknown;
        the others get rows for this solve). Also the coincidences that join
        nothing new (redundant)."""
        def finder(parent):
            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a
            return find
        lp, pp = {p: p for p in self.points}, {p: p for p in self.points}
        lf, pf = finder(lp), finder(pp)
        joins, redundant, apart = {}, [], []
        for rel in sorted(self.relations, key=lambda r: r["id"]):
            if rel["t"] != "coincident" or rel["on"][1] == "O":
                continue
            p, q = rel["on"]
            a, b = lf(p), lf(q)
            if a == b:
                redundant.append({"relation": rel["id"], "kind": "redundant", "with": list(joins.get(a, []))})
                continue
            lp[max(a, b)] = min(a, b)
            joins[min(a, b)] = joins.pop(a, []) + joins.pop(b, []) + [rel["id"]]
            if float(np.abs(self.pos(p) - self.pos(q)).max()) <= MERGE_TOL * scale:
                a, b = pf(p), pf(q)
                if a != b:
                    pp[max(a, b)] = min(a, b)
            else:
                apart.append(rel)
        return lf, pf, redundant, apart

    def joints(self):
        """point id -> the lowest id of the points it is joined to (itself when free)."""
        lf = self._classes(self.size())[0]
        return {p: lf(p) for p in self.points}

    def _build(self):
        scale = self.size()
        lf, pf, redundant, apart = self._classes(scale)
        # held points (references) stay where they are given: they are constants, behind the unknowns (a
        # reference curve has hundreds of CVs; as unknowns they would all be in the piece that touches it)
        given = {}
        for p in sorted(self.held):
            if p in self.points:
                given.setdefault(pf(p), p)
        reps = sorted({pf(p) for p in self.points} - set(given))
        col = {rep: 2 * k for k, rep in enumerate(reps)}
        rcol = {}
        n = 2 * len(reps)
        for cid in sorted(self.curves):
            if self.curves[cid]["t"] in ROUND:
                rcol[cid] = n
                n += 1
        ucol = {}                                       # two kissing curves' place: its two parameters are unknowns
        for rel in self.relations:
            if rel["t"] == "curvature" and rel.get("slide") and "v" in rel and all(
                    not isinstance(c, list) and c in self.curves and self.curves[c]["t"] == "spline" for c in rel["on"]):
                ucol[rel["id"]] = n
                n += 2
        z = np.zeros(n + 6 + 2 * len(given))
        for rel in self.relations:
            if rel["id"] in ucol:
                z[ucol[rel["id"]]:ucol[rel["id"]] + 2] = (rel["u"], rel["v"])
        for rep in reps:
            z[col[rep]:col[rep] + 2] = np.array(self.points[rep]) / scale
        for k, rep in enumerate(sorted(given)):
            col[rep] = n + 6 + 2 * k
            z[col[rep]:col[rep] + 2] = np.array(self.points[given[rep]]) / scale
        for cid, c in rcol.items():
            z[c] = self.curves[cid]["r"] / scale
        z[n + 2:n + 6] = (1.0, 0.0, 0.0, 1.0)
        iO, iX, iY = np.arange(n, n + 2), np.arange(n + 2, n + 4), np.arange(n + 4, n + 6)
        pl = Plane()
        S = System(z, n)

        def pix(p):
            if p == "O":
                return iO
            c = col[pf(p)]
            return np.array([c, c + 1])

        def lix(ref):
            if ref in ("X", "Y"):
                return iO, (iX if ref == "X" else iY)
            a, b = ref if isinstance(ref, list) else self.curves[ref]["p"]
            if pf(a) == pf(b):
                raise SketchError(f"line {ref} has no length: its ends are joined")
            return pix(a), pix(b)

        okey = lambda ref: tuple(ref) if isinstance(ref, list) else ref
        cvix = lambda cid: np.array([pix(p) for p in self.curves[cid]["p"]])

        # the points known to lie on each curve, by logical class: class -> a point of it
        onset = {"X": {}, "Y": {}}
        for cid, c in self.curves.items():
            onset[cid] = {}
            for p in (c["p"] if c["t"] == "line" else [c["s"], c["e"]] if c["t"] == "arc" else
                      [c["p"][0], c["p"][-1]] if self.has_ends(cid) else []):
                onset[cid].setdefault(lf(p), p)
            if c["t"] == "arc" and pf(c["s"]) == pf(c["e"]):
                raise SketchError(f"arc {cid}: its ends are joined; use a circle")
        for rel in self.relations:
            for o in rel["on"]:
                if isinstance(o, list):
                    onset.setdefault(okey(o), {lf(p): p for p in o})
            if rel["t"] in ("on", "midpoint"):
                onset[okey(rel["on"][1])].setdefault(lf(rel["on"][0]), rel["on"][0])
            elif rel["t"] == "coincident" and rel["on"][1] == "O":
                onset["X"].setdefault(lf(rel["on"][0]), rel["on"][0])
                onset["Y"].setdefault(lf(rel["on"][0]), rel["on"][0])

        def shared(a, b):
            """A point on both curves (b's own, where it has one), or None."""
            a, b = okey(a), okey(b)
            both = sorted(set(onset[a]) & set(onset[b]))
            return onset[b][both[0]] if both else None

        # a line keeps a length: level and upright at once would otherwise "hold" on a line shrunk to a point
        for cid in sorted(self.curves):
            c = self.curves[cid]
            if c["t"] == "line" and pf(c["p"][0]) != pf(c["p"][1]):
                ia, ib = pix(c["p"][0]), pix(c["p"][1])

                def keeps(z0, z1, ia=ia, ib=ib):
                    l1 = float(np.linalg.norm(z1[ib] - z1[ia]))
                    return l1 > 1e-7 or l1 >= float(np.linalg.norm(z0[ib] - z0[ia]))
                S.guard(np.concatenate([ia, ib]), keeps)
        # a held circle keeps its radius
        for cid in sorted(rcol):
            if self.curves[cid].get("hold"):
                S.row((0, cid, 9), cid, row_value(rcol[cid], self.curves[cid]["r"] / scale))
        # a rigid / scalable free-form curve: every CV keeps its place in the shape two of them span
        for cid in sorted(self.curves):
            c = self.curves[cid]
            if c["t"] != "spline" or c.get("mode") not in ("rigid", "scalable") or len(c.get("ref") or ()) != len(c["p"]):
                continue
            R = np.array(c["ref"], float)
            a = 0
            b = int(np.argmax(np.linalg.norm(R - R[a], axis=1)))
            d = R[b] - R[a]
            L2 = float(d @ d)
            if L2 <= 0.0 or pf(c["p"][a]) == pf(c["p"][b]):
                continue
            ia, ib, seen = pix(c["p"][a]), pix(c["p"][b]), {pf(c["p"][a]), pf(c["p"][b])}
            if c["mode"] == "rigid":
                S.row((0, cid, 0), cid, row_dist(ia, ib, math.sqrt(L2) / scale, pl.ex))
            for k, p in enumerate(c["p"]):
                if pf(p) in seen:
                    continue
                seen.add(pf(p))
                w = R[k] - R[a]
                x, y = float(w @ d) / L2, float(d[0] * w[1] - d[1] * w[0]) / L2
                M = np.array([[x, -y], [y, x]])
                S.row((0, cid, 2 * k + 1), cid, row_similar(pix(p), ia, ib, M, pl.ex))
                S.row((0, cid, 2 * k + 2), cid, row_similar(pix(p), ia, ib, M, pl.ey))
        # built-in rows and guards: an arc's ends on its circle, radii positive, no arc turned over
        for cid in sorted(rcol):
            c, ir = self.curves[cid], rcol[cid]
            S.guard([ir], lambda z0, z1, ir=ir: z1[ir] > 1e-12)
            if c["t"] != "arc":
                continue
            ic, is_, ie = pix(c["c"]), pix(c["s"]), pix(c["e"])
            S.row((0, cid, 0), cid, row_circle(is_, ic, ir, pl.ex))
            S.row((0, cid, 1), cid, row_circle(ie, ic, ir, pl.ex))

            def sweep(z, ic=ic, is_=is_, ie=ie):
                a, b = z[is_] - z[ic], z[ie] - z[ic]
                return math.atan2(pl.cross(a, b), float(a @ b)) % (2.0 * math.pi)

            def whole(z0, z1, sweep=sweep):
                s0, s1 = sweep(z0), sweep(z1)
                return 1e-9 < s1 < 2.0 * math.pi - 1e-9 and abs(s1 - s0) < math.pi
            S.guard(np.concatenate([ic, is_, ie]), whole)

        def keep_sense(ix, par):
            """A relation that already holds keeps its sense through a sub-step."""
            def sense(z0, z1, ix=ix, par=par):
                try:
                    (a0, _), (b0, _) = _dir(z0, ix[0], ix[1]), _dir(z0, ix[2], ix[3])
                    (a1, _), (b1, _) = _dir(z1, ix[0], ix[1]), _dir(z1, ix[2], ix[3])
                except Degenerate:
                    return False
                f = (lambda a, b: float(a @ b)) if par else pl.cross
                g = pl.cross if par else (lambda a, b: float(a @ b))
                return abs(g(a0, b0)) > 1e-6 or f(a0, b0) * f(a1, b1) > 0.0
            S.guard(np.concatenate(ix), sense)

        def keep_dirs(A, B):
            """Two directions that already run along each other keep doing so the same way round."""
            def sense(z0, z1, fa=A[1], fb=B[1]):
                try:
                    a0, b0, a1, b1 = fa(z0)[0], fb(z0)[0], fa(z1)[0], fb(z1)[0]
                except Degenerate:
                    return False
                n0 = math.sqrt(float(a0 @ a0) * float(b0 @ b0))
                return n0 < TINY or abs(pl.cross(a0, b0)) > 1e-6 * n0 or float(a0 @ b0) * float(a1 @ b1) > 0.0
            S.guard(np.concatenate([A[0], B[0]]), sense)

        tracked = []

        def track(rel, row, st):
            """A touching place that moves along its curve: followed from sub-step to sub-step, and never
            off the curve's end (a state that already lost it is let be)."""
            locate = row[1].locate

            def follow(z0, z1, locate=locate, st=st):
                try:
                    t, ok = locate(z1)
                    if not ok:
                        return not locate(z0)[1]
                except Degenerate:
                    return False
                st[:] = t if isinstance(t, tuple) else [t]
                return True
            S.guard(row[0], follow)
            tracked.append((rel, st, locate))

        for rel in sorted(self.relations, key=lambda r: r["id"]):
            rid, t, on = rel["id"], rel["t"], rel["on"]
            key = lambda k=0: (1, rid, k)
            if t == "coincident":
                if on[1] == "O":
                    S.row(key(0), rid, row_coord(pix(on[0]), pl.ex))
                    S.row(key(1), rid, row_coord(pix(on[0]), pl.ey))
                elif rel in apart and pf(on[0]) != pf(on[1]):
                    S.row(key(0), rid, row_axis(pix(on[0]), pix(on[1]), pl.ex))
                    S.row(key(1), rid, row_axis(pix(on[0]), pix(on[1]), pl.ey))
            elif t == "midpoint":
                ia, ib = lix(on[1])
                S.row(key(0), rid, row_mid(pix(on[0]), ia, ib, pl.ex))
                S.row(key(1), rid, row_mid(pix(on[0]), ia, ib, pl.ey))
            elif t == "equal":
                if not isinstance(on[0], list) and on[0] in rcol:
                    S.row(key(), rid, row_diff(rcol[on[0]], rcol[on[1]]))
                else:
                    S.row(key(), rid, row_equal_len(*lix(on[0]), *lix(on[1])))
            elif t == "symmetric":
                ia, ib = lix(on[2])
                S.row(key(0), rid, row_sym_perp(pix(on[0]), pix(on[1]), ia, ib))
                S.row(key(1), rid, row_sym_mid(pl, pix(on[0]), pix(on[1]), ia, ib))
            elif t == "fix":
                S.row(key(0), rid, row_coord(pix(on[0]), pl.ex, rel["at"][0] / scale))
                S.row(key(1), rid, row_coord(pix(on[0]), pl.ey, rel["at"][1] / scale))
            elif t == "on" and self._what(on[1]) == "spline":
                S.row(key(), rid, row_on_spline(pl, pix(on[0]), cvix(on[1]), self.basis(on[1])))
            elif t == "on":
                if self._what(on[1]) in ("line", "axis", "pair"):
                    S.row(key(), rid, row_ptline(pl, pix(on[0]), *lix(on[1])))
                else:
                    S.row(key(), rid, row_circle(pix(on[0]), pix(self.curves[on[1]]["c"]), rcol[on[1]], pl.ex))
            elif t in ("horizontal", "vertical"):
                a, b = lix(on[0]) if len(on) == 1 else (pix(on[0]), pix(on[1]))
                S.row(key(), rid, row_axis(a, b, pl.ey if t == "horizontal" else pl.ex))
            elif t in ("parallel", "perpendicular"):
                ix = lix(on[0]) + lix(on[1])
                S.row(key(), rid, row_sin(pl, *ix) if t == "parallel" else row_cos(*ix))
                keep_sense(ix, t == "parallel")
            elif t in ("tangent", "curvature") and "end" in rel:
                # a free-form curve's end: G1 (and G2) with the line, arc or curve end it sits on
                e0, e1, e2, fac = self.spline_end(on[0], rel["end"][0])
                if pf(e0) == pf(e1):
                    raise SketchError(f"curve {on[0]}: its first two points are joined")
                i0, i1 = pix(e0), pix(e1)
                i2 = pix(e2) if e2 is not None else None
                g2 = t == "curvature" and fac != 0.0 and i2 is not None
                kind = self._what(on[1])
                if kind in ("line", "axis", "pair"):
                    ix = (i0, i1) + lix(on[1])
                    S.row(key(0), rid, row_sin(pl, *ix))
                    keep_sense(ix, True)
                    if g2:
                        # no curvature: the 3rd CV on the line of the first two (as a distance: it drops
                        # straight onto it, and stretching the first leg can't serve the row), further on
                        S.row(key(1), rid, row_ptline(pl, i2, i0, i1))
                        S.guard(np.concatenate([i0, i1, i2]),
                                lambda z0, z1, i0=i0, i1=i1, i2=i2:
                                float((z1[i2] - z1[i1]) @ (z1[i1] - z1[i0])) > 0.0
                                or float((z0[i2] - z0[i1]) @ (z0[i1] - z0[i0])) <= 0.0)
                elif kind in ROUND:
                    ic, ir, side = pix(self.curves[on[1]]["c"]), rcol[on[1]], rel["side"]
                    S.row(key(0), rid, row_tan_at(i0, ic, i0, i1))

                    def centre_side(z0, z1, i0=i0, i1=i1, ic=ic, side=side):
                        try:
                            u, _ = _dir(z1, i0, i1)
                        except Degenerate:
                            return False
                        return side * pl.cross(u, z1[ic] - z1[i0]) > 0.0
                    S.guard(np.concatenate([i0, i1, ic]), centre_side)
                    if g2:
                        S.row(key(1), rid, row_curv(pl, i0, i1, i2, fac, ir=ir, side=float(side)))
                elif len(rel["end"]) == 1:
                    # its end in the other free-form curve's middle: along it there, and with its bend
                    cv2, b2 = cvix(on[1]), self.basis(on[1])
                    A, B = dir_line(i0, i1), dir_spline(i0, cv2, b2)
                    S.row(key(0), rid, row_sin_dirs(pl, A, B))
                    keep_dirs(A, B)
                    if g2:
                        S.row(key(1), rid, row_kappa(kap_end(pl, i0, i1, i2, fac), kap_spline(pl, i0, cv2, b2),
                                                     float(rel.get("sense", 1))))
                else:
                    f0, f1, f2, fac2 = self.spline_end(on[1], rel["end"][1])
                    if pf(f0) == pf(f1):
                        raise SketchError(f"curve {on[1]}: its first two points are joined")
                    j0, j1 = pix(f0), pix(f1)
                    ix = (i0, i1, j0, j1)
                    S.row(key(0), rid, row_sin(pl, *ix))
                    keep_sense(ix, True)
                    if g2 and f2 is not None and fac2 != 0.0:
                        S.row(key(1), rid, row_curv(pl, i0, i1, i2, fac, other=(j0, j1, pix(f2), rel["sense"] * fac2)))
            elif t in ("tangent", "curvature") and rel.get("mid"):
                # a line, an arc or circle, or another free-form curve touching the free-form curve on[0]
                # in its middle: at a point the two share, else where it runs along the line / is nearest the centre
                cv, bs = cvix(on[0]), self.basis(on[0])
                kind = self._what(on[1])
                p = shared(on[0], on[1])
                lin = kind in ("line", "axis", "pair")
                if p is None and rel.get("slide") and kind == "spline" and t == "tangent":
                    cv2, b2 = cvix(on[1]), self.basis(on[1])
                    st = [float(rel.get("u", 0.5 * (bs.t0 + bs.t1))), float(rel.get("v", 0.5 * (b2.t0 + b2.t1)))]
                    row = row_tan_splines(pl, cv, bs, cv2, b2, st)
                    S.row(key(0), rid, row)
                    track(rel, row, st)
                elif p is None and rid in ucol:
                    b2, iu = self.basis(on[1]), ucol[rid]
                    for k, row in enumerate(rows_kiss(pl, cv, bs, cvix(on[1]), b2, iu, iu + 1, float(rel.get("sense", 1)))):
                        S.row(key(k), rid, row)

                    def on_curves(z0, z1, iu=iu, ends=[(b_.t0, b_.t1) if not b_.cyclic else None for b_ in (bs, b2)]):
                        """The kissing place stays on both curves (never off an open curve's end)."""
                        return all(e is None or e[0] <= z1[iu + k] <= e[1] or not e[0] <= z0[iu + k] <= e[1]
                                   for k, e in enumerate(ends))
                    S.guard(np.array([iu, iu + 1]), on_curves)
                elif p is None and rel.get("slide") and t == "curvature" and (lin or (kind in ROUND and rel.get("side"))):
                    st = [float(rel.get("u", 0.5 * (bs.t0 + bs.t1)))]
                    two = rows_curv_line_spline(pl, *lix(on[1]), cv, bs, st) if lin else \
                        rows_curv_round_spline(pl, pix(self.curves[on[1]]["c"]), rcol[on[1]], cv, bs, st, float(rel["side"]))
                    S.row(key(0), rid, two[0])
                    S.row(key(1), rid, two[1])
                    track(rel, two[0], st)
                elif p is None and (kind == "spline" or t == "curvature"):
                    S.row(key(0), rid, row_never())     # the point it stood on is gone
                elif p is not None:
                    ip = pix(p)
                    if rid in ucol:                     # (a point on both since: the place is that point, these rest)
                        for k in (0, 1):
                            S.row(key(8 + k), rid, row_value(ucol[rid] + k, float(z[ucol[rid] + k])))
                    A = dir_line(*lix(on[1])) if kind in ("line", "axis", "pair") else \
                        dir_round(pl, ip, pix(self.curves[on[1]]["c"])) if kind in ROUND else \
                        dir_spline(ip, cvix(on[1]), self.basis(on[1]))
                    B = dir_spline(ip, cv, bs)
                    S.row(key(0), rid, row_sin_dirs(pl, A, B))
                    keep_dirs(A, B)
                    if t == "curvature" and kind in ROUND:
                        S.row(key(1), rid, row_osculate(pl, ip, pix(self.curves[on[1]]["c"]), cv, bs))
                    elif t == "curvature" and lin:
                        S.row(key(1), rid, kap_spline(pl, ip, cv, bs))      # (no curvature there)
                    elif t == "curvature":
                        S.row(key(1), rid, row_kappa(kap_spline(pl, ip, cv, bs),
                                                     kap_spline(pl, ip, cvix(on[1]), self.basis(on[1])),
                                                     float(rel.get("sense", 1))))
                else:
                    st = [float(rel.get("u", 0.5 * (bs.t0 + bs.t1)))]
                    row = row_tan_line_spline(pl, *lix(on[1]), cv, bs, st) if kind in ("line", "axis", "pair") else \
                        row_tan_round_spline(pix(self.curves[on[1]]["c"]), rcol[on[1]], cv, bs, st, pl.ex)
                    S.row(key(0), rid, row)
                    track(rel, row, st)
            elif t == "tangent" and "side" in rel:
                ia, ib = lix(on[0])
                ic, ir, side = pix(self.curves[on[1]]["c"]), rcol[on[1]], rel["side"]
                p = shared(on[0], on[1])
                if p is None:
                    S.row(key(), rid, row_ptline(pl, ic, ia, ib, 0.0, ir, float(side)))
                else:
                    ip = pix(p)
                    S.row(key(), rid, row_tan_at(ip, ic, ia, ib))

                    def same_side(z0, z1, ip=ip, ic=ic, ia=ia, ib=ib, side=side):
                        try:
                            u, _ = _dir(z1, ia, ib)
                        except Degenerate:
                            return False
                        return side * pl.cross(u, z1[ic] - z1[ip]) > 0.0
                    S.guard(np.concatenate([ip, ic, ia, ib]), same_side)
            elif t == "tangent":
                c1, c2 = pix(self.curves[on[0]]["c"]), pix(self.curves[on[1]]["c"])
                s1, s2 = rel["signs"]
                p = shared(on[0], on[1])
                if p is None:
                    S.row(key(), rid, row_cc(c1, rcol[on[0]], c2, rcol[on[1]], float(s1), float(s2), pl.ex))
                else:
                    ip = pix(p)
                    S.row(key(), rid, row_sin(pl, c1, ip, c2, ip))
                    S.guard(np.concatenate([ip, c1, c2]),
                            lambda z0, z1, ip=ip, c1=c1, c2=c2, want=-s1 * s2:
                            want * float((z1[ip] - z1[c1]) @ (z1[ip] - z1[c2])) > 0.0)
            elif t == "distance":
                v = rel["value"] / scale
                if self._what(on[1]) in ("line", "axis", "pair"):
                    S.row(key(), rid, row_ptline(pl, pix(on[0]), *lix(on[1]), rel["sign"] * v))
                elif "axis" in rel:
                    S.row(key(), rid, row_axis(pix(on[0]), pix(on[1]), pl.ex if rel["axis"] == "x" else pl.ey,
                                               rel["sign"] * v))
                else:
                    S.row(key(), rid, row_dist(pix(on[0]), pix(on[1]), v, pl.ex))
            elif t == "length" and self._what(on[0]) == "spline":
                g, D = self.basis(on[0]).gauss()
                S.row(key(), rid, row_spline_len(cvix(on[0]), g, D, rel["value"] / scale))
            elif t == "radius" and "u" in rel:
                _, r1, r2 = self.basis(on[0]).rows(rel["u"], 2)
                S.row(key(), rid, row_spline_radius(pl, cvix(on[0]), r1, r2, rel["sign"], rel["value"] / scale))
            elif t == "length" and self._what(on[0]) == "arc":
                c = self.curves[on[0]]
                S.row(key(), rid, row_arclen(pl, pix(c["c"]), pix(c["s"]), pix(c["e"]), rcol[on[0]], rel["value"] / scale))
            elif t == "length":
                S.row(key(), rid, row_dist(*lix(on[0]), rel["value"] / scale, pl.ex))
            elif t == "angle":
                a, b = lix(on[0]), lix(on[1])
                a = a[::-1] if rel["rev"][0] else a
                b = b[::-1] if rel["rev"][1] else b
                S.row(key(), rid, row_angle(pl, *a, *b, rel["sign"] * math.radians(rel["value"])))
            elif t == "radius":
                S.row(key(), rid, row_value(rcol[on[0]], rel["value"] / scale))
        return S, {"scale": scale, "col": col, "rcol": rcol, "ucol": ucol, "pf": pf, "lf": lf, "redundant": redundant,
                   "track": tracked}

    def _take(self, S, m):
        """The solved state back into the sketch; joined points made identical."""
        scale = m["scale"]
        for p in self.points:
            c = m["col"][m["pf"](p)]
            self.points[p] = [float(S.z[c] * scale), float(S.z[c + 1] * scale)]
        for cid, c in m["rcol"].items():
            self.curves[cid]["r"] = float(S.z[c] * scale)
        for p in self.points:
            q = m["lf"](p)
            if q != p and float(np.abs(self.pos(p) - self.pos(q)).max()) <= MERGE_TOL * scale:
                self.points[p] = list(self.points[q])
        for rel in self.relations:
            if rel["id"] in m["ucol"]:
                c = m["ucol"][rel["id"]]
                for k, name in enumerate(("u", "v")):
                    bs = self.basis(rel["on"][k])
                    x = float(S.z[c + k])
                    rel[name] = bs.t0 + (x - bs.t0) % (bs.t1 - bs.t0) if bs.cyclic else min(max(x, bs.t0), bs.t1)
        for rel, st, locate in m["track"]:              # where a line or circle touches a curve's middle now
            try:
                t, ok = locate(S.z)
            except Degenerate:
                continue
            if ok and isinstance(t, tuple):
                rel["u"], rel["v"] = float(t[0]), float(t[1])
            elif ok:
                rel["u"] = float(t)

    def _report(self, S, m, info):
        rel_of = lambda row: row.rel
        problems = list(m["redundant"])
        seen = {}
        for row, kind, group in info["dependent"]:
            kind = "structure" if row.key[0] == 0 else kind
            e = seen.get(row.rel)
            if e is None:
                e = seen[row.rel] = {"relation": row.rel, "kind": kind, "with": []}
                problems.append(e)
            elif kind == "conflict":
                e["kind"] = kind
            e["with"] = sorted(set(e["with"]) | {rel_of(g) for g in group if rel_of(g) != row.rel})
        lost = set()                                    # touching a curve's middle, and the curve runs along it nowhere
        for rel, st, locate in m["track"]:
            try:
                if not locate(S.z)[1]:
                    lost.add(rel["id"])
            except Degenerate:
                lost.add(rel["id"])
        unsolved = sorted({row.rel for row in info["unsolved"]} | lost)
        problems += [{"relation": r, "kind": "unsolved", "with": []} for r in unsolved]
        problems.sort(key=lambda e: e["relation"])
        free, state = {}, {}
        for p in self.points:
            c = m["col"][m["pf"](p)]
            free[p] = [bool(info["free"][c]), bool(info["free"][c + 1])] if c < S.n else [False, False]
        for cid, c in self.curves.items():
            pts = c["p"] if c["t"] in ("line", "spline") else [c["c"]] + ([c["s"], c["e"]] if c["t"] == "arc" else [])
            loose = any(any(free[p]) for p in pts) or (cid in m["rcol"] and bool(info["free"][m["rcol"][cid]]))
            state[cid] = "free" if loose else "fixed"
        pick = lambda kind: [e["relation"] for e in problems if e["kind"] == kind]
        conflicting = pick("conflict") + pick("structure")
        suggest = max(conflicting or unsolved or pick("redundant") or [0]) or None
        info = dict(info, solved=bool(info["solved"]) and not lost)
        return {"ok": bool(info["solved"]) and not conflicting, "solved": bool(info["solved"]),
                "dof": int(info["dof"]), "redundant": pick("redundant"), "conflicting": conflicting,
                "unsolved": unsolved, "problems": problems, "suggest": suggest,
                "free": free, "state": state, "reached": float(info["reached"]),
                "pieces": info["pieces"], "iterations": info["iterations"], "substeps": info["substeps"]}

    def solve(self, diagnose=True):
        """Bring the sketch onto its relations, from where it is. Returns
          ok           solved and nothing conflicts
          solved       every piece reached its relations (a piece that could
                       not is left where it was; its relations are `unsolved`)
          dof          freedoms left
          redundant, conflicting, unsolved     relation ids
          problems     [{"relation", "kind", "with": the older relations it
                       clashes with or repeats}]; "relation" is the one to remove
          suggest      the newest conflicting (else unsolved, else redundant) relation
          free         point id -> [u free, v free];  state: curve id -> "free" | "fixed"
          pieces, iterations, substeps"""
        S, m = self._build()
        info = S.solve(diagnose=diagnose)
        self._take(S, m)
        return self._report(S, m, info)

    def check(self, loose=False):
        """solve()'s report for the sketch as it is, moving nothing. loose: the
        relations that depend on older ones are named even before the sketch
        is solved (as redundant or conflicting by where it is now)."""
        S, m = self._build()
        return self._report(S, m, S.solve(step=False, loose=loose))

    def drag(self, points=None, radii=None, diagnose=True):
        """Move points ({id: (u, v)}) and radii ({curve id: r}) to where the
        mouse wants them; the rest gives way by the shortest move. Returns
        solve()'s report; "reached" is the share of the way the drag got
        (below 1: the relations, or a flip, stopped it)."""
        S, m = self._build()
        targets = {}
        for p, uv in (points or {}).items():
            c = m["col"][m["pf"](p)]
            if c >= S.n:                                # (a held point stays)
                continue
            targets[c], targets[c + 1] = float(uv[0]) / m["scale"], float(uv[1]) / m["scale"]
        for cid, r in (radii or {}).items():
            targets[m["rcol"][cid]] = float(r) / m["scale"]
        info = S.solve(targets=targets, diagnose=diagnose)
        self._take(S, m)
        return self._report(S, m, info)


# --------------------------------------------------------------------------
# Several sketches in one system
# --------------------------------------------------------------------------

class _View:
    """One member's part of a joint system, as its own system looks."""

    def __init__(self, z, n):
        self.z, self.n = z, n


def columns(sk):
    """What solve_joint's links are told by: {"scale", "n", "points": {the
    point every joined point stands for: its first column}, "radii": {curve:
    column}, "of": point -> the point it stands for}; only unknowns."""
    S, m = sk._build()
    reps = {}
    for q in sk.points:
        rep = m["pf"](q)
        if m["col"][rep] < S.n:
            reps[rep] = int(m["col"][rep])
    return {"scale": float(m["scale"]), "n": int(S.n), "points": reps, "radii": {c: int(i) for c, i in m["rcol"].items()},
            "of": {q: m["pf"](q) for q in sk.points}}


def solve_joint(sketches, links, diagnose=True):
    """Solve several sketches as one system: a held point of one (a reference
    onto another's geometry) is no constant then but follows that other
    sketch's unknowns, so a relation in the one moves the other.
    links: [{"a": the member with the held point, "p": that point, "b": the
    member it follows, "at": (u, v) where the reference is now, "d": {column
    of b (columns()): (du, dv) per unit of it}}] -- the reference's place as
    a linear function of b's unknowns about where b is now (exact for a
    point, a line or a free curve dropped onto a's plane; else the caller
    links again where the solve ends and repeats).
    Returns {"ok", "solved", "dof", "reports": [each member's own report, as
    Sketch.solve gives it; "dof" there is the whole system's], "broken":
    [(a, p)] links the relations do not let hold}. Where relations of two
    sketches clash, the one in the sketch that refers to the other is the
    one named (the sketch referred to is the older ground)."""
    built = [sk._build() for sk in sketches]
    live = [dict() for _ in sketches]                   # member -> {its constant column: the link}
    for ln in links:
        S, m = built[ln["a"]]
        c = m["col"][m["pf"](ln["p"])]
        if c >= S.n and ln["b"] != ln["a"]:
            live[ln["a"]].setdefault(int(c), ln)
    maps, N = [], 0
    for (S, m), lv in zip(built, live):                 # every member's unknowns, then its live columns
        mp = np.full(len(S.z), -1, dtype=np.intp)
        mp[:S.n] = N + np.arange(S.n)
        N += S.n
        for c in sorted(lv):
            mp[c], mp[c + 1] = N, N + 1
            N += 2
        maps.append(mp)
    total = N
    for (S, m), mp in zip(built, maps):                 # the constants after all unknowns
        rest = np.nonzero(mp < 0)[0]
        mp[rest] = total + np.arange(len(rest))
        total += len(rest)
    Z = np.zeros(total)
    for (S, m), mp in zip(built, maps):
        Z[mp] = S.z
    J = System(Z, N)
    rank = [0] * len(sketches)                          # a sketch that is referred to comes first: where relations
    for _ in sketches:                                  # clash, the one in the sketch that refers gives way
        for k, lv in enumerate(live):
            for ln in lv.values():
                rank[k] = max(rank[k], rank[ln["b"]] + 1) if rank[ln["b"]] < len(sketches) else rank[k]

    def wrap(fn, mp):
        return lambda z: fn(z[mp])
    for k, ((S, m), mp) in enumerate(zip(built, maps)):
        for row in S.rows:
            J.row((1, rank[k], k, row.key), (k, row.rel), (mp[row.ix], wrap(row.fn, mp)))
        for ix, fn in S.guards:
            J.guard(mp[ix], (lambda z0, z1, fn=fn, mp=mp: fn(z0[mp], z1[mp])))
    for k, lv in enumerate(live):
        (S, m), mp = built[k], maps[k]
        for c, ln in sorted(lv.items()):
            Sb, mb = built[ln["b"]]
            cols = sorted(int(x) for x in ln["d"] if int(x) < Sb.n)
            jb = maps[ln["b"]][cols] if cols else np.zeros(0, dtype=np.intp)
            z0 = Z[jb].copy()
            for ax in (0, 1):
                coef = np.array([ln["d"][x][ax] for x in cols], float) * (mb["scale"] / m["scale"])
                at = float(ln["at"][ax]) / m["scale"]
                j = int(mp[c + ax])
                Z[j] = J.z[j] = at
                ix = np.concatenate([[j], jb]).astype(np.intp)
                g = np.concatenate([[1.0], -coef])
                J.row((0, 0, k, (c, ax)), ("link", k, ln["p"]),
                      (ix, (lambda z, j=j, at=at, coef=coef, jb=jb, z0=z0, g=g: (z[j] - at - float(coef @ (z[jb] - z0)), g))))
    info = J.solve(diagnose=diagnose)
    reports, broken = [], set()
    for row, kind, group in info["dependent"]:
        if row.rel[0] == "link" and kind == "conflict":
            broken.add((row.rel[1], row.rel[2]))
    for row in info["unsolved"]:
        if row.rel[0] == "link":
            broken.add((row.rel[1], row.rel[2]))
    for k, ((S, m), mp) in enumerate(zip(built, maps)):
        view = _View(J.z[mp], S.n)
        sketches[k]._take(view, m)
        mine = lambda row: row.rel[0] == k
        own = lambda row: _Row(row.key, row.rel[1], row.ix, row.fn)
        part = dict(info, free=np.asarray(info["free"])[mp[:S.n]],
                    dependent=[(own(row), kind, [own(g) for g in group if mine(g)])
                               for row, kind, group in info["dependent"] if mine(row)],
                    unsolved=[own(row) for row in info["unsolved"] if mine(row)])
        reports.append(sketches[k]._report(view, m, part))
    return {"ok": bool(info["solved"]) and not broken and all(not r["conflicting"] for r in reports),
            "solved": bool(info["solved"]), "dof": int(info["dof"]), "reports": reports, "broken": sorted(broken)}
