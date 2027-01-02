"""Fit a SubD cage to NURBS with a chosen degree and span count (Mesh to BREP, CV Patch Fit and Curve).

A mesh is often quicker to snap onto a scan than a NURBS patch; once its
Subdivision Surface follows the scan it is turned into NURBS here. The source
is exact: on a regular quad grid Catmull-Clark is the uniform cubic B-spline
on the cage (mesh_brep.subd_limit_cvs, sharp borders), and Blender subdivides
a chain of loose edges as the uniform cubic B-spline on its vertices (ends
kept: the same phantom 2 P0 - P1 rule; a closed chain is the periodic one).
A chain without the modifier stands for the cubic through its vertices.

That exact surface or curve is sampled at its own parameters and fitted by
least squares with clamped uniform knots of the chosen degree and spans.
The surface's four edges are fitted first, each as a curve with its corners
kept, and the inside then with the edges held, so a patch edge depends only
on the limit surface's edge (neighbouring patches fitted alike meet). With
degree 3 and as many spans as the cage has faces (or a multiple) the fit holds
the source and is exact; By Tolerance stops there at the latest.

By Tolerance takes the fewest spans each way whose fit stays within the
tolerance: each direction's count from the rows along it (half the tolerance
each), then both raised together until the patch fits. The deviation is
measured against the exact source at a grid three times denser than the
fit's samples (parameter to parameter: an upper bound on the distance)."""

import numpy as np

from . import geom

MAX_SPANS = 64


# ---------------------------------------------------------------------------
# exact sources
# ---------------------------------------------------------------------------

def _uniform_cubic_open(P):
    """(CVs, knots) of the clamped cubic B-spline that is Blender's subdivision limit of an open vertex chain P
    (n >= 2 points; the curve runs over [0, 1], one span per edge)."""
    from .mesh_brep import subd_limit_cvs
    P = np.asarray(P, float)
    if len(P) == 2:                                      # one edge: the straight line, as a cubic
        Q = np.array([P[0] + (P[1] - P[0]) * k / 3.0 for k in range(4)])
        return Q, geom.clamped_uniform_knots(4, 3)
    Q = subd_limit_cvs(P, 0)
    return Q, geom.clamped_uniform_knots(len(Q), 3)


def _interp_open(P):
    """(CVs, knots, degree) of the clamped B-spline through the points P (chord-length parameters, knots by
    averaging, degree 3 or n - 1 for fewer points)."""
    n = len(P)
    p = min(3, n - 1)
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(d)]) / max(d.sum(), 1e-300)
    U = [0.0] * (p + 1) + [float(np.mean(t[j:j + p])) for j in range(1, n - p)] + [1.0] * (p + 1)
    return np.linalg.solve(geom.interp_matrix(t, U, p, n), P), U, p


class CurveSource:
    """A vertex chain as a curve: with subdivision the exact limit curve (the uniform cubic B-spline on the
    vertices, ends kept, or the periodic one), without it the cubic through the vertices."""

    def __init__(self, P, closed, subd=True):
        from .curvetools import Basis
        self.P = np.asarray(P, float)
        self.closed = bool(closed)
        self.subd = bool(subd)
        n = len(self.P)
        self.spans = n if self.closed else max(1, n - 1)
        if self.closed:
            self.B = Basis(n, 3, True)
            # without subdivision: the periodic cubic through the vertices (at t = k / n, a circulant system)
            self.X = self.P if subd else np.linalg.solve(self.B.matrix(np.arange(n) / n), self.P)
        elif subd:
            self.Q, self.U = _uniform_cubic_open(self.P)
            self.p = 3
        else:
            self.Q, self.U, self.p = _interp_open(self.P)

    def at(self, t):
        t = np.asarray(t, float)
        if self.closed:
            return self.B.matrix(t) @ self.X
        return geom.interp_matrix(np.clip(t, 0.0, 1.0), self.U, self.p, len(self.Q)) @ self.Q

    def end_tangents(self):
        if self.closed:
            return None
        a, b = self.Q[1] - self.Q[0], self.Q[-1] - self.Q[-2]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-15 or nb < 1e-15:
            return None
        return a / na, b / nb


def fit_curve(src, degree, spans=0, tol=1e-4, keep_tangents=True):
    """(CVs in world space, degree, error, closed) of a uniform B-spline fitted to the CurveSource: `spans`
    spans (0: the fewest within tol). Open curves keep their end points (and end directions)."""
    from . import curvetools
    deg = max(1, min(curvetools.MAX_DEGREE, int(degree)))
    per = 48
    m = max(64, per * src.spans, 8 * (int(spans) + deg))
    ts = np.linspace(0.0, 1.0, m + 1)
    if src.closed:
        ts = ts[:-1]
    S = src.at(ts)
    check = src.at(np.linspace(0.0, 1.0, 4 * m + 1))         # dense polyline of the exact curve
    tangents = src.end_tangents() if keep_tangents else None
    if src.closed:
        n_cvs = max(deg + 1, int(spans)) if spans else 0
    else:
        n_cvs = deg + max(1, int(spans)) if spans else 0
    X, e = curvetools.fit_auto(S, deg, src.closed, tangents, tol, n_cvs, max_cvs=MAX_SPANS + deg,
                               ts0=ts, check=check)
    return X, deg, float(e), src.closed


# ---------------------------------------------------------------------------
# surface fit
# ---------------------------------------------------------------------------

def basis_matrix(t, U, p, n):
    """B-spline basis (len(t) x n) of degree p, knots U at the parameters t: geom.interp_matrix, vectorised."""
    t = np.asarray(t, float)
    U = np.asarray(U, float)
    span = np.clip(np.searchsorted(U, t, side="right") - 1, p, n - 1)
    N = np.zeros((len(t), p + 1))
    N[:, 0] = 1.0
    left, right = np.zeros_like(N), np.zeros_like(N)
    for j in range(1, p + 1):
        left[:, j] = t - U[span + 1 - j]
        right[:, j] = U[span + j] - t
        saved = np.zeros(len(t))
        for r in range(j):
            den = right[:, r + 1] + left[:, j - r]
            tmp = np.divide(N[:, r], den, out=np.zeros(len(t)), where=den != 0.0)
            N[:, r] = saved + right[:, r + 1] * tmp
            saved = left[:, j - r] * tmp
        N[:, j] = saved
    A = np.zeros((len(t), n))
    rows = np.arange(len(t))
    for k in range(p + 1):
        A[rows, span - p + k] = N[:, k]
    return A


def _tensor(Au, C, Av):
    """Points (a x b x 3) of the tensor-product net C under the basis rows Au, Av: two matrix products."""
    nu, nv = C.shape[:2]
    T = (Au @ C.reshape(nu, -1)).reshape(-1, nv, 3)             # (a, nv, 3)
    return np.matmul(Av, T)                                     # (a, b, 3): Av (b, nv) on each (nv, 3)


_GRID_BASIS = {}


def grid_basis(m, n, p):
    """basis_matrix at m evenly spread parameters on [0, 1], clamped uniform knots, n CVs (cached)."""
    key = (m, n, p)
    if key not in _GRID_BASIS:
        if len(_GRID_BASIS) > 256:
            _GRID_BASIS.clear()
        _GRID_BASIS[key] = basis_matrix(np.linspace(0.0, 1.0, m), geom.clamped_uniform_knots(n, p), p, n)
    return _GRID_BASIS[key]


def _fit_ends_kept(A, Y):
    """Least squares X (n x k) for A X ~ Y with X[0] = Y[0], X[-1] = Y[-1] (A's first and last rows are the
    clamped ends: t = 0 and 1)."""
    n = A.shape[1]
    X = np.empty((n, Y.shape[1]))
    X[0], X[-1] = Y[0], Y[-1]
    if n > 2:
        R = Y - np.outer(A[:, 0], X[0]) - np.outer(A[:, -1], X[-1])
        X[1:-1] = np.linalg.lstsq(A[:, 1:-1], R, rcond=None)[0]
    return X


class SurfaceSource:
    """The exact cubic B-spline surface (CVs nu x nv x 3, clamped uniform knots on [0, 1] each way)."""

    def __init__(self, C):
        self.C = np.asarray(C, float)
        self.nu, self.nv = self.C.shape[:2]
        self.Ku = geom.clamped_uniform_knots(self.nu, 3)
        self.Kv = geom.clamped_uniform_knots(self.nv, 3)
        self.spans = (self.nu - 3, self.nv - 3)
        self._grids = {}

    def grid(self, mu, mv, rows=None):
        """The surface at mu x mv evenly spread parameters (cached), or only the u rows `rows` (a slice)."""
        if rows is not None:
            Au = grid_basis(mu, self.nu, 3)[rows]
            return _tensor(Au, self.C, grid_basis(mv, self.nv, 3))
        if (mu, mv) not in self._grids:
            if len(self._grids) > 8:
                self._grids.clear()
            self._grids[mu, mv] = _tensor(grid_basis(mu, self.nu, 3), self.C,
                                            grid_basis(mv, self.nv, 3))
        return self._grids[mu, mv]


def _samples(spans_src, n_fit):
    return max(40, 8 * spans_src, 4 * n_fit)


def fit_surface(src, du, dv, su, sv):
    """CVs (du + su) x (dv + sv) x 3 of the clamped uniform B-spline fitted to the SurfaceSource, its four
    edges fitted first with the corners kept, the inside with the edges held."""
    nu, nv = du + su, dv + sv
    mu, mv = _samples(src.spans[0], nu), _samples(src.spans[1], nv)
    G = src.grid(mu, mv)                                        # (mu, mv, 3)
    Au, Av = grid_basis(mu, nu, du), grid_basis(mv, nv, dv)
    # along v for every sample row (rows 0 and -1 are the u = 0 / 1 edges, corners kept) ...
    Xv = _fit_ends_kept(Av, G.transpose(1, 0, 2).reshape(mv, -1)).reshape(nv, mu, 3)
    # ... then along u for every CV column: its first and last CVs are those edge rows' CVs (the v = 0 / 1 edges
    # are the CV columns 0 and -1, fitted from the edge samples alone as well)
    X = _fit_ends_kept(Au, Xv.transpose(1, 0, 2).reshape(mu, -1)).reshape(nu, nv, 3)
    return X


def surface_deviation(src, X, du, dv):
    """Largest distance between the fit and the source at matching parameters, on a grid three times denser
    than the fit's samples (offset from them)."""
    nu, nv = X.shape[:2]
    mu = 3 * _samples(src.spans[0], nu) + 1
    mv = 3 * _samples(src.spans[1], nv) + 1
    Au, Av = grid_basis(mu, nu, du), grid_basis(mv, nv, dv)
    worst = 0.0
    for a in range(0, mu, 64):                                   # in row blocks: no mu x mv x 3 temporaries twice
        S = src.grid(mu, mv, slice(a, a + 64))
        F = _tensor(Au[a:a + 64], X, Av)
        worst = max(worst, float(np.linalg.norm(S - F, axis=2).max()))
    return worst


def _row_error(src, axis, d, s):
    """Largest deviation of the rows along axis fitted (ends kept) with degree d, s spans."""
    n = d + s
    m = _samples(src.spans[axis], n)
    mo = _samples(src.spans[1 - axis], 4)                       # rows across the other way
    if axis == 0:
        Y, Yc = src.grid(m, mo), src.grid(3 * m + 1, mo)
    else:
        Y, Yc = src.grid(mo, m).transpose(1, 0, 2), src.grid(mo, 3 * m + 1).transpose(1, 0, 2)
    X = _fit_ends_kept(grid_basis(m, n, d), Y.reshape(m, -1))
    return float(np.linalg.norm((grid_basis(3 * m + 1, n, d) @ X).reshape(Yc.shape) - Yc, axis=2).max())


def _fewest(err, tol, cap):
    """The fewest spans s in [1, cap] with err(s) <= tol (doubling, then bisection); cap if none."""
    cache = {}

    def f(s):
        if s not in cache:
            cache[s] = err(s)
        return cache[s]
    s = 1
    while f(s) > tol and s < cap:
        s = min(cap, 2 * s)
    if f(s) > tol:
        return s
    lo = s // 2                                                 # f(lo) > tol (or lo = 0)
    while s - lo > 1:
        mid = (s + lo) // 2
        if f(mid) <= tol:
            s = mid
        else:
            lo = mid
    return s


def fit_surface_auto(src, du, dv, su=0, sv=0, tol=1e-4):
    """(CVs, su, sv, deviation): the fit with su x sv spans, or (su, sv 0) the fewest within tol."""
    if su and sv:
        X = fit_surface(src, du, dv, su, sv)
        return X, su, sv, surface_deviation(src, X, du, dv)

    def cap(axis, d):
        # degree 3 with the cage's spans is the source itself; another degree has no span count that holds a
        # C2 cubic with simple knots (degree 5 would need them triple)
        return src.spans[axis] if d == 3 else MAX_SPANS
    cu, cv = cap(0, du), cap(1, dv)
    su = _fewest(lambda s: _row_error(src, 0, du, s), 0.5 * tol, cu)
    sv = _fewest(lambda s: _row_error(src, 1, dv, s), 0.5 * tol, cv)
    while True:
        X = fit_surface(src, du, dv, su, sv)
        e = surface_deviation(src, X, du, dv)
        if e <= tol or (su >= cu and sv >= cv):
            return X, su, sv, e
        su, sv = min(cu, su + 1), min(cv, sv + 1)
