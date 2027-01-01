"""STEP (ISO 10303-21: AP203 / AP214 / AP242) import of B-rep models.

Reads MANIFOLD_SOLID_BREP, BREP_WITH_VOIDS and SHELL_BASED_SURFACE_MODEL
bodies and turns every ADVANCED_FACE into an exact trimmed NURBS face:

* Surfaces -- B-spline surfaces (rational, unclamped / periodic knots
  included) as they are. Analytic surfaces become exact rational NURBS sized
  to the face: PLANE, CYLINDRICAL_, CONICAL_, SPHERICAL_, TOROIDAL_SURFACE,
  SURFACE_OF_REVOLUTION, SURFACE_OF_LINEAR_EXTRUSION; OFFSET_SURFACE via the
  kernel's offset; RECTANGULAR_TRIMMED_SURFACE via its basis.
* Edges -- LINE, CIRCLE, ELLIPSE, B-spline (rational), POLYLINE, and the
  3D curve of SURFACE_CURVE / SEAM_CURVE / TRIMMED_CURVE, cut exactly
  between the edge's vertices (end points snapped onto them, so the two
  faces of an edge get the same curve).
* Faces are trimmed with their 3D edge loops by the kernel, the faces of a
  body are merged and stitched (solids come back as closed bodies).
* Free curves -- GEOMETRIC_CURVE_SETs and GEOMETRIC_SETs (as in wireframe
  representations), EDGE_BASED_WIREFRAME_MODELs and curves placed straight
  in a representation: B-spline, POLYLINE, CIRCLE, ELLIPSE, COMPOSITE_CURVE
  and TRIMMED_CURVE (trimmed by parameter or point, either sense) become
  exact NURBS splines of one curve object per set / representation.
  Curve sets that only annotations (PMI) use are left out.

Units (mm, cm, m, inch, foot...) are converted to Blender units, and
assembly placements (REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION,
MAPPED_ITEM) are applied as object transforms. Each body becomes one NURBS
object named after its product.
"""

import math
import os
import re
import time

import numpy as np

from . import curvejoin, curvetrim, store

# --------------------------------------------------------------------------
# Part 21 parser
# --------------------------------------------------------------------------

_ENTITY = re.compile(r"#(\d+)\s*=\s*([^;']*(?:'[^']*'[^;']*)*);")
_TOKEN = re.compile(r"'(?:[^']|'')*'|[(),]|[^\s(),']+")
_POINT = re.compile(r"^\s*CARTESIAN_POINT\s*\(\s*'(?:[^']|'')*'\s*,\s*\(([^)]*)\)\s*\)\s*$", re.S)


class Ref(int):
    pass


class Enum(str):
    pass


class Typed:
    def __init__(self, name, args):
        self.name, self.args = name, args


def _parse(text):
    """An entity's value: Typed, or for a complex one ((A(..) B(..) ...)) its parts by name."""
    top = []
    now, stack = top, []
    name = None                             # the Typed just read, whose arguments may follow
    for t in _TOKEN.findall(text):
        c = t[0]
        if c == ",":
            name = None
        elif c == "#":
            now.append(Ref(t[1:]))
        elif c == "(":
            new = []
            if name is not None:
                name.args = new
                name = None
            else:
                now.append(new)
            stack.append(now)
            now = new
        elif c == ")":
            name = None
            if not stack:
                raise ValueError(f"STEP syntax near: {text[:40]!r}")
            now = stack.pop()
        elif c == "'":
            now.append(t[1:-1].replace("''", "'"))
        elif c == "." and t[-1] == "." and len(t) > 2:
            now.append(Enum(t[1:-1]))
        elif t in ("$", "*"):
            now.append(None)
        elif c.isalpha() or c == "_":
            name = Typed(t, [])
            now.append(name)
        else:
            now.append(float(t))            # (raises ValueError on anything else)
    if stack or len(top) != 1:
        raise ValueError(f"STEP syntax near: {text[:40]!r}")
    e = top[0]
    return {t.name: t.args for t in e} if isinstance(e, list) else e


class StepFile:
    def __init__(self, text):
        d0 = text.find("DATA;")
        body = text[d0 + 5:] if d0 >= 0 else text
        self.raw = {int(m.group(1)): m.group(2) for m in _ENTITY.finditer(body)}
        self._cache = {}
        self._types = None

    def __getitem__(self, ref):
        ref = int(ref)
        e = self._cache.get(ref)
        if e is None:
            e = _parse(self.raw[ref])
            self._cache[ref] = e
        return e

    def type(self, ref):
        e = self[ref]
        return e.name if isinstance(e, Typed) else "COMPLEX"

    def args(self, ref, name=None):
        e = self[ref]
        if isinstance(e, Typed):
            return e.args
        return e.get(name) if name else None

    def has(self, ref, name):
        e = self[ref]
        return (e.name == name) if isinstance(e, Typed) else (name in e)

    def _index(self):
        """{type: refs of the simple entities of it}, refs of the complex ones, every ref's place in the file."""
        if self._types is None:
            simple, mixed = {}, []
            for k, raw in self.raw.items():
                name = raw[:raw.find("(")].strip()
                if name:
                    simple.setdefault(name, []).append(k)
                else:
                    mixed.append(k)
            self._types = simple, mixed, {k: i for i, k in enumerate(self.raw)}
        return self._types

    def of_type(self, *names):
        """Refs whose entity type is one of names (or which hold a part of one), in the file's order."""
        simple, mixed, place = self._index()
        out = [k for nm in dict.fromkeys(names) for k in simple.get(nm, ())]
        for k in mixed:
            raw = self.raw[k]
            if any(nm in raw for nm in names) and any(nm in self[k] for nm in names):
                out.append(k)
        return sorted(out, key=place.__getitem__)

    def point(self, ref):
        raw = self.raw[int(ref)]
        m = _POINT.match(raw)
        if m:
            return np.array([float(x) for x in m.group(1).split(",")], float)
        return np.array(self.args(ref)[1], float)

    def direction(self, ref):
        d = np.array(self.args(ref)[1], float)
        return d / np.linalg.norm(d)


# --------------------------------------------------------------------------
# Units, placements
# --------------------------------------------------------------------------

def length_factor(sf, ctx_ref):
    """Metres per file length unit, and radians per file angle unit, of a
    representation context. (0.001, 1.0) for millimetre / radian files."""
    L, A = 0.001, 1.0
    e = sf[ctx_ref]
    units = e.get("GLOBAL_UNIT_ASSIGNED_CONTEXT") if isinstance(e, dict) else None
    for u in (units[0] if units else []):
        ue = sf[u]
        if not isinstance(ue, dict):
            continue
        val = _unit_value(sf, u)
        if "LENGTH_UNIT" in ue and val is not None:
            L = val
        elif "PLANE_ANGLE_UNIT" in ue and val is not None:
            A = val
    return L, A


_SI = {"EXA": 1e18, "PETA": 1e15, "TERA": 1e12, "GIGA": 1e9, "MEGA": 1e6, "KILO": 1e3, "HECTO": 1e2, "DECA": 1e1,
       "DECI": 1e-1, "CENTI": 1e-2, "MILLI": 1e-3, "MICRO": 1e-6, "NANO": 1e-9, "PICO": 1e-12}


def _unit_value(sf, u):
    ue = sf[u]
    if not isinstance(ue, dict):
        return None
    if "SI_UNIT" in ue:
        pre, name = ue["SI_UNIT"]
        return _SI.get(str(pre), 1.0) if pre else 1.0
    if "CONVERSION_BASED_UNIT" in ue:
        _, mw = ue["CONVERSION_BASED_UNIT"]
        a = sf.args(mw)
        meas = a[0]
        v = float(meas.args[0]) if isinstance(meas, Typed) else float(meas)
        base = _unit_value(sf, a[1])
        return v * (base if base is not None else 1.0)
    return None


def uncertainty(sf, ctx_ref):
    e = sf[ctx_ref]
    if isinstance(e, dict) and "GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT" in e:
        for u in e["GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT"][0]:
            a = sf.args(u)
            if a and isinstance(a[0], Typed):
                return float(a[0].args[0])
    return None


def placement(sf, ref, f=1.0):
    """(origin, x, y, z) of an AXIS2_PLACEMENT_3D (lengths scaled by f)."""
    a = sf.args(ref)
    o = sf.point(a[1]) * f
    z = sf.direction(a[2]) if a[2] is not None else np.array([0.0, 0, 1])
    x = sf.direction(a[3]) if len(a) > 3 and a[3] is not None else None
    if x is None:
        x = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    y = np.array([z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]])
    return o, x, y, z


def placement_matrix(sf, ref, f=1.0):
    o, x, y, z = placement(sf, ref, f)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, o
    return M


# --------------------------------------------------------------------------
# Bezier spans (homogeneous rows) helpers
# --------------------------------------------------------------------------

def bspline_spans(Pw, U, p):
    """[(span, t0, t1)] Bezier spans of a B-spline with any knot vector
    (clamped or not): each span's CVs are blossoms of its polynomial piece
    (natext.deboor's steps, for all spans and all their CVs at once)."""
    P = np.array([np.asarray(x, float) for x in Pw])
    n = len(P) - 1
    ks = [k for k in range(p, n + 1) if not U[k + 1] - U[k] <= 1e-14 * max(1.0, abs(U[k + 1]))]
    if not ks:
        return []
    U = np.asarray(U, float)
    K = np.array(ks)
    i = np.arange(p + 1)
    d = np.repeat(P[K[:, None] - p + i][:, None], p + 1, axis=1)       # (span, CV, de Boor point, ...)
    for r in range(1, p + 1):
        # the r-th argument of a span's i-th blossom: its start p - i times, then its end
        t = np.where(r - 1 < p - i, U[K][:, None], U[K + 1][:, None])
        for j in range(p, r - 1, -1):
            q = K - p + j
            den = (U[q + p + 1 - r] - U[q])[:, None]
            a = np.where(den != 0, (t - U[q][:, None]) / np.where(den != 0, den, 1.0), 0.0)
            a = a.reshape(a.shape + (1,) * (P.ndim - 1))
            d[:, :, j] = (1.0 - a) * d[:, :, j - 1] + a * d[:, :, j]
    return [(d[m, :, p].copy(), float(U[k]), float(U[k + 1])) for m, k in enumerate(ks)]


def arc_spans(o, x, y, r1, r2, a0, a1):
    """Rational quadratic spans of an ellipse arc from angle a0 to a1 (a1 > a0)."""
    total = a1 - a0
    nseg = max(1, int(math.ceil(total / (math.pi / 2) - 1e-9)))
    out = []
    pt = lambda t: o + r1 * math.cos(t) * x + r2 * math.sin(t) * y
    for k in range(nseg):
        a, b = a0 + total * k / nseg, a0 + total * (k + 1) / nseg
        h = 0.5 * (b - a)
        w = math.cos(h)
        m = o + (r1 * math.cos(a + h) * x + r2 * math.sin(a + h) * y) / w
        out.append(np.array([[*pt(a), 1.0], [*(m * w), w], [*pt(b), 1.0]]))
    return out


def _cart(s):
    return s[:, :3] / s[:, 3:4]


def sub_spans(spans, ta, tb):
    """Exact piece [ta, tb] (ta < tb) of [(span, t0, t1)]."""
    out = []
    for s, t0, t1 in spans:
        if t1 <= ta + 1e-12 or t0 >= tb - 1e-12:
            continue
        a = max(0.0, (ta - t0) / (t1 - t0))
        b = min(1.0, (tb - t0) / (t1 - t0))
        seg = s
        if b < 1.0 - 1e-12:
            seg, _ = curvetrim.split_bezier(seg, b)
        if a > 1e-12:
            _, seg = curvetrim.split_bezier(seg, a / b if b > 0 else 0.0)
        out.append(seg)
    return out


_T9, _T17, _T129 = (np.linspace(0, 1, _n) for _n in (9, 17, 129))


def _sampled(spans, ts):
    """(span, sample, xyz) points of [(span, t0, t1)] at ts of each span."""
    if len({len(s) for s, _, _ in spans}) == 1:             # all spans at once
        H = curvejoin._bernstein(len(spans[0][0]) - 1, ts.tobytes()) @ np.array([s for s, _, _ in spans])
        return H[..., :3] / H[..., 3:]
    return np.array([curvejoin.eval_span(s, ts) for s, _, _ in spans])


def _foot(s, t, P):
    """(t, distance) of the point of span s nearest to P, by Newton steps from t."""
    for _ in range(30):
        C, dC = curvetrim.eval_d(s, t)
        h = 1e-6
        C2, dC2 = curvetrim.eval_d(s, min(1.0, t + h))
        dd = (dC2 - dC) / h
        r = C - P
        den = float(dC @ dC + r @ dd)
        if abs(den) < 1e-20:
            break
        t2 = float(np.clip(t - float(r @ dC) / den, 0.0, 1.0))
        if abs(t2 - t) < 1e-14:
            t = t2
            break
        t = t2
    return t, float(np.linalg.norm(curvetrim.eval_d(s, t)[0] - P))


def closest_param(spans, P):
    """Parameter of the point of [(span, t0, t1)] nearest to P, which is meant to be on the curve.
    The nearest sample can be on another pass of the curve (the two sides of a thin trailing edge, the
    far end of a narrow U): when its foot is off P, the other passes near P are tried too."""
    Q = _sampled(spans, _T17)
    D = np.linalg.norm(Q - P, axis=2)
    k, j = divmod(int(np.argmin(D)), len(_T17))
    t, best = _foot(spans[k][0], _T17[j], P)
    size = float(np.ptp(Q.reshape(-1, 3), axis=0).max())
    for ts in (_T17, _T129):
        if best <= 1e-7 * size:
            break
        if ts is _T129:
            Q = _sampled(spans, ts)
            D = np.linalg.norm(Q - P, axis=2)
        d = D.ravel()
        step = np.linalg.norm(np.diff(Q.reshape(-1, 3), axis=0), axis=1)
        reach = np.maximum(np.r_[0.0, step], np.r_[step, 0.0])
        low = (d <= np.r_[np.inf, d[:-1]]) & (d <= np.r_[d[1:], np.inf]) & (d - 2.0 * reach < best)
        at = np.flatnonzero(low)
        for i in at[np.argsort(d[at], kind="stable")]:
            if d[i] - 2.0 * reach[i] >= best:
                continue
            k2, j2 = divmod(int(i), len(ts))
            t2, r2 = _foot(spans[k2][0], ts[j2], P)
            if r2 < 0.5 * best:             # (clearly nearer: a closed curve's two ends are equally near)
                k, t, best = k2, t2, r2
    _, t0, t1 = spans[k]
    return t0 + t * (t1 - t0)


def spans_to_kernel(ext, spans):
    """Kernel curve holding these spans exactly (Bezier knots)."""
    q = max(len(s) - 1 for s in spans)
    spans = [curvejoin.elevate(s, q) for s in spans]
    for k in range(1, len(spans)):
        a, b = spans[k - 1][-1, 3], spans[k][0, 3]
        if b != 0:
            spans[k] = spans[k] * (a / b)
    rows = [spans[0][0]] + [r for s in spans for r in s[1:]]
    rows = np.array(rows)
    W = rows[:, 3]
    P = rows[:, :3] / W[:, None]
    n = len(spans)
    U = [0.0] * (q + 1) + [float(k) for k in range(1, n) for _ in range(q)] + [float(n)] * (q + 1)
    U = [u / n for u in U]
    rational = np.abs(W - W[0]).max() > 1e-12 or abs(W[0] - 1) > 1e-12
    return ext.curve_from_cvs(q, list(map(tuple, P.tolist())), U, W.tolist() if rational else None)


# --------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------

class Importer:
    def __init__(self, sf, f=1.0, angle=1.0, tol=1e-6):
        from .kernel import load
        self.sm = load()
        self.ext = self.sm.blender_ext
        self.sf, self.f, self.ang, self.tol = sf, f, angle, tol
        self._edge = {}
        self.warnings = []

    # -- generic B-spline curve from a STEP entity -------------------------
    def bspline_curve(self, ref):
        sf = self.sf
        e = sf[ref]
        if isinstance(e, Typed):
            a = e.args
            deg, cps = int(a[1]), a[2]
            mults, knots = a[6], a[7]
            W = None
        else:
            b = e["B_SPLINE_CURVE"]           # (degree, control points, form, closed, self_intersect)
            deg, cps = int(b[0]), b[1]
            k = e["B_SPLINE_CURVE_WITH_KNOTS"]
            mults, knots = k[0], k[1]
            W = e["RATIONAL_B_SPLINE_CURVE"][0] if "RATIONAL_B_SPLINE_CURVE" in e else None
        P = np.array([sf.point(c) for c in cps]) * self.f
        W = np.ones(len(P)) if W is None else np.array(W, float)
        U = [float(u) for u, m in zip(knots, mults) for _ in range(int(m))]
        Pw = np.hstack([P * W[:, None], W[:, None]])
        return bspline_spans(Pw, U, deg)

    def curve_spans(self, ref, pts=None):
        """[(span, t0, t1)] of a bounded curve (infinite LINEs bounded by pts)."""
        sf = self.sf
        t = sf.type(ref)
        if t == "COMPLEX" and (sf.has(ref, "B_SPLINE_CURVE_WITH_KNOTS")):
            return self.bspline_curve(ref)
        a = sf.args(ref)
        if t == "B_SPLINE_CURVE_WITH_KNOTS":
            return self.bspline_curve(ref)
        if t in ("SURFACE_CURVE", "SEAM_CURVE", "INTERSECTION_CURVE"):
            return self.curve_spans(a[1], pts)
        if t == "TRIMMED_CURVE":
            return self.curve_spans(a[1], pts)
        if t == "POLYLINE":
            P = [sf.point(c) * self.f for c in a[1]]
            return [(np.array([[*P[k], 1.0], [*P[k + 1], 1.0]]), float(k), float(k + 1)) for k in range(len(P) - 1)]
        if t == "LINE":
            o = sf.point(a[1]) * self.f
            va = sf.args(a[2])
            d = sf.direction(va[1])
            ss = [float((p - o) @ d) for p in (pts if pts is not None and len(pts) else [o, o + d])]
            s0, s1 = min(ss), max(ss)
            pad = 0.05 * (s1 - s0) + 1e-6
            s0, s1 = s0 - pad, s1 + pad
            return [(np.array([[*(o + s0 * d), 1.0], [*(o + s1 * d), 1.0]]), s0, s1)]
        if t in ("CIRCLE", "ELLIPSE"):
            o, x, y, z = placement(sf, a[1], self.f)
            r1 = float(a[2]) * self.f
            r2 = float(a[3]) * self.f if t == "ELLIPSE" else r1
            spans = arc_spans(o, x, y, r1, r2, 0.0, 2 * math.pi)
            n = len(spans)
            return [(s, 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n) for k, s in enumerate(spans)]
        raise ValueError(f"unsupported curve {t}")

    def _ellipse_angle(self, o, x, y, r1, r2, P):
        d = P - o
        return math.atan2(float(d @ y) / r2, float(d @ x) / r1)

    def edge_spans(self, edge_ref):
        """Homogeneous Bezier spans of an EDGE_CURVE from its start vertex to its end vertex."""
        hit = self._edge.get(edge_ref)
        if hit is not None:
            return hit
        sf = self.sf
        a = sf.args(edge_ref)
        Ps = sf.point(sf.args(a[1])[1]) * self.f
        Pe = sf.point(sf.args(a[2])[1]) * self.f
        geo, same = a[3], (a[4] != "F")
        g = geo
        while sf.type(g) in ("SURFACE_CURVE", "SEAM_CURVE", "INTERSECTION_CURVE", "TRIMMED_CURVE"):
            g = sf.args(g)[1]
        t = sf.type(g)
        closed_v = np.linalg.norm(Ps - Pe) <= 1e-9 * (1 + np.linalg.norm(Ps))
        if t == "LINE":
            if closed_v:
                raise ValueError("zero-length line edge")
            spans = [np.array([[*Ps, 1.0], [*Pe, 1.0]])]
        elif t in ("CIRCLE", "ELLIPSE"):
            ga = sf.args(g)
            o, x, y, z = placement(sf, ga[1], self.f)
            r1 = float(ga[2]) * self.f
            r2 = float(ga[3]) * self.f if t == "ELLIPSE" else r1
            a0 = self._ellipse_angle(o, x, y, r1, r2, Ps)
            a1 = self._ellipse_angle(o, x, y, r1, r2, Pe)
            if same:
                while a1 <= a0 + 1e-12:
                    a1 += 2 * math.pi
                if closed_v:
                    a1 = a0 + 2 * math.pi
                spans = arc_spans(o, x, y, r1, r2, a0, a1)
            else:
                while a0 <= a1 + 1e-12:
                    a0 += 2 * math.pi
                if closed_v:
                    a0 = a1 + 2 * math.pi
                spans = curvejoin._reverse(arc_spans(o, x, y, r1, r2, a1, a0))
        else:
            cs = self.curve_spans(g, [Ps, Pe])
            tlo, thi = cs[0][1], cs[-1][2]
            curve_closed = np.linalg.norm(_cart(cs[0][0])[0] - _cart(cs[-1][0])[-1]) <= 1e-7 * (1 + np.linalg.norm(Ps))
            ta, tb = closest_param(cs, Ps), closest_param(cs, Pe)
            if not same:
                ta, tb = tb, ta
            if closed_v and curve_closed:
                spans = sub_spans(cs, ta, thi) + sub_spans(cs, tlo, ta) if ta > tlo + 1e-12 else [c[0] for c in cs]
            elif tb > ta + 1e-12:
                spans = sub_spans(cs, ta, tb)
            elif curve_closed:
                spans = sub_spans(cs, ta, thi) + sub_spans(cs, tlo, tb)
            else:
                raise ValueError("edge range not found on its curve")
            spans = [s for s in spans if len(s)]
            if not same:
                spans = curvejoin._reverse(spans)
        spans = [np.array(s, float) for s in spans]
        # snap the ends onto the vertices (both faces of the edge get the same ends)
        spans[0][0, :3] = Ps * spans[0][0, 3]
        spans[-1][-1, :3] = Pe * spans[-1][-1, 3]
        self._edge[edge_ref] = spans
        return spans

    # -- free curves (wireframe) -------------------------------------------
    def _trim(self, sel):
        """(parameter or None, point or None) of a TRIMMED_CURVE trim select."""
        par = pt = None
        for v in sel or []:
            if isinstance(v, Typed) and v.name == "PARAMETER_VALUE":
                par = float(v.args[0])
            elif isinstance(v, Ref):
                pt = self.sf.point(v) * self.f
        return par, pt

    def trimmed_spans(self, ref):
        """Homogeneous Bezier spans of a TRIMMED_CURVE, from trim 1 to trim 2
        (backwards along the basis when its sense disagrees)."""
        sf = self.sf
        a = sf.args(ref)
        basis, sense = a[1], a[4] != "F"
        (p1, P1), (p2, P2) = self._trim(a[2]), self._trim(a[3])
        by_point = str(a[5]) == "CARTESIAN"
        if (p1 is None or p2 is None) and (P1 is None or P2 is None):
            raise ValueError("trimmed curve without usable trims")
        use_par = p1 is not None and p2 is not None and not (by_point and P1 is not None and P2 is not None)
        bt = sf.type(basis)
        if bt == "LINE":
            ba = sf.args(basis)
            o = sf.point(ba[1]) * self.f
            va = sf.args(ba[2])
            d = sf.direction(va[1])
            if use_par:
                m = float(va[2]) * self.f
                s0, s1 = p1 * m, p2 * m
            else:
                s0, s1 = float((P1 - o) @ d), float((P2 - o) @ d)
            if abs(s1 - s0) <= 1e-12 * (1 + abs(s0)):
                raise ValueError("zero-length trimmed line")
            return [np.array([[*(o + s0 * d), 1.0], [*(o + s1 * d), 1.0]])]
        if bt in ("CIRCLE", "ELLIPSE"):
            ba = sf.args(basis)
            o, x, y, z = placement(sf, ba[1], self.f)
            r1 = float(ba[2]) * self.f
            r2 = float(ba[3]) * self.f if bt == "ELLIPSE" else r1
            if use_par:
                a0, a1 = p1 * self.ang, p2 * self.ang
            else:
                a0, a1 = (self._ellipse_angle(o, x, y, r1, r2, P) for P in (P1, P2))
            full = abs(math.remainder(a1 - a0, 2 * math.pi)) <= 1e-9
            if sense:
                if full and abs(a1 - a0) < 1e-9:
                    a1 = a0 + 2 * math.pi
                while a1 <= a0 - 1e-12 or (a1 <= a0 + 1e-12 and full):
                    a1 += 2 * math.pi
                return arc_spans(o, x, y, r1, r2, a0, a1)
            if full and abs(a1 - a0) < 1e-9:
                a1 = a0 - 2 * math.pi
            while a1 >= a0 + 1e-12 or (a1 >= a0 - 1e-12 and full):
                a1 -= 2 * math.pi
            return curvejoin._reverse(arc_spans(o, x, y, r1, r2, a1, a0))
        # B-spline / polyline basis: parameters are its own knots / vertex indices
        plain = bt in ("B_SPLINE_CURVE_WITH_KNOTS", "POLYLINE") or \
            (bt == "COMPLEX" and sf.has(basis, "B_SPLINE_CURVE_WITH_KNOTS"))
        if plain:
            cs = self.curve_spans(basis)
        else:
            sp = self.free_curve(basis)
            cs, acc = [], 0.0
            for s in sp:
                cs.append((s, acc, acc + 1.0))
                acc += 1.0
            if P1 is None or P2 is None:
                raise ValueError(f"parameter trims on a {bt} basis")
            use_par = False
        tlo, thi = cs[0][1], cs[-1][2]
        if use_par:
            ta, tb = p1, p2
        else:
            ta, tb = closest_param(cs, P1), closest_param(cs, P2)
        ends = _cart(cs[0][0])[0], _cart(cs[-1][0])[-1]
        size = float(np.ptp(np.vstack([_cart(s) for s, _, _ in cs]), axis=0).max()) + 1e-12
        closed = np.linalg.norm(ends[0] - ends[1]) <= 1e-7 * size
        lo, hi = (ta, tb) if sense else (tb, ta)
        if hi > lo + 1e-12:
            spans = sub_spans(cs, lo, hi)
        elif closed:
            spans = (sub_spans(cs, lo, thi) if lo < thi - 1e-12 else []) + \
                (sub_spans(cs, tlo, hi) if hi > tlo + 1e-12 else [])
        else:
            raise ValueError("trim range not found on its curve")
        spans = [s for s in spans if len(s)]
        if not spans:
            raise ValueError("empty trimmed curve")
        return spans if sense else curvejoin._reverse(spans)

    def free_curve(self, ref):
        """Homogeneous Bezier spans of one bounded curve entity (a spline)."""
        sf = self.sf
        t = sf.type(ref)
        if t in ("SURFACE_CURVE", "SEAM_CURVE", "INTERSECTION_CURVE"):
            return self.free_curve(sf.args(ref)[1])
        if t == "TRIMMED_CURVE":
            return self.trimmed_spans(ref)
        if t == "COMPOSITE_CURVE" or (t == "COMPLEX" and sf.has(ref, "COMPOSITE_CURVE")):
            segs = sf.args(ref)[1] if t == "COMPOSITE_CURVE" else sf.args(ref, "COMPOSITE_CURVE")[0]
            out = []
            for sg in segs:
                ga = sf.args(sg)
                sp = self.free_curve(ga[2])
                out += sp if ga[1] != "F" else curvejoin._reverse(sp)
            if not out:
                raise ValueError("empty composite curve")
            return out
        if t == "LINE":
            raise ValueError("unbounded LINE")
        if t in ("B_SPLINE_CURVE_WITH_KNOTS", "POLYLINE", "CIRCLE", "ELLIPSE") or \
                (t == "COMPLEX" and sf.has(ref, "B_SPLINE_CURVE_WITH_KNOTS")):
            return [np.array(s, float) for s, _, _ in self.curve_spans(ref)]
        raise ValueError(f"unsupported curve {t}")

    def wire_splines(self, ref, depth=0):
        """[spans] of a free-curve item: a GEOMETRIC_(CURVE_)SET, an
        EDGE_BASED_WIREFRAME_MODEL or one curve. Points and surfaces are
        skipped; curves that cannot be read go to self.warnings."""
        sf = self.sf
        t = sf.type(ref)
        out = []
        if t in ("GEOMETRIC_CURVE_SET", "GEOMETRIC_SET") and depth < 8:
            for el in sf.args(ref)[1]:
                et = sf.type(el)
                if et in ("GEOMETRIC_CURVE_SET", "GEOMETRIC_SET"):
                    out += self.wire_splines(el, depth + 1)
                elif _is_curve_type(et) or (et == "COMPLEX" and any(sf.has(el, k) for k in WIRE_CURVE_TYPES)):
                    out += self.wire_splines(el, depth + 1)       # unsupported ones are reported
            return out
        if t == "EDGE_BASED_WIREFRAME_MODEL":
            for ces in sf.args(ref)[1]:
                chain = []
                for e in sf.args(ces)[1]:
                    try:
                        if sf.type(e) == "ORIENTED_EDGE":
                            ea = sf.args(e)
                            sp = self.edge_spans(ea[3])
                            sp = sp if ea[4] != "F" else curvejoin._reverse(sp)
                        else:
                            sp = self.edge_spans(e)
                    except Exception as exc:
                        self.warnings.append(str(exc).split("\n")[0][:60])
                        continue
                    sp = [np.array(s, float) for s in sp]
                    if chain:
                        a, b = _cart(chain[-1])[-1], _cart(sp[0])[0]
                        if np.linalg.norm(a - b) <= 1e-9 * (1 + np.linalg.norm(a)):
                            chain += sp
                            continue
                        out.append(chain)
                    chain = sp
                if chain:
                    out.append(chain)
            return out
        try:
            out.append(self.free_curve(ref))
        except Exception as exc:
            self.warnings.append(str(exc).split("\n")[0][:60])
        return out

    # -- faces -----------------------------------------------------------
    def face_loops(self, face_ref):
        """[(is_outer, [spans of each oriented edge, in loop order])], seam edge refs."""
        sf = self.sf
        bounds = sf.args(face_ref)[1]
        loops, seen, seams = [], {}, set()
        for b in bounds:
            bt = sf.type(b)
            ba = sf.args(b)
            loop = ba[1]
            orient = ba[2] != "F"
            lt = sf.type(loop)
            if lt == "VERTEX_LOOP":
                continue
            edges = []
            if lt == "POLY_LOOP":
                P = [sf.point(c) * self.f for c in sf.args(loop)[1]]
                for k in range(len(P)):
                    edges.append([np.array([[*P[k], 1.0], [*P[(k + 1) % len(P)], 1.0]])])
            else:
                for oe in sf.args(loop)[1]:
                    oa = sf.args(oe)
                    ec = oa[3]
                    seen[ec] = seen.get(ec, 0) + 1
                    if seen[ec] > 1:
                        seams.add(ec)
                    sp = self.edge_spans(ec)
                    edges.append(sp if oa[4] != "F" else curvejoin._reverse(sp))
            if not orient:
                edges = [curvejoin._reverse(e) for e in reversed(edges)]
            loops.append((bt == "FACE_OUTER_BOUND", edges))
        if loops and not any(o for o, _ in loops):        # no outer bound flagged: the biggest loop
            size = lambda L: np.ptp(np.vstack([_cart(s) for e in L[1] for s in e]), axis=0).max()
            k = max(range(len(loops)), key=lambda i: size(loops[i]))
            loops[k] = (True, loops[k][1])
        loops.sort(key=lambda L: not L[0])
        return loops, seams

    def surface(self, ref, pts, seam_pts=None):
        """(du, dv, grid (nu, nv, 4) homogeneous, Uu, Uv) of a face's surface,
        analytic ones bounded to the points pts of the face's edges."""
        sf = self.sf
        t = sf.type(ref)
        a = sf.args(ref)
        if t == "COMPLEX" or t == "B_SPLINE_SURFACE_WITH_KNOTS":
            return self.bspline_surface(ref)
        if t == "RECTANGULAR_TRIMMED_SURFACE":
            return self.surface(a[1], pts, seam_pts)
        if t == "PLANE":
            o, x, y, z = placement(sf, a[1], self.f)
            u = (pts - o) @ x
            v = (pts - o) @ y
            pu, pv = 0.02 * np.ptp(u) + 1e-6, 0.02 * np.ptp(v) + 1e-6
            u0, u1, v0, v1 = u.min() - pu, u.max() + pu, v.min() - pv, v.max() + pv
            G = np.zeros((2, 2, 4))
            for i, uu in enumerate((u0, u1)):
                for j, vv in enumerate((v0, v1)):
                    G[i, j] = [*(o + uu * x + vv * y), 1.0]
            return 1, 1, G, [0, 0, 1, 1], [0, 0, 1, 1]
        if t in ("CYLINDRICAL_SURFACE", "CONICAL_SURFACE"):
            o, x, y, z = placement(sf, a[1], self.f)
            R = float(a[2]) * self.f
            tana = math.tan(float(a[3]) * self.ang) if t == "CONICAL_SURFACE" else 0.0
            h = (pts - o) @ z
            ph = 0.02 * np.ptp(h) + 1e-6
            h0, h1 = h.min() - ph, h.max() + ph
            if tana != 0.0 and R + h0 * tana < 0 < R + h1 * tana or (tana and R + h1 * tana < 0 < R + h0 * tana):
                apex = -R / tana                            # don't cross the apex
                h0, h1 = (apex, h1) if R + h1 * tana > 0 else (h0, apex)
            th0, th1 = self._angle_range(pts, o, x, y, seam_pts)
            prof = np.array([[R + h0 * tana, h0, 1.0], [R + h1 * tana, h1, 1.0]])
            return self._revolve(prof, 1, [0, 0, 1, 1], o, x, y, z, th0, th1)
        if t == "SPHERICAL_SURFACE":
            o, x, y, z = placement(sf, a[1], self.f)
            R = float(a[2]) * self.f
            d = pts - o
            zz = np.clip((d @ z) / R, -1, 1)
            ph = np.arcsin(zz)
            pad = 0.02 * np.ptp(ph) + 1e-4
            p0, p1 = max(-math.pi / 2, ph.min() - pad), min(math.pi / 2, ph.max() + pad)
            far = np.linalg.norm(d - np.outer(d @ z, z), axis=1) > 1e-6 * R
            th0, th1 = self._angle_range(pts[far] if far.any() else pts, o, x, y, seam_pts)
            prof_sp = arc_spans(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), R, R, p0, p1)
            prof, U = self._spans_rows(prof_sp)
            return self._revolve(prof, 2, U, o, x, y, z, th0, th1)
        if t == "TOROIDAL_SURFACE":
            o, x, y, z = placement(sf, a[1], self.f)
            Rm, rm = float(a[2]) * self.f, float(a[3]) * self.f
            d = pts - o
            rho = np.linalg.norm(d - np.outer(d @ z, z), axis=1)
            psi = np.arctan2(d @ z, rho - Rm)
            q0, q1 = _cover(psi, None)
            th0, th1 = self._angle_range(pts, o, x, y, seam_pts)
            prof_sp = arc_spans(np.array([Rm, 0, 0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), rm, rm, q0, q1)
            prof, U = self._spans_rows(prof_sp)
            return self._revolve(prof, 2, U, o, x, y, z, th0, th1)
        if t == "SURFACE_OF_REVOLUTION":
            ax = sf.args(a[2])
            o = sf.point(ax[1]) * self.f
            z = sf.direction(ax[2])
            cs = self.curve_spans(a[1], pts)
            # the angles of the face's points (and seam) turned round from the profile: each against the
            # profile's point at its own height and radius (a skew profile, e.g. a hyperboloid's line,
            # runs round the axis itself; one starting on the axis has no direction there)
            M = np.vstack([curvejoin.eval_span(s, np.linspace(0, 1, 33)) for s, _, _ in cs]) - o
            Mh = M @ z
            Mr = M - np.outer(Mh, z)
            Mrho = np.linalg.norm(Mr, axis=1)
            x = Mr[int(np.argmax(Mrho))] / Mrho.max()
            y = np.cross(z, x)
            Mphi = np.arctan2(Mr @ y, Mr @ x)
            scale = float(max(np.ptp(Mh), Mrho.max())) or 1.0

            def turned(P):
                P = np.asarray(P, float).reshape(-1, 3) - o
                h = P @ z
                r = P - np.outer(h, z)
                rho = np.linalg.norm(r, axis=1)
                d2 = ((h[:, None] - Mh[None]) ** 2 + (rho[:, None] - Mrho[None]) ** 2) / scale ** 2
                return np.arctan2(r @ y, r @ x) - Mphi[np.argmin(d2, axis=1)]
            spans = [s for s, _, _ in cs]
            seam = None
            if seam_pts is not None and len(seam_pts):
                # the seam sets where the surface starts: match it to the profile exactly, not to a sample
                def hr(k, t):
                    q = curvejoin.eval_span(spans[k], [t])[0] - o
                    h = float(q @ z)
                    r = q - h * z
                    return h, r
                ts = []
                for S in np.asarray(seam_pts, float).reshape(-1, 3) - o:
                    hs = float(S @ z)
                    rs = S - hs * z
                    i = int(np.argmin(((Mh - hs) ** 2 + (Mrho - np.linalg.norm(rs)) ** 2)))
                    k, j = divmod(i, 33)
                    lo, hi = max(j - 1, 0) / 32, min(j + 1, 32) / 32
                    for _ in range(60):                     # the profile's nearest (height, radius)
                        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
                        f1, f2 = ((hs - h) ** 2 + (np.linalg.norm(rs) - np.linalg.norm(r)) ** 2
                                  for h, r in (hr(k, m1), hr(k, m2)))
                        lo, hi = (lo, m2) if f1 < f2 else (m1, hi)
                    _, rm_ = hr(k, 0.5 * (lo + hi))
                    ts.append(math.atan2(float(np.cross(rm_, rs) @ z), float(rm_ @ rs)))
                seam = float(np.arctan2(np.mean(np.sin(ts)), np.mean(np.cos(ts))))
            th0, th1 = _cover(turned(pts), seam)
            return self._revolve_3d(spans, o, x, y, z, th0, th1)
        if t == "SURFACE_OF_LINEAR_EXTRUSION":
            va = sf.args(a[2])
            d = sf.direction(va[1])
            g = a[1]
            while sf.type(g) in ("SURFACE_CURVE", "SEAM_CURVE", "INTERSECTION_CURVE", "TRIMMED_CURVE"):
                g = sf.args(g)[1]
            if sf.type(g) in ("CIRCLE", "ELLIPSE") and abs(float(d @ placement(sf, sf.args(g)[1], self.f)[3])) > 1e-9:
                # a circle or ellipse swept: only the face's angles, from its seam (as on a cylinder), the
                # points slid along the sweep into the curve's plane
                ga = sf.args(g)
                o, x, y, z = placement(sf, ga[1], self.f)
                r1 = float(ga[2]) * self.f
                r2 = float(ga[3]) * self.f if sf.type(g) == "ELLIPSE" else r1

                def angles(P):
                    P = np.asarray(P, float).reshape(-1, 3)
                    q = P - o - np.outer(((P - o) @ z) / float(d @ z), d)
                    return np.arctan2((q @ y) / r2, (q @ x) / r1)
                seam = float(angles(seam_pts).mean()) if seam_pts is not None and len(seam_pts) else None
                th0, th1 = _cover(angles(pts), seam)
                sp = arc_spans(o, x, y, r1, r2, th0, th1)
                cs = [(s, th0 + (th1 - th0) * k / len(sp), th0 + (th1 - th0) * (k + 1) / len(sp))
                      for k, s in enumerate(sp)]
            else:
                cs = self.curve_spans(a[1], pts)
            C = np.vstack([curvejoin.eval_span(s, np.linspace(0, 1, 9)) for s, _, _ in cs])
            s_lo = float((pts @ d).min() - (C @ d).max())
            s_hi = float((pts @ d).max() - (C @ d).min())
            pad = 0.02 * (s_hi - s_lo) + 1e-6
            s_lo, s_hi = s_lo - pad, s_hi + pad
            rows, U = self._spans_rows([s for s, _, _ in cs], cart3=True)
            q = len(cs[0][0]) - 1
            G = np.zeros((len(rows), 2, 4))
            for i, r in enumerate(rows):
                w = r[3]
                G[i, 0] = [*((r[:3] / w + s_lo * d) * w), w]
                G[i, 1] = [*((r[:3] / w + s_hi * d) * w), w]
            return q, 1, G, U, [0, 0, 1, 1]
        if t == "OFFSET_SURFACE":
            dist = float(a[2]) * self.f
            base = self.surface(a[1], pts, seam_pts)
            return ("offset", base, dist)
        raise ValueError(f"unsupported surface {t}")

    def bspline_surface(self, ref):
        sf = self.sf
        e = sf[ref]
        if isinstance(e, Typed):
            a = e.args
            du, dv, cps = int(a[1]), int(a[2]), a[3]
            mu, mv, ku, kv = a[8], a[9], a[10], a[11]
            W = None
        else:
            b = e["B_SPLINE_SURFACE"]
            du, dv, cps = int(b[0]), int(b[1]), b[2]
            k = e["B_SPLINE_SURFACE_WITH_KNOTS"]
            mu, mv, ku, kv = k[0], k[1], k[2], k[3]
            W = e["RATIONAL_B_SPLINE_SURFACE"][0] if "RATIONAL_B_SPLINE_SURFACE" in e else None
        P = np.array([[sf.point(c) for c in row] for row in cps]) * self.f
        W = np.ones(P.shape[:2]) if W is None else np.array(W, float)
        G = np.concatenate([P * W[..., None], W[..., None]], axis=2)
        Uu = [float(u) for u, m in zip(ku, mu) for _ in range(int(m))]
        Uv = [float(u) for u, m in zip(kv, mv) for _ in range(int(m))]
        G, Uu = _clamp_dir(G, Uu, du)
        Gt, Uv = _clamp_dir(G.transpose(1, 0, 2), Uv, dv)
        return du, dv, Gt.transpose(1, 0, 2), Uu, Uv

    # -- surfaces of revolution -----------------------------------------
    def _angle_range(self, pts, o, x, y, seam_pts, from_zero=False):
        d = pts - o
        th = np.arctan2(d @ y, d @ x)
        seam = None
        if seam_pts is not None and len(seam_pts):
            ds = seam_pts - o
            seam = float(np.arctan2(ds @ y, ds @ x).mean())
        return _cover(th, seam)

    @staticmethod
    def _spans_rows(spans, cart3=False):
        """Clamped CV rows + knots of a span list (Bezier knots)."""
        q = max(len(s) - 1 for s in spans)
        spans = [curvejoin.elevate(np.asarray(s, float), q) for s in spans]
        for k in range(1, len(spans)):
            a_, b_ = spans[k - 1][-1, 3], spans[k][0, 3]
            if b_ != 0:
                spans[k] = spans[k] * (a_ / b_)
        rows = np.array([spans[0][0]] + [r for s in spans for r in s[1:]])
        n = len(spans)
        U = [0.0] * (q + 1) + [k / n for k in range(1, n) for _ in range(q)] + [1.0] * (q + 1)
        if cart3:
            return rows, U
        # rows of a profile drawn in the plane: (radial, axial, w) from (x, y, z, w)
        return np.stack([rows[:, 0], rows[:, 1], rows[:, 3]], axis=1), U

    def _revolve(self, prof, dv, Uv, o, x, y, z, th0, th1):
        """prof rows (radial*w, axial*w, w) revolved about z from th0 to th1."""
        cs = arc_spans(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 1.0, 1.0, th0, th1)
        crow, Uu = self._spans_rows(cs, cart3=True)
        c = crow[:, None, :3] / crow[:, None, 3:]                          # (across, 1, xyz)
        rh = (prof[:, :2] / prof[:, 2:])[None]                             # (1, along, radius and height)
        w = crow[:, None, 3:] * prof[None, :, 2:]
        P = o + rh[..., 1:] * z + rh[..., :1] * (c[..., :1] * x + c[..., 1:2] * y)
        G = np.concatenate([P * w, w], axis=2)
        return 2, dv, G, Uu, Uv

    def _revolve_3d(self, spans, o, x, y, z, th0, th1):
        rows, Uv = self._spans_rows(spans, cart3=True)
        dv = len(spans[0]) - 1 if all(len(s) == len(spans[0]) for s in spans) else max(len(s) for s in spans) - 1
        cs = arc_spans(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 1.0, 1.0, th0, th1)
        crow, Uu = self._spans_rows(cs, cart3=True)
        G = np.zeros((len(crow), len(rows), 4))
        P3 = rows[:, :3] / rows[:, 3:4] - o
        R3 = P3 - np.outer(P3 @ z, z)
        snap = 1e-6 * float(np.linalg.norm(R3, axis=1).max())   # a pole a hair off the axis: on it, closed
        for i, c in enumerate(crow):
            wc = c[3]
            cx, cy = c[0] / wc, c[1] / wc
            for j, r in enumerate(rows):
                wp = r[3]
                P = r[:3] / wp - o
                h = float(P @ z)
                rho = P - h * z
                if float(np.linalg.norm(rho)) < snap:
                    rho = np.zeros(3)
                Q = o + h * z + cx * rho + cy * np.cross(z, rho)
                w = wc * wp
                G[i, j] = [*(Q * w), w]
        return 2, dv, G, Uu, Uv

    # -- one face --------------------------------------------------------
    def make_surface(self, data, flip):
        if isinstance(data, tuple) and data and data[0] == "offset":
            _, base, dist = data
            # offset(flip(base), -d) is offset(base, d) with the normal reversed
            s = self.make_surface(base, flip)
            return self.sm.create_offset_surface(s, -dist if flip else dist)
        du, dv, G, Uu, Uv = data
        if flip:          # reverse u: the face's normal is opposite the surface's
            G = G[::-1].copy()
            a, b = Uu[0], Uu[-1]
            Uu = [a + b - u for u in reversed(Uu)]
        norm = lambda K: [(k - K[0]) / (K[-1] - K[0]) for k in K]
        w = G[..., 3]
        pts = list(map(tuple, (G[..., :3] / w[..., None]).reshape(-1, 3).tolist()))
        rational = np.abs(w - 1.0).max() > 1e-12
        return self.ext.surface_from_cvs(int(du), int(dv), pts, norm(Uu), norm(Uv),
                                         [float(v) for v in w.reshape(-1)] if rational else None)

    def face(self, face_ref):
        sf = self.sf
        a = sf.args(face_ref)
        loops, seams = self.face_loops(face_ref)
        if not loops:
            whole = self._whole_surface(a[2], a[3] != "F")
            if whole is not None:
                return whole
            raise ValueError("face without edge loops")
        pts = np.vstack([curvejoin.eval_span(s, _T9) for _, L in loops for e in L for s in e])
        seam_pts = None
        if seams:
            seam_pts = np.vstack([curvejoin.eval_span(s, [0.5]) for ec in seams for s in self.edge_spans(ec)])
        data = self.surface(a[2], pts, seam_pts)
        same_sense = a[3] != "F"
        if (len(loops) == 1 and seams and len(loops[0][1]) == 2 * len(seams)
                and sf.type(a[2]) in ("SURFACE_OF_REVOLUTION", "SPHERICAL_SURFACE", "TOROIDAL_SURFACE")):
            # bounded only by its seam, run there and back (and collapsed poles): the whole surface,
            # built from that seam round
            return self.ext.brep_from_surface(self.make_surface(data, not same_sense))
        surf = self.make_surface(data, not same_sense)
        counts, curves = [], []
        for _, L in loops:
            counts.append(len(L))
            for e in L:
                curves.append(spans_to_kernel(self.ext, e))
        try:
            return self.sm.trim_surface_with_3d_curves(surf, counts, curves)
        except Exception:
            # a face whose single loop runs along its surface's own boundary is
            # the whole surface: use it untrimmed (the kernel's trimming refuses
            # some of these, e.g. very thin sliver faces)
            if len(loops) == 1 and not isinstance(data[0], str) and _on_boundary(data, pts):
                return self.ext.brep_from_surface(self.make_surface(data, not same_sense))
        # edges a little off their surface (an approximate offset surface in the
        # source CAD): pull the loops onto the surface and trim again
        surf = self.make_surface(data, not same_sense)
        probe = self.make_surface(data, not same_sense)
        curves = [self._projected_curve(probe, e) for _, L in loops for e in L]
        return self.sm.trim_surface_with_3d_curves(surf, counts, curves)

    def _whole_surface(self, ref, same_sense):
        """A face with no edge loops (only a VERTEX_LOOP, as CAD programs write a
        whole sphere, or none) on a closed surface: the whole surface, else None."""
        sf = self.sf
        st = sf.type(ref)
        if st not in ("SPHERICAL_SURFACE", "TOROIDAL_SURFACE"):
            return None
        o, x, y, z = placement(sf, sf.args(ref)[1], self.f)
        th = np.linspace(0, 2 * math.pi, 25)[:-1]
        if st == "SPHERICAL_SURFACE":
            R = float(sf.args(ref)[2]) * self.f
            ph = np.linspace(-math.pi / 2, math.pi / 2, 9)
            pts = np.array([o + R * (math.cos(p) * (math.cos(t) * x + math.sin(t) * y) + math.sin(p) * z)
                            for p in ph for t in th])
            seam_pts = np.array([o + R * (math.cos(p) * x + math.sin(p) * z) for p in ph[1:-1]])
        else:
            Rm, rm = (float(v) * self.f for v in sf.args(ref)[2:4])
            pts = np.array([o + (Rm + rm * math.cos(p)) * (math.cos(t) * x + math.sin(t) * y) + rm * math.sin(p) * z
                            for p in th for t in th])
            seam_pts = np.array([o + (Rm + rm * math.cos(p)) * x + rm * math.sin(p) * z for p in th])
        data = self.surface(ref, pts, seam_pts)
        return self.ext.brep_from_surface(self.make_surface(data, not same_sense))

    def _projected_curve(self, surf, spans):
        from .drawtools import interpolate
        from . import geom
        n = max(8, 6 * len(spans))
        S = []
        for k, s in enumerate(spans):
            ts = np.linspace(0, 1, 7)[(1 if k else 0):]
            S.append(curvejoin.eval_span(s, ts))
        S = np.vstack(S)
        idx = np.linspace(0, len(S) - 1, min(len(S), max(n, 4))).round().astype(int)
        S = S[np.unique(idx)]
        Q = []
        for p in S:
            q = self.sm.surface_closest_point(surf, tuple(map(float, p)))
            q = q[0] if isinstance(q, tuple) else q
            Q.append([q.x, q.y, q.z])
        Q = np.array(Q)
        X, deg = interpolate(Q, 3)
        U = geom.clamped_uniform_knots(len(X), deg)
        return self.ext.curve_from_cvs(deg, [tuple(map(float, x)) for x in X], U, None)


def _on_boundary(data, pts, rel=1e-6):
    """Do all the points lie on the boundary curves of the surface?"""
    du, dv, G, Uu, Uv = data
    samples = []
    for row, U, p in ((G[0], Uv, dv), (G[-1], Uv, dv), (G[:, 0], Uu, du), (G[:, -1], Uu, du)):
        for s, _, _ in bspline_spans(list(row), U, p):
            samples.append(curvejoin.eval_span(s, np.linspace(0, 1, 65)))
    B = np.vstack(samples)
    size = float(np.linalg.norm(np.ptp(B, axis=0))) or 1.0
    from .curvetools import _seg_dist
    return float(_seg_dist(np.asarray(pts), B).max()) <= max(rel * size * 100, 1e-6)


def _clamp_dir(G, U, p):
    """Grid (n, m, 4) with knot vector U in the first direction made clamped
    (Bezier extraction of each column when U is not clamped)."""
    n = G.shape[0]
    clamped = (all(abs(U[i] - U[0]) < 1e-12 for i in range(p + 1)) and
               all(abs(U[-1 - i] - U[-1]) < 1e-12 for i in range(p + 1)))
    if clamped and len(U) == n + p + 1:
        return G, U
    cols = []
    for j in range(G.shape[1]):
        sp = bspline_spans([G[i, j] for i in range(n)], U, p)
        cols.append(sp)
    k = len(cols[0])
    rows = [cols[0][0][0][0]]
    Gn = np.zeros((k * p + 1, G.shape[1], 4))
    for j, sp in enumerate(cols):
        r = [sp[0][0][0]] + [x for s, _, _ in sp for x in s[1:]]
        Gn[:, j] = np.array(r)
    t = [s[1] for s in cols[0]] + [cols[0][-1][2]]
    Un = [t[0]] * (p + 1) + [x for x in t[1:-1] for _ in range(p)] + [t[-1]] * (p + 1)
    return Gn, Un


def _cover(th, seam):
    """Smallest angle interval [a0, a1] (a1 > a0) covering the angles th.
    With a seam (the face wraps all round) the full circle from the seam."""
    th = np.sort(np.mod(np.asarray(th, float), 2 * math.pi))
    if seam is not None:
        return seam, seam + 2 * math.pi
    if len(th) == 0:
        return 0.0, 2 * math.pi
    gaps = np.diff(np.concatenate([th, [th[0] + 2 * math.pi]]))
    k = int(np.argmax(gaps))
    if gaps[k] < math.radians(10):
        return 0.0, 2 * math.pi
    a0 = th[(k + 1) % len(th)]
    a1 = th[k]
    if a1 <= a0:
        a1 += 2 * math.pi
    span = a1 - a0
    pad = min(0.02 * span + math.radians(0.5), (2 * math.pi - span) / 2)
    return a0 - pad, a1 + pad


# --------------------------------------------------------------------------
# Bodies, products, assembly placements
# --------------------------------------------------------------------------

BODY_TYPES = ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "SHELL_BASED_SURFACE_MODEL")
REP_TYPES = ("ADVANCED_BREP_SHAPE_REPRESENTATION", "MANIFOLD_SURFACE_SHAPE_REPRESENTATION", "SHAPE_REPRESENTATION",
             "FACETED_BREP_SHAPE_REPRESENTATION", "GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION",
             "EDGE_BASED_WIREFRAME_SHAPE_REPRESENTATION", "GEOMETRICALLY_BOUNDED_SURFACE_SHAPE_REPRESENTATION")
# free curves: sets of curves, wireframe models, and curves placed straight in a representation
WIRE_SET_TYPES = ("GEOMETRIC_CURVE_SET", "GEOMETRIC_SET", "EDGE_BASED_WIREFRAME_MODEL")
WIRE_CURVE_TYPES = ("B_SPLINE_CURVE_WITH_KNOTS", "TRIMMED_CURVE", "COMPOSITE_CURVE", "POLYLINE", "CIRCLE", "ELLIPSE")


def _is_curve_type(t):
    """Any curve entity type (a set's points, placements and surfaces are not)."""
    return t.endswith("_CURVE") or t in WIRE_CURVE_TYPES or t in ("LINE", "PARABOLA", "HYPERBOLA", "PCURVE")


def body_faces(sf, ref):
    t = sf.type(ref)
    a = sf.args(ref)
    shells = []
    if t == "MANIFOLD_SOLID_BREP":
        shells = [a[1]]
    elif t == "BREP_WITH_VOIDS":
        shells = [a[1]] + list(a[2])
    elif t == "SHELL_BASED_SURFACE_MODEL":
        shells = list(a[1])
    faces = []
    for s in shells:
        sa = sf.args(s)
        if sf.type(s) == "ORIENTED_CLOSED_SHELL":
            sa = sf.args(sa[2])
        faces += list(sa[1])
    return faces, t != "SHELL_BASED_SURFACE_MODEL"


def _rep_items(sf, rep):
    a = sf.args(rep)
    if a is None:          # complex representation
        e = sf[rep]
        for k in ("REPRESENTATION", "SHAPE_REPRESENTATION"):
            if k in e:
                a = e[k]
                break
    return a[1] if a else [], a[2] if a else None


def scene_bodies(sf):
    """[(body ref, name, 4x4 transform in file units, context ref)]."""
    return [(it, prod or own or "", M, ctx) for it, own, rname, prod, M, ctx in scene_items(sf, BODY_TYPES)]


def scene_wires(sf):
    """[(free-curve item ref, name, 4x4 transform in file units, context ref)]:
    curve sets and wireframe models (also ones no representation holds) and
    curves placed straight in a representation. The name is the item's own,
    else its representation's, else its product's."""
    def is_curve(sf, it):
        t = sf.type(it)
        return t in WIRE_CURVE_TYPES or (t == "COMPLEX" and sf.has(it, "B_SPLINE_CURVE_WITH_KNOTS"))
    out = scene_items(sf, WIRE_SET_TYPES, extra=is_curve, loose=False)
    held = set()
    for it, *_ in out:                     # sets inside other sets are read with their parent
        if sf.type(it) in ("GEOMETRIC_CURVE_SET", "GEOMETRIC_SET"):
            held.update(e for e in sf.args(it)[1] if sf.type(e) in ("GEOMETRIC_CURVE_SET", "GEOMETRIC_SET"))
    return [(it, own or rname or prod or "", M, ctx) for it, own, rname, prod, M, ctx in out if it not in held]


def scene_items(sf, types, extra=None, loose=True):
    """[(item ref, own name, representation name, product name, 4x4 transform
    in file units, context ref)] of the items of the given entity types (or
    for which extra(sf, item) holds) in the file's shape representations,
    once per assembly placement; items of the given types that no
    representation holds come last, unplaced -- with loose False only those
    nothing at all refers to (a curve set drawn by an annotation, PMI, is
    not a free curve)."""
    reps = {}
    for r in sf.of_type(*REP_TYPES):
        items, ctx = _rep_items(sf, r)
        reps[r] = (items, ctx)
    # product names per representation
    names = {}
    for sdr in sf.of_type("SHAPE_DEFINITION_REPRESENTATION"):
        pds, rep = sf.args(sdr)
        try:
            pd = sf.args(pds)[2]
            pdf = sf.args(pd)[2]
            prod = sf.args(pdf)[2]
            names[rep] = sf.args(prod)[0] or sf.args(prod)[1]
        except Exception:
            pass
    # product definition per representation (SHAPE_DEFINITION_REPRESENTATION)
    rep_pd = {}
    for sdr in sf.of_type("SHAPE_DEFINITION_REPRESENTATION"):
        try:
            pds, rep = sf.args(sdr)[:2]
            d = sf.args(pds)[2]
            if sf.type(d) == "PRODUCT_DEFINITION":
                rep_pd[rep] = d
        except Exception:
            pass
    # assembly occurrence (relating = parent, related = child) per relationship,
    # from CONTEXT_DEPENDENT_SHAPE_REPRESENTATION -> PDS -> NAUO
    occ = {}
    for c in sf.of_type("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION"):
        try:
            rel, pds = sf.args(c)[:2]
            nauo = sf.args(pds)[2]
            na = sf.args(nauo)
            occ[rel] = (na[3], na[4])
        except Exception:
            pass

    def child_first(rel, r1, r2):
        """True when rep_1 is the child. Writers differ: SolidWorks puts the
        assembly in rep_1, others the component. The NAUO decides; without one,
        the representation a product points at is the parent."""
        if rel in occ:
            parent_pd, child_pd = occ[rel]
            if rep_pd.get(r1) == parent_pd or rep_pd.get(r2) == child_pd:
                return False
            return True
        if r1 in rep_pd and r2 not in rep_pd:
            return False
        return True

    # parent links: child rep -> [(parent rep, transform child -> parent)]
    parents = {}
    for r in sf.of_type("SHAPE_REPRESENTATION_RELATIONSHIP", "REPRESENTATION_RELATIONSHIP"):
        e = sf[r]
        if isinstance(e, dict):
            rr = e.get("REPRESENTATION_RELATIONSHIP")
            tr = e.get("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")
            if not rr:
                continue
            r1, r2 = rr[2], rr[3]
            P1 = P2 = np.eye(4)
            if tr and sf.type(tr[0]) == "ITEM_DEFINED_TRANSFORMATION":
                ia = sf.args(tr[0])                  # item 1 lies in rep_1, item 2 in rep_2
                P1, P2 = placement_matrix(sf, ia[2]), placement_matrix(sf, ia[3])
            if child_first(r, r1, r2):
                parents.setdefault(r1, []).append((r2, P2 @ np.linalg.inv(P1)))
            else:
                parents.setdefault(r2, []).append((r1, P1 @ np.linalg.inv(P2)))
        else:
            a = e.args                               # same part, no transform
            if child_first(r, a[2], a[3]):
                parents.setdefault(a[2], []).append((a[3], np.eye(4)))
            else:
                parents.setdefault(a[3], []).append((a[2], np.eye(4)))
    # mapped items: rep R contains MAPPED_ITEM(source rep) at a target placement
    for r, (items, ctx) in reps.items():
        for it in items:
            if sf.type(it) == "MAPPED_ITEM":
                ma = sf.args(it)
                rmap = sf.args(ma[1])
                src = rmap[1]
                T = placement_matrix(sf, ma[2]) @ np.linalg.inv(placement_matrix(sf, rmap[0]))
                parents.setdefault(src, []).append((r, T))

    def paths(rep, depth=0):
        if depth > 32:
            return [np.eye(4)]
        ups = parents.get(rep, [])
        if not ups:
            return [np.eye(4)]
        out = []
        for p, T in ups:
            for M in paths(p, depth + 1):
                out.append(M @ T)
        return out

    def name_of(rep, depth=0):
        if rep in names:
            return names[rep]
        for p, _ in parents.get(rep, []):
            if depth < 8:
                n = name_of(p, depth + 1)
                if n:
                    return n
        return None

    def rep_name(r):
        a = sf.args(r)
        if a is None:
            e = sf[r]
            a = e.get("REPRESENTATION") or e.get("SHAPE_REPRESENTATION")
        return (a[0] if a else None) or None

    out, used = [], set()
    for r, (items, ctx) in reps.items():
        for it in items:
            if it in used or not (sf.type(it) in types or (extra is not None and extra(sf, it))):
                continue
            a = sf.args(it)
            own = a[0] if a and isinstance(a[0], str) else None
            for M in paths(r):
                out.append((it, own or None, rep_name(r), name_of(r), M, ctx))
            used.add(it)
    # items not referenced from any representation
    referenced = None
    for b in sf.of_type(*types):
        if b not in used:
            if not loose:
                if referenced is None:
                    referenced = {int(m) for raw in sf.raw.values() for m in re.findall(r"#(\d+)", raw)}
                if b in referenced:
                    continue
            a = sf.args(b)
            out.append((b, (a[0] if a and isinstance(a[0], str) else None) or None, None, None, np.eye(4), None))
    return out


# --------------------------------------------------------------------------
# Import
# --------------------------------------------------------------------------

FORCE_FALLBACK = False


def _append(sm, ext, dst, src):
    """Add the faces of src to dst without intersecting them. append_brep comes
    with this add-on's kernel build; an older loaded kernel (Blender not
    restarted since an update) uses piecewise_merge."""
    if hasattr(ext, "append_brep") and not FORCE_FALLBACK:
        ext.append_brep(dst, src)
        return dst
    try:
        return sm.piecewise_merge(dst, src)
    except Exception:
        raise RuntimeError("the kernel loaded in this Blender session is older than the add-on (no append_brep): "
                           "restart Blender to load the updated kernel, then import again")


def read_step(path, scale=1.0, stitch=True, progress=None, curves=True):
    """Import a STEP file. Returns ([(name, brep, 4x4 matrix in Blender units, info)], report).
    scale = Blender units per metre. With curves, the free curves (curve
    sets, wireframes) are in report["wires"]: [(name, [spline spans], 4x4
    matrix in Blender units)], each spline a list of (homogeneous Bezier
    span, t0, t1) in the item's own frame."""
    from .kernel import load
    sm = load()
    if sm is None:
        raise RuntimeError("USD BRep kernel not available")
    ext = sm.blender_ext
    with open(path, "r", errors="replace") as fh:
        text = fh.read()
    t_start = time.time()
    sf = StepFile(text)
    bodies = scene_bodies(sf)
    wires = scene_wires(sf) if curves else []
    if not bodies and not wires:
        raise ValueError("no B-rep bodies or curves in this file (B-rep solids, surface models and "
                         "free curves are read)")
    results = []
    report = {"bodies": 0, "faces": 0, "failed": 0, "solids": 0, "reasons": {}, "curves": 0, "wires": []}
    cache = {}
    total = sum(len(body_faces(sf, b)[0]) for b, _, _, _ in bodies)
    done, told = 0, -1
    for body, name, M, ctx in bodies:
        Lf, Af = length_factor(sf, ctx) if ctx is not None else (0.001, 1.0)
        f = Lf * scale                                   # file units -> Blender units
        # faces are built and stitched in millimetres (the kernel's tolerances
        # suit part-sized numbers; a 20 mm part is 0.02 Blender units), then the
        # finished body is scaled to Blender units
        fk = Lf / 0.001
        unc = uncertainty(sf, ctx) if ctx is not None else None
        key = (body, f)
        if key not in cache:
            faces, solid = body_faces(sf, body)
            imp = Importer(sf, fk, Af)
            brep, nok, nfail = None, 0, 0
            for fr in faces:
                done += 1
                if progress and 100 * done // total != told:       # (once per percent)
                    told = 100 * done // total
                    progress(done, total)
                try:
                    fb = imp.face(fr)
                except Exception as exc:
                    nfail += 1
                    why = str(exc).split("\n")[0][:80]
                    report["reasons"][why] = report["reasons"].get(why, 0) + 1
                    continue
                nok += 1
                if brep is None:
                    brep = fb
                else:
                    brep = _append(sm, ext, brep, fb)
            if brep is None:
                cache[key] = None
                report["failed"] += nfail
                continue
            closed = False
            if stitch and nok > 1:
                P = np.array(sm.brep_bounding_box(brep)) if hasattr(sm, "brep_bounding_box") else None
                size = float(np.linalg.norm(np.ptp(np.array(P).reshape(-1, 3), axis=0))) if P is not None else 1.0
                tol = max((unc or 0.0) * fk * 10, 1e-6 * size, 1e-3)    # mm
                try:
                    sm.stitch_advanced(brep, tol, True, True, solid, False)
                except Exception as exc:
                    report["reasons"]["stitch: " + str(exc)[:60]] = 1
                try:
                    closed = bool(sm.is_manifold_solid(brep))
                except Exception:
                    closed = False
            s_mm = 0.001 * scale                         # millimetres -> Blender units
            if abs(s_mm - 1.0) > 1e-15:
                sm.scale(brep, (s_mm, s_mm, s_mm))
            cache[key] = (brep, nok, nfail, closed)
            report["faces"] += nok
            report["failed"] += nfail
        hit = cache[key]
        if hit is None:
            continue
        brep, nok, nfail, closed = hit
        Mb = np.array(M, float)
        Mb[:3, 3] *= f                                   # placements are in file units
        results.append((name or os.path.splitext(os.path.basename(path))[0], brep, Mb,
                        {"faces": nok, "failed": nfail, "solid": closed}))
        report["bodies"] += 1
        report["solids"] += int(closed)
    # free curves, grouped per name and placement
    groups, wcache = {}, {}
    for item, name, M, ctx in wires:
        Lf, Af = length_factor(sf, ctx) if ctx is not None else (0.001, 1.0)
        f = Lf * scale
        key = (item, f)
        if key not in wcache:
            imp = Importer(sf, f, Af)
            splines = imp.wire_splines(item)
            for why in imp.warnings:
                why = "curve: " + why
                report["reasons"][why] = report["reasons"].get(why, 0) + 1
            wcache[key] = [[(np.asarray(s, float), 0.0, 1.0) for s in sp] for sp in splines if sp]
        splines = wcache[key]
        if not splines:
            continue
        Mb = np.array(M, float)
        Mb[:3, 3] *= f
        g = groups.setdefault((name or os.path.splitext(os.path.basename(path))[0] + " Curves", Mb.tobytes()),
                              (Mb, []))
        g[1].extend(splines)
    for (name, _), (Mb, splines) in groups.items():
        report["wires"].append((name, splines, Mb))
        report["curves"] += len(splines)
    report["seconds"] = time.time() - t_start
    return results, report


# --------------------------------------------------------------------------
# Operator
# --------------------------------------------------------------------------

import bpy  # noqa: E402
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty  # noqa: E402
from bpy_extras.io_utils import ImportHelper  # noqa: E402
from mathutils import Matrix  # noqa: E402


def _body_centre(brep):
    """Centre of the body's bounding box (Blender units, body frame)."""
    from .kernel import load
    sm = load()
    try:
        bb = np.array(sm.brep_bounding_box(brep, True), float).reshape(2, 3)
    except Exception:
        bb = np.array(brep.bounding_box(), float).reshape(2, 3)
    return bb.mean(axis=0)


def _curve_object(coll, name, splines, M, placement, origin):
    """Curve object of the free curves (spans in their item's frame): with
    ORIGINAL the assembly placement goes into the CVs (or, with CENTRE, the
    object sits at the curves' centre)."""
    from .iges_import import _xform_spans, make_curve_object
    if placement == 'ORIGINAL':
        splines = [_xform_spans(sp, M) for sp in splines]
    T = np.eye(4)
    if origin == 'CENTRE':
        P = np.vstack([curvejoin.eval_span(s, np.linspace(0, 1, 9)) for sp in splines for s, _, _ in sp])
        c = 0.5 * (P.min(axis=0) + P.max(axis=0))
        T[:3, 3] = c
        splines = [_xform_spans(sp, np.linalg.inv(T)) for sp in splines]
    obj = make_curve_object(coll, name, splines)
    obj.matrix_world = Matrix([list(r) for r in T])
    return obj


def _size_ratios(res):
    """id(brep) -> how many times larger than that body (box diagonals) all bodies together are, as placed."""
    box, lo, hi = {}, [], []
    for _, brep, M, _ in res:
        if id(brep) not in box:
            box[id(brep)] = np.array(brep.bounding_box(), float).reshape(2, 3)
        b = box[id(brep)]
        C = np.array([[b[i, 0], b[j, 1], b[k, 2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        M = np.asarray(M, float)
        C = C @ M[:3, :3].T + M[:3, 3]
        lo.append(C.min(axis=0))
        hi.append(C.max(axis=0))
    if len(res) < 2:                # (on its own it is the model, however its box grows as it is turned)
        return {}
    model = float(np.linalg.norm(np.max(hi, axis=0) - np.min(lo, axis=0)))
    return {k: model / (float(np.linalg.norm(b[1] - b[0])) or model or 1.0) for k, b in box.items()}


def import_into_scene(context, path, stitch=True, extra_scale=1.0, placement='ORIGINAL', origin='KEEP',
                      curves=True, detail='MODEL'):
    """placement ORIGINAL: bodies keep their place in space; WORLD: every body
    is moved to the world origin (no assembly transform).
    origin KEEP: a body's origin is the world origin (with ORIGINAL the
    assembly placement goes into the geometry); CENTRE: it moves to the
    centre of the body's bounding box. With WORLD + CENTRE each body ends
    up centred on the world origin. curves: the file's free curves become
    curve objects too (placed the same way). detail MODEL: small bodies are
    meshed as finely as the whole model asks (store.body_settings); BODY: every
    body as finely as its own size does."""
    sc = (context.scene.unit_settings.scale_length or 1.0)
    wm = context.window_manager
    wm.progress_begin(0, 100)
    from . import importmesh
    pool = importmesh.ahead(path)
    try:
        res, rep = read_step(path, extra_scale / sc, stitch,
                             progress=lambda d, t: wm.progress_update(int(50 * d / max(t, 1))), curves=curves)
        return _build_scene(context, path, res, rep, placement, origin, detail,
                            lambda d, t: wm.progress_update(50 + int(50 * d / max(t, 1))), pool)
    finally:
        if pool is not None:
            pool.close()
        wm.progress_end()


def _build_scene(context, path, res, rep, placement, origin, detail, progress, pool=None):
    """The objects of what read_step gave (see import_into_scene). pool: importmesh.ahead's."""
    stem = os.path.splitext(os.path.basename(path))[0]
    coll = bpy.data.collections.new(stem)
    (context.collection or context.scene.collection).children.link(coll)
    objs = []
    ratio = _size_ratios(res) if detail == 'MODEL' else {}
    made = {}
    centred = {}
    from .importmesh import Mesher
    with Mesher(context, len(res), sum(b.face_count() for _, b, _, _ in res), pool) as mesher:
        for name, brep, M, info in res:
            M = np.array(M, float)
            key = (id(brep), M.tobytes(), origin, placement)
            if origin == 'CENTRE':
                ck = id(brep)
                if ck not in centred:              # instances share one brep: move it once
                    c = _body_centre(brep)
                    nb = brep.copy()
                    if np.abs(c).max() > 0.0:
                        from .kernel import load
                        load().translate(nb, tuple(float(-x) for x in c))
                    centred[ck] = (nb, c)
                geo, c = centred[ck]
                T = np.eye(4)
                T[:3, 3] = c
                M = np.eye(4) if placement == 'WORLD' else M @ T
            elif placement == 'ORIGINAL' and np.abs(M - np.eye(4)).max() > 1e-12:
                # origin at the world origin, the body stays where the assembly puts it:
                # the placement goes into the geometry
                geo, M = store.moved_copy(brep, M) if key not in made else None, np.eye(4)
            else:
                geo, M = brep, np.eye(4) if placement == 'WORLD' else M
            if key not in made:                    # (what the instances of one part share)
                made[key] = geo, store.brep_to_text(geo)
            geo, text = made[key]
            me = bpy.data.meshes.new(name)
            obj = bpy.data.objects.new(name, me)
            coll.objects.link(obj)
            obj.matrix_world = Matrix([list(r) for r in M])
            store.set_imported(obj, text, ratio.get(id(brep), 1.0))
            mesher.add(obj, geo)
            obj["nproto_step_source"] = os.path.basename(path)
            objs.append(obj)
        mesher.finish(progress)
    rep["repeats"], rep["unmeshed"] = mesher.repeated, len(mesher.crashed)
    for name, splines, M in rep.get("wires", []):
        obj = _curve_object(coll, name, splines, M, placement, origin)
        obj["nproto_step_source"] = os.path.basename(path)
        objs.append(obj)
    return objs, rep


class NPROTO_OT_import_step(bpy.types.Operator, ImportHelper):
    """Import B-rep solids, surfaces and curves from a STEP file (AP203 / AP214 / AP242) as exact trimmed NURBS"""
    bl_idname = "nproto.import_step"
    bl_label = "Import STEP"
    bl_options = {'REGISTER', 'UNDO', 'PRESET'}

    filename_ext = ".step"
    filter_glob: StringProperty(default="*.step;*.stp;*.STEP;*.STP", options={'HIDDEN'})
    stitch: BoolProperty(name="Stitch Faces", default=True,
                         description="Sew the faces of each body together (solids come back closed)")
    curves: BoolProperty(name="Curves", default=True,
                         description="Also import free curves (curve sets, wireframes) as curve objects")
    extra_scale: FloatProperty(name="Scale", default=1.0, min=1e-6, soft_max=1000.0,
                               description="Extra scale on top of the file's own units")

    placement: EnumProperty(
        name="Placement", default='ORIGINAL',
        items=[('ORIGINAL', "Original", "Imported bodies keep their original position in 3D space"),
               ('WORLD', "World Origin", "All imported bodies are moved to the world origin")])
    origin: EnumProperty(
        name="Origin", default='KEEP',
        items=[('KEEP', "Keep", "Body origin at the world origin (bodies keep their position through their geometry)"),
               ('CENTRE', "Centered", "Move the body origin to the centre of each body")])

    detail: EnumProperty(
        name="Mesh Detail", default='MODEL',
        items=[('MODEL', "Whole Model", "Small parts of a large model get fewer triangles: much quicker to import and "
                                        "display. An edited part gets its full detail, and so do selected ones with "
                                        "Rebuild / Re-tessellate. The exact surfaces are the same either way"),
               ('BODY', "Each Part", "Every part is meshed as finely as its own size asks, however small it is")])

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        lay.use_property_decorate = False
        lay.prop(self, "stitch")
        lay.prop(self, "curves")
        lay.prop(self, "extra_scale")
        lay.prop(self, "placement")
        lay.prop(self, "origin")
        lay.prop(self, "detail")

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        t_start = time.time()
        try:
            objs, rep = import_into_scene(context, self.filepath, self.stitch, self.extra_scale,
                                          self.placement, self.origin, self.curves, self.detail)
        except Exception as exc:
            self.report({'ERROR'}, f"STEP import failed: {exc}")
            return {'CANCELLED'}
        for o in context.selected_objects:
            o.select_set(False)
        for o in objs:
            o.select_set(True)
        if objs:
            context.view_layer.objects.active = objs[-1]
        msg = (f"Imported {rep['bodies']} bodies, {rep['faces']} faces ({rep['solids']} closed solids)"
               + (f", {rep['curves']} curves" if rep.get("curves") else "") + f" in {time.time() - t_start:.1f}s")
        bad_curves = sum(v for k, v in rep.get("reasons", {}).items() if k.startswith("curve: "))
        if bad_curves:
            msg += f" -- {bad_curves} curves could not be read"
            if not rep["failed"]:
                self.report({'WARNING'}, msg)
                return {'FINISHED'}
        if rep["unmeshed"]:
            self.report({'WARNING'}, f"{rep['unmeshed']} parts can't be shown (the kernel crashed on their meshes); "
                                     "their exact surfaces are there")
        if rep["failed"]:
            top = sorted(rep["reasons"].items(), key=lambda kv: -kv[1])[:3]
            msg += f" -- {rep['failed']} faces could not be built: " + "; ".join(f"{k} ({v})" for k, v in top)
            self.report({'WARNING'}, msg)
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


def menu_import(self, context):
    self.layout.operator(NPROTO_OT_import_step.bl_idname, text="STEP (.step)")


classes = (NPROTO_OT_import_step,)


def register():
    bpy.types.TOPBAR_MT_file_import.append(menu_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
