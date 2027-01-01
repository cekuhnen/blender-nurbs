"""IGES (5.x and older) import of surfaces, solids and curves.

Reads the fixed-format file (S, G, D, P, T sections) and turns into exact
trimmed NURBS faces:

* Trimmed surfaces (144) and bounded surfaces (143, 141), and IGES 5.3
  solids and shells (186 MSBO, 514 / 510 / 508 / 504 / 502). Untrimmed
  surfaces standing alone are whole faces; a bounded plane (108 form 1) is
  a planar face.
* Surfaces: rational B-spline (128), plane (108, 190), ruled (118),
  revolution (120), tabulated cylinder (122), offset (140), cylinder (192),
  cone (194), sphere (196), torus (198); the old parametric spline surface
  (114) is not read.
* Curves: rational B-spline (126), line (110), circular arc (100), conic
  arc (104: ellipse, parabola, hyperbola), composite (102), copious data /
  polylines (106), parametric spline (112); transformation matrices (124)
  on every entity. Trims use the exact model-space curves; a boundary that
  has only its (u, v) curve is lifted onto the surface.

Faces standing alone are joined into bodies where they meet (Join), each
solid or shell is one body; closed ones come back as closed bodies.
Free-standing curves become one curve object (Curves). Units are converted
to Blender units.
"""

import math
import os
import time

import numpy as np

from . import curvejoin
from .step_import import _append, _cover, arc_spans, bspline_spans, spans_to_kernel, sub_spans
from .step_import import Importer as _StepImporter

# --------------------------------------------------------------------------
# File
# --------------------------------------------------------------------------

UNIT_MM = {1: 25.4, 2: 1.0, 4: 304.8, 5: 1609344.0, 6: 1000.0, 7: 1e6, 8: 0.0254, 9: 0.001, 10: 10.0,
           11: 25.4e-6}
UNIT_NAMES = {"IN": 25.4, "INCH": 25.4, "MM": 1.0, "FT": 304.8, "MI": 1609344.0, "M": 1000.0, "KM": 1e6,
              "MIL": 0.0254, "UM": 0.001, "MICRON": 0.001, "CM": 10.0, "UIN": 25.4e-6}


class Entity:
    __slots__ = ("de", "etype", "pstart", "transform", "status", "form", "label", "sub", "params", "level")

    @property
    def blank(self):
        return self.status[0:2] == "01"

    @property
    def subordinate(self):
        return self.status[2:4] not in ("00", "  ", "")

    @property
    def use(self):
        return self.status[4:6]


def _int(s, default=0):
    s = s.strip()
    if not s:
        return default
    try:
        return int(s)
    except ValueError:
        try:
            return int(float(s.replace("D", "E")))
        except ValueError:
            return default


def _params(text, pd, rd):
    """Tokens of a parameter string: float / int / str (Hollerith) / None."""
    out = []
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i] == " ":
            i += 1
        if i >= n:
            break
        if text[i] == rd:
            break
        if text[i] == pd:
            out.append(None)
            i += 1
            continue
        j = i
        while j < n and text[j].isdigit():
            j += 1
        if j < n and j > i and text[j] in "Hh":
            ln = int(text[i:j])
            out.append(text[j + 1:j + 1 + ln])
            i = j + 1 + ln
        else:
            j = i
            while j < n and text[j] not in (pd, rd):
                j += 1
            tok = text[i:j].strip().replace("D", "E").replace("d", "e")
            if tok == "":
                out.append(None)
            else:
                try:
                    out.append(int(tok) if tok.lstrip("+-").isdigit() else float(tok))
                except ValueError:
                    out.append(tok)
            i = j
        while i < n and text[i] == " ":
            i += 1
        if i < n and text[i] == rd:
            break
        if i < n and text[i] == pd:
            i += 1
    return out


class IgesFile:
    def __init__(self, text):
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        sec = {"S": [], "G": [], "D": [], "P": [], "T": []}
        for ln in lines:
            if not ln.strip():
                continue
            ln = ln.ljust(80)
            c = ln[72]
            if c in sec:
                sec[c].append(ln)
            elif c == "C":
                raise ValueError("compressed IGES files are not read")
        if not sec["D"]:
            raise ValueError("not an IGES file (no directory entry section)")
        g = "".join(ln[:72] for ln in sec["G"])
        pd, rd = ",", ";"
        if g[:2] == "1H" and len(g) > 2:
            pd = g[2]
            k = 3 if g[3:4] == pd else 4
            rest = g[k:]
            if rest.startswith("1H") and len(rest) > 2:
                rd = rest[2]
        elif g[:1] and g[:1] != ",":
            pass
        self.pd, self.rd = pd, rd
        self.globals = _params(g, pd, rd)
        # directory entries: two lines each
        self.ents = {}
        D = sec["D"]
        for k in range(0, len(D) - 1, 2):
            a, b = D[k], D[k + 1]
            f = lambda ln, i: ln[8 * i:8 * i + 8]
            e = Entity()
            e.de = _int(a[73:80]) or (k + 1)
            e.etype = _int(f(a, 0))
            e.pstart = _int(f(a, 1))
            e.level = _int(f(a, 4))
            e.transform = _int(f(a, 6))
            e.status = f(a, 8).replace(" ", "0")
            e.form = _int(f(b, 4))
            e.label = f(b, 7).strip()
            e.sub = _int(f(b, 8))
            e.params = None
            self.ents[e.de] = e
        # parameter data, grouped by their directory entry pointer
        chunks = {}
        for ln in sec["P"]:
            de = _int(ln[64:72])
            chunks.setdefault(de, []).append(ln[:64])
        for de, parts in chunks.items():
            e = self.ents.get(de)
            if e is None:
                continue
            toks = _params("".join(parts), pd, rd)
            e.params = toks[1:] if toks else []

    def __getitem__(self, de):
        return self.ents[int(de)]

    def get(self, de):
        return self.ents.get(int(de)) if de else None

    def glob(self, k, default=None):
        """Global parameter k (1-based)."""
        v = self.globals[k - 1] if len(self.globals) >= k else None
        return default if v is None else v

    def mm_per_unit(self):
        """Millimetres per model unit (scale and units of the global section)."""
        flag = _int(str(self.glob(14, 2)), 2)
        name = str(self.glob(15, "") or "").strip().upper()
        f = UNIT_MM.get(flag)
        if flag == 3 or f is None:
            f = UNIT_NAMES.get(name, 1.0)
        try:
            sc = float(self.glob(13, 1.0)) or 1.0
        except (TypeError, ValueError):
            sc = 1.0
        return f / sc

    def matrix(self, de):
        """4x4 of the transformation matrix entity de (with its own parents), identity for 0."""
        Mx = np.eye(4)
        seen = set()
        while de and de not in seen:
            seen.add(de)
            e = self.get(de)
            if e is None or e.etype != 124 or not e.params:
                break
            p = [float(x or 0.0) for x in e.params[:12]]
            T = np.eye(4)
            T[0, :4], T[1, :4], T[2, :4] = p[0:4], p[4:8], p[8:12]
            Mx = T @ Mx
            de = e.transform
        return Mx


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def _h(P, W=None):
    """Homogeneous rows of 3D points (and weights)."""
    P = np.asarray(P, float)
    W = np.ones(len(P)) if W is None else np.asarray(W, float)
    return np.column_stack([P * W[:, None], W])


def _xform_spans(spans, M):
    if M is None or np.abs(M - np.eye(4)).max() == 0:
        return spans
    out = []
    for s, t0, t1 in spans:
        s = np.asarray(s, float).copy()
        w = s[:, 3:4]
        P = s[:, :3] / w
        P = P @ M[:3, :3].T + M[:3, 3]
        out.append((np.column_stack([P * w, w]), t0, t1))
    return out


def _bezier_from_poly(a, b, c, d, h):
    """Bezier CVs of a + b s + c s^2 + d s^3 on [0, h]."""
    b, c, d = b * h, c * h * h, d * h ** 3
    return np.array([a, a + b / 3, a + 2 * b / 3 + c / 3, a + b + c + d])


def _reverse_spans(spans):
    if not spans:
        return spans
    a, b = spans[0][1], spans[-1][2]
    return [(s[::-1].copy(), a + b - t1, a + b - t0) for s, t0, t1 in reversed(spans)]


def _eval_spans(spans, n=9):
    return np.vstack([curvejoin.eval_span(s, np.linspace(0, 1, n)) for s, _, _ in spans])


def _ends(spans):
    a = curvejoin.eval_span(spans[0][0], [0.0])[0]
    b = curvejoin.eval_span(spans[-1][0], [1.0])[0]
    return a, b


class Reader(_StepImporter):
    """Curves and surfaces of an IGES file in millimetres."""

    def __init__(self, ig, f=1.0):
        from .kernel import load
        self.sm = load()
        self.ext = self.sm.blender_ext
        self.ig, self.f = ig, f
        self.sf = None
        self.ang = 1.0
        self.tol = 1e-6
        self.warnings = {}
        self._curve_cache = {}

    def warn(self, msg):
        self.warnings[msg] = self.warnings.get(msg, 0) + 1

    def M(self, e):
        """The entity's own placement, its coordinates to millimetres."""
        Mx = self.ig.matrix(e.transform) if e.transform else np.eye(4)
        S = np.diag([self.f, self.f, self.f, 1.0])
        return S @ Mx

    # -- curves ------------------------------------------------------------
    def curve(self, de, model=True):
        """[(span (k, 4) homogeneous, t0, t1)] of a curve entity, in its own
        parameter, in millimetres (model) or raw 2D (u, v, 0) (model False:
        a parameter-space curve, no unit scale but its own transforms)."""
        key = (int(de), model)
        if key in self._curve_cache:
            return self._curve_cache[key]
        spans = self._local_spans(de)
        if model:
            spans = _xform_spans(spans, np.diag([self.f, self.f, self.f, 1.0]))
        self._curve_cache[key] = spans
        return spans

    def _curve_local(self, e, model):
        p, t = e.params, e.etype
        if t == 126:
            K, M = int(p[0]), int(p[1])
            n = K + 1
            i = 6
            U = [float(x) for x in p[i:i + n + M + 1]]
            i += n + M + 1
            W = [float(x) for x in p[i:i + n]]
            i += n
            P = np.array([float(x or 0.0) for x in p[i:i + 3 * n]]).reshape(n, 3)
            i += 3 * n
            v0, v1 = float(p[i]), float(p[i + 1])
            spans = bspline_spans(list(_h(P, W)), U, M)
            if v0 > spans[0][1] + 1e-12 or v1 < spans[-1][2] - 1e-12:
                pieces = sub_spans(spans, max(v0, spans[0][1]), min(v1, spans[-1][2]))
                ts = np.linspace(v0, v1, len(pieces) + 1)
                spans = [(s, ts[k], ts[k + 1]) for k, s in enumerate(pieces)]
            return spans
        if t == 110:
            a = np.array([float(x or 0.0) for x in p[0:3]])
            b = np.array([float(x or 0.0) for x in p[3:6]])
            return [(_h([a, b]), 0.0, 1.0)]
        if t == 100:
            zt, x1, y1, x2, y2, x3, y3 = (float(x or 0.0) for x in p[:7])
            c = np.array([x1, y1, zt])
            r = math.hypot(x2 - x1, y2 - y1)
            a0 = math.atan2(y2 - y1, x2 - x1)
            a1 = math.atan2(y3 - y1, x3 - x1)
            while a1 <= a0 + 1e-12:
                a1 += 2 * math.pi
            if a1 - a0 > 2 * math.pi - 1e-9 and math.hypot(x3 - x2, y3 - y2) > 1e-9 * max(r, 1e-300):
                a1 -= 2 * math.pi
            sp = arc_spans(c, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), r, r, a0, a1)
            ts = np.linspace(a0, a1, len(sp) + 1)
            return [(s, ts[k], ts[k + 1]) for k, s in enumerate(sp)]
        if t == 104:
            return self._conic(e)
        if t == 102:
            out, t0 = [], 0.0
            for de in p[1:1 + int(p[0])]:
                for s, a, b in self._local_spans(de):
                    out.append((s, t0, t0 + (b - a)))
                    t0 += b - a
            return out
        if t == 106:
            ip, n = int(p[0]), int(p[1])
            if e.form in (1, 11, 63):
                zt = float(p[2] or 0.0)
                Q = np.array([float(x or 0.0) for x in p[3:3 + 2 * n]]).reshape(n, 2)
                P = np.column_stack([Q, np.full(n, zt)])
            else:
                step = 6 if ip == 3 else 3
                Q = np.array([float(x or 0.0) for x in p[2:2 + step * n]]).reshape(n, step)
                P = Q[:, :3]
            if e.form == 63 and np.linalg.norm(P[0] - P[-1]) > 0:
                P = np.vstack([P, P[:1]])
            return [(_h(P[k:k + 2]), float(k), float(k + 1)) for k in range(len(P) - 1)
                    if np.linalg.norm(P[k + 1] - P[k]) > 0]
        if t == 112:
            n = int(p[3])
            T = [float(x) for x in p[4:4 + n + 1]]
            i = 4 + n + 1
            out = []
            for k in range(n):
                c = [float(x or 0.0) for x in p[i:i + 12]]
                i += 12
                h = T[k + 1] - T[k]
                cx = _bezier_from_poly(*c[0:4], h)
                cy = _bezier_from_poly(*c[4:8], h)
                cz = _bezier_from_poly(*c[8:12], h)
                out.append((_h(np.column_stack([cx, cy, cz])), T[k], T[k + 1]))
            return out
        if t == 130:
            raise ValueError("offset curves (130) are not read")
        raise ValueError(f"curve type {t} is not read")

    def _conic(self, e):
        A, B, C, D, E, F, zt, x1, y1, x2, y2 = (float(x or 0.0) for x in e.params[:11])
        P0, P2 = np.array([x1, y1]), np.array([x2, y2])
        if e.form == 1 or (e.form == 0 and B * B - 4 * A * C < 0):
            # ellipse in standard position: A x^2 + C y^2 + F = 0
            a = math.sqrt(abs(F / A))
            b = math.sqrt(abs(F / C))
            t0 = math.atan2(y1 / b, x1 / a)
            t1 = math.atan2(y2 / b, x2 / a)
            while t1 <= t0 + 1e-12:
                t1 += 2 * math.pi
            sp = arc_spans(np.array([0.0, 0.0, zt]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), a, b, t0, t1)
            ts = np.linspace(t0, t1, len(sp) + 1)
            return [(s, ts[k], ts[k + 1]) for k, s in enumerate(sp)]
        # parabola / hyperbola: one rational quadratic between the ends, its
        # middle CV where the end tangents meet, its weight from the shoulder point
        grad = lambda q: np.array([2 * A * q[0] + B * q[1] + D, B * q[0] + 2 * C * q[1] + E])
        n0, n2 = grad(P0), grad(P2)
        Mx = np.array([n0, n2])
        P1 = np.linalg.solve(Mx, [n0 @ P0, n2 @ P2])
        Mid = 0.5 * (P0 + P2)
        dvec = P1 - Mid
        Q = lambda q: A * q[0] ** 2 + B * q[0] * q[1] + C * q[1] ** 2 + D * q[0] + E * q[1] + F
        # Q(Mid + s d) = a2 s^2 + a1 s + a0
        a0 = Q(Mid)
        a2 = A * dvec[0] ** 2 + B * dvec[0] * dvec[1] + C * dvec[1] ** 2
        a1 = Q(Mid + dvec) - a0 - a2
        roots = np.roots([a2, a1, a0]) if abs(a2) > 1e-300 else np.array([-a0 / a1])
        roots = [float(r.real) for r in np.atleast_1d(roots) if abs(r.imag) < 1e-12 and 0 < r.real < 1]
        if not roots:
            raise ValueError("conic arc without a shoulder point")
        s = min(roots)
        w = s / (1 - s)
        cv = np.array([[*P0, zt, 1.0], [*(P1 * w), zt * w, w], [*P2, zt, 1.0]])
        return [(cv, 0.0, 1.0)]

    # -- surfaces ----------------------------------------------------------
    def surface(self, de, pts=None, seam_pts=None):
        """(du, dv, grid (nu, nv, 4) homogeneous, Uu, Uv) in millimetres, or
        ("offset", base, distance); analytic ones bounded to the face's
        points pts. Plus the surface's IGES parameterisation:
        returns (data, uvmap) with uvmap(u, v) -> point (or None)."""
        e = self.ig[de]
        M = self.M(e)
        data, uvmap = self._surface_local(e, pts if pts is None else self._to_local(pts, M), seam_pts)
        return self._xform_data(data, M), (None if uvmap is None else (lambda u, v: _apply(M, uvmap(u, v))))

    @staticmethod
    def _to_local(pts, M):
        Mi = np.linalg.inv(M)
        P = np.asarray(pts, float).reshape(-1, 3)
        return P @ Mi[:3, :3].T + Mi[:3, 3]

    def _xform_data(self, data, M):
        if isinstance(data, tuple) and data and data[0] == "offset":
            s = float(np.cbrt(abs(np.linalg.det(M[:3, :3]))))
            return ("offset", self._xform_data(data[1], M), data[2] * s)
        du, dv, G, Uu, Uv = data
        w = G[..., 3:4]
        P = G[..., :3] / w
        P = P @ M[:3, :3].T + M[:3, 3]
        return du, dv, np.concatenate([P * w, w], axis=-1), Uu, Uv

    def _surface_local(self, e, pts, seam_pts):
        p, t = e.params, e.etype
        if t == 128:
            K1, K2, M1, M2 = (int(x) for x in p[:4])
            n1, n2 = K1 + 1, K2 + 1
            i = 9
            Uu = [float(x) for x in p[i:i + n1 + M1 + 1]]
            i += n1 + M1 + 1
            Uv = [float(x) for x in p[i:i + n2 + M2 + 1]]
            i += n2 + M2 + 1
            W = np.array([float(x) for x in p[i:i + n1 * n2]]).reshape(n2, n1).T
            i += n1 * n2
            P = np.array([float(x or 0.0) for x in p[i:i + 3 * n1 * n2]]).reshape(n2, n1, 3).transpose(1, 0, 2)
            G = np.concatenate([P * W[..., None], W[..., None]], axis=2)
            from .step_import import _clamp_dir
            G, Uu2 = _clamp_dir(G, Uu, M1)
            Gt, Uv2 = _clamp_dir(G.transpose(1, 0, 2), Uv, M2)
            data = (M1, M2, Gt.transpose(1, 0, 2), Uu2, Uv2)
            return data, _grid_map(data)
        if t == 108:
            A, B, C, D = (float(x or 0.0) for x in p[:4])
            n = np.array([A, B, C])
            ln = float(np.linalg.norm(n))
            if ln == 0:
                raise ValueError("plane with no normal")
            n /= ln
            o = n * (D / ln)
            x = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
            x /= np.linalg.norm(x)
            y = np.cross(n, x)
            return self._plane(o, x, y, pts), None
        if t == 190:
            o = self._point(p[0])
            z = self._dir(p[1])
            x = self._dir(p[2]) if e.form == 1 and len(p) > 2 and p[2] else None
            x = _perp(z, x)
            return self._plane(o, x, np.cross(z, x), pts), None
        if t in (192, 194):
            o = self._point(p[0])
            z = self._dir(p[1])
            R = float(p[2])
            ang = float(p[3]) if t == 194 else 0.0
            ref = self._dir(p[4 if t == 194 else 3]) if e.form == 1 else None
            x = _perp(z, ref)
            y = np.cross(z, x)
            tana = math.tan(math.radians(ang)) if t == 194 else 0.0
            if pts is None:
                raise ValueError("an analytic surface needs its trim curves")
            h = (pts - o) @ z
            ph = 0.02 * np.ptp(h) + 1e-6
            h0, h1 = h.min() - ph, h.max() + ph
            if tana and (R + h0 * tana) * (R + h1 * tana) < 0:
                apex = -R / tana
                h0, h1 = (apex, h1) if R + h1 * tana > 0 else (h0, apex)
            th0, th1 = self._angle_range(pts, o, x, y, seam_pts)
            prof = np.array([[R + h0 * tana, h0, 1.0], [R + h1 * tana, h1, 1.0]])
            return self._revolve(prof, 1, [0, 0, 1, 1], o, x, y, z, th0, th1), None
        if t == 196:
            o = self._point(p[0])
            R = float(p[1])
            z = self._dir(p[2]) if e.form == 1 else np.array([0, 0, 1.0])
            ref = self._dir(p[3]) if e.form == 1 else None
            x = _perp(z, ref)
            y = np.cross(z, x)
            if pts is None:
                ph0, ph1, th0, th1 = -math.pi / 2, math.pi / 2, 0.0, 2 * math.pi
            else:
                d = pts - o
                ph = np.arcsin(np.clip((d @ z) / R, -1, 1))
                pad = 0.02 * np.ptp(ph) + 1e-4
                ph0, ph1 = max(-math.pi / 2, ph.min() - pad), min(math.pi / 2, ph.max() + pad)
                far = np.linalg.norm(d - np.outer(d @ z, z), axis=1) > 1e-6 * R
                th0, th1 = self._angle_range(pts[far] if far.any() else pts, o, x, y, seam_pts)
            prof_sp = arc_spans(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), R, R, ph0, ph1)
            prof, U = self._spans_rows(prof_sp)
            return self._revolve(prof, 2, U, o, x, y, z, th0, th1), None
        if t == 198:
            o = self._point(p[0])
            z = self._dir(p[1])
            Rm, rm = float(p[2]), float(p[3])
            ref = self._dir(p[4]) if e.form == 1 else None
            x = _perp(z, ref)
            y = np.cross(z, x)
            if pts is None:
                q0, q1, th0, th1 = 0.0, 2 * math.pi, 0.0, 2 * math.pi
            else:
                d = pts - o
                rho = np.linalg.norm(d - np.outer(d @ z, z), axis=1)
                q0, q1 = _cover(np.arctan2(d @ z, rho - Rm), None)
                th0, th1 = self._angle_range(pts, o, x, y, seam_pts)
            prof_sp = arc_spans(np.array([Rm, 0, 0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), rm, rm, q0, q1)
            prof, U = self._spans_rows(prof_sp)
            return self._revolve(prof, 2, U, o, x, y, z, th0, th1), None
        if t == 118:
            return self._ruled(e), None
        if t == 120:
            return self._revolution(e)
        if t == 122:
            return self._tabulated(e)
        if t == 140:
            d = float(p[3])
            base = self.ig[p[4]]
            data, _ = self._surface_local(base, pts, seam_pts)
            data = self._xform_data(data, self.ig.matrix(base.transform) if base.transform else np.eye(4))
            return ("offset", data, d), None
        if t == 114:
            raise ValueError("parametric spline surfaces (114) are not read")
        raise ValueError(f"surface type {t} is not read")

    def _point(self, de):
        e = self.ig[de]
        q = np.array([float(x or 0.0) for x in e.params[:3]])
        return _apply(self.ig.matrix(e.transform), q) if e.transform else q

    def _dir(self, de):
        e = self.ig[de]
        q = np.array([float(x or 0.0) for x in e.params[:3]])
        if e.transform:
            q = self.ig.matrix(e.transform)[:3, :3] @ q
        return q / np.linalg.norm(q)

    def _plane(self, o, x, y, pts):
        if pts is None:
            raise ValueError("an unbounded plane")
        u = (pts - o) @ x
        v = (pts - o) @ y
        pu, pv = 0.02 * np.ptp(u) + 1e-6, 0.02 * np.ptp(v) + 1e-6
        u0, u1, v0, v1 = u.min() - pu, u.max() + pu, v.min() - pv, v.max() + pv
        G = np.zeros((2, 2, 4))
        for i, uu in enumerate((u0, u1)):
            for j, vv in enumerate((v0, v1)):
                G[i, j] = [*(o + uu * x + vv * y), 1.0]
        return 1, 1, G, [0, 0, 1, 1], [0, 0, 1, 1]

    def _local_spans(self, de):
        """Spans of a curve entity in its parent's frame, in raw file units
        (the parent surface's own transform and the unit scale come after)."""
        e = self.ig[de]
        sp = self._curve_local(e, True)
        return _xform_spans(sp, self.ig.matrix(e.transform)) if e.transform else sp

    @staticmethod
    def _norm_spans(spans):
        a, b = spans[0][1], spans[-1][2]
        L = (b - a) or 1.0
        return [(s, (t0 - a) / L, (t1 - a) / L) for s, t0, t1 in spans]

    def _ruled(self, e):
        p = e.params
        c1 = self._norm_spans(self._local_spans(p[0]))
        c2 = self._norm_spans(self._local_spans(p[1]))
        if int(p[2] or 0) == 1:
            c2 = self._norm_spans(_reverse_spans(c2))
        if e.form == 0:
            self.warn("ruled surface by arc length read by parameter")
        br = sorted({0.0, 1.0} | {t for _, t, _ in c1} | {t for _, t, _ in c2})
        br = [b for k, b in enumerate(br) if k == 0 or b - br[k - 1] > 1e-12]
        q = max(max(len(s) for s, _, _ in c1), max(len(s) for s, _, _ in c2)) - 1
        rows = []
        for c in (c1, c2):
            pieces = []
            for a, b in zip(br[:-1], br[1:]):
                sub = sub_spans(c, a, b)
                pieces.append(curvejoin.elevate(np.asarray(sub[0], float), q))
            rows.append(self._spans_rows(pieces, cart3=True)[0])
        Uu = [br[0]] * (q + 1) + [b for b in br[1:-1] for _ in range(q)] + [br[-1]] * (q + 1)
        G = np.stack([rows[0], rows[1]], axis=1)
        return q, 1, G, Uu, [0, 0, 1, 1]

    def _revolution(self, e):
        p = e.params
        axis = self._local_spans(p[0])
        a, b = _ends(axis)
        z = (b - a) / np.linalg.norm(b - a)
        prof = self._local_spans(p[1])
        sa, ta = float(p[2]), float(p[3])
        spans = [s for s, _, _ in prof]
        x = _perp(z, None)
        y = np.cross(z, x)
        data = self._revolve_3d(spans, a, x, y, z, sa, ta)
        pr0, pr1 = prof[0][1], prof[-1][2]

        def uvmap(u, v):            # u: the profile's parameter, v: the angle
            for s, t0, t1 in prof:
                if u <= t1 + 1e-12 or s is prof[-1][0]:
                    q = curvejoin.eval_span(s, [min(max((u - t0) / (t1 - t0), 0.0), 1.0)])[0]
                    break
            r = q - a
            h = r @ z
            rho = r - h * z
            return a + h * z + math.cos(v) * rho + math.sin(v) * np.cross(z, rho)
        return data, uvmap

    def _tabulated(self, e):
        p = e.params
        prof = self._local_spans(p[0])
        L = np.array([float(x or 0.0) for x in p[1:4]])
        c0, _ = _ends(prof)
        d = L - c0
        rows, U = self._spans_rows([s for s, _, _ in prof], cart3=True)
        q = max(len(s) for s, _, _ in prof) - 1
        G = np.zeros((len(rows), 2, 4))
        for i, r in enumerate(rows):
            w = r[3]
            G[i, 0] = r
            G[i, 1] = [*((r[:3] / w + d) * w), w]
        t0, t1 = prof[0][1], prof[-1][2]

        def uvmap(u, v):            # u in [0, 1] along the directrix, v in [0, 1] along the generatrix
            tt = t0 + u * (t1 - t0)
            for s, a_, b_ in prof:
                if tt <= b_ + 1e-12 or s is prof[-1][0]:
                    return curvejoin.eval_span(s, [min(max((tt - a_) / (b_ - a_), 0.0), 1.0)])[0] + v * d
        return (q, 1, G, U, [0, 0, 1, 1]), uvmap


def _apply(M, p):
    return M[:3, :3] @ np.asarray(p, float) + M[:3, 3]


def _perp(n, hint=None):
    n = np.asarray(n, float)
    if hint is not None:
        h = np.asarray(hint, float) - (np.asarray(hint, float) @ n) * n
        if np.linalg.norm(h) > 1e-9:
            return h / np.linalg.norm(h)
    h = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
    return h / np.linalg.norm(h)


def _grid_map(data):
    """(u, v) -> point of a B-spline surface (du, dv, G, Uu, Uv) in its own knots."""
    du, dv, G, Uu, Uv = data
    from . import geom

    def at(u, v):
        u = min(max(u, Uu[du]), Uu[len(Uu) - du - 1])
        v = min(max(v, Uv[dv]), Uv[len(Uv) - dv - 1])
        nu, nv = G.shape[:2]
        su = geom.find_span(nu - 1, du, u, Uu)
        sv = geom.find_span(nv - 1, dv, v, Uv)
        Nu = geom.basis_funs(su, u, du, Uu)
        Nv = geom.basis_funs(sv, v, dv, Uv)
        acc = np.zeros(4)
        for a in range(du + 1):
            for b in range(dv + 1):
                acc += Nu[a] * Nv[b] * G[su - du + a, sv - dv + b]
        return acc[:3] / acc[3]
    return at


# --------------------------------------------------------------------------
# Faces
# --------------------------------------------------------------------------

def _seam_points(loop):
    """Midpoints of the curves a loop runs along twice, once each way (a
    seam), from a loop of span lists."""
    out = []
    ends = [_ends(c) for c in loop]
    for i in range(len(loop)):
        for j in range(i + 1, len(loop)):
            a0, a1 = ends[i]
            b0, b1 = ends[j]
            s = max(float(np.ptp(_eval_spans(loop[i], 3), axis=0).max()), 1e-9)
            if np.linalg.norm(a0 - b1) <= 1e-6 * s and np.linalg.norm(a1 - b0) <= 1e-6 * s \
                    and np.linalg.norm(a0 - a1) > 1e-6 * s:
                out.append(curvejoin.eval_span(loop[i][len(loop[i]) // 2][0], [0.5])[0])
    return np.array(out) if out else None


def _cut_between(spans, A, B, rel=1e-7):
    """The piece of a curve between the points A and B (an edge's
    vertices), when the curve runs on past them."""
    from .step_import import closest_param
    P = _eval_spans(spans, 5)
    size = float(np.linalg.norm(np.ptp(P, axis=0))) or 1.0
    a, b = _ends(spans)
    if np.linalg.norm(a - A) <= rel * size and np.linalg.norm(b - B) <= rel * size:
        return spans
    if np.linalg.norm(A - B) <= rel * size:
        return spans
    ta, tb = closest_param(spans, A), closest_param(spans, B)
    if tb <= ta + 1e-12:
        return spans
    pieces = sub_spans(spans, ta, tb)
    ts = np.linspace(ta, tb, len(pieces) + 1)
    return [(s, ts[k], ts[k + 1]) for k, s in enumerate(pieces)]


class Faces(Reader):
    """Faces of an IGES file as kernel B-reps (in millimetres)."""

    def components(self, de, Mparent=None):
        """A boundary curve as its pieces (span lists), in millimetres: the
        parts of a composite curve, else the curve itself."""
        e = self.ig[de]
        Mp = np.eye(4) if Mparent is None else Mparent
        if e.transform:
            Mp = Mp @ self.ig.matrix(e.transform)
        if e.etype == 102:
            out = []
            for c in e.params[1:1 + int(e.params[0])]:
                out += self.components(c, Mp)
            return out
        S = np.diag([self.f, self.f, self.f, 1.0])
        return [_xform_spans(self._curve_local(e, True), S @ Mp)]

    def uv_components(self, de, Mparent=None):
        """Parameter-space curve pieces (2D, as span lists)."""
        e = self.ig[de]
        Mp = np.eye(4) if Mparent is None else Mparent
        if e.transform:
            Mp = Mp @ self.ig.matrix(e.transform)
        if e.etype == 102:
            out = []
            for c in e.params[1:1 + int(e.params[0])]:
                out += self.uv_components(c, Mp)
            return out
        return [_xform_spans(self._curve_local(e, False), Mp)]

    def lift(self, pieces, uvmap):
        """3D span lists of parameter-space curves on the surface uvmap."""
        from .step_export import _interp_cubic
        out = []
        for sp in pieces:
            Q = _eval_spans(sp, 17)[:, :2]
            P = np.array([uvmap(float(u), float(v)) for u, v in Q])
            keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-12]
            P = P[keep]
            if len(P) < 2:
                continue
            if len(P) < 4:
                out.append([(_h(P[k:k + 2]), float(k), float(k + 1)) for k in range(len(P) - 1)])
                continue
            dg, C, U = _interp_cubic(P)
            out.append(bspline_spans(list(_h(C)), U, dg))
        return out

    def boundary(self, de, uvmap):
        """Span lists of a curve on a surface (142) or a boundary (141):
        its model-space pieces, or its lifted parameter-space ones."""
        e = self.ig[de]
        p = e.params
        if e.etype == 142:
            bptr, cptr, pref = (p[2] or 0), (p[3] or 0), (p[4] or 0)
            if cptr and (pref != 1 or not bptr or uvmap is None):
                try:
                    return self.components(cptr)
                except Exception:
                    if not bptr:
                        raise
            if bptr and uvmap is not None:
                return self.lift(self.uv_components(bptr), uvmap)
            if cptr:
                return self.components(cptr)
            raise ValueError("a trim curve with no curve")
        if e.etype == 141:
            n = int(p[3])
            i, out = 4, []
            for _ in range(n):
                crv, sense, k = p[i], int(p[i + 1] or 1), int(p[i + 2] or 0)
                pcs = p[i + 3:i + 3 + k]
                i += 3 + k
                try:
                    pieces = self.components(crv)
                except Exception:
                    if not pcs or uvmap is None:
                        raise
                    pieces = []
                    for pc in pcs:
                        pieces += self.lift(self.uv_components(pc), uvmap)
                if sense == 2:
                    pieces = [_reverse_spans(s) for s in reversed(pieces)]
                out += pieces
            return out
        raise ValueError(f"boundary type {e.etype} is not read")

    def surface_boundary(self, data):
        """The edges of a B-spline surface's domain as a loop (span lists,
        collapsed sides left out)."""
        du, dv, G, Uu, Uv = data
        sides = [(list(G[:, 0]), Uu, du, False), (list(G[-1, :]), Uv, dv, False),
                 (list(G[:, -1]), Uu, du, True), (list(G[0, :]), Uv, dv, True)]
        out = []
        for rows, U, p, rev in sides:
            sp = bspline_spans(rows, U, p)
            P = _eval_spans(sp, 5)
            if float(np.linalg.norm(np.ptp(P, axis=0))) <= 1e-9 * (1.0 + float(np.abs(P).max())):
                continue
            out.append(_reverse_spans(sp) if rev else sp)
        return out

    def trimmed(self, sptr, loops, flip=False, outer_is_domain=False):
        """Kernel face of a surface entity cut by loops (lists of span lists,
        the outer one first). outer_is_domain: the outer loop is the
        surface's domain boundary (loops are only the holes)."""
        allp = [s for L in loops for sp in L for s in sp]
        pts = np.vstack([curvejoin.eval_span(s, np.linspace(0, 1, 9)) for s, _, _ in allp]) if allp else None
        seams = [x for x in (_seam_points(L) for L in loops if L) if x is not None]
        seam_pts = np.vstack(seams) if seams else None
        data, uvmap = self.surface(sptr, pts, seam_pts)
        if outer_is_domain:
            if isinstance(data, tuple) and data[0] == "offset":
                raise ValueError("holes in an untrimmed offset surface")
            loops = [self.surface_boundary(data)] + loops
        loops = [L for L in loops if L]
        if not loops:
            return self.ext.brep_from_surface(self.make_surface(data, flip))
        counts, curves = [], []
        for L in loops:
            counts.append(len(L))
            curves += [spans_to_kernel(self.ext, [s for s, _, _ in sp]) for sp in L]
        try:
            return self.sm.trim_surface_with_3d_curves(self.make_surface(data, flip), counts, curves)
        except Exception:
            probe = self.make_surface(data, flip)
            curves = [self._projected_curve(probe, [s for s, _, _ in sp]) for L in loops for sp in L]
            return self.sm.trim_surface_with_3d_curves(self.make_surface(data, flip), counts, curves)

    def _uvmap_of(self, sptr):
        try:
            return self.surface(sptr, None)[1]
        except Exception:
            return None

    def face144(self, de):
        p = self.ig[de].params
        sptr, n1, n2 = p[0], int(p[1] or 0), int(p[2] or 0)
        pto = p[3] if len(p) > 3 else 0
        pti = p[4:4 + n2]
        st = self.ig[sptr].etype
        uvmap = self._uvmap_of(sptr) if st in (128, 120, 122) else None
        loops = []
        if n1 and pto:
            loops.append(self.boundary(pto, uvmap))
        for b in pti:
            loops.append(self.boundary(b, uvmap))
        return self.trimmed(sptr, loops, outer_is_domain=not (n1 and pto) and bool(pti))

    def face143(self, de):
        p = self.ig[de].params
        sptr, n = p[1], int(p[2] or 0)
        st = self.ig[sptr].etype
        uvmap = self._uvmap_of(sptr) if st in (128, 120, 122) else None
        loops = [self.boundary(b, uvmap) for b in p[3:3 + n]]
        return self.trimmed(sptr, loops)

    def face108(self, de):
        """A bounded plane (form 1): the plane cut by its boundary curve."""
        p = self.ig[de].params
        return self.trimmed(de, [self.components(p[4])])

    def untrimmed(self, de):
        return self.trimmed(de, [])

    # -- solids --------------------------------------------------------------
    def face510(self, de, reversed_face, el_cache):
        p = self.ig[de].params
        sptr, n = p[0], int(p[1] or 0)
        outer_flag = int(p[2] or 0)
        loops = []
        for lp in p[3:3 + n]:
            q = self.ig[lp].params
            k, i, loop = int(q[0]), 1, []
            for _ in range(k):
                typ, lst, ndx, of, nk = int(q[i] or 0), q[i + 1], int(q[i + 2]), int(q[i + 3] or 0), int(q[i + 4] or 0)
                i += 5 + 2 * nk
                if typ == 1:                 # a vertex (a collapsed edge)
                    continue
                spans = self.edge504(lst, ndx, el_cache)
                loop.append(spans if of else _reverse_spans(spans))
            if loop:
                loops.append(loop)
        if not outer_flag and len(loops) > 1:
            # no outer loop said: the outer one is the longest round
            ln = [sum(float(np.linalg.norm(np.diff(_eval_spans(sp, 9), axis=0), axis=1).sum()) for sp in L)
                  for L in loops]
            k = int(np.argmax(ln))
            loops = [loops[k]] + loops[:k] + loops[k + 1:]
        if reversed_face:
            # the loops run round the surface's own normal: with the surface turned over, the other way round
            loops = [[_reverse_spans(sp) for sp in reversed(L)] for L in loops]
        return self.trimmed(sptr, loops, flip=reversed_face)

    def edge504(self, lst, ndx, cache):
        key = (int(lst), ndx)
        if key in cache:
            return cache[key]
        q = self.ig[lst].params
        j = 1 + 5 * (ndx - 1)
        crv, svp, sv, tvp, tv = q[j:j + 5]
        spans = self.curve(crv)
        try:
            A, B = self.vertex502(svp, int(sv)), self.vertex502(tvp, int(tv))
            spans = _cut_between(spans, A, B)
        except Exception:
            pass
        cache[key] = spans
        return spans

    def vertex502(self, de, k):
        e = self.ig[de]
        q = e.params
        P = np.array([float(x or 0.0) for x in q[1 + 3 * (k - 1):4 + 3 * (k - 1)]])
        M = self.ig.matrix(e.transform) if e.transform else np.eye(4)
        return _apply(M, P) * self.f

    def shell514(self, de, reversed_shell, el_cache):
        """[face B-rep or the exception that stopped it] of a shell."""
        p = self.ig[de].params
        out = []
        for k in range(int(p[0])):
            fde, of = p[1 + 2 * k], int(p[2 + 2 * k] if p[2 + 2 * k] is not None else 1)
            rev = (of == 0) != reversed_shell
            try:
                out.append(self.face510(fde, rev, el_cache))
            except Exception as exc:
                st = self.ig[self.ig[fde].params[0]].etype if self.ig.get(fde) and self.ig[fde].params else "?"
                out.append(ValueError(f"face on a type {st} surface: {exc}"))
        return out


# --------------------------------------------------------------------------
# Bodies
# --------------------------------------------------------------------------

FACE_TYPES = (144, 143, 128, 118, 120, 122, 140, 190, 192, 194, 196, 198)
CURVE_TYPES = (100, 102, 104, 106, 110, 112, 126)


def _children(e):
    """Pointer parameters of an entity that holds others."""
    p = e.params or []
    t = e.etype
    try:
        if t == 102:
            return p[1:1 + int(p[0])]
        if t == 142:
            return p[1:4]
        if t == 144:
            return [p[0], p[3]] + p[4:4 + int(p[2] or 0)]
        if t == 143:
            return [p[1]] + p[3:3 + int(p[2] or 0)]
        if t == 141:
            out, i = [p[2]], 4
            for _ in range(int(p[3])):
                k = int(p[i + 2] or 0)
                out += [p[i]] + p[i + 3:i + 3 + k]
                i += 3 + k
            return out
        if t == 140:
            return [p[4]]
        if t in (118, 120):
            return p[0:2]
        if t == 122:
            return [p[0]]
        if t == 108:
            return [p[4]] if e.form == 1 else []
        if t == 186:
            return [p[0]] + p[3:3 + 2 * int(p[2] or 0):2]
        if t == 514:
            return p[1:1 + 2 * int(p[0]):2]
        if t == 510:
            return [p[0]] + p[3:3 + int(p[1] or 0)]
        if t == 508:
            out, i = [], 1
            for _ in range(int(p[0])):
                nk = int(p[i + 4] or 0)
                out += [p[i + 1]] + p[i + 6:i + 6 + 2 * nk:2]
                i += 5 + 2 * nk
            return out
        if t == 504:
            out = []
            for k in range(int(p[0])):
                out += [p[1 + 5 * k], p[2 + 5 * k], p[4 + 5 * k]]
            return out
        if t in (190, 192, 194, 196, 198):
            return [x for x in p[:5] if isinstance(x, int) and x > 0 and x % 2 == 1]
    except (IndexError, TypeError, ValueError):
        return []
    return []


def own_params(e):
    """How many parameters an entity has of its own (before the trailing
    associativity and property pointers), for the entities that are named."""
    p = e.params
    if e.etype == 186:
        return 3 + 2 * int(p[2] or 0)
    if e.etype == 144:
        return 4 + int(p[2] or 0)
    if e.etype == 126:
        k, m = int(p[0]), int(p[1])
        return 6 + (k + m + 2) + (k + 1) + 3 * (k + 1) + 5
    if e.etype == 514:
        return 1 + 2 * int(p[0])
    return None


def entity_name(ig, e):
    """The name of a name property (406 form 15) on the entity, else its label (not a bare number), else None."""
    try:
        n = own_params(e)
        if n is not None and len(e.params) > n + 1:
            x = e.params[n:]
            na = int(x[0] or 0)
            npr = int(x[1 + na] or 0)
            for pr in x[2 + na:2 + na + npr]:
                q = ig.get(pr)
                if q is not None and q.etype == 406 and q.form == 15 and q.params and isinstance(q.params[-1], str):
                    return q.params[-1]
    except (IndexError, TypeError, ValueError):
        pass
    return e.label if e.label and not e.label.isdigit() else None


def free_entities(ig):
    """Entities no other entity holds (not dependent), in file order."""
    held = set()
    for e in ig.ents.values():
        for c in _children(e):
            if isinstance(c, int) and c > 0:
                held.add(c)
    return [e for de, e in sorted(ig.ents.items())
            if de not in held and not e.subordinate and e.params is not None]


def read_iges(path, scale=1.0, join=True, curves=True, progress=None):
    """Import an IGES file. Returns ([(name, brep, info)], [(name, [span
    lists])], report). scale = Blender units per metre; the breps and
    curves come in Blender units."""
    from .kernel import load
    sm = load()
    if sm is None:
        raise RuntimeError("USD BRep kernel not available")
    ext = sm.blender_ext
    with open(path, "r", errors="replace") as fh:
        text = fh.read()
    t_start = time.time()
    ig = IgesFile(text)
    F = Faces(ig, ig.mm_per_unit())               # faces are built in millimetres
    stem = os.path.splitext(os.path.basename(path))[0]
    report = {"bodies": 0, "faces": 0, "failed": 0, "solids": 0, "curves": 0, "reasons": {}, "seconds": 0.0}

    def fail(exc):
        report["failed"] += 1
        why = str(exc).split("\n")[0][:80]
        report["reasons"][why] = report["reasons"].get(why, 0) + 1

    free = free_entities(ig)
    solids = [e for e in free if e.etype in (186, 514)]
    loose = [e for e in free if e.etype in FACE_TYPES or (e.etype == 108 and e.form == 1)]
    wires = [e for e in free if e.etype in CURVE_TYPES and e.use in ("00", "06")]

    def n_faces(e):
        try:
            sh = ig[e.params[0]] if e.etype == 186 else e
            return int(sh.params[0])
        except Exception:
            return 1
    total = len(loose) + sum(n_faces(e) for e in solids)
    done = [0]

    def tick(k=1):
        done[0] += k
        if progress:
            progress(done[0], max(total, 1))
    s_mm = 0.001 * scale                          # millimetres -> Blender units
    results = []

    def merge(fbs):
        brep = None
        for fb in fbs:
            brep = fb if brep is None else _append(sm, ext, brep, fb)
        return brep

    def finish(name, brep, nok, nfail, solid_hint):
        try:
            P = np.array(sm.brep_bounding_box(brep), float).reshape(-1, 3)
            size = float(np.linalg.norm(np.ptp(P, axis=0)))
        except Exception:
            size = 1.0
        if nok > 1:
            try:
                sm.stitch_advanced(brep, max(1e-6 * size, 1e-3), True, True, solid_hint, False)
            except Exception as exc:
                report["reasons"]["stitch: " + str(exc)[:60]] = 1
        try:
            closed = bool(sm.is_manifold_solid(brep))
        except Exception:
            closed = False
        if abs(s_mm - 1.0) > 1e-15:
            sm.scale(brep, (s_mm, s_mm, s_mm))
        results.append((name, brep, {"faces": nok, "failed": nfail, "solid": closed}))
        report["bodies"] += 1
        report["solids"] += int(closed)
        report["faces"] += nok

    # solids (186) and free shells (514)
    for k, e in enumerate(solids):
        el_cache = {}
        if e.etype == 186:
            p = e.params
            parts = F.shell514(p[0], int(p[1] if p[1] is not None else 1) == 0, el_cache)
            for v in range(int(p[2] or 0)):
                parts += F.shell514(p[3 + 2 * v], int(p[4 + 2 * v] if p[4 + 2 * v] is not None else 1) == 0,
                                    el_cache)
        else:
            parts = F.shell514(e.de, False, el_cache)
        tick(len(parts))
        ok = [x for x in parts if not isinstance(x, Exception)]
        for x in parts:
            if isinstance(x, Exception):
                fail(x)
        if not ok:
            continue
        name = entity_name(ig, e) or f"{stem}.{len(results) + 1:03d}"
        finish(name, merge(ok), len(ok), len(parts) - len(ok), e.etype == 186)

    # free-standing faces: each built, then joined where they share edge ends
    built = []
    for e in loose:
        tick()
        try:
            if e.etype == 144:
                fb = F.face144(e.de)
            elif e.etype == 143:
                fb = F.face143(e.de)
            elif e.etype == 108:
                fb = F.face108(e.de)
            else:
                fb = F.untrimmed(e.de)
        except Exception as exc:
            st = ig[e.params[0]].etype if e.etype == 144 and e.params else e.etype
            fail(ValueError(f"face on a type {st} surface: {exc}"))
            continue
        built.append((e, fb))
    if built:
        groups = [[i] for i in range(len(built))]
        if join:
            q = 1e-3                                           # mm: edge ends this close meet
            parent = list(range(len(built)))

            def find(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i
            owner = {}
            for i, (e, fb) in enumerate(built):
                for f in fb.faces():
                    for loop in f.boundary_loops():
                        for ed, _ in loop:
                            t0, t1 = ed.parameter_range()
                            ka = tuple(np.round(np.array(ed.point_at(t0), float) / q).astype(np.int64))
                            kb = tuple(np.round(np.array(ed.point_at(t1), float) / q).astype(np.int64))
                            kk = (min(ka, kb), max(ka, kb))
                            if kk in owner:
                                a, b = find(i), find(owner[kk])
                                if a != b:
                                    parent[a] = b
                            else:
                                owner[kk] = i
            gm = {}
            for i in range(len(built)):
                gm.setdefault(find(i), []).append(i)
            groups = list(gm.values())
        for g in groups:
            labs = {entity_name(ig, built[i][0]) for i in g}
            lab = labs.pop() if len(labs) == 1 else None
            name = lab or f"{stem}.{len(results) + 1:03d}"
            finish(name, merge([built[i][1] for i in g]), len(g), 0, False)

    # free-standing curves
    wire_out = []
    if curves:
        S = np.diag([s_mm, s_mm, s_mm, 1.0])
        by_name = {}
        for e in wires:
            try:
                nm = (entity_name(ig, e) if e.etype == 126 else None) or f"{stem} Curves"
                for piece in F.components(e.de):
                    by_name.setdefault(nm, []).append(_xform_spans(piece, S))
            except Exception as exc:
                why = "curve: " + str(exc)[:60]
                report["reasons"][why] = report["reasons"].get(why, 0) + 1
        wire_out = list(by_name.items())
        report["curves"] = sum(len(v) for v in by_name.values())
    report["seconds"] = time.time() - t_start
    report["warnings"] = dict(F.warnings)
    if not results and not wire_out:
        why = "; ".join(f"{k} ({v})" for k, v in report["reasons"].items())[:200]
        raise ValueError("nothing to import in this file" +
                         (f": {why}" if why else " (no surfaces, solids or curves read)"))
    return results, wire_out, report


# --------------------------------------------------------------------------
# Scene and operator
# --------------------------------------------------------------------------

import bpy  # noqa: E402
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty  # noqa: E402
from bpy_extras.io_utils import ImportHelper  # noqa: E402


def spline_cvs(spans):
    """(degree, homogeneous CV rows) of a span list joined into one
    Bezier-knot curve: every span raised to the highest degree, weights
    matched at the joins."""
    q = max(len(s) - 1 for s, _, _ in spans)
    sp = [curvejoin.elevate(np.asarray(s, float), q) for s, _, _ in spans]
    for k in range(1, len(sp)):
        a, b = sp[k - 1][-1, 3], sp[k][0, 3]
        if b != 0:
            sp[k] = sp[k] * (a / b)
    return q, np.array([sp[0][0]] + [r for s in sp for r in s[1:]])


def make_curve_object(coll, name, splines):
    """A curve object holding the span lists exactly: NURBS splines in
    Bezier + Endpoint knot mode (one Bezier span between knots)."""
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    for spans in splines:
        q, rows = spline_cvs(spans)
        sp = cu.splines.new('NURBS')
        sp.points.add(len(rows) - 1)
        for pt, r in zip(sp.points, rows):
            w = float(r[3])
            pt.co = (*(r[:3] / w), w)
        sp.order_u = q + 1
        sp.use_endpoint_u = True
        sp.use_bezier_u = len(rows) > q + 1
        sp.resolution_u = 24
    obj = bpy.data.objects.new(name, cu)
    coll.objects.link(obj)
    return obj


def import_into_scene(context, path, join=True, curves=True, extra_scale=1.0, origin='KEEP'):
    """origin KEEP: every object's origin at the world origin; CENTRE: at the
    centre of its body's bounding box (the body stays where it is)."""
    sc = (context.scene.unit_settings.scale_length or 1.0)
    wm = context.window_manager
    wm.progress_begin(0, 100)
    try:
        res, wires, rep = read_iges(path, extra_scale / sc, join, curves,
                                    progress=lambda d, t: wm.progress_update(int(100 * d / max(t, 1))))
    finally:
        wm.progress_end()
    stem = os.path.splitext(os.path.basename(path))[0]
    coll = bpy.data.collections.new(stem)
    (context.collection or context.scene.collection).children.link(coll)
    objs = []
    from . import meshdetail
    meshdetail.COARSE_START[0] = True           # (coarse at once, as fine as they are seen right after)
    try:
        _make_bodies(context, path, res, origin, coll, objs)
    finally:
        meshdetail.COARSE_START[0] = False
    for name, splines in wires:
        objs.append(make_curve_object(coll, name, splines))
    return objs, rep


def _make_bodies(context, path, res, origin, coll, objs):
    from mathutils import Matrix
    from . import store
    from .kernel import load
    from .step_import import _body_centre
    for name, brep, info in res:
        M = np.eye(4)
        if origin == 'CENTRE':
            c = _body_centre(brep)
            if np.abs(c).max() > 0.0:
                load().translate(brep, tuple(float(-x) for x in c))
                M[:3, 3] = c
        me = bpy.data.meshes.new(name)
        obj = bpy.data.objects.new(name, me)
        coll.objects.link(obj)
        obj.matrix_world = Matrix([list(r) for r in M])
        store.set_geometry_text(obj, store.brep_to_text(brep), context, keep_untrimmed=False)
        obj["nproto_iges_source"] = os.path.basename(path)
        objs.append(obj)


class NPROTO_OT_import_iges(bpy.types.Operator, ImportHelper):
    """Import surfaces, solids and curves from an IGES file as exact trimmed NURBS"""
    bl_idname = "nproto.import_iges"
    bl_label = "Import IGES"
    bl_options = {'REGISTER', 'UNDO', 'PRESET'}

    filename_ext = ".igs"
    filter_glob: StringProperty(default="*.igs;*.iges;*.IGS;*.IGES", options={'HIDDEN'})
    join: BoolProperty(name="Join Surfaces", default=True,
                       description="Sew trimmed surfaces that share edges into bodies (closed ones become solids); "
                                   "off: every surface its own object")
    curves: BoolProperty(name="Curves", default=True,
                         description="Also import free-standing curves, as one curve object")
    extra_scale: FloatProperty(name="Scale", default=1.0, min=1e-6, soft_max=1000.0,
                               description="Extra scale on top of the file's own units")
    origin: EnumProperty(
        name="Origin", default='KEEP',
        items=[('KEEP', "Keep", "Body origin at the world origin"),
               ('CENTRE', "Centered", "Move the body origin to the centre of each body")])

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        lay.use_property_decorate = False
        lay.prop(self, "join")
        lay.prop(self, "curves")
        lay.prop(self, "extra_scale")
        lay.prop(self, "origin")

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        try:
            objs, rep = import_into_scene(context, self.filepath, self.join, self.curves, self.extra_scale,
                                          self.origin)
        except Exception as exc:
            self.report({'ERROR'}, f"IGES import failed: {exc}")
            return {'CANCELLED'}
        for o in context.selected_objects:
            o.select_set(False)
        for o in objs:
            o.select_set(True)
        if objs:
            context.view_layer.objects.active = objs[-1]
        msg = (f"Imported {rep['bodies']} bodies, {rep['faces']} faces ({rep['solids']} closed solids)"
               + (f", {rep['curves']} curves" if rep["curves"] else "") + f" in {rep['seconds']:.1f}s")
        if rep["failed"]:
            top = sorted(rep["reasons"].items(), key=lambda kv: -kv[1])[:3]
            msg += f" -- {rep['failed']} faces could not be built: " + "; ".join(f"{k} ({v})" for k, v in top)
            self.report({'WARNING'}, msg)
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


def menu_import(self, context):
    self.layout.operator(NPROTO_OT_import_iges.bl_idname, text="IGES (.igs)")


classes = (NPROTO_OT_import_iges,)


def register():
    bpy.types.TOPBAR_MT_file_import.append(menu_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
