"""STEP (ISO 10303-21, AP214 "automotive design") export of NURBS objects.

Exact geometry: every face's surface is written as a B-spline surface (rational
when it has weights), every edge as a B-spline curve cut exactly to the edge's
range -- or, with analytic on (the default), as what it truly is when it is one
within 1e-7 of the body's size: a PLANE, CYLINDRICAL_, CONICAL_, SPHERICAL_
or TOROIDAL_SURFACE, a SURFACE_OF_REVOLUTION or _LINEAR_EXTRUSION, an OFFSET_SURFACE, a CIRCLE, ELLIPSE or LINE, as CAD programs write them (an exact cylinder is then
a true cylinder in the file, its holes and bosses recognised by the reader) -- with full B-rep topology (vertices, edge curves shared by their two
faces, oriented edges, outer / inner face bounds, face sense). Closed bodies
become MANIFOLD_SOLID_BREPs, open ones SHELL_BASED_SURFACE_MODELs. Each object
is one body, written in the chosen length unit.

Structure: one object alone is a plain part (one PRODUCT), its geometry where
it is in the world. Several are an assembly under a root PRODUCT named after
the file: every object a part named after it, its geometry in its own frame
(its origin and axes; scale, shear and mirror stay in the geometry since
placements are rigid), placed by one NEXT_ASSEMBLY_USAGE_OCCURRENCE with a
CONTEXT_DEPENDENT_SHAPE_REPRESENTATION carrying the rigid transform. Objects
with the same B-rep (or curve data), scale and colour are ONE part placed
several times. Sub-assemblies come from the collection tree, the parent tree
or none (Structure). An empty instancing a collection places that collection's
sub-assembly (written once, its own child collections and instances nested
in it, the collection's instance offset taken off) wherever it instances it. Each part is reached by exactly one path from the root:
a second, flat SHAPE_REPRESENTATION_RELATIONSHIP to the same part would make
assembly readers (FreeCAD, SolidWorks, our importer) load it twice.

Up axis Y turns the model -90 degrees about X (on the root's placements, or on
a plain part's geometry), for programs that show Y up.

Colours: STYLED_ITEMs (surface styles for bodies and faces, curve styles for
wires) in a MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION beside
the part's shape, in sRGB as CAD programs store them: from the materials
(per B-rep face where faces carry their own), else the object colour.

Curve objects (sketches, guide curves) go out as wireframe: each spline one
exact B-spline curve (rational where it has weights; Bezier, poly and every
NURBS knot mode alike), or with analytic on a TRIMMED_CURVE of a LINE, CIRCLE
or ELLIPSE when the whole spline is one, gathered per object in a
GEOMETRIC_CURVE_SET of a GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION.
"""

import datetime
import os

import numpy as np

from . import geom, store

UNITS = {"MM": ("MILLI", 1000.0), "CM": ("CENTI", 100.0), "M": (None, 1.0)}


def _vpt(v):
    q = v.point()
    return (q.x, q.y, q.z) if hasattr(q, "x") else tuple(q)


def _f(x):
    """STEP real: always with a decimal point."""
    s = f"{float(x):.15G}"
    if "E" in s:
        m, e = s.split("E")
        if "." not in m:
            m += "."
        return f"{m}E{e}"
    if "." not in s:
        s += "."
    return s


def _str(s):
    return "'" + str(s).replace("'", "''").replace("\\", "\\\\") + "'"


def _knots(U):
    """Distinct knots + multiplicities."""
    ks, ms = [], []
    for k in U:
        if ks and abs(k - ks[-1]) <= 1e-12 * (1 + abs(k)):
            ms[-1] += 1
        else:
            ks.append(float(k))
            ms.append(1)
    return ks, ms


# --------------------------------------------------------------------------
# Analytic recognition: is this B-spline a line, circle, plane, cylinder, cone,
# sphere or torus?
# Measured on samples, within tol (absolute, export units); None if not.
# --------------------------------------------------------------------------

def fit_line(S, tol):
    """(start, unit direction) of points on a straight line, else None."""
    S = np.asarray(S, float)
    d = S[-1] - S[0]
    L = float(np.linalg.norm(d))
    if L <= tol:
        return None
    d /= L
    r = S - S[0]
    off = r - np.outer(r @ d, d)
    if float(np.linalg.norm(off, axis=1).max()) > tol:
        return None
    return S[0], d


def fit_plane(S, tol):
    """(centroid, unit normal) of points on a plane, else None."""
    S = np.asarray(S, float).reshape(-1, 3)
    c = S.mean(axis=0)
    _, sv, Vt = np.linalg.svd(S - c, full_matrices=False)
    if sv[1] <= tol:                      # all on a line (or a point): no plane
        return None
    n = Vt[2]
    if float(np.abs((S - c) @ n).max()) > tol:
        return None
    return c, n


def _circle_2d(Q):
    """Kasa fit of 2D points: (centre, radius)."""
    m = Q.mean(axis=0)
    q = Q - m
    A = np.column_stack([2 * q, np.ones(len(q))])
    sol, *_ = np.linalg.lstsq(A, (q * q).sum(axis=1), rcond=None)
    c = sol[:2]
    return c + m, float(np.sqrt(max(sol[2] + c @ c, 0.0)))


def fit_circle(S, tol, size):
    """(centre, unit normal, radius) of points on a circle or arc, the normal
    so that the points run counter-clockwise round it; else None. Straight
    runs are not circles (check fit_line first)."""
    S = np.asarray(S, float)
    pl = fit_plane(S, tol)
    if pl is None:
        return None
    c, n = pl
    x = S[0] - c
    x -= (x @ n) * n
    if np.linalg.norm(x) < 1e-12:
        x = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    Q = np.column_stack([(S - c) @ x, (S - c) @ y])
    c2, r = _circle_2d(Q)
    if not (tol < r < 1e3 * size):
        return None
    if float(np.abs(np.linalg.norm(Q - c2, axis=1) - r).max()) > tol:
        return None
    C = c + c2[0] * x + c2[1] * y
    turn = sum(np.cross(S[i] - C, S[i + 1] - C) for i in range(len(S) - 1))
    if float(turn @ n) < 0:
        n = -n
    return C, n, r


def fit_ellipse(S, tol, size):
    """(centre, unit normal, major axis direction, major radius, minor radius)
    of points on an ellipse or elliptic arc, the normal so that the points run
    counter-clockwise round it; else None. Lines and circles are not ellipses
    (check fit_line and fit_circle first)."""
    S = np.asarray(S, float)
    if len(S) < 6:
        return None
    pl = fit_plane(S, tol)
    if pl is None:
        return None
    c, n = pl
    x = S[0] - c
    x -= (x @ n) * n
    if np.linalg.norm(x) < 1e-12:
        x = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    Q = np.column_stack([(S - c) @ x, (S - c) @ y])
    s = float(np.abs(Q).max())
    if s <= tol:
        return None
    q = Q / s
    # the conic A x² + B xy + C y² + D x + E y + F = 0 through the points
    Dm = np.column_stack([q[:, 0] ** 2, q[:, 0] * q[:, 1], q[:, 1] ** 2, q[:, 0], q[:, 1], np.ones(len(q))])
    A, B, C, D, E, F = np.linalg.svd(Dm)[2][-1]
    if B * B - 4 * A * C >= 0:            # a parabola or hyperbola
        return None
    c2 = np.linalg.solve([[2 * A, B], [B, 2 * C]], [-D, -E])
    Fc = F + 0.5 * (D * c2[0] + E * c2[1])
    lam, vec = np.linalg.eigh([[A, B / 2], [B / 2, C]])
    ax2 = -Fc / lam
    if not (ax2 > 0).all():
        return None
    k = int(np.argmax(ax2))               # the major axis first
    r = np.sqrt(ax2[[k, 1 - k]]) * s
    if not (tol < r[1] and r[0] < 1e3 * size):
        return None
    u = vec[:, k]
    C2 = c2 * s
    # every point on it: the point at its own eccentric angle is no nearer than the foot
    d = Q - C2
    e1, e2 = d @ u, d @ np.array([-u[1], u[0]])
    t = np.arctan2(e2 / r[1], e1 / r[0])
    off = np.hypot(e1 - r[0] * np.cos(t), e2 - r[1] * np.sin(t))
    if float(off.max()) > tol:
        return None
    Cw = c + C2[0] * x + C2[1] * y
    U = u[0] * x + u[1] * y
    turn = sum(np.cross(S[i] - Cw, S[i + 1] - Cw) for i in range(len(S) - 1))
    if float(turn @ n) < 0:
        n = -n
    return Cw, n, U, float(r[0]), float(r[1])


def fit_cylinder(G, tol, size):
    """(point on the axis, unit axis, radius) of a grid of surface points
    G (mu, mv, 3) that lie on a circular cylinder (its rulings along u or v),
    else None. Planes are not cylinders (check fit_plane first)."""
    G = np.asarray(G, float)
    for rows in (G, G.transpose(1, 0, 2)):          # rulings along v, then along u
        a = None
        ok = True
        for R in rows:
            ln = fit_line(R, tol)
            if ln is None:
                ok = False
                break
            d = ln[1]
            if a is None:
                a = d
            elif np.linalg.norm(np.cross(a, d)) * float(np.ptp(R @ d)) > tol:
                ok = False
                break
        if not ok or a is None:
            continue
        P = G.reshape(-1, 3)
        x = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(a, x)
        Q = np.column_stack([P @ x, P @ y])
        c2, r = _circle_2d(Q)
        if not (tol < r < 1e3 * size):
            continue
        if float(np.abs(np.linalg.norm(Q - c2, axis=1) - r).max()) > tol:
            continue
        return c2[0] * x + c2[1] * y + float(P[0] @ a) * a, a, r
    return None


def fit_cone(G, tol, size):
    """(apex, unit axis pointing from the apex into the face, semi-angle) of a
    grid of surface points G (mu, mv, 3) on one nappe of a circular cone, its
    rulings along u or v, else None. Planes and cylinders are not cones (check
    fit_plane and fit_cylinder first)."""
    G = np.asarray(G, float)
    P = G.reshape(-1, 3)
    for rows in (G, G.transpose(1, 0, 2)):          # rulings along v, then along u
        lines = [fit_line(R, tol) for R in rows]
        if any(ln is None for ln in lines):
            continue
        D = np.array([d for _, d in lines])          # all in parameter order, so all one way
        if float(np.linalg.norm(np.cross(D, D[0]), axis=1).max()) < 1e-9:
            continue                                  # parallel rulings: a cylinder
        # the apex: nearest to all the rulings
        M = np.zeros((3, 3))
        b = np.zeros(3)
        for (o, d) in lines:
            Q = np.eye(3) - np.outer(d, d)
            M += Q
            b += Q @ o
        if np.linalg.svd(M, compute_uv=False)[-1] < 1e-9 * len(lines):
            continue
        apex = np.linalg.solve(M, b)
        if float(np.linalg.norm(apex - P.mean(axis=0))) > 1e3 * size:
            continue
        # the axis: the ruling directions' tips lie on a circle round it
        c = D.mean(axis=0)
        _, sv, Vt = np.linalg.svd(D - c, full_matrices=False)
        if sv[1] < 1e-9:                              # too few distinct rulings to tell
            continue
        a = Vt[2]
        r = P - apex
        if float((r @ a).mean()) < 0:
            a = -a
        h = r @ a
        rho = np.linalg.norm(r - np.outer(h, a), axis=1)
        if float(h.min()) < -tol:                     # both nappes
            continue
        far = rho + h > 1e-3 * (float(np.ptp(h)) + float(rho.max()))
        al = float(np.arctan2(rho[far], h[far]).mean())
        if not (1e-6 < al < 0.5 * np.pi - 1e-6):
            continue
        if float(np.abs(rho * np.cos(al) - h * np.sin(al)).max()) > tol:
            continue
        return apex, a, al
    return None


def revolution_axis(G, tol, size):
    """(point, unit axis) of a grid of surface points G (mu, mv, 3) whose rows
    along u or v are circles round one axis (the parallels of a surface of
    revolution), else None. Rows shrunk to a point (a pole) are skipped."""
    rv = fit_revolution(G, tol, size)
    return None if rv is None else rv[:2]


def fit_revolution(G, tol, size):
    """(point, unit axis, k) of a surface of revolution: its parallels run along
    grid axis k (0: u, 1: v), counter-clockwise round the axis; else None."""
    G = np.asarray(G, float)
    for k, rows in ((0, G.transpose(1, 0, 2)), (1, G)):   # parallels along u, then along v
        circles = []
        ok = True
        for R in rows:
            if float(np.linalg.norm(R - R[0], axis=1).max()) <= tol:
                continue                              # a pole
            ci = fit_circle(R, tol, size)
            if ci is None:
                ok = False
                break
            circles.append(ci)
        if not ok or len(circles) < 2:
            continue
        C0, a, _ = circles[0]
        for C, n, r in circles[1:]:
            d = C - C0
            if (np.linalg.norm(np.cross(n, a)) * r > tol or
                    np.linalg.norm(d - (d @ a) * a) > tol):
                ok = False
                break
        if ok:
            return C0, a, k
    return None


def fit_sphere(G, tol, size):
    """(centre, radius) of surface points on a sphere, else None. Planes are
    not spheres (check fit_plane first)."""
    P = np.asarray(G, float).reshape(-1, 3)
    m = P.mean(axis=0)
    q = P - m
    A = np.column_stack([2 * q, np.ones(len(q))])
    sol, *_ = np.linalg.lstsq(A, (q * q).sum(axis=1), rcond=None)
    c = sol[:3]
    r = float(np.sqrt(max(sol[3] + c @ c, 0.0)))
    if not (tol < r < 1e3 * size):
        return None
    if float(np.abs(np.linalg.norm(q - c, axis=1) - r).max()) > tol:
        return None
    return c + m, r


def fit_torus(G, tol, size):
    """(centre, unit axis, major radius, minor radius) of a grid of surface
    points G (mu, mv, 3) on a ring torus (major radius larger than the
    minor), its parallels along u or v, else None. Planes, cylinders, cones
    and spheres are surfaces of revolution too: check them first."""
    ax = revolution_axis(G, tol, size)
    if ax is None:
        return None
    p, a = ax
    r = np.asarray(G, float).reshape(-1, 3) - p
    z = r @ a
    rho = np.linalg.norm(r - np.outer(z, a), axis=1)
    (R, z0), rm = _circle_2d(np.column_stack([rho, z]))
    if not (tol < rm < 1e3 * size and R > rm + tol):
        return None
    if float(np.abs(np.hypot(rho - R, z - z0) - rm).max()) > tol:
        return None
    return p + z0 * a, a, float(R), rm


def fit_extrusion(G, tol, size):
    """(axis, unit direction) of a surface of linear extrusion: every row of the
    samples along `axis` (1: along v, 0: along u) the same straight run, only
    moved along the profile; else None. Planes and cylinders are extrusions
    too (check them first)."""
    G = np.asarray(G, float)
    for ax in (1, 0):
        H = G if ax == 1 else G.transpose(1, 0, 2)
        T = H - H[:, :1]                       # each row's run from its start
        if float(np.abs(T - T[:1]).max()) > tol:
            continue
        ln = fit_line(H[0], tol)               # row 0 straight, so every row is
        if ln is None:
            continue
        P = H[:, 0]
        if float(np.linalg.norm(P - P[0], axis=1).max()) <= tol:
            continue                           # no profile: a single line
        return ax, ln[1]
    return None


def _iso_start(d, ax):
    """(degree, points, knots, weights) of the surface's boundary iso-curve at
    the start of the extrusion direction (ax 1: v, 0: u), read off the CV net;
    None when that direction's knots are not clamped there."""
    du, dv, nu, nv = d["degree_u"], d["degree_v"], d["count_u"], d["count_v"]
    Uu, Uv = list(d["knots_u"]), list(d["knots_v"])
    if len(Uu) != nu + du + 1 or len(Uv) != nv + dv + 1:
        return None
    dg, U = (dv, Uv) if ax == 1 else (du, Uu)
    if max(U[:dg + 1]) - min(U[:dg + 1]) > 1e-12 * (1 + abs(U[0])):
        return None
    W = list(d["weights"]) if d.get("weights") else None
    idx = [i * nv for i in range(nu)] if ax == 1 else list(range(nv))
    if ax == 1:
        return du, [d["points"][k] for k in idx], Uu, ([W[k] for k in idx] if W else None)
    return dv, [d["points"][k] for k in idx], Uv, ([W[k] for k in idx] if W else None)


def _offset_basis(obj, surf, tol, depth=0):
    """(basis Surf, distance) of a surface with no CV net that is obj's Offset
    of one B-spline surface (through its history, offsets of offsets too):
    every sample of it the basis' point plus distance x its unit normal, at the
    same (u, v), within tol (obj's local units); else None."""
    from . import features
    from .surfeval import Surf
    try:
        h = features.history(obj)
    except Exception:
        return None
    if not h or h.get("op") != "offset" or not h.get("inputs") or depth > 8:
        return None
    src = h["inputs"][0][0]
    try:
        bs = store.get_brep(src)
        if bs.face_count() != 1:
            return None
        sb = list(bs.faces())[0].surface()
    except Exception:
        return None
    try:
        Eb = Surf(sb)
    except Exception:
        up = _offset_basis(src, sb, tol, depth + 1)
        if up is None:
            return None
        Eb = up[0]
    if (np.abs(np.subtract(surf.u_domain(), Eb.u_domain)).max() > 1e-12
            or np.abs(np.subtract(surf.v_domain(), Eb.v_domain)).max() > 1e-12):
        return None
    us, vs = np.linspace(*Eb.u_domain, 9), np.linspace(*Eb.v_domain, 9)
    D = Eb.grid(us, vs, 1)
    P, N = D[0, 0], np.cross(D[1, 0], D[0, 1])
    ln = np.linalg.norm(N, axis=-1)
    ok = ln > 1e-9 * max(float(ln.max()), 1e-300)
    N = N / np.maximum(ln, 1e-300)[..., None]
    Q = np.array([[surf.evaluate(u, v) for v in vs] for u in us], float)
    dd = ((Q - P) * N).sum(-1)[ok]
    if not len(dd):
        return None
    if not ok.all():
        # readers refuse an offset with no normal at a pole (FreeCAD: an invalid face)
        raise ValueError(f"{obj.name}: an offset of a surface with a pole (no normal there) has no STEP form")
    dist = float(np.median(dd))
    if float(np.linalg.norm(Q - P - dist * N, axis=-1)[ok].max()) > tol:
        return None
    return Eb, dist


def _interp_cubic(Q):
    """(3, CVs, knots) of the cubic B-spline through the points Q (chord-length
    parameters, averaged knots)."""
    Q = np.asarray(Q, float)
    n = len(Q)
    ch = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = ch / ch[-1]
    U = np.r_[[0.0] * 4, [t[j:j + 3].mean() for j in range(1, n - 3)], [1.0] * 4]
    N = np.zeros((n, n))
    for i, ti in enumerate(t):
        k = min(max(int(np.searchsorted(U, ti, side="right")) - 1, 3), n - 1)
        N[i, k - 3:k + 1] = _basis(U, k, ti)
    return 3, np.linalg.solve(N, Q), list(U)


def _eval_cubic(P, U, t):
    """Point of the cubic B-spline (P, U) at t."""
    n = len(P)
    k = min(max(int(np.searchsorted(U, t, side="right")) - 1, 3), n - 1)
    return _basis(U, k, t) @ np.asarray(P, float)[k - 3:k + 1]


def _basis(U, k, t, p=3):
    """The p + 1 B-spline basis functions not zero at t in knot span k."""
    N = np.zeros(p + 1)
    N[0] = 1.0
    left, right = np.zeros(p + 1), np.zeros(p + 1)
    for j in range(1, p + 1):
        left[j], right[j] = t - U[k + 1 - j], U[k + j] - t
        saved = 0.0
        for r in range(j):
            tmp = N[r] / (right[r + 1] + left[j - r])
            N[r] = saved + right[r + 1] * tmp
            saved = left[j - r] * tmp
        N[j] = saved
    return N


def _regular(su, sv, rel):
    """Do su, sv span a tangent plane (not a pole: one of them ~0, or parallel)?"""
    m = max(float(np.linalg.norm(su)), float(np.linalg.norm(sv)))
    return m > 0 and float(np.linalg.norm(np.cross(su, sv))) > rel * m * m


def _off_degenerate(surf, uv, rel=1e-6):
    """uv, or (where su x sv vanishes there, e.g. a sphere's pole) a point
    stepped from it towards the middle of the surface's domain, where the
    normal is defined; its direction is the pole's by continuity."""
    u, v = float(uv[0]), float(uv[1])
    _, su, sv = surf.derivatives(u, v)
    su, sv = np.asarray(su, float), np.asarray(sv, float)
    if _regular(su, sv, rel):
        return u, v
    try:
        (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
    except Exception:
        from .surfeval import Surf
        E = Surf(surf)
        (u0, u1), (v0, v1) = E.u_domain, E.v_domain
    for s in (1e-4, 1e-3, 1e-2):
        uu, vv = u + s * (0.5 * (u0 + u1) - u), v + s * (0.5 * (v0 + v1) - v)
        _, a, b = surf.derivatives(uu, vv)
        a, b = np.asarray(a, float), np.asarray(b, float)
        if _regular(a, b, rel):
            return uu, vv
    return u, v


def _perp(n, hint=None):
    """A unit vector square to n (hint's part square to n, when it has one)."""
    if hint is not None:
        h = np.asarray(hint, float) - (np.asarray(hint, float) @ n) * n
        if np.linalg.norm(h) > 1e-9:
            return h / np.linalg.norm(h)
    h = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
    return h / np.linalg.norm(h)


class _Writer:
    def __init__(self):
        self.lines = []
        self.n = 0

    def add(self, text):
        self.n += 1
        self.lines.append(f"#{self.n}={text};")
        return f"#{self.n}"


class StepExporter:
    REL_TOL = 1e-7          # analytic when within this much of the body's size

    def __init__(self, scale=1.0, unit="MM", analytic=True):
        self.w = _Writer()
        self.unit_prefix, unit_factor = UNITS[unit]
        self.scale = scale * unit_factor
        self.analytic = analytic
        self.curves = True                  # curve objects inside instanced collections too
        self.stats = {"bodies": 0, "faces": 0, "edges": 0, "solids": 0, "sheets": 0, "wires": 0, "curves": 0,
                      "parts": 0, "instances": 0, "assemblies": 0, "coloured": 0, "collection_instances": 0,
                      "analytic": {"CYLINDRICAL_SURFACE": 0, "CONICAL_SURFACE": 0, "SPHERICAL_SURFACE": 0,
                                   "TOROIDAL_SURFACE": 0, "SURFACE_OF_REVOLUTION": 0,
                                   "SURFACE_OF_LINEAR_EXTRUSION": 0, "OFFSET_SURFACE": 0, "PLANE": 0, "CIRCLE": 0, "ELLIPSE": 0, "LINE": 0}}
        self._dir_cache = {}

    # -- small geometry ----------------------------------------------------
    def point(self, p):
        return self.w.add(f"CARTESIAN_POINT('',({','.join(_f(c) for c in p)}))")

    def direction(self, d):
        key = tuple(round(float(c), 12) for c in d)
        if key not in self._dir_cache:
            self._dir_cache[key] = self.w.add(f"DIRECTION('',({','.join(_f(c) for c in d)}))")
        return self._dir_cache[key]

    def _pts(self, P):
        return "(" + ",".join(self.point(p) for p in P) + ")"

    def placement(self, o, z, x):
        return self.w.add(f"AXIS2_PLACEMENT_3D('',{self.point(o)},{self.direction(z)},{self.direction(x)})")

    # -- analytic ----------------------------------------------------------
    def analytic_curve(self, S, tol, size):
        """LINE, CIRCLE or ELLIPSE through the edge's samples S (in its direction), else None."""
        ln = fit_line(S, tol)
        if ln is not None:
            o, d = ln
            vec = self.w.add(f"VECTOR('',{self.direction(d)},1.)")
            self.stats["analytic"]["LINE"] += 1
            return self.w.add(f"LINE('',{self.point(o)},{vec})")
        ci = fit_circle(S, tol, size)
        if ci is not None:
            C, n, r = ci
            self.stats["analytic"]["CIRCLE"] += 1
            return self.w.add(f"CIRCLE('',{self.placement(C, n, _perp(n, S[0] - C))},{_f(r)})")
        el = fit_ellipse(S, tol, size)
        if el is not None:
            C, n, U, ra, rb = el
            self.stats["analytic"]["ELLIPSE"] += 1
            return self.w.add(f"ELLIPSE('',{self.placement(C, n, _perp(n, U))},{_f(ra)},{_f(rb)})")
        return None

    def analytic_surface(self, G, tol, size, cvs=None, X=None):
        """(entity, normal at a point: P -> unit normal, entity type) of a PLANE,
        CYLINDRICAL_, CONICAL_, SPHERICAL_ or TOROIDAL_SURFACE or a
        SURFACE_OF_REVOLUTION or _LINEAR_EXTRUSION through the surface samples G, else None.
        cvs (the surface's CV net) and X (its point transform) give an
        revolution's meridian, and an extrusion's profile when it is no circle
        or ellipse."""
        pl = fit_plane(G, tol)
        if pl is not None:
            c, n = pl
            self.stats["analytic"]["PLANE"] += 1
            G2 = np.asarray(G, float)
            ent = self.w.add(f"PLANE('',{self.placement(c, n, _perp(n, G2[-1, 0] - G2[0, 0]))})")
            return ent, (lambda P: n), "PLANE"
        cy = fit_cylinder(G, tol, size)
        if cy is not None:
            o, a, r = cy
            self.stats["analytic"]["CYLINDRICAL_SURFACE"] += 1
            ent = self.w.add(f"CYLINDRICAL_SURFACE('',{self.placement(o, a, _perp(a, G[0][0] - o))},{_f(r)})")

            def normal(P):
                d = np.asarray(P, float) - o
                d -= (d @ a) * a
                return d / (np.linalg.norm(d) or 1.0)
            return ent, normal, "CYLINDRICAL_SURFACE"
        co = fit_cone(G, tol, size)
        if co is not None:
            apex, a, al = co
            G2 = np.asarray(G, float).reshape(-1, 3)
            hm = float(((G2 - apex) @ a).mean())           # placed at the face's mean height
            o = apex + hm * a
            self.stats["analytic"]["CONICAL_SURFACE"] += 1
            ent = self.w.add(f"CONICAL_SURFACE('',{self.placement(o, a, _perp(a, G2[0] - o))},"
                             f"{_f(hm * np.tan(al))},{_f(al)})")

            def normal(P):           # STEP's: away from the axis, tilted back towards the apex
                d = np.asarray(P, float) - apex
                e = d - (d @ a) * a
                e /= (np.linalg.norm(e) or 1.0)
                return e * np.cos(al) - a * np.sin(al)
            return ent, normal, "CONICAL_SURFACE"
        G2 = np.asarray(G, float).reshape(-1, 3)
        sp = fit_sphere(G, tol, size)
        if sp is not None:
            c, r = sp
            ax = revolution_axis(G, tol, size)            # its poles on the surface's own axis, when it has one
            z = ax[1] if ax is not None else np.array([0.0, 0.0, 1.0])
            self.stats["analytic"]["SPHERICAL_SURFACE"] += 1
            ent = self.w.add(f"SPHERICAL_SURFACE('',{self.placement(c, z, _perp(z, G2[0] - c))},{_f(r)})")
            return ent, (lambda P: (np.asarray(P, float) - c) / r), "SPHERICAL_SURFACE"
        to = fit_torus(G, tol, size)
        if to is not None:
            c, a, R, rm = to
            self.stats["analytic"]["TOROIDAL_SURFACE"] += 1
            ent = self.w.add(f"TOROIDAL_SURFACE('',{self.placement(c, a, _perp(a, G2[0] - c))},{_f(R)},{_f(rm)})")

            def normal(P):           # STEP's: away from the tube's centre circle
                d = np.asarray(P, float) - c
                e = d - (d @ a) * a
                e = c + R * e / (np.linalg.norm(e) or 1.0)
                n = np.asarray(P, float) - e
                return n / (np.linalg.norm(n) or 1.0)
            return ent, normal, "TOROIDAL_SURFACE"
        rv = fit_revolution(G, tol, size)
        if rv is not None:
            C0, a, k = rv
            H = np.asarray(G, float) if k == 0 else np.asarray(G, float).transpose(1, 0, 2)
            # the meridian: the surface's own boundary across the parallels, exact and bounded (a CIRCLE
            # or ELLIPSE would run round both sides of the axis and sweep the surface twice)
            cur = None
            iso = _iso_start(cvs, k) if cvs is not None else None
            if iso is not None:
                dg, P, U, W = iso
                cur = self.bspline_curve(dg, [X(p) for p in P], U, W)
            if cur is not None:
                self.stats["analytic"]["SURFACE_OF_REVOLUTION"] += 1
                ax1 = self.w.add(f"AXIS1_PLACEMENT('',{self.point(C0)},{self.direction(a)})")
                ent = self.w.add(f"SURFACE_OF_REVOLUTION('',{cur},{ax1})")
                # STEP's normal: d/d(angle) x d/d(meridian), the angle turning right-handed round the axis
                # (the parallels' own way round); sampled on the grid, poles left out
                Nn = np.cross(np.gradient(H, axis=0), np.gradient(H, axis=1)).reshape(-1, 3)
                ln = np.linalg.norm(Nn, axis=1)
                keep = ln > 1e-9 * max(float(ln.max()), 1e-300)
                flat, Nn = H.reshape(-1, 3)[keep], Nn[keep] / ln[keep, None]

                def normal(P):
                    return Nn[int(np.argmin(np.linalg.norm(flat - np.asarray(P, float), axis=1)))]
                return ent, normal, "SURFACE_OF_REVOLUTION"
        ex = fit_extrusion(G, tol, size)
        if ex is not None:
            ax, dvec = ex
            H = np.asarray(G, float) if ax == 1 else np.asarray(G, float).transpose(1, 0, 2)
            prof = H[:, 0]
            cur = None
            if fit_circle(prof, tol, size) is not None or fit_ellipse(prof, tol, size) is not None:
                cur = self.analytic_curve(prof, tol, size)        # a true circle or ellipse, run along prof
            if cur is None and cvs is not None:
                iso = _iso_start(cvs, ax)
                if iso is not None:
                    dg, P, U, W = iso
                    cur = self.bspline_curve(dg, [X(p) for p in P], U, W)
            if cur is None:
                return None
            self.stats["analytic"]["SURFACE_OF_LINEAR_EXTRUSION"] += 1
            vec = self.w.add(f"VECTOR('',{self.direction(dvec)},1.)")
            ent = self.w.add(f"SURFACE_OF_LINEAR_EXTRUSION('',{cur},{vec})")
            # STEP's normal: the profile's tangent (as it runs) x the extrusion direction
            tng = np.gradient(prof, axis=0)
            flat = H.reshape(-1, 3)

            def normal(P):
                k = int(np.argmin(np.linalg.norm(flat - np.asarray(P, float), axis=1))) // H.shape[1]
                n = np.cross(tng[k], dvec)
                return n / (np.linalg.norm(n) or 1.0)
            return ent, normal, "SURFACE_OF_LINEAR_EXTRUSION"
        return None

    def offset_surface(self, off, A, t, X, tol, size):
        """(entity, normal, type) of a face on the kernel's exact offset surface
        off = (basis Surf, distance in the body's own units): what it truly is
        when analytic (an offset plane is a plane), else an OFFSET_SURFACE of
        its basis (analytic, or the basis' B-spline)."""
        Eb, dist = off
        s = float(np.linalg.norm(A, 2))
        if np.abs(A.T @ A - s * s * np.eye(3)).max() > 1e-6 * s * s:
            raise ValueError("an offset surface under a non-uniform scale is no offset surface")
        nu, nv = (min(4 * (n - 1) + 1, 61) for n in (Eb.nu, Eb.nv))
        us, vs = np.linspace(*Eb.u_domain, max(nu, 9)), np.linspace(*Eb.v_domain, max(nv, 9))
        D = Eb.grid(us, vs, 1)
        Pb, Su, Sv = D[0, 0], D[1, 0], D[0, 1]
        Nl = np.cross(Su, Sv)
        Nl /= np.maximum(np.linalg.norm(Nl, axis=-1), 1e-300)[..., None]
        Gb = Pb @ A.T + t                                   # the basis, and the offset, in the file
        G = (Pb + dist * Nl) @ A.T + t
        if self.analytic:
            an = self.analytic_surface(G, tol, size)
            if an is not None:
                return an
        from .kernel import load
        db = load().blender_ext.surface_cvs(Eb.surf)
        anb = self.analytic_surface(Gb, tol, size, db, X) if self.analytic else None
        M = Nl @ A.T                                         # the basis normal, carried into the file
        M /= np.maximum(np.linalg.norm(M, axis=-1), 1e-300)[..., None]
        if anb is not None:
            base, bnormal, _ = anb
        else:
            P = [X(p) for p in db["points"]]
            W = list(db["weights"]) if db.get("weights") else None
            base = self.bspline_surface(db["degree_u"], db["degree_v"], P, db["count_u"], db["count_v"],
                                        list(db["knots_u"]), list(db["knots_v"]), W)
            sg = 1.0 if np.linalg.det(A) > 0 else -1.0       # a B-spline's normal: su x sv as written
            Fl, Ml = Gb.reshape(-1, 3), M.reshape(-1, 3)

            def bnormal(P):
                return sg * Ml[int(np.argmin(np.linalg.norm(Fl - np.asarray(P, float), axis=1)))]
        # STEP offsets along the basis' own normal: the distance's sign from it
        k = (M.shape[0] // 2) * M.shape[1] + M.shape[1] // 2
        sgn = 1.0 if float(bnormal(Gb.reshape(-1, 3)[k]) @ M.reshape(-1, 3)[k]) >= 0 else -1.0
        self.stats["analytic"]["OFFSET_SURFACE"] += 1
        ent = self.w.add(f"OFFSET_SURFACE('',{base},{_f(sgn * dist * s)},.F.)")
        Gf, Gbf = G.reshape(-1, 3), Gb.reshape(-1, 3)

        def normal(P):                                       # the basis' normal at the point beneath
            return bnormal(Gbf[int(np.argmin(np.linalg.norm(Gf - np.asarray(P, float), axis=1)))])
        return ent, normal, "OFFSET_SURFACE"

    # -- curves / surfaces -------------------------------------------------
    def bspline_curve(self, deg, P, U, W=None):
        ks, ms = _knots(U)
        pts = self._pts(P)
        mult = "(" + ",".join(str(m) for m in ms) + ")"
        kn = "(" + ",".join(_f(k) for k in ks) + ")"
        if W is None or max(abs(w - 1.0) for w in W) < 1e-12:
            return self.w.add(f"B_SPLINE_CURVE_WITH_KNOTS('',{deg},{pts},.UNSPECIFIED.,.F.,.F.,{mult},{kn},.UNSPECIFIED.)")
        ws = "(" + ",".join(_f(w) for w in W) + ")"
        return self.w.add(f"(BOUNDED_CURVE() B_SPLINE_CURVE({deg},{pts},.UNSPECIFIED.,.F.,.F.) "
                          f"B_SPLINE_CURVE_WITH_KNOTS({mult},{kn},.UNSPECIFIED.) CURVE() "
                          f"GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE({ws}) REPRESENTATION_ITEM(''))")

    def bspline_surface(self, du, dv, P, nu, nv, Uu, Uv, W=None):
        rows = []
        for i in range(nu):
            rows.append("(" + ",".join(self.point(P[i * nv + j]) for j in range(nv)) + ")")
        grid = "(" + ",".join(rows) + ")"
        ku, mu = _knots(Uu)
        kv, mv = _knots(Uv)
        mults = f"({','.join(map(str, mu))}),({','.join(map(str, mv))})"
        knots = f"({','.join(_f(k) for k in ku)}),({','.join(_f(k) for k in kv)})"
        if W is None or max(abs(w - 1.0) for w in W) < 1e-12:
            return self.w.add(f"B_SPLINE_SURFACE_WITH_KNOTS('',{du},{dv},{grid},.UNSPECIFIED.,.F.,.F.,.F.,"
                              f"{mults},{knots},.UNSPECIFIED.)")
        wrows = []
        for i in range(nu):
            wrows.append("(" + ",".join(_f(W[i * nv + j]) for j in range(nv)) + ")")
        ws = "(" + ",".join(wrows) + ")"
        return self.w.add(f"(BOUNDED_SURFACE() B_SPLINE_SURFACE({du},{dv},{grid},.UNSPECIFIED.,.F.,.F.,.F.) "
                          f"B_SPLINE_SURFACE_WITH_KNOTS({mults},{knots},.UNSPECIFIED.) "
                          f"GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_SURFACE({ws}) "
                          f"REPRESENTATION_ITEM('') SURFACE())")

    # -- one body ----------------------------------------------------------
    def body(self, obj, M=None):
        """Write one NURBS object, its geometry taken through M (default: its
        world matrix); returns (kind, representation item). The ADVANCED_FACE
        ids by kernel face index are left in self.face_ids (for face colours)."""
        from .kernel import load
        from .square import _edge_curve
        ext = load().blender_ext
        brep = store.get_brep(obj)
        M = np.array(geom.world_matrix(obj) if M is None else M, dtype=float)
        A, t = M[:3, :3] * self.scale, M[:3, 3] * self.scale
        X = lambda p: A @ np.asarray(p, float) + t
        size = float(np.linalg.norm(np.ptp(np.array(brep.bounding_box(), float), axis=0))) or 1.0
        xsize = size * float(np.linalg.norm(A, 2))           # the body's size in the file's units
        tol = self.REL_TOL * xsize

        verts, edges = {}, {}
        # topology, not positions: a closed edge (a trim circle) whose curve
        # closes to only ~1e-6 must still start and end at ONE vertex, or its
        # loop is open and readers drop the face (Plasticity lost a fillet)
        all_v = list(brep.vertices())
        all_e = list(brep.edges())

        def index_of(items, x):
            for i, y in enumerate(items):
                if y == x:
                    return i
            return None

        def vkey(p):
            return ("p",) + tuple(np.round(np.asarray(p, float) / size, 9))

        def vertex(kv, p):
            i = index_of(all_v, kv) if kv is not None else None
            k = ("v", i) if i is not None else vkey(p)
            if k not in verts:
                q = p
                if i is not None:
                    try:
                        q = all_v[i].point()
                        q = (q.x, q.y, q.z) if hasattr(q, "x") else tuple(q)
                    except Exception:
                        q = p
                verts[k] = self.w.add(f"VERTEX_POINT('',{self.point(X(q))})")
            return verts[k]

        def edge_key(e):
            i = index_of(all_e, e)
            if i is not None:
                return ("e", i)
            t0, t1 = e.parameter_range()
            return (vkey(e.point_at(t0)), vkey(e.point_at(t1)), vkey(e.point_at(0.5 * (t0 + t1))))

        def end_vertices(e):
            try:
                return e.start_vertex(), e.end_vertex()
            except Exception:
                return None, None

        # faces with no CV net: the kernel's exact offset surfaces (Offset of one surface), found through
        # history. Their edges are the kernel's fits, ~1e-4 off them: edges only such faces share are
        # written refitted onto the exact offset
        from .square import _foot
        all_f = list(brep.faces())
        offs, on_off, on_other = {}, {}, set()
        for fi, f in enumerate(all_f):
            surf = f.surface()
            try:
                ext.surface_cvs(surf)
                off = None
            except Exception:
                off = _offset_basis(obj, surf, tol / float(np.linalg.norm(A, 2)))
                if off is None:
                    raise
                offs[fi] = off
            for loop in f.boundary_loops():
                for e, _ in loop:
                    if off is None:
                        on_other.add(edge_key(e))
                    else:
                        on_off[edge_key(e)] = (surf, off)

        def refit(e, surf, off):
            Eb, dist = off

            def on(p, uv):
                uv = _foot(surf, p, uv)
                D = Eb.at([uv[0]], [uv[1]], 1)
                n = np.cross(D[1, 0][0], D[0, 1][0])
                return D[0, 0][0] + dist * n / np.linalg.norm(n), uv
            t0, t1 = e.parameter_range()
            loc = tol / float(np.linalg.norm(A, 2))
            for m in (32, 64, 128, 256, 512):
                ts = np.linspace(t0, t1, 2 * m + 1)
                uv, Q = None, []
                for tt in ts:
                    q, uv = on(np.array(e.point_at(tt), float), uv)
                    Q.append(q)
                Q = np.array(Q)
                dg, P, U = _interp_cubic(Q[::2])
                # the interpolant against the in-between samples (at their chord parameters)
                ch = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
                tm = ch / ch[-1]
                worst = max(float(np.linalg.norm(_eval_cubic(P, U, tm[2 * i + 1]) - Q[2 * i + 1])) for i in range(m))
                if worst <= 0.5 * loc:
                    break
            return self.bspline_curve(dg, [X(p) for p in P], U)

        def edge_curve(e):
            k = edge_key(e)
            if k in edges:
                return edges[k]
            t0, t1 = e.parameter_range()
            cur = None
            if self.analytic:
                S = np.array([X(e.point_at(t)) for t in np.linspace(t0, t1, 49)])
                cur = self.analytic_curve(S, tol, xsize)
            if cur is None and k in on_off and k not in on_other:
                cur = refit(e, *on_off[k])
            if cur is None:
                c = _edge_curve(e)
                d = ext.curve_cvs(c)
                P = [X(p) for p in d["points"]]
                W = list(d["weights"]) if d.get("weights") else None
                cur = self.bspline_curve(d["degree"], P, list(d["knots"]), W)
            sv, ev = end_vertices(e)
            p0, p1 = e.point_at(t0), e.point_at(t1)
            if sv is not None and ev is not None:
                # the kernel's start vertex is where the curve starts (else swap)
                a = np.asarray(_vpt(sv), float)
                if np.linalg.norm(a - np.asarray(p0, float)) > np.linalg.norm(a - np.asarray(p1, float)) + 1e-12:
                    sv, ev = ev, sv
            v0, v1 = vertex(sv, p0), vertex(ev, p1)
            ec = self.w.add(f"EDGE_CURVE('',{v0},{v1},{cur},.T.)")
            edges[k] = ec
            self.stats["edges"] += 1
            return ec

        faces = []
        self.face_ids = {}
        for fi, f in enumerate(all_f):
            surf = f.surface()
            from .surfeval import Surf
            off = offs.get(fi)
            d = ext.surface_cvs(surf) if off is None else None
            an = None
            if off is not None:
                an = self.offset_surface(off, A, t, X, tol, xsize)
            elif self.analytic:
                E = Surf(surf)
                nu, nv = (min(4 * (n - 1) + 1, 61) for n in (E.nu, E.nv))
                us, vs = np.linspace(*E.u_domain, max(nu, 9)), np.linspace(*E.v_domain, max(nv, 9))
                G = E.grid(us, vs, 0)[0, 0] @ A.T + t
                an = self.analytic_surface(G, tol, xsize, d, X)
            an_kind = None
            if an is not None:
                srf, an_normal, an_kind = an
            else:
                P = [X(p) for p in d["points"]]
                W = list(d["weights"]) if d.get("weights") else None
                srf = self.bspline_surface(d["degree_u"], d["degree_v"], P, d["count_u"], d["count_v"],
                                           list(d["knots_u"]), list(d["knots_v"]), W)
            # face sense: the face's outward normal vs the surface's own normal,
            # probed at a point inside the (trimmed) face
            from .square import _foot
            sense = ".T."
            uv = None
            try:
                uv = _foot(surf, np.array(f.interior_point(), float))
                n_out = np.array(f.outward_normal_at_uv(*uv), float)
                uv = _off_degenerate(surf, uv)        # a pole has no su x sv: probe beside it
                _, su, sv = surf.derivatives(*uv)
                sense = ".T." if float(np.cross(su, sv) @ n_out) >= 0 else ".F."
            except Exception:
                pass
            # the kernel's loops run round the B-spline's own normal; STEP's run round the face's normal
            # (the surface's, reversed when the sense is .F.). An analytic surface has its own normal, so
            # where the B-spline's pointed the other way from the face its bounds are written reversed
            bound_sense = ".F." if an is not None and sense == ".F." else ".T."
            if an is not None:
                # the analytic surface's own normal against the B-spline's (as written): flip the sense if opposed
                try:
                    if uv is None:
                        (u0, v0), (u1, v1) = surf.uv_domain()
                        uv = _off_degenerate(surf, (0.5 * (u0 + u1), 0.5 * (v0 + v1)))
                    p0, su, sv = surf.derivatives(*uv)
                    Nb = np.cross(A @ np.asarray(su, float), A @ np.asarray(sv, float))
                    if float(Nb @ an_normal(X(p0))) < 0:
                        sense = ".F." if sense == ".T." else ".T."
                except Exception:
                    pass
            outer = f.boundary_outer_loop()
            outer_ids = {edge_key(e) for e, _ in outer}
            bounds = []
            loops = list(f.boundary_loops())
            if an_kind == "SPHERICAL_SURFACE":
                # a whole sphere: bounded only by its seam (run there and back) and collapsed pole edges.
                # Written as CAD programs do, with no seam: one VERTEX_LOOP at a pole
                used = {}
                for loop in loops:
                    for e, _ in loop:
                        if e.length() > 1e-9 * size:
                            used.setdefault(edge_key(e), []).append(e)
                if used and all(len(v) == 2 for v in used.values()):
                    e = next(iter(used.values()))[0]
                    t0, _ = e.parameter_range()
                    vl = self.w.add(f"VERTEX_LOOP('',{vertex(end_vertices(e)[0], e.point_at(t0))})")
                    bounds.append(self.w.add(f"FACE_BOUND('',{vl},.T.)"))
                    loops = []
            for loop in loops:
                oes = []
                for e, fwd in loop:
                    if e.length() <= 1e-9 * size:       # degenerate (collapsed) edge: readers re-create it
                        continue
                    oes.append(self.w.add(f"ORIENTED_EDGE('',*,*,{edge_curve(e)},{'.T.' if fwd else '.F.'})"))
                if not oes:
                    continue
                lp = self.w.add(f"EDGE_LOOP('',({','.join(oes)}))")
                is_outer = {edge_key(e) for e, _ in loop} == outer_ids
                bounds.append(self.w.add(f"{'FACE_OUTER_BOUND' if is_outer else 'FACE_BOUND'}('',{lp},{bound_sense})"))
            faces.append(self.w.add(f"ADVANCED_FACE('',({','.join(bounds)}),{srf},{sense})"))
            self.face_ids[fi] = faces[-1]
            self.stats["faces"] += 1
        self.stats["bodies"] += 1
        name = _str(obj.name)
        try:
            solid = bool(brep.is_manifold_solid())
        except Exception:
            solid = False
        if solid:
            shell = self.w.add(f"CLOSED_SHELL('',({','.join(faces)}))")
            self.stats["solids"] += 1
            return "solid", self.w.add(f"MANIFOLD_SOLID_BREP({name},{shell})")
        shell = self.w.add(f"OPEN_SHELL('',({','.join(faces)}))")
        self.stats["sheets"] += 1
        return "sheet", self.w.add(f"SHELL_BASED_SURFACE_MODEL({name},({shell}))")

    # -- curve objects (wireframe) -----------------------------------------
    def trimmed_analytic(self, S, tol, size, closed):
        """TRIMMED_CURVE of the LINE, CIRCLE or ELLIPSE the samples S lie on
        (the whole run, in its direction), else None."""
        S = np.asarray(S, float)
        trim = lambda basis, a, b, pa, pb: self.w.add(
            f"TRIMMED_CURVE('',{basis},({self.point(pa)},PARAMETER_VALUE({_f(a)})),"
            f"({self.point(pb)},PARAMETER_VALUE({_f(b)})),.T.,.PARAMETER.)")
        if not closed:
            ln = fit_line(S, tol)
            if ln is not None:
                o, d = ln
                L = float((S[-1] - o) @ d)
                vec = self.w.add(f"VECTOR('',{self.direction(d)},1.)")
                self.stats["analytic"]["LINE"] += 1
                return trim(self.w.add(f"LINE('',{self.point(o)},{vec})"), 0.0, L, o, o + L * d)
        ci = fit_circle(S, tol, size)
        if ci is not None:
            C, n, r = ci
            x = _perp(n, S[0] - C)
            y = np.cross(n, x)
            a = np.unwrap(np.arctan2((S - C) @ y, (S - C) @ x))
            span = 2 * np.pi if closed else float(a[-1] - a[0])
            if span > 1e-9:
                self.stats["analytic"]["CIRCLE"] += 1
                basis = self.w.add(f"CIRCLE('',{self.placement(C, n, x)},{_f(r)})")
                return trim(basis, 0.0, span, C + r * x, C + r * (np.cos(span) * x + np.sin(span) * y))
        el = fit_ellipse(S, tol, size)
        if el is not None:
            C, n, U, ra, rb = el
            x = _perp(n, U)
            y = np.cross(n, x)
            a = np.unwrap(np.arctan2(((S - C) @ y) / rb, ((S - C) @ x) / ra))
            a0 = float(a[0])
            a1 = a0 + 2 * np.pi if closed else float(a[-1])
            if a1 - a0 > 1e-9:
                self.stats["analytic"]["ELLIPSE"] += 1
                basis = self.w.add(f"ELLIPSE('',{self.placement(C, n, x)},{_f(ra)},{_f(rb)})")
                at = lambda t: C + ra * np.cos(t) * x + rb * np.sin(t) * y
                return trim(basis, a0, a1, at(a0), at(a1))
        return None

    def curve_object(self, obj, M=None):
        """Write the splines of a Blender curve object, taken through M
        (default: its world matrix); returns the GEOMETRIC_CURVE_SET (None
        when it has no usable spline)."""
        M = np.array(geom.world_matrix(obj) if M is None else M, dtype=float)
        A, t = M[:3, :3] * self.scale, M[:3, 3] * self.scale
        X = lambda p: A @ np.asarray(p, float)[:3] + t
        items = []
        for sp in obj.data.splines:
            try:
                deg, P, W, U, closed = spline_nurbs(sp)
            except ValueError:
                continue
            # Blender keeps the CVs in single precision: an exact circle is one
            # only to ~1e-7 of the CVs' distance from the object's origin
            fuzz = 4 * float(np.finfo(np.float32).eps) * float(np.linalg.norm(A, 2)) \
                * max(float(np.linalg.norm(p)) for p in P)
            P = [X(p) for p in P]
            cur = None
            if self.analytic:
                ts = np.linspace(U[deg], U[len(P)], 97)
                S = np.array([geom.eval_bspline(P, W, U, deg, float(tt)) for tt in ts])
                size = float(np.linalg.norm(np.ptp(S, axis=0)))
                if size > 0:
                    cur = self.trimmed_analytic(S, max(self.REL_TOL * size, fuzz), size, closed)
            if cur is None:
                cur = self.bspline_curve(deg, P, U, W)
            items.append(cur)
        if not items:
            return None
        self.stats["wires"] += 1
        self.stats["curves"] += len(items)
        return self.w.add(f"GEOMETRIC_CURVE_SET({_str(obj.name)},({','.join(items)}))")

    # -- colours -------------------------------------------------------------
    def _colour(self, rgb):
        key = tuple(round(float(c), 4) for c in rgb[:3])
        hit = self._colour_cache.get(key)
        if hit is None:
            hit = self._colour_cache[key] = self.w.add(f"COLOUR_RGB('',{','.join(_f(c) for c in key)})")
        return hit

    def _style(self, rgb, wire=False):
        """PRESENTATION_STYLE_ASSIGNMENT of a colour: a curve style for
        wireframes, a surface style (both sides) for faces and bodies."""
        key = (wire,) + tuple(round(float(c), 4) for c in rgb[:3])
        hit = self._style_cache.get(key)
        if hit is not None:
            return hit
        col = self._colour(rgb)
        if wire:
            font = self.w.add("DRAUGHTING_PRE_DEFINED_CURVE_FONT('continuous')")
            st = self.w.add(f"CURVE_STYLE('',{font},POSITIVE_LENGTH_MEASURE(0.1),{col})")
        else:
            fac = self.w.add(f"FILL_AREA_STYLE_COLOUR('',{col})")
            fas = self.w.add(f"FILL_AREA_STYLE('',({fac}))")
            ssf = self.w.add(f"SURFACE_STYLE_FILL_AREA({fas})")
            sss = self.w.add(f"SURFACE_SIDE_STYLE('',({ssf}))")
            st = self.w.add(f"SURFACE_STYLE_USAGE(.BOTH.,{sss})")
        hit = self._style_cache[key] = self.w.add(f"PRESENTATION_STYLE_ASSIGNMENT(({st}))")
        return hit

    # -- products --------------------------------------------------------------
    def _product(self, name):
        """PRODUCT ... PRODUCT_DEFINITION_SHAPE of one part or assembly: (pd, pds)."""
        w = self.w
        prod = w.add(f"PRODUCT({_str(name)},{_str(name)},'',({self._pctx}))")
        w.add(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,({prod}))")
        pdf = w.add(f"PRODUCT_DEFINITION_FORMATION('','',{prod})")
        pd = w.add(f"PRODUCT_DEFINITION('design','',{pdf},{self._pdc})")
        return pd, w.add(f"PRODUCT_DEFINITION_SHAPE('','',{pd})")

    def _axis(self, T):
        """AXIS2_PLACEMENT_3D of a rigid 4x4 frame in file units."""
        T = np.asarray(T, float)
        return self.placement(T[:3, 3], T[:3, 2], T[:3, 0])

    def _part(self, part):
        """Write the product and shape representation of a part: (pd, rep)."""
        w = self.w
        pd, pds = self._product(part["name"])
        kind, item = part["kind"], part["item"]
        rtype = {"solid": "ADVANCED_BREP_SHAPE_REPRESENTATION",
                 "wire": "GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION"}.get(
            kind, "MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
        rep = w.add(f"{rtype}({_str(part['name'])},({item},{self._ax}),{self._ctx})")
        w.add(f"SHAPE_DEFINITION_REPRESENTATION({pds},{rep})")
        body_rgb, face_rgb = part["colour"]
        styled = []
        if body_rgb is not None:
            styled.append(w.add(f"STYLED_ITEM('color',({self._style(body_rgb, kind == 'wire')}),{item})"))
        for fid, rgb in face_rgb:
            styled.append(w.add(f"STYLED_ITEM('color',({self._style(rgb)}),{fid})"))
        if styled:
            # the styles live beside the shape, not in it: readers that ignore
            # colour still find the bare solid in the shape representation
            w.add(f"MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('',({','.join(styled)}),{self._ctx})")
            self.stats["coloured"] += 1
        return pd, rep

    def _assembly(self, node, done):
        """Write an assembly node and everything under it: (pd, rep). Each
        child is attached exactly once (one NEXT_ASSEMBLY_USAGE_OCCURRENCE
        with its placement), so readers find every object once; a part
        placed several times is written once."""
        w = self.w
        kids = []
        for child, T, occ in node["children"]:
            if child["type"] == "part":
                if id(child) not in done:
                    done[id(child)] = self._part(child)
                kids.append((occ, done[id(child)], T))
            else:
                if id(child) not in done:        # an instanced collection: written once
                    done[id(child)] = self._assembly(child, done)
                kids.append((occ, done[id(child)], T))
        pd, pds = self._product(node["name"])
        axes = [self._axis(T) for _, _, T in kids]
        # the children's placements are items of the assembly's representation
        rep = w.add(f"SHAPE_REPRESENTATION({_str(node['name'])},({','.join([self._ax] + axes)}),{self._ctx})")
        w.add(f"SHAPE_DEFINITION_REPRESENTATION({pds},{rep})")
        for (occ, (cpd, crep), _), ax in zip(kids, axes):
            self._n_occ += 1
            nauo = w.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('{self._n_occ}',{_str(occ)},'',{pd},{cpd},$)")
            idt = w.add(f"ITEM_DEFINED_TRANSFORMATION('','',{self._ax},{ax})")
            rr = w.add(f"(REPRESENTATION_RELATIONSHIP('','',{crep},{rep}) "
                       f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION({idt}) SHAPE_REPRESENTATION_RELATIONSHIP())")
            ops = w.add(f"PRODUCT_DEFINITION_SHAPE('Placement','Placement of an item',{nauo})")
            w.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION({rr},{ops})")
        self.stats["assemblies"] += 1
        return pd, rep

    # -- parts and collection instances ------------------------------------
    def _get_part(self, obj, R):
        """The part of obj with its geometry through R (rest of its matrix):
        written once per body, R and colour; None when it has nothing to write."""
        col = object_colours(obj, self._colours)
        key = (part_key(obj), tuple(np.round(R, 6).ravel() + 0.0), col)
        part = self._by_key.get(key)
        if part is None:
            if obj.type == 'CURVE':
                item, kind, fids = self.curve_object(obj, R), "wire", {}
                if item is None:
                    return None
            else:
                kind, item = self.body(obj, R)
                fids = self.face_ids
            body_rgb, face_rgb = col if col is not None else (None, ())
            part = {"type": "part", "kind": kind, "item": item, "objs": [],
                    "colour": (body_rgb, [(fids[k], rgb) for k, rgb in face_rgb if k in fids])}
            self._by_key[key] = part
            self._parts.append(part)
        if obj not in part["objs"]:
            part["objs"].append(obj)
        return part

    def _instance_node(self, coll, R, failed, depth=0):
        """The sub-assembly of an instanced collection (Object Properties >
        Instancing > Collection), its content seen from the instancing empty:
        R (the rest of the empty's matrix, its scale) times the collection's
        instance offset taken off. Written once per collection and R, placed
        at every empty that instances it. Its own child collections are
        sub-assemblies, instances in it nest. None when nothing in it exports."""
        pre = np.asarray(R, float) @ _translation(-np.array(coll.instance_offset, float))
        key = (coll.as_pointer(), tuple(np.round(pre, 6).ravel() + 0.0))
        if key in self._inst:
            return self._inst[key]
        self._inst[key] = None                   # a collection instancing itself (Blender forbids it)
        node = {"type": "asm", "name": coll.name, "children": []}
        if depth < 16:
            for o in coll.objects:
                if o.hide_viewport:
                    continue
                try:
                    if is_collection_instance(o):
                        F, Ro = rigid_frame(pre @ np.array(geom.world_matrix(o), dtype=float))
                        child = self._instance_node(o.instance_collection, Ro, failed, depth + 1)
                    elif exportable(o, self.curves):
                        F, Ro = rigid_frame(pre @ np.array(geom.world_matrix(o), dtype=float))
                        child = self._get_part(o, Ro)
                    else:
                        continue
                except Exception as exc:
                    failed.append((o.name, str(exc)))
                    continue
                if child is not None:
                    F[:3, 3] *= self.scale
                    node["children"].append((child, F, o.name))
            for sub in coll.children:
                # a child collection is instanced with its parent's offset
                cnode = self._instance_node(_with_offset(sub, coll), R, failed, depth + 1)
                if cnode is not None:
                    node["children"].append((cnode, np.eye(4), sub.name))
        if not node["children"]:
            return None
        node["objs"] = []
        self._inst[key] = node
        return node

    # -- file --------------------------------------------------------------
    def write(self, path, objects, product_name=None, structure="COLLECTIONS", up="Z", colours="MATERIAL"):
        """Write the objects. One exported object is a plain part, its geometry
        where it is in the world (up axis applied). More are an assembly:
        every object a part in its own frame (its origin and axes, scale
        kept in the geometry) placed by a rigid transform, objects with the
        same body, scale and colour one part placed several times, under a
        root product named after the file, grouped by structure:
        COLLECTIONS (the collection tree), PARENTS (the parent tree; an empty
        is a sub-assembly) or FLAT."""
        w = self.w
        name = product_name or os.path.splitext(os.path.basename(path))[0]
        app = w.add("APPLICATION_CONTEXT('automotive design')")
        w.add(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,{app})")
        self._pctx = w.add(f"PRODUCT_CONTEXT('',{app},'mechanical')")
        self._pdc = w.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',{app},'design')")
        prefix = f".{self.unit_prefix}." if self.unit_prefix else "$"
        lu = w.add(f"(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT({prefix},.METRE.))")
        au = w.add("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
        su = w.add("(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT())")
        unc = w.add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),{lu},'distance_accuracy_value',"
                    "'confusion accuracy')")
        self._ctx = w.add(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT(({unc})) "
                          f"GLOBAL_UNIT_ASSIGNED_CONTEXT(({lu},{au},{su})) REPRESENTATION_CONTEXT('Context #1',"
                          "'3D Context with UNIT and UNCERTAINTY'))")
        self._ax = w.add(f"AXIS2_PLACEMENT_3D('',{self.point((0, 0, 0))},{self.direction((0, 0, 1))},"
                         f"{self.direction((1, 0, 0))})")
        self._style_cache, self._colour_cache, self._n_occ = {}, {}, 0
        C = UP_AXES[up]
        objects = list(objects)
        single = len(objects) == 1 and not is_collection_instance(objects[0])
        failed = []
        self._parts, self._by_key, self._inst = [], {}, {}
        self._colours = colours
        occ = {}                                 # obj -> (part or instance node, rigid world frame, file units)
        for obj in objects:
            try:
                Mw = np.array(geom.world_matrix(obj), dtype=float)
                if single:
                    F, R = np.eye(4), C @ Mw
                else:
                    F, R = rigid_frame(Mw)
                if is_collection_instance(obj):
                    node = self._instance_node(obj.instance_collection, R, failed)
                    if node is None:
                        continue
                    self.stats["collection_instances"] += 1
                else:
                    node = self._get_part(obj, R)
                    if node is None:
                        continue
                Fs = F.copy()
                Fs[:3, 3] *= self.scale
                occ[obj] = (node, Fs)
            except Exception as exc:
                failed.append((obj.name, str(exc)))
        parts = self._parts
        taken = set()
        # unique names: SolidWorks saves each part and assembly as a file of its name
        for node in parts + list(self._inst.values()):
            if node is None:
                continue
            n = base = part_name(node["objs"]) if node["type"] == "part" else node["name"]
            k = 1
            while n in taken:
                n, k = f"{base}.{k:03d}", k + 1
            taken.add(n)
            node["name"] = n
        self.stats["parts"] = len(parts)
        self.stats["instances"] = sum(len(p["objs"]) for p in parts) - len(parts)

        if single and parts:
            # a plain part file: one product, no assembly
            parts[0]["name"] = parts[0]["objs"][0].name
            self._part(parts[0])
        elif parts:
            root = assembly_tree(name, occ, structure, C, self.scale)
            self._assembly(root, {})
        stamp = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        header = ["ISO-10303-21;", "HEADER;",
                  "FILE_DESCRIPTION(('NURBS Prototype export'),'2;1');",
                  f"FILE_NAME({_str(os.path.basename(path))},'{stamp}',(''),(''),'NURBS Prototype (Blender)',"
                  "'USD BRep kernel','');",
                  "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));", "ENDSEC;", "DATA;"]
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(header + w.lines + ["ENDSEC;", "END-ISO-10303-21;", ""]))
        self.stats["failed"] = failed
        return self.stats


# --------------------------------------------------------------------------
# Frames, parts, assembly tree, colours
# --------------------------------------------------------------------------

# Blender is Z up. STEP has no up axis, but Y-up programs (SolidWorks and
# others) show +Y up: Y up turns the model -90 degrees about X (Blender's +Z
# becomes +Y, its front, -Y, faces +Z)
UP_AXES = {"Z": np.eye(4),
           "Y": np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, -1.0, 0, 0], [0, 0, 0, 1.0]])}


def rigid_frame(M):
    """(F, R): the rigid frame of a 4x4 object matrix (its origin, its axes
    made orthonormal by polar decomposition) and the rest, R = F^-1 M (scale,
    shear, a mirror), which stays in the geometry: STEP placements are rigid."""
    M = np.asarray(M, float)
    L = M[:3, :3]
    U, _, Vt = np.linalg.svd(L)
    Q = U @ Vt
    if np.linalg.det(Q) < 0:                 # a mirror: the frame keeps right-handed axes
        U[:, -1] *= -1
        Q = U @ Vt
    F = np.eye(4)
    F[:3, :3], F[:3, 3] = Q, M[:3, 3]
    R = np.linalg.solve(F, M)
    # Blender keeps rotations in single precision: an unscaled object's axes
    # are orthonormal only to ~1e-7, a rest that is rounding, not scale
    # (and would keep copies from being one part)
    if np.abs(R - np.eye(4)).max() < 1e-6:
        R = np.eye(4)
    return F, R


def _translation(v):
    T = np.eye(4)
    T[:3, 3] = v
    return T


class _with_offset:
    """A child collection seen through its instanced parent: Blender instances
    it with the parent's offset, not its own."""
    def __init__(self, coll, parent):
        self._c = coll
        self.instance_offset = parent.instance_offset
        self.objects, self.children, self.name = coll.objects, [_with_offset(c, parent) for c in coll.children], \
            coll.name

    def as_pointer(self):
        return self._c.as_pointer()


def is_collection_instance(o):
    """An empty that instances a collection (Object Properties > Instancing)."""
    return o.type == 'EMPTY' and o.instance_type == 'COLLECTION' and o.instance_collection is not None


def instance_exports(coll, curves=True, depth=0):
    """True when an instanced collection holds something to export."""
    if depth > 16:
        return False
    for o in coll.all_objects:
        if o.hide_viewport:
            continue
        if is_collection_instance(o):
            if instance_exports(o.instance_collection, curves, depth + 1):
                return True
        elif exportable(o, curves):
            return True
    return False


def part_key(obj):
    """What makes two objects the same part (with the same scale and colour):
    the same B-rep, or the same curve data."""
    if obj.type == 'CURVE':
        return ("curve", obj.data.as_pointer())
    import hashlib
    return ("brep", hashlib.sha1(str(obj[store.PROP_BREP]).encode()).hexdigest())


def part_name(objs):
    """A part's name: its object's, or for several the name they share
    without Blender's .001 suffixes."""
    if len(objs) == 1:
        return objs[0].name
    import re
    bases = {re.sub(r"\.\d{3,}$", "", o.name) for o in objs}
    return bases.pop() if len(bases) == 1 else objs[0].name


def assembly_tree(name, occ, structure, C, scale):
    """The root node {"type": "asm", "name", "children": [(node, 4x4 placement
    in the parent in file units, occurrence name)]}; a part node is the part
    itself, shared by its occurrences. Every exported object is placed
    exactly once; the up axis C goes on the root's own children."""
    import bpy
    root = {"type": "asm", "name": name, "children": []}

    def asm(n):
        return {"type": "asm", "name": n, "children": []}

    def add(node, o, T):
        node["children"].append((occ[o][0], T, o.name))

    if structure == "PARENTS":
        def has_export(o):
            return o in occ or any(has_export(c) for c in o.children)

        def frame(o):
            if o in occ:
                return occ[o][1]
            F, _ = rigid_frame(np.array(geom.world_matrix(o), dtype=float))
            F[:3, 3] *= scale
            return F

        def place(o, Fp, node):
            Fo = frame(o)
            T = np.linalg.solve(Fp, Fo)
            kids = sorted((c for c in o.children if has_export(c)), key=lambda c: c.name)
            if not kids:
                add(node, o, T)
                return
            sub = asm(o.name)                # a parent with exported children: a sub-assembly
            node["children"].append((sub, T, o.name))
            if o in occ:
                add(sub, o, np.eye(4))       # ...holding its own part at its origin
            for c in kids:
                place(c, Fo, sub)

        tops = []
        for o in occ:
            while o.parent is not None:
                o = o.parent
            if o not in tops:
                tops.append(o)
        for top in tops:
            place(top, np.linalg.inv(C), root)
        return root

    if structure == "COLLECTIONS":
        try:
            scene_col = bpy.context.scene.collection
        except Exception:
            scene_col = None
        seen = set()

        def walk(col, node, Tc):
            for o in col.objects:
                if o in occ and o not in seen:   # an object in several collections: the first
                    seen.add(o)
                    node["children"].append((occ[o][0], Tc @ occ[o][1], o.name))
            for child in col.children:
                sub = asm(child.name)
                walk(child, sub, np.eye(4))
                if sub["children"]:          # collections with nothing exported are left out
                    node["children"].append((sub, Tc, child.name))

        if scene_col is not None:
            walk(scene_col, root, C)
        for o in occ:                       # not in the scene's collections (another scene)
            if o not in seen:
                root["children"].append((occ[o][0], C @ occ[o][1], o.name))
        return root

    for o in occ:                           # FLAT
        root["children"].append((occ[o][0], C @ occ[o][1], o.name))
    return root


def _srgb(c):
    """Blender's scene-linear colour component to the display (sRGB) value
    CAD programs store."""
    c = min(max(float(c), 0.0), 1.0)
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _material_rgb(mat):
    """A material's colour: its Principled BSDF's Base Color where set (and
    not driven by a texture), else its viewport display colour."""
    if mat is None:
        return None
    try:
        nt = mat.node_tree
        if nt is not None:
            for n in nt.nodes:
                if n.type == 'BSDF_PRINCIPLED':
                    s = n.inputs.get("Base Color")
                    if s is not None and not s.is_linked:
                        c = tuple(s.default_value[:3])
                        if any(abs(x - 0.8) > 1e-4 for x in c):
                            return c
                    break
    except Exception:
        pass
    return tuple(mat.diffuse_color[:3])


def object_colours(obj, mode):
    """(body colour, ((face index, colour), ...)) in sRGB, or None for no
    colour. MATERIAL: the materials (per B-rep face where faces have their
    own, Assign Material to Faces), else a non-white object colour; OBJECT:
    the object colour (Object Properties > Viewport Display)."""
    if mode == "NONE":
        return None
    srgb = lambda c: tuple(round(_srgb(x), 4) for x in c[:3])
    obj_rgb = tuple(obj.color[:3])
    if mode == "OBJECT":
        return srgb(obj_rgb), ()
    mats = [s.material for s in obj.material_slots]
    if any(m is not None for m in mats):
        body = None
        faces = ()
        me = obj.data if obj.type == 'MESH' else None
        att = me.attributes.get("brep_face") if me is not None else None
        if att is not None and len(mats) > 1 and len(me.polygons):
            L = np.zeros(len(me.polygons), np.int32)
            att.data.foreach_get("value", L)
            S = np.zeros(len(me.polygons), np.int32)
            me.polygons.foreach_get("material_index", S)
            S = np.clip(S, 0, len(mats) - 1)
            nf = int(L.max()) + 1
            slot = np.full(nf, -1)
            for k in range(nf):
                s = S[L == k]
                if len(s):
                    slot[k] = int(np.bincount(s).argmax())
            used = slot[slot >= 0]
            if len(used):
                main = int(np.bincount(used).argmax())
                rgb = _material_rgb(mats[main])
                body = srgb(rgb) if rgb is not None else None
                fl = []
                for k in range(nf):
                    if slot[k] >= 0 and slot[k] != main:
                        c = _material_rgb(mats[slot[k]])
                        if c is not None and srgb(c) != body:
                            fl.append((k, srgb(c)))
                faces = tuple(fl)
        if body is None:
            rgb = next((_material_rgb(m) for m in mats if m is not None), None)
            body = srgb(rgb) if rgb is not None else None
        if body is not None or faces:
            return body, faces
    if min(obj_rgb) < 0.999:
        return srgb(obj_rgb), ()
    return None


def spline_nurbs(sp):
    """Exact clamped (degree, CVs, weights or None, knots, closed) of a
    Blender curve spline, in the object's local space. ValueError when it
    has too few points (or Blender cannot evaluate it)."""
    if sp.type == 'BEZIER':
        bp = list(sp.bezier_points)
        segs = list(range(len(bp) - 1)) + ([len(bp) - 1] if sp.use_cyclic_u and len(bp) > 1 else [])
        if not segs:
            raise ValueError("a Bezier spline needs 2 points")
        P = [tuple(bp[0].co)]
        for k in segs:
            a, b = bp[k], bp[(k + 1) % len(bp)]
            P += [tuple(a.handle_right), tuple(b.handle_left), tuple(b.co)]
        U = [0.0] * 4 + [float(k) for k in range(1, len(segs)) for _ in range(3)] + [float(len(segs))] * 4
        return 3, P, None, U, bool(sp.use_cyclic_u)
    pts = [tuple(p.co) for p in sp.points]
    P, W = [q[:3] for q in pts], [float(q[3]) for q in pts]
    if len(P) < 2:
        raise ValueError("a spline needs 2 points")
    if sp.type == 'POLY':
        if sp.use_cyclic_u:
            P.append(P[0])
        U = [0.0, 0.0] + [float(k) for k in range(1, len(P) - 1)] + [float(len(P) - 1)] * 2
        return 1, P, None, U, bool(sp.use_cyclic_u)
    order = max(2, min(sp.order_u, len(P)))
    deg, P, W, U = geom.blender_nurbs_to_clamped(P, W, order, sp.use_cyclic_u, sp.use_endpoint_u,
                                                 sp.use_bezier_u)
    rational = any(abs(w - 1.0) > 1e-12 for w in W)
    return deg, [tuple(map(float, p)) for p in P], (W if rational else None), [float(u) for u in U], \
        bool(sp.use_cyclic_u)


def exportable(o, curves=True):
    """A NURBS body, or (curves on) a curve object with splines."""
    return store.is_nurbs(o) or (curves and o.type == 'CURVE' and len(o.data.splines) > 0)


def export_step(path, objects, unit="MM", scale=1.0, analytic=True, curves=True, structure="COLLECTIONS",
                up="Z", colours="MATERIAL"):
    """Write the exportable objects to a STEP file; see StepExporter.write
    for structure, up and colours. Returns the export statistics."""
    ex = StepExporter(scale=scale, unit=unit, analytic=analytic)
    ex.curves = curves
    objects = [o for o in objects if exportable(o, curves)
               or (is_collection_instance(o) and instance_exports(o.instance_collection, curves))]
    stats = ex.write(path, objects, structure=structure, up=up,
                     colours=colours)
    try:
        with open(path, encoding="utf-8") as fh:
            stats["open_loops"] = loop_problems(fh.read())
    except Exception:
        pass
    return stats


def loop_problems(text):
    """Edge loops of a written STEP file that don't close (an edge ending at a
    vertex the next one doesn't start from): readers drop such faces. A list
    of loop ids, empty when all are sound."""
    import re
    ent = {}
    for m in re.finditer(r"^#(\d+)=([A-Z_0-9]+)\((.*)\);\s*$", text, re.M):
        ent[int(m.group(1))] = (m.group(2), m.group(3))
    refs = lambda a: [int(x) for x in re.findall(r"#(\d+)", a)]
    bad = []
    for i, (kind, args) in ent.items():
        if kind != "EDGE_LOOP":
            continue
        chain = []
        for oe in refs(args):
            k2, a2 = ent.get(oe, ("", ""))
            if k2 != "ORIENTED_EDGE":
                continue
            ec = refs(a2)[0]
            fwd = a2.rstrip().endswith(".T.")
            k3, a3 = ent.get(ec, ("", ""))
            v0, v1 = refs(a3)[:2]
            if not a3.rstrip().endswith(".T."):
                v0, v1 = v1, v0
            chain.append((v0, v1) if fwd else (v1, v0))
        if chain and any(chain[j][1] != chain[(j + 1) % len(chain)][0] for j in range(len(chain))):
            bad.append(i)
    return bad


# --------------------------------------------------------------------------
# Blender operator: File > Export > STEP (.step)
# --------------------------------------------------------------------------

import bpy  # noqa: E402
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty  # noqa: E402
from bpy_extras.io_utils import ExportHelper  # noqa: E402


class NPROTO_OT_export_step(bpy.types.Operator, ExportHelper):
    """Export NURBS objects as STEP (AP214): exact B-spline surfaces and curves
    (true cylinders, planes, revolutions, extrusions, offsets, circles, ellipses and lines as STEP's own) with full B-rep
    topology; closed bodies as solids, curve objects as wireframe curves; several objects as an assembly
    of named, coloured parts in their own frames"""
    bl_idname = "nproto.export_step"
    bl_label = "Export STEP"
    bl_options = {'PRESET'}

    filename_ext = ".step"
    filter_glob: StringProperty(default="*.step;*.stp", options={'HIDDEN'})
    use_selection: BoolProperty(name="Selection Only", default=True)
    unit: EnumProperty(name="Unit", items=[("MM", "Millimetres", ""), ("CM", "Centimetres", ""),
                                           ("M", "Metres", "")], default="MM",
                       description="Length unit of the file; Blender units are taken as metres")
    global_scale: FloatProperty(name="Scale", default=1.0, min=1e-6, soft_max=1000.0)
    analytic: BoolProperty(name="Analytic Surfaces", default=True,
                           description="Write true planes, cylinders, cones, spheres, tori, revolutions, extrusions, offsets, circles, ellipses and lines as "
                                       "STEP's own analytic entities, as CAD programs do (holes, bosses, countersinks "
                                       "and fillets are then recognised); off: everything as B-splines")
    curves: BoolProperty(name="Curves", default=True,
                         description="Also write curve objects (sketches, guide curves) as exact wireframe curves")
    structure: EnumProperty(
        name="Structure", default="COLLECTIONS",
        items=[("COLLECTIONS", "Collections", "An assembly from the collection tree: each collection a "
                                              "sub-assembly, each object a part named after it"),
               ("PARENTS", "Parents", "An assembly from the parent tree: a parent with children (an empty, "
                                      "say) is a sub-assembly"),
               ("FLAT", "Flat", "Every object a part directly under the file's root assembly")],
        description="How several objects are grouped into a STEP assembly. Each part keeps its object's "
                    "origin and axes, placed where the object is; objects with the same body are one part "
                    "placed several times. One object alone is written as a plain part")
    up_axis: EnumProperty(name="Up Axis", default="Z",
                          items=[("Z", "Z Up", "As in Blender (FreeCAD, Rhino, Fusion with Z up)"),
                                 ("Y", "Y Up", "Turned so Blender's Z is the file's Y (SolidWorks, Fusion "
                                               "and others that show Y up)")],
                          description="Which axis of the file points up")
    colors: EnumProperty(name="Colors", default="MATERIAL",
                         items=[("MATERIAL", "Material", "Each object's material colour (each face's with "
                                                         "face materials), else a non-white object colour"),
                                ("OBJECT", "Object", "The object colour (Object Properties > Viewport Display)"),
                                ("NONE", "None", "No colours")],
                         description="Colours written to the file (as other CAD programs show them)")

    def execute(self, context):
        sc = context.scene.unit_settings.scale_length or 1.0      # Blender units -> metres
        objs = context.selected_objects if self.use_selection else context.scene.objects
        objs = [o for o in objs if o.visible_get() and (exportable(o, self.curves) or (
            is_collection_instance(o) and instance_exports(o.instance_collection, self.curves)))]
        from . import history
        history.finish_now()                    # rebuilds put off during a live edit: export what they give
        if not objs:
            self.report({'WARNING'}, "No NURBS objects to export" + (" or curves" if self.curves else ""))
            return {'CANCELLED'}
        if context.mode != 'OBJECT' and any(o.type == 'CURVE' for o in objs):
            context.view_layer.update()
            for o in context.objects_in_mode:
                o.update_from_editmode()
        stats = export_step(self.filepath, objs, unit=self.unit, scale=self.global_scale * sc,
                            analytic=self.analytic, curves=self.curves, structure=self.structure,
                            up=self.up_axis, colours=self.colors)
        msg = (f"STEP: {stats['bodies']} bodies ({stats['solids']} solid, {stats['sheets']} sheet), "
               f"{stats['faces']} faces, {stats['edges']} edges")
        if stats["assemblies"]:
            msg += f"; {stats['parts']} parts in {stats['assemblies']} assemblies"
            if stats["instances"]:
                msg += f" ({stats['instances']} repeated placements)"
        if stats["collection_instances"]:
            msg += f"; {stats['collection_instances']} collection instances"
        if stats["coloured"]:
            msg += f"; {stats['coloured']} coloured"
        if stats["wires"]:
            msg += f", {stats['curves']} curves from {stats['wires']} curve objects"
        an = stats["analytic"]
        parts = [f"{an[k]} {w}" for k, w in (("CYLINDRICAL_SURFACE", "cylinder"), ("CONICAL_SURFACE", "cone"),
                                              ("SPHERICAL_SURFACE", "sphere"), ("TOROIDAL_SURFACE", "torus"),
                                              ("SURFACE_OF_REVOLUTION", "revolution"),
                                              ("SURFACE_OF_LINEAR_EXTRUSION", "extrusion"),
                                              ("OFFSET_SURFACE", "offset"))
                 if an[k]]
        if self.analytic and parts:
            msg += f"; true {', '.join(parts)} faces"
        if self.analytic and an["CIRCLE"]:
            msg += f"; {an['CIRCLE']} circles"
        if self.analytic and an["ELLIPSE"]:
            msg += f"; {an['ELLIPSE']} ellipses"
        if stats.get("open_loops"):
            msg += f"; {len(stats['open_loops'])} edge loop(s) don't close -- other programs may drop those faces"
        if stats.get("failed"):
            msg += f"; skipped: {', '.join(n for n, _ in stats['failed'])}"
            self.report({'WARNING'}, msg)
        elif stats.get("open_loops"):
            self.report({'WARNING'}, msg)
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


def menu_export(self, context):
    self.layout.operator(NPROTO_OT_export_step.bl_idname, text="STEP (.step)")


classes = (NPROTO_OT_export_step,)


def register():
    bpy.types.TOPBAR_MT_file_export.append(menu_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_export)
