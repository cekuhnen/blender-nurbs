"""Edge fillet of part of a tangent chain: Ends Cap / Run-out / Set Back.

The picked edges are only part of a smooth run (Alt+click, Tangent Chain off,
edges un-picked): at each end of the pick the edge carries on, sharp, past
the vertex. The kernel's fillet then has to stop the fillet on the edge
itself. On free-form faces joined by tangent seams (a joined Loft Rails body)
it fails there (SM_ERR 1001) or leaves the end open: it carries the fillet on
about a radius past the vertex and closes nothing.

Here the fillet is built from exact rolling-ball sections (secfillet) along
the picked edges, the faces on each side taken as one surface across their
tangent seams, and each end is one of:

  CAP      the fillet runs to the end vertex; its last section lies in the
           plane through the vertex square to the edge, and a flat cap in
           that plane closes the notch between it and the sharp edge;
  RUNOUT   the ball shrinks to nothing over the last picked edge (a variable
           radius, eased in where it starts), so the fillet fades into the
           sharp edge at the vertex;
  SETBACK  the fillet keeps its radius to a setback distance short of the
           vertex; a light bridge (one Bezier span of degree 5 along, G2 to
           the fillet) takes it down to the sharp edge at the vertex.

The faces beside the pick are trimmed again along the rails (and the caps'
sides) from their own surfaces and exact pieces of their edges; tangent seams
that meet the picked edges' vertices between pieces of one surface are merged
first (exact), so no seam runs along a cap.

Pure numpy + the kernel module (no bpy): imported by worker.py."""

import math

import numpy as np

ENDS = ("CAP", "RUNOUT", "SETBACK")
CHAIN_DEG = 10.0           # an edge carrying the pick on within this angle: a partial chain


class NotPartial(RuntimeError):
    """Not a part of a tangent chain this module fillets."""


class NoFit(RuntimeError):
    """The fillet does not fit (a radius too large for the faces beside it)."""


def _pt(e, t):
    return np.array(e.point_at(float(t)), float)


def _unit(x):
    return x / (np.linalg.norm(x) or 1.0)


def _ends(e):
    t0, t1 = e.parameter_range()
    return _pt(e, t0), _pt(e, t1)


def _out_dir(e, v):
    """Unit tangent of edge e at its end v, pointing away from e."""
    t0, t1 = e.parameter_range()
    at0 = np.linalg.norm(_pt(e, t0) - v) <= np.linalg.norm(_pt(e, t1) - v)
    t = np.array(e.tangent_at(float(t0 if at0 else t1)), float)
    return _unit(-t if at0 else t)


# ---------------------------------------------------------------------------
# The pick
# ---------------------------------------------------------------------------

class Layout:
    """The picked chain in order: verts[0] .. verts[-1], P / Q the faces on
    each side (all joined to the first edge's faces by tangent seams), outs:
    the edge carrying the chain on past each end."""

    def __init__(self, W, b, sel, size, chain_deg=CHAIN_DEG):
        self.W, self.b, self.size = W, b, size
        tol = 1e-5 * size
        self.tol = 1e-6 * size
        es = W._chain_order(list(sel), tol)
        if any(len(e.faces()) != 2 for e in es):
            raise NotPartial("an edge with one face")
        ends = [_ends(e) for e in es]
        verts = list(ends[0])
        if len(es) > 1 and min(float(np.linalg.norm(ends[0][0] - q)) for q in ends[1]) <= tol:
            verts.reverse()
        for a, c in ends[1:]:
            if float(np.linalg.norm(a - verts[-1])) <= tol:
                verts.append(c)
            elif float(np.linalg.norm(c - verts[-1])) <= tol:
                verts.append(a)
            else:
                raise NotPartial("the picked edges are not one run")
        if float(np.linalg.norm(verts[0] - verts[-1])) <= tol:
            raise NotPartial("the picked edges close round")
        self.sel, self.verts = es, verts
        self.faces = list(b.faces())
        self._keys = [W._face_key(f) for f in self.faces]
        smooth = lambda e: len(e.faces()) == 2 and W._edge_max_bend(e) < W.TANGENT_DEG
        self.smooth = smooth

        def side(i0):
            out, todo = [i0], [i0]
            while todo:
                for e in self.faces[todo.pop()].edges():
                    if smooth(e):
                        for g in e.faces():
                            j = self.idx(g)
                            if j not in out:
                                out.append(j)
                                todo.append(j)
            return out
        f0 = [self.idx(f) for f in es[0].faces()]
        P, Q = side(f0[0]), side(f0[1])
        if set(P) & set(Q):
            raise NotPartial("the faces on the two sides of the chain run into each other")
        for e in es:
            a, c = (self.idx(f) for f in e.faces())
            if not ((a in P and c in Q) or (a in Q and c in P)):
                raise NotPartial("the chain changes sides")
        self.P, self.Q = P, Q
        # each end: one sharp edge between the two sides carrying the chain on (smooth seams beside it)
        self.outs = []
        cos_max = math.cos(math.radians(chain_deg))
        for k, (v, e_in) in enumerate(((verts[0], es[0]), (verts[-1], es[-1]))):
            d_in = -_out_dir(e_in, v)                        # the chain's direction arriving at v
            at = [e for e in b.edges() if not any(e == x for x in es)
                  and min(float(np.linalg.norm(p - v)) for p in _ends(e)) <= tol]
            sharp = [e for e in at if not smooth(e)]
            go = []
            for e in sharp:
                if len(e.faces()) != 2:
                    continue
                a, c = (self.idx(f) for f in e.faces())
                if not ((a in P and c in Q) or (a in Q and c in P)):
                    continue
                if float(_out_dir(e, v) @ d_in) >= cos_max:
                    go.append(e)
            if len(go) != 1 or len(sharp) != 1:
                raise NotPartial("the chain does not carry on tangentially past its end")
            self.outs.append(go[0])
        # the chain by arc length (a fixed number of points per edge)
        pts = []
        for e, v in zip(es, verts):
            t0, t1 = e.parameter_range()
            T = np.linspace(t0, t1, 201)
            if float(np.linalg.norm(_pt(e, t0) - v)) > float(np.linalg.norm(_pt(e, t1) - v)):
                T = T[::-1]
            P_ = np.array([_pt(e, t) for t in T])
            pts.append(P_ if not pts else P_[1:])
        self.poly = np.vstack(pts)
        seg = np.linalg.norm(np.diff(self.poly, axis=0), axis=1)
        self.stations = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.stations[-1])
        self.vert_st = [0.0]
        for e in es:
            self.vert_st.append(self.vert_st[-1] + float(np.linalg.norm(np.diff(
                np.array([e.point_at(t) for t in np.linspace(*e.parameter_range(), 201)], float), axis=0), axis=1).sum()))
        self.vert_st = np.array(self.vert_st) * (self.length / self.vert_st[-1])

    def idx(self, f):
        return self._keys.index(self.W._face_key(f))

    def station(self, y):
        """(station along the chain, distance from it) of the point y: by its nearest
        point on the chain's polyline (point by point over the segments)."""
        A, B = self.poly[:-1], self.poly[1:]
        D = B - A
        t = np.clip(np.einsum("ij,ij->i", y - A, D) / np.maximum(np.einsum("ij,ij->i", D, D), 1e-300), 0.0, 1.0)
        X = A + D * t[:, None]
        d = np.linalg.norm(X - y, axis=1)
        k = int(np.argmin(d))
        s = float(self.stations[k] + t[k] * (self.stations[k + 1] - self.stations[k]))
        if (k == 0 and t[k] <= 0.0) or (k == len(D) - 1 and t[k] >= 1.0):
            # beyond an end: signed along the chain's end direction
            v, tg = (self.poly[0], _unit(self.poly[1] - self.poly[0])) if k == 0 else \
                    (self.poly[-1], _unit(self.poly[-1] - self.poly[-2]))
            s = float((y - v) @ tg) + (0.0 if k == 0 else self.length)
        return s, float(d[k])


def merged_body(W, b, sel, size):
    """(b with the tangent seams that meet the picked edges' vertices removed
    where their faces are pieces of one surface (an exact merge), the picked
    edges on it) -- (b, sel) when none can go. A seam that ends at a cap's
    vertex would otherwise run next to the cap's side."""
    import mergefaces
    allv = [p for e in sel for p in _ends(e)]
    # the chain's two ends: the points only one picked edge reaches
    tips = np.array([p for p in allv if sum(float(np.linalg.norm(p - q)) <= 1e-5 * size for q in allv) == 1])

    def seams_at(verts):
        out = []
        if not len(verts):
            return out
        for e in b.edges():
            if any(e == x for x in sel) or len(e.faces()) != 2:
                continue
            if min(float(np.linalg.norm(verts - p, axis=1).min()) for p in _ends(e)) > 1e-5 * size:
                continue
            if W._edge_max_bend(e) >= W.TANGENT_DEG:
                continue
            m = W._edge_mid(e)
            if m is not None:
                out.append([float(c) for c in m])
        return out
    merged = None
    # all the seams at the chain's vertices, else (one that can't go spoils the merge) those at its ends
    for seams in (seams_at(np.array(allv)), seams_at(tips)):
        if not seams:
            continue
        try:
            merged, _ = mergefaces.merge(W.sm, b.copy(), picked=seams, vertices=False)
            if merged is not None:
                try:
                    for e in merged.edges():
                        W.ext.curve_cvs(e.curve())
                except ValueError:
                    merged = W.sm.turn_to_nurbs(merged)
        except Exception:
            merged = None
        if merged is not None:
            break
    if merged is None:
        return b, sel
    segs = []
    for e in sel:
        Pp = np.array(W._edge_poly(e, 200), float)
        segs.append((Pp[:-1], Pp[1:] - Pp[:-1]))

    def off(p):
        best = np.inf
        for A, D in segs:
            t = np.clip(np.einsum("ij,ij->i", p - A, D) / np.maximum(np.einsum("ij,ij->i", D, D), 1e-300), 0.0, 1.0)
            best = min(best, float(np.linalg.norm(A + D * t[:, None] - p, axis=1).min()))
        return best
    chain = [e for e in merged.edges()
             if len(e.faces()) == 2 and all(off(np.array(p, float)) <= 1e-4 * size for p in W._edge_poly(e, 7)[1:-1])]
    if not chain:
        return b, sel
    return merged, chain


# ---------------------------------------------------------------------------
# The fillet strip
# ---------------------------------------------------------------------------

def ease(t):
    """0 at t = 0 rising to 1 at t = 1, with no slope or curvature jump there (1 - (1 - t)^3)."""
    t = min(max(float(t), 0.0), 1.0)
    return 1.0 - (1.0 - t) ** 3


class Build:
    """One partial fillet: L the chain, r the radius, ends (start, end) in ENDS."""

    def __init__(self, W, L, r, ends, setback=None):
        self.W, self.L, self.r = W, L, float(r)
        self.ends = tuple(ends)
        self.size = L.size
        self.tol = L.tol
        self.setback = setback

    # -- the sides as surfaces the ball rolls on ----------------------------

    def side_brep(self, ids, dist):
        W, b = self.W, self.L.b
        part = b.copy()
        W.ext.delete_faces(part, [f for j, f in enumerate(part.faces()) if j not in ids])
        if dist <= 0:
            return part
        ss = []
        for f in part.faces():
            c = W._surface_continued(f.surface(), dist, self.tol)
            ss.append(c if c is not None else W._surface_copy(f.surface()))
        W.ext.replace_face_surfaces_keep_uv(part, ss)
        return part

    def law_lengths(self):
        """(taper length at the start, at the end): 0 for a cap; run-out over the end edge
        (half the pick when it is one edge); set back by the setback distance."""
        L, out = self.L, []
        for k, kind in enumerate(self.ends):
            if kind == "CAP":
                out.append(0.0)
            elif kind == "RUNOUT":
                e_len = float(L.vert_st[1] - L.vert_st[0]) if k == 0 else float(L.vert_st[-1] - L.vert_st[-2])
                out.append(e_len)
            else:
                d = self.setback if self.setback else 3.0 * self.r
                out.append(float(d))
        a, c = out
        if a + c > L.length:                # (one edge run out at both ends: half of it each)
            k = L.length / (a + c)
            a, c = a * k, c * k
        return a, c

    def strip(self):
        """The fillet surface along the whole pick, u from verts[0] to verts[-1]: exact
        rolling-ball sections, the radius following the ends' law (full, or eased down to
        nothing at a Run-out / Set Back end)."""
        import secfillet
        W, L, r = self.W, self.L, self.r
        sm = W.sm
        a, c = self.law_lengths()
        self.taper = (a, c)
        curves = [W._EdgeCurve(e) for e in L.sel]
        # the crossing as secfillet will walk it, to give the law its direction
        cr = secfillet.Crossing(secfillet.chains(list(curves), 1e-5 * self.size)[0])
        flip = float(np.linalg.norm(cr.at(0.0)[0] - L.verts[0])) > float(np.linalg.norm(cr.at(0.0)[0] - L.verts[-1]))
        Ltot = cr.length

        def law(s):
            x = (1.0 - s if flip else s) * Ltot              # station from verts[0]
            k = 1.0
            if a > 0 and x < a:
                k = ease(x / a)
            if c > 0 and Ltot - x < c:
                k = min(k, ease((Ltot - x) / c))
            return r * k
        last = None
        # the sides as they are (the feet stay on the faces beside the pick), else their surfaces
        # continued past their edges (a ball touching just past a face's edge): a merged face's
        # continuation can mislead the ball's Newton steps, so plain first
        for cont in (0.0, 4.0 * r):
            A, B = self.side_brep(L.P, cont), self.side_brep(L.Q, cont)
            try:
                fb, info = secfillet.build(sm, A, B, None, None, r, r, shape="CIRCULAR", curves=curves,
                                           on_faces=(W._FaceSet(A.faces()), W._FaceSet(B.faces())), law=law)
                break
            except RuntimeError as exc:
                last = exc
        else:
            raise NoFit(str(last))
        self.A, self.B = A, B
        self.info = info
        S = fb.faces()[0].surface()
        (u0, u1), (v0, v1) = S.u_domain(), S.v_domain()
        p0 = np.array(S.evaluate(u0, 0.5 * (v0 + v1)), float)
        p1 = np.array(S.evaluate(u1, 0.5 * (v0 + v1)), float)
        if np.linalg.norm(p0 - L.verts[0]) > np.linalg.norm(p1 - L.verts[0]):
            S = _reversed_u(W, S)
        self.S = S
        return S

    # -- splitting a SETBACK strip into fillet + bridge -----------------------

    def u_at_station(self, S, x):
        """u of S whose section passes station x of the chain (bisection on the iso's middle)."""
        (u0, u1), (v0, v1) = S.u_domain(), S.v_domain()
        lo, hi = u0, u1
        for _ in range(60):
            m = 0.5 * (lo + hi)
            q = np.array(S.evaluate(m, v0), float)
            q2 = np.array(S.evaluate(m, v1), float)
            s = 0.5 * (self.L.station(q)[0] + self.L.station(q2)[0])
            if s < x:
                lo = m
            else:
                hi = m
        return 0.5 * (lo + hi)


def _reversed_u(W, S):
    d = W.ext.surface_cvs(S)
    nu, nv = d["count_u"], d["count_v"]
    P = np.array(d["points"], float).reshape(nu, nv, 3)[::-1]
    w = d.get("weights")
    w = np.array(w, float).reshape(nu, nv)[::-1] if w else None
    K = [float(k) for k in d["knots_u"]]
    a, b = K[0], K[-1]
    K = [a + b - k for k in reversed(K)]
    return W.ext.surface_from_cvs(int(d["degree_u"]), int(d["degree_v"]), [tuple(map(float, q)) for q in P.reshape(-1, 3)],
                                  K, [float(k) for k in d["knots_v"]],
                                  [float(x) for x in w.reshape(-1)] if w is not None else None)


# ---------------------------------------------------------------------------
# Cuts in the faces beside the pick
# ---------------------------------------------------------------------------

def _closest_on(face, q):
    p, d = face.closest_point(tuple(map(float, q)))[:2]
    return np.array([p.x, p.y, p.z] if hasattr(p, "x") else p, float), float(d)


def plane_curve(W, S, p, v, n, tol, n_pts=9):
    """The curve where the plane (through v, normal n) meets the surface S, from p to v (both
    on it): points by Newton in (u, v) at even steps of the chord p -> v, interpolated; more
    points until it stays on S within tol."""
    import secfillet
    sm = W.sm
    e = v - p
    ln = float(np.linalg.norm(e)) or 1.0
    e = e / ln
    (u0, u1), (v0, v1) = S.u_domain(), S.v_domain()
    last = None
    for n_pts in (n_pts, 17, 33):
        pts = [p]
        uv = None
        for t in np.linspace(0.0, 1.0, n_pts)[1:-1]:
            g = p + t * ln * e
            if uv is None:
                _, uvs, _ = sm.surface_closest_point(S, tuple(map(float, g)))
                uv = np.array(secfillet._uv(S, uvs[0]), float)
            for _ in range(40):
                q, su, sv = (np.array(x, float) for x in S.derivatives(float(uv[0]), float(uv[1])))
                F = np.array([(q - v) @ n, (q - p) @ e - t * ln])
                if float(np.abs(F).max()) <= 1e-13 * ln:
                    break
                J = np.array([[su @ n, sv @ n], [su @ e, sv @ e]])
                try:
                    d = np.linalg.solve(J, -F)
                except np.linalg.LinAlgError:
                    raise NoFit("a cap's side runs along the face")
                uv = np.array([min(max(uv[0] + d[0], u0), u1), min(max(uv[1] + d[1], v0), v1)])
            if float(np.abs(F).max()) > 1e-9 * ln:
                raise NoFit("a cap's side leaves the face")
            pts.append(q)
        pts.append(v)
        c = sm.create_curve_interp_points([tuple(map(float, x)) for x in pts])
        c0, c1 = c.parameter_range()
        worst = max(sm.surface_closest_point(S, tuple(map(float, c.evaluate(float(t)))))[2]
                    for t in np.linspace(c0, c1, 4 * n_pts + 1))
        last = c
        if worst <= tol:
            return c
    return last


def _min_on(f, a, b, it=60):
    """Golden-section minimum of f on [a, b]: (t, f(t))."""
    k = 0.5 * (3.0 - 5.0 ** 0.5)
    for _ in range(it):
        x1, x2 = a + k * (b - a), b - k * (b - a)
        if f(x1) < f(x2):
            b = x2
        else:
            a = x1
    t = 0.5 * (a + b)
    return t, f(t)


def crossings(c, edges, tol, n=120):
    """[(t on c, point, edge)] where the curve c crosses one of the edges (not at c's own ends)."""
    t0, t1 = c.parameter_range()
    T = np.linspace(t0, t1, n + 1)
    Pc = [np.array(c.evaluate(float(t)), float) for t in T]
    ends = (Pc[0], Pc[-1])
    out = []
    for e in edges:
        try:
            lo, hi = (np.array(x, float) for x in e.bounding_box())
        except Exception:
            lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
        dist = lambda t: float(e.closest_point(tuple(map(float, c.evaluate(float(t)))))[2])
        D = []
        for P_ in Pc:
            box = float(np.linalg.norm(np.maximum(np.maximum(lo - P_, P_ - hi), 0.0)))
            D.append(box if box > 1e3 * tol else float(e.closest_point(tuple(map(float, P_)))[2]))
        for k in range(len(T)):
            if D[k] > 50 * tol + 2.0 * float(np.linalg.norm(Pc[min(k + 1, n)] - Pc[max(k - 1, 0)])):
                continue
            if (k > 0 and D[k - 1] < D[k]) or (k < n and D[k + 1] < D[k]):
                continue                           # not a local minimum
            t, d = _min_on(dist, T[max(k - 1, 0)], T[min(k + 1, n)])
            if d > 10 * tol:
                continue
            q = np.array(c.evaluate(float(t)), float)
            if min(float(np.linalg.norm(q - x)) for x in ends) <= 100 * tol:
                continue                           # (the curve's own end on an edge: a vertex)
            if any(e2 == e and abs(t2 - t) <= 1e-6 * (t1 - t0) for t2, _, e2 in out):
                continue
            out.append((float(t), q, e))
    out.sort(key=lambda x: x[0])
    return out


class Faces:
    """The faces of one side re-trimmed: cut along the curves cuts (rails, a cap's side) and
    the part between them and the picked edges dropped."""

    def __init__(self, W, L, ids, profile):
        self.W, self.L, self.ids = W, L, list(ids)
        self.tol = 1e-6 * L.size
        self.profile = profile                  # (stations, rail distances) along the side's rail

    def dropped(self, y):
        """Is the point y (on a face of this side) under the fillet?"""
        s, d = self.L.station(y)
        if not 0.0 < s < self.L.length:
            return False
        st, dr = self.profile
        return d < float(np.interp(s, st, dr)) * (1.0 - 1e-3)

    def build(self, cuts):
        """({face index: [[curves]]} new outlines, [face indices gone]) for the cut curves cuts."""
        W, L, tol = self.W, self.L, self.tol
        faces = [L.faces[i] for i in self.ids]
        is_sel = lambda e: any(e == x for x in L.sel)
        edges, seen = [], []
        for f in faces:
            for e in f.edges():
                if not is_sel(e) and not any(e == x for x in seen):
                    seen.append(e)
                    edges.append(e)
        # each cut split where it crosses an edge, its pieces given to the faces they lie on
        pieces = {}                               # face index -> [curve]
        at_edge = []                              # (edge, point) where the edge is cut
        for c in cuts:
            xs = crossings(c, edges, tol)
            t0, t1 = c.parameter_range()
            ts = [t0] + [t for t, _, _ in xs] + [t1]
            qs = [np.array(c.evaluate(float(t0)), float)] + [q for _, q, _ in xs] + [np.array(c.evaluate(float(t1)), float)]
            for _, q, e in xs:
                at_edge.append((e, q))
            for k in range(len(ts) - 1):
                if ts[k + 1] - ts[k] <= 1e-9 * (t1 - t0):
                    continue
                piece = W._xf_piece(c, qs[k], qs[k + 1]) if (k > 0 or k < len(ts) - 2) else c
                m = np.array(c.evaluate(float(0.5 * (ts[k] + ts[k + 1]))), float)
                d, i = min((_closest_on(L.faces[i], m)[1], i) for i in self.ids)
                if d > 1e3 * tol:
                    raise NoFit("a fillet rail leaves the faces beside the edge")
                pieces.setdefault(i, []).append(piece)
        out, gone = {}, []
        touched = set(pieces) | {i for i in self.ids if any(is_sel(e) for e in L.faces[i].edges())}
        for i in sorted(touched):
            f = L.faces[i]
            keep = list(pieces.get(i, []))
            for loop in f.boundary_loops():
                for e, _ in loop:
                    if is_sel(e):
                        continue
                    qs = [q for x, q in at_edge if x == e]
                    if e.length() <= tol:
                        continue
                    ta, tb = e.parameter_range()
                    pts = sorted(qs, key=lambda q: W._xf_param(e.curve(), q))
                    bounds = [_pt(e, ta)] + pts + [_pt(e, tb)]
                    for a, b in zip(bounds, bounds[1:]):
                        if float(np.linalg.norm(a - b)) <= 10 * tol:
                            continue
                        ca = W._xf_param(e.curve(), a)
                        cb = W._xf_param(e.curve(), b)
                        m = np.array(e.curve().evaluate(0.5 * (ca + cb)), float)
                        if self.dropped(m):
                            continue
                        keep.append(W._edge_copy(e) if not qs else W._xf_piece(W._edge_copy(e), a, b))
            if not keep:
                gone.append(i)
                continue
            import rimfillet
            try:
                out[i] = rimfillet._rings(W, keep, 1e-5 * L.size)
            except rimfillet.NoFit:
                raise NoFit("a face's new outline does not close")
        return out, gone


def _iso(W, S, at_v1):
    """The iso v = v0 / v1 of S (a rail)."""
    return W._boundary_iso(S, True, at_v1)


def _u_iso(W, S, at_u1):
    """The section at u0 / u1 of S."""
    return W._boundary_iso(S, False, at_u1)


def _profile(L, curves, n=300):
    """(stations, distances from the chain) along the rail curves, by station."""
    st, dd = [], []
    for c in curves:
        t0, t1 = c.parameter_range()
        for t in np.linspace(t0, t1, n):
            s, d = L.station(np.array(c.evaluate(float(t)), float))
            st.append(s)
            dd.append(d)
    o = np.argsort(st)
    return np.array(st)[o], np.array(dd)[o]


def _circle(a, b, c):
    """(centre, radius) of the circle through three points."""
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = float(n @ n)
    if nn <= 1e-300:
        return a, 0.0
    x = (np.cross(n, ab) * float(ac @ ac) + np.cross(ac, n) * float(ab @ ab)) / (2.0 * nn)
    return a + x, float(np.linalg.norm(x))


def check_ball(B, S, vP, vQ, n=33):
    """Refuse a fillet whose ball is too large for the body (NoFit): along the strip its
    rails must run on without turning back (a fold: a radius larger than the edge's bend
    allows), and no ball may cut into a face other than those of the two sides."""
    L, r = B.L, B.r
    (u0, u1), _ = S.u_domain(), None
    for v in (vP, vQ):
        st = [L.station(np.array(S.evaluate(float(u), v), float))[0] for u in np.linspace(u0, u1, 8 * n + 1)]
        if float(np.min(np.diff(st))) < -1e-4 * max(r, 1e-12):
            raise NoFit("the fillet folds over where the edge bends")
    others = [f for i, f in enumerate(L.faces) if i not in L.P and i not in L.Q]
    boxes = [tuple(np.array(x, float) for x in f.bounding_box()) for f in others]
    for u in np.linspace(u0, u1, n)[1:-1]:
        a, m, b = (np.array(S.evaluate(float(u), v), float) for v in (vP, 0.5 * (vP + vQ), vQ))
        c, rho = _circle(a, m, b)
        if rho <= 1e-6 * r:
            continue
        for f, (lo, hi) in zip(others, boxes):
            if float(np.linalg.norm(np.maximum(np.maximum(lo - c, c - hi), 0.0))) >= rho:
                continue
            if _closest_on(f, c)[1] < rho * (1.0 - 1e-3):
                raise NoFit("the ball cuts into the body")


def assemble(B):
    """The body with the partial fillet B in place: (brep, info)."""
    W, L, r = B.W, B.L, B.r
    sm, ext = W.sm, W.ext
    tol, size = L.tol, L.size
    S = B.strip()
    (u0, u1), (v0, v1) = S.u_domain(), S.v_domain()
    um = 0.5 * (u0 + u1)
    dP = lambda q: min(_closest_on(L.faces[i], q)[1] for i in L.P)
    p_at_v0 = dP(np.array(S.evaluate(um, v0), float)) <= dP(np.array(S.evaluate(um, v1), float))
    vP, vQ = (v0, v1) if p_at_v0 else (v1, v0)
    check_ball(B, S, vP, vQ)
    # the fillet's faces: one strip, or (Set Back) bridge | fillet | bridge
    pieces = [(S, "fillet")]
    a, c = B.taper
    if "SETBACK" in B.ends:
        cuts_u = [u0]
        if B.ends[0] == "SETBACK" and a > 0:
            cuts_u.append(B.u_at_station(S, a))
        if B.ends[1] == "SETBACK" and c > 0:
            cuts_u.append(B.u_at_station(S, L.length - c))
        cuts_u.append(u1)
        if len(cuts_u) == 4 and cuts_u[2] - cuts_u[1] <= 1e-6 * (u1 - u0):
            del cuts_u[2]                     # the two bridges meet: no stretch of full radius between
        pieces = []
        for k in range(len(cuts_u) - 1):
            Sk = W._surface_piece(S, False, cuts_u[k], cuts_u[k + 1])
            kind = "fillet"
            if (k == 0 and B.ends[0] == "SETBACK" and a > 0) or \
                    (k == len(cuts_u) - 2 and B.ends[1] == "SETBACK" and c > 0):
                kind = "bridge"
            pieces.append((Sk, kind))
    rails = {"P": [], "Q": []}
    for Sk, _ in pieces:
        rails["P"].append(_iso(W, Sk, vP == v1))
        rails["Q"].append(_iso(W, Sk, vQ == v1))
    caps = []
    for k, kind in enumerate(B.ends):
        if kind != "CAP":
            continue
        u_end = u0 if k == 0 else u1
        V = L.verts[0] if k == 0 else L.verts[-1]
        pa = np.array(S.evaluate(u_end, vP), float)
        pb = np.array(S.evaluate(u_end, vQ), float)
        n = _unit(np.cross(pa - V, pb - V))
        sides = []
        for side, p in (("P", pa), ("Q", pb)):
            ids = L.P if side == "P" else L.Q
            fi = min(ids, key=lambda i: _closest_on(L.faces[i], p)[1])
            cv = plane_curve(W, L.faces[fi].surface(), p, V, n, 10 * tol)
            rails[side].append(cv)
            sides.append(cv)
        caps.append((_u_iso(W, S, k == 1), sides[0], sides[1]))
    outlines, gone = {}, []
    for side, ids in (("P", L.P), ("Q", L.Q)):
        prof = _profile(L, rails[side][:len(pieces)])
        o, g = Faces(W, L, ids, prof).build(rails[side])
        outlines.update(o)
        gone += g
    built = []
    for i, ls in outlines.items():
        srf = ext.surface_from_cvs(*W._srf_tuple(ext.surface_cvs(L.faces[i].surface())))
        flat = [ext.curve_from_cvs(*W._cv_tuple(ext.curve_cvs(x))) for l in ls for x in l]
        try:
            built.append(ext.trim_surface_with_3d_curves_tol(srf, [len(l) for l in ls], flat, 10 * tol, 10 * tol))
        except RuntimeError:
            if not L.faces[i].surface().is_planar():
                raise NoFit("a face beside the fillet could not be trimmed again")
            built.append(sm.create_planar_faces(flat))
    for Sk, _ in pieces:
        built.append(ext.brep_from_surface(ext.surface_from_cvs(*W._srf_tuple(ext.surface_cvs(Sk)))))
    for arc, ca, cb in caps:
        cv = [ext.curve_from_cvs(*W._cv_tuple(ext.curve_cvs(x))) for x in (arc, ca, cb)]
        try:
            built.append(sm.create_planar_faces(cv))
        except Exception as exc:
            raise NoFit(f"the cap could not be made ({exc})")
    out = L.b.copy()
    of = list(out.faces())
    drop = sorted(set(outlines) | set(gone))
    keep_pt = [np.array(of[k].interior_point(), float) for k in range(len(of)) if k not in drop]
    ext.delete_faces(out, [of[k] for k in drop])
    for x in built:
        ext.append_brep(out, x)
    was = sum(1 for e in L.b.edges() if len(e.faces()) < 2)
    solid = W._is_solid(L.b)
    for k in (10, 30, 100):
        res = sm.stitch_advanced(out.copy(), k * tol, squeeze_small_edges=False, making_manifold_solid=solid)[0]
        if sum(1 for e in res.edges() if len(e.faces()) < 2) == was:
            break
    out = res
    if keep_pt:
        try:
            sm.unify_normals(out, W._face_at(out, keep_pt[0]), 100)
        except Exception:
            pass
    open_now = sum(1 for e in out.edges() if len(e.faces()) < 2)
    if (solid and not W._is_solid(out)) or open_now != was:
        raise NoFit(f"the fillet's pieces do not close ({open_now - was} open edges)")
    return out, {"ends": list(B.ends), "taper": list(B.taper), "sections": B.info.get("sections"),
                 "faces": len(pieces) + len(caps), "bridges": sum(1 for _, k in pieces if k == "bridge"),
                 "caps": len(caps), "rows": [ext.surface_cvs(Sk)["count_u"] for Sk, _ in pieces]}
