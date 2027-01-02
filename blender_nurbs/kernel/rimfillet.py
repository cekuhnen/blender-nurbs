"""Exact rolling-ball fillet of a closed rim: one face on one side (a cut's
flat face), many patches joined by tangent seams on the other (a SubD to BREP
body, joined lofts).

The kernel's edge fillet fails there (SM_ERR 1001) on many radii that fit: on
two SubD bodies cut by a plane from 0.2-0.6 % of their size on, while the ball
rolls on without folding up to 0.35-0.6 % and, mitred, up to 1.5-3 %. And what
it makes below that is only fitted: kinks of 4-37 deg along its rails.

Here the ball's contact line on the patches is traced in each patch's own
(u, v): the curve where the patch's point w + r n(w) lies at distance r from
the one face. That curve is regular also where the ball's centre turns back.
One strip of exact arcs per patch crossed (the strips at a seam share its
arc); where the rail on the one face crosses itself the fold between is cut
off and the two sides meet in a mitre, which runs from that crossing down into
the fillet and ends where the fold does. The patches are cut along the strips'
own edges, patches wholly above the contact line go.

Pure numpy + the kernel module (no bpy): imported by worker.py."""

import copy
import math

import numpy as np

SMOOTH_DEG = 0.5            # a seam the contact line may cross


class NoFit(RuntimeError):
    """The ball of this radius does not roll round this rim (too large)."""


class NotARim(RuntimeError):
    """Not the kind of chain this module fillets."""


def _pt(e, t):
    return np.array(e.point_at(float(t)), float)


def _unit(x):
    return x / (np.linalg.norm(x) or 1.0)


# Single points and vectors: plain numbers. A kernel evaluation takes 0.2-0.4 us, np.cross alone 7 us.

def _cross3(a, b):
    ax, ay, az = a
    bx, by, bz = b
    return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx


def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _zero(f, a, b, fa, fb, xtol, ftol=0.0):
    """Where f, of different signs at a and b (values fa, fb), changes its sign between them: to xtol, or
    |f| <= ftol. Chandrupatla's method: inverse quadratic steps where they are safe, else halving."""
    c, fc, t = a, fa, 0.5
    for _ in range(100):
        x = a + t * (b - a)
        fx = f(x)
        if (fx > 0) == (fa > 0):
            c, fc = a, fa
        else:
            c, b, fc, fb = b, a, fb, fa
        a, fa = x, fx
        m, fm = (a, fa) if abs(fa) < abs(fb) else (b, fb)
        w = abs(b - a)
        if abs(fm) <= ftol or w <= xtol:
            return m
        tl = 0.5 * xtol / w
        xi, ph = (a - b) / (c - b), (fa - fb) / (fc - fb)
        if ph * ph < xi and (1.0 - ph) ** 2 < 1.0 - xi:
            t = fa / (fb - fa) * fc / (fb - fc) + (c - a) / (b - a) * fa / (fc - fa) * fb / (fc - fb)
        else:
            t = 0.5
        t = min(max(t, tl), 1.0 - tl)
    return m


class _Wall:
    """One patch: its point and unit normal on the ball's side at (u, v)."""

    def __init__(self, W, face, side):
        self.face, self.S = face, face.surface()
        self.du, self.dv = self.S.u_domain(), self.S.v_domain()
        self.sign = side * W._surface_sign(face)
        self.sm = W.sm

    def clamp(self, uv):
        return np.array([min(max(uv[0], self.du[0]), self.du[1]), min(max(uv[1], self.dv[0]), self.dv[1])])

    def raw(self, u, v):
        """(point, d/du, d/dv, unit normal) as plain numbers"""
        p, su, sv = self.S.derivatives(u, v)
        x, y, z = _cross3(su, sv)
        k = self.sign / (math.sqrt(x * x + y * y + z * z) or 1.0)
        return p, su, sv, (x * k, y * k, z * k)

    def frame(self, uv):
        p, su, sv, n = self.raw(float(uv[0]), float(uv[1]))
        return np.array(p), np.array(su), np.array(sv), np.array(n)

    def foot(self, q):
        x, y, z = q = tuple(map(float, q))
        _, uvs, _ = self.sm.surface_closest_point(self.S, q)
        (u0, u1), (v0, v1) = self.du, self.dv
        uv = uvs[0]
        u, v = (uv.x, uv.y) if hasattr(uv, "x") else (uv[0], uv[1])
        u, v = min(max(u, u0), u1), min(max(v, v0), v1)
        tiny = 1e-14 * max(u1 - u0, v1 - v0)
        for _ in range(4):                     # polished: the kernel's foot is ~1e-4 exact in uv
            p, su, sv = self.S.derivatives(u, v)
            d = x - p[0], y - p[1], z - p[2]
            e, f, g, a, b = _dot3(su, su), _dot3(su, sv), _dot3(sv, sv), _dot3(su, d), _dot3(sv, d)
            det = e * g - f * f
            if det > 1e-10 * e * g:
                a, b = (g * a - f * b) / det, (e * b - f * a) / det
            else:                              # (d/du, d/dv all but parallel)
                a, b = map(float, np.linalg.lstsq(np.stack([su, sv], 1), np.array(d), rcond=None)[0])
            u, v = min(max(u + a, u0), u1), min(max(v + b, v0), v1)
            if max(abs(a), abs(b)) < tiny:
                break
        return np.array([u, v])


class _Eased(_Wall):
    """A patch whose normal is turned a little, evenly from one end of the contact line to the other, to
    the shared normals of the seams there (a seam is only tangent to ~0.1 deg: r times that is many
    tolerances, and a fillet jumping by it at the seam would fold over itself)."""

    def __init__(self, w, ua, da, ub, db):
        self.__dict__.update(w.__dict__)
        d = np.array(ub, float) - np.array(ua, float)
        self.ua, self.da, self.db = [[float(x) for x in q] for q in (ua, da, db)]
        self.way = [float(x) for x in d / max(float(d @ d), 1e-300)]

    def raw(self, u, v):
        p, su, sv, n = _Wall.raw(self, u, v)
        f = min(max((u - self.ua[0]) * self.way[0] + (v - self.ua[1]) * self.way[1], -0.5), 1.5)
        g = 1.0 - f
        x, y, z = (n[k] + g * self.da[k] + f * self.db[k] for k in range(3))
        k = 1.0 / (math.sqrt(x * x + y * y + z * z) or 1.0)
        return p, su, sv, (x * k, y * k, z * k)


class Cross:
    """Where the contact line crosses a patch edge."""

    def __init__(self, edge, t, p, n):
        self.edge, self.t, self.p, self.n = edge, t, p, n


class Rim:
    """The ball of radius r rolling round the closed chain sel of b."""

    def __init__(self, W, b, sel, size):
        self.W, self.b, self.size = W, b, size
        self.tol = 1e-6 * size
        self.sel = list(sel)
        self.faces = list(b.faces())
        self._keys = [W._face_key(f) for f in self.faces]
        if len(self.sel) < 2:
            raise NotARim("one edge")
        f0 = [self.idx(f) for f in self.sel[0].faces()]
        shared = [i for i in f0 if all(any(i == self.idx(f) for f in e.faces()) for e in self.sel)]
        if len(shared) != 1 or any(len(e.faces()) != 2 for e in self.sel):
            raise NotARim("no one face along the whole rim")
        self.ia = shared[0]
        self.order()
        kinds = {W._featregion().edge_kind(e, size, W.sm) for e in self.sel}
        if len(kinds) != 1 or not kinds <= {"convex", "concave"}:
            raise NotARim("a rim partly convex, partly concave")
        self.side = -1.0 if kinds == {"convex"} else 1.0
        self.A = _Wall(W, self.faces[self.ia], self.side)
        self.flat = self.A.S.is_planar()
        if self.flat:
            p, _, _, n = self.A.frame((0.5 * sum(self.A.du), 0.5 * sum(self.A.dv)))
            self.a0, self.an = p, n
            self.plane = [float(x) for x in (*n, n @ p)]
        self.walls = {}
        self.edges = {}             # _edge id -> (edge, [face indices])
        self.found = {}             # (face index, radius) -> its crossings

    def idx(self, f):
        return self._keys.index(self.W._face_key(f))

    def wall(self, i):
        if i not in self.walls:
            self.walls[i] = _Wall(self.W, self.faces[i], self.side)
        return self.walls[i]

    def order(self):
        """The chain must be one closed run."""
        es = self.W._chain_order(self.sel, 1e-5 * self.size)
        ends = [(_pt(e, e.parameter_range()[0]), _pt(e, e.parameter_range()[1])) for e in es]
        near = lambda p, q: float(np.linalg.norm(p - q)) <= 1e-5 * self.size
        for k in range(len(es)):
            a, c = ends[k], ends[(k + 1) % len(es)]
            if not any(near(p, q) for p in a for q in c):
                raise NotARim("the chain is not closed")
        self.sel = es

    # -- the ball ---------------------------------------------------------

    def a_foot(self, c):
        """(foot of c on the one face's surface, unit normal there on the ball's side)"""
        if self.flat:
            return c - ((c - self.a0) @ self.an) * self.an, self.an
        p, _, _, n = self.A.frame(self.A.foot(c))
        return p, n

    def gap(self, p, n, r):
        """(signed distance of the ball touching the wall at p from its place, its centre, top normal)"""
        c = p + r * n
        q, na = self.a_foot(c)
        return float((c - q) @ na) - r, c, na

    def value(self, w, uv, r):
        p, _, _, n = w.raw(float(uv[0]), float(uv[1]))
        if self.flat:
            a = self.plane
            return (p[0] + r * n[0]) * a[0] + (p[1] + r * n[1]) * a[1] + (p[2] + r * n[2]) * a[2] - a[3] - r
        return self.gap(np.array(p), np.array(n), r)[0]

    def grad(self, w, uv, r):
        h = np.array([1e-6 * (w.du[1] - w.du[0]), 1e-6 * (w.dv[1] - w.dv[0])])
        g = np.zeros(2)
        for k in range(2):
            a, b = np.array(uv, float), np.array(uv, float)
            a[k] -= h[k]
            b[k] += h[k]
            a, b = w.clamp(a), w.clamp(b)
            g[k] = (self.value(w, b, r) - self.value(w, a, r)) / (b[k] - a[k])
        return g

    def settle(self, w, uv, r):
        """uv moved square to the contact line onto it."""
        uv = w.clamp(uv)
        best = None
        for _ in range(25):
            f = self.value(w, uv, r)
            if best is None or abs(f) < best[0]:
                best = (abs(f), uv)
            if abs(f) <= 1e-12 * self.size:
                break
            p, su, sv, _n = w.frame(uv)
            g = self.grad(w, uv, r)
            G = np.array([[su @ su, su @ sv], [su @ sv, sv @ sv]])       # (the metric: shortest step in space)
            d = np.linalg.solve(G, g)
            uv = w.clamp(uv - d * f / max(float(g @ d), 1e-300))
        if best[0] > 1e-9 * self.size:
            raise NoFit("the ball loses the face beside the rim")
        return best[1]

    def direction(self, w, uv, r):
        """(unit step in space along the contact line, the same in uv)"""
        _, su, sv, _n = w.frame(uv)
        g = self.grad(w, uv, r)
        d = np.array([-g[1], g[0]])
        x = d[0] * su + d[1] * sv
        ln = float(np.linalg.norm(x)) or 1.0
        return x / ln, d / ln

    def crossings(self, i, r):
        """The contact line's crossings with face i's edges: [Cross] (the caller's own: share moves them)."""
        if (i, r) not in self.found:
            self.found[i, r] = self._crossings(i, r)
        return [copy.copy(x) for x in self.found[i, r]]

    def _crossings(self, i, r):
        w = self.wall(i)
        out = []
        for e in self.faces[i].edges():
            if any(e == x for x in self.sel):
                continue
            key = next((k for k in self.edges if k[0] == e and k[1] == i), None)
            if key is None:
                t0, t1 = e.parameter_range()
                T = np.linspace(t0, t1, 33)
                uv = [w.foot(_pt(e, t)) for t in T]
                F = [w.frame(x) for x in uv]
                key = _EdgeKey((e, i))
                self.edges[key] = (T, uv, [f[0] for f in F], [f[3] for f in F])
            T, uv, P, N = self.edges[key]
            val = [self.gap(p, n, r)[0] for p, n in zip(P, N)]
            for k in range(len(T) - 1):
                if (val[k] > 0) == (val[k + 1] > 0):
                    continue
                m = _zero(lambda t: self.value(w, w.foot(_pt(e, t)), r), float(T[k]), float(T[k + 1]), val[k], val[k + 1],
                          1e-14 * (T[-1] - T[0]), 1e-13 * self.size)
                x = w.foot(_pt(e, m))
                p, _, _, n = w.frame(x)
                out.append(Cross(e, float(m), p, n))
                out[-1].uv = x
        return out

    def trace(self, r):
        """The contact line round the rim: [(face index, entry Cross, exit Cross, [uv])]."""
        W = self.W
        start = None
        rim_pts = np.array([_pt(e, t) for e in self.sel for t in np.linspace(*e.parameter_range(), 9)])
        for e in self.sel:
            i = next(self.idx(f) for f in e.faces() if self.idx(f) != self.ia)
            ends = [_pt(e, t) for t in e.parameter_range()]
            for x in self.crossings(i, r):
                T0, T1 = x.edge.parameter_range()
                for v in ends:
                    for t in (T0, T1):
                        if np.linalg.norm(_pt(x.edge, t) - v) <= 1e-5 * self.size:
                            d = abs(x.t - t) / (T1 - T0) * x.edge.length()
                            if start is None or d < start[0]:
                                start = (d, i, x)
        if start is None:
            raise NoFit("the ball of this radius does not touch the patches beside the rim")
        _, i, x = start
        x0, out, node = x, [], x
        # the same crossing seen from the patches either side of its seam: a seam tangent only to
        # a tenth of a degree moves the ball by r times that, much more where the seam runs nearly
        # along the contact line (joined Loft Rails walls: 1.1e-5 at r = 0.02, 1.2e-5 of the size;
        # 3.8e-4 once the front rim is filleted). It only has to be the same crossing: share()
        # then settles both on one point, or refuses
        near = max(1e-5 * self.size, 0.05 * r)
        for _ in range(8 * len(self.faces)):
            uvs, y = self.march(i, x, r)
            if y.edge == x0.edge and float(np.linalg.norm(y.p - x0.p)) <= near:
                node_y = x0              # round: the first crossing again
            else:
                node_y = y
            out.append((i, node, node_y, uvs))
            fs = y.edge.faces()
            if len(fs) != 2:
                raise NoFit("the ball runs out over an open edge")
            j = next((self.idx(f) for f in fs if self.idx(f) != i), None)
            if j is None or j == self.ia:
                raise NoFit("the ball runs out over the rim")
            z = min(self.crossings(j, r), key=lambda q: np.linalg.norm(q.p - y.p), default=None)
            if z is None or np.linalg.norm(z.p - y.p) > near or \
                    float(np.degrees(np.arccos(np.clip(z.n @ y.n, -1, 1)))) > SMOOTH_DEG:
                raise NoFit("the ball reaches a sharp edge beside the rim")
            self.share(node_y, y.n, z.n, i, j, r)
            if node_y is x0:
                return out
            i, x, node = j, z, node_y
        raise NoFit("the ball does not come round")

    def share(self, x, ni, nj, i, j, r):
        """One normal, one arc at the crossing x for the patches i and j beside its seam: x moved along
        the edge to where the ball with the mean of both normals touches."""
        wi, wj = self.wall(i), self.wall(j)
        T0, T1 = x.edge.parameter_range()

        def at(t):
            p = _pt(x.edge, t)
            a, b = wi.foot(p), wj.foot(p)
            n = _unit(wi.frame(a)[3] + wj.frame(b)[3])
            return self.gap(p, n, r)[0], p, n, {i: a, j: b}
        t, h = x.t, 1e-6 * (T1 - T0)
        f = at(t)
        for _ in range(8):
            if abs(f[0]) <= 1e-12 * self.size:
                break
            g = (at(min(t + h, T1))[0] - at(max(t - h, T0))[0]) / (min(t + h, T1) - max(t - h, T0))
            t = min(max(t - f[0] / (g or 1e300), T0), T1)
            f = at(t)
        if abs(f[0]) > 1e-9 * self.size:
            raise NoFit("the ball loses the face beside the rim")
        x.t, x.p, x.n, x.on = float(t), f[1], f[2], f[3]

    def march(self, i, x, r):
        """From the crossing x through face i to the next one: ([uv], Cross)."""
        w, face = self.wall(i), self.faces[i]
        others = [y for y in self.crossings(i, r) if np.linalg.norm(y.p - x.p) > 1e-7 * self.size]
        if not others:
            raise NoFit("the contact line does not leave a patch")
        lens = [e.length() for e in face.edges()]
        h0 = min(0.04 * max(lens), 0.5 * r + 0.01 * max(lens))
        uv = np.array(x.uv, float)
        d3, d2 = self.direction(w, uv, r)
        # into the face
        h = 1e-3 * min(min(np.linalg.norm(y.p - x.p) for y in others), max(lens))
        off = []
        for s in (1.0, -1.0):
            q = x.p + s * h * d3
            off.append(face.closest_point(tuple(map(float, q)))[1])
        sg = 1.0 if off[0] <= off[1] else -1.0
        uvs, d_prev = [uv], sg * d3
        h = h0
        for _ in range(4000):
            p = w.frame(uv)[0]
            near = [(float(np.linalg.norm(y.p - p)), y) for y in others]
            near = [(d, y) for d, y in near if d <= 1.5 * h and float((y.p - p) @ d_prev) > 0.5 * d]
            if near:
                y = min(near, key=lambda q: q[0])[1]
                uvs.append(np.array(y.uv, float))
                return uvs, y
            d3, d2 = self.direction(w, uv, r)
            if float(d3 @ d_prev) < 0:
                d3, d2 = -d3, -d2
            nx = self.settle(w, uv + h * d2, r)
            dn, _ = self.direction(w, nx, r)
            if float(dn @ d3) < 0:
                dn = -dn
            if float(dn @ d3) < 0.97 and h > 1e-3 * h0:
                h *= 0.5
                continue
            if np.linalg.norm(w.frame(nx)[0] - p) < 0.05 * h:
                raise NoFit("the contact line runs off a patch")
            uv, d_prev = nx, dn
            uvs.append(uv)
            h = min(h * 1.5, h0)
        raise NoFit("the contact line does not leave a patch")


class _EdgeKey(tuple):
    """(edge, face index) as a dictionary key by identity (kernel edges do not hash alike)."""
    __hash__ = object.__hash__


class Strip:
    """The fillet over one patch, from crossing a to crossing b: its sections
    (nodes), their surface S, and the pieces it ends up as (just S, unless a
    fold's mitre runs through it)."""
    __slots__ = ("i", "a", "b", "wall", "nodes", "S", "pieces")


class Piece:
    """A four-sided surface: rail on the patch, top on the one face (None: the top lies on a mitre)."""
    __slots__ = ("S", "rail", "top")

    def __init__(self, W, S, full=True):
        self.S, self.rail = S, W._boundary_iso(S, True, False)
        self.top = W._boundary_iso(S, True, True) if full else None


def _row(rim, p, n, r, top=None):
    """(the exact arc, homogeneous rows, the patch's side first, of the ball touching the patch at p;
    n): up to the one face, or only to the point top on it."""
    import secfillet
    c = p + r * n
    P, w = secfillet.conic(c, p, rim.a_foot(c)[0] if top is None else top)
    return np.array([np.append(np.asarray(x, float) * k, k) for x, k in zip(P, w)]), n


def _skinned(sm, ext, nodes, between, r, tol):
    """(surface, nodes) through the sections nodes [(key, row)]; between(key a, key b) -> (key, row) is
    added halfway wherever the surface misses that section. A section whose angle to the ball's normal
    halving its gap did not halve is left as it is (the angle has a floor there: more sections only cost
    time); if the skin then cannot be finished, every section is held to the tolerance (a joined Loft
    Rails band: its strip ends keep needing sections, and the rounds run out first)."""
    known = {}                                 # (gap -> the section halfway: shared by both tries)
    try:
        return _skin(sm, ext, list(nodes), between, r, tol, known, True)
    except NoFit:
        return _skin(sm, ext, list(nodes), between, r, tol, known, False)


def _skin(sm, ext, nodes, between, r, tol, known, stall):
    import secfillet
    was = {}                                   # (gap -> its angle before it was halved)
    for _round in range(20):
        try:
            S = secfillet.skin(ext, None, [x[1][0] for x in nodes], 2, False)
        except (ValueError, RuntimeError):     # sections nearly half round (a grazing cut), too far apart
            S = None
        add, turned = [], _turned(S, nodes, 10.0 * tol) if S is not None else ()
        if S is not None:
            (u0, u1), t = S.u_domain(), _node_params(nodes)
            us = (u0 + (u1 - u0) * t / t[-1]).tolist()
            at = lambda k: (0.5 * (us[k] + us[k + 1]), us[k], us[k + 1])
        for k in sorted(turned) or range(len(nodes) - 1):       # (those first: they spoil their neighbours)
            key = (id(nodes[k][1]), id(nodes[k + 1][1]))
            if key not in known:
                known[key] = between(nodes[k][0], nodes[k + 1][0])
            if S is None or k in turned:
                add.append((k + 1, known[key]))
                continue
            off, turn = _miss(sm, S, *known[key][1], r, tol, at=at(k))
            if max(off, turn) <= 1.0:
                continue
            if stall and off <= 0.2:
                if turn > 0.5 * was.get(key, 1e300):
                    continue                   # on the surface, and halving the gap did not turn it: at a mitre's
                new = id(known[key][1])        # edge, where the ball's path all but stands still, nothing does
                was[key[0], new] = was[new, key[1]] = turn
            add.append((k + 1, known[key]))
        if not add or len(nodes) + len(add) > 120:
            break
        for k, x in reversed(add):
            nodes.insert(k, x)
    if S is None or add and not all(_holds(sm, S, *x[1], r, tol, 10.0, (0.0,), at(k - 1)) for k, x in add):
        raise NoFit("the fillet's sections could not be joined")
    return S, nodes


def _turned(S, nodes, tol):
    """{k}: the gaps between sections k, k + 1 where an edge of S runs back over itself (sections far
    apart on the patch with all but one end, where the ball's path nearly stands still)."""
    (u0, u1), (v0, v1) = S.u_domain(), S.v_domain()
    us, out = np.clip(u0 + (u1 - u0) * _node_params(nodes), u0, u1), set()
    for k in range(len(nodes) - 1):
        for v in (v0, v1):
            Q = np.array([S.evaluate(float(u), v) for u in np.clip(np.linspace(us[k], us[k + 1], 7), u0, u1)], float)
            d = Q[-1] - Q[0]
            x = np.diff(Q, axis=0) @ (d / (np.linalg.norm(d) or 1.0))
            if x.min() < -tol or np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() > 1.5 * np.linalg.norm(d) + 2.0 * tol:
                out.add(k)
    return out


def _strip(rim, i, a, b, uvs, r, tol):
    """The strip of exact sections over patch i."""
    W, w = rim.W, rim.wall(i)
    ua, ub = a.on[i], b.on[i]
    w = _Eased(w, ua, a.n - w.frame(ua)[3], ub, b.n - w.frame(ub)[3])
    uvs = [ua] + list(uvs[1:-1]) + [ub]
    P = np.array([w.frame(x)[0] for x in uvs])
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    inner = sorted({int(np.argmin(np.abs(d - f * d[-1]))) for f in (0.2, 0.4, 0.6, 0.8)} - {0, len(uvs) - 1})
    sec = lambda uv: _row(rim, *(w.frame(uv)[k] for k in (0, 3)), r)
    for k in inner:
        uvs[k] = rim.settle(w, uvs[k], r)
    nodes = [(uvs[0], _row(rim, a.p, a.n, r))] + [(uvs[k], sec(uvs[k])) for k in inner] + \
            [(uvs[-1], _row(rim, b.p, b.n, r))]

    def between(x, y):
        uv = rim.settle(w, 0.5 * (x + y), r)
        return uv, sec(uv)
    s = Strip()
    s.i, s.a, s.b, s.wall = i, a, b, w
    s.S, s.nodes = _skinned(W.sm, W.ext, nodes, between, r, tol)
    s.pieces = [Piece(W, s.S)]
    return s


def _foot_near(S, q, u, v, lo, hi):
    """(distance, d/du, d/dv) at the foot of q on S next to (u, v), u kept in lo .. hi."""
    v0, v1 = S.v_domain()
    for k in range(9):
        p, su, sv = S.derivatives(u, v)
        d = q[0] - p[0], q[1] - p[1], q[2] - p[2]
        e, f, g, a, b = _dot3(su, su), _dot3(su, sv), _dot3(sv, sv), _dot3(su, d), _dot3(sv, d)
        det = e * g - f * f
        if k == 8 or det <= 1e-12 * e * g:
            break
        x, y = min(max(u + (g * a - f * b) / det, lo), hi), min(max(v + (e * b - f * a) / det, v0), v1)
        if abs(x - u) <= 1e-10 * (hi - lo) and abs(y - v) <= 1e-10 * (v1 - v0):
            break
        u, v = x, y
    return math.sqrt(_dot3(d, d)), su, sv


def _miss(sm, S, H, n, r, tol, slack=1.0, vs=(0.0, 0.5, 1.0), at=None):
    """(how far the section H lies off the surface S, over tol; the angle to the ball's normal there, over
    the angle allowed): the worst of its ends and middle. at = (u, from, to): where along S the section
    belongs. It is looked for there first: by a fold another layer of S lies within the tolerance, and the
    kernel's nearest point on all of S may be on that one, turned against the section (more sections never
    mend that)."""
    import secfillet
    H = [[float(x) for x in h] for h in H]
    P0 = [x / H[0][3] for x in H[0][:3]]
    c = [P0[k] + r * float(n[k]) for k in range(3)]
    pace, off, turn = None, 0.0, 0.0
    v0, v1 = S.v_domain()
    for v in vs:
        w = secfillet._bern(2, v).tolist()
        h = [w[0] * H[0][k] + w[1] * H[1][k] + w[2] * H[2][k] for k in range(4)]
        q = h[0] / h[3], h[1] / h[3], h[2] / h[3]

        def miss(dist, su, sv):
            if pace is not None and math.sqrt(_dot3(su, su)) < 0.2 * pace:
                return dist / tol, 0.0       # near a fold's edge the surface has no normal to compare
            x, d = _cross3(su, sv), (q[0] - c[0], q[1] - c[1], q[2] - c[2])
            k = math.sqrt(_dot3(x, x) * _dot3(d, d)) or 1.0
            return dist / tol, math.acos(min(1.0, abs(_dot3(x, d)) / k)) / secfillet.ANGLE_TOL
        foot = _foot_near(S, q, at[0], v0 + v * (v1 - v0), at[1], at[2]) if at is not None else None
        m = miss(*foot) if foot is not None else None
        if m is None or max(m) > slack:
            _, uvs, dist = sm.surface_closest_point(S, q)
            far = dist, *S.derivatives(*secfillet._uv(S, uvs[0]))[1:]
            m2 = miss(*far)
            if m is None or max(m2) < max(m):
                foot, m = far, m2
        off, turn = max(off, m[0]), max(turn, m[1])
        if pace is None:
            pace = math.sqrt(_dot3(foot[1], foot[1]))
    return off, turn


def _holds(sm, S, H, n, r, tol, slack=1.0, vs=(0.0, 0.5, 1.0), at=None):
    """The surface S holds the section H (its ends and middle, and the ball's normal there)."""
    return max(_miss(sm, S, H, n, r, tol, slack, vs, at)) <= slack


class Fold:
    """A stretch of the fillet where the ball's path runs backwards. The top
    rail crosses itself at ua / ub; from there a mitre runs down into the
    fillet, branching where a third part of it comes in (both corners of a
    limb's end), each branch to where its fold has closed to within the
    tolerance."""
    __slots__ = ("ua", "ub", "top", "legs")


class Leg:
    """One branch of a mitre. line: [(u1, v1, u2, v2, point)], the same point
    on the strips left and right of it; breaks: the indices where it passes a
    strip's end (and its own ends); closed: its end is the fold's."""
    __slots__ = ("line", "breaks", "closed", "curve")     # (curve: through the points, for both sides)


class _Band:
    """All strips as one surface: u = strip number + 0..1 (cyclic), v = 0 (patches) .. 1 (the one face).
    steps: how finely a mitre is followed."""

    def __init__(self, rim, strips, r, steps=24.0):
        self.steps = steps
        self.rim, self.strips, self.r, self.n = rim, strips, r, len(strips)
        self.dom = [s.S.u_domain() for s in strips]
        self.path = None

    def at(self, u, v, strip=None):
        """(point, d/du, d/dv)"""
        k = int(math.floor(u)) if strip is None else strip
        (a, b), S = self.dom[k % self.n], self.strips[k % self.n].S
        f = min(max(u - k, 0.0), 1.0)
        p, su, sv = (np.array(x, float) for x in S.derivatives(a + f * (b - a), min(max(v, 0.0), 1.0)))
        return p, su * (b - a), sv

    def pace(self, u, v):
        """How fast the section runs forwards at (u, v), against its pace on the patches (< 0: backwards)."""
        p0, d0, _ = self.at(u, 0.0)
        p, d, t = self.at(u, v)
        mid, _, _ = self.at(u, 0.5)
        p1, _, _ = self.at(u, 1.0)
        b = _unit(np.cross(mid - p0, p1 - p0))        # square to the section's plane
        return float(d @ b) / (float(d0 @ b) or 1e-300)

    def arc(self, u):
        """(ball centre, unit normal of the section's plane, the same way all along, start, end) at u, as
        plain numbers: of the circle through the section's ends and middle (the surface's normal would be
        0.03 deg off, many tolerances at the centre)."""
        k = int(math.floor(u))
        (a, b), S = self.dom[k % self.n], self.strips[k % self.n].S
        t = a + (u - k) * (b - a)
        p, m, q = S.evaluate(t, 0.0), S.evaluate(t, 0.5), S.evaluate(t, 1.0)
        x, y = (q[0] - p[0], q[1] - p[1], q[2] - p[2]), (m[0] - p[0], m[1] - p[1], m[2] - p[2])
        z = _cross3(y, x)
        zz, xx, yy = _dot3(z, z), _dot3(x, x), _dot3(y, y)
        w = _cross3(z, (xx * y[0] - yy * x[0], xx * y[1] - yy * x[1], xx * y[2] - yy * x[2]))
        h, g = 0.5 / max(zz, 1e-300), 1.0 / (math.sqrt(zz) or 1.0)
        return (p[0] + h * w[0], p[1] + h * w[1], p[2] + h * w[2]), (z[0] * g, z[1] * g, z[2] * g), p, q

    def centre(self, u):
        return np.array(self.arc(u)[0])

    def side(self, P, u):
        """How far P (plain numbers) lies before the section's plane at u."""
        c, b, _p, _q = self.arc(u)
        return (P[0] - c[0]) * b[0] + (P[1] - c[1]) * b[1] + (P[2] - c[2]) * b[2]

    def _section(self, u):
        c, b, _p, _q = self.arc(u)
        return np.array(c), np.array(b)

    def spread(self, P, ua, ub):
        """How far P lies from the sections between ua and ub at most."""
        out = 0.0
        for u in np.linspace(ua, ub, 11)[1:-1]:
            c, b = self._section(u)
            a = float((P - c) @ b)
            out = max(out, math.hypot(a, float(np.linalg.norm(P - c - a * b)) - self.r))
        return out

    def sheets(self, P, ua, ub):
        """[(u, v, side)]: the sections between ua and ub whose plane holds P with P in the sector of
        their arc; side > 0: P lies outside the arc by that much (cut away there: no point of the fillet)."""
        m = 16
        if self.path is None:
            us = np.arange(self.n * m) / m
            cb = [self._section(u) for u in us]
            self.path = np.array([c for c, _ in cb]), np.array([b for _, b in cb])
        ks = np.arange(int(math.floor(ua * m)), int(math.ceil(ub * m)) + 1)
        C, B = self.path[0][ks % (self.n * m)], self.path[1][ks % (self.n * m)]
        a = np.einsum("ij,ij->i", P - C, B)
        out, at = [], tuple(map(float, P))
        for j in np.nonzero((a[:-1] > 0) != (a[1:] > 0))[0]:
            u = float(_zero(lambda t: self.side(at, t), ks[j] / m, ks[j + 1] / m, a[j], a[j + 1], 1e-11))
            c, b = self._section(u)
            if not ua + 0.02 < u < ub - 0.02 or abs(float((P - c) @ b)) > 1e-3 * self.r:
                continue                              # (the mitre's own two sides; a jump at a seam)
            x = _unit(self.at(u, 0.0)[0] - c)
            y = np.cross(b, x)
            ang = lambda q: math.atan2(float((q - c) @ y), float((q - c) @ x)) % (2.0 * math.pi)
            t, full = ang(P), ang(self.at(u, 1.0)[0])
            if full > math.pi:                        # (the arc turns the other way)
                t, full = 2.0 * math.pi - t, 2.0 * math.pi - full
            if 0.0 < t < full:
                q = math.sin(0.5 * t) / math.sin(0.5 * (full - t))            # (the rational arc's own parameter)
                out.append((u, q / (1.0 + q), float(np.linalg.norm(P - c)) - self.r))
        return out


def _periods(w):
    """(u period, v period) of the patch w's surface: its domain's length where it closes on itself, else 0."""
    out = []
    for k, (a, b) in enumerate((w.du, w.dv)):
        o = w.dv if k == 0 else w.du
        gap = 0.0
        for s in np.linspace(o[0], o[1], 5):
            uv0, uv1 = ((a, s), (b, s)) if k == 0 else ((s, a), (s, b))
            gap = max(gap, float(np.linalg.norm(np.array(w.S.evaluate(*uv0), float) - np.array(w.S.evaluate(*uv1), float))))
        size = float(np.linalg.norm(np.ptp(np.array([w.S.evaluate(x, y) for x in np.linspace(*w.du, 5)
                                                     for y in np.linspace(*w.dv, 5)], float), axis=0))) or 1.0
        out.append(b - a if gap <= 1e-9 * size else 0.0)
    return out


def _folds(band):
    """[(ua, ub)]: where the top rail crosses itself round a backwards stretch; [] when it never turns back."""
    rim, m = band.rim, 24
    us = np.arange(band.n * m) / m
    Q = np.array([band.at(u, 1.0)[0] for u in us])
    back = np.array([band.pace(u + 0.5 / m, 1.0) < 0 for u in us])
    if rim.flat:
        e1 = _unit(np.cross(rim.an, [1.0, 0.0, 0.0] if abs(rim.an[0]) < 0.9 else [0.0, 1.0, 0.0]))
        X = np.stack([Q @ e1, Q @ np.cross(rim.an, e1)], 1)
    else:
        X = np.array([rim.A.foot(q) for q in Q])
    n = len(X)
    D = np.roll(X, -1, axis=0) - X
    if not rim.flat:                                  # a closed face (a band round the body): no jump at its seam
        for k, per in enumerate(_periods(rim.A)):
            if per:
                D[:, k] -= per * np.round(D[:, k] / per)
                X[1:, k] = X[0, k] + np.cumsum(D[:-1, k])
    cp = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    hits = []
    for i in range(n):                                # (segment by segment: n is a fixed 24 per strip)
        J = np.arange(i + 2, n if i else n - 1)
        if not len(J):
            continue
        den = cp(D[i], D[J])
        den = np.where(np.abs(den) < 1e-300, 1e-300, den)
        a, c = cp(X[J] - X[i], D[J]) / den, cp(X[J] - X[i], D[i]) / den
        for k in np.nonzero((a >= 0) & (a < 1) & (c >= 0) & (c < 1))[0]:
            hits.append((us[i] + a[k] / m, us[J[k]] + c[k] / m))
    if not hits and not back.any():
        return []
    out, left = [], back.copy()
    for ua, ub in hits:
        inner = (us + 0.5 / m > ua) & (us + 0.5 / m < ub)
        if ub - ua < 0.25 and not back[inner].any():
            continue                                  # (a straight stretch: neighbours in line, no crossing)
        if back[inner].any() and not back[~inner].any() or (ub - ua < 0.5 * band.n and back[inner].any()):
            pass
        elif back[~inner].any():
            ua, ub, inner = ub, ua + band.n, ~inner
        else:
            raise NoFit("the fillet from one side of the rim meets the one from the other side")
        left &= ~inner
        # exactly: the two points of the rail in one place
        for _ in range(30):
            p, d, _v = band.at(ua, 1.0)
            q, e, _v = band.at(ub, 1.0)
            x = np.linalg.lstsq(np.stack([d, -e], 1), q - p, rcond=None)[0]
            x = np.clip(x, -0.2, 0.2)
            ua, ub = ua + x[0], ub + x[1]
            if np.abs(x).max() < 1e-13:
                break
        if np.linalg.norm(band.at(ua, 1.0)[0] - band.at(ub, 1.0)[0]) > rim.tol:
            raise NoFit("a fold of the fillet could not be followed")
        out.append((ua, ub))
    if left.any():
        raise NoFit("the ball turns back without a way round")
    if not out:                                       # (only short straight stretches crossed: no fold)
        return []
    # a crossing inside another one's stretch goes with it
    n = band.n
    out = [q for k, q in enumerate(out) if not any(abs(p[0] - q[0]) + abs(p[1] - q[1]) < 1e-6 for p in out[:k])]
    out = [q for q in out if not any(p is not q and any(p[0] + t <= q[0] and q[1] <= p[1] + t for t in (-n, 0, n))
                                     for p in out)]
    if not out:                                       # (each within another one, round the rim)
        raise NoFit("two folds of the fillet run into each other")
    out.sort()
    for (a, b_), (c, d) in zip(out, out[1:] + [(out[0][0] + band.n, 0)]):
        if c <= b_:
            raise NoFit("two folds of the fillet run into each other")
    return out


def _mitre(band, ua, ub):
    """The Fold from the top rail's crossing (ua, ub) down."""
    f = Fold()
    f.ua, f.ub, f.legs = ua, ub, []
    X, t1, sv1 = band.at(ua, 1.0)
    _, t2, sv2 = band.at(ub, 1.0)
    f.top = X
    d = _unit(_unit(t1) - _unit(t2))                  # both sides fall away alike: along the bisector
    if float(d @ -sv1) <= 0 or float(d @ -sv2) <= 0:
        raise NoFit("a fold of the fillet could not be followed")
    size = float(np.linalg.norm(band.at(0.5 * (ua + ub), 1.0)[0] - X)) + 0.25 * band.r
    _legs(band, f, np.array([ua, 1.0, ub, 1.0]), X, d, size, 0)
    for leg in f.legs:
        if len(leg.line) > 1:
            _refined(band, leg)
    return f


def _both(band, y, s1, s2, plane=None, fixed=None):
    """(y, how far apart, point): y = (u1, v1, u2, v2) moved so both strips are in one place, on the
    plane (normal, point) or with one of its four held at a value (fixed = (which, value)). Solved
    for the gap over u2 - u1: on one strip the two would else fall together, where the gap is 0 too."""
    y = np.array(y, float)
    for _ in range(40):
        P, pu, pv = band.at(y[0], y[1], s1)
        Q, qu, qv = band.at(y[2], y[3], s2)
        J, F = np.stack([pu, pv, -qu, -qv], 1), P - Q
        w = max(y[2] - y[0], 1e-9)
        J = J - np.outer(F, [-1.0, 0.0, 1.0, 0.0]) / w
        if fixed is None:
            t, goal = plane
            J = np.vstack([J, [t @ pu, t @ pv, 0.0, 0.0]])
            F = np.append(F, t @ (P - goal))
        else:
            k = float(np.linalg.norm(pu)) or 1.0
            J = np.vstack([J, np.eye(4)[fixed[0]] * k])
            F = np.append(F, (y[fixed[0]] - fixed[1]) * k)
        sc = np.maximum(np.linalg.norm(J, axis=0), 1e-12)
        dy = np.linalg.lstsq(J / sc, -F, rcond=1e-13)[0] / sc
        big = float(np.abs(dy).max())
        y = y + dy * min(1.0, 0.1 / max(big, 1e-300))
        if big < 1e-13:
            break
    P, Q = band.at(y[0], y[1], s1)[0], band.at(y[2], y[3], s2)[0]
    return y, float(np.linalg.norm(P - Q)), P


def _legs(band, f, x, p, d, size, depth):
    """The mitre from x = (u1, v1, u2, v2) at point p on in direction d, with its branches."""
    lost = NoFit("a fold of the fillet could not be followed")
    if depth > 6:
        raise lost
    rim, r = band.rim, band.r
    # the strip left of u, the strip right of u
    s1, s2 = int(math.floor(x[0] + 1e-9)), int(math.ceil(x[2] - 1e-9)) - 1
    along = lambda a, b_, t: np.linalg.lstsq(np.stack([a, b_], 1), t, rcond=None)[0]
    pts, breaks = [(*x, p)], [0]
    h_max, best = size / band.steps, None
    h = 0.4 * h_max
    rate = np.concatenate([along(*band.at(x[0], x[1], s1)[1:], d), along(*band.at(x[2], x[3], s2)[1:], d)])
    leg = Leg()
    leg.curve = None
    if depth and band.spread(p, x[0], x[2]) <= 10.0 * rim.tol:          # a fold no deeper than the tolerance
        leg.line, leg.breaks, leg.closed = pts, breaks, True
        f.legs.append(leg)
        return
    for _ in range(600):
        step, ev = h, None
        for k, goal in ((0, s1 + 1), (2, s2)):        # a strip's end in the way
            if (rate[k] > 0) == (k == 0) and rate[k] != 0:
                q = (goal - x[k]) / rate[k]
                if 0 < q <= step * 1.05:
                    step, ev = q, (k, float(goal))
        if ev and not (x[0] < ev[1] < x[2]):
            ev = None
        y, err, P = _both(band, x + step * rate, s1, s2, (d, p + step * d), ev)
        move = float(np.linalg.norm(P - p))
        bad = (err > 0.2 * rim.tol or y[2] - y[0] < 0.3 * (x[2] - x[0]) or move > 2.0 * step + 1e-9 * size
               or max(y[1], y[3]) > 1.0 + 1e-9 or min(y[1], y[3]) < 0.0
               or not (s1 - 1e-6 <= y[0] <= s1 + 1 + 1e-6 and s2 - 1e-6 <= y[2] <= s2 + 1 + 1e-6)
               or (move > 1e-9 * size and float((P - p) @ d) < 0.8 * move))
        third = None
        if not bad:                                   # does the mitre cross a third part of the fillet?
            over = max(band.sheets(P, y[0], y[2]), key=lambda q: q[2], default=None)
            if over is not None and over[2] > 5.0 * rim.tol:
                third = over[:2]
            bad = third is not None and h > 0.02 * h_max
        if bad:
            h *= 0.5
            if h < 1e-5 * size:
                if best is not None and best[0] <= 10.0 * rim.tol:
                    break
                third = _shallow(band, p, x)
                if third is not None:
                    _fork(band, f, leg, pts, breaks, x, p, third, s1, s2, size, depth)
                    return
                if min(x[1], x[3]) < 0.02:
                    raise NoFit("a part of the body between two sides of the rim is too narrow for the ball")
                raise lost
            continue
        if third is not None:                         # it does: the branch point
            _fork(band, f, leg, pts, breaks, x, p, third, s1, s2, size, depth)
            return
        if move > 1e-12 * size:
            d = _unit(P - p)
            rate = (y - x) / move
        x, p = y, P
        pts.append((*x, p))
        if ev is not None:
            breaks.append(len(pts) - 1)
            k = ev[0]
            x[k] = ev[1]
            if k == 0:
                s1 += 1
            else:
                s2 -= 1
            rate[k:k + 2] = along(*band.at(x[k], x[k + 1], s1 if k == 0 else s2)[1:], d)
        shut = band.spread(p, x[0], x[2])
        if best is None or shut < best[0]:
            best = shut, len(pts)
        if shut <= 2.0 * rim.tol or (best[0] <= 10.0 * rim.tol and shut > 1.5 * best[0]):
            break                                     # (closed; or past the best there is: the strips' own error)
        h = min(h * 1.4, h_max)
    else:
        raise lost
    pts = pts[:best[1]]
    pts, breaks = _closing(pts, breaks)
    leg.line, leg.breaks, leg.closed = pts, breaks, True
    f.legs.append(leg)


def _refined(band, leg):
    """The leg with points added halfway until the curve through them, which both its sides end on, is
    the mitre itself to well within the tolerance."""
    tol = band.rim.tol
    for _ in range(6):
        leg.curve = None
        c, add = _leg_curve(band.rim, leg), []
        ts = [band.rim.W._xf_param(c, q[4]) for q in leg.line]
        for k, (x, y) in enumerate(zip(leg.line, leg.line[1:])):
            if np.linalg.norm(y[4] - x[4]) < 8.0 * tol:
                continue
            P = np.array(c.evaluate(0.5 * (ts[k] + ts[k + 1])), float)
            m = 0.5 * (np.array(x[:4], float) + np.array(y[:4], float))
            q, err, Q = _both(band, m, int(math.floor(m[0])), int(math.floor(m[2])), (_unit(y[4] - x[4]), P))
            if err <= 0.2 * tol and 0.3 * tol < np.linalg.norm(Q - P) < 0.5 * np.linalg.norm(y[4] - x[4]) \
                    and x[0] < q[0] < y[0] and x[2] > q[2] > y[2]:
                add.append((k + 1, (*q, Q)))
        if not add or len(leg.line) + len(add) > 300:
            break
        for k, q in reversed(add):
            leg.line.insert(k, q)
            leg.breaks = [j + (j >= k) for j in leg.breaks]


def _closing(pts, breaks):
    """(pts, breaks) without the points whose places along the strips waver at the leg's end: the
    left one only runs forwards, the right one back."""
    end, ks = pts[-1], [0]
    for k in range(1, len(pts)):
        q, o = pts[k], pts[ks[-1]]
        if k == len(pts) - 1 or (o[0] < q[0] < end[0] and o[2] > q[2] > end[2]):
            ks.append(k)
        elif k in breaks:
            raise NoFit("a fold of the fillet could not be followed")
    return [pts[k] for k in ks], sorted({ks.index(k) for k in breaks if k < len(pts)} | {len(ks) - 1})


def _shallow(band, P, x):
    """(u, v) of a third part of the fillet that all but touches the mitre at P, where the mitre gets
    no further (the one with the shallowest fold between it and a side of the mitre); or None."""
    near = [(min(band.spread(P, x[0], u), band.spread(P, u, x[2])), u, v)
            for u, v, g in band.sheets(P, x[0], x[2]) if abs(g) <= 10.0 * band.rim.tol]
    return min(near)[1:] if near else None


def _fork(band, f, leg, pts, breaks, x, p, third, s1, s2, size, depth):
    """The leg ends where the third part comes in; its two branches go on from there."""
    along = lambda a, b_, t: np.linalg.lstsq(np.stack([a, b_], 1), t, rcond=None)[0]
    try:
        z, P = _branch(band, x, third, s1, s2)
    except NoFit:
        z, P = np.array([*x, *third], float), p
        if max(float(np.linalg.norm(band.at(z[4], z[5])[0] - p)), 0.0) > 10.0 * band.rim.tol:
            raise
    if pts[-1][4] is not P:
        pts.append((*z[:4], P))
    pts, breaks = _closing(pts, breaks)
    leg.line, leg.breaks, leg.closed = pts, breaks, False
    f.legs.append(leg)
    n1, n2, n3 = (_unit(np.cross(*band.at(z[k], z[k + 1])[1:])) for k in (0, 2, 4))
    for a, b_, na, nb in ((0, 4, n1, n3), (4, 2, n3, n2)):
        t = _unit(np.cross(na, nb))
        if along(*band.at(z[b_], z[b_ + 1])[1:], t)[0] > along(*band.at(z[a], z[a + 1])[1:], t)[0]:
            t = -t                                    # (the way its two sides close in on each other)
        _legs(band, f, np.array([z[a], z[a + 1], z[b_], z[b_ + 1]]), P, t, 0.5 * size, depth + 1)


def _branch(band, x, third, s1, s2):
    """((u1, v1, u2, v2, u3, v3), point) where three parts of the fillet meet, near x."""
    z = np.array([*x, *third], float)
    s3 = int(math.floor(z[4]))
    for _ in range(60):
        A, au, av = band.at(z[0], z[1], s1)
        B, bu, bv = band.at(z[2], z[3], s2)
        C, cu, cv = band.at(z[4], z[5], s3)
        o = np.zeros(3)
        J = np.vstack([np.stack([au, av, -bu, -bv, o, o], 1), np.stack([au, av, o, o, -cu, -cv], 1)])
        F = np.concatenate([A - B, A - C])
        sc = np.maximum(np.linalg.norm(J, axis=0), 1e-12)
        dz = np.linalg.lstsq(J / sc, -F, rcond=1e-13)[0] / sc
        big = float(np.abs(dz).max())
        z = z + dz * min(1.0, 0.05 / max(big, 1e-300))
        if not s3 <= z[4] <= s3 + 1:                  # over a strip's end
            s3 = int(math.floor(z[4]))
        if big < 1e-13:
            break
    if float(np.linalg.norm(F)) > 0.2 * band.rim.tol or not z[0] < z[4] < z[2] or \
            not (s1 - 1e-6 <= z[0] <= s1 + 1 + 1e-6 and s2 - 1e-6 <= z[2] <= s2 + 1 + 1e-6):
        raise NoFit("a fold of the fillet could not be followed")
    return z, A


def _split(band, folds):
    """The strips a fold runs through, remade as four-sided pieces: their sections end on the mitre
    (or, between a closed branch's two sides, in its end point). Between the top rail's crossing
    and itself nothing reaches the one face."""
    rim, n, eps = band.rim, band.n, 1e-9
    spans = []                                        # (u from, u to, what the sections end on)
    for f in folds:
        for l in f.legs:
            for a, b_ in zip(l.breaks, l.breaks[1:]):
                for c in (0, 2):
                    lo, hi = sorted((l.line[a][c], l.line[b_][c]))
                    spans.append((lo, hi, (l, a, b_, c)))
            if l.closed:
                u1, _, u2, _, P = l.line[-1]
                cuts = [u1] + [float(k) for k in range(int(math.floor(u1)) + 1, int(math.ceil(u2))) if u1 < k < u2] + [u2]
                spans += [(x, y, P) for x, y in zip(cuts, cuts[1:])]
    for k, s in enumerate(band.strips):
        mine = []
        for lo, hi, top in spans:
            t = n * math.floor((0.5 * (lo + hi)) / n)  # (the band is cyclic)
            if k <= 0.5 * (lo + hi) - t < k + 1 and hi - lo > eps:
                mine.append((lo - t, hi - t, top, t))
        if not mine:
            continue
        mine.sort(key=lambda q: q[0])
        full, at = [], float(k)
        for lo, hi, _, _t in mine:
            if lo > at + 1e-7:
                full.append((at, lo, None, 0))
            elif lo < at - 1e-6:
                raise NoFit("two folds of the fillet run into each other")
            at = max(at, hi)
        if at < k + 1 - 1e-7:
            full.append((at, float(k + 1), None, 0))
        s.pieces = [_piece(band, k, *q) for q in sorted(mine + full, key=lambda q: q[0])]


def _leg_curve(rim, leg):
    if leg.curve is None:
        near, P, end = 2.0 * rim.tol, [leg.line[0][4]], leg.line[-1][4]
        for q in leg.line[1:-1]:
            if min(np.linalg.norm(q[4] - P[-1]), np.linalg.norm(q[4] - end)) > near:
                P.append(q[4])
        P.append(end)
        if len(P) < 4:                                # (the kernel wants four points)
            P = [P[0] + t * (P[1] - P[0]) for t in (0.0, 1 / 3, 2 / 3)] + P[1:]
        leg.curve = rim.W._xf_interp(P)
    return leg.curve


def _piece(band, k, lo, hi, top, turn):
    """The fillet of strip k from lo to hi, up to top: None the one face, a point, or (leg, from, to, side)."""
    rim, s, r = band.rim, band.strips[k], band.r
    w = s.wall
    tol = 0.2 * rim.tol

    def foot(u):
        if abs(u - k) < 1e-9:
            return s.a.p, s.a.n
        if abs(u - k - 1) < 1e-9:
            return s.b.p, s.b.n
        p, _, _, n = w.frame(rim.settle(w, w.foot(band.at(u, 0.0, k)[0]), r))
        return p, n

    if isinstance(top, tuple):
        l, a, b_, c = top
        pts = [l.line[j] for j in range(a, b_ + 1)]
        keep = [pts[0]] + [q for q in pts[1:-1] if min(np.linalg.norm(q[4] - pts[0][4]), np.linalg.norm(q[4] - pts[-1][4]))
                           > 5.0 * rim.tol] + [pts[-1]]
        if keep[0][c] > keep[-1][c]:
            keep.reverse()
        if any(y[c] <= x[c] for x, y in zip(keep, keep[1:])):
            raise NoFit("a fold of the fillet could not be followed")
        s1 = int(math.floor(0.5 * (pts[0][0] + pts[-1][0])))
        s2 = int(math.floor(0.5 * (pts[0][2] + pts[-1][2])))

        curve = _leg_curve(rim, l)

        def between(x, y):
            """Halfway along the mitre's curve, which both sides take their ends from; where it
            strays from the fillet, the mitre itself."""
            m = 0.5 * (x + y)
            m[4] = 0.5 * (x[4] + y[4])
            P = np.array(curve.evaluate(float(m[4])), float)
            lo, hi = x[c], y[c]
            if np.linalg.norm(y[5:] - x[5:]) <= 3.0 * rim.tol:      # all sections between end in one point
                m[5:] = P
                return m, _row(rim, *foot(m[c] - turn), r, P)
            at = tuple(map(float, P))
            slo, shi = band.side(at, lo), band.side(at, hi)
            if (slo > 0) != (shi > 0):
                m[c] = _zero(lambda u: band.side(at, u), float(lo), float(hi), slo, shi, 1e-14 * (hi - lo))
            off = abs(float(np.linalg.norm(P - band.centre(m[c]))) - r)
            if off > 0.5 * rim.tol:
                # square to the curve: at a given u the mitre can be ill defined (it may run along a section)
                q, err, Q = _both(band, m[:4], s1, s2, (_unit(y[5:] - x[5:]), P))
                if err <= 0.5 * rim.tol and np.linalg.norm(Q - P) <= 50.0 * rim.tol and x[c] < q[c] < y[c] and \
                        all(min(x[k], y[k]) - 1e-3 <= q[k] <= max(x[k], y[k]) + 1e-3 for k in (0, 2)):
                    m[:4], P = q, Q
                elif off > 5.0 * rim.tol:
                    raise NoFit("a fold of the fillet could not be followed")
            m[5:] = P
            return m, _row(rim, *foot(m[c] - turn), r, P)
        nodes = [(np.array([*q[:4], rim.W._xf_param(curve, q[4]), *q[4]], float), _row(rim, *foot(q[c] - turn), r, q[4])) for q in keep]
        if len(nodes) == 2:
            nodes.insert(1, between(nodes[0][0], nodes[1][0]))
    else:
        row = lambda u: (u, _row(rim, *foot(u), r, top))
        between = lambda x, y: row(0.5 * (x + y))
        nodes = [row(float(u)) for u in np.linspace(lo, hi, 4)]
    S, _ = _skinned(rim.W.sm, rim.W.ext, nodes, between, r, tol)
    return Piece(rim.W, S, top is None)


def _node_params(nodes):
    """The sections' places along the strip, 0 .. 1 (as secfillet.skin spaces them)."""
    P = np.array([x[1][0][:, :3] / x[1][0][:, 3:] for x in nodes])
    d = np.linalg.norm(np.diff(P, axis=0), axis=2)
    d = d / np.maximum(d.sum(axis=0), 1e-300)
    return np.concatenate([[0.0], np.cumsum(d.mean(axis=1))])


def _clear(rim, strips, r, folds):
    """The balls of the sections: none cuts into the body elsewhere, each touches the one face inside it."""
    faces = [f for k, f in enumerate(rim.faces) if k != rim.ia]
    box = [(np.array(lo, float), np.array(hi, float)) for lo, hi in (f.bounding_box() for f in faces)]
    A = rim.faces[rim.ia]
    n_s = len(strips)
    for k, s in enumerate(strips):
        us = _node_params(s.nodes)
        for u, (_uv, (H, n)) in list(zip(us, s.nodes))[::max(1, len(s.nodes) // 4)]:
            if any(f.ua - 1e-6 <= k + u + t <= f.ub + 1e-6 for f in folds for t in (0, n_s)):
                continue
            p, q = H[0, :3], H[2, :3]
            c = p + r * n
            if A.closest_point(tuple(map(float, q)))[1] > 10 * rim.tol:
                raise NoFit("the fillet runs over the next edge of the face")
            for f, (lo, hi) in zip(faces, box):
                if np.linalg.norm(np.maximum(np.maximum(lo - c, c - hi), 0.0)) < r * (1 - 1e-3) and \
                        f.closest_point(tuple(map(float, c)))[1] < r * (1 - 1e-3) - rim.tol:
                    raise NoFit("the ball cuts into the body")


def _cut_faces(rim, strips, r):
    """(new outlines {face index: [[curves]]}, removed face indices): the patches cut along the
    strips' rails, the part towards the rim dropped."""
    W, tol = rim.W, rim.tol
    by = {}
    for s in strips:
        by.setdefault(s.i, []).append(s)
    is_rim = lambda e: any(e == x for x in rim.sel)
    loops, holed, gone_edges, kept_edges = {}, set(), [], []
    for i, ss in by.items():
        nodes = [n for s in ss for n in (s.a, s.b)]
        pieces = [x.rail for s in ss for x in s.pieces]
        for loop in rim.faces[i].boundary_loops():
            seq = []                                  # [edge, ta, tb, node at ta, node at tb, kept]
            for e, _ in loop:
                t0, t1 = e.parameter_range()
                at = sorted((n for n in nodes if n.edge is not None and n.edge == e), key=lambda n: n.t)
                cuts = [(t0, None)] + [(n.t, n) for n in at] + [(t1, None)]
                part = []
                for (ta, na), (tb, nb) in zip(cuts, cuts[1:]):
                    keep = None
                    for n, sg in ((na, 1.0), (nb, -1.0)):
                        if n is None:
                            continue
                        k = float(sg * np.array(e.tangent_at(float(n.t)), float) @ n.up) < 0
                        if keep is not None and keep != k:
                            raise NoFit("the contact line meets a patch edge twice")
                        keep = k
                    part.append([e, ta, tb, na, nb, keep])
                # along the loop's direction: which end comes first
                seq.append(part)
            if not any(p[5] is not None for part in seq for p in part):
                if any(is_rim(part[0][0]) for part in seq):
                    raise NoFit("the contact line misses part of the rim")
                holed.add(i)
                for part in seq:
                    kept_edges.append(part[0][0])
                    pieces.append(W._edge_copy(part[0][0]))
                continue
            # whole edges: kept or not as the piece they share an end with
            whole = [p for part in seq for p in part if p[5] is None]
            known = [p for part in seq for p in part if p[5] is not None]
            end = lambda p: [(_pt(p[0], t)) for t, n in ((p[1], p[3]), (p[2], p[4])) if n is None]
            while whole:
                hit = None
                for p in whole:
                    for k in known:
                        if any(np.linalg.norm(x - y) <= 1e-5 * rim.size for x in end(p) for y in end(k)):
                            hit = (p, k[5])
                            break
                    if hit:
                        break
                if hit is None:
                    raise NoFit("a patch's outline could not be followed")
                hit[0][5] = hit[1]
                whole.remove(hit[0])
                known.append(hit[0])
            for e, ta, tb, na, nb, keep in known:
                if keep and is_rim(e):
                    raise NoFit("the contact line misses part of the rim")
                if na is None and nb is None:
                    (kept_edges if keep else gone_edges).append(e)
                if not keep and not is_rim(e):
                    _above(rim, i, e, ta, tb, r)
                if keep:
                    qa = na.p if na else _pt(e, ta)
                    qb = nb.p if nb else _pt(e, tb)
                    pieces.append(W._edge_copy(e) if na is None and nb is None
                                  else W._xf_piece(W._edge_copy(e), qa, qb))
        loops[i] = _rings(W, pieces, 1e-5 * rim.size)
        if i in holed and len(loops[i]) != len(rim.faces[i].boundary_loops()):
            raise NotARim("a patch with a hole, cut into several pieces")
    # patches between the rim and the contact line
    gone, todo = set(), []
    for e in rim.sel + gone_edges:
        todo += [rim.idx(f) for f in e.faces()]
    while todo:
        j = todo.pop()
        if j == rim.ia or j in by or j in gone:
            continue
        gone.add(j)
        for e in rim.faces[j].edges():
            if not is_rim(e):
                _above(rim, j, e, *e.parameter_range(), r)
            if any(e == k for k in kept_edges):
                raise NoFit("the fillet does not close round the rim")
            todo += [rim.idx(f) for f in e.faces()]
    for j in gone:
        for e in rim.faces[j].edges():
            if not is_rim(e) and any(rim.idx(f) == rim.ia for f in e.faces()):
                raise NoFit("the fillet runs over another edge of the face")
    return loops, holed, gone


def _above(rim, i, e, ta, tb, r):
    """Edge e of patch i between ta and tb is cut away: the ball must not fit
    there (it would cut into the one face). Where it does, the contact line
    traced is not the rim's only one: the rails from two sides of the face
    have met and split it."""
    w = rim.wall(i)
    for t in np.linspace(ta, tb, 7)[1:-1]:
        p, _, _, n = w.frame(w.foot(_pt(e, t)))
        if rim.gap(p, n, r)[0] > 10 * rim.tol:
            raise NoFit("the fillet from one side of the rim meets the one from the other side")


def _rings(W, pieces, tol):
    """Curves joined into closed loops."""
    ends = [(np.array(c.start_point(), float), np.array(c.end_point(), float)) for c in pieces]
    left, out = list(range(len(pieces))), []
    while left:
        k = left.pop(0)
        ring, first, tail = [pieces[k]], ends[k][0], ends[k][1]
        while np.linalg.norm(tail - first) > tol or not ring:
            d, j, rev = min(((float(np.linalg.norm(ends[j][e] - tail)), j, e) for j in left for e in (0, 1)),
                            default=(1e300, None, 0))
            if d > tol:
                raise NoFit("a patch's outline does not close")
            left.remove(j)
            ring.append(W._reversed_curve(pieces[j]) if rev else pieces[j])
            tail = ends[j][0] if rev else ends[j][1]
        out.append(ring)
    return out


def build(W, b, sel, r, size, rim=None):
    """b with the closed rim sel filleted at radius r (a new brep). Raises
    NotARim (not such a chain) or NoFit (the ball does not roll round)."""
    rim = rim or Rim(W, b, sel, size)
    tol = rim.tol
    run = rim.trace(r)
    for i, a, _b, _uvs in run:                        # the direction from the contact line up to the rim
        c = a.p + r * a.n
        q, _ = rim.a_foot(c)
        d = q - a.p
        a.up = _unit(d - (d @ a.n) * a.n)
    strips = [_strip(rim, i, a, b_, uvs, r, 0.2 * tol) for i, a, b_, uvs in run]
    band = _Band(rim, strips, r)
    found = _folds(band)
    if not found:
        _clear(rim, strips, r, [])
        return _assembled(rim, strips, r, [])
    last = None
    for band.steps in (24.0, 17.0, 33.0):             # near its end a mitre's sides all but coincide: there it
        try:                                          # may fail at one spacing of its points and not at another
            folds = [_mitre(band, ua, ub) for ua, ub in found]
            _clear(rim, strips, r, folds)
            for s in strips:
                s.pieces = [Piece(W, s.S)]
            _split(band, folds)
            return _assembled(rim, strips, r, folds)
        except NotARim:
            raise
        except (NoFit, RuntimeError, ValueError) as exc:
            last = last or exc
    raise last if isinstance(last, NoFit) else NoFit("a fold of the fillet could not be followed")


def _seam_outline(rim, loop, tops):
    """The outline of the one face when it is closed round (a band whose seam
    runs from the rim to its other rim: the pieces of a joined Loft Rails band
    merged into one face), in the kernel's seam form, which alone trims a
    closed surface: the loop as it was, the rim replaced by the rail (tops)
    cut open where it crosses the seam, the seam cut back to there."""
    W, size = rim.W, rim.size
    tol = 1e-5 * size
    es = [e for e, _ in loop]
    on = [any(e == x for x in rim.sel) for e in es]
    n = len(es)
    seams = [k for k in range(n) if not on[k] and sum(1 for x in es if x == es[k]) == 2]
    runs = [k for k in range(n) if on[k] and not on[k - 1]]          # where a run along the rim starts
    if sum(on) != len(rim.sel) or len(runs) != 1 or len(seams) != 2:
        raise NotARim("the chain is not a whole outline of the face")
    k0 = runs[0]
    k1 = next(k for k in range(k0, k0 + n) if not on[k % n]) % n      # the first edge after the run
    a, c = (k0 - 1) % n, k1                                            # the seam up to the rim, and back
    if a not in seams or c not in seams:
        raise NotARim("the rim is not between the two sides of the face's seam")
    oriented = lambda k: (W._edge_copy(es[k]) if loop[k][1] else W._reversed_curve(W._edge_copy(es[k])))
    up = oriented(a)                                                   # ends at the rim
    rail = _rings(W, tops, tol)
    if len(rail) != 1:
        raise NoFit("the rail on the face does not close")
    rail = rail[0]
    # where the rail crosses the seam: alternating feet from each rail piece's nearest sample
    # (both curves cross there, nearly square), the piece that meets it best
    foot = lambda c_, q_: W._p3(W.sm.curve_closest_point(c_, tuple(map(float, q_)))[0])
    best = None
    for j, cv in enumerate(rail):
        q = min((np.array(cv.evaluate(float(t)), float) for t in np.linspace(*cv.parameter_range(), 33)),
                key=lambda q_: float(np.linalg.norm(foot(up, q_) - q_)))
        for _ in range(30):
            s_ = foot(up, q)
            q2 = foot(cv, s_)
            if float(np.linalg.norm(q2 - q)) <= 1e-12 * size:
                break
            q = q2
        gap = float(np.linalg.norm(foot(up, q) - q))
        if best is None or gap < best[0]:
            best = (gap, j, q, foot(up, q))
    gap, j, q, s_ = best
    if gap > tol:
        raise NoFit("the rail on the face misses its seam")
    x = 0.5 * (s_ + q)
    start = np.array(up.start_point(), float)
    up_piece = W._xf_piece(up, start, x)
    down_piece = W._reversed_curve(up_piece)
    # the rail from x round to x, the way the rim ran in the loop
    cv = rail[j]
    p0, p1 = np.array(cv.start_point(), float), np.array(cv.end_point(), float)
    if float(np.linalg.norm(x - p1)) <= tol:          # (it crosses where two pieces meet)
        ring = rail[j + 1:] + rail[:j + 1]
    elif float(np.linalg.norm(x - p0)) <= tol:
        ring = rail[j:] + rail[:j]
    else:
        ring = [W._xf_piece(cv, x, p1)] + rail[j + 1:] + rail[:j] + [W._xf_piece(cv, p0, x)]

    def tan(c_):
        t0, t1 = c_.parameter_range()
        return np.array(c_.evaluate(float(t0 + 1e-3 * (t1 - t0))), float) - np.array(c_.evaluate(float(t0)), float)
    if float(tan(oriented(k0)) @ tan(ring[0])) < 0:
        ring = [W._reversed_curve(c_) for c_ in reversed(ring)]
    out = [down_piece]                           # (es[c]: from the rail back down the seam)
    for m in range(1, n):
        kk = (k1 + m) % n
        if kk == a:
            out.append(up_piece)
            out += ring
            break
        out.append(oriented(kk))
    return out


def _assembled(rim, strips, r, folds):
    """(the body with the strips in place of its rim, what was done)"""
    W, b, sm, ext, tol, size = rim.W, rim.b, rim.W.sm, rim.W.ext, rim.tol, rim.size
    loops, holed, gone = _cut_faces(rim, strips, r)
    A = rim.faces[rim.ia]
    la, found = [], False
    for loop in A.boundary_loops():
        es = [e for e, _ in loop]
        on = [any(e == x for x in rim.sel) for e in es]
        if any(on):
            tops = [x.top for s in strips for x in s.pieces if x.top is not None]
            if not all(on) or len(es) != len(rim.sel):
                la.append(_seam_outline(rim, loop, tops))
            else:
                la += _rings(W, tops, 1e-5 * size)
            found = True
        else:
            la.append([W._edge_copy(e) for e in es])
    if not found:
        raise NotARim("the chain is not an outline of the face")
    loops[rim.ia] = la
    built = []
    for i, ls in loops.items():
        srf = ext.surface_from_cvs(*W._srf_tuple(ext.surface_cvs(rim.faces[i].surface())))
        flat = [ext.curve_from_cvs(*W._cv_tuple(ext.curve_cvs(c))) for l in ls for c in l]
        if i != rim.ia and len(ls) > 1 and i not in holed:       # cut into several pieces: a face each
            k = 0
            for l in ls:
                built.append(ext.trim_surface_with_3d_curves_tol(srf, [len(l)], flat[k:k + len(l)], 10 * tol, 10 * tol))
                k += len(l)
            continue
        try:
            built.append(ext.trim_surface_with_3d_curves_tol(srf, [len(l) for l in ls], flat, 10 * tol, 10 * tol))
        except RuntimeError:                          # (a flat face with the rim as its hole)
            if not rim.faces[i].surface().is_planar():
                raise
            built.append(sm.create_planar_faces([ext.curve_from_cvs(*W._cv_tuple(ext.curve_cvs(c))) for l in ls for c in l]))
    built += [ext.brep_from_surface(ext.surface_from_cvs(*W._srf_tuple(ext.surface_cvs(x.S)))) for s in strips
              for x in s.pieces]
    out = b.copy()
    of = list(out.faces())
    drop = set(loops) | gone
    keep = [np.array(of[k].interior_point(), float) for k in range(len(of)) if k not in drop]
    ext.delete_faces(out, [of[k] for k in sorted(drop)])
    for x in built:
        ext.append_brep(out, x)
    was = sum(1 for e in b.edges() if len(e.faces()) < 2)
    for k in (10, 30, 100):                           # (two sides of a mitre near its end: the same curve, at
        out = sm.stitch_advanced(out, k * tol, squeeze_small_edges=False,      # a very different pace)
                                 making_manifold_solid=W._is_solid(b))[0]
        if sum(1 for e in out.edges() if len(e.faces()) < 2) == was:
            break
    if keep:
        try:
            sm.unify_normals(out, W._face_at(out, keep[0]), 100)
        except Exception:
            pass
    if W._is_solid(b) and not W._is_solid(out) or sum(1 for e in out.edges() if len(e.faces()) < 2) != was:
        raise NoFit("the fillet's pieces do not close")
    return out, {"strips": len(strips), "gone": len(gone), "mitres": len(folds)}
