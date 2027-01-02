"""SubD to BREP with semi-sharp creases (edge crease below 1: Blender's sharpness s = 10 crease^2, one less after
each subdivision step, smooth once it is gone), refined only where the crease needs it.

A cage face that no semi-sharp edge (and no n-gon) touches is what it always was: one bicubic span, or a star face.
The others:

  no star corner   one bicubic face, its knots halving towards the crease (1/2, 1/4 ... 2^-K, K = ceil(s)): beside a
                   crease of one sharpness running straight through, across it only; towards an end, a bend or a change
                   of sharpness both ways. Exactly the SubD, 4 x (4 + K) CVs by a plain crease.
  a star corner    split in four; the quarter at the star point split again until no semi-sharp edge touches it (K
                   steps), the other quarters as above. The faces round one star point are split alike, so the
                   last quarters meet in an ordinary star point, solved by subd_g2 (G1 or G2) like any other.
  a triangle or    split into its quads (one step); so are star faces beside it.
  n-gon

So the work and the faces grow with K, not with 4^K. Every face but the star quarters is exactly the SubD, and the
star quarters hold its rows along them: the T-junctions in between need no solving.

The cage is subdivided step by step, each time only the faces still unfinished and two rings of faces around them
(a step is right wherever a vertex has all its faces, so the inner ring stays right)."""
import math
import types

import numpy as np

try:
    from . import subd_core as sb
except ImportError:                       # (the worker: the solver imported on its own, its folder on sys.path)
    import subd_core as sb

FINEST = 1.5e-4      # a crease is rounded no finer than this, of the cage's size (the faces are sewn within 1e-5 of it)
EPS = 1e-6           # a sharpness this small is gone
_SPAN = np.array([0.07, 0.33, 0.67, 0.93])    # where each knot span is sampled: inside it, so inside one cell
_QUV = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def limited(V, F, semi):
    """(semi, n): the sharpness of the n edges whose faces' smallest side, halved that often, would fall below FINEST
    lowered to where it does not: their rounding then is that small instead of smaller still."""
    V = np.asarray(V, float)
    small = FINEST * (float(np.linalg.norm(np.ptp(V, 0))) or 1.0)
    near = {}
    for f in F:
        es = [(min(f[i], f[i - 1]), max(f[i], f[i - 1])) for i in range(len(f))]
        if any(e in semi for e in es):
            side = min(float(np.linalg.norm(V[a] - V[b])) for a, b in es)
            for e in es:
                near[e] = min(near.get(e, side), side)
    out, n = {}, 0
    for e, s in semi.items():
        if s > EPS:
            most = max(1, int(math.floor(math.log2(max(near.get(e, 0.0) / small, 1.0)))))
            n += math.ceil(s - EPS) > most
            out[e] = min(s, float(most))
    return out, n


def _step(M):
    """One Catmull-Clark step on a mesh state M (V, F, K, S, pin), F an array of quads or a list of any polygons."""
    if isinstance(M.F, np.ndarray):
        V, F, K, uv, pin, S = sb.cc_step(M.V, M.F, M.K, M.uv, M.pin, M.S)
        return V, F, K, uv, pin, S
    return _step_any(M)


def _step_any(M):
    """cc_step for a mesh with triangles and n-gons (its rules, its layout: the vertex points, the edge points, the
    face points; face k's children one after the other, child i at its corner i)."""
    V, F = M.V, M.F
    nv, m = len(V), len(F)
    cnt = np.array([len(f) for f in F])
    off = np.r_[0, np.cumsum(cnt)]
    vi = np.array([x for f in F for x in f], int)                  # the corners, face by face
    fi = np.repeat(np.arange(m), cnt)
    nxt = np.arange(len(vi)) + 1
    nxt[off[1:] - 1] = off[:-1]
    prv = np.empty(len(vi), int)
    prv[nxt] = np.arange(len(vi))
    fp = sb._scatter(fi, V[vi], m) / cnt[:, None]
    a, b = vi, vi[nxt]
    uk, inv = np.unique(np.minimum(a, b).astype(np.int64) * nv + np.maximum(a, b), return_inverse=True)
    inv = inv.ravel()
    ne = len(uk)
    ea, eb = (uk // nv).astype(int), (uk % nv).astype(int)
    hard = np.isin(uk, M.K) | (np.bincount(inv, minlength=ne) != 2)
    sh = np.zeros(ne)
    at = np.searchsorted(uk, M.S[0])
    sh[at] = M.S[1]
    sh[hard] = 0.0
    mid = 0.5 * (V[ea] + V[eb])
    w = np.where(hard, 1.0, np.minimum(sh, 1.0))[:, None]
    ep = w * mid + (1 - w) * 0.25 * (V[ea] + V[eb] + sb._scatter(inv, fp[fi], ne))
    val = np.bincount(ea, minlength=nv) + np.bincount(eb, minlength=nv)
    n = np.maximum(val, 1).astype(float)[:, None]
    Q = sb._scatter(vi, fp[fi], nv) / np.maximum(np.bincount(vi, minlength=nv), 1)[:, None]
    R = sb._scatter(np.r_[ea, eb], np.vstack([mid, mid]), nv)
    vp = sb.vertex_rule(V, ea, eb, hard, sh, (Q + 2 * R / n + (n - 3) * V) / n, val, M.pin)
    V2 = np.vstack([vp, ep, fp])
    n2 = len(V2)
    F2 = np.stack([vi, inv + nv, fi + nv + ne, inv[prv] + nv], 1)

    def halves(sel):
        return np.r_[np.minimum(ea[sel], nv + sel) * n2 + np.maximum(ea[sel], nv + sel),
                     np.minimum(eb[sel], nv + sel) * n2 + np.maximum(eb[sel], nv + sel)].astype(np.int64)
    go = np.nonzero(sh > 1)[0]
    sk, sv = halves(go), np.r_[sh[go] - 1, sh[go] - 1]
    o = np.argsort(sk)
    pin = None if M.pin is None else np.r_[M.pin, np.zeros(n2 - nv, bool)]
    return V2, F2, np.sort(halves(np.nonzero(np.isin(uk, M.K))[0])), np.zeros((len(F2), 4, 2)), pin, (sk[o], sv[o])


def _keep(M, sel):
    """The mesh state cut down to the faces sel (ascending)."""
    F = M.F[sel]
    used = np.unique(F)
    remap = -np.ones(len(M.V), np.int64)
    remap[used] = np.arange(len(used))

    def keys(k, vals=None):
        a, b = remap[k // len(M.V)], remap[k % len(M.V)]
        ok = (a >= 0) & (b >= 0)
        out = np.minimum(a[ok], b[ok]) * len(used) + np.maximum(a[ok], b[ok])
        o = np.argsort(out)
        return out[o] if vals is None else (out[o], vals[ok][o])
    return types.SimpleNamespace(V=M.V[used], F=remap[F], K=keys(M.K), S=keys(*M.S),
                                 pin=None if M.pin is None else M.pin[used], irr=M.irr[used], uv=M.uv[sel],
                                 leaf=M.leaf[sel], cand=M.cand[sel], root=M.root[sel], order=M.order[sel])


class _Edges:
    """A mesh's quads' half-edges ((face, side) is side from corner side to the next one: its twin, hard, its
    semi-sharpness s) and, at its vertices, how many edges there are, hard and semi-sharp ones, the largest
    sharpness, and where a crease of one sharpness runs straight through an ordinary vertex. polys: every face,
    triangles and n-gons too (None: F is all there is, and an edge of one face borders what was cut away)."""

    def __init__(self, V, F, K, S, polys=None):
        nv, m = len(V), len(F)
        a, b = F, np.roll(F, -1, axis=1)
        key = (np.minimum(a, b).astype(np.int64) * nv + np.maximum(a, b)).ravel()
        uk, inv, n = np.unique(key, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        o = np.argsort(inv, kind="stable")
        first = np.r_[0, np.cumsum(n)][:-1]
        self.twin = -np.ones(4 * m, int)
        two = n == 2
        h0, h1 = o[first[two]], o[first[two] + 1]
        self.twin[h0], self.twin[h1] = h1, h0
        if polys is None:
            vi, ek, hard = F.ravel(), uk, np.isin(uk, K) | (n != 2)
            k_out = key
            k_in = np.roll(key.reshape(m, 4), 1, axis=1).ravel()
        else:                                                      # (the open borders are all in K)
            vi = np.array([x for f in polys for x in f], int)
            k_out = np.array([min(f[i], f[(i + 1) % len(f)]) * nv + max(f[i], f[(i + 1) % len(f)])
                              for f in polys for i in range(len(f))], np.int64)
            k_in = np.array([min(f[i], f[i - 1]) * nv + max(f[i], f[i - 1]) for f in polys for i in range(len(f))], np.int64)
            ek = np.unique(k_out)
            hard = np.isin(ek, K)
        s = np.zeros(len(ek))
        if len(S[0]):
            at = np.minimum(np.searchsorted(ek, S[0]), len(ek) - 1)
            ok = ek[at] == S[0]
            s[at[ok]] = S[1][ok]
        s[hard] = 0.0
        side = np.searchsorted(ek, key).reshape(m, 4)
        self.hard, self.s = hard[side], s[side]
        ea, eb = (ek // nv).astype(int), (ek % nv).astype(int)
        cnt = lambda sel: np.bincount(ea[sel], minlength=nv) + np.bincount(eb[sel], minlength=nv)
        self.val, self.n_hard, self.n_semi = cnt(np.ones(len(ek), bool)), cnt(hard), cnt(s > 0)
        self.s_max, s_min = np.zeros(nv), np.full(nv, np.inf)
        for e in (ea, eb):
            np.maximum.at(self.s_max, e, s)
            np.minimum.at(s_min, e[s > 0], s[s > 0])
        both = (s[np.searchsorted(ek, k_out)] > 0) & (s[np.searchsorted(ek, k_in)] > 0)
        bend = np.bincount(vi, both, nv) > 0                       # two creases along one face: a bend, no straight run
        self.through = (self.val == 4) & (self.n_hard == 0) & (self.n_semi == 2) & ~bend & (self.s_max - s_min < 1e-9)


def _patches(V, F, E, pin, sel):
    """The 4 x 4 control points of the faces sel, whose surface is one bicubic: (len(sel), 4, 4, 3), (1, 1) at
    corner 0, the first index along side 0."""
    out = np.zeros((len(sel), 4, 4, 3))
    fs = F[sel]
    plain = ((E.val[fs] == 4) & (E.n_hard[fs] == 0)).all(1)
    f = sel[plain]
    if len(f):
        own = ((1, 1), (2, 1), (2, 2), (1, 2))
        # from corner i across side i, across side i - 1, across both
        ghost = (((1, 0), (0, 1), (0, 0)), ((3, 1), (2, 0), (3, 0)), ((2, 3), (3, 2), (3, 3)), ((0, 2), (1, 3), (0, 3)))
        G = np.zeros((len(f), 4, 4), int)
        turn = lambda h, k: 4 * (h // 4) + (h + k) % 4
        vert = F.ravel()
        for i in range(4):
            g = E.twin[4 * f + i]                                  # its side runs from corner i + 1 back to i
            h = E.twin[turn(g, 1)]                                 # the next face round corner i
            G[:, own[i][0], own[i][1]] = F[f, i]
            G[:, ghost[i][0][0], ghost[i][0][1]] = vert[turn(g, 2)]
            G[:, ghost[i][1][0], ghost[i][1][1]] = vert[turn(E.twin[4 * f + (i + 3) % 4], 3)]
            G[:, ghost[i][2][0], ghost[i][2][1]] = vert[turn(h, 3)]
        out[plain] = V[G]
    rest = sel[~plain]
    if len(rest):                                                  # by a crease or border: mirrored across it
        r = F[rest]
        grid = np.stack([np.stack([r[:, 0], r[:, 3]], 1), np.stack([r[:, 1], r[:, 2]], 1)], 1)
        out[~plain] = sb.Levels._extend(V, F, grid, 1, E.hard[rest], None, pin)
    return out


def _rings(F, nv, on, n):
    """The faces on (a mask) and n rings of faces around them."""
    for _ in range(n):
        v = np.zeros(nv, bool)
        v[F[on].ravel()] = True
        on = v[F].any(1)
    return on


def _graded(lo, hi):
    """Knots halving towards 0 (lo times) and towards 1 (hi times)."""
    inner = [2.0 ** -j for j in range(1, lo + 1)] + [1 - 2.0 ** -j for j in range(1, hi + 1)]
    return np.r_[[0.0] * 4, np.unique(inner), [1.0] * 4]


def _at(knots):
    br = np.unique(knots)
    return (br[:-1, None] + np.diff(br)[:, None] * _SPAN).ravel()


class Leaves:
    """The cage's faces as they will be built: .kind ("one": a bicubic span, "fine": bicubic with finer knots,
    "star": solved), .net, .knots, .root (its cage face), .order; and the star faces' meshes per level (.blocks)."""

    def __init__(self, V, F, sharp, semi, keep_corners=False):
        V = np.asarray(V, float)
        nv = len(V)
        quads = all(len(f) == 4 for f in F)
        sharp = sb.with_borders(F, sharp)
        key = lambda e: min(e) * nv + max(e)
        K = np.sort(np.array([key(e) for e in sharp], np.int64))
        sk = np.array([key(e) for e in semi], np.int64)
        o = np.argsort(sk)
        S = (sk[o], np.array(list(semi.values()), float)[o])
        count = np.bincount([x for f in F for x in f], minlength=nv)
        pin = (count == 1) if keep_corners else None
        m = len(F)
        M = types.SimpleNamespace(V=V, F=np.array(F, int) if quads else [tuple(f) for f in F], K=K, S=S, pin=pin,
                                  uv=np.tile(_QUV, (m, 1, 1)), leaf=-np.ones(m, int), cand=np.ones(m, bool),
                                  root=np.arange(m), order=np.zeros(m))
        self.size = float(np.linalg.norm(np.ptp(V, 0))) or 1.0
        self.kind, self.net, self.knots, self.root, self.order = [], [], [], [], []
        self.blocks, self.split_roots, self.residual = [], set(), 0.0
        self._at, self._sum, self._pinv = {}, {}, {}
        self._clamp = sb._clamping(1)[0]
        gon = np.zeros(nv, bool)                                   # the vertices of triangles and n-gons
        if quads:
            M.irr = np.zeros(nv, bool)
            M.irr[sorted(sb.Converter(V, [tuple(f) for f in F], sharp, keep_corners=keep_corners).irr)] = True
        else:
            V1, F1, K1, _, _, _ = _step_any(M)
            n1 = len(V1)
            c1 = sb.Converter(V1, [tuple(int(x) for x in f) for f in F1],
                              {(int(k // n1), int(k % n1)) for k in K1}, keep_corners=keep_corners)
            irr1 = np.zeros(n1, bool)
            irr1[sorted(c1.irr)] = True
            M.irr = irr1[:nv]
            gon[[x for f in F if len(f) != 4 for x in f]] = True
        for level in range(64):
            M = self._level(M, level, gon if level == 0 else np.zeros(len(M.V), bool))
            if M is None:
                break
            if level == 0 and not quads:
                M.irr = irr1[M.kept]                               # (the n-gons' middles are star points too)
        for i in self._sum:
            self._fit(i)

    def _new(self, kind, M, f, net=None, knots=None):
        self.kind.append(kind)
        self.net.append(net)
        self.knots.append(knots)
        self.root.append(int(M.root[f]))
        self.order.append((int(M.root[f]), float(M.order[f])))
        return len(self.kind) - 1

    def _level(self, M, level, gon):
        """Settle what this level can, and the next level's mesh of the rest (None: done)."""
        poly = not isinstance(M.F, np.ndarray)
        if poly:                                                   # (level 0 only: every face is a candidate)
            four = np.array([len(f) == 4 for f in M.F])
            quad_of = np.nonzero(four)[0]
            F = np.array([M.F[f] for f in quad_of], int).reshape(-1, 4)
            pick = lambda a: a[quad_of]
        else:
            F, pick = M.F, lambda a: a
        nv = len(M.V)
        E = _Edges(M.V, F, M.K, M.S, M.F if poly else None)
        fine = gon.copy()
        for k in (M.S[0] // nv, M.S[0] % nv):
            fine[k.astype(int)] = True
        cand, leaf, irr = pick(M.cand), pick(M.leaf), M.irr
        touch, star = fine[F].any(1), irr[F].any(1)
        split = cand & star & touch
        pulled = np.zeros(nv, bool)                                # star points whose faces are split: all of them
        if poly:
            pulled[np.nonzero(gon)[0]] = True
            pulled &= irr
        while True:
            pulled[F[split].ravel()] = True
            pulled &= irr
            more = cand & pulled[F].any(1)
            if (more <= split).all():
                break
            split |= more
        rest = cand & ~split
        ids = -np.ones(len(F), int)
        root = types.SimpleNamespace(root=pick(M.root), order=pick(M.order))
        one = np.nonzero(rest & ~star & ~touch)[0]
        k1 = np.r_[[0.0] * 4, [1.0] * 4]
        for f, G in zip(one, _patches(M.V, F, E, M.pin, one)):
            ids[f] = self._new("one", root, f, np.einsum("ia,jb,abc->ijc", self._clamp, self._clamp, G), (k1, k1))
        for f in np.nonzero(rest & star)[0]:
            ids[f] = self._new("star", root, f)
        for f in np.nonzero(rest & ~star & touch)[0]:
            leaf[f] = ids[f] = i = self._new("fine", root, f, knots=self._knots(F[f], E, f, gon))
            self._at[i] = tuple(_at(k) for k in self.knots[i])
            self._sum[i] = np.full((len(self._at[i][0]), len(self._at[i][1]), 3), np.nan)
        self.split_roots.update(int(r) for r in root.root[split])
        if poly:
            self.split_roots.update(int(r) for r in np.nonzero(~four)[0])
        # the cells of finer faces that are one bicubic now: sampled
        cell = leaf >= 0
        uv = pick(M.uv)
        done = np.nonzero(cell & ~touch)[0]
        for f, G in zip(done, _patches(M.V, F, E, M.pin, done)):
            self._sample(int(leaf[f]), uv[f], G)
        if (rest & star).any():
            near = _rings(F, nv, rest & star, 2)
            at = np.nonzero(near)[0]
            used = np.unique(F[at])
            remap = -np.ones(nv, int)
            remap[used] = np.arange(len(used))
            on = np.zeros(nv, bool)
            on[F[rest & star].ravel()] = True
            hard = {(int(k // nv), int(k % nv)) for k in M.K}
            self.blocks.append({
                "V": M.V[used], "F": [tuple(int(x) for x in remap[F[f]]) for f in at], "ids": ids[at],
                "sharp": {(int(remap[a]), int(remap[b])) for a, b in hard if remap[a] >= 0 and remap[b] >= 0},
                "irr": [int(x) for x in remap[np.nonzero(on & irr)[0]]],
                "pin": np.zeros(len(used), bool) if M.pin is None else M.pin[used]})
        # the next level: the unfinished faces and two rings around them subdivided, one ring kept
        open_ = split | (cell & touch)
        if poly:
            todo = ~four
            todo[quad_of[open_]] = True
            if not todo.any():
                return None
            V2, F2, K2, uv2, pin2, S2 = _step(M)                   # (all of it: a list of polygons)
            cnt = np.array([len(f) for f in M.F])
            par = np.repeat(np.arange(len(cnt)), cnt)
            nth = np.arange(len(par)) - np.repeat(np.r_[0, np.cumsum(cnt)[:-1]], cnt)
            sp, cl = ~four, np.zeros(len(four), bool)
            sp[quad_of[split]] = True
            cl[quad_of[cell & touch]] = True
            lf = -np.ones(len(four), int)
            lf[quad_of] = leaf
            is4 = four[par]
            full_uv = np.tile(_QUV, (len(par), 1, 1))
            c = _QUV[nth[is4]]
            full_uv[is4] = 0.5 * (c[:, None] + np.stack([c, _QUV[(nth[is4] + 1) % 4], 1 - c, _QUV[(nth[is4] + 3) % 4]], 1))
            uv2 = full_uv
            src = M
        else:
            if not open_.any():
                return None
            M.leaf = leaf
            around = _rings(F, nv, open_, 2)
            src = _keep(M, np.nonzero(around)[0])
            sp, cl, lf = split[around], (cell & touch)[around], src.leaf
            V2, F2, K2, uv2, pin2, S2 = _step(src)
            par = np.repeat(np.arange(len(src.F)), 4)
            nth = np.tile(np.arange(4), len(src.F))
        gone = S2[1] <= EPS
        N = types.SimpleNamespace(V=V2, F=F2, K=K2, S=(S2[0][~gone], S2[1][~gone]), pin=pin2, uv=uv2,
                                  irr=np.r_[src.irr, np.zeros(len(V2) - len(src.irr), bool)],
                                  cand=sp[par], leaf=np.where(cl[par], lf[par], -1), root=src.root[par],
                                  order=src.order[par] + nth * (1.0 / 64) ** (level + 1) if level < 8 else src.order[par])
        N.uv[N.cand] = _QUV
        for f in np.nonzero(N.leaf >= 0)[0]:                       # a cell without a sample in it: nothing to do
            lo, hi = N.uv[f].min(0), N.uv[f].max(0)
            su, sv = self._at[int(N.leaf[f])]
            if not (((su > lo[0]) & (su < hi[0])).any() and ((sv > lo[1]) & (sv < hi[1])).any()):
                N.leaf[f] = -1
        want = _rings(N.F, len(N.V), N.cand | (N.leaf >= 0), 2)
        if poly:
            inner = np.ones(len(N.F), bool)
        else:                                                      # (the outer ring's vertices lack faces)
            first = _rings(src.F, len(src.V), sp | cl, 1)
            inner = first[par]
        keep = np.nonzero(want & inner)[0]
        kept = np.unique(N.F[keep])
        N = _keep(N, keep)
        N.kept = kept
        return N

    def _knots(self, fv, E, f, gon):
        """A face's knots (u, v): halving towards the corners a semi-sharp edge (or an n-gon) touches."""
        d = np.zeros((2, 2), int)                                  # per direction, towards its start and its end
        for i, x in enumerate(fv):
            deep = int(math.ceil(E.s_max[x] - EPS)) if E.s_max[x] > EPS else 0
            ends = (int(i in (1, 2)), int(i in (2, 3)))
            along = None                                           # the direction a plain crease runs in
            if E.through[x]:
                along = i % 2 if E.s[f, i] > 0 else (i + 1) % 2    # (side i runs along u for i = 0, 2)
            for dr in (0, 1):
                n = max(0 if dr == along else deep, int(gon[x]))
                d[dr, ends[dr]] = max(d[dr, ends[dr]], n)
        return _graded(*d[0]), _graded(*d[1])

    def _sample(self, i, uv, G):
        """A finer face's samples in one of its cells (corners uv, control points G)."""
        su, sv = self._at[i]
        lo, hi = uv.min(0), uv.max(0)
        a, b = np.nonzero((su > lo[0]) & (su < hi[0]))[0], np.nonzero((sv > lo[1]) & (sv < hi[1]))[0]
        if not len(a) or not len(b):
            return
        e1, e3 = uv[1] - uv[0], uv[3] - uv[0]                      # the cell's own directions in the face's (u, v)
        h2 = float(e1 @ e1)
        U, W = su[a] - uv[0, 0], sv[b] - uv[0, 1]
        if abs(e1[0]) > abs(e1[1]):                                # turned by 0 or 180 degrees, or by 90 or 270
            A, B = sb._bspline4(U * e1[0] / h2), sb._bspline4(W * e3[1] / h2)
            X = np.einsum("ia,jb,abc->ijc", A, B, G)
        else:
            A, B = sb._bspline4(W * e1[1] / h2), sb._bspline4(U * e3[0] / h2)
            X = np.einsum("ja,ib,abc->ijc", A, B, G)
        self._sum[i][np.ix_(a, b)] = X

    def _fit(self, i):
        """A finer face's net from its samples (exact: its knots hold every cell)."""
        S = self._sum[i]
        if np.isnan(S).any():
            raise RuntimeError("a face by a semi-sharp edge was not sampled everywhere")
        P = []
        for k, s in zip(self.knots[i], self._at[i]):
            key = k.tobytes()
            if key not in self._pinv:
                B = sb.basis(k, s)
                self._pinv[key] = (B, np.linalg.pinv(B))
            P.append(self._pinv[key])
        net = np.einsum("ia,jb,abc->ijc", P[0][1], P[1][1], S, optimize=True)
        back = np.einsum("ia,jb,abc->ijc", P[0][0], P[1][0], net, optimize=True)
        self.residual = max(self.residual, float(np.abs(back - S).max()) / self.size)
        self.net[i] = net


class StarFaces(sb.Converter):
    """The star faces of every level as one cage for the solver: each level's with two rings of faces around them,
    side by side. Only the star faces are solved; the faces around them are the SubD (.leaf: the faces that are built
    as they are here: joins are measured between those)."""

    def __init__(self, leaves, angle_tol, curv_tol, keep_corners):
        V, F, sharp, irr, pin, ids = [], [], set(), set(), [], []
        at = 0
        for b in leaves.blocks:
            V.append(b["V"])
            F += [tuple(x + at for x in f) for f in b["F"]]
            sharp |= {(x + at, y + at) for x, y in b["sharp"]}
            irr |= {x + at for x in b["irr"]}
            pin.append(b["pin"])
            ids.append(b["ids"])
            at += len(b["V"])
        ids = np.concatenate(ids)
        self._setup(np.vstack(V), F, sb.with_borders(F, sharp), np.concatenate(pin), irr, leaves.size, angle_tol,
                    curv_tol, keep_corners)
        self.ids = ids
        self.leaf = {f for f, i in enumerate(ids) if i >= 0}
        self.known = {f: (leaves.net[i], leaves.knots[i]) for f, i in enumerate(ids) if i >= 0 and leaves.net[i] is not None}

    def _setup(self, V, F, sharp, pin, irr, size, angle_tol, curv_tol, keep_corners):
        super().__init__(V, F, sharp, angle_tol, curv_tol, keep_corners)
        self.pin, self.irr, self.size = pin, set(irr), size

    def _twin(self):
        c = StarFaces.__new__(StarFaces)
        c._setup(self.V, self.F, self.sharp, self.pin, self.irr, self.size, self.angle_tol, self.curv_tol,
                 self.keep_corners)
        return c

    def fresh_natural(self, L):
        new = L not in self.__dict__.setdefault("_fresh", {})
        nets, knots, corners = super().fresh_natural(L)
        if new and L == 0:
            for f, (net, kn) in self.known.items():
                nets[f], knots[f] = net, kn
        return nets, knots, corners


def build(V, F, sharp, semi, g2=True, angle_tol=0.05, curv_tol=0.02, degree=None, keep_corners=False, fast=False,
          prev=None, checks=True):
    """subd_core.build for a cage with semi-sharp edges ({edge: sharpness}, by limited())."""
    L = Leaves(V, F, sharp, semi, keep_corners)
    if L.residual > 1e-7:
        raise RuntimeError(f"a face by a semi-sharp edge is {L.residual:.1e} of the size off the SubD")
    uses = {}
    for f in F:
        for i in range(len(f)):
            e = (min(f[i], f[(i + 1) % len(f)]), max(f[i], f[(i + 1) % len(f)]))
            uses[e] = uses.get(e, 0) + 1
    if L.blocks:
        conv = StarFaces(L, angle_tol, curv_tol, keep_corners)
        nets, knots, st, conv = sb._build(conv, g2, macro=True, degree=degree, fast=fast, prev=prev, checks=checks)
        for f, i in enumerate(conv.ids):
            if i >= 0 and L.kind[i] == "star":
                L.net[i], L.knots[i] = nets[f], knots[f]
    else:
        conv = types.SimpleNamespace(size=L.size)
        st = {"normal": 0.0, "normal_all": 0.0, "curvature": 0.0 if g2 and checks else None,
              "deviation": 0.0 if checks else None, "star_points": 0, "split": 0, "t_junctions": 0, "degree": 3,
              "fallback": None, "layout_fallback": None, "solver": {}}
    conv.open = any(n != 2 for n in uses.values())
    order = sorted(range(len(L.kind)), key=lambda i: L.order[i])
    nets, knots = [L.net[i] for i in order], [L.knots[i] for i in order]
    st.update(cvs=sum(n.shape[0] * n.shape[1] for n in nets), faces=len(nets), semi_edges=len(semi),
              semi_split=len(L.split_roots), roots=[L.root[i] for i in order],
              split=sum(k == "star" for k in L.kind))
    return nets, knots, st, conv
