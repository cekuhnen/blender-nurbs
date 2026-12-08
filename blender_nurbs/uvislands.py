"""UV islands for BREP to Mesh: B-rep faces joined across smooth edges.

One island per B-rep face puts a seam along every tangent fillet, and a wood
or carbon texture breaks there. Here neighbouring faces that meet smoothly
(the edge between them not sharp) are joined into one island and flattened
together (facetex.unwrap: conformal start, then as rigid as possible, at true
size), as long as the island

  * stays a disc (Euler characteristic 1),
  * flattens with little stretch (area-weighted 90th percentile of each
    triangle's larger stretch, either way, under the limit) and no flipped
    triangles,
  * does not overlap itself in UV.

Pairs are tried longest shared edge first, so a fillet joins the faces it
rounds and a flat-fillet-flat chain unrolls into one straight sheet. Faces
are welded only along the pairs joined (a tree of faces): every other edge
they share stays a seam, so a ring of faces unrolls into one strip and a
filleted box into one net. A face is cut at its own periodic seam (a
cylinder side is a disc), never at a pole.

A face left on its own keeps its own (u, v) when they stretch little, else it
is flattened alone (a cylinder side becomes an exact 2 pi r x h rectangle).
Every island is turned so a texture is not mirrored on it (u, v right-handed
about the outward normal), flattened ones square to their main edge
direction, then all are laid out side by side at true size in metres; the
seams are exactly the edges where the UVs jump."""

import math

import numpy as np

from . import facetex


def mesh_data(me):
    """Arrays of a mesh: points, corner vertices, polygon starts and sizes, corner
    edges, polygon B-rep faces, corner UVs, edge vertices, sharp edges."""
    P, lv, ls, lt = facetex.mesh_arrays(me)
    nl, ne = len(me.loops), len(me.edges)
    le = np.empty(nl, np.int64)
    me.loops.foreach_get("edge_index", le)
    att = me.attributes.get("brep_face")
    fid = np.zeros(len(ls), np.int64)
    if att is not None:
        att.data.foreach_get("value", fid)
    uvl = me.uv_layers.get("UVMap")
    UV = np.zeros(nl * 2)
    if uvl is not None:
        uvl.data.foreach_get("uv", UV)
    ev = np.empty(ne * 2, np.int64)
    me.edges.foreach_get("vertices", ev)
    sharp = np.zeros(ne, bool)
    sa = me.attributes.get("sharp_edge")
    if sa is not None:
        sa.data.foreach_get("value", sharp)
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tri = np.empty(nt * 3, np.int64)
    me.loop_triangles.foreach_get("loops", tri)
    tpoly = np.empty(nt, np.int64)
    me.loop_triangles.foreach_get("polygon_index", tpoly)
    return {"P": P, "lv": lv, "ls": ls, "lt": lt, "le": le, "fid": fid, "UV": UV.reshape(-1, 2).astype(float),
            "ev": ev.reshape(-1, 2), "sharp": sharp, "tri": tri.reshape(-1, 3), "tri_poly": tpoly}


def _next_corner(ls, lt):
    """Polygon of every corner, and the next corner around its polygon."""
    nl = int(ls[-1] + lt[-1]) if len(ls) else 0
    lp = np.repeat(np.arange(len(ls)), lt)
    nc = np.arange(nl) + 1
    nc[ls + lt - 1] = ls
    return lp, nc


def _stretch(Pc, T, UVc):
    """(stretch, flipped area fraction, mirrored) of corner UVs UVc on the
    triangles T (corner indices, wound like their polygons) with corner
    points Pc: the area-weighted 90th percentile
    of max(s1, 1/s2) - 1 over the triangles, s1 >= s2 the singular values of
    the 3D -> UV map after scaling the UVs to true area; mirrored: most of the
    area maps left-handed about the outward normal."""
    if not len(T):
        return 0.0, 0.0, False
    p0, p1, p2 = Pc[T[:, 0]], Pc[T[:, 1]], Pc[T[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    n = np.cross(e1, e2)
    a2 = np.linalg.norm(n, axis=1)
    q0, q1, q2 = UVc[T[:, 0]], UVc[T[:, 1]], UVc[T[:, 2]]
    f1, f2 = q1 - q0, q2 - q0
    ok = (a2 > 1e-14 * max(float(a2.max()), 1e-300)) & np.isfinite(f1).all(axis=1) & np.isfinite(f2).all(axis=1)
    e1, e2, n, a2, f1, f2 = e1[ok], e2[ok], n[ok], a2[ok], f1[ok], f2[ok]
    if not len(a2):
        return 0.0, 0.0, False
    l1 = np.linalg.norm(e1, axis=1)
    ex = e1 / l1[:, None]
    ey = np.cross(n / a2[:, None], ex)
    x2, y2 = np.einsum("ij,ij->i", e2, ex), np.einsum("ij,ij->i", e2, ey)
    det_uv = f1[:, 0] * f2[:, 1] - f2[:, 0] * f1[:, 1]
    A3 = 0.5 * a2
    tot3, totuv = float(A3.sum()), float(np.abs(0.5 * det_uv).sum())
    if not math.isfinite(totuv) or totuv < 1e-30 * max(tot3, 1e-300):
        return 1e9, 1.0, False
    s = math.sqrt(tot3 / totuv)
    # J maps (x, y) in the triangle's plane to (u, v): J [l1 x2; 0 y2] = [f1 f2]
    i00, i01, i11 = 1.0 / l1, -x2 / (l1 * y2), 1.0 / y2
    a = s * f1[:, 0] * i00
    b = s * (f1[:, 0] * i01 + f2[:, 0] * i11)
    c = s * f1[:, 1] * i00
    dd = s * (f1[:, 1] * i01 + f2[:, 1] * i11)
    q = 0.5 * (a * a + b * b + c * c + dd * dd)       # singular values of [[a, b], [c, dd]]
    det = np.abs(a * dd - b * c)
    r = np.sqrt(np.maximum(q * q - det * det, 0.0))
    s1 = np.sqrt(q + r)
    s2 = np.sqrt(np.maximum(q - r, 0.0))
    worst = np.maximum(s1, 1.0 / np.maximum(s2, 1e-12)) - 1.0
    neg_area = float(A3[det_uv < 0].sum()) / tot3
    order = np.argsort(worst)
    cum = np.cumsum(A3[order]) / tot3
    k = min(int(np.searchsorted(cum, 0.9)), len(order) - 1)
    return float(worst[order[k]]), min(neg_area, 1.0 - neg_area), neg_area > 0.5


def _sub(d, polys):
    """Corner indices of the polygons `polys` (in their order) and their local
    polygon starts and sizes."""
    lt = d["lt"][polys]
    ls = np.cumsum(lt) - lt
    cs = np.repeat(d["ls"][polys] - ls, lt) + np.arange(int(lt.sum()))
    return cs, ls, lt


def _local_tris(d, polys, cs):
    """Blender's triangles of the polygons `polys` (concave n-gons too), as
    indices into the corners cs."""
    inpoly = np.zeros(len(d["ls"]), bool)
    inpoly[polys] = True
    loc = d.setdefault("_loc", np.full(len(d["lv"]), -1, np.int64))
    loc[cs] = np.arange(len(cs))
    T = loc[d["tri"][inpoly[d["tri_poly"]]]]
    loc[cs] = -1
    return T


def stretch(d, polys, UV):
    """_stretch of the full-mesh corner UVs UV on the polygons `polys`."""
    cs, _, _ = _sub(d, polys)
    return _stretch(d["P"][d["lv"][cs]], _local_tris(d, polys, cs), UV[cs])


def _edge_pairs(d):
    """The two corners on either side of each mesh edge used twice, matched by
    vertex: (edge ids, use counts, edges used twice, side 1 corners (a1, b1),
    side 2 corners at the same vertices (a2, b2))."""
    nc, le, lv = d["_nc"], d["le"], d["lv"]
    order = np.argsort(le, kind="stable")
    ue, start, cnt = np.unique(le[order], return_index=True, return_counts=True)
    two = cnt == 2
    c1, c2 = order[start[two]], order[start[two] + 1]
    same = lv[c1] == lv[c2]                 # (both sides run the same way: an unusual winding)
    a2 = np.where(same, c2, nc[c2])
    b2 = np.where(same, nc[c2], c2)
    return ue, cnt, ue[two], c1, nc[c1], a2, b2


def _links(d, eps=1e-5):
    """Corner pairs at one vertex across an edge that are one point of the
    surface: across a B-rep edge always, inside a face unless its own (u, v)
    jump there (its periodic seam). Stored per face (d["_lk_face"]: face ->
    link ids, each link under the face of its first corner)."""
    _, _, e2, a1, b1, a2, b2 = _edge_pairs(d)
    lp, fid, UV = d["_lp"], d["fid"], d["UV"]
    size = float(np.ptp(UV, axis=0).max()) if len(UV) else 1.0
    tol = eps * max(size, 1.0)
    diff = fid[lp[a1]] != fid[lp[a2]]
    # a seam jumps at both ends of an edge; at a pole (a whole edge of the
    # surface collapsed to one point) the corners differ at one end only
    cont = diff | (np.linalg.norm(UV[a1] - UV[a2], axis=1) <= tol) | (np.linalg.norm(UV[b1] - UV[b2], axis=1) <= tol)
    X, Y = np.concatenate([a1[cont], b1[cont]]), np.concatenate([a2[cont], b2[cont]])
    # corners of one face at one point with the same (u, v) are one point of it
    # even on two unwelded vertices (a crack in the mesh would split the face)
    Pc = d["P"][d["lv"]]
    psize = float(np.ptp(d["P"], axis=0).max()) or 1.0
    key = np.concatenate([np.round(Pc / (1e-7 * psize)), np.round(UV / tol), fid[lp][:, None]], axis=1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    dup = np.flatnonzero(first[inv] != np.arange(len(inv)))
    X, Y = np.concatenate([X, dup]), np.concatenate([Y, first[inv[dup]]])
    fx, fy = fid[lp[X]], fid[lp[Y]]
    nf = d["_nf"]
    code = np.where(fx == fy, -1, np.minimum(fx, fy) * nf + np.maximum(fx, fy))
    order = np.argsort(fx, kind="stable")
    uf, start, cnt = np.unique(fx[order], return_index=True, return_counts=True)
    d["_lk"] = (X, Y, fy, code)
    d["_lk_face"] = {int(f): order[s:s + c] for f, s, c in zip(uf, start, cnt)}


def _close_pairs(A, B):
    """Index pairs (i < j) of 2D segments A -> B whose boxes may touch, found
    through a grid of cells about two segment lengths wide (not all pairs)."""
    n = len(A)
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    size = float(np.ptp(np.vstack([lo, hi]), axis=0).max()) or 1.0
    L = np.linalg.norm(B - A, axis=1)
    cell = max(2.0 * float(np.median(L)), size / 64.0, 1e-12)
    eps = 1e-9 * size
    base = lo.min(axis=0) - 2.0 * eps
    i0 = np.floor((lo - eps - base) / cell).astype(np.int64)
    i1 = np.floor((hi + eps - base) / cell).astype(np.int64)
    span = i1 - i0 + 1
    cnt = span[:, 0] * span[:, 1]
    seg = np.repeat(np.arange(n), cnt)
    k = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    cx = i0[seg, 0] + k % span[seg, 0]
    cy = i0[seg, 1] + k // span[seg, 0]
    key = cx * (int(cy.max()) + 1 if len(cy) else 1) + cy
    order = np.argsort(key, kind="stable")
    key, seg = key[order], seg[order]
    pa, pb = [], []
    off = 1
    while off < len(key):
        same = key[off:] == key[:-off]
        if not same.any():
            break
        pa.append(seg[:-off][same])
        pb.append(seg[off:][same])
        off += 1
    if not pa:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    a, b = np.concatenate(pa), np.concatenate(pb)
    a, b = np.minimum(a, b), np.maximum(a, b)
    ab = np.unique(a * n + b)
    a, b = ab // n, ab % n
    a, b = a[a != b], b[a != b]
    box = ((lo[a] <= hi[b] + eps) & (hi[a] >= lo[b] - eps)).all(axis=1)
    return a[box], b[box]


class _Island:
    """A set of B-rep faces as one small mesh: its corners (local indices) and
    their nodes (corners that are one point: joined inside a face and across
    the face pairs in `joined`)."""

    def __init__(self, d, faces, joined):
        polys = np.sort(np.concatenate([d["_polys_of"][f] for f in faces]))
        self.polys = polys
        self.cs, self.ls, self.lt = _sub(d, polys)
        k = len(self.cs)
        loc = d["_loc"]
        loc[self.cs] = np.arange(k)
        X, Y, fy, code = d["_lk"]
        ids = [d["_lk_face"][f] for f in faces if f in d["_lk_face"]]
        ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
        inface = np.zeros(d["_nf"], bool)
        inface[faces] = True
        ids = ids[inface[fy[ids]]]
        cd = code[ids]
        weld = cd < 0
        if joined:
            weld |= np.isin(cd, np.fromiter(joined, np.int64))
        ids = ids[weld]
        x, y = loc[X[ids]], loc[Y[ids]]
        tids = np.concatenate([d["_tris_of"].get(f, np.zeros(0, np.int64)) for f in faces])
        self.T = loc[d["tri"][tids]]
        loc[self.cs] = -1
        _, self.node = np.unique(facetex.components(k, x, y), return_inverse=True)
        self.nn = int(self.node.max()) + 1 if k else 0
        nxt = np.arange(k) + 1
        nxt[self.ls + self.lt - 1] = self.ls
        self.nxt = nxt
        self.P = d["P"][d["lv"][self.cs]]

    def node_edges(self):
        a, b = self.node, self.node[self.nxt]
        return np.minimum(a, b) * (self.nn + 1) + np.maximum(a, b)

    def euler(self):
        """V - E + F (1 for a disc)."""
        return self.nn - len(np.unique(self.node_edges())) + len(self.polys)

    def flatten(self, iters):
        """UVs of the island's corners, flattened over its triangles."""
        Pn = np.zeros((self.nn, 3))
        Pn[self.node] = self.P
        tn = self.node[self.T].ravel()
        nt = len(self.T)
        UVt, _ = facetex.unwrap(Pn, tn, np.arange(0, 3 * nt, 3), np.full(nt, 3), np.zeros(nt, np.int64),
                                iters=iters, stitch=False)
        UVn = np.zeros((self.nn, 2))
        UVn[tn] = UVt
        return UVn[self.node]

    def stretch(self, UV):
        return _stretch(self.P, self.T, UV)

    def overlaps(self, UV):
        """True when the island's boundary crosses itself in UV."""
        e = self.node_edges()
        ue, cnt = np.unique(e, return_counts=True)
        cs = np.flatnonzero(np.isin(e, ue[cnt == 1]))
        if len(cs) < 4:
            return False
        nxt = self.nxt
        A, B = UV[cs], UV[nxt[cs]]
        va, vb = self.node[cs], self.node[nxt[cs]]
        a, b = _close_pairs(A, B)
        if not len(a):
            return False
        # segments sharing a vertex touch by design
        keep = ~((va[a] == va[b]) | (va[a] == vb[b]) | (vb[a] == va[b]) | (vb[a] == vb[b]))
        a, b = a[keep], b[keep]
        size = float(np.ptp(np.vstack([A, B]), axis=0).max()) or 1.0
        p, r = A[a], B[a] - A[a]
        q, sg = A[b], B[b] - A[b]
        den = r[:, 0] * sg[:, 1] - r[:, 1] * sg[:, 0]
        safe = np.where(np.abs(den) > 1e-300, den, 1e-300)
        qp = q - p
        t = (qp[:, 0] * sg[:, 1] - qp[:, 1] * sg[:, 0]) / safe
        u = (qp[:, 0] * r[:, 1] - qp[:, 1] * r[:, 0]) / safe
        tol = 1e-6
        return bool(((np.abs(den) > 1e-12 * size * size) & (t > tol) & (t < 1 - tol) & (u > tol) & (u < 1 - tol)).any())

    def good(self, UV, limit):
        """(passes, stretch, flipped, overlapping)."""
        if not np.isfinite(UV).all():
            return False, float("inf"), 1.0, False
        st, fl, _ = self.stretch(UV)
        ov = st <= limit and fl < 1e-3 and self.overlaps(UV)
        return st <= limit and fl < 1e-3 and not ov, st, fl, ov


def _prepare(d):
    """Corner helpers and the polygons of every B-rep face; the face ids."""
    d["_lp"], d["_nc"] = _next_corner(d["ls"], d["lt"])
    d["_loc"] = np.full(len(d["lv"]), -1, np.int64)
    d["_nf"] = int(d["fid"].max()) + 1 if len(d["fid"]) else 1
    d["_polys_of"] = {}
    order = np.argsort(d["fid"], kind="stable")
    uf, start, cnt = np.unique(d["fid"][order], return_index=True, return_counts=True)
    for f, s, c in zip(uf.tolist(), start.tolist(), cnt.tolist()):
        d["_polys_of"][f] = np.sort(order[s:s + c])
    tf = d["fid"][d["tri_poly"]]
    order = np.argsort(tf, kind="stable")
    uf2, start, cnt = np.unique(tf[order], return_index=True, return_counts=True)
    d["_tris_of"] = {int(f): order[s:s + c] for f, s, c in zip(uf2.tolist(), start.tolist(), cnt.tolist())}
    return [int(f) for f in uf]


def smooth_chains(d, limit=0.08, try_iters=15, final_iters=40):
    """Islands of B-rep faces: a list of (polygons, corners, their UVs, source)
    with source "own" (the face's own (u, v)) or "flat" (flattened). Also a
    report dict."""
    faces = _prepare(d)
    _links(d)
    fid, lp, nf = d["fid"], d["_lp"], d["_nf"]
    # smooth edges between two B-rep faces, their length per face pair
    _, _, e2, a1, _, a2, _ = _edge_pairs(d)
    f1, f2 = fid[lp[a1]], fid[lp[a2]]
    keep = (f1 != f2) & ~d["sharp"][e2]
    e2, f1, f2 = e2[keep], f1[keep], f2[keep]
    P = d["P"]
    ev = d["ev"][e2]
    length = np.linalg.norm(P[ev[:, 0]] - P[ev[:, 1]], axis=1)
    pair_len = {}
    for a, b, L in zip(np.minimum(f1, f2).tolist(), np.maximum(f1, f2).tolist(), length.tolist()):
        pair_len[(a, b)] = pair_len.get((a, b), 0.0) + L
    parent = {f: f for f in faces}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    members = {f: [f] for f in faces}
    joined = set()
    best = {}               # island root -> (its _Island, UVs of its last accepted flattening)
    rejected = set()
    why_not = []
    tried = accepted = 0
    for (a, b), L in sorted(pair_len.items(), key=lambda kv: -kv[1]):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        key = (frozenset(members[ra]), frozenset(members[rb]))
        if key in rejected:
            continue
        pc = a * nf + b
        joined.add(pc)
        isl = _Island(d, members[ra] + members[rb], joined)
        chi = isl.euler()
        ok, why = chi == 1, f"euler {chi}"
        if ok:
            tried += 1
            UV = isl.flatten(try_iters)
            ok, st, fl, ov = isl.good(UV, limit)
            why = f"stretch {st:.3f} flipped {fl:.4f} overlap {ov}"
        if not ok:
            joined.discard(pc)
            why_not.append(((a, b), why))
            if chi == 1:                        # (another pair may weld them along a better arc)
                rejected.add(key)
            continue
        accepted += 1
        parent[rb] = ra
        members[ra] = members[ra] + members.pop(rb)
        best.pop(rb, None)
        best[ra] = (isl, UV)
    # zip: two faces of one island that share a smooth edge they were not
    # welded along (a slit into the island, or a closing arc): weld it too
    # when the island stays a disc and flat enough
    zipped = 0
    for (a, b), L in sorted(pair_len.items(), key=lambda kv: -kv[1]):
        r = find(a)
        pc = a * nf + b
        if r != find(b) or pc in joined or r not in best:
            continue
        joined.add(pc)
        isl = _Island(d, members[r], joined)
        ok = isl.euler() == 1
        if ok:
            tried += 1
            UV = isl.flatten(try_iters)
            ok = isl.good(UV, limit)[0]
        if ok:
            best[r] = (isl, UV)
            zipped += 1
        else:
            joined.discard(pc)
    islands = []
    own = flat_alone = 0
    for r, fs in members.items():
        if len(fs) > 1:
            isl, UV = best[r]
            UV2 = isl.flatten(final_iters)
            if isl.good(UV2, limit * 1.5)[0]:
                UV = UV2                        # (else the quick flattening, which passed)
            islands.append((isl.polys, isl.cs, UV, "flat"))
            continue
        isl = _Island(d, fs, joined)
        own_uv = d["UV"][isl.cs]
        st, fl, _ = isl.stretch(own_uv)
        if (st > limit or fl >= 1e-3) and isl.euler() <= 1:       # (a disc, or one with holes)
            UV = isl.flatten(final_iters)
            ok, st2, _, _ = isl.good(UV, float("inf"))
            if ok and st2 < st:
                islands.append((isl.polys, isl.cs, UV, "flat"))
                flat_alone += 1
                continue
        islands.append((isl.polys, isl.cs, own_uv, "own"))
        own += 1
    report = {"islands": len(islands), "faces": len(faces), "pairs": len(pair_len), "tried": tried,
              "joined": accepted, "zipped": zipped, "own": own, "flat_alone": flat_alone, "rejected": why_not}
    return islands, report


def islands_per_face(d):
    """One island per B-rep face, its own (u, v)."""
    faces = _prepare(d)
    out = []
    for f in faces:
        polys = d["_polys_of"][f]
        cs, _, _ = _sub(d, polys)
        out.append((polys, cs, d["UV"][cs], "own"))
    return out, {"islands": len(out), "faces": len(out)}


def _hull(Q):
    """Convex hull of 2D points (monotone chain), counter-clockwise."""
    Q = np.unique(np.round(Q, 12), axis=0)
    if len(Q) < 3:
        return Q
    Q = Q[np.lexsort((Q[:, 1], Q[:, 0]))]

    def half(pts):
        out = []
        for p in pts:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(tuple(p))
        return out
    lo, hi = half(Q.tolist()), half(Q[::-1].tolist())
    return np.array(lo[:-1] + hi[:-1])


def _dominant_angle(A, B, share=0.3):
    """The direction (mod 90 degrees) most of the edge length A -> B runs in,
    or None when no direction holds `share` of it (within half a degree)."""
    D = B - A
    L = np.linalg.norm(D, axis=1)
    ok = L > 1e-12 * (float(L.max()) if len(L) else 1.0)
    if not ok.any():
        return None
    ang = np.arctan2(D[ok, 1], D[ok, 0]) % (0.5 * math.pi)
    w = L[ok]
    nb = 360                                # quarter-degree bins over 90 degrees
    h = np.bincount(np.minimum((ang / (0.5 * math.pi) * nb).astype(int), nb - 1), weights=w, minlength=nb)
    hs = h + np.roll(h, 1) + np.roll(h, -1) + np.roll(h, 2) + np.roll(h, -2)
    k = int(np.argmax(hs))
    if hs[k] < share * w.sum():
        return None
    sel = np.abs(((ang / (0.5 * math.pi) * nb) - k + nb / 2) % nb - nb / 2) <= 2.5
    ref = (k + 0.5) / nb * 0.5 * math.pi    # weighted mean around the peak (wrap-safe)
    dev = (ang[sel] - ref + 0.25 * math.pi) % (0.5 * math.pi) - 0.25 * math.pi
    return ref + float((dev * w[sel]).sum() / w[sel].sum())


def _turn(Q, ang):
    c, s = math.cos(ang), math.sin(ang)
    return Q @ np.array([[c, -s], [s, c]])          # turns by -ang


def upright(Q, A=None, B=None):
    """Q turned so the direction most of its edges (A -> B) run in lies on the
    axes (a flattened strip or box net sits square), else to its smallest
    bounding rectangle; the long side along u."""
    ang = _dominant_angle(A, B) if A is not None else None
    if ang is None:
        H = _hull(Q)
        if len(H) < 3:
            return Q
        E = np.roll(H, -1, axis=0) - H
        best = None
        for a in np.unique(np.round(np.arctan2(E[:, 1], E[:, 0]) % (0.5 * math.pi), 12)):
            w, h = np.ptp(_turn(H, a), axis=0)
            if best is None or w * h < best[0] - 1e-12 * best[0]:
                best = (w * h, a)
        ang = best[1]
    w, h = np.ptp(_turn(Q, ang), axis=0)
    if h > w:
        ang += 0.5 * math.pi
    return _turn(Q, ang)


def _quarter_turn(Pc, T, Q):
    """Q turned by the quarter turn that points +v most along the object's +Z
    (a texture stands upright on the sides), +u along +X where Z says little
    (tops and bottoms)."""
    if not len(T):
        return Q
    e1, e2 = Pc[T[:, 1]] - Pc[T[:, 0]], Pc[T[:, 2]] - Pc[T[:, 0]]
    f1, f2 = Q[T[:, 1]] - Q[T[:, 0]], Q[T[:, 2]] - Q[T[:, 0]]
    det = f1[:, 0] * f2[:, 1] - f2[:, 0] * f1[:, 1]
    ok = np.abs(det) > 1e-20
    e1, e2, f1, f2, det = e1[ok], e2[ok], f1[ok], f2[ok], det[ok]
    if not len(det):
        return Q
    # [e1 e2] = [Gu Gv] [f1 f2]: the 3D direction of +u and +v on each triangle
    Gu = (e1 * f2[:, 1:2] - e2 * f1[:, 1:2]) / det[:, None]
    Gv = (e2 * f1[:, 0:1] - e1 * f2[:, 0:1]) / det[:, None]
    w = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)

    def unit(G):
        return G / np.maximum(np.linalg.norm(G, axis=1), 1e-300)[:, None]
    su = (w[:, None] * unit(Gu)).sum(axis=0)
    sv = (w[:, None] * unit(Gv)).sum(axis=0)
    best = None
    for k in range(4):
        c, s = (1, 0, -1, 0)[k], (0, 1, 0, -1)[k]
        gu, gv = c * su - s * sv, s * su + c * sv        # +u, +v after turning the UVs by k quarter turns
        score = gv[2] + 1e-3 * gu[0]
        if best is None or score > best[0] + 1e-9 * w.sum():
            best = (score, c, s)
    _, c, s = best
    return Q @ np.array([[c, s], [-s, c]])


def layout(d, islands, gap_rel=0.02):
    """Corner UVs (metres) and corner piece ids: every island unmirrored,
    flattened ones turned square to their main edge direction (else their
    smallest box), long side along u, then laid out side by side, largest
    first."""
    nl = len(d["lv"])
    UV = np.zeros((nl, 2))
    piece = np.full(nl, -1, np.int64)
    for k, (polys, cs, Q, src) in enumerate(islands):
        if not len(cs):
            continue
        Q = np.array(Q, float)
        _, ls, lt = _sub(d, polys)
        Pc, T = d["P"][d["lv"][cs]], _local_tris(d, polys, cs)
        _, _, mirrored = _stretch(Pc, T, Q)
        if mirrored:
            Q[:, 0] = -Q[:, 0]
        if src == "flat":
            nxt = np.arange(len(cs)) + 1
            nxt[ls + lt - 1] = ls
            Q = upright(Q, Q, Q[nxt])
        Q = _quarter_turn(Pc, T, Q)
        UV[cs] = Q - Q.min(axis=0)
        piece[cs] = k
    total = 0.0
    for k in range(len(islands)):
        rows = piece == k
        if rows.any():
            total += float(np.prod(np.ptp(UV[rows], axis=0)))
    gap = gap_rel * math.sqrt(total) if total > 0 else 0.0
    facetex.shelf(UV, piece, gap=gap)
    return UV, piece


def seams_from_uvs(d, UV, eps=1e-5):
    """Per edge: True where the UVs jump across it or where it is open."""
    ue, cnt, e2, a1, b1, a2, b2 = _edge_pairs(d)
    seam = np.zeros(len(d["ev"]), bool)
    seam[ue[cnt != 2]] = True
    size = float(np.ptp(UV, axis=0).max()) if len(UV) else 1.0
    tol = eps * max(size, 1.0)
    jump = (np.linalg.norm(UV[a1] - UV[a2], axis=1) > tol) | (np.linalg.norm(UV[b1] - UV[b2], axis=1) > tol)
    seam[e2[jump]] = True
    return seam


def apply(me, mode="CHAINS", limit=0.08):
    """Island UVs and seams on a BREP to Mesh result (UVs in metres)."""
    if me.uv_layers.get("UVMap") is None or not len(me.polygons):
        return {}
    d = mesh_data(me)
    if mode == "CHAINS":
        islands, report = smooth_chains(d, limit=limit)
    else:
        islands, report = islands_per_face(d)
    UV, piece = layout(d, islands)
    me.uv_layers["UVMap"].data.foreach_set("uv", UV.astype(np.float32).ravel())
    me.edges.foreach_set("use_seam", seams_from_uvs(d, UV))
    report["pieces"] = piece
    return report


def pack(me, margin=0.02):
    """Scale the laid-out islands into 0-1 (proportions and true-size ratios kept)."""
    uvl = me.uv_layers.get("UVMap")
    if uvl is None or not len(me.loops):
        return
    UV = np.empty(len(me.loops) * 2)
    uvl.data.foreach_get("uv", UV)
    UV = UV.reshape(-1, 2)
    lo = UV.min(axis=0)
    ext = float(np.ptp(UV, axis=0).max()) or 1.0
    UV = (UV - lo) / ext * (1.0 - 2.0 * margin) + margin
    uvl.data.foreach_set("uv", UV.ravel())
