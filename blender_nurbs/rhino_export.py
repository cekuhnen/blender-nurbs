"""Rhino .3dm export (openNURBS, compiled into the kernel module).

Every NURBS object becomes a Rhino brep with its full topology: each face's
B-spline surface (rational when it has weights), each edge's 3D curve shared
by the faces that meet there, and each face's trims -- the kernel's own UV
trim curves, so Rhino gets the same trims the object has here. Collapsed
edges at poles become singular trims, a closed surface's seam two seam trims.
Faces whose normal is the other side of their surface's get Rhino's reversed
flag. Edge tolerances are measured (the largest gap between an edge and its
trims lifted onto their surfaces), as openNURBS cannot compute them itself.

Curve objects are written as NURBS curves (exact, one per spline), plain
meshes (optional; inside blocks always) as meshes with their modifiers applied.
Collections become layers, nested as the collections are, hidden ones hidden;
each object's colour is its viewport display colour. Materials (with their
textures and per-face materials), lights and cameras (as named views) are
written too (rhino_materials). Construction history is not written.
"""

import base64
import json
import math
import os

import numpy as np

from . import facetex, geom, instancer, store
from . import rhino_materials as rmat

# Rhino length units (ON::LengthUnitSystem) and metres per unit
UNITS = {"MM": (2, 0.001), "CM": (3, 0.01), "M": (4, 1.0), "IN": (8, 0.0254), "FT": (9, 0.3048)}
BLENDER_UNITS = {"MILLIMETERS": "MM", "CENTIMETERS": "CM", "METERS": "M", "INCHES": "IN", "FEET": "FT"}


def _pt(q):
    return (q.x, q.y, q.z) if hasattr(q, "x") else tuple(q)


def _curve_dict(d, X=None, dim=3):
    P = [tuple(map(float, p)) for p in d["points"]]
    if X is not None:
        P = [tuple(map(float, X(p))) for p in P]
    W = [float(w) for w in d["weights"]] if d.get("weights") else []
    if W and max(abs(w - 1.0) for w in W) <= 1e-12:
        W = []
    if dim == 2:
        P = [(p[0], p[1], 0.0) for p in P]
    return {"degree": int(d["degree"]), "points": P, "weights": W, "knots": [float(k) for k in d["knots"]]}


def _reverse(c):
    K = c["knots"]
    a, b = K[0], K[-1]
    return {**c, "points": c["points"][::-1], "weights": c["weights"][::-1],
            "knots": [a + b - k for k in reversed(K)]}


def _samples(c, n=9):
    """Points of a curve dict at n parameters across its domain."""
    p = c["degree"]
    U = c["knots"]
    W = c["weights"] or None
    t0, t1 = U[p], U[len(U) - p - 1]
    ts = np.linspace(t0, t1, n)
    ts[-1] = t1 - 1e-12 * max(1.0, abs(t1))
    return np.array([geom.eval_bspline(c["points"], W, U, p, t) for t in ts])


def _eval(surf, uv):
    """surf at (u, v) clamped into its domain (a UV trim may stray a hair outside it)."""
    (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
    return surf.evaluate(min(max(float(uv[0]), u0), u1), min(max(float(uv[1]), v0), v1))


def _unwrap_seam(c, surf, size):
    """A UV trim curve on a closed surface whose first or last points lie on the far side of the
    seam (at u = 1 where the curve runs on from u = 0: the same points in space) with those points
    moved to the near side, so the curve does not jump across the face."""
    P = [list(p) for p in c["points"]]
    n = len(P)
    if n < 3:
        return c
    doms = (surf.u_domain(), surf.v_domain())
    moved = False
    for k in (0, 1):
        lo, hi = map(float, doms[k])
        span = hi - lo
        if span <= 0.0:
            continue
        tol = 1e-4 * span
        for order in (range(n), range(n - 1, -1, -1)):          # the run at the start, then at the end
            idx = list(order)
            x = P[idx[0]][k]
            if abs(x - lo) <= tol:
                side, other = lo, hi
            elif abs(x - hi) <= tol:
                side, other = hi, lo
            else:
                continue
            m = 0
            while m < n and abs(P[idx[m]][k] - side) <= tol:
                m += 1
            if m >= n:
                break                                         # all of it on that side: a seam trim itself
            nxt = P[idx[m]][k]
            if abs(nxt - other) >= abs(nxt - side) or abs(nxt - other) > 0.25 * span:
                continue                                      # the curve runs on from this side
            run = idx[:m]
            far = [list(P[j]) for j in run]
            for q in far:
                q[k] = other
            if all(np.linalg.norm(np.array(_eval(surf, P[j]), float) - np.array(_eval(surf, q), float))
                   <= 1e-7 * size for j, q in zip(run, far)):
                for j, q in zip(run, far):
                    P[j] = q
                moved = True
    return {**c, "points": [tuple(p) for p in P]} if moved else c


def _nearest_on(at, p, lo, hi, n=257):
    """(t, distance) of the point at(t) of a curve nearest p, for t in [lo, hi]:
    the best of n samples, refined by golden section between its neighbours."""
    p = np.asarray(p, float)
    f = lambda t: float(np.linalg.norm(np.array(at(t), float) - p))
    ts = np.linspace(lo, hi, n)
    k = int(np.argmin([f(t) for t in ts]))
    x, y = ts[max(k - 1, 0)], ts[min(k + 1, n - 1)]
    g = (np.sqrt(5.0) - 1.0) / 2.0
    for _ in range(60):
        c, d = y - g * (y - x), x + g * (y - x)
        if f(c) < f(d):
            y = d
        else:
            x = c
    t = 0.5 * (x + y)
    return t, f(t)


def _domain(sd):
    """((u0, u1), (v0, v1)) of a surface dict: its knots' range."""
    pu, pv = sd["degree_u"], sd["degree_v"]
    Ku, Kv = sd["knots_u"], sd["knots_v"]
    return (Ku[pu], Ku[len(Ku) - pu - 1]), (Kv[pv], Kv[len(Kv) - pv - 1])


def _nice_up(x):
    """x rounded up to 1, 2 or 5 times a power of ten (a tolerance Rhino shows as such)."""
    e = math.floor(math.log10(x))
    for m in (1, 2, 5, 10):
        if m * 10.0 ** e >= x * (1 - 1e-9):
            return float(f"{m * 10.0 ** e:.12g}")
    return x


def _signed_area(chain):
    """Signed area of a closed UV polyline (counter-clockwise > 0)."""
    Q = np.vstack(chain)[:, :2]
    x, y = Q[:, 0], Q[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def fit_surface(surf, n=33):
    """Cubic B-spline interpolating a surface on an n x n grid of its own (u, v):
    for faces with no CV net (the kernel's exact offsets). The parameters are
    the surface's, so the face's trims stay where they are."""
    (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
    us, vs = np.linspace(u0, u1, n), np.linspace(v0, v1, n)
    Q = np.array([[surf.evaluate(u, v) for v in vs] for u in us], float)
    p = 3

    def knots(t):
        k = [t[0]] * (p + 1) + [float(np.mean(t[j:j + p])) for j in range(1, len(t) - p)] + [t[-1]] * (p + 1)
        return k

    Uu, Uv = knots(list(us)), knots(list(vs))
    Au = geom.interp_matrix(us, Uu, p, n)
    Av = geom.interp_matrix(vs, Uv, p, n)
    R = np.linalg.solve(Au, Q.reshape(n, -1)).reshape(n, n, 3)         # along u
    C = np.linalg.solve(Av, R.transpose(1, 0, 2).reshape(n, -1)).reshape(n, n, 3).transpose(1, 0, 2)
    return {"degree_u": p, "degree_v": p, "count_u": n, "count_v": n,
            "points": [tuple(map(float, C[i, j])) for i in range(n) for j in range(n)], "weights": [],
            "knots_u": Uu, "knots_v": Uv}


class BrepWriter:
    """write_3dm brep data of a kernel brep, through X (local -> file units)."""

    def __init__(self, ext):
        self.ext = ext
        self.approximated = 0
        self.skipped_faces = 0
        self.max_edge_tol = 0.0

    def brep(self, brep, A, t):
        from .square import _edge_curve, _foot
        ext = self.ext
        X = lambda p: A @ np.asarray(p, float) + t
        sA = float(np.linalg.norm(A, 2)) or 1.0
        verts = list(brep.vertices())
        edges = list(brep.edges())
        faces = list(brep.faces())
        size = float(np.linalg.norm(np.ptp(np.array(brep.bounding_box(), float), axis=0))) or 1.0
        tiny = 1e-7 * size                 # an edge this short is a point (a pole): a singular trim

        Vl = [np.array(_pt(v.point()), float) for v in verts]
        V = [tuple(map(float, X(p))) for p in Vl]

        # edges: the exact 3D curve from the edge's start vertex to its end vertex (written
        # once the faces' trims are known: see below)
        # every face's loops first: they give each edge's own vertices (by index, so two
        # vertices at one point -- an edge left unstitched -- are told apart)
        face_loops = [ext.face_trim_loops(brep, f) for f in faces]
        ev = {}
        for loops in face_loops:
            for L in loops:
                for u in L["uses"]:
                    if u["edge"] >= 0 and u["v0"] >= 0 and u["v1"] >= 0:
                        ev.setdefault(u["edge"], (u["v0"], u["v1"]))
        E, eindex, degenerate = [], {}, set()
        for i, e in enumerate(edges):
            if e.length() <= tiny:
                degenerate.add(i)
                continue
            d = ext.curve_cvs(_edge_curve(e))
            a, b = np.array(d["points"][0], float), np.array(d["points"][-1], float)
            if i in ev:
                i0, i1 = ev[i]
            else:
                i0 = self._vertex_index(verts, e.start_vertex(), Vl, a)
                i1 = self._vertex_index(verts, e.end_vertex(), Vl, b)
            if np.linalg.norm(Vl[i0] - a) > np.linalg.norm(Vl[i1] - a) + 1e-12:
                i0, i1 = i1, i0              # the curve runs from the edge's end vertex
            eindex[i] = len(E)
            E.append({"v": (i0, i1), "tol": 0.0, "_edge": e, "_local": d, "_moved": None})

        S, F = [], []
        kept = self.kept = []                  # the kernel face each written face is (per-face materials)
        for fi, (f, face_loop) in enumerate(zip(faces, face_loops)):
            surf = f.surface()
            try:
                sd = ext.surface_cvs(surf)
                sdict = {"degree_u": sd["degree_u"], "degree_v": sd["degree_v"], "count_u": sd["count_u"],
                         "count_v": sd["count_v"], "points": [tuple(map(float, X(p))) for p in sd["points"]],
                         "weights": [float(w) for w in sd["weights"]] if sd.get("weights") else [],
                         "knots_u": list(sd["knots_u"]), "knots_v": list(sd["knots_v"])}
                if sdict["weights"] and max(abs(w - 1.0) for w in sdict["weights"]) <= 1e-12:
                    sdict["weights"] = []
            except Exception:
                sdict = fit_surface(surf)
                sdict["points"] = [tuple(map(float, X(p))) for p in sdict["points"]]
                self.approximated += 1
            # Rhino's reversed flag: the face's outward normal against the surface's own
            rev = False
            try:
                uv = _foot(surf, np.array(f.interior_point(), float))
                n_out = np.array(f.outward_normal_at_uv(*uv), float)
                _, su, sv = surf.derivatives(*uv)
                rev = float(np.cross(su, sv) @ n_out) < 0
            except Exception:
                pass
            if np.linalg.det(A) < 0:          # a mirroring transform turns the surface's normal round
                rev = not rev
            loops = []
            for L in face_loop:
                trims, chain = [], []
                for u in L["uses"]:
                    if u["uv"] is None:
                        raise ValueError("an edge has no UV trim curve")
                    c = _unwrap_seam(_curve_dict(u["uv"], dim=2), surf, size)
                    if not u["same"]:
                        c = _reverse(c)
                    ei = u["edge"]
                    if ei in degenerate or ei not in eindex:
                        vi = u["v0"] if u["v0"] >= 0 else u["v1"]
                        trims.append({"curve": c, "edge": -1, "vertex": vi})
                    else:
                        trims.append({"curve": c, "edge": eindex[ei], "rev3d": not u["same"], "_surf": surf})
                    chain.append(_samples(c))
                if not trims:
                    continue
                trims = self._mend_collapsed(trims, surf, E, size, _domain(sdict))
                trims = self._fix_seams(trims, _domain(sdict))
                if not trims:
                    continue
                chain = [_samples(tr["curve"]) for tr in trims]
                # openNURBS: outer loops counter-clockwise in (u, v), inner ones clockwise
                ccw = _signed_area(chain) > 0
                if ccw != bool(L["outer"]):
                    trims = [self._flip_trim(tr) for tr in reversed(trims)]
                trims = self._repair_loop(trims, surf, E, size, _domain(sdict))
                loops.append({"outer": bool(L["outer"]), "trims": trims})
            loops.sort(key=lambda l: not l["outer"])
            if not loops or not loops[0]["outer"]:
                self.skipped_faces += 1            # nothing left of it (a sliver face of only a slit)
                continue
            F.append({"surface": len(S), "rev": rev, "loops": loops})
            S.append(sdict)
            kept.append(fi)

        # consecutive trims of a loop share their vertex in Rhino: two vertices the kernel
        # keeps apart there (at one point, where an edge was left unstitched) become one
        parent = list(range(len(V)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def trim_vertex(tr, end):
            if tr["edge"] < 0:
                return tr["vertex"]
            v = E[tr["edge"]]["v"]
            return v[1 - end] if tr["rev3d"] else v[end]

        for f in F:
            for L in f["loops"]:
                T = L["trims"]
                for k, tr in enumerate(T):
                    a, b = find(trim_vertex(tr, 1)), find(trim_vertex(T[(k + 1) % len(T)], 0))
                    if a != b and np.linalg.norm(Vl[a] - Vl[b]) <= 1e-7 * size:
                        parent[max(a, b)] = min(a, b)
        used = sorted({find(i) for e in E for i in e["v"]} |
                      {find(tr["vertex"]) for f in F for L in f["loops"] for tr in L["trims"] if tr["edge"] < 0})
        new = {r: k for k, r in enumerate(used)}
        V = [V[r] for r in used]
        for e in E:
            e["v"] = (new[find(e["v"][0])], new[find(e["v"][1])])
        for f in F:
            for L in f["loops"]:
                for tr in L["trims"]:
                    if tr["edge"] < 0:
                        tr["vertex"] = new[find(tr["vertex"])]

        # where the faces' trims put each edge's ends: an end that every face using the edge
        # puts at one point off the curve's end (the kernel's edge range runs past, or stops
        # short of, the trims) moves there along the underlying curve
        ends = {}
        for f in F:
            for L in f["loops"]:
                for tr in L["trims"]:
                    surf = tr.get("_surf")
                    if tr["edge"] < 0 or surf is None:
                        continue
                    P = tr["curve"]["points"]
                    q0, q1 = (np.array(_eval(surf, P[j][:2]), float) for j in (0, -1))
                    if tr["rev3d"]:
                        q0, q1 = q1, q0
                    s0, s1 = ends.setdefault(tr["edge"], ([], []))
                    s0.append(q0)
                    s1.append(q1)
        for ei, e in enumerate(E):
            d = e["_local"]
            if e["v"][0] != e["v"][1] and ei in ends:
                r = self._trim_range(ext, e["_edge"], d, ends[ei], 1e-7 * size)
                if r is not None:
                    try:
                        moved = _edge_curve(e["_edge"], *r)
                        d = ext.curve_cvs(moved)
                        e["_moved"] = moved
                    except Exception:
                        pass
            c = _curve_dict(d, X)
            if e["v"][0] == e["v"][1] and c["points"][0] != c["points"][-1]:
                P = list(c["points"])          # one vertex at both ends: the curve is closed there
                P[-1] = P[0]
                c["points"] = P
            e["curve"] = c
            e["_ends"] = (np.array(d["points"][0], float), np.array(d["points"][-1], float))

        # edge tolerances: how far each trim, lifted onto its surface, strays from its edge,
        # and its ends from the edge's ends (openNURBS checks both)
        for f in F:
            for L in f["loops"]:
                for tr in L["trims"]:
                    surf = tr.pop("_surf", None)
                    if tr["edge"] < 0 or surf is None:
                        continue
                    e = E[tr["edge"]]
                    P = tr["curve"]["points"]
                    ea, eb = e["_ends"][::-1] if tr["rev3d"] else e["_ends"]
                    gap = max(float(np.linalg.norm(np.array(_eval(surf, P[0][:2]), float) - ea)),
                              float(np.linalg.norm(np.array(_eval(surf, P[-1][:2]), float) - eb)))
                    for uv in _samples(tr["curve"], 9):
                        q = _eval(surf, uv)
                        if e["_moved"] is not None:          # measured against the curve written
                            g = _nearest_on(e["_moved"].evaluate, q, *e["_moved"].parameter_range())[1]
                        else:
                            g = float(e["_edge"].closest_point(tuple(map(float, q)))[2])
                            if g > 1e-6 * size:
                                # the kernel's search can settle on a far local minimum (an arc
                                # past 360 degrees): checked by sampling the whole edge
                                g = min(g, _nearest_on(e["_edge"].point_at, q, *e["_edge"].parameter_range())[1])
                        gap = max(gap, g)
                    e["tol"] = max(e["tol"], gap * sA)
        for e in E:
            for k in ("_edge", "_moved", "_local", "_ends"):
                e.pop(k, None)
            e["tol"] = max(1.2 * e["tol"], 1e-9 * size * sA)
            self.max_edge_tol = max(self.max_edge_tol, e["tol"])
        return {"surfaces": S, "vertices": V, "edges": E, "faces": F}

    @staticmethod
    def _mend_collapsed(trims, surf, E, size, domain):
        """A trim that is a point in (u, v) though its edge is not (the kernel projected
        the edge onto a closed surface and put both its ends on the seam): the straight
        UV line from the previous trim's end to the next one's start, when that line,
        lifted onto the surface, lies on the edge."""
        (u0, u1), (v0, v1) = domain
        spans = np.array([max(u1 - u0, 1e-300), max(v1 - v0, 1e-300)])
        n = len(trims)
        out = list(trims)
        for k, tr in enumerate(trims):
            if tr["edge"] < 0 or n < 3:
                continue
            e = E[tr["edge"]]["_edge"]
            if e.length() <= 1e-6 * size:
                continue
            # its ends, lifted onto the surface, against the edge's ends (in the trim's direction)
            P = tr["curve"]["points"]
            t0, t1 = e.parameter_range()
            s3, e3 = np.array(e.point_at(t0), float), np.array(e.point_at(t1), float)
            if tr["rev3d"]:
                s3, e3 = e3, s3
            if max(float(np.linalg.norm(np.array(_eval(surf, P[0][:2]), float) - s3)),
                   float(np.linalg.norm(np.array(_eval(surf, P[-1][:2]), float) - e3))) <= 1e-6 * size:
                continue
            a = np.array(out[k - 1]["curve"]["points"][-1][:2], float)
            b = np.array(trims[(k + 1) % n]["curve"]["points"][0][:2], float)
            if float(np.max(np.abs(a - b) / spans)) <= 1e-9:
                continue
            on_edge = all(float(e.closest_point(tuple(map(float, _eval(surf, a + s * (b - a)))))[2]) <= 1e-6 * size
                          for s in (0.0, 0.25, 0.5, 0.75, 1.0))
            if on_edge:
                out[k] = {**tr, "curve": {"degree": 1, "points": [(float(a[0]), float(a[1]), 0.0),
                                                                  (float(b[0]), float(b[1]), 0.0)],
                                          "weights": [], "knots": [0.0, 0.0, 1.0, 1.0]}}
        return out

    @staticmethod
    def _fix_seams(trims, domain):
        """Trims of one edge used twice in a loop.

        * A seam (the edge runs along two opposite sides of a closed surface): when
          one of its UV curves lies on a side and the other does not (the kernel
          dropped that one across the face), the other is rebuilt from the first,
          moved to the opposite side and run back.
        * A slit (the edge run there and straight back, inside the face): Rhino
          has no such trims; when the two uses follow each other, both go."""
        (u0, u1), (v0, v1) = domain
        lo, hi = (u0, v0), (u1, v1)
        tol = [1e-4 * max(hi[k] - lo[k], 1e-300) for k in (0, 1)]     # per direction: a sliver face's
                                                                        # short side is not a point

        def side(c):
            P = c["points"]
            for k in (0, 1):
                for val in (lo[k], hi[k]):
                    if all(abs(p[k] - val) <= tol[k] for p in P):
                        return k, val
            return None

        by_edge = {}
        for i, tr in enumerate(trims):
            if tr["edge"] >= 0:
                by_edge.setdefault(tr["edge"], []).append(i)
        drop = set()
        for e, ix in by_edge.items():
            if len(ix) != 2:
                continue
            i, j = ix
            si, sj = side(trims[i]["curve"]), side(trims[j]["curve"])
            if (si is None) != (sj is None):
                good, bad = (i, j) if si is not None else (j, i)
                k, val = si if si is not None else sj
                other = hi[k] if abs(val - lo[k]) <= tol[k] else lo[k]
                c = trims[good]["curve"]
                moved = {**c, "points": [tuple(other if d == k else p[d] for d in range(2)) + (0.0,) for p in c["points"]]}
                trims[bad] = {**trims[bad], "curve": _reverse(moved), "rev3d": not trims[good]["rev3d"]}
            elif si is not None and si == sj:
                # both on one side (the kernel gave both uses one curve): the use that does not
                # meet its neighbours there belongs on the opposite side
                n = len(trims)

                def gap(m):
                    a = np.array(trims[(m - 1) % n]["curve"]["points"][-1][:2], float)
                    b = np.array(trims[(m + 1) % n]["curve"]["points"][0][:2], float)
                    P = trims[m]["curve"]["points"]
                    return float(np.linalg.norm(a - P[0][:2]) + np.linalg.norm(b - np.array(P[-1][:2], float)))
                bad = i if gap(i) > gap(j) else j
                k, val = si
                other = hi[k] if abs(val - lo[k]) <= tol[k] else lo[k]
                c = trims[bad]["curve"]
                trims[bad] = {**trims[bad], "curve": {**c, "points": [
                    tuple(other if d == k else p[d] for d in range(2)) + (0.0,) for p in c["points"]]}}
            elif si is None and sj is None:
                n = len(trims)
                if (j - i) % n in (1, n - 1):
                    drop.update((i, j))
        return [tr for i, tr in enumerate(trims) if i not in drop]

    @staticmethod
    def _repair_loop(trims, surf, E, size, domain):
        """Close a loop in (u, v) the way openNURBS checks it.

        * A collapsed edge (a pole) is a singular trim: a straight line on the
          side of the domain it lies on (dropped when it lies on none).
        * Where the loop jumps along a side of the domain that is one point in
          space (the kernel keeps no edge at a sphere's poles), a singular trim
          is added there, at the vertex the loop passes.
        * The small gaps left between trims (the kernel fits each UV curve on
          its own) are closed by moving the next trim's first CV onto the
          previous trim's end (or a regular trim's last CV onto a singular one)."""
        (u0, u1), (v0, v1) = domain
        sides = [(0, u0), (0, u1), (1, v0), (1, v1)]
        ISO = {(0, 0): 3, (1, 0): 4, (0, 1): 5, (1, 1): 6}        # ON_Surface::ISO: W, S, E, N
        spans = np.array([max(u1 - u0, 1e-300), max(v1 - v0, 1e-300)])
        tol = 1e-4 * spans                  # per direction: a sliver face's short side is not a point

        def nd(a, b):
            """Distance in (u, v) relative to the domain, per direction."""
            return float(np.max(np.abs((np.asarray(a, float)[:2] - np.asarray(b, float)[:2]) / spans)))

        def snap(c):
            """A curve along a side of the domain put exactly on it, and its ends onto
            the sides they touch (a seam, a boundary trim, a corner meet exactly)."""
            P = [list(p) for p in c["points"]]
            for k, val in sides:
                if all(abs(p[k] - val) <= tol[k] for p in P):
                    for p in P:
                        p[k] = val
            for p in (P[0], P[-1]):
                for k, val in sides:
                    if abs(p[k] - val) <= tol[k]:
                        p[k] = val
            return {**c, "points": [tuple(p) for p in P]}

        trims = [{**tr, "curve": snap(tr["curve"])} for tr in trims]

        def side_of(a, b):
            for k, val in sides:
                if abs(a[k] - val) <= tol[k] and abs(b[k] - val) <= tol[k]:
                    return k, val
            return None

        def collapsed(a, b):
            pa, pb, pm = (np.array(_eval(surf, x), float) for x in (a, b, 0.5 * (a + b)))
            return max(np.linalg.norm(pa - pb), np.linalg.norm(pa - pm)) <= 1e-7 * size

        def line(a, b, sd):
            a, b = np.array(a, float), np.array(b, float)
            a[sd[0]] = b[sd[0]] = sd[1]
            return {"degree": 1, "points": [(float(a[0]), float(a[1]), 0.0), (float(b[0]), float(b[1]), 0.0)],
                    "weights": [], "knots": [0.0, 0.0, 1.0, 1.0]}

        def iso(sd):
            k, val = sd
            return ISO[(k, 0 if val == (u0, v0)[k] else 1)]

        def ends(tr):
            P = tr["curve"]["points"]
            return np.array(P[0][:2], float), np.array(P[-1][:2], float)

        def end_vertex(tr):
            return tr["vertex"] if tr["edge"] < 0 else E[tr["edge"]]["v"][0 if tr["rev3d"] else 1]

        kept = []
        for tr in trims:
            if tr["edge"] < 0:
                a, b = ends(tr)
                sd = side_of(a, b)
                if sd is None or nd(a, b) <= 1e-9:
                    continue
                tr = {**tr, "curve": line(a, b, sd), "iso": iso(sd)}
            kept.append(tr)
        out = []
        for k, tr in enumerate(kept):
            out.append(tr)
            a, b = ends(tr)[1], ends(kept[(k + 1) % len(kept)])[0]
            if nd(a, b) <= 1e-6:
                continue
            sd = side_of(a, b)
            if sd is not None and collapsed(a, b):
                out.append({"curve": line(a, b, sd), "edge": -1, "vertex": end_vertex(tr), "iso": iso(sd)})
        n = len(out)
        for k in range(n):
            cur, nxt = out[k], out[(k + 1) % n]
            a, b = tuple(cur["curve"]["points"][-1]), tuple(nxt["curve"]["points"][0])
            if a == b or (cur["edge"] < 0 and nxt["edge"] < 0):
                continue
            if nxt["edge"] < 0:                     # keep the singular line exact: move the regular trim's end
                P = list(cur["curve"]["points"])
                P[-1] = b
                cur["curve"] = {**cur["curve"], "points": P}
            else:
                P = list(nxt["curve"]["points"])
                P[0] = a
                nxt["curve"] = {**nxt["curve"], "points": P}
        return out

    @staticmethod
    def _flip_trim(tr):
        out = {**tr, "curve": _reverse(tr["curve"])}
        if tr["edge"] >= 0:
            out["rev3d"] = not tr["rev3d"]
        return out

    @staticmethod
    def _trim_range(ext, e, d, ends, tol):
        """(t0, t1) on the edge's underlying curve (extended past its ends if need be)
        where the trims put the edge's ends, for an end that all the edge's trims put
        at one point farther than tol from the curve's end (d: the curve over the
        edge's range). An end moves only when that brings it clearly closer. None:
        nothing to move."""
        from .kernel.natext import curve_point
        cur = (np.array(d["points"][0], float), np.array(d["points"][-1], float))
        targets = []
        for k in (0, 1):
            Q = np.array(ends[k], float)
            m = Q.mean(axis=0)
            spread = float(np.max(np.linalg.norm(Q - m, axis=1)))
            gap = float(np.linalg.norm(m - cur[k]))
            targets.append((m, gap) if gap > tol and spread < 0.25 * gap else None)
        if targets == [None, None]:
            return None
        try:
            dd = ext.curve_cvs(e.curve())
        except Exception:
            return None
        deg, U = int(dd["degree"]), [float(k) for k in dd["knots"]]
        P = np.array(dd["points"], float)
        w = np.array(dd["weights"], float) if dd.get("weights") else np.ones(len(P))
        Pw = [np.append(P[i] * w[i], w[i]) for i in range(len(P))]
        at = lambda t: curve_point(Pw, U, deg, t)
        t0, t1 = e.parameter_range()
        L = t1 - t0
        lo, hi = U[deg] - L, U[len(U) - deg - 1] + L
        r = [t0, t1]
        for k in (0, 1):
            if targets[k] is None:
                continue
            m, gap = targets[k]
            t, dist = _nearest_on(at, m, lo, hi)
            if dist < 0.5 * gap and abs(t - r[k]) <= L:
                r[k] = t
        if r == [t0, t1] or not r[0] < r[1]:
            return None
        return tuple(r)

    @staticmethod
    def _vertex_index(verts, v, V, p):
        for i, w in enumerate(verts):
            if v is not None and w == v:
                return i
        return int(np.argmin([np.linalg.norm(np.array(q) - p) for q in V]))


# --------------------------------------------------------------------------
# Scene -> data
# --------------------------------------------------------------------------

def _layer_collections(view_layer):
    """{collection name: its LayerCollection} in a view layer."""
    out = {}

    def walk(lc):
        out[lc.collection.name] = lc
        for ch in lc.children:
            walk(ch)
    walk(view_layer.layer_collection)
    return out


def _layers(scene, view_layer, objects):
    """[{name, parent, visible}] for the collections the objects are in (with their
    parents), and {object name: layer index}. A collection hidden in the viewport
    (its own monitor icon or its eye in the view layer) is a hidden layer."""
    parent = {}

    def walk(c):
        for ch in c.children:
            parent[ch.name] = c
            walk(ch)
    walk(scene.collection)
    lcs = _layer_collections(view_layer)
    layers, index = [], {}

    def layer_of(c):
        if c is None or c == scene.collection:
            return -1
        if c.name in index:
            return index[c.name]
        p = layer_of(parent.get(c.name))
        lc = lcs.get(c.name)
        hidden = c.hide_viewport or (lc is not None and lc.hide_viewport)
        index[c.name] = len(layers)
        layers.append({"name": c.name, "parent": p, "visible": not hidden})
        return index[c.name]

    # each object's first collection in this scene, in one pass over the collections
    # (Object.users_collection scans every collection's objects on each call: on 63k
    # block instances in one collection that took minutes)
    first = {}
    for c in [c for c in bpy.data.collections if c.name in parent] + [scene.collection]:
        for o in c.objects:
            first.setdefault(o.name, c)
    of = {}
    for o in objects:
        c = first.get(o.name)
        of[o.name] = layer_of(c) if c is not None and c != scene.collection else -1
    return layers, of


def export_objects(context, selected_only=False):
    """The objects an export writes: the visible selection, or every object of the view
    layer that is not hidden on its own. Objects in hidden collections are included
    (they go on hidden layers); collections excluded from the view layer (block
    definitions) and objects hidden one by one are left out."""
    if selected_only:
        return [o for o in context.selected_objects if o.visible_get()]
    vl = context.view_layer
    # (right after objects are removed, before the view layer syncs, the list can hold None)
    return [o for o in vl.objects if o is not None and not o.hide_viewport and not o.hide_get(view_layer=vl)]


def _vertex_array(me):
    co = np.empty(len(me.vertices) * 3, np.float32)      # as the mesh stores them: one copy, not item by item
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(float)


def _mesh_data(obj, depsgraph, A, t, uvs=False):
    """Vertices (in file space) and faces: triangles and quads as they are, n-gons as their triangles. uvs: with
    the active UV map's coordinates, one per vertex ("uvs"): a vertex with other coordinates in different faces
    (on a UV seam) is written once for each."""
    ev = obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    try:
        V = np.ascontiguousarray(_vertex_array(me) @ A.T + t)
        n = len(me.polygons)
        size, start = np.empty(n, np.int32), np.empty(n, np.int32)
        me.polygons.foreach_get("loop_total", size)
        me.polygons.foreach_get("loop_start", start)
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        UV = None
        layer = me.uv_layers.active if uvs else None
        if layer is not None and len(me.loops):
            uv = np.empty(len(me.loops) * 2, np.float32)
            layer.data.foreach_get("uv", uv)
            uv = uv.reshape(-1, 2)
            keys = np.empty(len(lv), dtype=[("v", np.int64), ("u", np.float32), ("w", np.float32)])
            keys["v"], keys["u"], keys["w"] = lv, uv[:, 0], uv[:, 1]
            uniq, first, inv = np.unique(keys, return_index=True, return_inverse=True)
            V = np.ascontiguousarray(V[lv[first]])
            UV = np.ascontiguousarray(uv[first], float)
            lv = inv.astype(np.int32).ravel()
        if n == 0:
            Fs = np.zeros((0, 4), np.int32)
        elif np.all((size == 3) | (size == 4)):
            # (m, 4), a triangle's 4th index -1
            Fs = np.full((n, 4), -1, np.int32)
            k = np.arange(4)[None, :]
            Fs[:, :] = np.where(k < size[:, None], lv[np.minimum(start[:, None] + k, len(lv) - 1)], -1)
        else:
            lv = lv.tolist()
            me.calc_loop_triangles()
            nt = len(me.loop_triangles)
            tl, tp = np.empty(nt * 3, np.int64), np.empty(nt, np.int64)
            me.loop_triangles.foreach_get("loops", tl)          # (corners: the vertices written for them)
            me.loop_triangles.foreach_get("polygon_index", tp)
            tris_of = {}
            for p, tri in zip(tp.tolist(), tl.reshape(-1, 3).tolist()):
                tris_of.setdefault(p, []).append([lv[c] for c in tri])
            Fs = []
            for i, (s, k) in enumerate(zip(start.tolist(), size.tolist())):
                if k in (3, 4):
                    Fs.append(lv[s:s + k])
                else:
                    Fs += tris_of.get(i, [])
        out = {"vertices": V, "faces": Fs}
        if UV is not None:
            out["uvs"] = UV
        return out
    finally:
        ev.to_mesh_clear()


def _color(obj):
    c = tuple(obj.color[:3])
    if all(abs(x - 1.0) < 1e-6 for x in c):          # Blender's default (white): Rhino's layer colour
        mat = obj.active_material
        if mat is not None:
            return rmat.srgb3(mat.diffuse_color)      # (Blender's colours are linear, Rhino's sRGB)
        return None
    return c


def _material(obj):
    """The object's material: its first slot's."""
    for s in getattr(obj, "material_slots", ()):
        if s.material is not None:
            return s.material
    return None


def _has_image(mat):
    b = rmat.principled(mat)
    return b is not None and any(rmat._image_into(b.inputs[n])[0] is not None
                                 for n, _ in rmat.TEXTURE_INPUTS if b.inputs.get(n) is not None)


def _face_slots(obj, brep):
    """The material slot of each face of a NURBS object's B-rep (None without per-face materials): the faces
    Face Material (or the import) gave a slot, found again by their points."""
    d = facetex.get(obj) or {}
    if not d.get("faces"):
        return None
    slots = [0] * brep.face_count()
    for s, k in facetex._anchor_faces(facetex._Faces(brep), d["faces"]):
        if k is not None:
            slots[k] = s
    return slots


def _is_block(o):
    return o.type == 'EMPTY' and o.instance_type == 'COLLECTION' and o.instance_collection is not None


def export_3dm(context, path, objects, unit="MM", version=0, meshes=False, blocks=True, progress=None,
               materials=True, lights=True, cameras=True, textures='EMBED'):
    """Write objects to path; returns a report dict. With blocks, collection
    instances become Rhino blocks: one block definition per instanced
    collection (its objects about the collection's instance offset), placed
    by block instances with the empty's transform. materials: the objects'
    materials, with their textures (inside the .3dm with textures 'EMBED', by
    their path with 'LINK'; packed images always inside); lights; cameras (as
    named views). progress(fraction, text), if given, hears each step."""
    from . import iojobs
    return iojobs.run_sync(export_steps(context, path, objects, unit, version, meshes, blocks, materials=materials,
                                        lights=lights, cameras=cameras, textures=textures), progress)


def export_steps(context, path, objects, unit="MM", version=0, meshes=False, blocks=True, materials=True,
                 lights=True, cameras=True, textures='EMBED'):
    """export_3dm as a job generator (iojobs): yields its progress, returns the report."""
    from .kernel import load
    sm = load()
    if sm is None or not hasattr(sm.blender_ext, "write_3dm"):
        raise RuntimeError("the kernel loaded in this Blender session has no .3dm support: restart Blender")
    ext = sm.blender_ext
    code, mpu = UNITS[unit]
    sc = context.scene.unit_settings.scale_length or 1.0      # metres per Blender unit
    k = sc / mpu                                             # file units per Blender unit
    Sk = np.diag([k, k, k, 1.0])
    Sk_inv = np.diag([1.0 / k, 1.0 / k, 1.0 / k, 1.0])
    writer = BrepWriter(ext)
    depsgraph = context.evaluated_depsgraph_get()
    stats = {"breps": 0, "faces": 0, "curves": 0, "meshes": 0, "points": 0, "blocks": 0, "instances": 0, "failed": [],
             "approximated": 0, "materials": 0, "lights": 0, "views": 0, "textures_missing": []}
    mw = (rmat.MaterialWriter(embed=textures == 'EMBED', folder=os.path.dirname(os.path.abspath(path)))
          if materials else None)

    def look(o, base, G):
        """The material of an object's entry, and its per-face materials and texture mapping."""
        if mw is None:
            return
        mat = _material(o)
        mi = mw.of(mat)
        if mi < 0:
            return
        base["material"] = mi
        d = facetex.get(o) or {}
        m = (d.get("rhino") or {}).get("mapping")
        if m and m.get("plugin") is not None:
            # the planar, box... mapping Rhino gave the object, moved as the object moved since the import
            T = np.array(m["to_file"], float).reshape(4, 4)
            X0 = np.array(m["xform"], float).reshape(4, 4)
            base["mapping"] = {"bytes": base64.b64decode(m["bytes"]), "plugin": m["plugin"],
                               "channel": int(m.get("channel", 1)),
                               "xform": (np.asarray(G, float) @ np.linalg.inv(T) @ X0).tolist()}

    def face_channels(o, slots, base):
        """write_3dm's per-face materials (a material channel per face) from the material slot of each written
        face."""
        if mw is None or slots is None or "material" not in base:
            return None
        mats = [s.material for s in o.material_slots]
        out = [mw.face_channel(base["material"], mw.of(mats[s]) if 0 < s < len(mats) and mats[s] is not None
                               else -1) for s in slots]
        return out if any(out) else None

    def points_only(o):
        """A mesh of vertices only (how a Rhino point or point cloud comes in): Rhino points."""
        return (o.type == 'MESH' and not store.is_nurbs(o) and not instancer.is_instancer(o)
                and len(o.data.vertices) > 0 and len(o.data.edges) == 0 and len(o.data.polygons) == 0)

    def wanted(o, in_block=False):
        # inside a block, meshes are always written: without them a block of a mesh is empty
        if instancer.is_instancer(o):
            return blocks
        return (store.is_nurbs(o) or o.type == 'CURVE' or ((meshes or in_block) and o.type == 'MESH')
                or points_only(o) or (blocks and _is_block(o)))

    defs, def_index, defining = [], {}, set()

    def define(coll):
        """Index of the block definition of a collection (its nested blocks defined first)."""
        if coll.name in def_index:
            return def_index[coll.name]
        if coll.name in defining:
            raise ValueError(f"collection {coll.name} instances itself")
        defining.add(coll.name)
        P = np.eye(4)
        P[:3, 3] = -np.array(coll.instance_offset, float)
        members = []
        for o in coll.all_objects:
            if wanted(o, in_block=True):
                members += entries(o, Sk @ P @ np.array(geom.world_matrix(o), float), -1)
        defining.discard(coll.name)
        def_index[coll.name] = len(defs)
        defs.append({"name": coll.name, "objects": members})
        stats["blocks"] += 1
        return def_index[coll.name]

    def entries(o, G, layer):
        """write_3dm objects of one Blender object; G: its local -> file transform (4 x 4)."""
        A, t = G[:3, :3], G[:3, 3]
        base = {"name": o.name, "layer": layer, "color": _color(o)}
        out = []
        try:
            if o.type in ('MESH', 'CURVE'):
                look(o, base, G)
            if store.is_unbuilt(o):
                # imported from a .3dm and never built: Rhino's own body, unchanged, moved to the file's place
                # and units (its bytes are in the source file's units; f made them Blender units)
                info = store.unbuilt_info(o)
                raw = o.get(store.PROP_RHINO_XF)
                X = np.array(json.loads(raw), float).reshape(4, 4) if raw else np.eye(4)
                xf = G @ X @ np.diag([info["f"]] * 3 + [1.0])
                fm = face_channels(o, json.loads(o[store.PROP_RHINO_FACES]), base) \
                    if store.PROP_RHINO_FACES in o else None
                out.append({**base, "kind": "rhino", "face_channels": fm,
                            "geometry": {"bytes": bytes(o[store.PROP_RHINO]),
                                         "xform": [list(map(float, r)) for r in xf]}})
                stats["breps"] += 1
                stats["faces"] += int(info.get("faces", 0))
            elif store.is_nurbs(o):
                # a fresh copy: reading its trims may make UV trim curves an edge lacks, which must not
                # change the cached brep other tools use
                kb = store.brep_from_text(store.brep_text(o))
                slots = _face_slots(o, kb) if "material" in base else None
                b = writer.brep(kb, A, t)
                fm = face_channels(o, [slots[k] for k in writer.kept], base) if slots else None
                out.append({**base, "kind": "brep", "geometry": b, "face_channels": fm})
                stats["breps"] += 1
                stats["faces"] += len(b["faces"])
            elif o.type == 'CURVE':
                from mathutils import Matrix
                Mk = Matrix([list(r) for r in G])
                for i, sp in enumerate(o.data.splines):
                    kc = geom.spline_to_kernel_curve(sp, Mk)
                    cd = _curve_dict(ext.curve_cvs(kc))
                    name = o.name if len(o.data.splines) == 1 else f"{o.name}.{i + 1}"
                    out.append({**base, "name": name, "kind": "curve", "geometry": cd})
                    stats["curves"] += 1
            elif instancer.is_instancer(o):
                # one Rhino block instance per instance, unnamed (as SpaceMusic writes them)
                block = instancer.block_of(o)
                if block is None:
                    raise ValueError("the block instancer has no block collection")
                di = define(block)
                X = np.ascontiguousarray(G[None] @ instancer.matrices(o) @ Sk_inv[None])
                out.append({"layer": layer, "color": base["color"], "kind": "instances",
                            "geometry": {"definition": di, "xforms": X}})
                stats["instances"] += len(X)
            elif points_only(o):
                P = np.ascontiguousarray(_vertex_array(o.data) @ A.T + t)
                out.append({**base, "kind": "points", "geometry": {"points": P}})
                stats["points"] += 1
            elif o.type == 'MESH':
                uv = mw is not None and any(_has_image(s.material) for s in o.material_slots if s.material)
                out.append({**base, "kind": "mesh", "geometry": _mesh_data(o, depsgraph, A, t, uvs=uv)})
                stats["meshes"] += 1
            elif o.type == 'LIGHT' and lights:
                g = rmat.light_dict(o, Sk, k, light_center, sc)
                if g is not None:
                    out.append({"name": o.name, "layer": layer, "kind": "light", "geometry": g})
                    stats["lights"] += 1
            elif _is_block(o):
                di = define(o.instance_collection)
                X = G @ Sk_inv                    # block space (file units) -> file space
                out.append({**base, "kind": "instance",
                            "geometry": {"definition": di, "xform": [list(map(float, r)) for r in X]}})
                stats["instances"] += 1
        except Exception as exc:
            stats["failed"].append(f"{o.name}: {str(exc).splitlines()[0][:80]}")
        return out

    from mathutils import Vector
    objs = [o for o in objects if wanted(o) or (lights and o.type == 'LIGHT')]
    # where the import matched a light's brightness: the middle of the objects (the median of their centres)
    C = [np.mean(np.array([o.matrix_world @ Vector(c) for c in o.bound_box], float), axis=0)
         for o in objs if o.type == 'MESH' and len(o.data.vertices)]
    light_center = tuple(np.median(np.array(C), axis=0)) if C else (0.0, 0.0, 0.0)
    layers, layer_of = _layers(context.scene, context.view_layer, objs)
    out = []
    for i, o in enumerate(objs):
        yield (0.9 * i / max(len(objs), 1), f"Writing '{o.name}' ({i + 1} of {len(objs)})")
        out += entries(o, Sk @ np.array(geom.world_matrix(o), float), layer_of.get(o.name, -1))
    tol = 1e-6 / mpu                                         # one micrometre, in file units
    data = {"settings": {"unit_system": code, "tolerance": _nice_up(max(tol, writer.max_edge_tol))},
            "layers": layers, "definitions": defs, "objects": out}
    if mw is not None:
        data["materials"], data["files"] = mw.result()
        stats["materials"] = len(data["materials"])
        stats["textures_missing"] = list(mw.missing)
    if cameras:
        data["views"] = [rmat.view_dict(o, context.scene, Sk, k) for o in objects if o.type == 'CAMERA']
        stats["views"] = len(data["views"])
    yield (0.9, f"Saving {os.path.basename(path)}", True)
    rep = ext.write_3dm(path, data, int(version))
    stats["problems"] = list(rep["problems"])
    stats["approximated"] = writer.approximated
    stats["skipped_faces"] = writer.skipped_faces
    stats["max_edge_tol"] = writer.max_edge_tol
    return stats


# --------------------------------------------------------------------------
# Operator
# --------------------------------------------------------------------------

import bpy  # noqa: E402
from bpy.props import BoolProperty, EnumProperty, StringProperty  # noqa: E402
from bpy_extras.io_utils import ExportHelper  # noqa: E402

from . import iojobs  # noqa: E402


def _would_write(context, objs, meshes, blocks, lights=True, cameras=True):
    """What an export of objs would write, by kind (for the options' summary)."""
    n = {"nurbs": 0, "curves": 0, "meshes": 0, "points": 0, "instances": 0, "left": 0, "lights": 0, "cameras": 0}
    for o in objs:
        if o.type == 'LIGHT' and lights:
            n["lights"] += 1
            continue
        if o.type == 'CAMERA' and cameras:
            n["cameras"] += 1
            continue
        if instancer.is_instancer(o):
            if blocks:
                n["instances"] += instancer.count(o)
            else:
                n["left"] += 1
        elif store.is_nurbs(o):
            n["nurbs"] += 1
        elif o.type == 'CURVE':
            n["curves"] += 1
        elif o.type == 'MESH' and len(o.data.polygons) == 0 and len(o.data.edges) == 0:
            n["points"] += 1
        elif o.type == 'MESH':
            n["meshes" if meshes else "left"] += 1
        elif _is_block(o):
            n["instances" if blocks else "left"] += 1
        elif o.type not in ('CAMERA', 'LIGHT', 'EMPTY', 'LIGHT_PROBE', 'SPEAKER'):
            n["left"] += 1
    return n


def _objects(props, context):
    return export_objects(context, props.use_selection)


def _unit(props, context):
    if props.unit == 'SCENE':
        return BLENDER_UNITS.get(context.scene.unit_settings.length_unit, "MM")
    return props.unit


def draw_options(layout, props, context):
    """The export options (the file browser's side panel): what will be written, then the options
    in panels. props: the operator (or its properties)."""
    layout.use_property_split = True
    layout.use_property_decorate = False
    n = _would_write(context, _objects(props, context), props.meshes, props.blocks, props.lights, props.cameras)
    box = layout.box().column(align=True)
    parts = [f"{v} {k}" for k, v in (("NURBS objects", n["nurbs"]), ("curves", n["curves"]),
                                      ("meshes", n["meshes"]), ("point sets", n["points"]),
                                      ("block instances", n["instances"]), ("lights", n["lights"]),
                                      ("cameras as named views", n["cameras"])) if v]
    box.label(text="Writes " + (", ".join(parts) if parts else "nothing"), icon='EXPORT')
    if n["left"]:
        box.label(text=f"{n['left']} other objects are left out (see Include)")
    names = {"MM": "millimeters", "CM": "centimeters", "M": "meters", "IN": "inches", "FT": "feet"}
    us = context.scene.unit_settings
    box.label(text=f"Rhino file in {names[_unit(props, context)]}, objects at their true size"
              + ("" if us.system != 'NONE' else " (1 Blender unit = 1 m)"))
    header, body = layout.panel("NPROTO_3dm_export_include", default_closed=False)
    header.label(text="Include")
    if body:
        body.prop(props, "use_selection")
        col = body.column(heading="Also", align=True)
        col.prop(props, "meshes")
        col.prop(props, "blocks")
        col = body.column(heading="Look", align=True)
        col.prop(props, "materials")
        col.prop(props, "lights")
        col.prop(props, "cameras")
        row = body.row()
        row.active = props.materials
        row.prop(props, "textures")
    header, body = layout.panel("NPROTO_3dm_export_file", default_closed=False)
    header.label(text="File")
    if body:
        body.prop(props, "unit")
        body.prop(props, "version")


class NPROTO_OT_export_3dm(bpy.types.Operator, ExportHelper):
    """Export NURBS objects to a Rhino .3dm file as exact trimmed breps (curves and meshes too), collections as
    layers"""
    bl_idname = "nproto.export_3dm"
    bl_label = "Export Rhino 3DM"

    filename_ext = ".3dm"
    filter_glob: StringProperty(default="*.3dm", options={'HIDDEN'})
    use_selection: BoolProperty(name="Selected Only", default=False)
    meshes: BoolProperty(name="Meshes", default=False,
                         description="Also write plain mesh objects (with their modifiers applied). "
                                     "Meshes inside blocks are always written")
    blocks: BoolProperty(name="Blocks", default=True,
                         description="Write collection instances as Rhino blocks (one block definition per "
                                     "instanced collection)")
    unit: EnumProperty(name="Units", items=[
        ('SCENE', "Scene", "The scene's length unit (millimetres when it has none Rhino knows)"),
        ('MM', "Millimeters", ""), ('CM', "Centimeters", ""), ('M', "Meters", ""),
        ('IN', "Inches", ""), ('FT', "Feet", "")], default='SCENE')
    version: EnumProperty(name="Rhino Version", items=[
        ('0', "Rhino 8", "Rhino 8 and newer"), ('70', "Rhino 7", ""), ('60', "Rhino 6", "")], default='0')
    materials: BoolProperty(name="Materials", default=True,
                            description="Write the objects' materials, their image textures and per-face materials")
    lights: BoolProperty(name="Lights", default=True, description="Write lights as Rhino lights")
    cameras: BoolProperty(name="Cameras", default=True, description="Write cameras as Rhino named views")
    textures: EnumProperty(name="Textures", default='EMBED', items=[
        ('EMBED', "Inside the File", "Keep texture images inside the .3dm, as Rhino's Save Textures does"),
        ('LINK', "By Path", "Name texture images by their path on this computer (packed images stay inside)")])

    def draw(self, context):
        draw_options(self.layout, self, context)

    def execute(self, context):
        objs = _objects(self, context)
        unit = _unit(self, context)
        args = (self.filepath, objs, unit, int(self.version), self.meshes, self.blocks)
        look = {"materials": self.materials, "lights": self.lights, "cameras": self.cameras,
                "textures": self.textures}
        if self.options.is_invoke and iojobs.interactive(context):
            # from the UI: a job with a progress bar (a script calling the operator gets the file at once)
            names = [o.name for o in objs]
            self_path = self.filepath

            def make(jc):
                return export_steps(jc, self_path, [bpy.data.objects[n] for n in names if n in bpy.data.objects],
                                    *args[2:], **look)

            def finish(ctx, result, stopped, error):
                if stopped:
                    return {'WARNING'}, f"Export stopped: {os.path.basename(self_path)} was not written"
                if error is not None or result is None:
                    return {'ERROR'}, f".3dm export failed: {error}"
                return _export_message(result, self_path)

            iojobs.start(context, f"Exporting {os.path.basename(self_path)}", make, finish, undo=False)
            return {'FINISHED'}
        try:
            st = export_3dm(context, *args, **look)
        except Exception as exc:
            self.report({'ERROR'}, f".3dm export failed: {exc}")
            return {'CANCELLED'}
        self.report(*_export_message(st, self.filepath))
        return {'FINISHED'}


def _export_message(st, path):
    msg = (f"Exported {st['breps']} NURBS objects ({st['faces']} faces), {st['curves']} curves"
           + (f", {st['meshes']} meshes" if st["meshes"] else "")
           + (f", {st['points']} point sets" if st.get("points") else "")
           + (f", {st['instances']} block instances of {st['blocks']} blocks" if st["instances"] else "")
           + (f", {st['materials']} materials" if st.get("materials") else "")
           + (f", {st['lights']} lights" if st.get("lights") else "")
           + (f", {st['views']} named views" if st.get("views") else "")
           + f" to {os.path.basename(path)}")
    level = {'INFO'}
    if st["approximated"]:
        msg += f" -- {st['approximated']} faces with no CV net written as fitted B-splines"
    if st.get("textures_missing"):
        level = {'WARNING'}
        msg += f" -- {len(st['textures_missing'])} texture images not found: " + ", ".join(st["textures_missing"][:3])
    if st["failed"] or st["problems"]:
        level = {'WARNING'}
        if st["failed"]:
            msg += " -- not written: " + "; ".join(st["failed"][:3])
        if st["problems"]:
            msg += f" -- openNURBS finds {len(st['problems'])} breps invalid: " + \
                   st["problems"][0]["log"].splitlines()[0][:100]
    return level, msg


def menu_export(self, context):
    self.layout.operator(NPROTO_OT_export_3dm.bl_idname, text="Rhino (.3dm)")


classes = (NPROTO_OT_export_3dm,)


def register():
    bpy.types.TOPBAR_MT_file_export.append(menu_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_export)
