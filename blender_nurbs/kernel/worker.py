"""Out-of-process kernel jobs (trim, fillet).

Some SMLib calls can crash the process (the surface-surface fillet is documented
to do so for some inputs, and ops that adopt an input surface crash when it is
reused). Running them here, in a separate Python, means a crash fails the
command instead of taking Blender down.

Usage:  python -I worker.py job.json      (prints one JSON line: the result)

Job JSON:
  op:        "trim" | "fillet"
  breps:     {key: path to SMLib ASCII brep (object local space)}
  xforms:    {key: {"loc": [x,y,z], "axis": [x,y,z], "angle": deg, "scale": [sx,sy,sz]}}
  curves:    [{"degree", "points", "knots", "weights"}]  (world space)
  out:       {key: path to write a result brep (written in that key's local space,
              or world space for keys without an xform)}
  ...op params
"""

import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _nproto_kernel as sm  # noqa: E402
from harden import harden  # noqa: E402
from natext import extend_curve, extend_grid  # noqa: E402
from polymesh import mesh_arrays  # noqa: E402

harden(sm)               # end-of-range curve evaluation that every kernel build accepts

ext = sm.blender_ext


def load(path):
    exact = getattr(ext, "read_brep_exact", None)   # no analytic conversion (keeps CVs)
    return exact(path) if exact else sm.Brep.read_from_file(path, ascii=True)


def save(brep, path):
    brep.write_to_file(path, ascii=True)


def is_identity(x):
    return (x is None or (all(abs(v) < 1e-12 for v in x["loc"]) and abs(x["angle"]) < 1e-9
                          and all(abs(s - 1.0) < 1e-12 for s in x["scale"])))


def to_world(b, x):
    if is_identity(x):
        return b
    if any(abs(s - 1.0) > 1e-12 for s in x["scale"]):
        b = sm.scale(b, tuple(x["scale"]))
    if abs(x["angle"]) > 1e-9:
        b = sm.rotate(b, (0.0, 0.0, 0.0), tuple(x["axis"]), x["angle"])
    if any(abs(v) > 1e-12 for v in x["loc"]):
        b = sm.translate(b, tuple(x["loc"]))
    return b


def to_local(b, x):
    if is_identity(x):
        return b
    if any(abs(v) > 1e-12 for v in x["loc"]):
        b = sm.translate(b, tuple(-v for v in x["loc"]))
    if abs(x["angle"]) > 1e-9:
        b = sm.rotate(b, (0.0, 0.0, 0.0), tuple(x["axis"]), -x["angle"])
    if any(abs(s - 1.0) > 1e-12 for s in x["scale"]):
        b = sm.scale(b, tuple(1.0 / s for s in x["scale"]))
    return b


def world_brep(job, key):
    return to_world(load(job["breps"][key]), job.get("xforms", {}).get(key))


def _world_copy(job, key):
    """world_brep, read from its file once per job: the caller's own copy (it may be cut, moved or consumed)."""
    kept = job.setdefault("_loaded", {})
    at = (job["breps"][key], json.dumps(job.get("xforms", {}).get(key)))
    if at not in kept:
        kept[at] = world_brep(job, key)
    return kept[at].copy()


def curve(d):
    return ext.curve_from_cvs(d["degree"], [tuple(p) for p in d["points"]], d["knots"],
                              d["weights"] or None)


def mid(edge):
    t0, t1 = edge.parameter_range()
    return edge.point_at(0.5 * (t0 + t1))


def dist_to_brep(p, brep):
    return min(f.closest_point(p)[1] for f in brep.faces())


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Trim: split into regions, classify, keep / discard the chosen regions
# ---------------------------------------------------------------------------

def _np():
    import numpy as np  # Blender's bundled numpy
    return np


def _poly(curve_obj, n=200):
    t0, t1 = curve_obj.parameter_range()
    return [curve_obj.evaluate(t0 + (t1 - t0) * i / (n - 1)) for i in range(n)]


def _edge_poly(e, n=24):
    try:
        t0, t1 = e.parameter_range()
        return [e.point_at(t0 + (t1 - t0) * i / (n - 1)) for i in range(n)]
    except Exception:
        try:
            return _poly(e.curve(), n)
        except Exception:
            return []


def _edge_mid(e):
    pts = _edge_poly(e, 3)
    return pts[1] if len(pts) == 3 else None


def corner_pieces(d, ang_deg=0.05):
    """Curve data (degree, points, knots, weights) split at its sharp corners:
    the interior knots of full multiplicity where the tangent turns by more
    than ang_deg. Splitting there is exact (no knot insertion): the curve
    passes through the CV at such a knot. Returns [data] when it has none."""
    np = _np()
    p = int(d["degree"])
    out, cur = [], {"degree": p, "points": [list(q) for q in d["points"]],
                    "knots": [float(k) for k in d["knots"]],
                    "weights": list(d["weights"]) if d.get("weights") else None}
    cos_max = float(np.cos(np.radians(ang_deg)))
    while True:
        U, P, W = cur["knots"], cur["points"], cur["weights"]
        n, cut = len(P), None
        for t in sorted(set(U[p + 1:len(U) - p - 1])):
            s = U.index(t)
            if U.count(t) != p or p < 1:
                continue
            j = s - 1                          # the CV the curve passes through at t
            if j < 1 or j + 1 >= n:
                continue
            a, b = np.subtract(P[j], P[j - 1]), np.subtract(P[j + 1], P[j])
            la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            if la < 1e-15 or lb < 1e-15:
                continue
            if float(a @ b) / (la * lb) < cos_max:
                cut = (s, t)
                break
        if cut is None:
            out.append(cur)
            return out
        s, t = cut
        out.append({"degree": p, "points": P[:s], "knots": U[:s + p] + [t], "weights": W[:s] if W else None})
        cur = {"degree": p, "points": P[s - 1:], "knots": [t] + U[s:], "weights": W[s - 1:] if W else None}


class CurveCutter:
    """A cutting curve projected along a direction: splits by parallel
    projection; a point is 'inside' when it projects inside the curve outline."""

    def __init__(self, data, direction, reach="BOTH"):
        np = _np()
        self.data = data
        self.reach = reach      # BOTH ways from the curve, or only FRONT (along direction) / BACK
        d = np.array(direction, float)
        self.dir = d / (np.linalg.norm(d) or 1.0)
        P = np.array(_poly(curve(data)))
        a = np.cross(self.dir, [1.0, 0, 0])
        if np.linalg.norm(a) < 1e-6:
            a = np.cross(self.dir, [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(self.dir, a)
        self.basis = (a, b)
        self.poly2d = np.stack([P @ a, P @ b], axis=1)
        self.origin = P.mean(axis=0)
        self.closed = np.linalg.norm(P[0] - P[-1]) <= 1e-6 * (np.ptp(P, axis=0).max() or 1.0)

    def split(self, b, ref):
        """Exact imprint of the curve swept along the projection direction (a
        cutter sheet long enough to pass through the target). The kernel's
        parallel projection can drop pieces of loops that cross a seam. A
        cutter with sharp corners (a line-arc-line notch, a polyline) is
        imprinted one smooth piece at a time: one sheet with creases let the
        intersection lose a sliver at a corner (a 0.15 mm gap in a spoon's
        notch, so the loop did not close); a piece's end is a sheet edge,
        which the imprint meets exactly."""
        for sheet in self.sheet_list(b):
            b = sm.boolean_with_options(b, sheet, operation=sm.BooleanOp.UNION, imprinting=True,
                                        keep_other_brep=True)
            if b is None:
                return None
        return b

    def sheet_list(self, b):
        """The cutting sheets (one per smooth piece of the curve), long enough
        to pass through b."""
        np = _np()
        lo, hi = (np.array(v) for v in b.bounding_box())
        P = np.array(_poly(curve(self.data), 64))
        reach = float(np.linalg.norm(hi - lo)) + float(np.max(np.linalg.norm(P - 0.5 * (lo + hi), axis=1)))
        L = 4.0 * (reach or 1.0)
        d = -self.dir if self.reach == "BACK" else self.dir
        start = -0.5 * L if self.reach == "BOTH" else 0.0
        out = []
        for piece in corner_pieces(self.data):
            c = sm.translate(curve(piece), tuple(start * d)) if start else curve(piece)
            out.append(ext.brep_from_surface(sm.create_extrude_surface(c, tuple(L * d))))
        return out

    def inside(self, p):
        if not self.closed:
            return None  # an open cutter only splits; it has no inside
        np = _np()
        if self.reach != "BOTH":     # behind a one-sided cut nothing was cut: never inside there
            ahead = float(np.dot(np.asarray(p, float) - self.origin, self.dir))
            if (ahead < 0) if self.reach == "FRONT" else (ahead > 0):
                return False
        a, bb = self.basis
        x, y = float(np.dot(p, a)), float(np.dot(p, bb))
        poly = self.poly2d
        c = False
        for i in range(len(poly) - 1):
            (x1, y1), (x2, y2) = poly[i], poly[i + 1]
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                c = not c
        return c


class SurfaceCutter:
    """A cutting surface: the target is imprinted exactly along the
    intersection; 'inside' = the side of the cutter's surface normal."""

    def __init__(self, job, key, brep=None):
        np = _np()
        self.job, self.key, self.brep = job, key, brep    # brep: the cutter extended to reach across
        arr, _ = mesh_arrays(sm, self._brep(), chord_height_tolerance=0.0005)
        self.P = arr["points"].astype(float)
        self.N = arr["normals"].astype(float)

    def _brep(self):
        return self.brep.copy() if self.brep is not None else _world_copy(self.job, self.key)

    def split(self, b, ref):
        return sm.boolean_with_options(b, self._brep(), operation=sm.BooleanOp.UNION,
                                       imprinting=True, keep_other_brep=True)

    def sheet_list(self, b):
        return [self._brep()]

    def inside(self, p):
        np = _np()
        i = int(np.argmin(np.linalg.norm(self.P - p, axis=1)))
        return bool(np.dot(p - self.P[i], self.N[i]) < 0)


class _OnEdges:
    """Is a point within tol of one of these edges, each taken as a polyline of n points? Only edges whose
    box the point is in are looked at, and an edge is sampled only when the two samples round the point's
    foot on it do not already settle it (a body with hundreds of edges asks about thousands of points)."""

    def __init__(self, edges, n, tol):
        np = _np()
        self.n, self.tol = n, tol
        self.edges, self.polys = [], []       # polys: None until sampled
        lo, hi = [], []
        for e in edges:
            P = None
            try:
                a, z = e.bounding_box()
            except Exception:
                P = _edge_poly(e, n)
                if len(P) < 2:
                    continue
                a, z = np.min(P, axis=0), np.max(P, axis=0)
            self.edges.append(e)
            self.polys.append(None if P is None else np.asarray(P, float))
            lo.append(a)
            hi.append(z)
        pad = 1.001 * tol
        self.lo = np.array(lo, float).reshape(-1, 3) - pad
        self.hi = np.array(hi, float).reshape(-1, 3) + pad
        self._twins = None

    def _chord(self, i, t, pt):
        """Is pt within tol of the polyline's segment round parameter t of edge i?"""
        e, m = self.edges[i], self.n - 1
        try:
            t0, t1 = e.parameter_range()
            if not t1 > t0:
                return False
            k = min(max(int((t - t0) / (t1 - t0) * m), 0), m - 1)
            ax, ay, az = e.point_at(t0 + (t1 - t0) * k / m)
            bx, by, bz = e.point_at(t0 + (t1 - t0) * (k + 1) / m)
        except Exception:                     # (left to the sampled polyline)
            return False
        dx, dy, dz = bx - ax, by - ay, bz - az
        rx, ry, rz = pt[0] - ax, pt[1] - ay, pt[2] - az
        f = min(max((rx * dx + ry * dy + rz * dz) / max(dx * dx + dy * dy + dz * dz, 1e-30), 0.0), 1.0)
        rx, ry, rz = rx - f * dx, ry - f * dy, rz - f * dz
        return rx * rx + ry * ry + rz * rz <= self.tol * self.tol

    def __call__(self, pt):
        np = _np()
        pt = np.asarray(pt, float)
        near = np.nonzero(((self.lo <= pt) & (pt <= self.hi)).all(axis=1))[0].tolist()
        q = tuple(pt.tolist())
        for i in near:
            if self.polys[i] is None:
                try:
                    _, t, d = self.edges[i].closest_point(q)
                    if d <= self.tol and self._chord(i, t, q):
                        return True
                except Exception:
                    pass
        for i in near:
            P = self.polys[i]
            if P is None:
                P = self.polys[i] = np.asarray(_edge_poly(self.edges[i], self.n), float).reshape(-1, 3)
            if len(P) > 1 and _poly_dist(pt, P) <= self.tol:
                return True
        return False

    def _twin(self, e):
        """The index of the edge that e is an untouched copy of (None: none found)."""
        def key(x):
            t0, t1 = x.parameter_range()
            return (t0, t1) + tuple(round(v / self.tol) for v in x.point_at(0.5 * (t0 + t1)))
        try:
            if self._twins is None:
                self._twins = {key(x): i for i, x in enumerate(self.edges)}
            return self._twins.get(key(e))
        except Exception:
            return None

    def along(self, e, n, also=None):
        """Are all of e's n sample points but the two ends on these edges (or also(point))? False without any."""
        pts = _edge_poly(e, n)[1:-1]
        if not pts:
            return False
        i = self._twin(e)
        t0, t1 = e.parameter_range() if i is not None else (0.0, 0.0)
        for k, p in enumerate(pts, 1):
            if i is not None and self._chord(i, t0 + (t1 - t0) * k / (n - 1), p):
                continue
            if not (self(p) or (also is not None and also(p))):
                return False
        return True


class _Nearest:
    """The face (or edge) nearest to a point, as min() over every one's closest_point gives it (the first of
    equals): they are asked in the order of their boxes' distance, up to the one whose box is farther than
    the nearest found."""

    def __init__(self, faces):
        np = _np()
        self.faces = faces
        box = np.array([f.bounding_box() for f in faces], float).reshape(-1, 2, 3)
        self.lo, self.hi = box[:, 0], box[:, 1]
        self.slack = 1e-9 * (float(np.abs(box).max()) if len(box) else 0.0)

    def __call__(self, p):
        """(index, distance)"""
        np = _np()
        q = np.asarray(p, float)
        gap = np.linalg.norm(np.maximum(np.maximum(self.lo - q, q - self.hi), 0.0), axis=1) - self.slack
        q = tuple(q.tolist())
        best = None
        for i in np.argsort(gap, kind="stable").tolist():
            if best is not None and gap[i] > best[0]:
                break
            d = self.faces[i].closest_point(q)[-1]
            if best is None or (d, i) < best:
                best = (d, i)
        return best[1], best[0]


def _regions(job, cutters):
    """Fresh split target + face groups (faces joined across ORIGINAL edges such
    as the seam of a revolve), the picked group and each group's side vector."""
    np = _np()
    ref = tuple(job["ref_point"])
    original = _world_copy(job, "target")
    bb = original.bounding_box()
    size = float(np.linalg.norm(np.array(bb[1]) - np.array(bb[0]))) or 1.0
    tol = 1e-5 * size
    on_original = _OnEdges(original.edges(), 48, 10 * tol)

    b = _world_copy(job, "target")
    for c in cutters:
        b = c.split(b, ref)
        if b is None or b.face_count() == 0:
            raise RuntimeError("the cut produced nothing (does the cutter cross the surface?)")
    faces = b.faces()
    parent = list(range(len(faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # faces sharing an edge that runs ALONG an original edge (e.g. the seam of a
    # revolve) belong to the same region; a cut edge that merely crosses an
    # original edge somewhere does not count
    shared = {}
    for i, f in enumerate(faces):
        for e in f.edges():
            m = _edge_mid(e)
            if m is None:
                continue
            k = tuple(round(v, 6) for v in m)
            entry = shared.setdefault(k, [e, set()])
            entry[1].add(i)
    for k, (e, fs) in shared.items():
        if len(fs) < 2:
            continue
        if on_original.along(e, 9):
            fs = sorted(fs)
            for j in fs[1:]:
                parent[find(j)] = find(fs[0])
    groups = {}
    for i in range(len(faces)):
        groups.setdefault(find(i), []).append(i)
    groups = list(groups.values())
    picked_face = _Nearest(faces)(ref)[0]
    picked = next(gi for gi, g in enumerate(groups) if picked_face in g)
    sides = []
    for g in groups:
        f = _largest((faces[i] for i in g), 1e-3)
        p = _inner_point(f)          # not on an edge, where the side is ambiguous
        sides.append(tuple(c.inside(p) for c in cutters))
    return b, faces, groups, picked, sides


def _near_edges(brep, tol, skip=()):
    """Is a point on one of brep's edges (within tol; the edges skip left
    out)? Sampled finely: a 48-point polyline sags off a curved edge by more
    than tol."""
    skip = set(skip)
    on = _OnEdges([e for e in brep.edges() if e not in skip], 400, tol)
    on.brep = brep                # (sampled when asked: the body must last, and stay where it is)
    return on


def _near_polys(polys, tol):
    """Is a point on one of these polylines (within tol)?"""
    np = _np()
    polys = [np.asarray(p, float) for p in polys if len(p) > 1]

    def on(pt):
        for P in polys:
            seg = P[1:] - P[:-1]
            t = np.clip(np.einsum("ij,ij->i", pt - P[:-1], seg)
                        / np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-30), 0, 1)
            if np.min(np.linalg.norm(P[:-1] + seg * t[:, None] - pt, axis=1)) <= tol:
                return True
        return False
    return on


def _rejoin_runs(lp, segs, original, tol, known):
    """The loop lp (indices into segs: (edge, forward, start, end)) with runs
    of consecutive pieces of ONE original edge -- split where a cut crossed
    it, at a point that is no vertex of the original -- given back as that
    edge's own curve over their range (a curve in place of the indices).
    Plain indices for everything else. Open original edges only. known: an
    empty dict, the same one for every loop on this original."""
    np = _np()
    if not known:
        known["edges"] = original.edges()
        known["ends"] = np.array([e.point_at(t) for e in known["edges"] for t in e.parameter_range()], float)
    oedges, overts = known["edges"], known["ends"]

    def owner(j):
        e = segs[j][0]
        t0, t1 = e.parameter_range()
        best = None
        for f in (0.25, 0.5, 0.75):
            k, d = known["nearest"](e.point_at(t0 + f * (t1 - t0)))
            if d > 10 * tol or (best is not None and k != best):
                return None
            best = k
        oe = oedges[best]
        a, z = oe.parameter_range()
        if np.linalg.norm(np.array(oe.point_at(a), float) - np.array(oe.point_at(z), float)) <= 10 * tol:
            return None                     # a closed rim: its pieces stay
        return best

    def joint(p):
        return not (len(overts) and np.min(np.linalg.norm(overts - p, axis=1)) <= 10 * tol)

    try:
        if "nearest" not in known:
            known["nearest"] = _Nearest(oedges)
        own = [owner(j) for j in lp]
    except Exception:
        return list(lp)
    n = len(lp)
    if n < 2 or all(o is None for o in own):
        return list(lp)
    # start the walk at a break so a run never wraps round the loop's start
    starts = [i for i in range(n) if not (own[i] is not None and own[i] == own[i - 1] and joint(segs[lp[i]][2]))]
    if not starts:
        return list(lp)
    k0 = starts[0]
    order = [(k0 + i) % n for i in range(n)]
    out, run = [], []

    def flush():
        if len(run) == 1:
            out.append(lp[run[0]])
        elif run:
            try:
                import trimext
                oe = oedges[own[run[0]]]
                d = ext.curve_cvs(oe.curve())
                P = np.array(d["points"], float)
                w = np.array(d["weights"], float) if d.get("weights") else np.ones(len(P))
                Q = list(np.concatenate([P * w[:, None], w[:, None]], axis=1))
                U = [float(x) for x in d["knots"]]
                ta = oe.closest_point(tuple(map(float, segs[lp[run[0]]][2])))[1]
                tb = oe.closest_point(tuple(map(float, segs[lp[run[-1]]][3])))[1]
                Q, U = trimext._cut(Q, U, int(d["degree"]), max(min(ta, tb), U[0]), min(max(ta, tb), U[-1]))
                out.append(trimext._make_curve(Q, U, int(d["degree"]), reverse=ta > tb))
            except Exception:
                out.extend(lp[i] for i in run)
        run.clear()

    for i in order:
        if run and own[i] is not None and own[i] == own[run[-1]] and joint(segs[lp[i]][2]):
            run.append(i)
            continue
        flush()
        run.append(i)
    flush()
    return out


def heal_cut_seams(b, original, skip_edges=(), keep=None):
    """Remove the cut edges that have kept surface on both sides: a trim
    imprints every cutter, and where a region on each side is kept (the far
    wall a projected circle also crossed) the imprint stayed as a seam -- two
    faces, or one face whose loop runs out and back along a slit. Each such
    set of faces on one surface is trimmed again to the outline of their
    union, exactly (the edges' own curves). Original edges (a revolve's seam)
    stay. Pieces of one original face count as one surface even when the
    kernel's split gave them different representations of it (a cubic plane
    split into bilinear patches): they are trimmed again on the original
    face's surface. skip_edges: original edges that do not count as such (a
    moved notch's old rims). keep: polylines (world) of cut edges that stay,
    like original edges (Imprint keeps the edges on the faces it was meant
    for). Returns b unchanged when anything does not check out."""
    np = _np()
    lo, hi = (np.array(v) for v in original.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    tol = 1e-5 * size
    from trimext import brep_tol
    btol = brep_tol(1e-5, size)      # not the kernel's 0.01: stitched below, short edges stay apart
    on_original = _near_edges(original, 10 * tol, skip_edges)
    on_keep = _near_polys(keep, 10 * tol) if keep is not None else None    # cut edges that stay (Imprint)

    def key(e):
        m = _edge_mid(e)
        return None if m is None else tuple(round(float(v) / tol) for v in m)

    faces = b.faces()
    skeys = {}

    def skey(i):
        if i not in skeys:
            try:
                skeys[i] = _surface_key(faces[i].surface())
            except Exception:
                skeys[i] = None
        return skeys[i]
    ofaces = original.faces()
    nearest, okeys = [], {}

    def origin(i):
        """Index of the original face piece i lies on (None: none clearly)."""
        if i not in okeys:
            try:
                if not nearest:
                    nearest.append(_Nearest(ofaces))
                j, d = nearest[0](_inner_point(faces[i]))
                okeys[i] = j if d <= 10 * tol else None
            except Exception:
                okeys[i] = None
        return okeys[i]

    def same_surface(i, j):
        if skey(i) is not None and skey(i) == skey(j):
            return True
        return origin(i) is not None and origin(i) == origin(j)

    uses = {}       # edge key -> [(face index, forward)]
    edge_of = {}
    for i, f in enumerate(faces):
        for loop in f.boundary_loops():
            for e, fw in loop:
                k = key(e)
                if k is None:
                    return b
                uses.setdefault(k, []).append((i, fw))
                edge_of[k] = e
    seams = set()
    parent = list(range(len(faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for k, us in uses.items():
        if len(us) != 2 or us[0][1] == us[1][1]:
            continue
        if on_original.along(edge_of[k], 7, on_keep):
            continue                               # an original edge: the seam of a revolve
        if not same_surface(us[0][0], us[1][0]):   # (last: the costly test, left to the few cut edges)
            continue
        seams.add(k)
        parent[find(us[0][0])] = find(us[1][0])
    if not seams:
        return b
    clusters = {}
    for i in range(len(faces)):
        clusters.setdefault(find(i), []).append(i)
    merged, drop, known = [], [], {}
    for members in clusters.values():
        if not any(k in seams for k, us in uses.items() if us[0][0] in members):
            continue
        # the union's boundary: every oriented edge of the members but the seams.
        # A loop the cut did not touch is kept as the kernel gives it (a
        # revolve's loop runs along its seam both ways, with closed circles,
        # which chaining by position would mix up); the rest are chained anew
        segs, loops, runs = [], [], []
        for i in members:
            for loop in faces[i].boundary_loops():
                ids = []
                for e, fw in loop:
                    if key(e) in seams:
                        ids.append(None)
                        continue
                    P = _edge_poly(e, 3)
                    a, z = (np.array(P[0]), np.array(P[-1])) if fw else (np.array(P[-1]), np.array(P[0]))
                    segs.append((e, fw, a, z))
                    ids.append(len(segs) - 1)
                if None not in ids:
                    loops.append(ids)
                    continue
                # the loop's runs between cut edges, each in the loop's own order
                # (closed rims meeting a revolve's seam at one vertex make
                # chaining single edges by position ambiguous)
                k = ids.index(None)
                rot = ids[k + 1:] + ids[:k + 1]
                cur = []
                for j in rot:
                    if j is None:
                        if cur:
                            runs.append(cur)
                        cur = []
                    else:
                        cur.append(j)
                if cur:
                    runs.append(cur)
        def link(join_first):
            """Loops from the runs. join_first: a run that comes back to its
            start still takes on another run starting there (a cut that met a
            revolve's seam at one vertex leaves a closed run on each side)."""
            rs, out = [list(r) for r in runs], [list(lp) for lp in loops]
            while rs:
                chain = rs.pop(0)
                start = segs[chain[0]][2]
                while True:
                    end = segs[chain[-1]][3]
                    nxt = min(range(len(rs)), key=lambda r: np.linalg.norm(segs[rs[r][0]][2] - end), default=None)
                    near = nxt is not None and np.linalg.norm(segs[rs[nxt][0]][2] - end) <= 100 * tol
                    closed = np.linalg.norm(end - start) <= 100 * tol
                    if closed and not (join_first and near):
                        break
                    if not near:
                        return None
                    chain += rs.pop(nxt)
                out.append(chain)
            return out

        def span(lp):
            P = np.array([segs[j][2] for j in lp])
            return float(np.linalg.norm(P.max(axis=0) - P.min(axis=0)))
        area = sum(faces[i].area(1e-6) for i in members)
        made = None
        for join_first in (False, True):
            loops_try = link(join_first)
            if loops_try is None or (join_first and not runs):
                continue
            loops_try.sort(key=span, reverse=True)          # the outer loop first
            for tight in (True, False):
                curves, sizes = [], []
                for lp in loops_try:
                    n0 = len(curves)
                    for item in _rejoin_runs(lp, segs, original, tol, known):
                        if not isinstance(item, int):    # a piece of an original edge, rejoined
                            curves.append(item)
                            continue
                        e, fw = segs[item][0], segs[item][1]
                        d = ext.curve_cvs(e.curve())
                        U, Pc, Wt = list(d["knots"]), list(d["points"]), d.get("weights")
                        if not fw:
                            a0, a1 = U[0], U[-1]
                            U = [a0 + a1 - k for k in reversed(U)]
                            Pc, Wt = Pc[::-1], (list(Wt)[::-1] if Wt else None)
                        curves.append(ext.curve_from_cvs(d["degree"], Pc, U, list(Wt) if Wt else None))
                    sizes.append(len(curves) - n0)
                one = len({skey(i) for i in members}) == 1 and skey(members[0]) is not None
                carrier = faces[members[0]].surface() if one else ofaces[origin(members[0])].surface()
                sd = ext.surface_cvs(carrier)
                surf = ext.surface_from_cvs(sd["degree_u"], sd["degree_v"], list(sd["points"]), list(sd["knots_u"]),
                                            list(sd["knots_v"]), list(sd["weights"]) if sd.get("weights") else None) \
                    if "knots_u" in sd else carrier
                try:
                    if tight and hasattr(ext, "trim_surface_with_3d_curves_tol"):
                        cand = ext.trim_surface_with_3d_curves_tol(surf, sizes, curves, tol, btol)
                    else:
                        cand = sm.trim_surface_with_3d_curves(surf, sizes, curves)
                except Exception:
                    continue
                if cand.face_count() == 1 and abs(cand.area(1e-6) - area) <= 1e-4 * max(area, 1e-12):
                    made = cand
                    break
            if made is not None:
                break
        if made is None:
            return b
        merged.append(made)
        drop += members
    if len(drop) == len(faces):
        if len(merged) == 1:
            return merged[0]
        out = merged[0]
        for m in merged[1:]:
            ext.append_brep(out, m)
        return out
    out = b.copy()
    of = out.faces()
    ext.delete_faces(out, [of[i] for i in drop])
    for m in merged:
        ext.append_brep(out, m)
    # b's open edges but the seams that go: a seam between two faces counts
    # once per edge left open (two when the cut left it unstitched, none when
    # it is one shared edge -- on a solid it is, and counting two there asked
    # for a closed result); a slit (one face both ways) is not counted open
    open_seams = sum(1 for e in b.edges() if len(e.faces()) < 2 and key(e) in seams
                     and uses[key(e)][0][0] != uses[key(e)][1][0])
    before_open = _open_edge_count(b) - open_seams
    for t in (tol / 10, tol, 10 * tol):
        st = sm.stitch_advanced(out.copy(), t, squeeze_small_edges=False, making_manifold_solid=False)[0]
        if _open_edge_count(st) <= max(before_open, 0) and st.face_count() == out.face_count():
            return st
    return b


def job_trim(job):
    """Alias-style click-to-trim.

    The target is split into regions along every cutter: projected curves
    (parallel projection) or cutting surfaces (exact imprint of the
    intersection). Faces joined across original edges (a revolve seam) form
    one region. With scope THROUGH every region on the same side of the
    cutters as the clicked one is affected (a circle in front of a vase cuts
    both walls); with PICKED only the clicked region is."""
    ref = tuple(job["ref_point"])
    cutters = build_cutters(job, strict=job.get("strict", True))
    if not cutters:
        raise RuntimeError("no cutters")

    action = job["action"]
    through = job.get("scope", "THROUGH") == "THROUGH"
    no_cut = ("the cutters do not cut this surface into regions -- "
              "check that they cross it (along the projection direction for curves)")

    stored_side = job.get("side")   # history rebuild: the side of the cutters that was kept
    marks = job.get("marks") or []  # [[world point, keep?], ...]: regions marked in the viewport

    def marked(faces, groups, picked, sides):
        """Groups to KEEP from the viewport marks: each mark labels the region
        nearest to it; a region no mark reaches (the cut changed) follows the
        side rule of the clicked one."""
        np = _np()
        owner = {i: gi for gi, g in enumerate(groups) for i in g}
        nearest = _Nearest(faces)
        label, by_side = {}, {}
        none = tuple(None for _ in sides[picked])
        for mk in marks:
            pt, keep = mk[0], bool(mk[1])
            side = tuple(mk[2]) if len(mk) > 2 and mk[2] is not None else None
            if side is not None and side != none:
                by_side[side] = by_side.get(side, False) or keep
            gi = owner[nearest(pt)[0]]
            if side is not None and sides[gi] != side:
                continue           # the cut changed (Cut flipped): that point now lies in another kind of region
            label.setdefault(gi, keep)
        same = {gi for gi, s in enumerate(sides) if s == sides[picked]} if sides[picked] != none else {picked}

        def default(gi):
            return by_side[sides[gi]] if sides[gi] in by_side else gi in same
        return {gi for gi in range(len(groups)) if label.get(gi, default(gi))}

    def chosen(groups, picked, sides):
        if stored_side is not None and through and len(stored_side) == len(sides[0]) \
                and any(v is not None for v in stored_side):
            sel = {gi for gi, s in enumerate(sides) if list(s) == list(stored_side)}
            if sel:
                return sel
        if not through or sides[picked] == tuple(None for _ in sides[picked]):
            return {picked}
        return {gi for gi, s in enumerate(sides) if s == sides[picked]}

    results, info = {}, {}
    for act in (["KEEP", "DELETE"] if action == "SPLIT" else [action]):
        b, faces, groups, picked, sides = _regions(job, cutters)
        info = {"regions": len(groups), "side": list(sides[picked])}
        if marks:   # explicit: KEEP writes the regions marked keep, DELETE the others
            keep = marked(faces, groups, picked, sides)
            if len(groups) < 2:
                raise RuntimeError(no_cut)
            if not keep:
                raise RuntimeError("every region is marked discard")
            out_g = keep if act == "KEEP" else set(range(len(groups))) - keep
            if not out_g:
                raise RuntimeError("no region is marked discard -- nothing to split off")
            info["selected"] = len(keep)
            drop = [f for i, f in enumerate(faces) if not any(i in groups[gi] for gi in out_g)]
            if drop:
                ext.delete_faces(b, drop)
            results[act] = heal_cut_seams(b, _world_copy(job, "target"))
            continue
        sel = chosen(groups, picked, sides)
        info["selected"] = len(sel)
        sel_faces = {i for gi in sel for i in groups[gi]}
        if len(groups) < 2 and act == "DELETE":
            raise RuntimeError(no_cut)
        if act == "KEEP":
            drop = [f for i, f in enumerate(faces) if i not in sel_faces]
            if action == "SPLIT" and not drop:
                raise RuntimeError(no_cut)
        else:
            drop = [f for i, f in enumerate(faces) if i in sel_faces]
            if len(drop) == len(faces):
                raise RuntimeError("that would remove the whole surface")
        if drop:
            ext.delete_faces(b, drop)
        results[act] = heal_cut_seams(b, _world_copy(job, "target"))
    out = {"info": info, "extended": job.get("extended", [])}
    for act, b in results.items():
        save(to_local(b, job.get("xforms", {}).get("target")), job["out"][act])
        out[act] = {"faces": b.face_count(), "area": b.area()}
    return out


def _foot_seeds(surf):
    """The 17 x 17 points a foot on surf is looked for from: (u values, v values, points)."""
    np = _np()
    gu, gv = (np.linspace(a, b, 17) for a, b in (surf.u_domain(), surf.v_domain()))
    return gu, gv, np.array([surf.evaluate(u, v) for u in gu for v in gv], float)


def _foot(surf, q, seeds=None):
    """(u, v) of the point of surf nearest q. seeds: _foot_seeds(surf), for many points on one surface."""
    np = _np()
    (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
    gu, gv, G = seeds or _foot_seeds(surf)
    k = int(np.argmin(((G - q) ** 2).sum(axis=1)))
    u, v = gu[k // 17], gv[k % 17]
    for _ in range(40):
        pt, su, sv = surf.derivatives(u, v)
        r = np.array(pt) - q
        step = np.linalg.lstsq(np.array([su, sv]).T, -r, rcond=None)[0]
        if not np.all(np.isfinite(step)):
            break
        u = min(max(u + step[0], u0), u1)
        v = min(max(v + step[1], v0), v1)
        if np.linalg.norm(step) < 1e-13:
            break
    return u, v


def _rail_sheet(edge, base, h):
    """Degree-1 x rail sheet whose middle line is EXACTLY the rail curve."""
    return _normal_sheet(ext.curve_cvs(edge.curve()), base, h)


def _normal_sheet(d, base, h):
    """Degree-1 x curve sheet whose middle line is EXACTLY the curve (data d):
    rows = curve CVs -+ h * (base normal at the CV's Greville point), same
    weights. A cutter for a curve on (or near) the base: it stands across the
    base along its normals."""
    np = _np()
    p, U = int(d["degree"]), [float(k) for k in d["knots"]]
    P = np.array(d["points"], float)
    W = np.array(d["weights"], float) if d.get("weights") else np.ones(len(P))
    c = curve(d)
    faces = base.faces()
    surfs = {}                                      # face index -> (surface, its seeds)
    N = []
    for i in range(len(P)):
        g = sum(U[i + 1:i + p + 1]) / p
        q = np.array(c.evaluate(g), float)
        k = min(range(len(faces)), key=lambda j: faces[j].closest_point(tuple(q))[1]) if len(faces) > 1 else 0
        if k not in surfs:
            s = faces[k].surface()
            surfs[k] = (s, _foot_seeds(s))
        s, seeds = surfs[k]
        u, v = _foot(s, q, seeds)
        _, su, sv = s.derivatives(u, v)
        n = np.cross(su, sv)
        N.append(n / (np.linalg.norm(n) or 1.0))
    N = np.array(N)
    for i in range(1, len(N)):                      # keep the normals on one side
        if N[i] @ N[i - 1] < 0:
            N[i] = -N[i]
    rows = [P - h * N, P + h * N]
    pts = [tuple(map(float, r[i])) for r in rows for i in range(len(P))]
    wts = [float(w) for _ in rows for w in W]
    rational = np.abs(W - 1.0).max() > 1e-12
    srf = ext.surface_from_cvs(1, p, pts, [0.0, 0.0, 1.0, 1.0], U, wts if rational else None)
    return ext.brep_from_surface(srf)


def _insert_knot(Pw, U, p, t, times):
    """Boehm knot insertion (homogeneous CVs)."""
    np = _np()
    Pw = [np.array(x, float) for x in Pw]
    U = list(U)
    for _ in range(times):
        k = max(i for i in range(len(U) - 1) if U[i] <= t < U[i + 1])
        Q = []
        for i in range(len(Pw) + 1):
            if i <= k - p:
                Q.append(Pw[i])
            elif i > k:
                Q.append(Pw[i - 1])
            else:
                a = (t - U[i]) / (U[i + p] - U[i]) if U[i + p] != U[i] else 0.0
                Q.append((1 - a) * Pw[i - 1] + a * Pw[i])
        Pw, U = Q, U[:k + 1] + [t] + U[k + 1:]
    return Pw, U


def _is_closed(surf, direction, tol=1e-7):
    np = _np()
    (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
    for f in (0.2, 0.5, 0.8):
        if direction == "u":
            a, b = surf.evaluate(u0, v0 + f * (v1 - v0)), surf.evaluate(u1, v0 + f * (v1 - v0))
        else:
            a, b = surf.evaluate(u0 + f * (u1 - u0), v0), surf.evaluate(u0 + f * (u1 - u0), v1)
        if np.linalg.norm(np.array(a) - np.array(b)) > tol * (1 + np.linalg.norm(np.array(a))):
            return False
    return True


def _reseamed(surf, direction, frac):
    """The same closed surface with its seam moved to `frac` of the periodic
    direction (exact: knot insertion to a full break, CVs reordered)."""
    np = _np()
    d = ext.surface_cvs(surf)
    nu, nv = d["count_u"], d["count_v"]
    P = np.array(d["points"], float).reshape(nu, nv, 3)
    W = np.array(d["weights"], float).reshape(nu, nv) if d.get("weights") else np.ones((nu, nv))
    G = np.concatenate([P * W[..., None], W[..., None]], axis=2)
    if direction == "u":
        G = G.transpose(1, 0, 2)
        U, p = list(d["knots_u"]), d["degree_u"]
    else:
        U, p = list(d["knots_v"]), d["degree_v"]
    a, b = U[0], U[-1]
    t = a + frac * (b - a)
    have = sum(1 for k in U if abs(k - t) < 1e-12 * (b - a))
    if have:
        t = [k for k in U if abs(k - t) < 1e-12 * (b - a)][0]
    rows, newU = [], None
    for r in G:
        Q, newU = _insert_knot(list(r), U, p, t, max(0, p - have))
        rows.append(Q)
    rows = np.array(rows)
    idx = max(i for i, k in enumerate(newU) if k == t) - p
    R = np.concatenate([rows[:, idx:, :], rows[:, 1:idx + 1, :]], axis=1)
    eps = 1e-12 * (b - a)
    K = ([0.0] * (p + 1) + [k - t for k in newU if t + eps < k < b - eps] + [b - t] * p
         + [k - a + (b - t) for k in newU if a + eps < k < t - eps] + [b - a] * (p + 1))
    K = [k / (b - a) for k in K]
    if direction == "u":
        R = R.transpose(1, 0, 2)
    n1, n2 = R.shape[:2]
    w = R[..., 3]
    pts = [tuple(map(float, R[i, j, :3] / w[i, j])) for i in range(n1) for j in range(n2)]
    Ku = K if direction == "u" else [k / (d["knots_u"][-1] - d["knots_u"][0]) for k in d["knots_u"]]
    Kv = K if direction == "v" else [k / (d["knots_v"][-1] - d["knots_v"][0]) for k in d["knots_v"]]
    rational = np.abs(w - 1.0).max() > 1e-12
    return ext.surface_from_cvs(d["degree_u"], d["degree_v"], pts, Ku, Kv,
                                [float(x) for x in w.reshape(-1)] if rational else None)


def _surface_variant(job, key, idx):
    """Fresh surface variant idx of a job brep's face: 0 = as is, then the
    surface with the seam of a closed direction moved; None when exhausted."""
    s = world_brep(job, key).faces()[0].surface()
    if idx == 0:
        return s
    k = 1
    for direction in ("u", "v"):
        if _is_closed(s, direction):
            for frac in (0.5, 0.25, 0.75):
                if k == idx:
                    return _reseamed(s, direction, frac)
                k += 1
    return None

def _orient_fillet(f, bases):
    """The kernel's fillet face can face either way (with Flip A / B on it faces
    into the corner). Shading, matcaps and a later Join want it to face the same
    way as the surfaces it connects: along each rail the fillet is tangent to a
    base, so its normal there is plus or minus that base's. If most samples
    disagree, the face is rebuilt with v reversed. Only for a one-face fillet
    whose trim is its whole parameter domain (the surface alone describes it);
    returns the fillet unchanged otherwise or when anything fails."""
    np = _np()
    try:
        if f.face_count() != 1:
            return f
        face = f.faces()[0]
        s = face.surface()
        (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
        (fu0, fv0), (fu1, fv1) = face.uv_domain()
        span = max(u1 - u0, v1 - v0)
        if max(abs(fu0 - u0), abs(fu1 - u1), abs(fv0 - v0), abs(fv1 - v1)) > 1e-9 * span:
            return f
        vote = 0.0
        for v in (v0, v1):
            for x in np.linspace(0.05, 0.95, 9):
                u = u0 + (u1 - u0) * x
                q = np.array(s.evaluate(u, v), float)
                n = np.array(face.normal_at_uv(u, v), float)
                best = None
                for base in bases:
                    for bf in base.faces():
                        cp, uvs, d = sm.surface_closest_point(bf.surface(), tuple(q))
                        if uvs and (best is None or d < best[0]):
                            best = (d, bf, uvs[0])
                if best is None:
                    continue
                nb = np.array(best[1].outward_normal_at_uv(best[2].x, best[2].y), float)
                vote += float(n @ nb) / max(np.linalg.norm(n) * np.linalg.norm(nb), 1e-300)
        if vote >= 0:
            return f
        d = ext.surface_cvs(s)
        nu, nv = d["count_u"], d["count_v"]
        P = np.array(d["points"], float).reshape(nu, nv, 3)[:, ::-1]
        w = np.array(d["weights"], float).reshape(nu, nv)[:, ::-1] if d.get("weights") else None
        Kv = list(d["knots_v"])
        Kv = [Kv[0] + Kv[-1] - k for k in reversed(Kv)]
        pts = [tuple(map(float, P[i, j])) for i in range(nu) for j in range(nv)]
        r = ext.surface_from_cvs(d["degree_u"], d["degree_v"], pts, list(d["knots_u"]), Kv,
                                 [float(x) for x in w.reshape(-1)] if w is not None else None)
        g = ext.brep_from_surface(r)
        if abs(g.area() - f.area()) > 1e-2 * max(f.area(), 1e-300):   # (the kernel's areas are approximate)
            return f
        return g
    except Exception:
        return f


def job_fillet(job):
    """Surface fillet. A rolling-ball circle or chamfer: the kernel's fillet.
    With job['chord'] (the rails that far apart, the ball radius changing
    with the angle between the surfaces) or job['blend'] (1 / 2 / 3: a G1 / G2 /
    G3 blend between the rolling ball's rails) or job['soft'] (the smoothing
    of a soft fillet, softfillet.py: radius_a is its minimum radius, blend its
    continuity 2 / 3): built from exact sections (secfillet.py). Either way the
    bases are trimmed back to its rails. job['ends'] EXTEND: where one surface
    ends along the crossing before the other, it is grown to the other's end
    first (filletends.py); NOTCH (default): the longer one is cut back only
    along the fillet."""
    grown = []
    if job.get("ends") == "EXTEND":
        job, grown = _grow_shorter(job)
    A = world_brep(job, "a_base" if "a_base" in job["breps"] else "a")
    B = world_brep(job, "b_base" if "b_base" in job["breps"] else "b")
    res = _job_fillet(job, A, B)
    if grown:
        res["extended"] = [{"surface": r["key"], "length": r["grown"]} for r in grown]
    return res


def _grow_shorter(job):
    """(job, records): the job with the shorter surface grown to the longer
    one's end wherever the crossing ends before the longer one does (its base
    and its trim target both); unchanged with no records."""
    import filletends
    ka = "a_base" if "a_base" in job["breps"] else "a"
    kb = "b_base" if "b_base" in job["breps"] else "b"
    A2, B2, recs = filletends.extend_to_partner(sm, world_brep(job, ka), world_brep(job, kb))
    if not recs:
        return job, recs
    job = dict(job, breps=dict(job["breps"]), xforms=dict(job.get("xforms") or {}))
    folder = job.get("out_dir") or os.path.dirname(job["breps"][ka])
    for key, base in (("a", A2), ("b", B2)):
        if not any(r["key"] == key for r in recs):
            continue
        bk = key + "_base" if key + "_base" in job["breps"] else key
        target = base
        if bk != key:           # a history replay: the trim target is the current geometry
            try:
                target = filletends.apply_records(sm, world_brep(job, key), recs, key)
            except Exception:   # already grown (the partner's own step ran): leave it
                target = world_brep(job, key)
        for k, br in ((bk, base), (key, target)):
            path = os.path.join(folder, f"grown_{k}.sm")
            save(to_local(br.copy(), job["xforms"].get(k)), path)
            job["breps"][k] = path
        if key in job.get("out", {}):        # shown grown even when it is not trimmed (or the trim fails)
            save(to_local(target.copy(), job["xforms"].get(key)), job["out"][key])
    return job, recs


def _job_fillet(job, A, B):
    chord = job.get("chord")
    blend = int(job.get("blend") or 0)
    soft = job.get("soft")
    if soft is not None:
        import secfillet
        sa = 1.0 if float(job["radius_a"]) >= 0 else -1.0
        sb = 1.0 if float(job["radius_b"]) >= 0 else -1.0
        shape = "SOFT3" if blend >= 3 else "SOFT2"
        R = abs(float(job["radius_a"]))
        f, info = secfillet.build(sm, A, B, sa, sb, R, R, shape=shape, smoothing=float(soft),
                                  tolerance=float(job.get("tolerance", 1e-4)))
        f = _orient_fillet(f, (A, B))
        job = dict(job, radius_a=sa * info["radius"][2], radius_b=sb * info["radius"][2])   # (trim sheet size)
        res = _fillet_finish(job, f, A, B)
        res["radius"] = info["radius"][1]
        res["radius_range"] = info["radius"]
        res["chord"] = info["chord"]
        res["sections"] = info["sections"]
        res["min_radius"] = info["min_radius"]
        res["smoothing"] = info["smoothing"]
        if info.get("note"):
            res["note"] = info["note"]
        return res
    radii = None if chord else job.get("radii")
    # the kernel's circular fillet takes only one radius (Radius A != B fails
    # in it: SM_ERR_NULL_POINTER); its chamfer takes two
    two = int(job["xsect"]) != 0 and abs(abs(float(job["radius_a"])) - abs(float(job["radius_b"]))) > \
        1e-9 * max(abs(float(job["radius_a"])), abs(float(job["radius_b"])))
    # a chamfer sized by its distances (how far each rail sits from the
    # crossing, on A and on B), not by the ball's radii: one ball per section
    setback = bool(job.get("setback")) and int(job["xsect"]) == 0 and not chord and not blend
    if chord or blend or radii or two or setback:
        # our own sections (secfillet.py): the kernel's fillet has one ball
        # radius, a chord or a variable radius (job['radii'] = start, end;
        # start at the crossing's end nearer job['start_point']) needs one
        # per section; Radius A != B: the conic between the ball's feet
        # (secfillet.conic); a blend is built between the rails directly (no
        # circular fillet, trim and loft between its edges)
        import secfillet
        sa = 1.0 if float(job["radius_a"]) >= 0 else -1.0
        sb = 1.0 if float(job["radius_b"]) >= 0 else -1.0
        shape = {1: "G1", 2: "G2", 3: "G3"}.get(blend) or ("LINEAR" if int(job["xsect"]) == 0 else "CIRCULAR")
        try:
            f, info = secfillet.build(sm, A, B, sa, sb, abs(float(job["radius_a"])), abs(float(job["radius_b"])),
                                      chord=float(chord) if chord else None, shape=shape,
                                      tolerance=float(job.get("tolerance", 1e-4)),
                                      radii=[float(r) for r in radii] if radii else None,
                                      start=job.get("start_point"), setback=setback)
        except RuntimeError as exc:
            if not setback or radii or two:
                raise
            # a rail running off a surface's edge near the crossing's end (no
            # foot there for a section): the kernel's chamfer, its two ball
            # radii those whose feet sit at the distances mid-crossing (exact
            # between planes)
            ra, rb = _setback_ball_radii(A, B, sa, sb, abs(float(job["radius_a"])), abs(float(job["radius_b"])))
            job = dict(job, radius_a=sa * ra, radius_b=sb * rb, setback=False)
            res = _job_fillet(job, A, B)
            res["note"] = (f"chamfer by the kernel ({exc}): its distances are exact where the angle between "
                           "the surfaces is the crossing's middle's")
            return res
        f = _orient_fillet(f, (A, B))
        res = _fillet_finish(job, f, A, B)
        if info.get("setback"):
            res["setback"] = info["setback"]
        res["radius"] = info["radius"][1]
        res["radius_range"] = info["radius"]
        res["chord"] = info["chord"]
        res["sections"] = info["sections"]
        if info.get("note"):
            res["note"] = info["note"]
        return res
    import filletends
    if filletends.uneven_ends(sm, A, B):
        # one surface ends along the crossing before the other: the kernel's
        # ball runs on past that end in a tapering one-sided tail; the same
        # circle / chamfer from exact sections ends square to the crossing
        # there. (Where a section's ball does not fit -- a crossing leaving a
        # surface through an edge at an angle -- the kernel's fillet as before.)
        import secfillet
        sa = 1.0 if float(job["radius_a"]) >= 0 else -1.0
        sb = 1.0 if float(job["radius_b"]) >= 0 else -1.0
        try:
            f, _ = secfillet.build(sm, A, B, sa, sb, abs(float(job["radius_a"])), abs(float(job["radius_b"])),
                                   shape="LINEAR" if int(job["xsect"]) == 0 else "CIRCULAR",
                                   tolerance=float(job.get("tolerance", 1e-4)))
            return _fillet_finish(job, _orient_fillet(f, (A, B)), A, B)
        except Exception:
            pass
    return _fillet_finish(job, _surface_fillet(job, A, B), A, B)


def _setback_ball_radii(A, B, sa, sb, da, db):
    """(r_A, r_B): the ball whose feet sit da from the crossing on A and db
    on B, at the middle of the longest crossing (secfillet.setback_radii)."""
    np = _np()
    import secfillet
    curves, _ = sm.intersect_breps(A, B)
    c = max(curves, key=lambda c: float(np.linalg.norm(np.subtract(c.end_point(), c.start_point())))
            if not c.is_closed() else float("inf"))
    t0, t1 = c.parameter_range()
    q = c.evaluate(0.5 * (t0 + t1))
    p = np.array([q.x, q.y, q.z] if hasattr(q, "x") else q, float)
    _, na, _ = secfillet.Base(sm, A, sa).foot(p)
    _, nb, _ = secfillet.Base(sm, B, sb).foot(p)
    ra, rb = secfillet.setback_radii(da, db, float(na @ nb))
    if min(ra, rb) <= 0:
        raise RuntimeError("no chamfer of these distances fits between the surfaces")
    return ra, rb


def _surface_fillet(job, A, B):
    """The kernel fillet face between the bases (world space)."""
    # optional *_base breps: surfaces to compute the fillet from (untrimmed);
    # "a" / "b" are what gets trimmed
    f, last = None, None
    key_a = "a_base" if "a_base" in job["breps"] else "a"
    key_b = "b_base" if "b_base" in job["breps"] else "b"
    done = False
    for ia in range(7):
        if done or (ia and _surface_variant(job, key_a, ia) is None):
            break
        for ib in range(7):
            fa, fb = _surface_variant(job, key_a, ia), _surface_variant(job, key_b, ib)
            if fa is None or fb is None:
                break
            try:
                f = sm.surface_surface_fillet(
                    fa, fb, radius1=job["radius_a"], radius2=job["radius_b"], tolerance=job.get("tolerance", 1e-4),
                    xsect_type=job["xsect"], mirror=False, complement=False)
            except Exception as exc:
                f, last = None, exc
            if f is not None and f.face_count() > 0:
                done = True
                break
            if ia == 0 and ib == 0 and last is None:
                # a plain "no fillet on these sides": moving seams will not help
                raise RuntimeError("no fillet found on these sides (try Flip A / Flip B)")
    if f is None or f.face_count() == 0:
        if last is not None:
            raise last
        raise RuntimeError("no fillet found on these sides (try Flip A / Flip B)")
    return _orient_fillet(f, (A, B))


def _fillet_finish(job, f, A, B):
    """Write the fillet; trim the bases back to its rails (trim_bases)."""
    save(f, job["out"]["fillet"])
    out = {"fillet": {"faces": f.face_count(), "area": f.area()}, "trim_errors": {}}

    if job.get("trim_bases"):
        # rails = fillet boundary edges lying on each base
        edges = f.edges()
        rail = {}
        # (not an end collapsed to a point: a variable radius tapering to 0)
        span = lambda e: _np().linalg.norm(_np().subtract(e.point_at(e.parameter_range()[0]), mid(e)))
        edges = [e for e in edges if span(e) > 1e-9] or edges
        for key, base in (("a", A), ("b", B)):
            rail[key] = min(edges, key=lambda e: dist_to_brep(mid(e), base))
        rmax = max(abs(float(job["radius_a"])), abs(float(job["radius_b"])))
        import filletends
        size = filletends.size_of(A, B)
        ends = filletends.crossing_ends(sm, A, B, size)
        for key, other in (("a", "b"), ("b", "a")):
            try:
                base = world_brep(job, key)  # fresh: the fillet must not share it
                pa, pb = mid(rail[key]), mid(rail[other])
                probe = tuple(pa[i] + 0.5 * (pb[i] - pa[i]) for i in range(3))
                face = min(base.faces(), key=lambda fc: fc.closest_point(probe)[1])
                ref, d = face.closest_point(probe)  # on the base, between rail and seam
                # exact imprint along the rail (a sheet standing across the base;
                # a single-direction projection also hits the far side of closed
                # surfaces such as a revolve and deletes the wrong region)
                sheets = [_rail_sheet(rail[key], base, max(0.25 * rmax, 1e-4))]
                # a rail that stops inside the base (the other surface ends first
                # along the crossing): close the cut square to the crossing at its
                # end -- a notch, the rest of the base keeps its own edge
                t0, t1 = rail[key].parameter_range()
                for q in (rail[key].point_at(t0), rail[key].point_at(t1)):
                    end = filletends.notch_sheet(sm, base, q, ends, size, max(0.25 * rmax, 1e-4))
                    if end is not None:
                        sheets.append(end)
                import os, tempfile
                paths = {}
                for i, sh in enumerate(sheets):
                    fd, sp = tempfile.mkstemp(suffix=".sm")
                    os.close(fd)
                    save(sh, sp)
                    paths[f"sheet{i}"] = sp
                fd, op_ = tempfile.mkstemp(suffix=".sm")
                os.close(fd)
                sub = {"breps": dict(target=job["breps"][key], **paths),
                       "xforms": {"target": job.get("xforms", {}).get(key)},
                       "cutter_breps": list(paths), "ref_point": list(ref), "action": "DELETE", "scope": "PICKED",
                       "direction": [0.0, 0.0, 1.0], "out": {"DELETE": op_},
                       "extend": len(sheets) > 1}   # the notch's cuts reach across; the seams heal again
                job_trim(sub)
                import shutil
                shutil.move(op_, job["out"][key])
                for sp in paths.values():
                    os.remove(sp)
                t = load(job["out"][key])
                out[key] = {"faces": t.face_count(), "area": t.area()}
            except Exception as exc:
                out["trim_errors"][key] = str(exc)
    return out


# ---------------------------------------------------------------------------
# Cutters that stop short: extended (naturally, exactly) until they reach across
# ---------------------------------------------------------------------------

EXTEND_STEPS = (0.05, 0.15, 0.4, 1.0, 2.0)     # fractions of the target's size, tried in turn


def _poly_dist(q, P):
    """Distance from point q to the polyline P (n, 3)."""
    np = _np()
    seg = P[1:] - P[:-1]
    t = np.clip(np.einsum("ij,ij->i", q - P[:-1], seg) / np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-30), 0, 1)
    return float(np.min(np.linalg.norm(P[:-1] + seg * t[:, None] - q, axis=1)))


def _free_ends(target, cutter, edge_polys, tol, curves=None):
    """End points of the intersection curves of target and cutter that lie
    inside the target (not on one of its edges): where the cut stops short
    and the cutter has to go on. None when they do not intersect at all.
    curves: their intersection curves, when known."""
    np = _np()
    if curves is None:
        try:
            curves = sm.intersect_breps(target, cutter)[0]
        except Exception:
            return None
    if not curves:
        return None
    tips = []
    for c in curves:
        try:
            if c.is_closed():
                continue
            pts = [np.array(c.start_point(), float), np.array(c.end_point(), float)]
        except Exception:
            continue
        if np.linalg.norm(pts[0] - pts[1]) <= tol:
            continue                                   # closed after all
        tips += pts
    ends = []
    for i, q in enumerate(tips):
        # where two pieces of one cut meet (a loop split at a seam) the cut goes on
        if any(j != i and np.linalg.norm(q - r) <= tol for j, r in enumerate(tips)):
            continue
        if not any(_poly_dist(q, P) <= tol for P in edge_polys):
            ends.append(q)
    return ends


def _edge_polys(b):
    np = _np()
    return [np.array(p, float) for p in (_edge_poly(e, 64) for e in b.edges()) if len(p) > 1]


def _iso(s, edge, n=96):
    np = _np()
    (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
    ts = np.linspace(0.0, 1.0, n)
    if edge in ("U0", "U1"):
        u = u0 if edge == "U0" else u1
        return np.array([s.evaluate(u, v0 + (v1 - v0) * t) for t in ts], float)
    v = v0 if edge == "V0" else v1
    return np.array([s.evaluate(u0 + (u1 - u0) * t, v) for t in ts], float)


def _target_size(target):
    np = _np()
    lo, hi = (np.array(v, float) for v in target.bounding_box())
    return float(np.linalg.norm(hi - lo)) or 1.0


def extended_surface_cutter(target, cutter, met=None):
    """The cutting surface, extended at the boundaries where its cut stops
    inside the target until the cut reaches the target's edges (or the
    longest extension tried). A cutter that already cuts across, or that is
    not a single surface, comes back as it is. met: the intersection curves
    of the two, when known. Returns (brep, edges extended)."""
    size = _target_size(target)
    tol = 1e-3 * size
    polys = _edge_polys(target)
    ends = _free_ends(target, cutter, polys, tol, met)
    if not ends or cutter.face_count() != 1:
        return cutter, []
    s0 = cutter.faces()[0].surface()      # a trimmed cutter: its whole surface first
    d0 = ext.surface_cvs(s0)
    best, need, s = cutter, set(), s0
    # a seam (the surface closes there) or a pole is no edge to extend
    isos = {e: _iso(s0, e) for e in ("U0", "U1", "V0", "V1")}
    np = _np()
    shut = set()
    for a, b in (("U0", "U1"), ("V0", "V1")):
        if np.max(np.linalg.norm(isos[a] - isos[b], axis=1)) <= tol:
            shut |= {a, b}
    for e, P in isos.items():
        if np.max(np.linalg.norm(P - P.mean(axis=0), axis=1)) <= tol:
            shut.add(e)
    open_edges = [e for e in ("U0", "U1", "V0", "V1") if e not in shut]
    if not open_edges:
        return cutter, []
    for f in EXTEND_STEPS:
        more = set()        # (an end at a crease or a knot of the cutter is no reason to extend)
        for q in ends:
            dist, e = min((_poly_dist(q, _iso(s, e)), e) for e in ("U0", "U1", "V0", "V1"))
            if dist <= tol and e in open_edges:
                more.add(e)
        if not more:
            break
        need |= more
        d, s = d0, None
        try:
            for e in sorted(need):
                s = ext.surface_from_cvs(*extend_grid(d, e, f * size, chunks=True))
                d = ext.surface_cvs(s)
        except Exception:
            break
        cand = ext.brep_from_surface(s)
        ends = _free_ends(target, cand, polys, tol)
        if ends is None:
            break
        best = cand
        if not ends:
            break
    return best, sorted(need)


def through_surface_cutter(target, cutter):
    """The cutting surface extended (its natural continuation) past every open
    edge until that edge lies outside the target's box, so it cuts all the
    way through (a short tube through both walls of a hood). Seams and poles
    stay. A cutter of several faces comes back as it is. Returns (brep, edges)."""
    np = _np()
    if cutter.face_count() != 1:
        return cutter, []
    size = _target_size(target)
    tol = 1e-3 * size
    lo, hi = (np.array(v) for v in target.bounding_box())
    lo, hi = lo - tol, hi + tol
    s0 = cutter.faces()[0].surface()
    isos = {e: _iso(s0, e) for e in ("U0", "U1", "V0", "V1")}
    shut = set()
    for a, b in (("U0", "U1"), ("V0", "V1")):
        if np.max(np.linalg.norm(isos[a] - isos[b], axis=1)) <= tol:
            shut |= {a, b}
    for e, P in isos.items():
        if np.max(np.linalg.norm(P - P.mean(axis=0), axis=1)) <= tol:
            shut.add(e)

    def outside(P):          # every point of the edge off the target's box
        return bool(np.all(np.any((P < lo) | (P > hi), axis=1)))
    d, s, done = ext.surface_cvs(s0), s0, []
    for e in ("U0", "U1", "V0", "V1"):
        if e in shut or outside(_iso(s, e)):
            continue
        for f in EXTEND_STEPS + (4.0,):
            try:
                cand = ext.surface_from_cvs(*extend_grid(d, e, f * size, chunks=True))
            except Exception:
                break
            if outside(_iso(cand, e)) or f == 4.0:
                d, s = ext.surface_cvs(cand), cand
                done.append(e)
                break
    if not done:
        return cutter, []
    return ext.brep_from_surface(s), done


def _curve_sheet(data, direction, L):
    np = _np()
    d = np.array(direction, float)
    c = sm.translate(curve(data), tuple(-0.5 * L * d))
    return ext.brep_from_surface(sm.create_extrude_surface(c, tuple(L * d)))


def _is_closed_data(data):
    np = _np()
    P = np.array(_poly(curve(data), 64))
    return np.linalg.norm(P[0] - P[-1]) <= 1e-6 * (np.ptp(P, axis=0).max() or 1.0)


def _curve_gap(target, data, n=33):
    """Largest distance from the curve to the target."""
    return max(dist_to_brep(tuple(q), target) for q in _poly(curve(data), n))


def extended_curve_data(target, data, sheets, direction=None):
    """An open cutting curve, extended at the ends where its cut stops inside
    the target, until it reaches the target's edges. sheets(data) gives the
    cutter sheets of a curve; direction: the projection (ends are compared
    across it), None for a curve cut along itself. Returns (data, ends
    extended: "start" / "end")."""
    np = _np()
    if _is_closed_data(data):
        return data, []                                  # closed: nothing to extend
    size = _target_size(target)
    tol = 1e-3 * size
    if direction is None:
        flat = lambda q: q
    else:
        d = np.array(direction, float)
        d /= np.linalg.norm(d) or 1.0
        flat = lambda q: q - (q @ d) * d                 # across the projection direction
    polys = _edge_polys(target)

    def free(dat):
        out, hit = [], False
        for sh in sheets(dat):
            e = _free_ends(target, sh, polys, tol)
            if e is not None:
                hit = True
                out += e
        return out if hit else None

    try:
        ends = free(data)
    except Exception:
        return data, []
    if not ends:
        return data, []
    best, need = data, set()
    P = np.array(_poly(curve(data), 64))
    a, b = P[0], P[-1]
    for f in EXTEND_STEPS:
        more = set()        # (an end at a corner of the curve is no reason to extend)
        for q in ends:
            da, db = np.linalg.norm(flat(q - a)), np.linalg.norm(flat(q - b))
            if min(da, db) <= tol:
                more.add("start" if da <= db else "end")
        if not more:
            break
        need |= more
        try:
            cand = data
            for which in sorted(need):
                cand = extend_curve(cand, which == "start", f * size, chunks=True)
            ends = free(cand)
        except Exception:
            break
        if ends is None:
            break
        best = cand
        Q = np.array(_poly(curve(cand), 64))
        a, b = Q[0], Q[-1]
        if not ends:
            break
    return best, sorted(need)


class PullCutter(SurfaceCutter):
    """A curve on (or near) the target, cut along itself -- no projection: a
    sheet standing across the target along its normals, the curve exactly in
    its middle (one sheet per smooth piece, as for projected curves). Its
    side is the side of the sheet, like a cutting surface's."""

    def __init__(self, target, data):
        np = _np()
        self.data = data
        self.sheets = pull_sheets(target, data)
        P, N = [], []
        for sh in self.sheets:
            arr, _ = mesh_arrays(sm, sh, chord_height_tolerance=0.0005)
            P.append(arr["points"].astype(float))
            N.append(arr["normals"].astype(float))
        self.P, self.N = np.concatenate(P), np.concatenate(N)

    def split(self, b, ref):
        for sh in self.sheets:
            b = sm.boolean_with_options(b, sh.copy(), operation=sm.BooleanOp.UNION, imprinting=True,
                                        keep_other_brep=True)
            if b is None:
                return None
        return b

    def sheet_list(self, b):
        return [sh.copy() for sh in self.sheets]


def pull_sheets(target, data):
    """The sheets of a curve cut along itself: half height enough to pass
    through the target where the curve is off it, small enough not to reach
    other parts of it (the far wall of a vase)."""
    h = max(2.0 * _curve_gap(target, data), 0.02 * _target_size(target))
    return [_normal_sheet(piece, target, h) for piece in corner_pieces(data)]


def _pulled(target, c):
    """Is curve c cut along itself? c["pull"]: True, False or "auto" (when it
    lies on the target)."""
    mode = c.get("pull", False)
    if mode == "auto":
        try:
            return _curve_gap(target, c) <= 1e-3 * _target_size(target)
        except Exception:
            return False
    return bool(mode)


def build_cutters(job, strict):
    """Trim / split cutters: projected curves, curves cut along themselves
    (on the surface) and cutting surfaces. With job['extend'] a curve or
    surface whose cut stops inside the target is extended until it reaches
    across (job['extended'] lists what was). strict: a cutting surface that
    misses the target is an error (Trim), else it is left out (Split)."""
    extend = job.get("extend", False)
    target = _world_copy(job, "target")
    cutters, extended = [], []
    for i, c in enumerate(job.get("curves", [])):
        if _pulled(target, c):
            if extend:
                data, ends = extended_curve_data(target, c, lambda dat: pull_sheets(target, dat))
                if ends:
                    c = data
                    extended.append({"curve": i, "ends": ends})
            cutters.append(PullCutter(target, c))
            continue
        direction = c.get("dir") or job["direction"]
        if extend:
            np = _np()
            P = np.array(_poly(curve(c), 64))
            lo, hi = (np.array(v) for v in target.bounding_box())
            L = 4.0 * (_target_size(target) + float(np.max(np.linalg.norm(P - 0.5 * (lo + hi), axis=1))))
            data, ends = extended_curve_data(target, c, lambda dat: [_curve_sheet(dat, direction, L)], direction)
            if ends:
                c = dict(data, dir=c.get("dir"))
                extended.append({"curve": i, "ends": ends})
        cutters.append(CurveCutter(c, direction, job.get("reach", "BOTH")))
    for key in job.get("cutter_breps", []):
        cut = _world_copy(job, key)
        met = sm.intersect_breps(target, cut)[0]
        if not met:
            if strict:
                raise RuntimeError("cutter surface does not intersect the target")
            continue
        brep = None
        if job.get("through"):      # all the way through the part
            brep, edges = through_surface_cutter(target, cut)
            if edges:
                extended.append({"surface": key, "edges": edges})
            else:
                brep = None
        elif extend:
            brep, edges = extended_surface_cutter(target, cut, met)
            if edges:
                extended.append({"surface": key, "edges": edges})
            else:
                brep = None
        cutters.append(SurfaceCutter(job, key, brep))
    job["extended"] = extended
    return cutters


def _inner_point(f, n=13):
    """A point well inside face f: of a grid of (u, v) the face calls inside,
    the one farthest from its edges. The kernel's interior_point() can lie on
    an edge (the top of a notch's arc)."""
    np = _np()
    try:
        (u0, v0), (u1, v1) = f.uv_domain()
        surf = f.surface()
        E = [np.array(p) for p in (_edge_poly(e, 64) for e in f.edges()) if len(p)]
        E = np.vstack(E) if E else None
        at = [(float(u), float(v)) for u in np.linspace(u0, u1, n + 2)[1:-1] for v in np.linspace(v0, v1, n + 2)[1:-1]]
        if E is None:
            at = [uv for uv in at if f.classify_uv(*uv) == "inside"]
            if at:
                return np.array(surf.evaluate(*at[0]))
        else:
            # every point's distance first, then the trim test from the farthest on: it is asked a few times
            P = np.array([surf.evaluate(*uv) for uv in at], float)
            d = np.concatenate([np.min(np.linalg.norm(E[None] - p[:, None], axis=2), axis=1)
                                for p in np.array_split(P, max(1, len(P) * len(E) // 200000))])
            for i in np.argsort(-d, kind="stable").tolist():
                if f.classify_uv(*at[i]) == "inside":
                    return P[i]
    except Exception:
        pass
    return np.array(f.interior_point())


def _untrim_regions(job):
    """The surface as it was before its trims ("untrimmed") cut along the
    trimmed one's ("target") cut edges -- the edges that are not the
    untrimmed surface's own boundary. Returns (b, faces, groups, present,
    removed, untrimmed, current, own-edge test): present groups are on the
    trimmed surface, removed ones were trimmed away."""
    np = _np()
    cur = world_brep(job, "target")
    unt = world_brep(job, "untrimmed")
    lo, hi = (np.array(v) for v in unt.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    tol = 1e-5 * size
    on_own = _near_edges(unt, 10 * tol)
    cut_edges = []
    for e in cur.edges():
        pts = _edge_poly(e, 9)
        if pts and not all(on_own(p) for p in np.array(pts)[1:-1]):
            cut_edges.append(e)
    if not cut_edges:
        raise RuntimeError("nothing is trimmed on this surface")
    cutters = []
    for e in cut_edges:
        d = ext.curve_cvs(e.curve())
        data = {"degree": d["degree"], "points": [list(p) for p in d["points"]], "knots": list(d["knots"]),
                "weights": list(d["weights"]) if d.get("weights") else None}
        cutters.append(PullCutter(unt, data))
    lo2, hi2 = (np.array(v) for v in cur.bounding_box())
    sub = dict(job, ref_point=list(job.get("point") or (0.5 * (lo2 + hi2)).tolist()))
    sub["breps"] = dict(job["breps"], target=job["breps"]["untrimmed"])
    sub["xforms"] = dict(job.get("xforms", {}), target=job.get("xforms", {}).get("untrimmed"))
    b, faces, groups, _, _ = _regions(sub, cutters)
    cur_faces = cur.faces()

    def on_current(p):
        """Is p (on the untrimmed surface) inside the trimmed one? The face's own
        trim test on the surface parameters -- a distance test called a removed
        area present when its sample point lay near the cut edge."""
        q = tuple(float(v) for v in p)
        for f in cur_faces:
            try:
                _, uvs, d = sm.surface_closest_point(f.surface(), q)
                if d <= 100 * tol and any(f.classify_uv(float(uv.x), float(uv.y)) in ("inside", "boundary")
                                          for uv in uvs):
                    return True
            except Exception:
                if f.closest_point(q)[1] <= 10 * tol:
                    return True
        return False
    present, removed = [], []
    for gi, g in enumerate(groups):
        f = max((faces[i] for i in g), key=lambda fc: fc.area(1e-3))
        (present if on_current(_inner_point(f)) else removed).append(gi)
    area_present = sum(faces[i].area(1e-6) for gi in present for i in groups[gi])
    if abs(area_present - cur.area(1e-6)) > 1e-3 * max(cur.area(1e-6), 1e-12):
        raise RuntimeError("this surface has more on it than trims (a fillet?) -- use Untrim for all of it")
    if not removed:
        raise RuntimeError("no trimmed-away area found")
    return b, faces, groups, present, removed, unt, cur, on_own


def job_untrim_preview(job):
    """The areas trimmed away (out_region<i>.sm, the untrimmed body's local
    space) and a world point inside each, for picking them in the viewport."""
    b, faces, groups, present, removed, unt, cur, _ = _untrim_regions(job)
    x = job.get("xforms", {}).get("untrimmed")
    points = []
    for k, gi in enumerate(removed):
        part = b.copy()
        pf = part.faces()
        ext.delete_faces(part, [f for i, f in enumerate(pf) if i not in groups[gi]])
        save(to_local(part, x), os.path.join(job["out_dir"], f"out_region{k}.sm"))
        f = max((faces[i] for i in groups[gi]), key=lambda fc: fc.area(1e-3))
        points.append([float(v) for v in _inner_point(f)])
    return {"regions": len(removed), "points": points}


def job_untrim_region(job):
    """Untrim areas: the trimmed-away areas nearest job["points"] (world;
    or job["point"], a point on a cut edge) come back; the cut edges between
    them and the rest are merged away. The other trims stay."""
    np = _np()
    pts = job.get("points") or [job["point"]]
    if job.get("point") is not None and not job.get("points"):
        # a click on an edge: it must be a cut edge, not the surface's own
        cur = world_brep(job, "target")
        unt = world_brep(job, "untrimmed")
        lo, hi = (np.array(v) for v in unt.bounding_box())
        on_own = _near_edges(unt, 1e-4 * (float(np.linalg.norm(hi - lo)) or 1.0))
        q = np.array(job["point"], float)
        best = min((e for e in cur.edges() if _edge_poly(e, 9)),
                   key=lambda e: float(np.min(np.linalg.norm(np.array(_edge_poly(e, 9)) - q, axis=1))))
        if all(on_own(p) for p in np.array(_edge_poly(best, 9))[1:-1]):
            raise RuntimeError("that edge is the surface's own boundary: nothing was trimmed there")
    b, faces, groups, present, removed, unt, cur, on_own = _untrim_regions(job)
    back = set()
    for pt in pts:
        q = tuple(float(v) for v in pt)
        back.add(min(removed, key=lambda gi: min(faces[i].closest_point(q)[1] for i in groups[gi])))
    keep = set(present) | back
    drop = [f for i, f in enumerate(faces) if not any(i in groups[gi] for gi in keep)]
    if drop:
        ext.delete_faces(b, drop)
    b = heal_cut_seams(b, unt)
    left = sum(1 for e in b.edges() if _edge_poly(e, 9)       # (world, as on_own: before to_local moves b)
               and not all(on_own(p) for p in np.array(_edge_poly(e, 9))[1:-1]))
    n_faces, area = b.face_count(), b.area(1e-6)
    save(to_local(b, job.get("xforms", {}).get("untrimmed")), job["out"]["result"])
    return {"faces": n_faces, "area": area, "cuts_left": left,
            "restored": float(sum(faces[i].area(1e-6) for gi in back for i in groups[gi]))}


def _solid_caps(solid, cutters):
    """Each cutter sheet cut down to its part inside the solid, split along
    the other cutters' sheets: the faces that close the pieces of a split."""
    per = [c.sheet_list(solid) for c in cutters]
    caps = []
    for ci, sheets in enumerate(per):
        for sh in sheets:
            try:
                cap = sm.boolean_with_options(sh, solid.copy(), operation=sm.BooleanOp.INTERSECTION)
            except Exception:
                cap = None
            if cap is None or cap.face_count() == 0:
                continue
            for cj, others in enumerate(per):
                if cj == ci:
                    continue
                for o in others:
                    cut = sm.boolean_with_options(cap, o.copy(), operation=sm.BooleanOp.UNION, imprinting=True,
                                                  keep_other_brep=True)
                    if cut is not None and cut.face_count():
                        cap = cut
            caps.append(cap)
    return caps


def _solid_cells(b, caps, size):
    """The closed pieces of a solid cut along sheets. b: the solid imprinted
    along every cut (outward normals); caps: the sheets' parts inside it.
    Round every edge, the faces meeting there (b's and the caps') are put in
    angular order; each wedge between two neighbours joins the sides of the
    two faces that look into it. A b face's outer side is the outside; a
    group of face sides that never reaches it is a piece. Returns
    [(b face indices, {cap index: face indices})]; a cap face with the same
    piece on both sides (a cut that stops inside the body) is left out."""
    np = _np()
    F = [(f, None) for f in b.faces()]                 # (face, cap index or None for b)
    for k, cap in enumerate(caps):
        F += [(f, k) for f in cap.faces()]
    nb = b.face_count()
    delta, near = 2e-3 * size, 1e-4 * size
    E = []                                             # every face's edges: (face index, edge, polyline)
    for gi, (f, _) in enumerate(F):
        for e in f.edges():
            P = np.array(_edge_poly(e, 24), float)
            if len(P) >= 2 and e.length() > near:
                E.append((gi, e, P))

    def normal(gi, q):
        f, k = F[gi]
        _, uvs, _ = sm.surface_closest_point(f.surface(), tuple(map(float, q)))
        u, v = uvs[0].x, uvs[0].y
        n = np.array(f.outward_normal_at_uv(u, v) if k is None else f.normal_at_uv(u, v), float)
        return n / (np.linalg.norm(n) or 1.0)

    def into(gi, m, t):
        """Unit direction from m into face gi, square to the edge (None: both ways, a seam).
        A face narrower than the step (a sliver where a cut passes a corner)
        is tried again with shorter steps."""
        n = normal(gi, m)
        d = np.cross(n, t)
        d /= np.linalg.norm(d) or 1.0
        f = F[gi][0]
        for step in (delta, 0.25 * delta, 0.0625 * delta):
            ins = [f.closest_point(tuple(map(float, m + s * step * d)))[1] < 0.3 * step for s in (1.0, -1.0)]
            if ins[0] != ins[1]:
                return (d if ins[0] else -d), n
            if ins[0]:                                 # inside both ways: a seam
                break
        return None, n

    OUT = 2 * len(F)
    parent = list(range(OUT + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, c):
        parent[find(a)] = find(c)

    def node(gi, side):
        if F[gi][1] is None and side > 0:
            return OUT
        return 2 * gi + (0 if side > 0 else 1)

    for gi, e, P in E:
        t0, t1 = e.parameter_range()
        tm = 0.5 * (t0 + t1)
        m = np.array(e.point_at(tm), float)
        t = np.array(e.tangent_at(tm), float)
        t /= np.linalg.norm(t) or 1.0
        ring = {gi}
        for gj, e2, P2 in E:
            if gj in ring or np.min(np.linalg.norm(P2 - m, axis=1)) > 0.5 * float(
                    np.max(np.linalg.norm(np.diff(P2, axis=0), axis=1))) + near:
                continue
            if e2.closest_point(tuple(map(float, m)))[2] <= near:
                ring.add(gj)
        ent = []
        for gj in ring:
            d, n = into(gj, m, t)
            if d is not None:
                ent.append((gj, d, n))
        if len(ent) < len(ring) or not ent:
            continue                                   # a seam: the face meets itself
        a = ent[0][1]
        c = np.cross(t, a)
        ent.sort(key=lambda x: float(np.arctan2(x[1] @ c, x[1] @ a)))
        for i in range(len(ent)):
            (ga, da, na), (gb, db, nb_) = ent[i], ent[(i + 1) % len(ent)]
            sa = 1 if float(na @ np.cross(t, da)) > 0 else -1           # the wedge turns on from A ...
            sb = 1 if float(nb_ @ -np.cross(t, db)) > 0 else -1         # ... and ends at B
            union(node(ga, sa), node(gb, sb))
    out_root = find(OUT)
    cells = {}
    for gi in range(len(F)):
        for side in (1, -1):
            nd = node(gi, side)
            if nd == OUT or find(nd) == out_root:
                continue
            cells.setdefault(find(nd), {}).setdefault(gi, set()).add(side)
    result = []
    for members in cells.values():
        bf = sorted(gi for gi in members if gi < nb)
        if not bf:
            continue
        cf = {}
        for gi, sides in members.items():
            if gi >= nb and len(sides) == 1:
                k = F[gi][1]
                cf.setdefault(k, []).append(gi - nb - sum(caps[j].face_count() for j in range(k)))
        result.append((bf, cf))
    return result


ROUGH_ACC = 0.1          # a few per cent off at most, where 1e-3 took up to 100 times as long
ROUGH_SHARE = 0.85       # rough areas nearer than this to the largest are measured again properly


def _largest(faces, *acc):
    """The face of the largest area(*acc). Most are ruled out by a rough area."""
    faces = list(faces)
    if len(faces) > 1:
        rough = [f.area(ROUGH_ACC) for f in faces]
        top = max(rough)
        faces = [f for f, a in zip(faces, rough) if a >= ROUGH_SHARE * top]
    return faces[0] if len(faces) == 1 else max(faces, key=lambda f: f.area(*acc))


def _reach(f, n=17):
    """At least a face's area, nearly always: that of its surface over a grid of points, as far as the grid's cells
    reach into the face's box (the trims only take away)."""
    np = _np()
    srf = f.surface()
    (u0, u1), (v0, v1) = srf.u_domain(), srf.v_domain()
    P = np.array([[srf.evaluate(u, v) for v in np.linspace(v0, v1, n).tolist()]
                  for u in np.linspace(u0, u1, n).tolist()], float).reshape(n, n, 3)
    A, B, C, D = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]
    area = np.linalg.norm(np.cross(B - A, C - A), axis=2) + np.linalg.norm(np.cross(C - A, D - A), axis=2)
    Q = np.stack([A, B, C, D])
    lo, hi = Q.min(axis=0), Q.max(axis=0)
    pad = 0.1 * np.linalg.norm(hi - lo, axis=2)[..., None]              # (a cell bulges out of its corners' box)
    a, b = (np.array(x, float) for x in f.bounding_box())
    inside = np.all((lo - pad <= b) & (hi + pad >= a), axis=2)
    return 0.55 * float(area[inside].sum())                             # (a half, and a tenth more for the bends)


def _fill_trims(b, faces):
    """Have the kernel make the UV trim curves the faces lack (stitching and booleans leave them out). Measuring a face
    does that, and they are saved with the body. Which faces lack any is found on a copy: classify_uv makes them too,
    much faster, but fits them a little otherwise."""
    left = ext.count_missing_uv_trims(b)
    if not left:
        return
    probe = b.copy()
    rest = []
    for f, p in zip(b.faces(), probe.faces()):
        if not any(f == g for g in faces):
            continue
        try:                               # (nothing is made for a point outside the surface's range)
            (u0, u1), (v0, v1) = p.surface().u_domain(), p.surface().v_domain()
            p.classify_uv(0.5 * (u0 + u1), 0.5 * (v0 + v1))
        except Exception:
            pass
        now = ext.count_missing_uv_trims(probe)
        if now < left:
            f.area(10.0)                   # (the roughest measure: the trims are the same)
        else:
            rest.append(f)
        left = now
        if not left:
            return
    def points(f):
        d = ext.surface_cvs(f.surface())
        return d["count_u"] * d["count_v"]

    # some are still missing (flat faces' mostly): the faces they could be of, the simplest first, until none is
    for f in sorted(rest, key=points):
        if not ext.count_missing_uv_trims(b):
            return
        f.area(10.0)


def _widest(b, faces=None):
    """max(faces, key=area()) of a B-rep, asking the kernel for few areas (several ms each on a free-form face): in
    the order of what they could have at most, until none that is left could have more. faces: of b, all by default."""
    faces = list(b.faces() if faces is None else faces)
    try:
        _fill_trims(b, faces)
        reach = [_reach(f) for f in faces]
    except Exception:
        return max(faces, key=lambda f: f.area())
    best = None                            # (area, first place): of equal ones the first, as max does
    for i in sorted(range(len(faces)), key=lambda i: -reach[i]):
        if best is not None and reach[i] < best[0]:
            break
        a = faces[i].area()
        if best is None or a > best[0] or (a == best[0] and i < best[1]):
            best = a, i
    return faces[best[1]]


def _areas_to_sort(parts):
    """The parts' areas, good enough to sort them by: rough, those near another's measured again properly."""
    rough = [p.area(ROUGH_ACC) for p in parts]
    return [p.area() if any(j != i and min(a, o) >= ROUGH_SHARE * max(a, o) for j, o in enumerate(rough)) else a
            for i, (p, a) in enumerate(zip(parts, rough))]


def _cell_brep(b, caps, cell, tol):
    """One piece of a split solid: its faces of b and of the caps stitched
    into a closed body."""
    bf, cf = cell
    part = b.copy()
    keep = set(bf)
    drop = [f for i, f in enumerate(part.faces()) if i not in keep]
    if drop:
        ext.delete_faces(part, drop)
    for k, idx in cf.items():
        cp = caps[k].copy()
        keep = set(idx)
        drop = [f for i, f in enumerate(cp.faces()) if i not in keep]
        if drop:
            ext.delete_faces(cp, drop)
        ext.append_brep(part, cp)
    res = sm.stitch_advanced(part, tol, squeeze_small_edges=False, making_manifold_solid=True)
    out = res[0]
    try:
        sm.unify_normals(out, _largest(out.faces()), 100)
    except Exception:
        pass
    try:
        h = sm.heal_brep(out)
        # (before the save in any case: volume() also gives edges the trim curves the kernel left out)
        if h is not None and h.is_manifold_solid() and abs(h.volume(ROUGH_ACC)) > 0:
            return h
    except Exception:
        pass
    _volume(out, ROUGH_ACC)
    return out


def _job_split_solid(job, cutters, solid):
    """job_split for a closed solid: every piece a closed solid of its own."""
    np = _np()
    lo, hi = (np.array(v, float) for v in solid.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    b = solid.copy()
    for c in cutters:
        b = c.split(b, tuple(job["ref_point"]))
        if b is None or b.face_count() == 0:
            raise RuntimeError("the cut produced nothing (does the cutter cross the solid?)")
    caps = _solid_caps(solid, cutters)
    cells = _solid_cells(b, caps, size)
    if len(cells) < 2:
        raise RuntimeError("the cutters do not split this solid into separate pieces")
    tol = 1e-4 * size
    x = job.get("xforms", {}).get("target")
    keep = job.get("keep")
    if keep is not None:                    # the marked pieces joined into one body
        chosen = [cells[i] for i, k in enumerate(keep) if k and i < len(cells)]
        bf = sorted({i for c in chosen for i in c[0]})
        count = {}
        for c in chosen:
            for k, idx in c[1].items():
                for i in idx:
                    count[(k, i)] = count.get((k, i), 0) + 1
        cf = {}
        for (k, i), n in count.items():
            if n == 1:                      # a cap between two kept pieces goes
                cf.setdefault(k, []).append(i)
        part = _cell_brep(b, caps, (bf, cf), tol)
        try:              # no seam where the dropped wall met the faces (as Trim's merge)
            healed = heal_cut_seams(part, solid)
            if healed is not part and healed.is_manifold_solid():
                part = healed
        except Exception:
            pass
        save(to_local(part, x), job["out"]["KEEP"] if "KEEP" in job.get("out", {})
             else os.path.join(job["out_dir"], "out_KEEP.sm"))
        return {"regions": len(cells), "solid": True, "closed": bool(part.is_manifold_solid())}
    parts, points, closed = [], [], []
    for gi, cell in enumerate(cells):
        part = _cell_brep(b, caps, cell, tol)
        points.append([float(v) for v in _inner_point(_largest(part.faces(), 1e-3))])
        closed.append(bool(part.is_manifold_solid()))
        parts.append(part)
    areas = _areas_to_sort(parts)
    for gi, part in enumerate(parts):
        save(to_local(part, x), os.path.join(job["out_dir"], f"out_region{gi}.sm"))
    return {"regions": len(cells), "areas": areas, "extended": job.get("extended", []), "points": points,
            "sides": [[None] * len(cutters) for _ in cells], "picked": 0, "solid": True, "closed": closed}


def job_split(job):
    """Split the target along all cutters and write EVERY region as its own
    brep (out_region<i>.sm in out_dir). Cutting surfaces that miss the target
    are ignored; nothing is removed. With job["solids"] a closed solid comes
    apart into closed solids (each piece capped where it was cut); then
    job["keep"] (one bool per piece) writes the kept pieces joined into one
    body as out_KEEP.sm."""
    cutters = build_cutters(job, strict=False)
    if not cutters:
        raise RuntimeError("nothing crosses this surface")
    if "ref_point" not in job:
        lo, hi = world_brep(job, "target").bounding_box()
        job["ref_point"] = [0.5 * (lo[i] + hi[i]) for i in range(3)]
    if job.get("solids"):
        target = world_brep(job, "target")
        try:
            is_solid = bool(target.is_manifold_solid())
        except Exception:
            is_solid = False
        if is_solid:
            return _job_split_solid(job, cutters, target)
    b, faces, groups, picked, sides = _regions(job, cutters)
    if len(groups) < 2:
        raise RuntimeError("the cutters do not split this surface into separate regions")
    x = job.get("xforms", {}).get("target")
    areas, points = [], []
    for g in groups:   # a point inside each region (world), the one its side is judged at
        f = _largest((faces[i] for i in g), 1e-3)
        points.append([float(v) for v in _inner_point(f)])
    for gi, g in enumerate(groups):
        part = b.copy()
        pf = part.faces()
        keep = set(g)
        drop = [f for i, f in enumerate(pf) if i not in keep]
        if drop:
            ext.delete_faces(part, drop)
        save(to_local(part, x), os.path.join(job["out_dir"], f"out_region{gi}.sm"))
        areas.append(part.area())
    return {"regions": len(groups), "areas": areas, "extended": job.get("extended", []),
            "points": points, "sides": [list(sd) for sd in sides], "picked": picked}


def job_imprint(job):
    """Curves, edges or surfaces imprinted on the target as edges of its own
    (Project with Output: Edge): kernel/imprint.py."""
    import imprint
    return imprint.run(job, sys.modules[__name__])


def _shared_edges(b):
    return sum(1 for e in b.edges() if len(e.faces()) == 2)


def job_join(job):
    """Merge several breps (world space) into one and stitch coincident edges
    within `tolerance`. Written in the local space of job['into']."""
    keys = job["order"]
    breps = [world_brep(job, k) for k in keys]
    before = sum(_shared_edges(b) for b in breps)
    # the faces are copied in as they are: a MERGE boolean would intersect
    # them first, and surfaces that touch tangentially along an edge (a blend
    # built G1/G2 into a trimmed face) break it or come out with damaged trims
    merged = breps[0]
    for b in breps[1:]:
        ext.append_brep(merged, b)
    res = sm.stitch_advanced(merged, float(job.get("tolerance", 1e-3)), squeeze_small_edges=False,
                             making_manifold_solid=False)
    b = res[0]
    shared = _shared_edges(b)
    if shared - before <= 0:
        raise RuntimeError("no edges within the stitch tolerance -- the surfaces do not touch "
                           "(raise Tolerance in the F9 panel if they are close)")
    # consistent face orientation (stitched sheets can come in flipped; the
    # fillet then cannot tell which side of an edge is outside)
    try:
        start = _widest(b)
        sm.unify_normals(b, start, 100)
    except Exception:
        pass
    try:
        solid = bool(b.is_manifold_solid())
    except Exception:
        solid = False
    volume = 0.0
    if solid:
        # a closed shell from stitching has no consistent orientation / inside
        # region yet; healing turns it into a real solid with a volume
        try:
            h = sm.heal_brep(b)
            v = h.volume(REPORT_ACC) if h is not None else 0.0
            if h is not None and abs(v) > 0:
                b, volume = h, abs(v)
        except Exception:
            pass
    save(to_local(b, job.get("xforms", {}).get(job.get("into"))), job["out"]["joined"])
    return {"faces": b.face_count(), "stitched": shared - before, "max_gap": float(res[4]) if len(res) > 4 else 0.0,
            "solid": solid, "volume": volume}


def _edge_copy(e):
    """A fresh exact copy of edge e's curve over its own range (the cap faces
    adopt the curves they are given, so never the brep's own). The range is cut
    out by knot insertion when the edge uses only part of its curve."""
    return _curve_span(e.curve(), *e.parameter_range())


def _curve_span(c, t0, t1):
    """An exact copy of curve c between its parameters t0 < t1 (knot insertion)."""
    np = _np()
    d = ext.curve_cvs(c)
    p, U = int(d["degree"]), [float(k) for k in d["knots"]]
    P = np.array(d["points"], float)
    w = np.array(d["weights"], float) if d.get("weights") else np.ones(len(P))
    Pw = [np.append(x * wi, wi) for x, wi in zip(P, w)]
    span = (U[-1] - U[0]) or 1.0
    eps = 1e-12 * span
    for t, keep_left in ((t1, True), (t0, False)):    # cut the far end first: t0's knots stay put
        if not U[0] + eps < t < U[-1] - eps:
            continue
        have = sum(1 for k in U if abs(k - t) <= eps)
        Pw, U = _insert_knot(Pw, U, p, t, max(0, p - have))
        first = min(i for i in range(len(U)) if abs(U[i] - t) <= eps)   # t now p times from here
        if keep_left:            # CV first-1 is the curve's point at t
            Pw, U = Pw[:first], U[:first] + [t] * (p + 1)
        else:
            Pw, U = Pw[first - 1:], [t] * (p + 1) + U[first + p:]
    pts = [tuple(map(float, x[:3] / x[3])) for x in Pw]
    wts = [float(x[3]) for x in Pw]
    rational = max(abs(x - 1.0) for x in wts) > 1e-12
    return ext.curve_from_cvs(p, pts, U, wts if rational else None)


def _edge_points(e, n=17):
    np = _np()
    t0, t1 = e.parameter_range()
    return np.array([e.point_at(float(t)) for t in np.linspace(t0, t1, n)], float)


def _plane_of(P, tol):
    """(unit normal, point) of the plane through points P, or None when they
    stray from it by more than tol (or lie on a line)."""
    np = _np()
    c = P.mean(axis=0)
    _, s, vt = np.linalg.svd(P - c)
    n = vt[2]
    if s[1] <= tol or np.abs((P - c) @ n).max() > tol:
        return None
    return n, c


def _open_loops(b, tol):
    """The open boundary of b as loops of edges (each a list of edges in
    order). An edge is open when its one face uses it once (a periodic seam
    is used twice by its face). Zero-length (pole) edges are left out."""
    uses = {}
    for f in b.faces():
        for loop in f.boundary_loops():
            for e, _ in loop:
                uses[e] = uses.get(e, 0) + 1
    free = [e for e in b.edges() if len(e.faces()) == 1 and uses.get(e, 0) == 1 and e.length() > tol]
    ends = {}
    for e in free:
        t0, t1 = e.parameter_range()
        ends[e] = (_np().array(e.point_at(t0), float), _np().array(e.point_at(t1), float))
    loops, left = [], list(free)
    while left:
        e = left.pop(0)
        chain, head, tail = [e], ends[e][0], ends[e][1]
        while _np().linalg.norm(head - tail) > tol:
            nxt = None
            for f in left:
                a, z = ends[f]
                if _np().linalg.norm(a - tail) <= tol:
                    nxt, tail = f, z
                elif _np().linalg.norm(z - tail) <= tol:
                    nxt, tail = f, a
                if nxt is not None:
                    break
            if nxt is None:
                raise RuntimeError("the open edges do not close into loops")
            left.remove(nxt)
            chain.append(nxt)
        loops.append(chain)
    return loops


def _cap_pieces(loop, tol):
    """[(plane, curves)] that close one open loop: the loop itself when it is
    flat, else its runs of edges that share a plane, each closed by a straight
    line (a revolve of less than a full turn whose profile ends on the axis:
    two half caps meeting on the axis)."""
    np = _np()
    pts = [_edge_points(e) for e in loop]
    pl = _plane_of(np.vstack(pts), tol)
    if pl is not None:
        return [(pl, [_edge_copy(e) for e in loop])]
    runs, cur = [], [0]
    for i in range(1, len(loop)):
        if _plane_of(np.vstack([pts[j] for j in cur + [i]]), tol) is not None:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    if len(runs) and _plane_of(np.vstack([pts[j] for j in cur + runs[0]]), tol) is not None:
        runs[0] = cur + runs[0]              # the loop started inside a run
    else:
        runs.append(cur)
    if len(runs) < 2:
        raise RuntimeError("an open end is not flat -- it cannot be capped")
    out = []
    for run in runs:
        P = np.vstack([pts[j] for j in run])
        pl = _plane_of(P, tol)
        if pl is None:
            raise RuntimeError("an open end is not flat -- it cannot be capped")
        # the run's two loose ends: points used by one edge of the run only
        E = [(pts[j][0], pts[j][-1]) for j in run]
        loose = []
        for a in [q for pair in E for q in pair]:
            if sum(1 for pair in E for q in pair if np.linalg.norm(q - a) <= tol) == 1:
                loose.append(a)
        if len(loose) != 2:
            raise RuntimeError("an open end is not flat -- it cannot be capped")
        out.append((pl, [_edge_copy(loop[j]) for j in run]
                    + [sm.create_line_segment(tuple(map(float, loose[0])), tuple(map(float, loose[1])))]))
    return out


def _capped(walls, tol):
    """(brep, cap planes) of walls closed by flat caps, stitched and oriented
    like the first wall's first face (raises when it does not close)."""
    b = walls[0].copy()
    for w in walls[1:]:
        ext.append_brep(b, w)
    if len(walls) > 1:                # walls meeting each other (half turns): their shared edges are not ends
        b = sm.stitch_advanced(b, max(tol, 1e-7), squeeze_small_edges=False, making_manifold_solid=False)[0]
    planes = []                                       # [(normal, point, [curves])]
    for loop in _open_loops(b, tol):
        for (n, c), curves in _cap_pieces(loop, tol):
            for q in planes:
                if abs(abs(float(n @ q[0])) - 1.0) < 1e-9 and abs(float((c - q[1]) @ q[0])) <= tol:
                    q[2].extend(curves)
                    break
            else:
                planes.append((n, c, list(curves)))
    for _, _, curves in planes:
        try:
            cap = sm.create_planar_faces(curves)
        except Exception as exc:
            raise RuntimeError(f"a cap could not be made ({exc})")
        ext.append_brep(b, cap)
    # the walls come first in b: its first face is the first wall's
    b = sm.stitch_advanced(b, max(tol, 1e-7), squeeze_small_edges=False, making_manifold_solid=True)[0]
    first = walls[0].faces()[0]

    def off_first(f):
        try:
            return first.closest_point(f.interior_point())[1]
        except Exception:
            return float("inf")
    start = min(b.faces(), key=off_first)
    try:
        sm.unify_normals(b, start, 100)
    except Exception:
        pass
    try:
        solid = bool(b.is_manifold_solid())
    except Exception:
        solid = False
    if not solid:
        n_open = sum(1 for e in b.edges() if len(e.faces()) == 1)
        raise RuntimeError(f"the walls and caps do not close into a solid ({n_open} open edges) -- "
                           "use closed profiles, or open ones whose ends lie on the revolve axis")
    return b, len(planes)


# Volume accuracies (relative). The kernel's time grows steeply with it on curved bodies: 1e-6 was nearly all
# of a boolean's or a capped extrude's time (220 of 223 ms).
REPORT_ACC = 1e-4        # a volume shown to four digits
SIGN_ACC = 1e-3          # only whether there is an inside, and on which side


def _volume(b, accuracy=1e-6):
    try:
        return float(b.volume(accuracy))
    except Exception:
        return 0.0


def _vol(b):
    """The volume for the face jobs' checks and reports: 1e-4 relative is ~5x
    quicker than 1e-6 on curved bodies (a cone: 0.5 s instead of 2.4 s)."""
    return _volume(b, 1e-4)


def _mesh_volume(b):
    """The solid's volume from a coarse mesh of it, for its sign only: ~1 ms
    where the kernel's volume took 5-20 ms (Face CVs' live rebuilds). The
    kernel's own volume when the mesh fails."""
    np = _np()
    try:
        lo, hi = (np.array(v, float) for v in b.bounding_box())
        size = float(np.linalg.norm(hi - lo)) or 1.0
        a, fails = mesh_arrays(sm, b, chord_height_tolerance=0.02 * size, curve_angle_tolerance_deg=45.0,
                               surface_angle_tolerance_deg=45.0, max_edge_length=0.0,
                               allow_partial=True, return_failures=True)
        P, f = np.asarray(a["points"], float), np.asarray(a["faces"])
        if not fails and len(f) and len(f) % 4 == 0 and np.all(f[0::4] == 3):
            T = f.reshape(-1, 4)[:, 1:]
            return float(np.einsum("ij,ij->i", P[T[:, 0]], np.cross(P[T[:, 1]], P[T[:, 2]])).sum() / 6.0)
    except Exception:
        pass
    return _vol(b)


def _turned_wall(w):
    """A wall (one untrimmed face) with its normal turned over."""
    return ext.brep_from_surface(_reverse_v(w.faces()[0].surface()))


def job_cap_solid(job):
    """A closed solid from walls (Extrude's / Revolve's sides, world space):
    every open end is closed by a planar face -- loops in one plane make one
    face, so a profile inside another is its hole -- then stitched, oriented
    and healed. The walls set the orientation: when the solid comes out inside
    out (negative volume) it is built again from the walls turned over.
    Written in the local space of job['into']."""
    np = _np()
    walls = [world_brep(job, k) for k in job["order"]]
    lo = np.min([np.array(w.bounding_box()[0], float) for w in walls], axis=0)
    hi = np.max([np.array(w.bounding_box()[1], float) for w in walls], axis=0)
    tol = 1e-6 * (float(np.linalg.norm(hi - lo)) or 1.0)
    def build(ws):
        b, caps = _capped(ws, tol)
        v = _volume(b, SIGN_ACC)
        if abs(v) <= 0:               # no inside region yet: the healer makes one
            try:
                h = sm.heal_brep(b)
                if h is not None and h.face_count() and h.is_manifold_solid():
                    b, v = h, _volume(h, SIGN_ACC)
            except Exception:
                pass
        return b, caps, v
    b, caps, volume = build(walls)
    if volume < 0 and all(w.face_count() == 1 for w in walls):
        b, caps, volume = build([_turned_wall(w) for w in walls])
    if volume <= 0:
        raise RuntimeError("the solid came out inside out (the kernel could not orient it)")
    save(to_local(b, job.get("xforms", {}).get(job.get("into"))), job["out"]["result"])
    return {"faces": b.face_count(), "caps": caps, "volume": volume}


# ---------------------------------------------------------------------------
# Push / Pull: a flat face moved along its normal (material added or removed)
# ---------------------------------------------------------------------------

def _moved_curve(c, v):
    np = _np()
    d = ext.curve_cvs(c)
    P = np.array(d["points"], float) + np.asarray(v, float)
    return ext.curve_from_cvs(int(d["degree"]), [tuple(map(float, q)) for q in P],
                              [float(k) for k in d["knots"]], d.get("weights") or None)


def _face_at(b, p):
    return min(b.faces(), key=lambda f: f.closest_point(tuple(float(x) for x in p))[1])


def _loop_edges(face, tol):
    """The edges round a face's loops, each once (a seam used twice and
    zero-length pole edges left out)."""
    uses, order = {}, []
    for loop in face.boundary_loops():
        for e, _ in loop:
            if e not in uses:
                order.append(e)
            uses[e] = uses.get(e, 0) + 1
    return [e for e in order if uses[e] == 1 and e.length() > tol]


def _face_prism(face, n, dist, eps, tol):
    """(prism, walls) the face sweeps moving dist along n, reaching eps back
    into the body so the boolean never meets the face exactly (a cap lying on
    the face crashes it). Keep the walls alive with the prism."""
    start = -eps if dist > 0 else eps
    walls = [ext.brep_from_surface(sm.create_extrude_surface(_moved_curve(_edge_copy(e), start * n),
                                                             tuple(float(x) for x in (dist - start) * n)))
             for e in _loop_edges(face, tol)]
    return _capped(walls, tol)[0], walls


def _face_box(face, n, dist, margin, eps, tol, per_edge=32):
    """(box, walls, sides) for pushing a flat face in when its own prism fails:
    the face's outline box in its plane (sampled edges) grown by margin on
    every side, swept dist (< 0) along n from eps outside. Its walls stand off
    the face's neighbours, so none lies on a curved one (a prism wall along a
    fillet's arc lies on the fillet, and the boolean then keeps pieces of it).
    sides: [(normal, point)] of its four walls, to check the cut took nothing
    beside the face."""
    np = _np()
    n = np.asarray(n, float)
    u = np.cross(n, (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0))
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    o = np.array(face.interior_point(), float)
    q = []
    for e in _loop_edges(face, tol):
        t0, t1 = e.parameter_range()
        q += [np.array(e.point_at(t), float) - o for t in np.linspace(t0, t1, per_edge + 1)]
    q = np.array(q)
    a0, a1 = float((q @ u).min()) - margin, float((q @ u).max()) + margin
    b0, b1 = float((q @ v).min()) - margin, float((q @ v).max()) + margin
    start = eps if dist < 0 else -eps
    c = [tuple(map(float, o + a * u + b * v + start * n)) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
    walls = [ext.brep_from_surface(sm.create_extrude_surface(sm.create_line_segment(c[i], c[(i + 1) % 4]),
                                                             tuple(float(x) for x in (dist - start) * n)))
             for i in range(4)]
    sides = [(-v, o + b0 * v), (u, o + a1 * u), (v, o + b1 * v), (-u, o + a0 * u)]
    return _capped(walls, tol)[0], walls, sides


def _cut_beside(b, sides, tol):
    """Does b have a flat face lying on one of the box walls (the cut took
    material beside the face)?"""
    np = _np()
    for f in b.faces():
        try:
            if not f.surface().is_planar():
                continue
            p = np.array(f.interior_point(), float)
            m = _face_normal(f, p)
            if any(abs(abs(float(m @ s)) - 1.0) < 1e-6 and abs(float((p - c) @ s)) <= 10 * tol for s, c in sides):
                return True
        except Exception:
            pass
    return False


def _extruded_face(body, p, n, dist, tol):
    """(solid, kept) of body with the face at p replaced by the walls its loops
    sweep moving dist along n and the face moved there, stitched: Extrude Face,
    no boolean. Exact when the walls meet nothing else of the body."""
    np = _np()
    b = body.copy()
    F = _face_at(b, p)
    # a face the move leaves alone sets the orientation afterwards
    others = [f for f in b.faces() if f != F]
    ref = max((np.array(f.interior_point(), float) for f in others),
              key=lambda q: float(np.linalg.norm(q - np.asarray(p, float))))
    v = tuple(float(x) for x in dist * n)
    edges = _loop_edges(F, tol)
    walls = [ext.brep_from_surface(sm.create_extrude_surface(_edge_copy(e), v)) for e in edges]
    if F.surface().is_planar():
        cap = sm.create_planar_faces([_moved_curve(_edge_copy(e), v) for e in edges])
    else:                                # a curved face: its copy, moved
        cap = _translated(_face_sheet(body, p), v)
    ext.delete_faces(b, [F])
    for w in walls:
        ext.append_brep(b, w)
    ext.append_brep(b, cap)
    b = sm.stitch_advanced(b, tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    try:
        sm.unify_normals(b, _face_at(b, ref), 100)
    except Exception:
        pass
    return b, (walls, cap)


def _offset_slab(body, p, dist, eps):
    """(slab, kept) the face at p of body sweeps when it is offset dist along
    its outward normal (a curved face: the face, its offset and walls along
    the normals at its edges -- Thicken's shell), reaching eps back into the
    body so the boolean never meets the face exactly."""
    np = _np()
    b = body.copy()
    F = _face_at(b, p)
    ip = np.array(F.interior_point(), float)
    out_n = _face_normal(F, ip)
    _, uvs, _ = sm.surface_closest_point(F.surface(), tuple(map(float, ip)))
    sn = np.array(sm.evaluate_surface_normal(F.surface(), *_uvxy(uvs[0])), float)
    sgn = 1.0 if float(sn @ out_n) > 0 else -1.0      # the face alone offsets along its surface's normal
    ext.delete_faces(b, [f for f in b.faces() if f != F])
    start = -eps if dist > 0 else eps
    why = "the face cannot be offset that far (the distance may be bigger than its radius of curvature)"
    try:
        s0 = sm.offset_brep(b, sgn * start, extended_offset=True, self_intersection=True)
        slab = sm.shell_brep(s0, sgn * (dist - start), extended_offset=True, self_intersection=True,
                             create_solid=True)
    except Exception:
        raise RuntimeError(why)
    if slab is None or not slab.face_count() or not slab.is_manifold_solid():
        raise RuntimeError(why)
    return slab, (b, s0)


def _lean(body, F, n_samples=5):
    """How far (degrees) the face's neighbours are from square to it along
    their shared edges: the walls go along the face's normal, so a neighbour
    at an angle is left with a step about distance x sin(this)."""
    np = _np()
    worst = 0.0
    for e in F.edges():
        other = [g for g in e.faces() if g != F]
        if not other:
            continue
        t0, t1 = e.parameter_range()
        for t in np.linspace(t0, t1, n_samples + 2)[1:-1]:
            q = np.array(e.point_at(t), float)
            try:
                a, b = _face_normal(F, q), _face_normal(other[0], q)
            except Exception:
                continue
            worst = max(worst, float(np.degrees(np.arcsin(min(1.0, abs(float(a @ b)))))))
    return worst


# ---------------------------------------------------------------------------
# Replace Face: a face of a solid replaced by a surface, its sides extended /
# cut back to meet it
# ---------------------------------------------------------------------------

def _translated(b, v):
    return sm.translate(b.copy(), tuple(float(x) for x in v))


def _swept_solid(sheet, start, vec, tol):
    """(solid, kept): the open sheet moved by start, then swept along vec --
    the sheet there, its copy moved by vec, and walls from its open edges
    extruded along vec, stitched and turned outward."""
    np = _np()
    b0 = _translated(sheet, start)
    b1 = _translated(b0, vec)
    walls = [ext.brep_from_surface(sm.create_extrude_surface(_edge_copy(e), tuple(float(x) for x in vec)))
             for loop in _open_loops(b0, tol) for e in loop]
    b = b0.copy()
    ext.append_brep(b, b1)
    for w in walls:
        ext.append_brep(b, w)
    b = sm.stitch_advanced(b, tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    try:
        sm.unify_normals(b, b.faces()[0], 100)
    except Exception:
        pass
    if not b.is_manifold_solid():
        raise RuntimeError("the swept face does not close into a solid")
    if _volume(b, SIGN_ACC) < 0:
        b = sm.heal_brep(b) or b
    return b, (b0, b1, walls)


def job_extrude_face(job):
    """Extrude Face: the face of the body at face_pt (world) swept along dir,
    from start to distance (signed world lengths along dir): the face there,
    its copy moved and walls from its loops, stitched into a closed solid
    (world). A start a hair behind the face (Join / Cut) keeps the boolean
    from meeting the face exactly."""
    np = _np()
    body = world_brep(job, "target")
    lo, hi = (np.array(v, float) for v in body.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    tol = 1e-6 * size
    p = np.asarray(job["face_pt"], float)
    F = _face_at(body, p)
    if F.closest_point(tuple(float(x) for x in p))[1] > 1e-3 * size:
        raise RuntimeError("the face is no longer on the body")
    d = np.asarray(job["dir"], float)
    d /= np.linalg.norm(d) or 1.0
    a, b = float(job.get("start", 0.0)), float(job["distance"])
    if abs(b - a) <= 1e-9 * size:
        raise RuntimeError("the distance is 0")
    sheet = _face_sheet(body, p)
    why = ("the face swept along the direction does not close into a solid (the direction runs along the "
           "face somewhere, or the face wraps round, like a tube's side)")
    try:
        solid, _kept = _swept_solid(sheet, a * d, (b - a) * d, tol)
    except RuntimeError:
        raise RuntimeError(why)
    v = _volume(solid, 1e-4)
    area = float(sheet.area()) if hasattr(sheet, "area") else 0.0
    if v <= 1e-6 * max(area, size * size) * abs(b - a):
        raise RuntimeError(why)
    save(to_local(solid, job.get("xforms", {}).get(job.get("into"))), job["out"]["result"])
    return {"faces": solid.face_count(), "volume": v}


def _heights(b, n, o, m=9):
    """Signed heights along n (from the point o) of points spread over b's faces."""
    np = _np()
    hs = []
    for f in b.faces():
        for e in f.edges():
            t0, t1 = e.parameter_range()
            hs += [float((np.array(e.point_at(t), float) - o) @ n) for t in np.linspace(t0, t1, m)]
        hs.append(float((np.array(f.interior_point(), float) - o) @ n))
    return hs


# ---------------------------------------------------------------------------
# Exact face move: the neighbours' own surfaces extended / cut back to meet the
# face's new surface (no walls along the normal, no boolean)
# ---------------------------------------------------------------------------

def _curve_piece(c, t0, t1):
    """An exact copy of curve c between parameters t0 and t1 (knot insertion)."""
    np = _np()
    if t0 > t1:
        t0, t1 = t1, t0
    d = ext.curve_cvs(c)
    p, U = int(d["degree"]), [float(k) for k in d["knots"]]
    P = np.array(d["points"], float)
    w = np.array(d["weights"], float) if d.get("weights") else np.ones(len(P))
    Pw = [np.append(x * wi, wi) for x, wi in zip(P, w)]
    eps = 1e-12 * ((U[-1] - U[0]) or 1.0)
    for t, keep_left in ((t1, True), (t0, False)):
        if not U[0] + eps < t < U[-1] - eps:
            continue
        have = sum(1 for k in U if abs(k - t) <= eps)
        Pw, U = _insert_knot(Pw, U, p, t, max(0, p - have))
        first = min(i for i in range(len(U)) if abs(U[i] - t) <= eps)
        if keep_left:
            Pw, U = Pw[:first], U[:first] + [t] * (p + 1)
        else:
            Pw, U = Pw[first - 1:], [t] * (p + 1) + U[first + p:]
    pts = [tuple(map(float, x[:3] / x[3])) for x in Pw]
    wts = [float(x[3]) for x in Pw]
    return ext.curve_from_cvs(p, pts, U, wts if max(abs(x - 1.0) for x in wts) > 1e-12 else None)


def _reversed_curve(c):
    d = ext.curve_cvs(c)
    U = [float(k) for k in d["knots"]]
    a, b = U[0], U[-1]
    return ext.curve_from_cvs(int(d["degree"]), [tuple(map(float, q)) for q in reversed(d["points"])],
                              [a + b - k for k in reversed(U)],
                              list(reversed(d["weights"])) if d.get("weights") else None)


def _extended_curve(c, at_start, dist, fast=False):
    """c continued by dist past its start / end (fast: cvnet.extend_curve, ms,
    instead of natext's arc-length search; natext when that can't)."""
    import natext
    np = _np()
    d = ext.curve_cvs(c)
    P = np.array(d["points"], float)
    if int(d["degree"]) == 1 and len(P) == 2 and not d.get("weights"):     # a line: just longer
        t = (P[1] - P[0]) / (np.linalg.norm(P[1] - P[0]) or 1.0) * dist
        if at_start:
            P[0] = P[0] - t
        else:
            P[1] = P[1] + t
        return ext.curve_from_cvs(1, [tuple(map(float, q)) for q in P], [0.0, 0.0, 1.0, 1.0], None)
    if fast:
        import cvnet
        try:
            e = cvnet.extend_curve({"degree": d["degree"], "points": d["points"], "knots": d["knots"],
                                    "weights": d.get("weights")}, at_start, dist, 1e-9 * (dist or 1.0))
            K = e["knots"]
            e["knots"] = [(k - K[0]) / (K[-1] - K[0]) for k in K]
            return ext.curve_from_cvs(int(e["degree"]), [tuple(q) for q in e["points"]], e["knots"],
                                      e["weights"] or None)
        except Exception:
            pass
    e = natext.extend_curve({"degree": d["degree"], "points": d["points"], "knots": d["knots"],
                             "weights": d.get("weights")}, at_start, dist)
    return ext.curve_from_cvs(int(e["degree"]), [tuple(q) for q in e["points"]], e["knots"], e["weights"])


def _closed_dirs(srf, tol):
    """Is the surface closed round in u, in v (its two iso ends coincide)?"""
    np = _np()
    (u0, u1), (v0, v1) = srf.u_domain(), srf.v_domain()
    ts = np.linspace(0.0, 1.0, 7)
    cu = all(np.linalg.norm(np.array(srf.evaluate(u0, v0 + t * (v1 - v0)), float)
                            - np.array(srf.evaluate(u1, v0 + t * (v1 - v0)), float)) <= tol for t in ts)
    cv = all(np.linalg.norm(np.array(srf.evaluate(u0 + t * (u1 - u0), v0), float)
                            - np.array(srf.evaluate(u0 + t * (u1 - u0), v1), float)) <= tol for t in ts)
    return cu, cv


def _extended_surface(srf, dist, tol, fast=False):
    """The surface continued as the same polynomial by dist past each side it
    is open at (the old part stays exactly as it was). fast: an open curved
    surface by cvnet.extend (numpy, ms) instead of natext's arc-length search
    (~0.15 s a side in pure Python: Face CVs' live drags stalled on a
    sculpted neighbour); natext still for closed ones and for arcs that can't
    run that far."""
    import natext
    np = _np()
    d = ext.surface_cvs(srf)
    if srf.is_planar():
        # a plane: a parallelogram patch on it, over its CVs grown by dist (the
        # trims are 3D curves, so the parameters need not be kept)
        P = np.array(d["points"], float)
        c = P.mean(axis=0)
        (u0, u1), (v0, v1) = srf.u_domain(), srf.v_domain()
        su, sv = (np.array(srf.evaluate(u1, v0), float) - np.array(srf.evaluate(u0, v0), float),
                  np.array(srf.evaluate(u0, v1), float) - np.array(srf.evaluate(u0, v0), float))
        nrm = np.cross(su, sv)
        if np.linalg.norm(nrm) > 1e-12:
            nrm /= np.linalg.norm(nrm)
            a = su / np.linalg.norm(su)
            b = np.cross(nrm, a)
            x, y = (P - c) @ a, (P - c) @ b
            x0, x1, y0, y1 = x.min() - dist, x.max() + dist, y.min() - dist, y.max() + dist
            Q = [c + x0 * a + y0 * b, c + x0 * a + y1 * b, c + x1 * a + y0 * b, c + x1 * a + y1 * b]
            return ext.surface_from_cvs(1, 1, [tuple(map(float, q)) for q in Q], [0.0, 0.0, 1.0, 1.0],
                                        [0.0, 0.0, 1.0, 1.0])
    cu, cv = _closed_dirs(srf, tol)
    if fast and not cu and not cv:
        import cvnet
        net = {k: d[k] for k in ("degree_u", "degree_v", "count_u", "count_v", "knots_u", "knots_v")}
        net["points"] = [list(map(float, q)) for q in d["points"]]
        net["weights"] = list(d.get("weights") or [])
        try:
            x = _normalised(cvnet.extend(net, dist, 1e-3 * tol))
            return ext.surface_from_cvs(x["degree_u"], x["degree_v"], [tuple(q) for q in x["points"]],
                                        x["knots_u"], x["knots_v"], x["weights"] or None)
        except Exception:
            pass                                  # (an arc's weight would reach 0: natext skips that side)
    for side in [s for s, closed in (("U0", cu), ("U1", cu), ("V0", cv), ("V1", cv)) if not closed]:
        du, dv, pts, Ku, Kv, w = natext.extend_grid(d, side, dist)
        if w and min(w) <= 1e-9:
            continue        # an arc run that far would need a weight <= 0 (a fillet round its axis): left as is
        nu, nv = len(Ku) - du - 1, len(Kv) - dv - 1
        d = {"degree_u": du, "degree_v": dv, "count_u": nu, "count_v": nv, "points": pts,
             "knots_u": Ku, "knots_v": Kv, "weights": w}
    return ext.surface_from_cvs(d["degree_u"], d["degree_v"], d["points"], d["knots_u"], d["knots_v"],
                                d.get("weights"))


def _chain(curves, tol):
    """The curves in head-to-tail order (each turned round where needed), or None."""
    np = _np()
    if not curves:
        return None
    ends = lambda c: (np.array(c.start_point(), float), np.array(c.end_point(), float))
    out = [curves[0]]
    left = list(curves[1:])
    while left:
        tail = ends(out[-1])[1]
        best = None                              # the nearest end (a curve shorter than tol fits both ways)
        for i, c in enumerate(left):
            a, b = ends(c)
            for d, rev in ((float(np.linalg.norm(a - tail)), False), (float(np.linalg.norm(b - tail)), True)):
                if d <= tol and (best is None or d < best[0]):
                    best = (d, i, rev)
        if best is None:
            return None
        c = left.pop(best[1])
        out.append(_reversed_curve(c) if best[2] else c)
    return out


def _new_vertex(side, v, G, reach, tol, tight=False):
    """(new point, side curve from its far end to it) of the vertex v of the
    moved face: the side edge -- extended exactly past v -- meeting the new
    surface G nearest v."""
    np = _np()
    c = _edge_copy(side)
    a, b = np.array(c.start_point(), float), np.array(c.end_point(), float)
    at_start = np.linalg.norm(a - v) < np.linalg.norm(b - v)
    far = b if at_start else a
    cx = _extended_curve(c, at_start, reach, fast=tight)
    _, points = sm.intersect_curve_surface(cx, G)
    if not points:
        raise RuntimeError("a side edge does not reach the new face")
    q = min((np.array(x, float) for x in points), key=lambda x: float(np.linalg.norm(x - v)))
    _, tq, _ = sm.curve_closest_point(cx, tuple(map(float, q)))
    if tight:                     # Newton along the side curve onto G (the kernel's point was ~2e-5 off)
        c0, c1 = cx.parameter_range()
        h, uv = 1e-7 * (c1 - c0), None
        for _ in range(8):
            pq = np.array(cx.evaluate(tq), float)
            f, n, uv = _foot_and_normal(G, pq, uv)
            g = float(n @ (pq - f))
            if abs(g) <= 1e-3 * tol:
                break
            dh = h if tq + h <= c1 else -h
            slope = float(n @ ((np.array(cx.evaluate(tq + dh), float) - pq) / dh))
            if abs(slope) <= 1e-12:
                break
            tq = min(max(tq - g / slope, c0), c1)
        q = np.array(cx.evaluate(tq), float)
    _, tf, _ = sm.curve_closest_point(cx, tuple(map(float, far)))
    _, tv, _ = sm.curve_closest_point(cx, tuple(map(float, v)))
    if (tq - tf) * (tv - tf) <= 0 or abs(tq - tf) <= 1e-9:
        raise RuntimeError("the move runs past a side edge's far end (the face would vanish)")
    return q, (cx, tf, tq)


def _new_edge(srf_ext, G, qa, qb, closed, tol):
    """The curve(s) where the neighbour's extended surface meets G, from qa to qb
    (a closed edge -- a full circle -- comes back to qa: two pieces)."""
    np = _np()
    best = None
    for c in sm.intersect_surfaces(srf_ext, G):
        pa, ta, da = sm.curve_closest_point(c, tuple(map(float, qa)))
        pb, tb, db = sm.curve_closest_point(c, tuple(map(float, qb)))
        if best is None or da + db < best[0]:
            best = (da + db, c, ta, tb)
    if best is None or best[0] > 1e3 * tol:
        raise RuntimeError("a neighbour does not meet the new face")
    _, c, ta, tb = best
    t0, t1 = c.parameter_range()
    if closed:
        return [p_ for p_ in (_curve_piece(c, t0, ta), _curve_piece(c, ta, t1)) if p_.length() > tol]
    return [_curve_piece(c, ta, tb)]


def _foot_and_normal(srf, q, uv=None):
    """(foot of q on srf, unit normal there, uv): a plane in closed form,
    else the kernel's closest point polished by Gauss-Newton on srf.evaluate
    (the kernel's own foot is only ~1e-4 exact in uv)."""
    np = _np()
    q = np.asarray(q, float)
    if uv is None:
        _, uvs, _ = sm.surface_closest_point(srf, tuple(map(float, q)))
        uv = _uvxy(uvs[0])
    u, v = uv
    (u0, u1), (v0, v1) = srf.u_domain(), srf.v_domain()
    h = 1e-7 * max(u1 - u0, v1 - v0)
    E = lambda a, b: np.array(srf.evaluate(a, b), float)
    for _ in range(4):
        S = E(u, v)
        du = h if u + h <= u1 else -h
        dv = h if v + h <= v1 else -h
        Su, Sv = (E(u + du, v) - S) / du, (E(u, v + dv) - S) / dv
        r = q - S
        a, b, c = Su @ Su, Su @ Sv, Sv @ Sv
        det = a * c - b * b
        if abs(det) <= 1e-30:
            break
        un = min(max(u + (c * (Su @ r) - b * (Sv @ r)) / det, u0), u1)
        vn = min(max(v + (a * (Sv @ r) - b * (Su @ r)) / det, v0), v1)
        still = abs(un - u) <= 1e-3 * h and abs(vn - v) <= 1e-3 * h
        u, v = un, vn
        if still:                                # (converged: a warm start takes one step)
            break
    S = E(u, v)
    n = np.array(sm.evaluate_surface_normal(srf, u, v), float)
    return S, n / (np.linalg.norm(n) or 1.0), (u, v)


def _refined_curve(c, S1, S2, tol, ends=None):
    """The intersection curve c of S1 and S2 made tight: points along it
    pulled onto both surfaces (Newton on the two tangent planes), the ends
    kept, and a curve interpolated through them -- denser until the points
    between lie on it within tol. The kernel's intersect_surfaces left a
    sculpted face's dipped edge 1.6e-3 off its surface. c unchanged when it
    already lies on both."""
    np = _np()
    t0, t1 = c.parameter_range()

    def on_both(p, uv1=None, uv2=None):
        p = np.asarray(p, float)
        for _ in range(6):
            f1, n1, uv1 = _foot_and_normal(S1, p, uv1)
            f2, n2, uv2 = _foot_and_normal(S2, p, uv2)
            if max(np.linalg.norm(f1 - p), np.linalg.norm(f2 - p)) <= 1e-3 * tol:
                break
            A = np.array([[n1 @ n1, n1 @ n2], [n1 @ n2, n2 @ n2]])
            rhs = np.array([n1 @ (f1 - p), n2 @ (f2 - p)])
            try:
                a, b = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                break
            p = p + a * n1 + b * n2
        return p, uv1, uv2

    qa, qb = np.array(c.evaluate(t0), float), np.array(c.evaluate(t1), float)
    if ends is not None:                       # the corners as they were made (on the side edges too)
        ea, eb = (np.asarray(x, float) for x in ends)
        if np.linalg.norm(ea - qa) + np.linalg.norm(eb - qb) > np.linalg.norm(ea - qb) + np.linalg.norm(eb - qa):
            ea, eb = eb, ea
        moved_ends = max(np.linalg.norm(ea - qa), np.linalg.norm(eb - qb)) > 1e-3 * tol
        qa, qb = ea, eb
    else:
        moved_ends = False
    probe = [np.array(c.evaluate(t0 + (t1 - t0) * s), float) for s in (0.2, 0.4, 0.6, 0.8)]
    off = max(max(np.linalg.norm(_foot_and_normal(S, p)[0] - p) for S in (S1, S2)) for p in probe)
    if off <= 1e-3 * tol and not moved_ends:
        return c
    # points kept by their place on a 1/384 grid of c's range: a doubled n
    # (and its check points, half way between) reuses them; each search
    # starts from its neighbour's feet
    done, M = {}, 384

    def at(key, near):
        if key not in done:
            uv1, uv2 = done[near][1:] if near in done else (None, None)
            done[key] = on_both(c.evaluate(t0 + (t1 - t0) * key / M), uv1, uv2)
        return done[key][0]

    n = 24
    while True:
        P, step = [qa], M // n
        for k in range(1, n):
            P.append(at(k * step, (k - 1) * step))
        P.append(qb)
        out = sm.create_curve_interp_points([tuple(map(float, p)) for p in P],
                                            parameterization=sm.CurveParameterization.CHORD_LENGTH)
        mids = [at(k * step + step // 2, k * step) for k in range(0, n, max(1, n // 8))]
        err = max(sm.curve_closest_point(out, tuple(map(float, m)))[2] for m in mids)
        if err <= tol or n >= 192:
            return out
        n *= 2


def _surface_piece(srf, along_v, t0, t1):
    """srf cut exactly (knot insertion) to v in [t0, t1] (along_v) or u in [t0, t1]."""
    np = _np()
    d = ext.surface_cvs(srf)
    nu, nv, du, dv = d["count_u"], d["count_v"], int(d["degree_u"]), int(d["degree_v"])
    P = np.array(d["points"], float).reshape(nu, nv, 3)
    w = np.array(d["weights"], float).reshape(nu, nv) if d.get("weights") else np.ones((nu, nv))
    G = np.concatenate([P * w[..., None], w[..., None]], axis=2)
    Ku, Kv = [float(k) for k in d["knots_u"]], [float(k) for k in d["knots_v"]]
    if not along_v:                                   # work along v: transpose
        G, Ku, Kv, du, dv = G.transpose(1, 0, 2), Kv, Ku, dv, du
    if t0 > t1:
        t0, t1 = t1, t0
    rows, K = [], None
    for i in range(G.shape[0]):
        Pw, U = [np.array(x) for x in G[i]], list(Kv)
        eps = 1e-12 * ((U[-1] - U[0]) or 1.0)
        for t, keep_left in ((t1, True), (t0, False)):
            if not U[0] + eps < t < U[-1] - eps:
                continue
            have = sum(1 for k in U if abs(k - t) <= eps)
            Pw, U = _insert_knot(Pw, U, dv, t, max(0, dv - have))
            first = min(j for j in range(len(U)) if abs(U[j] - t) <= eps)
            if keep_left:
                Pw, U = Pw[:first], U[:first] + [t] * (dv + 1)
            else:
                Pw, U = Pw[first - 1:], [t] * (dv + 1) + U[first + dv:]
        rows.append(Pw)
        K = U
    G = np.array(rows, float)
    if not along_v:
        G, Ku, K, du, dv = G.transpose(1, 0, 2), K, Ku, dv, du
    W = G[..., 3]
    pts = [tuple(map(float, G[i, j, :3] / W[i, j])) for i in range(G.shape[0]) for j in range(G.shape[1])]
    rational = np.abs(W - 1.0).max() > 1e-12
    return ext.surface_from_cvs(du, dv, pts, Ku, K, [float(x) for x in W.reshape(-1)] if rational else None)


def _boundary_iso(srf, along_v, at_end):
    """The exact boundary curve of srf at its v (along_v) or u start / end."""
    d = ext.surface_cvs(srf)
    nu, nv = d["count_u"], d["count_v"]
    P = d["points"]
    w = d.get("weights")
    if along_v:                      # v fixed: the curve runs in u
        j = nv - 1 if at_end else 0
        idx = [i * nv + j for i in range(nu)]
        deg, K = d["degree_u"], d["knots_u"]
    else:
        i = nu - 1 if at_end else 0
        idx = [i * nv + j for j in range(nv)]
        deg, K = d["degree_v"], d["knots_v"]
    return ext.curve_from_cvs(int(deg), [tuple(map(float, P[k])) for k in idx], [float(x) for x in K],
                              [float(w[k]) for k in idx] if w else None)


def _iso_cut(N, e, srf_ext, G, q_new, tol):
    """(new face, new edge curve) for a closed natural neighbour N whose edge e
    with the moved face is one of its isos, when G meets its extension along an
    iso too (a cap moved along a cone's / a revolve's axis): the extended
    surface cut exactly at that iso -- no trimming. None if it is not so."""
    np = _np()
    srf = N.surface()
    mid = np.array(e.point_at(sum(e.parameter_range()) / 2), float)
    _, uvs, _ = sm.surface_closest_point(srf_ext, tuple(map(float, mid)))
    u_e, v_e = _uvxy(uvs[0])
    ts = np.linspace(*e.parameter_range(), 9)
    uvp = []
    for t in ts:
        _, uv_, _ = sm.surface_closest_point(srf_ext, tuple(map(float, e.point_at(t))))
        uvp.append(_uvxy(uv_[0]))
    uvp = np.array(uvp)
    (u0, u1), (v0, v1) = srf_ext.u_domain(), srf_ext.v_domain()
    if np.ptp(uvp[:, 1]) <= 1e-7 * (v1 - v0):
        along_v = True                       # e is a v-iso
    elif np.ptp(uvp[:, 0]) <= 1e-7 * (u1 - u0):
        along_v = False
    else:
        return None
    _, uvq, _ = sm.surface_closest_point(srf_ext, tuple(map(float, q_new)))
    t_new = _uvxy(uvq[0])[1 if along_v else 0]
    # G must hold that whole iso
    for a in np.linspace(0.0, 1.0, 13):
        uv = (u0 + a * (u1 - u0), t_new) if along_v else (t_new, v0 + a * (v1 - v0))
        x = np.array(srf_ext.evaluate(*uv), float)
        if sm.surface_closest_point(G, tuple(map(float, x)))[2] > 10 * tol:
            return None
    # the far iso of the old face: its point farthest (in parameter) from e's
    far_pts = [np.array(f_.point_at(sum(f_.parameter_range()) / 2), float) for f_ in N.edges() if f_ != e]
    t_old = t_new
    for x in far_pts:
        _, uv_, _ = sm.surface_closest_point(srf_ext, tuple(map(float, x)))
        t = _uvxy(uv_[0])[1 if along_v else 0]
        if abs(t - (v_e if along_v else u_e)) > abs(t_old - (v_e if along_v else u_e)):
            t_old = t
    if abs(t_old - t_new) <= 1e-9:
        return None
    piece = _surface_piece(srf_ext, along_v, t_old, t_new)
    at_end = t_new > t_old
    return ext.brep_from_surface(piece), _boundary_iso(piece, along_v, at_end)


def _basis(U, p, t):
    """All B-spline basis functions of degree p on knots U at t (a vector)."""
    np = _np()
    n = len(U) - p - 1
    t = min(max(t, U[p]), U[n])
    N = np.zeros(len(U) - 1)
    k = n - 1 if t >= U[n] else max(i for i in range(p, n) if U[i] <= t)
    N[k] = 1.0
    for d in range(1, p + 1):
        M = np.zeros(len(U) - 1)
        for i in range(len(U) - d - 1):
            a = (t - U[i]) / (U[i + d] - U[i]) * N[i] if U[i + d] > U[i] else 0.0
            b = (U[i + d + 1] - t) / (U[i + d + 1] - U[i + 1]) * N[i + 1] if U[i + d + 1] > U[i + 1] else 0.0
            M[i] = a + b
        N = M
    return N[:n]


def _refit_like(srf, at, tol, k=4):
    """A B-spline surface with srf's degrees, knots and weights through the
    points at(u, v) (srf's parameters) -- least squares on a grid; exact when
    the target is representable so (a cone's or a cylinder's offset, with the
    arc weights). Raises if it misses by more than tol on a finer grid."""
    np = _np()
    d = ext.surface_cvs(srf)
    nu, nv, du, dv = d["count_u"], d["count_v"], int(d["degree_u"]), int(d["degree_v"])
    Ku, Kv = [float(x) for x in d["knots_u"]], [float(x) for x in d["knots_v"]]
    w = np.array(d["weights"], float).reshape(nu, nv) if d.get("weights") else np.ones((nu, nv))
    us = np.linspace(Ku[du], Ku[nu], k * nu + 1)
    vs = np.linspace(Kv[dv], Kv[nv], k * nv + 1)
    Bu = [_basis(Ku, du, u) for u in us]
    Bv = [_basis(Kv, dv, v) for v in vs]
    rows, rhs = [], []
    for i, u in enumerate(us):
        for j, v in enumerate(vs):
            a = np.outer(Bu[i], Bv[j]) * w
            W = a.sum()
            rows.append((a / W).reshape(-1))
            rhs.append(np.array(at(u, v), float))
    X = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    out = ext.surface_from_cvs(du, dv, [tuple(map(float, q)) for q in X], Ku, Kv,
                               [float(x) for x in w.reshape(-1)] if d.get("weights") else None)
    for u in np.linspace(Ku[du], Ku[nu], 2 * k * nu + 3)[1::2]:
        for v in np.linspace(Kv[dv], Kv[nv], 2 * k * nv + 3)[1::2]:
            if np.linalg.norm(np.array(out.evaluate(u, v), float) - np.array(at(u, v), float)) > tol:
                raise RuntimeError("the offset surface is not exact in the face's own form")
    return out


def _offset_like(srf, dist, tol):
    """srf offset by dist along its own normal, as a B-spline in srf's form."""
    off = sm.create_offset_surface(srf, dist)
    return _refit_like(srf, lambda u, v: sm.evaluate_surface_point(off, u, v), tol)


def _exact_move_closed(body, p, G, reach, tol):
    """(solid, kept): _exact_move for a face closed round (a cone's or a
    revolve's side, its seam an edge of its own) between flat-ish neighbours
    (caps): the new face is G cut exactly at the isos where each extended
    neighbour meets it, the neighbours re-trimmed to those isos."""
    np = _np()
    b = body.copy()
    F = _face_at(b, p)
    ext_d = 2.0 * reach + 10.0 * tol
    rims = [e for e in F.edges() if len([f for f in e.faces() if f != F]) == 1]
    seams = [e for e in F.edges() if not [f for f in e.faces() if f != F]]
    if not rims or not seams:
        raise RuntimeError("not a closed face between caps")
    cu, cv = _closed_dirs(G, tol)
    if cu == cv:
        raise RuntimeError("the new face is not closed round one way")
    G = _extended_surface(G, ext_d, tol)          # past where the neighbours meet it (open way only)
    along_v = cu                         # closed in u: its rims are v-isos
    (u0, u1), (v0, v1) = G.u_domain(), G.v_domain()
    # G's seam line, extended past both ends: where each extended neighbour meets it
    seam_c = _boundary_iso(G, not along_v, False)
    seam_x = _extended_curve(_extended_curve(seam_c, True, ext_d), False, ext_d)
    cuts, nbr = [], {}
    for e in rims:
        N = [f for f in e.faces() if f != F][0]
        if N in nbr:
            raise RuntimeError("a neighbour meets the face twice")
        S = _extended_surface(N.surface(), ext_d, tol)
        _, pts = sm.intersect_curve_surface(seam_x, S)
        if not pts:
            raise RuntimeError("a neighbour does not reach the new face")
        mid = np.array(e.point_at(sum(e.parameter_range()) / 2), float)
        q = min((np.array(x, float) for x in pts), key=lambda x: float(np.linalg.norm(x - mid)))
        _, uvq, _ = sm.surface_closest_point(G, tuple(map(float, q)))
        t = _uvxy(uvq[0])[1 if along_v else 0]
        for a in np.linspace(0.0, 1.0, 13):            # G meets it along that whole iso
            uv = (u0 + a * (u1 - u0), t) if along_v else (t, v0 + a * (v1 - v0))
            x = np.array(G.evaluate(*uv), float)
            if sm.surface_closest_point(S, tuple(map(float, x)))[2] > 10 * tol:
                raise RuntimeError("a neighbour does not meet the new face along one of its circles")
        cuts.append(t)
        nbr[N] = (e, S, t)
    if len(cuts) != 2:
        raise RuntimeError("the face is not between two neighbours")
    piece = _surface_piece(G, along_v, min(cuts), max(cuts))
    new_face = ext.brep_from_surface(piece)
    built = [new_face]
    for N, (e, S, t) in nbr.items():
        rim = _boundary_iso(piece, along_v, t == max(cuts))
        loops = []
        for loop in N.boundary_loops():
            cs = []
            for x, _ in loop:
                if x == e:
                    cs.append(ext.curve_from_cvs(*_cv_tuple(ext.curve_cvs(rim))))
                elif x.length() > tol:
                    cs.append(_edge_copy(x))
            ch = _chain(cs, 1e3 * tol)
            if ch is None:
                raise RuntimeError("a neighbour's new outline does not close")
            loops.append(ch)
        if N.surface().is_planar():
            built.append(sm.create_planar_faces([c for l in loops for c in l]))
        else:
            built.append(ext.trim_surface_with_3d_curves_tol(S, [len(l) for l in loops],
                                                            [c for l in loops for c in l], 10 * tol, 1e2 * tol))
    gone = [F] + list(nbr)
    keep_pts = [np.array(f.interior_point(), float) for f in b.faces() if f not in gone]
    ext.delete_faces(b, gone)
    for nb in built:
        ext.append_brep(b, nb)
    b = sm.stitch_advanced(b, 10 * tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    try:
        sm.unify_normals(b, _face_at(b, keep_pts[0]) if keep_pts else b.faces()[1], 100)
    except Exception:
        pass
    if not b.is_manifold_solid():
        raise RuntimeError("the moved face and its neighbours do not close into a solid")
    if _vol(b) <= 0:
        raise RuntimeError("the moved face turned the body inside out")
    return b, (built, piece)


def _cut_to_curves(G, curves, margin=0.05):
    """G cut exactly (knot insertion) to the uv box of the curves on it, grown
    by margin of its size each way: a sculpted face's surface was continued
    far past the face for its walls to meet it, and out there the
    continuation of a domed net runs wild (CVs 20 x the part's size away) --
    the kernel's own surface extension (Remove Fillets, re-opened fillets)
    then fails on it, and the CV overlay shows them."""
    np = _np()
    (u0, u1), (v0, v1) = G.u_domain(), G.v_domain()
    U, V = [], []
    for c in curves:
        t0, t1 = c.parameter_range()
        for t in np.linspace(t0, t1, 9):
            _, uvs, _ = sm.surface_closest_point(G, tuple(map(float, c.evaluate(float(t)))))
            u, v = _uvxy(uvs[0])
            U.append(u)
            V.append(v)
    if not U:
        return G
    a, b, c_, d = min(U), max(U), min(V), max(V)
    mu, mv = margin * (b - a) + 1e-9 * (u1 - u0), margin * (d - c_) + 1e-9 * (v1 - v0)
    a, b, c_, d = max(u0, a - mu), min(u1, b + mu), max(v0, c_ - mv), min(v1, d + mv)
    try:
        if a > u0 + 1e-9 * (u1 - u0) or b < u1 - 1e-9 * (u1 - u0):
            G = _surface_piece(G, False, a, b)
        if c_ > v0 + 1e-9 * (v1 - v0) or d < v1 - 1e-9 * (v1 - v0):
            G = _surface_piece(G, True, c_, d)
    except Exception:
        pass
    return G


def _exact_move(body, p, G, reach, tol, tight=False, where=None):
    """(solid, kept): body with the face at p replaced by the untrimmed surface
    G, each neighbour's own surface extended or cut back to meet it and each
    vertex slid along its side edge -- no walls along the normal, so a leaning
    neighbour stays on its plane / surface. Needs three faces at every vertex
    of the face and neighbours that reach G; raises otherwise (the caller
    falls back). where: a list to fill with (a point inside an old face, a
    point inside its new face) for the face and each neighbour."""
    np = _np()
    b = body.copy()
    F = _face_at(b, p)
    Fedges = set(F.edges())
    ext_d = 2.0 * reach + 10.0 * tol
    new_v = {}                                   # vertex -> (point, (curve, t_far, t_new), side edge)
    for e in Fedges:
        for v in e.vertices():
            if v in new_v:
                continue
            sides = [x for x in v.edges() if x not in Fedges]
            if len(sides) != 1:
                raise RuntimeError("a vertex of the face has more than three faces")
            q = np.array(v.point(), float)
            new_v[v] = _new_vertex(sides[0], q, G, ext_d, tol, tight) + (sides[0],)
    side_of = {sd: (v, q, piece) for v, (q, piece, sd) in new_v.items()}
    nbrs = {}
    for e in Fedges:
        others = [f for f in e.faces() if f != F]
        if len(others) != 1:
            raise RuntimeError("an edge of the face is not shared with one neighbour")
        nbrs.setdefault(others[0], []).append(e)
    ext_srf = {N: _extended_surface(N.surface(), ext_d, tol, fast=tight) for N in nbrs}
    new_c = {}                                   # face edge -> its new curve(s) (fresh copies made from these)
    iso_faces = {}                               # closed neighbour -> its new natural face
    for N, es in nbrs.items():
        if not any(_closed_dirs(N.surface(), tol)):
            continue
        if len(es) != 1:
            raise RuntimeError("a closed neighbour meets the face along several edges")
        e = es[0]
        cut = _iso_cut(N, e, ext_srf[N], G, new_v[e.start_vertex()][0], tol)
        if cut is None:
            raise RuntimeError("a closed neighbour (a cone, a revolve) does not meet the new face along "
                               "one of its circles")
        iso_faces[N], c = cut
        new_c[e] = [c]
    for e in Fedges:
        if e in new_c:
            continue
        N = [f for f in e.faces() if f != F][0]
        va, vb = e.start_vertex(), e.end_vertex()
        closed = va == vb
        new_c[e] = _new_edge(ext_srf[N], G, new_v[va][0], new_v[vb][0], closed, tol)
        if tight:                                # (Face CVs: the edges on the sculpted face to ~tol)
            ends = None if closed else (new_v[va][0], new_v[vb][0])
            new_c[e] = [_refined_curve(c, ext_srf[N], G, tol, ends) for c in new_c[e]]
    copy_c = lambda c: ext.curve_from_cvs(*_cv_tuple(ext.curve_cvs(c)))

    def side_piece(sd):
        cx, tf, tq = side_of[sd][2]
        return _curve_piece(cx, tf, tq)

    built, kept = [], []
    # the neighbours, re-trimmed on their extended surfaces
    for N in nbrs:
        if N in iso_faces:
            built.append(iso_faces[N])
            continue
        loops = []
        for loop in N.boundary_loops():
            cs = []
            for x, _ in loop:
                if x in new_c:
                    cs += [copy_c(c) for c in new_c[x]]
                elif x in side_of:
                    cs.append(side_piece(x))
                elif x.length() > tol:
                    cs.append(_edge_copy(x))
            ch = _chain(cs, 1e3 * tol)
            if ch is None:
                raise RuntimeError("a neighbour's new outline does not close")
            loops.append(ch)
        # the extension made above (a fresh copy: a trim adopts its surface)
        srf = ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(ext_srf[N])))
        built.append(ext.trim_surface_with_3d_curves_tol(srf, [len(l) for l in loops],
                                                        [c for l in loops for c in l], 10 * tol, 1e2 * tol))
    # the new face: G trimmed to the new outline(s)
    loops = []
    for loop in F.boundary_loops():
        ch = _chain([copy_c(c) for x, _ in loop for c in new_c[x]], 1e3 * tol)
        if ch is None:
            raise RuntimeError("the new face's outline does not close")
        loops.append(ch)
    if G.is_planar():
        built.append(sm.create_planar_faces([c for l in loops for c in l]))
    else:
        Gc = ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(G)))
        if tight:                                # (Face CVs: not the far continuation it was cut from)
            Gc = _cut_to_curves(Gc, [c for l in loops for c in l])
        built.append(ext.trim_surface_with_3d_curves_tol(Gc, [len(l) for l in loops],
                                                        [c for l in loops for c in l], 10 * tol, 1e2 * tol))
    if where is not None:                        # (built: the neighbours in nbrs order, then the face)
        for N, nb in zip(list(nbrs) + [F], built):
            where.append((np.array(N.interior_point(), float), np.array(nb.faces()[0].interior_point(), float)))
    # the body without the face and its neighbours, the new faces in, stitched
    gone = [F] + list(nbrs)
    keep_pts = [np.array(f.interior_point(), float) for f in b.faces() if f not in gone]
    if not keep_pts:
        raise RuntimeError("nothing of the body stays as it was")
    ext.delete_faces(b, gone)
    for nb in built:
        ext.append_brep(b, nb)
    b = sm.stitch_advanced(b, 10 * tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    try:
        sm.unify_normals(b, _face_at(b, keep_pts[0]), 100)
    except Exception:
        pass
    if not b.is_manifold_solid():
        raise RuntimeError("the moved face and its neighbours do not close into a solid")
    if (_mesh_volume(b) if tight else _vol(b)) <= 0:
        raise RuntimeError("the moved face turned the body inside out")
    return b, (built, ext_srf)


def _cv_tuple(d):
    return (int(d["degree"]), [tuple(map(float, q)) for q in d["points"]], [float(k) for k in d["knots"]],
            d.get("weights") or None)


def _srf_tuple(d):
    return (int(d["degree_u"]), int(d["degree_v"]), [tuple(map(float, q)) for q in d["points"]],
            [float(k) for k in d["knots_u"]], [float(k) for k in d["knots_v"]], d.get("weights") or None)


def _moved_surface(srf, v):
    d = ext.surface_cvs(srf)
    a = _srf_tuple(d)
    return ext.surface_from_cvs(a[0], a[1], [tuple(float(x + y) for x, y in zip(q, v)) for q in a[2]],
                                a[3], a[4], a[5])


def _face_sheet(body, p):
    """The face of body at p alone, as an open sheet."""
    b = body.copy()
    F = _face_at(b, p)
    ext.delete_faces(b, [f for f in b.faces() if f != F])
    return b


def _pick_stat(ds, size, rec):
    """Note how a stored pick matched (rec: job["_pick_far"]): [nearest, next nearest]
    distance over the body's size -- far, or hardly nearer than another, means the
    pick may have jumped to another face / edge (repick.py shows it on the step)."""
    if rec is None or not ds:
        return
    ds = sorted(float(d) for d in ds)
    rec.append([ds[0] / size, (ds[1] if len(ds) > 1 else float("inf")) / size])


def _find_face(body, p, want_n, was_flat, size, rec=None):
    """(face, point inside it) a job means by the point p: when it was flat and
    its normal is known, the nearest flat face facing the same way (a rebuild
    may have moved it); else the face at p, which must be there."""
    np = _np()
    q = tuple(float(x) for x in p)
    faces = body.faces()
    dist = [f.closest_point(q)[1] for f in faces]
    F = faces[int(np.argmin(dist))]
    if want_n is not None and was_flat:
        same = []
        for k, f in enumerate(faces):
            try:
                if f.surface().is_planar() and float(
                        _face_normal(f, np.array(f.interior_point(), float)) @ np.asarray(want_n, float)) > 0.9999:
                    same.append(k)
            except Exception:
                pass
        if same:
            k = min(same, key=lambda k: dist[k])
            _pick_stat([dist[j] for j in same], size, rec)
            F = faces[k]
            return F, np.array(F.interior_point(), float)
    elif min(dist) > 1e-3 * size:
        raise RuntimeError("a picked face is no longer on the body")
    _pick_stat(dist, size, rec)
    return F, np.asarray(p, float)


def _covers(sheet, face, n, reach, tol, per_edge=6):
    """Does every line along n through the face's edge points meet the sheet?"""
    np = _np()
    for e in face.edges():
        t0, t1 = e.parameter_range()
        for t in np.linspace(t0, t1, per_edge + 2)[1:-1]:
            q = np.array(e.point_at(t), float)
            ln = sm.create_line_segment(tuple(map(float, q - reach * n)), tuple(map(float, q + reach * n)))
            hit = False
            for f in sheet.faces():
                try:
                    curves, points = sm.intersect_curve_face(ln, f)
                    if points or curves:
                        hit = True
                        break
                except Exception:
                    pass
            if not hit:
                return False
    return True


def _over_face(sheet, face, n, reach, k=6):
    """Points of the sheet over the inside of the face, along n: from the
    face's inner point toward its edge points (each pulled back onto it)."""
    np = _np()
    o = np.array(face.interior_point(), float)
    out = []
    for e in face.edges():
        t0, t1 = e.parameter_range()
        for t in np.linspace(t0, t1, k + 2)[1:-1]:
            q = 0.5 * (o + np.array(e.point_at(t), float))
            q = np.array(face.closest_point(tuple(map(float, q)))[0], float)
            ln = sm.create_line_segment(tuple(map(float, q - reach * n)), tuple(map(float, q + reach * n)))
            for f in sheet.faces():
                try:
                    _, points = sm.intersect_curve_face(ln, f)
                except Exception:
                    continue
                if points:
                    out.append(np.array(points[0], float))
                    break
    return out


def _surface_sign(F):
    """+1 when the face's surface normal is its outward normal, else -1."""
    np = _np()
    ip = np.array(F.interior_point(), float)
    _, uvs, _ = sm.surface_closest_point(F.surface(), tuple(map(float, ip)))
    sn = np.array(sm.evaluate_surface_normal(F.surface(), *_uvxy(uvs[0])), float)
    return 1.0 if float(sn @ _face_normal(F, ip)) > 0 else -1.0


def _try_exact(body, F, p, n, dist, G, reach, tol):
    """The face moved exactly (its neighbours extended / cut back on their own
    surfaces) to the new surface G -- or for Push / Pull (G None) its plane
    moved by dist / its surface offset by dist. None when it can't be done
    (the caller keeps the walls along the normal)."""
    closed = any(not [f for f in e.faces() if f != F] for e in F.edges())     # a seam: closed round
    try:
        if G is None:
            if F.surface().is_planar():
                G = _moved_surface(F.surface(), dist * n)
            else:
                G = _offset_like(F.surface(), _surface_sign(F) * dist, tol)
        if closed:
            out, kept = _exact_move_closed(body, p, G, reach, tol)
        else:
            out, kept = _exact_move(body, p, _extended_surface(G, 2.0 * reach + 10.0 * tol, tol), reach, tol)
    except Exception:
        return None
    if not out.is_manifold_solid():
        return None
    if dist:                                          # a pull must add, a push remove (when it tells)
        V0, V1 = _volume(body, 1e-3), _volume(out, 1e-3)
        if abs(V1 - V0) > 2e-3 * max(abs(V0), 1e-12) and (V1 - V0) * dist <= 0:
            return None
    return out, kept


def _replace_one(body, F, p, sheet, size, tol, eps, exact=True):
    """(body, how, lean, kept): the one face F of body (at p) replaced by the
    open sheet, as job_replace_face does it. exact: leaning neighbours are
    first tried on their own surfaces (_try_exact)."""
    np = _np()
    keep = []
    o = np.array(F.interior_point(), float)
    n = _face_normal(F, o)
    flat = bool(F.surface().is_planar())
    if not flat:
        # swept along one direction: the face must not turn away from it
        for e in F.edges():
            t0, t1 = e.parameter_range()
            for t in np.linspace(t0, t1, 5):
                if float(_face_normal(F, np.array(e.point_at(t), float)) @ n) < 0.2:
                    raise RuntimeError("the face turns too far to be replaced along one direction "
                                       "(pick a flatter face)")
    hs = _heights(sheet, n, o)
    try:
        face_lean = _lean(body, F)
    except Exception:
        face_lean = 0.0
    if exact and face_lean > 0.5 and sheet.face_count() == 1:      # leaning neighbours: on their own surfaces
        ex = _try_exact(body, F, p, n, 0.0, sheet.faces()[0].surface(),
                        max(abs(h) for h in hs) + 0.05 * size, tol)
        if ex is not None:
            return ex[0], "exact", face_lean, [ex[1]]
    reach = max(abs(h) for h in hs) + size
    if not _covers(sheet, F, n, reach, tol):
        raise RuntimeError("the surface does not cover the whole face (seen along its normal): "
                           "extend it past the face's edges")
    hi, lo = max(hs), min(hs)
    V0 = _vol(body)
    U, how = body, "cut"
    if hi > tol:                  # the face's column joined, up to past the surface
        H = hi + 0.1 * size
        out = None
        try:
            tool, kept = (_face_prism(F, n, H, eps, tol) if flat else
                          _swept_solid(_face_sheet(body, p), -eps * n, (H + eps) * n, tol))
            keep.append((tool, kept))
            out = sm.boolean(body.copy(), tool.copy(), operation=sm.BooleanOp.UNION)
        except Exception:
            out = None
        if out is None or not out.face_count() or not out.is_manifold_solid() or abs(_vol(out) - V0) <= tol:
            out, kept = _extruded_face(body, p, n, H, tol)
            keep.append(kept)
            how = "extrude"
        else:
            how = "boolean"
        if not out.is_manifold_solid():
            raise RuntimeError("the face's column could not be joined to the body")
        U = out
    top = max(hi, 0.0) + 0.2 * size
    depth = max(-lo, 0.0) + 0.2 * size
    col, k1 = _swept_solid(_face_sheet(body, p), -depth * n, (depth + top) * n, tol)
    far, k2 = _swept_solid(sheet, np.zeros(3), (top + depth + size) * n, tol)
    keep += [k1, k2, (col, far)]
    try:
        cut = sm.boolean(col.copy(), far.copy(), operation=sm.BooleanOp.INTERSECTION)
    except Exception as exc:
        raise RuntimeError(f"the part beyond the surface could not be found ({exc})")
    if cut is None or not cut.face_count():
        res = U                   # nothing beyond the surface: the column ends exactly there
    else:
        res = sm.boolean(U.copy(), cut.copy(), operation=sm.BooleanOp.DIFFERENCE)
        if res is None or not res.face_count():
            raise RuntimeError("nothing left: the surface cuts the whole body away")
        # the surface over the inside of the face must now be the body's boundary
        # (a boolean that silently did nothing leaves those points inside it)
        if not res.is_manifold_solid() or any(dist_to_brep(tuple(map(float, h)), res) > 1e-4 * size
                                              for h in _over_face(sheet, F, n, reach)):
            raise RuntimeError("the cut back to the surface failed (the boolean)")
    return res, how, face_lean, keep


def job_replace_face(job):
    """Replace Face (world space): each face of the solid job['target'] at
    job['face_pts'] is replaced by the open surface job['surface'], its sides
    extended or cut back along the face's normal to meet it -- the surface may
    lie above the face, below it or cross it. Material up to past the surface
    is joined first (the face's column: the boolean, or the face extruded and
    stitched when its side lies on a curved neighbour), then the part of the
    face's column beyond the surface is cut away: the column intersected with
    the surface swept away from the body. Accepted when the volumes add up.
    The surface must cover the whole face (seen along its normal). Written in
    the local space of job['into']."""
    np = _np()
    body = world_brep(job, "target")
    sheet = world_brep(job, "surface")
    if not bool(body.is_manifold_solid()):
        raise RuntimeError("Replace Face needs a closed solid (all edges shared by two faces)")
    if bool(sheet.is_manifold_solid()):
        raise RuntimeError("the replacing surface is a closed solid: use an open surface")
    lo_, hi_ = (np.array(v, float) for v in body.bounding_box())
    size = float(np.linalg.norm(hi_ - lo_)) or 1.0
    tol, eps = 1e-6 * size, 1e-5 * size
    pts = job["face_pts"]
    normals = job.get("face_normals") or [None] * len(pts)
    flats = job.get("face_flat") or [True] * len(pts)
    keep, hows, lean = [], [], 0.0
    for p, want_n, was_flat in zip(pts, normals, flats):
        F, p = _find_face(body, p, want_n, was_flat, size, job.setdefault("_pick_far", []))
        body, how, face_lean, kept = _replace_one(body, F, p, sheet, size, tol, eps)
        keep += kept
        hows.append(how)
        if how != "exact":
            lean = max(lean, face_lean)
    volume = _volume(body, 1e-3)               # for the report
    save(to_local(body, job.get("xforms", {}).get(job.get("into"))), job["out"]["result"])
    return {"faces": body.face_count(), "volume": volume, "how": hows, "lean": lean}


PUSH_EPS_TRIES = (1.0, 0.3, 3.0)      # Push / Pull: the prism's start eps, tried in turn


def _merge_new_edges(before, after, tol, face=None):
    """after (a pushed / pulled body) with the edges the push made between two
    faces on one surface taken out (mergefaces.py, exact): the boolean merges
    coplanar faces itself, but not always a wall lying on a curved face (an
    exact fillet's cylinder, its parameter the other way) -- it then stays
    in two pieces. Candidates: edges not in before, and edges on the moved
    face's old outline (face, of before) -- a split the user made elsewhere
    stays; after itself when nothing goes or the merge does not check out
    (a closed solid of the same volume)."""
    np = _np()
    try:
        import mergefaces
        old = [np.array(mid(e), float) for e in before.edges()]
        new = []
        for e in after.edges():
            m_ = np.array(mid(e), float)
            if not old or min(float(np.linalg.norm(m_ - o)) for o in old) > 100.0 * tol or \
                    (face is not None and float(face.closest_point(tuple(map(float, m_)))[1]) <= 100.0 * tol):
                new.append([float(x) for x in m_])
        if not new:
            return after
        r, rep = mergefaces.merge(sm, after.copy(), picked=new)
        if r is None or not r.is_manifold_solid() or not rep.get("removed"):
            return after
        if abs(_vol(r) - _vol(after)) > 1e-5 * max(abs(_vol(after)), 1e-30):
            return after
        return r
    except Exception:
        return after


def job_push_pull(job):
    """Push / Pull faces of a closed solid (world space): each face at
    job['face_pts'] moves job['distance'] along its outward normal -- out adds
    material, in removes it. A flat face: its prism is joined to / cut from
    the body (the boolean merges faces that end up in one plane); when the
    boolean leaves the body as it was (a prism whose side lies on a curved
    neighbour, a cylinder's top pulled), the face is extruded and stitched
    instead, accepted when its volume is the body's plus area x distance.
    A curved face is offset: the slab between it and its offset (walls along
    its normals) is joined / cut (a hole or boss changes radius). Either way
    the walls go along the face's normal; 'lean' reports how far the
    neighbours are from square to it (a step is left where they lean).
    job['face_flat'] (optional): which faces were flat when picked -- a flat
    one is found again on rebuild by its normal (job['face_normals']).
    Written in the local space of job['into']."""
    np = _np()
    body = world_brep(job, "target")
    if not bool(body.is_manifold_solid()):
        raise RuntimeError("Push / Pull needs a closed solid (all edges shared by two faces)")
    dist = float(job["distance"])
    lo, hi = (np.array(v, float) for v in body.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    tol, eps = 1e-6 * size, 1e-5 * size
    if abs(dist) <= tol:
        raise RuntimeError("the distance is 0")
    hows, keep, lean = [], [], 0.0
    pts = job["face_pts"]
    normals = job.get("face_normals") or [None] * len(pts)
    flats = job.get("face_flat") or [True] * len(pts)
    op = sm.BooleanOp.UNION if dist > 0 else sm.BooleanOp.DIFFERENCE
    for p, want_n, was_flat in zip(pts, normals, flats):
        F, p = _find_face(body, p, want_n, was_flat, size, job.setdefault("_pick_far", []))
        flat = bool(F.surface().is_planar())
        try:
            face_lean = _lean(body, F)
        except Exception:
            face_lean = 0.0
        n = _face_normal(F, np.array(F.interior_point(), float))
        res = None
        if face_lean > 0.5:           # leaning neighbours: extended on their own surfaces
            ex = _try_exact(body, F, p, n, dist, None, abs(dist) + 0.05 * size, tol)
            if ex is not None:
                keep.append(ex[1])
                body = ex[0]
                hows.append("exact")
                continue
        lean = max(lean, face_lean)
        area = float(sm.face_area(F, 1e-6))
        V = _vol(body)
        change = area * dist
        # the kernel boolean throws now and then on one exact set-up (a body
        # with exact rolling-ball fillets: SM_ERR_NULL_POINTER at the prism's
        # start eps, fine at a third or three times it): a flat face's prism
        # is tried again from there before the extrude fallback (only when
        # it threw: a boolean that leaves the body as it was -- a cylinder's
        # top -- goes on to the extrude as before)
        for k, mult in enumerate(PUSH_EPS_TRIES if flat else (1.0,)):
            threw = False
            try:
                if flat:
                    tool, kept = _face_prism(F, n, dist, eps * mult, tol)
                else:
                    tool, kept = _offset_slab(body, p, dist, eps)
                keep.append((tool, kept))
                out = sm.boolean(body.copy(), tool.copy(), operation=op)
                if out is not None and out.face_count():
                    if out.is_manifold_solid() and abs(_vol(out) - V) > 1e-3 * abs(change):
                        res = (out, "boolean" if flat else "offset")
                elif dist < 0:
                    raise RuntimeError("nothing left: the push removes the whole body")
            except RuntimeError as exc:
                if "nothing left" in str(exc) or not flat:
                    raise
                threw = True
            except Exception as exc:
                if not flat:
                    raise RuntimeError(f"the offset face could not be joined to the body ({exc})")
                threw = True
            if res is not None or not threw:
                break           # retried only when the kernel threw, not when it left the body as it was
        if res is None and flat and dist < 0:
            # pushed in: a box a hair wider than the face, its walls off the
            # neighbours; accepted when it took only the face's column
            try:
                tool, kept, sides = _face_box(F, n, dist, 1e-3 * size, eps, tol)
                keep.append((tool, kept))
                out = sm.boolean(body.copy(), tool.copy(), operation=op)
                if (out is not None and out.face_count() and out.is_manifold_solid()
                        and abs(_vol(out) - (V + change)) <= 1e-3 * abs(change) + 2e-4 * abs(V) + tol
                        and not _cut_beside(out, sides, tol)):
                    res = (out, "boolean")
            except Exception:
                pass
        if res is None and flat and dist > 0:
            # pulled out only: pushed in, the walls would run back along the
            # neighbours, which still reach the old face (an overlapping solid)
            try:
                out, kept = _extruded_face(body, p, n, dist, tol)
                keep.append(kept)
                if out.is_manifold_solid() and abs(_vol(out) - (V + change)) <= 1e-3 * abs(change) + 2e-4 * abs(V) + tol:
                    res = (out, "extrude")
            except Exception:
                pass
        if res is None:
            raise RuntimeError("the face could not be moved (the boolean failed" +
                               (" and the extruded face does not close into a solid)" if flat and dist > 0 else ")"))
        if res[1] == "boolean":
            # (only after the boolean: an extruded face is stitched as before,
            # its walls left on their own surfaces)
            res = (_merge_new_edges(body, res[0], tol, F), res[1])
        body, how = res
        hows.append(how)
    volume = _volume(body, 1e-3)               # for the report
    if volume <= 0:
        raise RuntimeError("nothing left: the push removes the whole body")
    save(to_local(body, job.get("xforms", {}).get(job.get("into"))), job["out"]["result"])
    return {"faces": body.face_count(), "volume": volume, "how": hows, "lean": lean}


def _rotation(z, ang):
    """3x3: ang radians about unit z, right-handed."""
    np = _np()
    z = np.asarray(z, float)
    K = np.array([[0.0, -z[2], z[1]], [z[2], 0.0, -z[0]], [-z[1], z[0], 0.0]])
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)


def _rotated_surface(srf, O, R):
    """A free copy of srf turned by R about the point O (its CVs moved: exact,
    rational surfaces too)."""
    np = _np()
    a = _srf_tuple(ext.surface_cvs(srf))
    pts = [tuple(map(float, O + R @ (np.asarray(q, float) - O))) for q in a[2]]
    return ext.surface_from_cvs(a[0], a[1], pts, a[3], a[4], a[5])


def _ruled_rows(srf):
    """(points (2, n, 3), ruling-first?) of a surface ruled straight between two
    CV rows along one direction (an Extrude wall: degree 1, two rows), or
    None."""
    np = _np()
    d = ext.surface_cvs(srf)
    nu, nv = int(d["count_u"]), int(d["count_v"])
    P = np.array(d["points"], float).reshape(nu, nv, 3)
    if int(d["degree_u"]) == 1 and nu == 2:
        return P, True
    if int(d["degree_v"]) == 1 and nv == 2:
        return np.transpose(P, (1, 0, 2)), False
    return None


def _ruled_cap_move(body, p, G, tol):
    """(solid, kept): the flat face at p (a cap) moved onto the plane G where
    every neighbour is a closed wall ruled straight along one direction (an
    extruded cylinder or tube, untrimmed): each wall's row on the cap's side
    slid along its rulings onto G (an affine map of its CVs: exact, rational
    ones too), the cap rebuilt on those rows. No booleans: the walls stay one
    face each. Raises when the face is not such a cap."""
    np = _np()
    if not G.is_planar():
        raise RuntimeError("the new face is not flat")
    b = body.copy()
    F = _face_at(b, p)
    (u0, u1), (v0, v1) = G.u_domain(), G.v_domain()
    g0 = np.array(G.evaluate(u0, v0), float)
    gn = np.cross(np.array(G.evaluate(u1, v0), float) - g0, np.array(G.evaluate(u0, v1), float) - g0)
    if np.linalg.norm(gn) <= 1e-300:
        raise RuntimeError("the new face's plane has no normal")
    gn /= np.linalg.norm(gn)
    walls = {}
    for e in F.edges():
        others = [f for f in e.faces() if f != F]
        if len(others) != 1:
            raise RuntimeError("an edge of the cap is not shared with one wall")
        walls.setdefault(others[0], []).append(e)
    built, rims = [], []
    for N, es in walls.items():
        srf = N.surface()
        if not any(_closed_dirs(srf, tol)):
            raise RuntimeError("a neighbour is not closed round")
        rr = _ruled_rows(srf)
        if rr is None:
            raise RuntimeError("a neighbour is not a straight extrusion")
        P, ruling_first = rr
        d = ext.surface_cvs(srf)
        D = P[1] - P[0]
        if np.linalg.norm(D - D.mean(axis=0), axis=1).max() > 1e-6 * (np.linalg.norm(D, axis=1).max() or 1.0):
            raise RuntimeError("a neighbour's rulings are not parallel")
        dirn = D.mean(axis=0)
        # which row is on the cap's side: the one the cap's edges lie on
        mids = [np.array(e.point_at(sum(e.parameter_range()) / 2), float) for e in es]

        def row_curve(R, k, d=d, ruling_first=ruling_first):
            return ext.curve_from_cvs(int(d["degree_v" if ruling_first else "degree_u"]),
                                      [tuple(map(float, q)) for q in R],
                                      [float(x) for x in d["knots_v" if ruling_first else "knots_u"]],
                                      _row_weights(d, k, ruling_first))
        rows = [row_curve(P[k], k) for k in (0, 1)]
        dist = [max(sm.curve_closest_point(rows[k], tuple(map(float, m)))[2] for m in mids) for k in (0, 1)]
        k = int(np.argmin(dist))
        if dist[k] > 1e3 * tol:
            raise RuntimeError("the cap does not sit on a wall's end row")
        # the wall must be natural: its own boundary is its two end rows (and the seam)
        for e in N.edges():
            if e in es or not e.faces() or len(set(e.faces())) == 1:
                continue
            m = np.array(e.point_at(sum(e.parameter_range()) / 2), float)
            if sm.curve_closest_point(rows[1 - k], tuple(map(float, m)))[2] > 1e3 * tol:
                raise RuntimeError("a wall is trimmed")
        den = float(dirn @ gn)
        if abs(den) <= 1e-6 * np.linalg.norm(dirn):
            raise RuntimeError("the new face runs along a wall")
        Q = P.copy()
        Q[k] = P[k] + np.outer(((g0 - P[k]) @ gn) / den, dirn)
        # the wall keeps its direction: the cap's row stays on its side of the far row
        s = (Q[k] - Q[1 - k]) @ dirn * (1.0 if k == 1 else -1.0)
        if s.min() <= 1e3 * tol:
            raise RuntimeError("the face would run through the far end of a wall")
        pts = Q if ruling_first else np.transpose(Q, (1, 0, 2))
        flat = [tuple(map(float, q)) for q in pts.reshape(-1, 3)]
        built.append(ext.brep_from_surface(ext.surface_from_cvs(
            int(d["degree_u"]), int(d["degree_v"]), flat, [float(x) for x in d["knots_u"]],
            [float(x) for x in d["knots_v"]], d.get("weights") or None)))
        rims.append(row_curve(Q[k], k))
    built.append(sm.create_planar_faces(rims))
    gone = [F] + list(walls)
    keep_pts = [np.array(f.interior_point(), float) for f in b.faces() if f not in gone]
    if not keep_pts:
        raise RuntimeError("nothing of the body stays as it was")
    ext.delete_faces(b, gone)
    for nb in built:
        ext.append_brep(b, nb)
    b = sm.stitch_advanced(b, 10 * tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    try:
        sm.unify_normals(b, _face_at(b, keep_pts[0]), 100)
    except Exception:
        pass
    if not b.is_manifold_solid():
        raise RuntimeError("the moved cap and its walls do not close into a solid")
    if _vol(b) <= 0:
        raise RuntimeError("the moved cap turned the body inside out")
    return b, built


def _row_weights(d, k, ruling_first):
    """The weights of CV row k (along the rulings' cross direction), or None."""
    np = _np()
    if not d.get("weights"):
        return None
    W = np.array(d["weights"], float).reshape(int(d["count_u"]), int(d["count_v"]))
    w = W[k] if ruling_first else W[:, k]
    return [float(x) for x in w] if np.abs(w - 1.0).max() > 1e-12 else None


def _own_hinge(F, O, z, size):
    """A point of the face's straight edge along z nearest the line through O
    (a rebuild moved the face: its hinge edge moved with it); O when it has none."""
    np = _np()
    best = None
    for e in F.edges():
        a, b = np.array(e.start_vertex().point(), float), np.array(e.end_vertex().point(), float)
        L = float(np.linalg.norm(b - a))
        if L <= 1e-9 * size:
            continue
        d = (b - a) / L
        if abs(float(d @ z)) < 1.0 - 1e-9:
            continue
        m = np.array(e.point_at(sum(e.parameter_range()) / 2), float)
        r = m - a
        if np.linalg.norm(r - (r @ d) * d) > 1e-6 * size:          # not straight
            continue
        w = O - a
        dist = float(np.linalg.norm(w - (w @ d) * d))
        if best is None or dist < best[0]:
            best = (dist, a + (w @ d) * d)
    return O if best is None else best[1]


def job_rotate_face(job):
    """Rotate Face (world space): each face of the solid job['target'] at
    job['face_pts'] turned by job['angle'] degrees (right-handed) about the
    axis through job['axis_point'] along job['axis_dir'] -- usually one of
    its own edges, a hinge. The face keeps its shape (its surface turned);
    each neighbour keeps its own surface, extended or cut back to meet it,
    and each corner slides along its side edge, as Push / Pull's exact move.
    A corner with more than three faces, a side edge that never meets the
    turned face or a neighbour that runs out (the face would vanish) is
    refused. job['hinge_on_face'] (optional, per face): the hinge was that
    face's own edge -- on a rebuild it is the face's straight edge along the
    axis nearest the stored one (the face may have moved). Written in the
    local space of job['into']."""
    np = _np()
    body = world_brep(job, "target")
    if not bool(body.is_manifold_solid()):
        raise RuntimeError("Rotate Face needs a closed solid (all edges shared by two faces)")
    ang = float(np.radians(float(job["angle"])))
    if abs(ang) <= 1e-9:
        raise RuntimeError("the angle is 0")
    O = np.asarray(job["axis_point"], float)
    z = np.asarray(job["axis_dir"], float)
    if np.linalg.norm(z) <= 1e-12:
        raise RuntimeError("the axis has no direction")
    z = z / np.linalg.norm(z)
    R = _rotation(z, ang)
    lo, hi = (np.array(v, float) for v in body.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    tol = 1e-6 * size
    pts = job["face_pts"]
    normals = job.get("face_normals") or [None] * len(pts)
    flats = job.get("face_flat") or [True] * len(pts)
    eps = 1e-5 * size
    on_face = job.get("hinge_on_face") or [False] * len(pts)
    keep, hows, lean, V0 = [], [], 0.0, _vol(body)
    for p, want_n, was_flat, own in zip(pts, normals, flats, on_face):
        F, p = _find_face(body, p, want_n, was_flat, size, job.setdefault("_pick_far", []))
        Of = _own_hinge(F, O, z, size) if own else O     # hinged on its own edge: that edge, where it is now
        G = _rotated_surface(F.surface(), Of, R)
        moved = max((float(np.linalg.norm((R - np.eye(3)) @ (np.array(v.point(), float) - Of)))
                     for e in F.edges() for v in e.vertices()), default=0.0)
        closed = any(not [f for f in e.faces() if f != F] for e in F.edges())     # a seam: closed round
        out, why = None, ""
        for r in (moved + 0.25 * size, moved + size):     # a slanting side edge slides further than a corner turns
            try:
                if closed:
                    out, kept = _exact_move_closed(body, p, G, r, tol)
                else:
                    out, kept = _exact_move(body, p, _extended_surface(G, 2.0 * r + 10.0 * tol, tol), r, tol)
                if out.is_manifold_solid():
                    break
                out = None
            except Exception as exc:
                out, why = None, str(exc)
        if out is None and closed is False and G.is_planar():
            try:                          # a cap on extruded walls (a cylinder's or a tube's end)
                out, kept = _ruled_cap_move(body, p, G, tol)
            except Exception as exc:
                why = why or str(exc)
                out = None
        if out is not None:
            keep.append(kept)
            body = out
            hows.append("exact")
            continue
        # a neighbour that can't be extended to meet it (a cylinder round a
        # tilted cap): the face replaced by its turned surface, the walls along
        # its normal (Replace Face)
        try:
            sheet = ext.brep_from_surface(_extended_surface(G, size, tol))
            body, how, face_lean, kept = _replace_one(body, F, p, sheet, size, tol, eps, exact=False)
        except Exception as exc:
            if "SM_ERR" in why or "vanish" in why or "reach" in why or "far end" in why:
                raise RuntimeError("the face can't turn that far: a side edge would no longer meet it "
                                   "(a neighbour would vanish)")
            raise RuntimeError(f"the face could not be turned ({why or exc})")
        keep.append(kept)
        hows.append(how)
        lean = max(lean, face_lean)
    volume = _volume(body, 1e-3)
    if volume <= 0:
        raise RuntimeError("the turned face turned the body inside out")
    save(to_local(body, job.get("xforms", {}).get(job.get("into"))), job["out"]["result"])
    return {"faces": body.face_count(), "volume": volume, "change": volume - V0, "how": hows, "lean": lean}


# --------------------------------------------------------------------------
# Face CVs: one face of a solid sculpted by its control points; the walls
# round it keep their own surfaces and are re-trimmed to the new shape
# --------------------------------------------------------------------------

FACE_CVS_SMOOTH_DEG = 5.0       # faces meeting flatter than this along an edge: a fillet / smooth join


def _face_cvs_refusal(F, tol):
    """Why the face can't be sculpted (phase 1: sharp edges, three faces at
    each corner, no seam), or None."""
    np = _np()
    Fedges = set(F.edges())
    if any(not [f for f in e.faces() if f != F] for e in Fedges):
        return "a closed face (with a seam) can't be sculpted yet"
    cos_smooth = float(np.cos(np.radians(FACE_CVS_SMOOTH_DEG)))
    for e in _loop_edges(F, tol):
        others = [f for f in e.faces() if f != F]
        if len(others) != 1:
            return "an edge of the face is not shared with one neighbour"
        t0, t1 = e.parameter_range()
        for s in (0.25, 0.5, 0.75):
            q = np.array(e.point_at(t0 + (t1 - t0) * s), float)
            if float(_face_normal(F, q) @ _face_normal(others[0], q)) > cos_smooth:
                return ("a fillet or a smooth face meets it along an edge -- Remove Fillets first "
                        "(only sharp edges re-trim)")
    for e in Fedges:
        for v in e.vertices():
            if len([x for x in v.edges() if x not in Fedges]) != 1:
                return "a corner of the face has more than three faces"
    return None


_FCV_SHARP = []     # serve mode: the last body's fillets taken off (live rebuilds ask for the same body)


def _face_cvs_sharp(job, body, size, tol):
    """(body with the fillets along the face taken off, plan, face count
    before): the fillets that run along the face at job['face_pt'] -- their
    whole chains -- removed (defeature.py), so the face and its walls meet
    at sharp edges to sculpt and re-trim; plan = [(point inside face A, point
    inside face B, radius)] of each sharp edge to fillet again. No fillet
    along the face: (body, [], n). Kept for the next job of the same body."""
    import hashlib
    np = _np()
    with open(job["breps"]["target"], "rb") as f:
        key = (hashlib.sha1(f.read()).hexdigest(), json.dumps(job.get("xforms", {}).get("target")),
               json.dumps(job["face_pt"]))
    if _FCV_SHARP and _FCV_SHARP[0][0] == key:
        return _FCV_SHARP[0][1]
    out = _face_cvs_sharp_make(job, body, size, tol)
    _FCV_SHARP[:] = [(key, out)]
    return out


def _face_cvs_sharp_make(job, body, size, tol):
    np = _np()
    import defeature
    n0 = body.face_count()
    F, _ = _find_face(body, job["face_pt"], job.get("face_normal"), bool(job.get("face_flat")), size)
    cos_smooth = float(np.cos(np.radians(FACE_CVS_SMOOTH_DEG)))
    smooth = set()                               # the faces meeting it along a tangent edge
    for e in _loop_edges(F, tol):
        others = [f for f in e.faces() if f != F]
        if len(others) != 1:
            continue
        t0, t1 = e.parameter_range()
        for t in (0.1, 0.3, 0.5, 0.7, 0.9):          # (a fillet the kernel fitted to a sculpted face
            q = np.array(e.point_at(t0 + (t1 - t0) * t), float)   # can lean off it in places)
            if float(_face_normal(F, q) @ _face_normal(others[0], q)) > cos_smooth:
                smooth.add(others[0])
                break
    if not smooth:
        return body, [], n0
    if not defeature.has_kernel(sm):
        raise RuntimeError("a fillet runs along the face and this kernel build can't remove fillets "
                           "(update the add-on)")
    faces = list(body.faces())
    iF = next(i for i, f in enumerate(faces) if f == F)
    found = defeature.find(sm, body, exclude=(iF,))   # (the face itself is never one of its fillets)
    fil = {x["face"]: x for x in found["fillets"]}
    touching = set()
    for g in smooth:
        i = next(k for k, f in enumerate(faces) if f == g)
        if i not in fil:
            try:
                its = ext.fillet_info(F, max(1e-6, 1e-4 * size), defeature.TANGENCY_DEG).get("is_fillet")
            except Exception:
                its = False
            raise RuntimeError("this face is a fillet -- pick the face it rounds (its fillets are made again)"
                               if its else "a smooth face that isn't a fillet meets it along an edge -- only "
                               "sharp edges and fillets re-trim")
        touching.add(i)
    chains = sorted({fil[i]["chain"] for i in touching})
    members = sorted({i for ch in chains for i in found["chains"][ch]})
    plan = []
    for i in members:
        if i not in fil:
            continue                             # a corner patch: made again by the fillets round it
        x = fil[i]
        if x["cross_section"] not in (0, 1) or x["solver"] == 2:
            raise RuntimeError("a soft or varying fillet runs along the face -- Remove Fillets first "
                               "(fillets of one radius are made again)")
        d = ext.fillet_info(faces[i], max(1e-6, 1e-4 * size), defeature.TANGENCY_DEG)
        pts = []
        for rails in (d["rails_min"], d["rails_max"]):
            if not rails:
                raise RuntimeError("a fillet along the face has no rails to make it again by")
            e = max(rails, key=lambda r: r.length())
            t0, t1 = e.parameter_range()
            pts.append(np.array(e.point_at(0.5 * (t0 + t1)), float))
        plan.append((pts[0], pts[1], float(x["radius"])))
    D, why = None, "the faces round them could not be extended to meet"
    try:                                         # every chain at once (defeature.remove's way) ...
        c = body.copy()
        cf = list(c.faces())
        ext.defeature_faces(c, [[cf[i] for i in found["chains"][ch]] for ch in chains])
        D = c if defeature._solid_ok(body, c) else None
    except Exception as exc:
        why = str(exc).split(" at ")[0]
    if D is None:                                # ... else chain by chain
        D = body
        for ch in chains:
            pts = [defeature._point(faces[i]) for i in found["chains"][ch]]
            nxt, why = defeature._remove_chain(sm, D, pts, max(1e-6, 1e-5 * size))
            if nxt is None:
                D = None
                break
            D = nxt
    def sharp_ok(X):                             # (the kernel's defeature can say yes and leave fillets on)
        if X is None or not X.is_manifold_solid() or X.face_count() != n0 - len(members):
            return False
        try:
            Fx, _ = _find_face(X, np.array(F.interior_point(), float), job.get("face_normal"),
                               bool(job.get("face_flat")), size)
        except Exception:
            return False
        return _face_cvs_refusal(Fx, tol) is None
    if not sharp_ok(D):
        D = None
    if D is None:                                # the kernel can't extend a free-form face: our own way
        mem = [i for i in members if i != iF]
        beside = all(any(F == g for e in faces[i].edges() for g in e.faces()) for i in mem)
        D = None
        if beside and all(i in fil for i in mem):
            try:
                D = _sharpen_region(body, np.array(F.interior_point(), float),
                                    [np.array(faces[i].interior_point(), float) for i in mem],
                                    3.0 * max(fil[i]["radius_max"] for i in mem), tol)
            except Exception as exc:
                why = str(exc)
        elif not beside:
            why = "they run on past the face, round the body"
    if not sharp_ok(D):
        raise RuntimeError(f"the fillets along the face could not be taken off to sculpt it ({why})")
    sharp = []                                   # each fillet's two faces, by points inside them in D
    for pa, pb, r in plan:
        fa, fb = _face_at(D, pa), _face_at(D, pb)
        if fa == fb:
            raise RuntimeError("a fillet along the face has the same face on both sides")
        sharp.append((np.array(fa.interior_point(), float), np.array(fb.interior_point(), float), r))
    return D, sharp, n0


def _drop_ears(b, size):
    """b with the kernel fillet's corner slivers closed: where fillets meet
    at a corner of a curved face, a fillet's outline can carry a tiny closed
    edge (~5e-4 of the size) no other face shares -- the body then is not
    closed. Each such face is trimmed again on its own surface without it and
    the body stitched. b itself when there is none (or it can't be done)."""
    tol = 1e-6 * size
    ears = [e for e in b.edges() if len(e.faces()) == 1 and e.start_vertex() == e.end_vertex()
            and e.length() < 1e-3 * size]
    if not ears:
        return b
    try:
        c = b.copy()
        ears = [e for e in c.edges() if len(e.faces()) == 1 and e.start_vertex() == e.end_vertex()
                and e.length() < 1e-3 * size]
        faces = []
        for e in ears:
            if not any(e.faces()[0] == f for f in faces):
                faces.append(e.faces()[0])
        built = []
        for f in faces:
            loops = []
            for loop in f.boundary_loops():
                ch = _chain([_edge_copy(x) for x, _ in loop if not any(x == y for y in ears) and x.length() > tol],
                            1e3 * tol)
                if ch is None:
                    return b
                loops.append(ch)
            srf = ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(f.surface())))
            built.append(ext.trim_surface_with_3d_curves_tol(srf, [len(l) for l in loops],
                                                            [x for l in loops for x in l], 10 * tol, 1e2 * tol))
        ext.delete_faces(c, faces)
        for nb in built:
            ext.append_brep(c, nb)
        c = sm.stitch_advanced(c, 10 * tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
        return c if c.is_manifold_solid() else b
    except Exception:
        return b


def _sharpen_region(body, p, member_pts, reach, tol):
    """body with the fillets along the face at p (faces at member_pts, each
    beside it) taken off our own way, for faces the kernel's defeature can't
    extend (a sculpted, free-form face): the face and its fillets become one
    face on the face's own surface continued past them, each wall round them
    continued to meet it, each corner slid along its side edge -- Face CVs'
    exact move with that region for the face. The region's outline is read
    as runs, one per wall (a wall can touch the face and a fillet's end)."""
    np = _np()
    b = body.copy()
    F = _face_at(b, p)
    R = [F] + [_face_at(b, q) for q in member_pts]
    inR = lambda f: any(f == g for g in R)
    bnd = {}                                     # boundary edge -> the wall across it
    for f in R:
        for e in f.edges():
            fs = e.faces()
            outs = [g for g in fs if not inR(g)]
            if len(fs) != 2:
                raise RuntimeError("an edge of the face's fillets is open")
            if outs:
                bnd[e] = outs[0]
    at = {}
    for e in bnd:
        for v in e.vertices():
            at.setdefault(v, []).append(e)
    if any(len(es) != 2 for es in at.values()):
        raise RuntimeError("the outline of the face and its fillets crosses itself")
    loops, left = [], set(bnd)
    while left:                                  # the outline loops, edge after edge
        e0 = next(iter(left))
        loop, e, v = [], e0, e0.end_vertex()
        while True:
            loop.append(e)
            left.discard(e)
            nxt = [x for x in at[v] if x != e]
            if not nxt or nxt[0] == e0:
                break
            e = nxt[0]
            v = e.end_vertex() if e.start_vertex() == v else e.start_vertex()
        loops.append(loop)
    ext_d = 2.0 * reach + 10.0 * tol
    G = _extended_surface(F.surface(), ext_d, tol, fast=True)
    runs = []                                    # (wall, edges, start vertex, end vertex)
    for loop in loops:
        k = next((i for i in range(len(loop)) if bnd[loop[i]] != bnd[loop[i - 1]]), None)
        if k is None:
            raise RuntimeError("one wall runs all round the face")
        loop = loop[k:] + loop[:k]
        cur = []
        for e in loop:
            if cur and bnd[e] != bnd[cur[-1]]:
                runs.append(cur)
                cur = []
            cur.append(e)
        runs.append(cur)
    run_info, run_of = [], {}
    for es in runs:
        def shared(a, c):
            return [v for v in a.vertices() if any(v == w for w in c.vertices())]
        if len(es) == 1:
            va, vb = es[0].start_vertex(), es[0].end_vertex()
        else:
            inner = shared(es[0], es[1])
            va = [v for v in es[0].vertices() if not any(v == w for w in inner)][0]
            inner = shared(es[-1], es[-2])
            vb = [v for v in es[-1].vertices() if not any(v == w for w in inner)][0]
        for e in es:
            run_of[e] = len(run_info)
        run_info.append((bnd[es[0]], es, va, vb))
    new_v = {}                                   # junction vertex -> (point, piece, side edge)
    for _, es, va, vb in run_info:
        for v in (va, vb):
            if v in new_v:
                continue
            sides = [x for x in v.edges() if x not in bnd and not any(inR(f) for f in x.faces())]
            if len(sides) != 1:
                raise RuntimeError("a corner of the face and its fillets has more than three faces")
            q = np.array(v.point(), float)
            new_v[v] = _new_vertex(sides[0], q, G, ext_d, tol, True) + (sides[0],)
    side_of = {sd: (v, q, piece) for v, (q, piece, sd) in new_v.items()}
    walls = []
    for N, _, _, _ in run_info:
        if not any(N == w for w in walls):
            if any(_closed_dirs(N.surface(), tol)):
                raise RuntimeError("a wall round the face is closed (a cylinder)")
            walls.append(N)
    ext_srf = {N: _extended_surface(N.surface(), ext_d, tol, fast=True) for N in walls}
    run_c = []
    for N, es, va, vb in run_info:
        qa, qb = new_v[va][0], new_v[vb][0]
        cs = _new_edge(ext_srf[N], G, qa, qb, False, tol)
        run_c.append([_refined_curve(c, ext_srf[N], G, tol, (qa, qb)) for c in cs])
    copy_c = lambda c: ext.curve_from_cvs(*_cv_tuple(ext.curve_cvs(c)))
    built = []
    for N in walls:
        wl = []
        for loop in N.boundary_loops():
            cs, done = [], set()
            for x, _ in loop:
                if x in run_of and bnd[x] == N:
                    k = run_of[x]
                    if k not in done:
                        done.add(k)
                        cs += [copy_c(c) for c in run_c[k]]
                elif x in side_of:
                    cx, tf, tq = side_of[x][2]
                    cs.append(_curve_piece(cx, tf, tq))
                elif x.length() > tol:
                    cs.append(_edge_copy(x))
            ch = _chain(cs, 1e3 * tol)
            if ch is None:
                raise RuntimeError("a wall's new outline does not close")
            wl.append(ch)
        srf = ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(ext_srf[N])))
        built.append(ext.trim_surface_with_3d_curves_tol(srf, [len(l) for l in wl], [c for l in wl for c in l],
                                                        10 * tol, 1e2 * tol))
    fl = []
    for loop in loops:
        ks = list(dict.fromkeys(run_of[e] for e in loop))
        ch = _chain([copy_c(c) for k in ks for c in run_c[k]], 1e3 * tol)
        if ch is None:
            raise RuntimeError("the face's new outline does not close")
        fl.append(ch)
    if G.is_planar():
        built.append(sm.create_planar_faces([c for l in fl for c in l]))
    else:
        Gc = _cut_to_curves(ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(G))), [c for l in fl for c in l])
        built.append(ext.trim_surface_with_3d_curves_tol(Gc, [len(l) for l in fl], [c for l in fl for c in l],
                                                        10 * tol, 1e2 * tol))
    gone = R + walls
    keep_pts = [np.array(f.interior_point(), float) for f in b.faces() if not any(f == g for g in gone)]
    if not keep_pts:
        raise RuntimeError("nothing of the body stays as it was")
    ext.delete_faces(b, gone)
    for nb in built:
        ext.append_brep(b, nb)
    b = sm.stitch_advanced(b, 10 * tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    try:
        sm.unify_normals(b, _face_at(b, keep_pts[0]), 100)
    except Exception:
        pass
    if not b.is_manifold_solid() or _mesh_volume(b) <= 0:
        raise RuntimeError("the face and its walls do not close into a solid without the fillets")
    return b


# --------------------------------------------------------------------------
# Exact fillets (Face CVs' fillets made again on a sculpted face; the Fillet tool on curved faces)
# --------------------------------------------------------------------------
# The kernel's circular edge fillet is exact between planes but only fitted on a
# free-form face (0.5-10 deg off tangent). Here each fillet is secfillet's exact
# rolling-ball surface between the face and its wall, its crossing run 2.5 r past
# the edge's ends, and each corner of the face is one of
# - a wall end: the fillet cut off by the other wall there (the face's other edge
#   and the sharp side edge shortened to where its rails meet that wall);
# - a mitre: two fillets cut each other along the curve where they cross, traced
#   from the point their rails cross on the face down to where one of them meets
#   its wall; the other goes on, cut by that wall, down to its own wall rail.
# - a sphere corner: three of one radius meet; the one ball touching all three
#   faces is where each of them ends, along a great-circle arc between two of its
#   feet, so the corner is that ball's spherical triangle (exact, tangent to all).
# Every face round them is trimmed again on its own surface, then all stitched.
# Three of different radii at a corner, or more than three faces at one, are the
# kernel's.

def _xf_pt(c, t):
    np = _np()
    return np.array(c.evaluate(float(t)), float)


def _xf_param(c, q):
    return float(sm.curve_closest_point(c, tuple(map(float, q)))[1])


def _xf_curve_x_surface(c, S, near, tol):
    """The point where curve c crosses surface S nearest the point near
    (kernel, then Newton along c onto S)."""
    np = _np()
    _, pts = sm.intersect_curve_surface(c, S)
    if not pts:
        raise RuntimeError("a rail does not reach a wall")
    q = min((np.array(x, float) for x in pts), key=lambda x: float(np.linalg.norm(x - near)))
    t = _xf_param(c, q)
    c0, c1 = c.parameter_range()
    h, uv = 1e-7 * (c1 - c0), None
    for _ in range(10):
        p = _xf_pt(c, t)
        f, n, uv = _foot_and_normal(S, p, uv)
        g = float(n @ (p - f))
        if abs(g) <= 1e-3 * tol:
            break
        dh = h if t + h <= c1 else -h
        slope = float(n @ ((_xf_pt(c, t + dh) - p) / dh))
        if abs(slope) <= 1e-14:
            break
        t = min(max(t - g / slope, c0), c1)
    return _xf_pt(c, t)


def _xf_curve_x_curve(a, b, near):
    """Where curves a and b (on one surface, crossing) meet, nearest near."""
    np = _np()
    a0, a1 = a.parameter_range()
    b0, b1 = b.parameter_range()
    s, t = _xf_param(a, near), _xf_param(b, near)
    for _ in range(30):
        pa, pb = _xf_pt(a, s), _xf_pt(b, t)
        ha, hb = 1e-7 * (a1 - a0), 1e-7 * (b1 - b0)
        da = (_xf_pt(a, s + ha) - pa) / ha if s + ha <= a1 else (pa - _xf_pt(a, s - ha)) / ha
        db = (_xf_pt(b, t + hb) - pb) / hb if t + hb <= b1 else (pb - _xf_pt(b, t - hb)) / hb
        J = np.stack([da, -db], 1)
        step = np.linalg.lstsq(J, pb - pa, rcond=None)[0]
        s, t = min(max(s + step[0], a0), a1), min(max(t + step[1], b0), b1)
        if np.abs(step).max() < 1e-13 * max(a1 - a0, b1 - b0):
            break
    return 0.5 * (_xf_pt(a, s) + _xf_pt(b, t))


def _xf_interp(P):
    return sm.create_curve_interp_points([tuple(map(float, p)) for p in P],
                                         parameterization=sm.CurveParameterization.CHORD_LENGTH)


def _xf_piece(c, qa, qb):
    """The piece of curve c from (near) point qa to point qb, its ends set to them exactly."""
    np = _np()
    ta, tb = _xf_param(c, qa), _xf_param(c, qb)
    lo, hi = min(ta, tb), max(ta, tb)
    p = _curve_piece(c, lo, hi)
    d = ext.curve_cvs(p)
    P = [list(q) for q in d["points"]]
    a, b = (qa, qb) if ta <= tb else (qb, qa)
    P[0], P[-1] = list(map(float, a)), list(map(float, b))       # (snapped: within the tolerance already)
    return ext.curve_from_cvs(int(d["degree"]), [tuple(q) for q in P], list(d["knots"]), d.get("weights") or None)


def _xf_edge_dir(e, q):
    """Unit tangent of edge e at its end nearest the point q."""
    np = _np()
    e0, e1 = e.parameter_range()
    t = e0 if np.linalg.norm(np.array(e.point_at(e0), float) - q) <= np.linalg.norm(np.array(e.point_at(e1), float) - q) else e1
    d = np.array(e.tangent_at(t), float)
    return d / (np.linalg.norm(d) or 1.0)


def _xf_curve_x_plane(c, q, n, near):
    """The point of curve c on the plane through q with normal n, nearest near (Newton along c)."""
    np = _np()
    c0, c1 = c.parameter_range()
    t = _xf_param(c, near)
    h = 1e-7 * (c1 - c0)
    for _ in range(40):
        p = _xf_pt(c, t)
        g = float(n @ (p - q))
        dh = h if t + h <= c1 else -h
        slope = float(n @ ((_xf_pt(c, t + dh) - p) / dh))
        if abs(slope) <= 1e-14:
            break
        dt = -g / slope
        t = min(max(t + dt, c0), c1)
        if abs(dt) <= 1e-14 * (c1 - c0):
            break
    return _xf_pt(c, t)


def _xf_section(f, A, q, n, tol, m=24):
    """(the section of fillet f in the plane (q, n) from its rail on A to its
    other rail, that rail's end point): two fillets that continue each other
    (their edges meet tangentially) meet in this plane exactly -- solving for
    where the tangent surfaces / rails cross instead is ill-conditioned (a
    1e-8 surface error moves the crossing ~1e-4)."""
    np = _np()
    S = f.S
    W = f.other(A)
    (u0, u1), _ = S.u_domain(), S.v_domain()
    vA, vW = f.v[A], f.v[W]
    pA = _xf_curve_x_plane(f.rail[A], q, n, q)
    _, uvs, _ = sm.surface_closest_point(S, tuple(map(float, pA)))
    u, _ = _uvxy(uvs[0])
    hu = 1e-7 * (u1 - u0)
    pts = []
    for k in range(m + 1):
        v = vA + (vW - vA) * k / m
        for _ in range(40):
            p = np.array(S.evaluate(float(u), float(v)), float)
            g = float(n @ (p - q))
            du_ = hu if u + hu <= u1 else -hu
            slope = float(n @ ((np.array(S.evaluate(float(u + du_), float(v)), float) - p) / du_))
            if abs(slope) <= 1e-14:
                break
            step = -g / slope
            u = min(max(u + step, u0), u1)
            if abs(step) <= 1e-14 * (u1 - u0):
                break
        p = np.array(S.evaluate(float(u), float(v)), float)
        if abs(float(n @ (p - q))) > 10.0 * tol:
            raise RuntimeError("a fillet's section does not reach the plane")
        pts.append(p)
    pts[0] = _xf_curve_x_plane(f.rail[A], q, n, pts[0])
    pts[-1] = _xf_curve_x_plane(f.rail[W], q, n, pts[-1])
    return _xf_interp(pts), pts[0], pts[-1]


TANGENT_JOIN_DEG = 1.0      # two filleted edges meeting closer than this continue each other


def _xf_mitre(fi, fj, P, tol, n=24):
    """(mitre curve from P down, end point Q, the fillet whose wall Q is on):
    S_i(u_i, v_i) = S_j(u_j, v_j) traced from P (the fillets' rails cross
    on A; the two are tangent there) by v_i, until S_i or S_j reaches its
    wall rail."""
    np = _np()
    Si, Sj = fi.S, fj.S
    dom = {id(Si): (Si.u_domain(), Si.v_domain()), id(Sj): (Sj.u_domain(), Sj.v_domain())}

    def E(S, u, v):
        (u0, u1), (v0, v1) = dom[id(S)]
        return np.array(S.evaluate(float(min(max(u, u0), u1)), float(min(max(v, v0), v1))), float)
    _, uvs, _ = sm.surface_closest_point(Si, tuple(map(float, P)))
    ui, _ = _uvxy(uvs[0])
    _, uvs, _ = sm.surface_closest_point(Sj, tuple(map(float, P)))
    uj, _ = _uvxy(uvs[0])
    vj = fj.vA
    pts = [np.asarray(P, float)]
    hi = 1e-7

    def solve(vi, ui, uj, vj, fix_j=None):
        # unknowns: ui, uj, vj (vi fixed); fix_j: vj fixed instead, vi free
        x = np.array([ui, uj, vj if fix_j is None else vi], float)
        for _ in range(60):
            if fix_j is None:
                a, b, c = x
                F = E(Si, a, vi) - E(Sj, b, c)
                J = np.stack([(E(Si, a + hi, vi) - E(Si, a, vi)) / hi,
                              -(E(Sj, b + hi, c) - E(Sj, b, c)) / hi,
                              -(E(Sj, b, c + hi) - E(Sj, b, c)) / hi], 1)
            else:
                a, b, c = x                            # c is vi here
                F = E(Si, a, c) - E(Sj, b, fix_j)
                J = np.stack([(E(Si, a + hi, c) - E(Si, a, c)) / hi,
                              -(E(Sj, b + hi, fix_j) - E(Sj, b, fix_j)) / hi,
                              (E(Si, a, c + hi) - E(Si, a, c)) / hi], 1)
            dx = np.linalg.lstsq(J, -F, rcond=None)[0]
            big = float(np.abs(dx).max())
            if big > 0.05:                             # (damped: near P the two are tangent)
                dx *= 0.05 / big
            x = x + dx
            (iu0, iu1), (iv0, iv1) = dom[id(Si)]
            (ju0, ju1), (jv0, jv1) = dom[id(Sj)]
            x[0] = min(max(x[0], iu0), iu1)
            x[1] = min(max(x[1], ju0), ju1)
            x[2] = min(max(x[2], jv0), jv1) if fix_j is None else min(max(x[2], iv0), iv1)
            if np.abs(dx).max() < 1e-13 and np.linalg.norm(F) < 1e-3 * tol:
                break
        if fix_j is None:
            res = float(np.linalg.norm(E(Si, x[0], vi) - E(Sj, x[1], x[2])))
        else:
            res = float(np.linalg.norm(E(Si, x[0], x[2]) - E(Sj, x[1], fix_j)))
        return x, res
    # march down from P while both are clear of their walls (each fillet is tangent to its wall at
    # its rail: there its v barely moves the point and the solve stalls), then the end where one
    # fillet's wall rail crosses the other fillet -- square on, well conditioned
    frac_j = lambda v: (v - fj.vA) / (fj.vW - fj.vA)
    span_i = fi.vW - fi.vA
    hist = [(0.0, np.array([ui, uj, fj.vA], float))]          # (frac of S_i, solution)
    f, step = 0.0, 0.005
    while f < 0.85:
        g = min(f + step, 0.85)
        if len(hist) >= 2:                                    # predictor: on along the last two
            (f0, x0), (f1, x1) = hist[-2], hist[-1]
            guess = x1 + (x1 - x0) * (g - f1) / max(f1 - f0, 1e-12)
        else:
            guess = hist[-1][1] + np.array([0.0, 0.0, g * (fj.vW - fj.vA)])
        x, res = solve(fi.vA + g * span_i, guess[0], guess[1], guess[2])
        if res > 10.0 * tol:
            step *= 0.5
            if step < 1e-4:
                break
            continue
        if frac_j(x[2]) > 0.85:
            break
        hist.append((g, x))
        pts.append(E(Si, x[0], fi.vA + g * span_i))
        f, step = g, min(step * 2.0, 0.05)
    last = pts[-1]
    cands = []
    for rail, S, on in ((fi.railW, Sj, fi), (fj.railW, Si, fj)):
        try:
            q = _xf_curve_x_surface(rail, S, last, tol)
        except RuntimeError:
            continue
        foot = _foot_and_normal(S, q)[0]
        if float(np.linalg.norm(foot - q)) <= 10.0 * tol:      # on that fillet itself, not past its ends
            cands.append((float(np.linalg.norm(q - last)), q, on))
    if not cands:
        raise RuntimeError("the mitre between two fillets does not reach a wall")
    _, Q, end_on = min(cands, key=lambda c: c[0])
    pts.append(Q)
    if len(pts) < 4:
        raise RuntimeError("the mitre between two fillets could not be traced")
    return _xf_interp(pts), pts[-1], end_on


def _featregion():
    import featregion
    return featregion


class _XfFillet:
    """One edge's exact fillet between its faces F1, F2 (rails, v per face)."""

    def __init__(self, e, F1, F2, ext_of, r, size, tol):
        np = _np()
        self.e, self.r, self.faces = e, r, (F1, F2)
        E1, E2 = ext_of(F1), ext_of(F2)
        cs = sm.intersect_surfaces(E1, E2)
        m = np.array(e.point_at(sum(e.parameter_range()) / 2), float)
        c = min(cs, key=lambda c: sm.curve_closest_point(c, tuple(m))[2])
        c = _refined_curve(c, E1, E2, tol)
        c0, c1 = c.parameter_range()
        e0, e1 = e.parameter_range()
        ta, tb = sorted((_xf_param(c, e.point_at(e0)), _xf_param(c, e.point_at(e1))))
        m_ = 2.5 * r * (tb - ta) / max(e.length(), 1e-12)
        c = _curve_piece(c, max(c0, ta - m_), min(c1, tb + m_))
        import secfillet
        kind = _featregion().edge_kind(e, size, sm)
        if kind == "smooth":
            raise RuntimeError("a smooth edge has no fillet")
        s = -1.0 if kind == "convex" else 1.0          # the ball inside the solid (convex) or outside
        f, info = secfillet.build(sm, ext.brep_from_surface(E1), ext.brep_from_surface(E2),
                                  s * _surface_sign(F1), s * _surface_sign(F2), r, r, curves=[c],
                                  tolerance=tol)
        self.S = f.faces()[0].surface()
        r0, r1 = _boundary_iso(self.S, True, False), _boundary_iso(self.S, True, True)
        q0 = _xf_pt(r0, sum(r0.parameter_range()) / 2)
        d1 = float(np.linalg.norm(_foot_and_normal(E1, q0)[0] - q0))
        d2 = float(np.linalg.norm(_foot_and_normal(E2, q0)[0] - q0))
        v0, v1 = self.S.v_domain()
        if d1 <= d2:
            self.rail, self.v = {F1: r0, F2: r1}, {F1: v0, F2: v1}
        else:
            self.rail, self.v = {F1: r1, F2: r0}, {F1: v1, F2: v0}
        self.ext = {F1: E1, F2: E2}

    def other(self, F):
        return self.faces[1] if F == self.faces[0] else self.faces[0]


class _XfSide:
    """A fillet seen from the face A two fillets share at a mitre (for _xf_mitre)."""

    def __init__(self, f, A):
        Wf = f.other(A)
        self.S, self.r, self.W = f.S, f.r, Wf
        self.vA, self.vW = f.v[A], f.v[Wf]
        self.railA, self.railW = f.rail[A], f.rail[Wf]
        self.W_ext = f.ext[Wf]


def _xf_sphere(c, r, x, z):
    """An exact rational sphere about c, its seam in the direction x, poles on z."""
    np = _np()
    x = np.asarray(x, float); x /= np.linalg.norm(x)
    z = np.asarray(z, float); z = z - (z @ x) * x; z /= np.linalg.norm(z)
    y = np.cross(z, x)
    s = np.sqrt(0.5)
    ring = [(1, 0, 1), (1, 1, s), (0, 1, 1), (-1, 1, s), (-1, 0, 1), (-1, -1, s), (0, -1, 1), (1, -1, s), (1, 0, 1)]
    half = [(-1, 0, 1), (-1, 1, s), (0, 1, 1), (1, 1, s), (1, 0, 1)]   # (z, rho, w): south pole to north
    pts, ws = [], []
    for a, b, wu in ring:
        for zz, rho, wv in half:
            p = c + r * (rho * (a * x + b * y) + zz * z)
            pts.append(tuple(map(float, p)))
            ws.append(float(wu * wv))
    Ku = [0, 0, 0, .25, .25, .5, .5, .75, .75, 1, 1, 1]
    Kv = [0, 0, 0, .5, .5, 1, 1, 1]
    return ext.surface_from_cvs(2, 2, pts, Ku, Kv, ws)


def _xf_arc(c, p, q):
    """The great-circle arc from p to q on the sphere about c (rational, exact)."""
    np = _np()
    a, b = np.asarray(p, float) - c, np.asarray(q, float) - c
    r = float(np.linalg.norm(a))
    th = float(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0)))
    m = a + b
    m = c + m / np.linalg.norm(m) * r / np.cos(0.5 * th)
    return ext.curve_from_cvs(2, [tuple(map(float, p)), tuple(map(float, m)), tuple(map(float, q))],
                              [0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [1.0, float(np.cos(0.5 * th)), 1.0])


def _xf_ball(faces, ext_of, kinds, r, start, tol):
    """The centre of the ball of radius r touching all three faces (inside the
    corner): Newton on the signed distances."""
    np = _np()
    c = np.asarray(start, float)
    uv = [None, None, None]
    for _ in range(40):
        rows, g = [], []
        for k, F in enumerate(faces):
            f, n, uv[k] = _foot_and_normal(ext_of(F), c, uv[k])
            n = n * _surface_sign(F)              # outward
            rows.append(n)
            g.append(float(n @ (c - f)) + kinds[k] * r)
        g = np.array(g)
        if np.abs(g).max() < 1e-3 * tol:
            break
        c = c - np.linalg.solve(np.array(rows), g)
    feet = [_foot_and_normal(ext_of(F), c)[0] for F in faces]
    return c, feet


def _exact_fillets(b, specs, size, tol):
    """b (a solid) with the edges nearest the spec points filleted exactly at their radii."""
    np = _np()
    b = b.copy()
    edges = list(b.edges())
    ext_cache = {}

    def ext_of(F):
        for k, v in ext_cache.items():
            if k == F:
                return v
        e_ = _extended_surface(F.surface(), 3.0 * max(r for _, r in specs), tol, fast=True)
        ext_cache[F] = e_
        return e_
    fil = {}
    for q, r in specs:
        e = min(edges, key=lambda x: x.closest_point(tuple(map(float, q)))[2])
        F1, F2 = e.faces()
        fil[e] = _XfFillet(e, F1, F2, ext_of, r, size, tol)
    rail_ends = {e: {F: [] for F in f.faces} for e, f in fil.items()}
    short, insert, S_loop, patches = {}, [], {e: [] for e in fil}, []
    verts = []
    for e in fil:
        for v in e.vertices():
            if not any(v == w for w in verts):
                verts.append(v)
    for v in verts:
        es = list(v.edges())
        if len(es) != 3:
            raise RuntimeError("a corner with more than three faces")
        fx = [x for x in es if x in fil]
        q_v = np.array(v.point(), float)
        if len(fx) == 1:                                    # a wall end
            e = fx[0]
            f = fil[e]
            F1, F2 = f.faces
            C = [g for x in es for g in x.faces() if not any(g == h for h in (F1, F2))][0]
            CE = ext_of(C)
            E1 = _xf_curve_x_surface(f.rail[F1], CE, q_v, tol)
            E2 = _xf_curve_x_surface(f.rail[F2], CE, q_v, tol)
            arc = _new_edge(CE, f.S, E1, E2, False, tol)
            arc = [_refined_curve(c, CE, f.S, tol, (E1, E2)) for c in arc]
            rail_ends[e][F1].append(E1)
            rail_ends[e][F2].append(E2)
            for x in es:
                if x == e:
                    continue
                F = F1 if any(F1 == g for g in x.faces()) else F2
                short.setdefault(x, {})[v] = E1 if F == F1 else E2
            S_loop[e] += arc
            insert.append((C, v, arc))
        elif len(fx) == 2:                                  # a mitre on the face the two share
            ei, ej = fx
            A = [g for g in ei.faces() if any(g == h for h in ej.faces())][0]
            Fi, Fj = _XfSide(fil[ei], A), _XfSide(fil[ej], A)
            L = [x for x in es if x not in fil][0]
            di, dj = _xf_edge_dir(ei, q_v), _xf_edge_dir(ej, q_v)
            if abs(float(di @ dj)) >= np.cos(np.radians(TANGENT_JOIN_DEG)) and \
                    abs(fil[ei].r - fil[ej].r) <= 1e-9 * max(fil[ei].r, fil[ej].r):
                # the two edges continue each other (a box's straight edge
                # into its corner arc): the fillets meet in the plane across
                # them at the vertex, exactly
                nrm = di + (dj if float(di @ dj) > 0 else -dj)
                nrm /= np.linalg.norm(nrm)
                M, P, Q = _xf_section(fil[ei], A, q_v, nrm, tol)
                R, X = Q, []
            else:
                P = _xf_curve_x_curve(Fi.railA, Fj.railA, q_v)
                M, Q, end_on = _xf_mitre(Fi, Fj, P, tol)
                if end_on is Fj:
                    Fi, Fj, ei, ej = Fj, Fi, ej, ei
                R = _xf_curve_x_surface(Fj.railW, Fi.W_ext, q_v, tol)
            if float(np.linalg.norm(Q - R)) ** 2 < Fj.r * tol:
                R, X = Q, []
            else:
                X = _new_edge(Fi.W_ext, Fj.S, Q, R, False, tol)
                X = [_refined_curve(c, Fi.W_ext, Fj.S, tol, (Q, R)) for c in X]
            rail_ends[ei][A].append(P)
            rail_ends[ej][A].append(P)
            rail_ends[ei][Fi.W].append(Q)
            rail_ends[ej][Fj.W].append(R)
            short.setdefault(L, {})[v] = R
            S_loop[ei] += [M]
            S_loop[ej] += [M] + X
            if X:
                insert.append((Fi.W, v, X))
        else:                                               # three: a sphere corner
            rs = {round(fil[x].r, 9) for x in fx}
            if len(rs) != 1:
                raise RuntimeError("three fillets of different sizes meet at a corner")
            r = fil[fx[0]].r
            faces = []
            for x in es:
                for g in x.faces():
                    if not any(g == h for h in faces):
                        faces.append(g)
            kinds = []
            for F in faces:
                xs = [x for x in fx if any(F == g for g in x.faces())]
                kinds.append(1.0 if _featregion().edge_kind(xs[0], size, sm) == "convex" else -1.0)
            start = q_v.copy()
            for F in faces:
                n = _face_normal(F, q_v)
                start = start - r * n * kinds[faces.index(F)]
            c, feet = _xf_ball(faces, ext_of, kinds, r, start, tol)
            foot = {k: feet[k] for k in range(3)}
            arcs = []
            for x in fx:
                Fa, Fb = fil[x].faces
                ia = next(k for k in range(3) if faces[k] == Fa)
                ib = next(k for k in range(3) if faces[k] == Fb)
                a = _xf_arc(c, foot[ia], foot[ib])
                rail_ends[x][Fa].append(foot[ia])
                rail_ends[x][Fb].append(foot[ib])
                S_loop[x] += [a]
                arcs.append(a)
            d = sum(np.asarray(p, float) - c for p in feet)
            d /= np.linalg.norm(d)
            z = np.cross(d, [1.0, 0.0, 0.0])
            if np.linalg.norm(z) < 0.1:
                z = np.cross(d, [0.0, 1.0, 0.0])
            patches.append((_xf_sphere(c, r, -d, z), arcs))
    # rails cut to their ends
    rail_piece = {}
    for e, f in fil.items():
        for F in f.faces:
            pts = rail_ends[e][F]
            if len(pts) != 2:
                raise RuntimeError("a fillet's end is not at a corner")
            rail_piece[(e, F)] = _xf_piece(f.rail[F], pts[0], pts[1])

    def edge_curve(x, F):
        if x in fil:
            for (e, G), c in rail_piece.items():
                if e == x and G == F:
                    return c
        if x in short:
            t0, t1 = x.parameter_range()
            pa, pb = np.array(x.point_at(t0), float), np.array(x.point_at(t1), float)
            for v, q in short[x].items():
                vp = np.array(v.point(), float)
                if np.linalg.norm(vp - pa) < np.linalg.norm(vp - pb):
                    pa = q
                else:
                    pb = q
            return _xf_piece(_edge_copy(x), pa, pb)
        return _edge_copy(x)
    copy_c = lambda c: ext.curve_from_cvs(*_cv_tuple(ext.curve_cvs(c)))
    touched = []
    for e, f in fil.items():
        for F in f.faces:
            if not any(F == g for g in touched):
                touched.append(F)
    for C, v, cs in insert:
        if not any(C == g for g in touched):
            touched.append(C)
    built = []
    for F in touched:
        loops = []
        for loop in F.boundary_loops():
            cs = [edge_curve(x, F) for x, _ in loop]
            for C, v, add in insert:
                if C == F and any(any(v == w for w in x.vertices()) for x, _ in loop):
                    cs += [copy_c(c) for c in add]
            ch = _chain(cs, 1e3 * tol)
            if ch is None:
                raise RuntimeError("a face's outline does not close")
            loops.append(ch)
        srf = ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(F.surface())))
        built.append(ext.trim_surface_with_3d_curves_tol(srf, [len(l) for l in loops], [c for l in loops for c in l],
                                                        10 * tol, 10 * tol))
    for e, f in fil.items():
        cs = [copy_c(rail_piece[(e, F)]) for F in f.faces] + [copy_c(c) for c in S_loop[e]]
        ch = _chain(cs, 1e3 * tol)
        if ch is None:
            raise RuntimeError("a fillet's outline does not close")
        srf = ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(f.S)))
        built.append(ext.trim_surface_with_3d_curves_tol(srf, [len(ch)], ch, 10 * tol, 10 * tol))
    for S, arcs in patches:
        ch = _chain([copy_c(a) for a in arcs], 1e3 * tol)
        if ch is None:
            raise RuntimeError("a corner patch's outline does not close")
        built.append(ext.trim_surface_with_3d_curves_tol(S, [len(ch)], ch, 10 * tol, 10 * tol))
    keep = [np.array(f.interior_point(), float) for f in b.faces() if not any(f == g for g in touched)]
    if not keep:          # every face rebuilt: one whose surface faces out (its trim keeps that way)
        keep = [np.array(F.interior_point(), float) for F in touched if _surface_sign(F) > 0]
    ext.delete_faces(b, touched)
    for nb in built:
        ext.append_brep(b, nb)
    b = sm.stitch_advanced(b, 10 * tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    try:
        sm.unify_normals(b, _face_at(b, keep[0]) if keep else b.faces()[0], 100)
    except Exception:
        pass
    return b, len(patches)


def _exact_face_fillets(b, A_pt, specs, size, tol):
    """(Face CVs' first form) b with the edges at the spec points filleted exactly."""
    return _exact_fillets(b, specs, size, tol)[0]


def _face_cvs_refillet(out, D, sharp, where, n_want, size, mid, exact=False):
    """(solid, kink, exact): the sculpted solid with the sharp edges of plan
    sharp filleted again -- each edge between the faces its fillet ran
    between, found again through where (_exact_move: old face -> new face),
    with the fillet's radius. exact: when a face along them is curved, our
    exact fillets (_exact_fillets: ~0.1-0.5 s); else, or when they can't be
    made, the kernel's (fitted on a curved face; Face CVs' live drags)."""
    np = _np()

    def new_face(ip):
        for old, new in where:
            if float(np.linalg.norm(old - ip)) <= 1e-7 * size:
                return _face_at(out, new)
        return _face_at(out, ip)                 # a face the move left as it was

    c = out.copy()                               # (the edges must be the copy's own)
    edges, radii = [], []
    for ia, ib, r in sharp:
        fa, fb = new_face(ia), new_face(ib)
        fa, fb = _face_at(c, np.array(fa.interior_point(), float)), _face_at(c, np.array(fb.interior_point(), float))
        es = [e for e in c.edges() if fa in e.faces() and fb in e.faces() and not any(e == x for x in edges)]
        if not es:
            raise RuntimeError("an edge to round again was not found on the sculpted shape")
        edges += es
        radii += [r] * len(es)
    if exact and any(not f.surface().is_planar() for e in edges for f in e.faces()):
        if True:                                  # (all flat: the kernel's are exact there)
            try:
                specs = [(np.array(e.point_at(0.5 * sum(e.parameter_range())), float), r)
                         for e, r in zip(edges, radii)]
                x, _ = _exact_fillets(out, specs, size, 1e-6 * size)
                if x.is_manifold_solid() and x.face_count() == n_want and _mesh_volume(x) > 0:
                    return x, _fillet_kink(x, mid), True
            except Exception:
                pass                             # (the kernel's, fitted)
    try:
        sm.fillet_edges_per_edge(c, edges, radii, [sm.FilletXSect.CIRCULAR] * len(edges))
    except Exception as exc:
        raise RuntimeError("the fillets along the face can't be made again on this shape ("
                           + str(exc).split(" at ")[0] + ")")
    if not c.is_manifold_solid():
        c = _drop_ears(c, size)
    if not c.is_manifold_solid() or c.face_count() != n_want:
        raise RuntimeError("the fillets along the face can't be made again on this shape")
    return c, _fillet_kink(c, mid), False


def _fillet_kink(b, p):
    """The largest angle (degrees) between the face at p and the faces along
    its edges, at points along them: 0 where fillets meet it tangent. The
    kernel's circular fillet is exact between planes but only fitted on a
    free-form face (a sculpted top: 0.5-3.5 deg; its Fillet tool the same)."""
    np = _np()
    F = _face_at(b, p)
    worst = 0.0
    for e in F.edges():
        g = [f for f in e.faces() if f != F]
        if len(g) != 1:
            continue
        t0, t1 = e.parameter_range()
        for t in (0.1, 0.3, 0.5, 0.7, 0.9):
            q = np.array(e.point_at(t0 + (t1 - t0) * t), float)
            try:
                c = float(_face_normal(F, q) @ _face_normal(g[0], q))
            except Exception:
                continue
            worst = max(worst, float(np.degrees(np.arccos(min(1.0, max(-1.0, c))))))
    return worst


def _face_region_net(F, srf, net, tol):
    """The net cut back to the face's own uv box: a face sculpted before sits
    on a surface continued far past its walls (for the re-trim); its CVs out
    there are no use to edit. Its edges lie on the old net's sides, so the
    cut gives that net back (to the closest-point accuracy); bounds within a
    hair of a knot snap to it."""
    np = _np()
    import cvnet
    Q, U, V = [], [], []
    for e in _loop_edges(F, tol):
        t0, t1 = e.parameter_range()
        for k in range(17):
            q = tuple(map(float, e.point_at(t0 + (t1 - t0) * k / 16.0)))
            _, uvs, _ = sm.surface_closest_point(srf, q)
            u, v = _uvxy(uvs[0])
            Q.append(q)
            U.append(u)
            V.append(v)
    if not U:
        return net
    U, V = cvnet.project(net, Q, U, V)        # (the kernel's feet are only ~1e-4 exact in uv)

    def snap(x, K):
        K = sorted(set(float(k) for k in K))
        k = min(K, key=lambda k: abs(k - x))
        return k if abs(k - x) <= 1e-6 * (K[-1] - K[0]) else x

    Ku, Kv = net["knots_u"], net["knots_v"]
    return cvnet.subpatch(net, snap(float(U.min()), Ku), snap(float(U.max()), Ku), snap(float(V.min()), Kv),
                          snap(float(V.max()), Kv))


def _even_counts(la, lb, deg):
    """Default CV counts of a flat face la x lb: 5 x 5 when it is about square,
    a longer face more CVs along its length (cells near square), the short
    side 4 when the face is long."""
    long_, short = max(la, lb), max(min(la, lb), 1e-30)
    aspect = long_ / short
    n_short = 5 if aspect < 1.5 else deg + 1
    n_long = max(5, min(9, int(round((n_short - 1) * aspect)) + 1))
    return (n_long, n_short) if la >= lb else (n_short, n_long)


def _face_net(F, counts, degree, tol):
    """The control net a face is sculpted with (world): a flat face gets a
    fresh rectangle over its outline, along its longest straight edge, with
    evenly spaced CVs (its edge CVs on its edges; exact, it is flat); a curved
    one its own surface cut back to the face, refined exactly to degree x
    degree with counts CVs (new knots spread evenly)."""
    np = _np()
    import cvnet
    srf = F.surface()
    planar = bool(srf.is_planar())
    if planar:
        ip = np.array(F.interior_point(), float)
        n = _face_normal(F, ip)                    # outward: the net's normal (u x v) points out of the body
        P, a, best = [], None, 0.0
        for e in _loop_edges(F, tol):
            t0, t1 = e.parameter_range()
            Q = np.array([e.point_at(t0 + (t1 - t0) * k / 16.0) for k in range(17)], float)
            P.append(Q)
            ch = Q[-1] - Q[0]
            L = float(np.linalg.norm(ch))
            if L > best and L > 1e3 * tol:
                off = np.linalg.norm(np.cross(Q - Q[0], ch / L), axis=1).max()
                if off <= 1e-6 * L:
                    best, a = L, ch / L
        P = np.vstack(P)
        if a is None:                              # no straight edge: the outline's long axis
            R = P - P.mean(axis=0)
            R -= np.outer(R @ n, n)
            a = np.linalg.svd(R, full_matrices=False)[2][0]
        a = a - (a @ n) * n
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        x, y = (P - ip) @ a, (P - ip) @ b
        la, lb = float(np.ptp(x)), float(np.ptp(y))
        deg = int(degree or 3)
        nu, nv = counts if counts else _even_counts(la, lb, deg)
        nu, nv = max(int(nu), deg + 1), max(int(nv), deg + 1)
        net = cvnet.even_plane_net(ip + x.min() * a + y.min() * b, a, b, la, lb, nu, nv, deg, deg)
        net["plane"] = True
        net["min_counts"] = [deg + 1, deg + 1]
        return net
    else:
        d = ext.surface_cvs(srf)
        net0 = {k: d[k] for k in ("degree_u", "degree_v", "count_u", "count_v", "knots_u", "knots_v")}
        net0["points"] = [list(map(float, q)) for q in d["points"]]
        net0["weights"] = list(d.get("weights") or [])
        net0 = _face_region_net(F, srf, net0, tol)
        dflt = [max(4, net0["count_u"]), max(4, net0["count_v"])]
    deg = int(degree or 3)
    du, dv = max(deg, net0["degree_u"]), max(deg, net0["degree_v"])
    mu, mv = cvnet.min_counts(net0, du, dv)
    nu, nv = counts if counts else dflt
    net = cvnet.refine(net0, max(int(nu), mu), max(int(nv), mv), du, dv)
    net["plane"] = planar
    net["min_counts"] = [mu, mv]
    return net


def _normalised(net):
    """The net with its knots mapped to [0, 1] each way (the same surface)."""
    out = dict(net)
    for k in ("knots_u", "knots_v"):
        K = [float(x) for x in net[k]]
        a, b = K[0], K[-1]
        out[k] = [(x - a) / (b - a) for x in K]
    return out


def job_face_cvs(job):
    """Face CVs (world space). The face of the solid job['target'] at
    job['face_pt'] (job['face_normal'] / job['face_flat'] find a flat one
    again after a rebuild):
    - without job['cvs']: its control net for sculpting (_face_net, refined
      to job['counts'] / job['degree']), result {'net': ...};
    - with job['cvs'] (the net job['net'] with its CVs moved from
      job['cvs0']): the solid with that face on the new surface, each
      neighbour kept on its own surface, extended or cut back to meet it
      (Push / Pull's exact move). Written in the local space of job['into']."""
    np = _np()
    import cvnet
    body = world_brep(job, "target")
    if not bool(body.is_manifold_solid()):
        raise RuntimeError("Face CVs needs a closed solid (all edges shared by two faces)")
    lo, hi = (np.array(v, float) for v in body.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    tol = 1e-6 * size
    body, sharp, n0 = _face_cvs_sharp(job, body, size, tol)   # fillets along the face: off, made again
    F, p = _find_face(body, job["face_pt"], job.get("face_normal"), bool(job.get("face_flat")), size)
    why = _face_cvs_refusal(F, tol)
    if why:
        raise RuntimeError(why)
    if job.get("cvs") is None:
        return {"net": _face_net(F, job.get("counts"), job.get("degree"), tol), "fillets": len(sharp)}
    net = dict(job["net"])
    net["points"] = [list(map(float, q)) for q in job["cvs"]]
    X0, X1 = np.asarray(job["cvs0"], float), np.asarray(job["cvs"], float)
    moved = float(np.linalg.norm(X1 - X0, axis=1).max()) if len(X0) == len(X1) else size
    out, why = None, ""
    # a surface moves no further than its CVs (convex hull): the walls need to
    # reach about that far (a short continuation first: less to intersect)
    for r in (1.05 * moved + 0.01 * size, moved + 0.25 * size, moved + size):
        try:
            Gx = _normalised(cvnet.extend(net, 2.0 * r + 10.0 * tol, 1e-9 * size))
            G = ext.surface_from_cvs(Gx["degree_u"], Gx["degree_v"], [tuple(q) for q in Gx["points"]],
                                     Gx["knots_u"], Gx["knots_v"], Gx["weights"] or None)
            where = []
            out, _ = _exact_move(body, p, G, r, tol, tight=True, where=where)
            if bool(out.is_manifold_solid()):
                break
            out, why = None, "the result is not a closed solid"
        except Exception as exc:
            out, why = None, str(exc)
    if out is None:
        raise RuntimeError(f"the face can't take that shape ({why})")
    # the walls round it are re-trimmed, but nothing else stops the face from
    # running through the rest of the body (a CV pushed through the floor)
    mid = cvnet.evaluate(net, [0.5 * (net["knots_u"][0] + net["knots_u"][-1])],
                         [0.5 * (net["knots_v"][0] + net["knots_v"][-1])])[0, 0]
    Fn = _face_at(out, mid)
    near = {f for e in Fn.edges() for f in e.faces()}
    lo_h, hi_h = X1.min(axis=0) - 10 * tol, X1.max(axis=0) + 10 * tol      # the face lies in its CVs' hull
    for f in out.faces():
        if f in near:
            continue
        E = np.array([e.point_at(t) for e in f.edges() for t in np.linspace(*e.parameter_range(), 5)], float)
        if len(E) and f.surface().is_planar() and (np.any(E.max(axis=0) < lo_h) or np.any(E.min(axis=0) > hi_h)):
            continue                              # a flat face wholly outside that box can't be hit
        hit = sm.intersect_faces(Fn, f)
        if any(len(x) for x in hit if isinstance(x, (list, tuple))):
            raise RuntimeError("the face would run through another face of the body")
    # (_exact_move checked it is not inside out: the volume isn't wanted here, it took 10-20 ms)
    kink, exact = None, False
    if sharp:
        out, kink, exact = _face_cvs_refillet(out, body, sharp, where, n0, size, mid,
                                              bool(job.get("exact_fillets", True)))
    save(to_local(out, job.get("xforms", {}).get(job.get("into"))), job["out"]["result"])
    return {"faces": out.face_count(), "fillets": len(sharp), "fillet_kink": kink, "fillets_exact": exact}


def _loop_polygon(loop, k=24):
    """Points along a face loop in its own order (each edge sampled k times)."""
    np = _np()
    out = []
    for e, fw in loop:
        t0, t1 = e.parameter_range()
        ts = np.linspace(t0, t1, k + 1)[:-1] if fw else np.linspace(t1, t0, k + 1)[:-1]
        out += [np.array(e.point_at(float(t)), float) for t in ts]
    return np.array(out)


def _moved_curve(c, d):
    deg, pts, U, w = _cv_tuple(ext.curve_cvs(c))
    return ext.curve_from_cvs(deg, [tuple(float(a + b) for a, b in zip(q, d)) for q in pts], U, w)


def _rigid_curve(c, M):
    """A free copy of curve c carried by the rigid motion M (its CVs moved:
    exact, rational curves too)."""
    deg, pts, U, w = _cv_tuple(ext.curve_cvs(c))
    return ext.curve_from_cvs(deg, [tuple(map(float, M(q))) for q in pts], U, w)


def _feature_turns(job):
    """[(axis point, unit axis, degrees)] of a Move Face job, in the order
    they apply: job['turns'], else the one job['angle'] about job['axis_point']
    / job['axis_dir']."""
    np = _np()
    out = []
    for O, z, ang in job.get("turns") or []:
        if abs(float(ang)) > 1e-9:
            z = np.asarray(z, float)
            out.append((np.asarray(O, float), z / np.linalg.norm(z), float(ang)))
    ang = float(job.get("angle", 0.0) or 0.0)
    if not out and abs(ang) > 1e-9:
        z = np.asarray(job["axis_dir"], float)
        out.append((np.asarray(job["axis_point"], float), z / np.linalg.norm(z), ang))
    return out


def _feature_motion(job, size):
    """The rigid motion M (points (..., 3) -> moved) of a Move Face job: its
    turns (_feature_turns) one after the other, then slid by job['vector'];
    None when it moves nothing."""
    np = _np()
    d = np.asarray(job.get("vector", (0.0, 0.0, 0.0)), float)
    turns = [(O, _rotation(z, np.radians(a))) for O, z, a in _feature_turns(job)]
    if np.linalg.norm(d) <= 1e-6 * size and not turns:
        return None

    def M(P):
        P = np.asarray(P, float)
        for O, R in turns:
            P = (P - O) @ R.T + O
        return P + d
    return M


def _fit_sphere_srf(G, size):
    """(centre, radius) when the surface is a sphere (a grid of it fits one
    within 1e-7 of the size), else None."""
    np = _np()
    (u0, u1), (v0, v1) = G.u_domain(), G.v_domain()
    P = np.array([G.evaluate(float(u), float(v)) for u in np.linspace(u0, u1, 13) for v in np.linspace(v0, v1, 13)],
                 float)
    m = P.mean(axis=0)
    q = P - m
    sol = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q * q).sum(axis=1), rcond=None)[0]
    c = sol[:3]
    r = float(np.sqrt(max(sol[3] + c @ c, 0.0)))
    if r <= 1e-9 * size or float(np.abs(np.linalg.norm(q - c, axis=1) - r).max()) > 1e-7 * max(size, r):
        return None
    return c + m, r


def _cut_curve(c, a, b):
    """The piece [a, b] of a free curve (exact)."""
    np = _np()
    from trimext import _cut, _make_curve
    d = ext.curve_cvs(c)
    p = int(d["degree"])
    P = np.array(d["points"], float)
    w = np.array(d["weights"], float) if d.get("weights") else np.ones(len(P))
    Q, U = _cut(list(np.c_[P * w[:, None], w]), [float(k) for k in d["knots"]], p, a, b)
    return _make_curve(Q, U, p)


def _fib_dirs(n):
    np = _np()
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    t = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.c_[r * np.cos(t), r * np.sin(t), z]


class _SeatTrim:
    """A face a Move Face feature sits in, trimmed again with some of its
    cycles (featregion.face_cycles), the feature's own moved by M.

    An open face: its outline and holes as loops. A face closed round (a
    cylinder's side, a sphere): the kernel trims it only with no loop across
    its seam or round a pole of its parameters but the rims that run round
    it, so the cycles are laid out in a frame -- the surface reseamed
    (exactly) where no hole is, a sphere first turned about its centre so its
    poles sit clear of every hole -- and the outline built by how many cycles
    run round that frame: two (a band: rim, seam, rim, seam back), one (a
    cap: rim, seam to the pole, back) or none (a whole sphere: the seam from
    pole to pole and back); every other cycle is a hole."""

    def __init__(self, S, rim_edges, M, size, tol, btol, rims_all=None):
        from featregion import face_cycles, pole_ends
        np = _np()
        self.S, self.M, self.tol, self.btol = S, M, tol, btol
        cycles, self.k = face_cycles(S)
        rims_all = rims_all or {}
        self.specs = []                          # (cycle, kind, role: mine | hole | outline)
        for c, kind in cycles:
            if all(e in rim_edges for e, _ in c):
                if kind not in ("inner", "pole"):
                    raise RuntimeError("the feature runs out to the edge of the face it sits in")
                role = "mine"
            elif kind == "inner" or (kind == "pole" and all(e in rims_all for e, _ in c)):
                role = "hole"
            else:
                role = "outline"
            self.specs.append((c, kind, role))
        self.combo, self.R, self.frac, self.pre = {}, None, 0.0, None
        if self.k is None:
            return
        self.pts = [M(_loop_polygon(c, 8)) if role == "mine" else _loop_polygon(c, 8) for c, _, role in self.specs]
        G = self._free()
        lo_, hi_ = (np.array(v, float) for v in S.bounding_box())
        self.size = float(np.linalg.norm(hi_ - lo_)) or size
        if self.k == 2:                          # closed both ways (a torus)
            wd = [(self._winds_uv(G, P, 0), self._winds_uv(G, P, 1)) for P in self.pts]
            if not any(a or b for a, b in wd):   # a whole torus: holes only, both seams moved clear
                self.poles, self.wind = [], [False] * len(self.specs)
                self.fracs = tuple(self._seam_frac(G, d, range(len(self.specs))) for d in (0, 1))
                return
            dirs = {0 if a else 1 for a, b in wd if a or b}
            if any(a and b for a, b in wd) or len(dirs) != 1:
                raise RuntimeError("the torus the feature sits in is cut in a way the move can't follow")
            d = dirs.pop()                       # a band round the tube (an elbow): its other seam into the cut-away part
            self.pre = (1 - d, self._outside_frac(G, 1 - d))
            self.k = d
            G = self._framed(reseam=False)
        self.poles = pole_ends(G, self.k)
        w = [self._winds_uv(G, P) for P in self.pts]
        if sum(w) <= 2 and self._clear_of_poles(G):
            self.wind = w
        else:
            sph = _fit_sphere_srf(G, size)
            if sph is None or len(self.poles) != 2:
                raise RuntimeError("the feature would run over a pole of the face it sits in")
            self._sphere_frame(G, *sph)
        # a seam clear of every cycle that does not run round the frame
        self.frac = self._seam_frac(self._framed(reseam=False), self.k,
                                    [i for i in range(len(self.specs)) if not self.wind[i]])

    def _outside_frac(self, G, e):
        """A share of direction e's domain whose whole iso lies outside the
        face (in the part a band of a torus was cut from)."""
        np = _np()
        lo, hi = (G.u_domain(), G.v_domain())[e]
        dlo, dhi = (G.u_domain(), G.v_domain())[1 - e]
        ts = np.linspace(lo, hi, 64, endpoint=False)
        out = []
        for t in ts:
            cl = [self.S.classify_uv(*((float(t), float(q)) if e == 0 else (float(q), float(t))))
                  for q in np.linspace(dlo, dhi, 9, endpoint=False)]
            out.append(all(c == "outside" for c in cl))
        if not any(out):
            raise RuntimeError("the torus band the feature sits in has no part cut away to put its seam in")
        best, run, start = None, 0, 0
        for i in range(2 * len(ts)):                 # the middle of the longest run (round the end)
            if out[i % len(ts)]:
                if run == 0:
                    start = i
                run += 1
                if best is None or run > best[0]:
                    best = (run, start)
            else:
                run = 0
        n, i0 = best
        n = min(n, len(ts))
        t = lo + ((i0 + (n - 1) / 2.0) % len(ts)) * (hi - lo) / len(ts)
        return float((t - lo) / (hi - lo))

    def _seam_frac(self, G, d, idx):
        """Where (a share of direction d's domain) to put G's seam in d so it
        crosses none of the cycles idx (as they will be)."""
        return self._seam_fracs(G, d, idx)[0]

    def _seam_fracs(self, G, d, idx):
        """_seam_frac's seam, then the others a quarter, half and three
        quarters round from it (and the eighths between) that cross none of
        the cycles idx either."""
        lo, hi = (G.u_domain(), G.v_domain())[d]
        P = hi - lo
        spans = []
        for i in idx:
            cs = [float((uv.y if d else uv.x)) for uv in
                  (sm.surface_closest_point(G, tuple(map(float, q)))[1][0] for q in self.pts[i])]
            un = [cs[0]]
            for x in cs[1:]:
                dd = (x - un[-1]) % P
                un.append(un[-1] + (dd - P if dd > P / 2 else dd))
            spans.append((min(un), max(un)))
        m = 0.02 * P

        def clear(t):
            return all((t - a + m) % P > (b - a) + 2 * m for a, b in spans)
        seam = lo
        if not clear(lo):
            cand = [(b + (a2 - b) % P / 2.0, (a2 - b) % P) for a, b in spans for a2, _ in spans]
            cand = [(t, g) for t, g in cand if clear(t)]
            if not cand:
                raise RuntimeError("the holes and features go all round the face they sit in")
            seam = max(cand, key=lambda x: x[1])[0]
        out = []
        for s in (0.0, 0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875):
            t = seam + s * P
            if s and not clear(t):
                continue
            frac = ((t - lo) % P) / P
            out.append(0.0 if frac > 1 - 1e-9 else frac)
        return out

    # -- the frame ----------------------------------------------------------------
    def _winds_uv(self, G, Q, d=None):
        np = _np()
        d = self.k if d is None else d
        lo, hi = (G.u_domain(), G.v_domain())[d]
        P = hi - lo
        cs = [float(uv.y if d else uv.x) for uv in
              (sm.surface_closest_point(G, tuple(map(float, q)))[1][0] for q in Q)]
        net = 0.0
        for a, b in zip(cs, cs[1:] + cs[:1]):
            d = (b - a) % P
            net += d - P if d > P / 2 else d
        return abs(net) > P / 2

    def _pole_points(self, G):
        lo, hi = (G.u_domain(), G.v_domain())[self.k]
        c = (lo + hi) / 2
        return [(G.evaluate(c, e) if self.k == 0 else G.evaluate(e, c)) for e in self.poles]

    def _clear_of_poles(self, G):
        np = _np()
        Q = np.vstack(self.pts)
        return all(float(np.linalg.norm(Q - np.array(p, float), axis=1).min()) > 0.02 * self.size
                   for p in self._pole_points(G))

    def _sphere_frame(self, G, O, r):
        """Turn the sphere about its centre so both poles sit clear of every
        cycle and at most two cycles run round its axis."""
        np = _np()
        p0, p1 = (np.array(p, float) for p in self._pole_points(G))
        a0 = (p1 - p0) / np.linalg.norm(p1 - p0)
        U = [(Q - O) / np.linalg.norm(Q - O, axis=1)[:, None] for Q in self.pts]
        best = None
        for d in np.vstack([a0[None], _fib_dirs(160)]):
            x = np.cross(d, [1.0, 0, 0]) if abs(d[0]) < 0.9 else np.cross(d, [0, 1.0, 0])
            x /= np.linalg.norm(x)
            y = np.cross(d, x)
            w = []
            for V in U:
                ang = np.arctan2(V @ y, V @ x)
                dd = (np.diff(np.r_[ang, ang[:1]]) + np.pi) % (2 * np.pi) - np.pi
                w.append(abs(float(dd.sum())) > np.pi)
            clear = min(float(np.arccos(np.clip(np.abs(V @ d), 0.0, 1.0).max())) for V in U)   # to the nearer pole
            if sum(w) <= 2 and (best is None or clear > best[0]):
                best = (clear, d, w)
        if best is None or best[0] < 0.02:
            raise RuntimeError("the feature would run over a pole of the face it sits in")
        _, d, w = best
        ax = np.cross(a0, d)
        s_, c_ = float(np.linalg.norm(ax)), float(a0 @ d)
        if s_ < 1e-12:
            if c_ > 0:
                Rm = np.eye(3)
            else:
                ax = np.cross(a0, [1.0, 0, 0]) if abs(a0[0]) < 0.9 else np.cross(a0, [0, 1.0, 0])
                Rm = _rotation(ax / np.linalg.norm(ax), np.pi)
        else:
            Rm = _rotation(ax / s_, np.arctan2(s_, c_))
        self.R = (np.asarray(O, float), Rm)
        self.wind = w

    def _free(self):
        return ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(self.S.surface())))

    def _framed(self, reseam=True):
        G = self._free()
        if self.pre is not None and self.pre[1] > 0.0:
            G = _reseamed(G, "uv"[self.pre[0]], self.pre[1])
        if self.R is not None:
            G = _rotated_surface(G, *self.R)
        if reseam and self.k == 2:
            for d, f in enumerate(self.fracs):
                if f > 0.0:
                    G = _reseamed(G, "uv"[d], f)
        elif reseam and self.k is not None and self.frac > 0.0:
            G = _reseamed(G, "uv"[self.k], self.frac)
        return G

    def _surface(self):
        return self._framed()

    # -- the loops ------------------------------------------------------------------
    def _curves(self, spec):
        from trimext import _edge_curve
        c, _, role = spec
        out = [_edge_curve(e, fw) for e, fw in c if e.length() > self.tol]
        return [_rigid_curve(x, self.M) for x in out] if role == "mine" else out

    def _rim_from(self, G, seam, spec):
        """(curves of a cycle running round the frame, from where it crosses
        the seam, that point)."""
        from trimext import _piece
        np = _np()
        curves = self._curves(spec)
        for j, c in enumerate(curves):
            try:
                pts, t1s, _ = sm.intersect_curves(c, seam)
            except Exception:
                continue
            if not pts:
                continue
            X = np.array(pts[0], float)
            _, t, _ = sm.curve_closest_point(c, tuple(map(float, X)))
            t0, t1 = c.parameter_range()
            t = min(max(float(t), t0), t1)
            out = []
            if abs(t1 - t) > 1e-9 * abs(t1 - t0):
                out.append(_cut_curve(c, t, t1))
            out += [ext.curve_from_cvs(*_cv_tuple(ext.curve_cvs(x))) for x in curves[j + 1:] + curves[:j]]
            if abs(t - t0) > 1e-9 * abs(t1 - t0):
                out.append(_cut_curve(c, t0, t))
            return [x for x in out if x.length() > self.tol], X
        raise RuntimeError("a rim round the face the feature sits in does not cross its seam")

    def _outline(self, G, form, W, combo):
        """The outline loop of a closed face in its frame."""
        from trimext import _iso_piece
        np = _np()
        rev = lambda cs: [_reversed_curve(x) for x in reversed(cs)]
        val = (G.u_domain(), G.v_domain())[self.k][0]
        olo, ohi = (G.u_domain(), G.v_domain())[1 - self.k]
        seam = _boundary_iso(G, self.k == 1, False)

        def q(X):
            a = sm.surface_closest_point(G, tuple(map(float, X)))[1][0]
            return float(a.y) if self.k == 0 else float(a.x)
        iso = lambda a, b: _iso_piece(G, self.k == 0, val, a, b)
        if form == "band":
            (r1, X1), (r2, X2) = (self._rim_from(G, seam, self.specs[i]) for i in W)
            r1 = rev(r1) if combo[0] else r1
            r2 = rev(r2) if combo[1] else r2
            return r1 + [iso(q(X1), q(X2))] + r2 + [iso(q(X2), q(X1))]
        if form == "cap":
            r1, X1 = self._rim_from(G, seam, self.specs[W[0]])
            r1 = rev(r1) if combo[0] else r1
            pole = ohi if combo[1] else olo
            return r1 + [iso(q(X1), pole), iso(pole, q(X1))]
        a, b = (ohi, olo) if combo[0] else (olo, ohi)        # a whole sphere: pole to pole and back
        return [iso(a, b), iso(b, a)]

    def face(self, which, area=None):
        """The face trimmed with the cycles which(spec) keeps (the outline
        always); area: the one it must come out with (it settles which way
        a closed face's outline runs)."""
        chosen = [i for i, sp in enumerate(self.specs) if sp[2] == "outline" or which(sp)]
        if self.k == 2:
            return self._torus_face(chosen, area)
        if self.k is None or (not self.poles and not any(self.wind[i] for i in chosen)):
            outer = next(i for i, sp in enumerate(self.specs) if sp[1] == "outer")
            loops = [self._curves(self.specs[outer])] + [self._curves(self.specs[i]) for i in chosen if i != outer]
            return self._trim(self._surface(), loops)
        W = [i for i in chosen if self.wind[i]]
        holes = [i for i in chosen if not self.wind[i]]
        form = {2: "band", 1: "cap", 0: "sphere"}.get(len(W))
        if form is None:
            raise RuntimeError("more than two rims run round the face the feature sits in")
        combos = [self.combo[form]] if form in self.combo else \
            ([(False, False), (False, True), (True, False), (True, True)] if form != "sphere" else [(False,), (True,)])
        # a cap (rim, seam to the pole and back): where its seam lies can settle which side of the
        # rim the kernel keeps (some builds keep only the far side with the seam here), so with an
        # area to meet and no combo meeting it, the seam moves round to the next place clear of
        # every hole; the one that works is kept for the face's later trims
        fracs = [self.frac]
        if form == "cap" and area is not None and form not in self.combo:
            fracs += [f for f in self._seam_fracs(self._framed(reseam=False), self.k,
                                                 [i for i in range(len(self.specs)) if not self.wind[i]])
                      if abs(f - self.frac) > 1e-9]
        err = None
        for frac in fracs:
            self.frac = frac
            for combo in combos:
                try:
                    G = self._surface()
                    loops = [self._outline(G, form, W, combo)] + [self._curves(self.specs[i]) for i in holes]
                    out = self._trim(self._surface(), loops)
                except Exception as exc:
                    err = exc
                    continue
                got = float(sum(f.area(1e-6) for f in out.faces()))
                if out.face_count() == 1 and (area is None or abs(got - area) <= 1e-4 * area + self.tol):
                    self.combo[form] = combo
                    return out
        self.frac = fracs[0]
        raise err or RuntimeError("the face the feature sits in does not trim again")

    def _torus_face(self, chosen, area):
        """A whole torus with holes: its outline the two seam circles, as the
        kernel gives it (A, B, A back, B back)."""
        rev = _reversed_curve
        orders = [self.combo["torus"]] if "torus" in self.combo else [0, 1, 2, 3]
        err = None
        for order in orders:
            try:
                G = self._surface()
                A, B = _boundary_iso(G, True, False), _boundary_iso(G, False, False)
                outline = [[A, B, rev(A), rev(B)], [B, A, rev(B), rev(A)], [rev(A), B, A, rev(B)],
                           [rev(B), A, B, rev(A)]][order]
                out = self._trim(self._surface(), [outline] + [self._curves(self.specs[i]) for i in chosen])
            except Exception as exc:
                err = exc
                continue
            got = float(sum(f.area(1e-6) for f in out.faces()))
            if out.face_count() == 1 and (area is None or abs(got - area) <= 1e-4 * area + self.tol):
                self.combo["torus"] = order
                return out
        raise err or RuntimeError("the torus the feature sits in does not trim again")

    def _trim(self, G, loops):
        return ext.trim_surface_with_3d_curves_tol(G, [len(l) for l in loops], [c for l in loops for c in l],
                                                  10 * self.tol, self.btol)


def _p3(p):
    np = _np()
    return np.array([p.x, p.y, p.z], float) if hasattr(p, "x") else np.array(p, float)


def _reseat_motion(job, seats):
    """(M, rotation (axis, degrees) or None, A, A2) of a Move Face on a free-form
    face: the frame at the anchor's foot on its seat (its point and outward
    normal) moved to the foot of anchor + vector; with follow, turned so the
    feature keeps square to the face."""
    np = _np()
    rs = job["reseat"]
    anchor = np.asarray(rs["anchor"], float)
    S0 = min(seats, key=lambda S: S.closest_point(tuple(map(float, anchor)))[1])
    G0 = S0.surface()
    A = _p3(sm.surface_closest_point(G0, tuple(map(float, anchor)))[0])
    A2 = _p3(sm.surface_closest_point(G0, tuple(map(float, A + np.asarray(rs["vector"], float))))[0])
    n0, n1 = _face_normal(S0, A), _face_normal(S0, A2)
    R, rot = np.eye(3), None
    ax = np.cross(n0, n1)
    if rs.get("follow", True) and np.linalg.norm(ax) > 1e-12:
        ang = float(np.arctan2(np.linalg.norm(ax), float(n0 @ n1)))
        R = _rotation(ax / np.linalg.norm(ax), ang)
        rot = (ax / np.linalg.norm(ax), float(np.degrees(ang)))
    return (lambda P: (np.asarray(P, float) - A) @ R.T + A2), rot, A, A2


def _profile_normal(region, rim_edges):
    """The normal of the flat profile a feature's walls were extruded from (with
    draft): the plane of a ruled wall's CV rows, else of a flat face of the
    feature away from its rims (a pocket's floor, a boss's top); None."""
    np = _np()
    for F in region:
        if not any(e in rim_edges for e in F.edges()) or F.surface().is_planar():
            continue
        rr = _ruled_rows(F.surface())
        if rr is None:
            return None
        P = rr[0][0]
        if len(P) < 3:
            continue
        c = P.mean(axis=0)
        _, sv, Vt = np.linalg.svd(P - c)
        if sv[-1] > 1e-7 * (sv[0] or 1.0):
            return None                           # a row that is not flat
        return Vt[2]
    for F in region:
        if F.surface().is_planar() and not any(e in rim_edges for e in F.edges()):
            return _face_normal(F, np.array(F.interior_point(), float))
    return None


def _ruled_tool(walls, rims, out, sides, emove, vmove, ext_d, tol, btol):
    """([new face or None per wall], [caps]) of a drafted feature's tool: each
    wall at a rim continued along its own rulings to the far plane of that rim
    (across the profile normal, past the face), its side lines run on to the
    plane, the rim replaced by the wall's edge on the plane (a line on a flat
    wall, an iso across the rulings on a ruled one); each rim's far edges
    closed by a flat cap."""
    np = _np()
    from trimext import _edge_curve, _iso_piece
    plane = {}                                    # rim id -> (unit outward normal, height)
    for S, (c, _, _) in rims:
        dv, ev = out[id(c)]
        P = _loop_polygon(c, 8)
        plane[id(c)] = (dv, float((P @ dv).max()) + ev)
    rim_of = {e: id(c) for S, (c, _, _) in rims for e, _ in c}
    v_rim = {}
    for S, (c, _, _) in rims:
        for e, _ in c:
            for v in e.vertices():
                v_rim[v] = id(c)

    def on_plane(a, b, key):
        """Where the line a -> b (on through) meets rim key's far plane."""
        n, h = plane[key]
        t = (h - float(a @ n)) / float((b - a) @ n)
        return a + t * (b - a)

    def side_far(e):
        a, b = np.array(e.start_vertex().point(), float), np.array(e.end_vertex().point(), float)
        A_, B_ = a, b
        if e.start_vertex() in v_rim:
            A_ = on_plane(b, a, v_rim[e.start_vertex()])
        if e.end_vertex() in v_rim:
            B_ = on_plane(a, b, v_rim[e.end_vertex()])
        return A_, B_
    far_pt = {}
    for e in sides:
        A_, B_ = side_far(e)
        if e.start_vertex() in v_rim:
            far_pt[e.start_vertex()] = A_
        if e.end_vertex() in v_rim:
            far_pt[e.end_vertex()] = B_
    for v, key in v_rim.items():                  # a rim vertex with no side edge (a rail split where a fillet's
        if v in far_pt:                           # seam met it): along the wall's own ruling through it
            continue
        q = np.array(v.point(), float)
        for F in walls:
            if v not in F.vertices() or F.surface().is_planar():
                continue
            Wx = _extended_surface(F.surface(), ext_d, tol)
            rr = _ruled_rows(Wx)
            if rr is None:
                continue
            uv = _uvxy(sm.surface_closest_point(Wx, tuple(map(float, q)))[1][0])
            (u0, u1), (v0, v1) = Wx.u_domain(), Wx.v_domain()
            if rr[1]:
                a_, b_ = Wx.evaluate(u0, uv[1]), Wx.evaluate(u1, uv[1])
            else:
                a_, b_ = Wx.evaluate(uv[0], v0), Wx.evaluate(uv[0], v1)
            far_pt[v] = on_plane(np.array(a_, float), np.array(b_, float), key)
            break
    built, far_pieces = [], {}
    for F in walls:
        if not any(e in emove or e in sides for e in F.edges()):
            built.append(None)
            continue
        Wx = _extended_surface(F.surface(), ext_d, tol)
        rr = None if F.surface().is_planar() else _ruled_rows(Wx)
        loops = []
        for loop in F.boundary_loops():
            cs = []
            for e, fw in loop:
                if e.length() <= 1e3 * tol and (e in emove or any(v in v_rim for v in e.vertices())):
                    continue                      # a sliver at a rail (where a fillet's seam met it)
                if e in emove:
                    key = rim_of[e]
                    va, vb = (e.start_vertex(), e.end_vertex()) if fw else (e.end_vertex(), e.start_vertex())
                    if va not in far_pt or vb not in far_pt:
                        raise RuntimeError("a rim of the feature has no straight side at its ends")
                    Pa, Pb = far_pt[va], far_pt[vb]
                    if rr is None:                # a flat wall: the line on the far plane
                        piece = ext.curve_from_cvs(1, [tuple(map(float, Pa)), tuple(map(float, Pb))],
                                                   [0.0, 0.0, 1.0, 1.0], None)
                    else:                         # a ruled wall: the iso across its rulings there
                        ruling_u = rr[1]
                        uva = _uvxy(sm.surface_closest_point(Wx, tuple(map(float, Pa)))[1][0])
                        uvb = _uvxy(sm.surface_closest_point(Wx, tuple(map(float, Pb)))[1][0])
                        val = uva[0] if ruling_u else uva[1]
                        qa, qb = (uva[1], uvb[1]) if ruling_u else (uva[0], uvb[0])
                        lo, hi = Wx.v_domain() if ruling_u else Wx.u_domain()
                        rim_c = _edge_curve(e, fw)
                        t0, t1 = rim_c.parameter_range()
                        Q = [_uvxy(sm.surface_closest_point(Wx, tuple(map(float, rim_c.evaluate(float(t)))))[1][0])
                             for t in np.linspace(t0, t1, 9)]
                        qs = [q[1] if ruling_u else q[0] for q in Q]
                        per = hi - lo                 # which way the rim runs across the rulings (wrapped: a
                        net = sum((b_ - a_ + per / 2) % per - per / 2 for a_, b_ in zip(qs, qs[1:]))   # seam alias)
                        up = net > 0
                        eps = 1e-9 * (hi - lo)
                        if np.linalg.norm(Pa - Pb) <= 1e3 * tol:      # a closed rim: all the way round
                            qa, qb = (lo, hi) if up else (hi, lo)
                        elif up and qb < qa:          # across the wall's own seam: its far side's alias
                            qa, qb = (lo, qb) if abs(qa - hi) <= eps else (qa, hi) if abs(qb - lo) <= eps else (qa, qb)
                        elif not up and qb > qa:
                            qa, qb = (hi, qb) if abs(qa - lo) <= eps else (qa, lo) if abs(qb - hi) <= eps else (qa, qb)
                        if (up and qb < qa) or (not up and qb > qa):  # still across: two pieces round the seam
                            ends = (hi, lo) if up else (lo, hi)
                            parts = [_iso_piece(Wx, ruling_u, val, qa, ends[0]), _iso_piece(Wx, ruling_u, val, ends[1], qb)]
                            piece = None
                        else:
                            parts = [_iso_piece(Wx, ruling_u, val, qa, qb)]
                            piece = parts[0]
                    if rr is None:
                        parts = [piece]
                    n, h = plane[key]
                    for pc_ in parts:
                        for t in np.linspace(*pc_.parameter_range(), 7):
                            if abs(float(np.array(pc_.evaluate(float(t)), float) @ n) - h) > 1e3 * tol:
                                raise RuntimeError("the feature's walls do not come from one flat profile: on a "
                                                   "free-form face it can't be continued past the face")
                        far_pieces.setdefault(key, []).append(pc_)
                        cs.append(ext.curve_from_cvs(*_cv_tuple(ext.curve_cvs(pc_))))
                elif e in sides:
                    A_, B_ = side_far(e)
                    A_, B_ = (A_, B_) if fw else (B_, A_)
                    cs.append(ext.curve_from_cvs(1, [tuple(map(float, A_)), tuple(map(float, B_))],
                                                 [0.0, 0.0, 1.0, 1.0], None))
                elif e.length() > tol:
                    cs.append(_edge_curve(e, fw))
            loops.append(cs)
        built.append(ext.trim_surface_with_3d_curves_tol(Wx, [len(l) for l in loops], [x for l in loops for x in l],
                                                         10 * tol, btol))
    caps = []
    for key, pieces in far_pieces.items():
        ch = _chain([ext.curve_from_cvs(*_cv_tuple(ext.curve_cvs(x))) for x in pieces], 1e3 * tol)
        if ch is None:
            raise RuntimeError("the feature's far outline does not close")
        caps.append(sm.create_planar_faces(ch))
    return built, caps


def _move_reseat(job, body, region, seats, rim_edges, rims_all, M, rot, A, A2, size, tol, btol):
    """Move Face on free-form seats: the feature as a closed tool -- its faces,
    the walls continued straight past each rim (their own rulings: an
    Extrude's walls), capped with the seat's patch inside the rim moved along
    -- carried rigidly, then cut from (a hole, a pocket) or joined to (a boss)
    the body with the feature filled in: the boolean meets the walls with the
    seat exactly, so the rim takes the face's shape where it lands."""
    np = _np()
    from trimext import _edge_curve
    faces = body.faces()
    fsize = float(np.linalg.norm(np.ptp(np.vstack([_loop_polygon([(e, True)], 6) for e in rim_edges]), axis=0)))
    # the rims, each with the seat it sits in
    sts = {S: _SeatTrim(S, rim_edges, M, size, tol, btol, rims_all) for S in seats}
    rims = [(S, sp) for S, st in sts.items() for sp in st.specs if sp[2] == "mine"]
    # a rim rounded into the seat (a fillet): the tool is the feature without it, its wall's rail
    # continued past the face like a rim; the sharp rim it lands with is filleted again (_refillet)
    fillets, r_fil, t_rims = _rim_fillets(region, seats, rim_edges, tol)
    t_region = [F for F in region if F not in fillets]
    t_rim_edges = {e for _, (c, _, _) in t_rims for e, _ in c} if fillets else rim_edges
    if not fillets:
        t_rims = rims
    qc = np.mean([np.array(f.interior_point(), float) for f in t_region], axis=0)
    # the walls' straight direction: their side edges (from a rim vertex out)
    rim_v = {}
    for S, (c, _, _) in t_rims:
        for e, _ in c:
            for v in e.vertices():
                rim_v[v] = (S, c)
    sides, d, rounded = [], None, False
    for F in t_region:
        for e in F.edges():
            if e in t_rim_edges or e in sides:
                continue
            ends = [v for v in e.vertices() if v in rim_v]
            if not ends or e.length() <= 1e3 * tol:   # (a sliver at a rail: no side)
                continue
            a, b = np.array(e.start_vertex().point(), float), np.array(e.end_vertex().point(), float)
            if abs(e.length() - float(np.linalg.norm(b - a))) > 1e-6 * max(e.length(), size):
                rounded = True                    # a curved side: the walls are no Extrude's
            sides.append(e)
    S_a = min(seats, key=lambda S: S.closest_point(tuple(map(float, A)))[1])
    n_anchor = _face_normal(S_a, A)
    adds = float((qc - A) @ n_anchor) > 0           # the feature stands out of the face: a boss
    if rounded or not sides:                      # rounded walls: the feature as the part of a closed shape
        rounded = True                            # (a ball) inside the face, that shape moved and cut again
        sides = []
    dirs = []
    for e in sides:
        a, b = np.array(e.start_vertex().point(), float), np.array(e.end_vertex().point(), float)
        dirs.append((b - a) / np.linalg.norm(b - a))
    d = (dirs[0] if all(np.linalg.norm(np.cross(u, dirs[0])) <= 1e-6 for u in dirs) else None) if dirs else n_anchor
    if d is not None and not rounded:                             # one way, but a curved wall must be an extrusion along it (a
        for F in t_region:                          # cone's single seam runs one way too)
            if F.surface().is_planar() or not any(e in t_rim_edges for e in F.edges()):
                continue
            rr = _ruled_rows(F.surface())
            if rr is None:
                d = None
                break
            D = (rr[0][1] - rr[0][0]).reshape(-1, 3)
            if float(np.linalg.norm(np.cross(D, d), axis=1).max()) > 1e-6 * float(np.linalg.norm(D, axis=1).max()):
                d = None
                break
    if fillets and not rounded:
        d = None                                  # (the rails are not on the face: no shifted face patch caps them)
    if d is None and not rounded:                 # drafted: the walls continue along their own rulings, to a far
        d = _profile_normal(t_region, t_rim_edges)    # plane across the profile they were extruded from
        if d is None:
            raise RuntimeError("the feature's walls do not come from one flat profile (an Extrude's, with or "
                               "without draft): on a free-form face it can't be continued past the face")
        if any(abs(float(u @ d)) < 0.1 for u in dirs):
            raise RuntimeError("the feature's walls run along its profile: it can't be continued past the face")
        drafted = True
    else:
        drafted = False
    # each rim: which way is out of the feature (away from its middle), and how far to go
    out = {}
    for S, (c, _, _) in t_rims:
        P = _loop_polygon(c, 8)
        pc = P.mean(axis=0)
        s_ = 1.0 if float((pc - qc) @ d) > 0 else -1.0
        G = S.surface()
        Pm = M(P)
        dev = max(float(sm.surface_closest_point(G, tuple(map(float, q)))[2]) for q in Pm)
        out[id(c)] = (s_ * d, 2.0 * dev + 0.25 * fsize)
    # where each moved rim lands: inside its seat, clear of its other holes
    for S, st in sts.items():
        mine = [sp for sp in st.specs if sp[2] == "mine"]
        if not mine:
            continue
        G = S.surface()
        Q = np.vstack([M(_loop_polygon(c, 8)) for c, _, _ in mine])
        Q = np.array([_p3(sm.surface_closest_point(G, tuple(map(float, q)))[0]) for q in Q], float)
        F0 = st.face(lambda sp: False).faces()[0]
        cls = lambda F, P: [F.classify_uv(*_uvxy(sm.surface_closest_point(F.surface(), tuple(map(float, q)))[1][0]))
                            for q in P]
        if any(c_ != "inside" for c_ in cls(F0, Q)):
            raise RuntimeError("the feature would leave the face it sits in (or touch its edge)")
        if any(sp[2] == "hole" for sp in st.specs):
            F1 = st.face(lambda sp: sp[2] != "mine").faces()[0]
            if any(c_ != "inside" for c_ in cls(F1, Q)):
                raise RuntimeError("the feature would run into another hole or feature in that face")
    idx = [i for i, f in enumerate(faces) if f in region]           # all the feature's faces
    if rounded:
        tool = _closed_tool(region)
        if tool is None:
            raise RuntimeError("the feature's walls are rounded into the face (a fillet) or not part of one closed "
                               "shape (a ball): on a free-form face only straight or drafted walls (an Extrude's) "
                               "or the part of a closed shape (a ball's dimple or bump) can move")
        op = sm.BooleanOp.UNION if adds else sm.BooleanOp.DIFFERENCE
        same = _reseat_finish(body, faces, idx, seats, sts, tool.copy(), op, tol)   # it must give the body back
        if same is None or abs(_vol(same) - _vol(body)) > 1e-4 * abs(_vol(body)) + tol:
            raise RuntimeError("the feature is not just the part of a closed shape (a ball) inside the face: "
                               "it can't be cut again where it lands")
        if rot is not None:
            sm.rotate(tool, tuple(map(float, A)), tuple(map(float, rot[0])), rot[1])
        tool = sm.translate(tool, tuple(map(float, A2 - A)))
        res = _reseat_finish(body, faces, idx, seats, sts, tool, op, tol)
        if res is None:
            raise RuntimeError("the feature would run into something where it lands")
        return res
    # the tool: walls continued straight past their t_rims, capped
    ext_d = 4.0 * max(e_ for _, e_ in out.values()) + 2.0 * fsize + 10 * tol   # past the far plane, a rim's slope too
    vmove = {}
    for S, (c, _, _) in t_rims:
        for e, _ in c:
            for v in e.vertices():
                vmove[v] = out[id(c)]
    emove = {e: out[id(c)] for S, (c, _, _) in t_rims for e, _ in c}
    idx_all, idx = idx, [i for i, f in enumerate(faces) if f in t_region]
    built = []
    if drafted:
        built, caps = _ruled_tool([faces[i] for i in idx], t_rims, out, sides, emove, vmove, ext_d, tol, btol)
    for F in ([] if drafted else [faces[i] for i in idx]):
        if not any(e in emove or e in sides for e in F.edges()):
            built.append(None)
            continue
        loops = []
        for loop in F.boundary_loops():               # in the loop's own order (a closed wall's seam form)
            cs = []
            for e, fw in loop:
                if e in emove:
                    dv, ev = emove[e]
                    cs.append(_moved_curve(_edge_curve(e, fw), ev * dv))
                elif e in sides:
                    a, b = np.array(e.start_vertex().point(), float), np.array(e.end_vertex().point(), float)
                    if e.start_vertex() in vmove:
                        a = a + vmove[e.start_vertex()][1] * vmove[e.start_vertex()][0]
                    if e.end_vertex() in vmove:
                        b = b + vmove[e.end_vertex()][1] * vmove[e.end_vertex()][0]
                    a, b = (a, b) if fw else (b, a)
                    cs.append(ext.curve_from_cvs(1, [tuple(map(float, a)), tuple(map(float, b))],
                                                 [0.0, 0.0, 1.0, 1.0], None))
                elif e.length() > tol:
                    cs.append(_edge_curve(e, fw))
            loops.append(cs)
        srf = _extended_surface(F.surface(), ext_d, tol)
        for lp in loops:                              # the continued wall must lie on its own surface
            for cv in lp:
                t0, t1 = cv.parameter_range()
                for t in np.linspace(t0, t1, 5):
                    if sm.surface_closest_point(srf, tuple(map(float, cv.evaluate(float(t)))))[2] > 1e3 * tol:
                        raise RuntimeError("the feature's walls are not straight (drafted or rounded): on a "
                                           "free-form face only a feature with straight walls (an Extrude's) "
                                           "can move")
        built.append(ext.trim_surface_with_3d_curves_tol(srf, [len(l) for l in loops], [x for l in loops for x in l],
                                                         10 * tol, btol))
    tool = body.copy()
    tf = tool.faces()
    redo = {i for i, nb in zip(idx, built) if nb is not None}
    ext.delete_faces(tool, [tf[i] for i in range(len(tf)) if i not in set(idx) or i in redo])
    for nb in built:
        if nb is not None:
            ext.append_brep(tool, nb)
    for S, (c, _, _) in ([] if drafted else t_rims):
        dv, ev = out[id(c)]
        G = ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(S.surface())))
        plug = ext.trim_surface_with_3d_curves_tol(G, [len(c)], [_edge_curve(e, fw) for e, fw in c], 10 * tol, btol)
        ext.append_brep(tool, sm.translate(plug, tuple(map(float, ev * dv))))
    for cap in (caps if drafted else []):
        ext.append_brep(tool, cap)
    tool = sm.stitch_advanced(tool, 10 * tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    if not tool.is_manifold_solid():
        raise RuntimeError("the feature does not close into a solid when continued past the face")
    if rot is not None:
        sm.rotate(tool, tuple(map(float, A)), tuple(map(float, rot[0])), rot[1])
    tool = sm.translate(tool, tuple(map(float, A2 - A)))
    if fillets:                                   # the sharp rim it lands with, rounded again
        res = _reseat_finish(body, faces, idx_all, seats, sts, tool,
                             sm.BooleanOp.UNION if adds else sm.BooleanOp.DIFFERENCE, tol, strict=True,
                             faces_out=body.face_count() - len(fillets))
        return _refillet(res, M, A2, t_region, seats, S_a, r_fil, body.face_count(), tol)
    res = _reseat_finish(body, faces, idx_all, seats, sts, tool,
                         sm.BooleanOp.UNION if adds else sm.BooleanOp.DIFFERENCE, tol, strict=True)
    return res


def _reseat_finish(body, faces, idx, seats, sts, tool, op, tol, strict=False, faces_out=None):
    """The body with the feature (faces idx) filled in -- each seat trimmed
    again without it -- combined with the tool by op; None (strict: raises)
    when the result is no solid with the body's face count."""
    np = _np()
    b = body.copy()
    bf = b.faces()
    gone = set(idx) | {i for i, f in enumerate(faces) if f in seats}
    keep_pt = next(np.array(bf[i].interior_point(), float) for i in range(len(bf)) if i not in gone)
    filled = [st.face(lambda sp: sp[2] != "mine") for st in sts.values()]
    ext.delete_faces(b, [bf[i] for i in gone])
    for nb in filled:
        ext.append_brep(b, nb)
    b = sm.stitch_advanced(b, 10 * tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    try:
        sm.unify_normals(b, _face_at(b, keep_pt), 100)
    except Exception:
        pass
    if not b.is_manifold_solid():
        raise RuntimeError("the face does not close up where the feature was")
    try:
        res = sm.boolean(b, tool, operation=op)
    except Exception as exc:
        if strict:
            raise RuntimeError(f"the feature does not go into the face where it lands ({exc})")
        return None
    if res is None or not res.is_manifold_solid():
        if strict:
            raise RuntimeError("the moved feature and the face do not close into a solid")
        return None
    want = body.face_count() if faces_out is None else faces_out
    if res.face_count() != want:
        if strict:
            raise RuntimeError("the feature would run into something where it lands (the faces came out "
                               f"{res.face_count()} instead of {want})")
        return None
    return res


def _rim_fillets(region, seats, rim_edges, tol):
    """(fillet faces, radius, [(seat, (rail cycle, 'inner', 'mine'))]) of a
    feature whose rim is rounded into its seat: the faces at the rim tangent
    to the seat along it, the radius across them (a circle through a rim
    point, the rail point facing it and the face between), the rails (their
    edges with the rest of the feature) as cycles. ([], 0, []) when none."""
    np = _np()
    fil = []
    for F in region:
        rim_e = [e for e in F.edges() if e in rim_edges]
        if not rim_e:
            continue
        S = next((g for e in rim_e for g in e.faces() if g in seats), None)
        if S is None:
            continue
        ok = True
        for e in rim_e:
            t0, t1 = e.parameter_range()
            for t in np.linspace(t0, t1, 5)[1:-1]:
                q = np.array(e.point_at(float(t)), float)
                if abs(float(_face_normal(F, q) @ _face_normal(S, q))) < 1 - 1e-4:
                    ok = False
        if ok:
            fil.append((F, S))
    if not fil:
        return [], 0.0, []
    fset = {F for F, _ in fil}
    rest = [F for F in region if F not in fset]
    if not rest:
        return [], 0.0, []
    rails, seat_of = [], {}
    for F, S in fil:
        for e in F.edges():
            if e not in rim_edges and e.length() > 1e3 * tol and any(g in rest for g in e.faces() if g != F):
                rails.append(e)
                seat_of[e] = S
    if not rails:
        return [], 0.0, []
    # the radius: a rim point, the rail point nearest it, the fillet between
    F, S = fil[0]
    e = next(x for x in F.edges() if x in rim_edges)
    t0, t1 = e.parameter_range()
    p = np.array(e.point_at(float((t0 + t1) / 2)), float)
    q = min((np.array(r.point_at(float(t)), float) for r in rails for t in np.linspace(*r.parameter_range(), 64)),
            key=lambda x: float(np.linalg.norm(x - p)))
    m = _p3(F.closest_point(tuple(map(float, (p + q) / 2)))[0])
    a_, b_ = p - m, q - m
    cr = np.cross(a_, b_)
    if np.linalg.norm(cr) < 1e-12:
        return [], 0.0, []
    r = float(np.linalg.norm(a_) * np.linalg.norm(b_) * np.linalg.norm(a_ - b_) / (2 * np.linalg.norm(cr)))
    # the rails as cycles (each fillet ring's)
    left, cycles = list(rails), []
    while left:
        cyc = [left.pop(0)]
        grew = True
        while grew:
            grew = False
            vs = {v for x in cyc for v in x.vertices()}
            for x in list(left):
                if any(v in vs for v in x.vertices()):
                    cyc.append(x)
                    left.remove(x)
                    grew = True
        cycles.append((seat_of[cyc[0]], ([(x, True) for x in cyc], "inner", "mine")))
    return [F for F, _ in fil], r, cycles


def _refillet(res, M, A2, t_region, seats, S_a, r, n_want, tol):
    """The moved feature's sharp rim (its walls' edges with the seat where it
    landed) filleted again with radius r; the result must have n_want faces."""
    np = _np()
    fs = res.faces()
    seat = _face_at(res, A2)
    walls = set()
    for F in t_region:
        q = M(np.array(F.interior_point(), float)[None])[0]
        walls.add(_face_at(res, q))
    edges = [e for e in res.edges() if seat in e.faces() and any(g in walls for g in e.faces() if g != seat)]
    if not edges:
        raise RuntimeError("the moved feature's rim to round again was not found")
    try:
        out = sm.fillet_edges(res, edges, radius=float(r))
    except Exception as exc:
        raise RuntimeError(f"the rim could not be rounded again where it lands (radius {r:.4g}: {exc})")
    if out is None or not out.is_manifold_solid() or out.face_count() != n_want:
        raise RuntimeError("the rim could not be rounded again where it lands")
    return out


def _closed_tool(region):
    """The closed solid a rounded feature is the part of: the natural faces
    of its surfaces when each closes on itself (a ball's sphere), joined; None
    when one does not."""
    keys, solids = set(), []
    for F in region:
        k = _surface_key(F.surface())
        if k in keys:
            continue
        keys.add(k)
        nb = ext.brep_from_surface(ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(F.surface()))))
        if not nb.is_manifold_solid():
            return None
        solids.append(nb)
    tool = solids[0]
    for nb in solids[1:]:
        try:
            tool = sm.boolean(tool, nb, operation=sm.BooleanOp.UNION)
        except Exception:
            return None
    return tool


def _move_notch(body, notch, d, size, tol):
    """A notch (featregion.notch_region: faces cut into the edge of the flat
    faces they sit in) slid by d along that edge: its faces translated, each
    host trimmed again with its rim edges moved and its own straight edges at
    the notch run on or cut back to meet them (a plate's front either side
    of the notch: one longer, one shorter). The hosts must be flat and the
    move along all of them; the volume and each host's area stay."""
    np = _np()
    from trimext import _edge_curve
    region, hosts, rims = notch
    if float(np.linalg.norm(d)) <= tol:
        raise RuntimeError("the move is 0")
    for H in hosts:
        if not H.surface().is_planar():
            raise RuntimeError("a notch slides only along flat faces (it is cut into a curved one here)")
        n = _face_normal(H, np.array(H.interior_point(), float))
        if abs(float(n @ d)) > 1e-6 * float(np.linalg.norm(d)):
            raise RuntimeError("a notch slides only along the edge it is cut into (the move leaves one of "
                               "the faces it cuts)")
    rim_v = {v for e in rims for v in e.vertices()}
    built = []
    for H in hosts:
        loops = []
        for loop in H.boundary_loops():
            cs = []
            for e, fw in loop:
                if e in rims:
                    cs.append(_moved_curve(_edge_curve(e, fw), d))
                    continue
                ends = [v for v in e.vertices() if v in rim_v]
                if not ends:
                    if e.length() > tol:
                        cs.append(_edge_curve(e, fw))
                    continue
                a, b = np.array(e.start_vertex().point(), float), np.array(e.end_vertex().point(), float)
                if abs(e.length() - float(np.linalg.norm(b - a))) > 1e-6 * size:
                    raise RuntimeError("an edge next to the notch is not straight: it can't run on with the move")
                u = (b - a) / np.linalg.norm(b - a)
                a2 = a + d if e.start_vertex() in rim_v else a
                b2 = b + d if e.end_vertex() in rim_v else b
                for q, q2 in ((a, a2), (b, b2)):
                    w = q2 - a
                    if float(np.linalg.norm(w - (w @ u) * u)) > 1e-6 * size:
                        raise RuntimeError("the notch's edge on that face does not run along the move: it can "
                                           "only slide along the edge it is cut into")
                if float((b2 - a2) @ u) <= 1e3 * tol:
                    raise RuntimeError("the notch would run past the end of the edge it is cut into")
                a2, b2 = (a2, b2) if fw else (b2, a2)
                cs.append(ext.curve_from_cvs(1, [tuple(map(float, a2)), tuple(map(float, b2))],
                                             [0.0, 0.0, 1.0, 1.0], None))
            loops.append(cs)
        nb = sm.create_planar_faces([c for l in loops for c in l])
        if nb.face_count() != 1:
            raise RuntimeError("the notch would run into another feature or past a corner of a face it cuts")
        built.append(nb)
    A0 = sum(float(H.area(1e-6)) for H in hosts)      # (the pieces either side of it trade area; all
    A1 = sum(float(f.area(1e-6)) for nb in built for f in nb.faces())   # together they keep it)
    if abs(A1 - A0) > 1e-4 * A0 + tol:
        raise RuntimeError("the notch would run into another feature or past a corner of a face it cuts")
    faces = body.faces()
    idx = [i for i, f in enumerate(faces) if f in region]
    sheet = body.copy()
    sf = sheet.faces()
    ext.delete_faces(sheet, [sf[i] for i in range(len(sf)) if i not in set(idx)])
    sheet = sm.translate(sheet, tuple(map(float, d)))
    gone = set(idx) | {i for i, f in enumerate(faces) if f in hosts}
    b = body.copy()
    bf = b.faces()
    keep = [np.array(bf[i].interior_point(), float) for i in range(len(bf)) if i not in gone]
    ext.delete_faces(b, [bf[i] for i in gone])
    for nb in built + [sheet]:
        ext.append_brep(b, nb)
    b = sm.stitch_advanced(b, 10 * tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    try:
        sm.unify_normals(b, _face_at(b, keep[0]), 100)
    except Exception:
        pass
    if not b.is_manifold_solid():
        raise RuntimeError("the moved notch and the faces it cuts do not close into a solid")
    V0, V1 = _vol(body), _vol(b)
    if abs(V1 - V0) > 1e-4 * abs(V0) + tol:
        raise RuntimeError(f"the move changed the volume ({V0:.6g} to {V1:.6g}): the notch runs into something")
    if b.face_count() != body.face_count():
        raise RuntimeError("the notch would run into something (the faces came out "
                           f"{b.face_count()} instead of {body.face_count()})")
    return b


def _arc_curve(C, n, p, q, ccw):
    """An exact (rational) arc about the centre C and unit normal n from p to
    q, counter-clockwise about n when ccw: degree 2, a span per quarter turn."""
    np = _np()
    C, n, p, q = (np.asarray(x, float) for x in (C, n, p, q))
    r = float(np.linalg.norm(p - C))
    x = (p - C) / r
    y = np.cross(n, x)
    ang = float(np.arctan2((q - C) @ y, (q - C) @ x))
    if ccw and ang <= 0:
        ang += 2 * np.pi
    if not ccw and ang >= 0:
        ang -= 2 * np.pi
    k = max(1, int(np.ceil(abs(ang) / (np.pi / 2) - 1e-9)))
    da = ang / k
    pts, w = [], []
    for i in range(k):
        a0, a1 = i * da, (i + 1) * da
        P0 = C + r * (np.cos(a0) * x + np.sin(a0) * y)
        am = (a0 + a1) / 2
        P1 = C + r / np.cos(da / 2) * (np.cos(am) * x + np.sin(am) * y)
        if i == 0:
            pts.append(P0); w.append(1.0)
        pts += [P1, C + r * (np.cos(a1) * x + np.sin(a1) * y)]
        w += [float(np.cos(da / 2)), 1.0]
    U = [0.0] * 3 + [float(j) for j in range(1, k) for _ in range(2)] + [float(k)] * 3
    return ext.curve_from_cvs(2, [tuple(map(float, P)) for P in pts], U, w)


def _fit_circle3(P):
    """(centre, unit normal, radius) of points on a circle, else None."""
    np = _np()
    P = np.asarray(P, float)
    c = P.mean(axis=0)
    _, sv, Vt = np.linalg.svd(P - c)
    if sv[-1] > 1e-7 * (sv[0] or 1.0):
        return None
    n = Vt[2]
    x, y = Vt[0], Vt[1]
    Q = np.c_[(P - c) @ x, (P - c) @ y]
    A = np.c_[2 * Q, np.ones(len(Q))]
    sol = np.linalg.lstsq(A, (Q * Q).sum(axis=1), rcond=None)[0]
    r = float(np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0.0)))
    C = c + sol[0] * x + sol[1] * y
    if float(np.abs(np.linalg.norm(P - C, axis=1) - r).max()) > 1e-7 * max(r, 1.0):
        return None
    return C, n, r


def _move_notch_recut(body, notch, M, turns, d, size, tol):
    """A notch moved by a rigid motion that keeps every face it cuts in place
    (a slot in a disc's rim or a tube's end turned about the axis): the
    notch's opening on each of those faces closed by a patch of the face's
    own surface (the edges between the faces bridged across the gap, along
    their line or circle); the notch with its patches is the tool, the body
    with them the notch filled in; the tool moved and cut from the filled
    body, the faces left split on one surface merged again. Volume and face
    count stay."""
    np = _np()
    from trimext import brep_tol
    region, hosts, rims = notch
    btol = brep_tol(1e-5, size)
    host_of = {}
    for e in rims:
        H = next(g for g in e.faces() if g in hosts)
        host_of[e] = H
        P = _loop_polygon([(e, True)], 8)
        G = H.surface()
        before = max(float(sm.surface_closest_point(G, tuple(map(float, q)))[2]) for q in P)
        after = max(float(sm.surface_closest_point(G, tuple(map(float, q)))[2]) for q in M(P))
        if after > before + max(btol, 1e-5 * size):
            raise RuntimeError("the move takes the notch off a face it is cut into: a notch in a round edge only "
                               "turns about its axis")
    # the faces it cuts, by surface (a plane or a disc's side split in two count once)
    def skey(H):
        if H.surface().is_planar():
            n_ = _face_normal(H, np.array(H.interior_point(), float))
            o_ = float(n_ @ np.array(H.interior_point(), float))
            return ("plane",) + tuple(np.round(np.r_[n_, o_ / size], 6))
        return _surface_key(H.surface())
    group = {H: skey(H) for H in hosts}
    rim_v = {v for e in rims for v in e.vertices()}
    # the edges between two faces it cuts that end at the notch: bridged across its gap
    dangling = {}
    for H in hosts:
        for e in H.edges():
            if e in rims:
                continue
            fs = [g for g in e.faces() if g != H and g in hosts]
            if not fs or group[fs[0]] == group[H]:
                continue
            pair = tuple(sorted([group[H], group[fs[0]]], key=repr))
            for v in e.vertices():
                if v in rim_v:
                    dangling.setdefault(pair, {})[v] = e
    bridges = {}
    for pair, ends in dangling.items():
        if len(ends) != 2:
            raise RuntimeError("the notch's gap in an edge does not bridge (it meets that edge more than twice)")
        (v1, e1), (v2, e2) = ends.items()
        p1, p2 = np.array(v1.point(), float), np.array(v2.point(), float)
        a, b = np.array(e1.start_vertex().point(), float), np.array(e1.end_vertex().point(), float)
        if abs(e1.length() - float(np.linalg.norm(b - a))) <= 1e-6 * size:
            c = ext.curve_from_cvs(1, [tuple(map(float, p1)), tuple(map(float, p2))], [0.0, 0.0, 1.0, 1.0], None)
        else:
            S1 = np.vstack([_loop_polygon([(e1, True)], 12), _loop_polygon([(e2, True)], 12)])
            ci = _fit_circle3(S1)
            if ci is None:
                raise RuntimeError("an edge the notch cuts is neither straight nor round: it can't be bridged")
            C, n_, r_ = ci
            t0, t1 = e1.parameter_range()
            mid = np.array(e1.point_at(float((t0 + t1) / 2)), float)
            x_ = (p1 - C) / np.linalg.norm(p1 - C)
            y_ = np.cross(n_, x_)
            am = float(np.arctan2((mid - C) @ y_, (mid - C) @ x_))
            c = _arc_curve(C, n_, p1, p2, ccw=am < 0)    # the way round that is not the edge's own
        bridges[pair] = c
    # a patch of each surface over the notch's opening
    patches = []
    for key in set(group.values()):
        Hs = [H for H in hosts if group[H] == key]
        cs = [_edge_copy(e) for e in rims if host_of[e] in Hs]
        cs += [ext.curve_from_cvs(*_cv_tuple(ext.curve_cvs(c))) for pair, c in bridges.items() if key in pair]
        ch = _chain(cs, 1e3 * tol)
        if ch is None:
            raise RuntimeError("the notch's opening in a face it cuts does not close")
        H = Hs[0]
        G = ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(H.surface())))
        made = None
        for variant in (None, "u", "v"):
            try:
                Gv = G if variant is None else _reseamed(ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(H.surface()))),
                                                          variant, 0.5)
                made = ext.trim_surface_with_3d_curves_tol(Gv, [len(ch)], [ext.curve_from_cvs(*_cv_tuple(ext.curve_cvs(x)))
                                                                          for x in ch], 10 * tol, btol)
                break
            except Exception:
                continue
        if made is None:
            raise RuntimeError("the notch's opening in a face it cuts could not be closed")
        patches.append(made)
    faces = body.faces()
    idx = [i for i, f in enumerate(faces) if f in region]
    tool = body.copy()
    tf = tool.faces()
    ext.delete_faces(tool, [tf[i] for i in range(len(tf)) if i not in set(idx)])
    filled = body.copy()
    ff = filled.faces()
    keep = np.array(ff[next(i for i in range(len(ff)) if i not in set(idx))].interior_point(), float)
    ext.delete_faces(filled, [ff[i] for i in idx])
    for pt in patches:
        ext.append_brep(tool, pt.copy())
        ext.append_brep(filled, pt.copy())
    tool = sm.stitch_advanced(tool, 10 * tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    filled = sm.stitch_advanced(filled, 10 * tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    try:
        sm.unify_normals(filled, _face_at(filled, keep), 100)
    except Exception:
        pass
    if not tool.is_manifold_solid() or not filled.is_manifold_solid():
        raise RuntimeError("the notch's opening could not be closed into a solid")
    for O, z, a in turns:
        sm.rotate(tool, tuple(map(float, O)), tuple(map(float, z)), a)
    if float(np.linalg.norm(d)) > 0:
        tool = sm.translate(tool, tuple(map(float, d)))
    try:
        res = sm.boolean(filled, tool, operation=sm.BooleanOp.DIFFERENCE)
    except Exception as exc:
        raise RuntimeError(f"the notch could not be cut where it lands ({exc})")
    if res is None:
        raise RuntimeError("the notch could not be cut where it lands")
    res = heal_cut_seams(res, body, skip_edges=rims)   # (the patches meet their faces along the old rims)
    try:
        sm.unify_normals(res, _face_at(res, keep), 100)
    except Exception:
        pass
    if not res.is_manifold_solid():
        raise RuntimeError("the moved notch and the faces it cuts do not close into a solid")
    V0, V1 = _vol(body), _vol(res)
    if abs(V1 - V0) > 1e-4 * abs(V0) + tol:
        raise RuntimeError(f"the move changed the volume ({V0:.6g} to {V1:.6g}): the notch runs into something")
    if res.face_count() != body.face_count():
        raise RuntimeError("the notch would run into something (the faces came out "
                           f"{res.face_count()} instead of {body.face_count()})")
    return res


def job_move_face(job):
    """Move Face (world space): the feature holding the faces at
    job['face_pts'] -- the faces enclosed by an inner loop of the face(s) it
    sits in (featregion: a hole, pocket, boss, slot, letter) -- carried along
    those seat faces by a rigid motion: turned about axes (job['turns']:
    [[point, direction, degrees], ...] in order, or one job['angle'] about
    job['axis_point'] / job['axis_dir']), then slid by job['vector']. The
    feature moves rigidly, each seat keeps its surface and is trimmed again
    with that loop moved: exact, the volume stays. The motion must carry the
    feature's rim along every seat's surface (a flat face: any slide in it; a
    cylinder: a turn about and a slide along its axis; a surface of
    revolution (a cone, a torus): a turn about its axis; a sphere: any turn
    about its centre);
    the moved loop must stay inside its
    seat, clear of its other holes. Written in the local space of
    job['into']."""
    np = _np()
    from featregion import feature_region
    from trimext import brep_tol
    body = world_brep(job, "target")
    if not bool(body.is_manifold_solid()):
        raise RuntimeError("Move Face needs a closed solid (all edges shared by two faces)")
    lo, hi = (np.array(v, float) for v in body.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    tol = 1e-6 * size
    reseat = job.get("reseat")
    M = _feature_motion(job, size) if not reseat else None
    if M is None and not reseat:
        raise RuntimeError("the move is 0")
    faces = body.faces()
    start = {_face_at(body, p) for p in job["face_pts"]}
    from featregion import rims as _rims
    rims_all = _rims(body)
    reg = feature_region(body, start, rims_all)
    if reg is None:
        from featregion import notch_region
        nr = notch_region(body, start)
        if nr is not None and not reseat:      # a notch: slid along its edge, or turned about its faces' axis
            if not _feature_turns(job) and all(H.surface().is_planar() for H in nr[1]):
                b = _move_notch(body, nr, np.asarray(job.get("vector", (0.0, 0.0, 0.0)), float), size, tol)
            else:
                M = _feature_motion(job, size)
                if M is None:
                    raise RuntimeError("the move is 0")
                b = _move_notch_recut(body, nr, M, _feature_turns(job),
                                      np.asarray(job.get("vector", (0.0, 0.0, 0.0)), float), size, tol)
            save(to_local(b, job.get("xforms", {}).get(job.get("into"))), job["out"]["result"])
            return {"faces": b.face_count(), "volume": _volume(b, 1e-3), "feature": len(nr[0]),
                    "seats": len(nr[1]), "notch": True}
        raise RuntimeError("the face is not part of a feature sitting inside a face (a hole, pocket, boss "
                           "or slot) or cut into its edge (a notch): Push / Pull or Rotate Face move a face "
                           "of the body itself")
    region, seats, rim_edges = reg
    btol = brep_tol(1e-5, size)
    if reseat:                                    # a free-form face: carried by frames, the rim cut anew
        if float(np.linalg.norm(np.asarray(reseat["vector"], float))) <= tol:
            raise RuntimeError("the move is 0")
        M, rot, A, A2 = _reseat_motion(job, seats)
        b = _move_reseat(job, body, region, seats, rim_edges, rims_all, M, rot, A, A2, size, tol, btol)
        save(to_local(b, job.get("xforms", {}).get(job.get("into"))), job["out"]["result"])
        return {"faces": b.face_count(), "volume": _volume(b, 1e-3), "feature": len(region),
                "seats": len(seats), "turned": rot[1] if rot else 0.0}

    def free_surface(S):
        return ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(S.surface())))

    def off_surface(G, P):
        return max(float(sm.surface_closest_point(G, tuple(map(float, q)))[2]) for q in P)

    def classes(F, P):
        G = F.surface()
        out = []
        for q in P:
            uvs = sm.surface_closest_point(G, tuple(map(float, q)))[1]
            out.append(F.classify_uv(float(uvs[0].x), float(uvs[0].y)) if uvs else "outside")
        return out

    # the seats again, their loops round the feature moved
    built = []
    for S in seats:
        G = free_surface(S)
        st = _SeatTrim(S, rim_edges, M, size, tol, btol, rims_all)
        mine_specs = [sp for sp in st.specs if sp[2] == "mine"]
        others = [sp for sp in st.specs if sp[2] == "hole"]
        for c, _, _ in mine_specs:
            P = _loop_polygon(c, 12)
            if off_surface(G, M(P)) > off_surface(G, P) + max(btol, 1e-5 * size):
                raise RuntimeError("the move takes the feature off the face it sits in: slide it along "
                                   "a flat face, slide or turn it about a cylinder's axis, turn or tilt it "
                                   "on a sphere, turn it about a cone's or a torus's axis (Push / Pull "
                                   "lifts or sinks a face)")
        A0 = float(S.area(1e-6))
        try:
            nb = st.face(lambda sp: True, area=A0)
        except Exception:
            nb = None
        # the moved loops inside the seat with the feature filled in, clear of its other holes
        Q = np.vstack([M(_loop_polygon(c, 8)) for c, _, _ in mine_specs])
        if any(c != "inside" for c in classes(st.face(lambda sp: False).faces()[0], Q)):
            raise RuntimeError("the feature would leave the face it sits in (or touch its edge)")
        if others:
            hit = any(c != "inside" for c in classes(st.face(lambda sp: sp[2] != "mine").faces()[0], Q))
            if not hit:                              # another hole swallowed by the moved feature
                T = st.face(lambda sp: sp[2] == "mine").faces()[0]
                hit = any(c == "outside" for c in
                          classes(T, np.vstack([_loop_polygon(c, 8) for c, _, _ in others])))
            if hit:
                raise RuntimeError("the feature would run into another hole or feature in that face")
        if nb is None:
            raise RuntimeError("the face the feature sits in does not trim again round the moved feature")
        A1 = float(sum(f.area(1e-6) for f in nb.faces()))
        if nb.face_count() != 1 or abs(A1 - A0) > 1e-4 * A0 + tol:
            raise RuntimeError("the feature would run into another hole or feature in that face")
        built.append(nb)
    # the feature's faces, moved
    idx = [i for i, f in enumerate(faces) if f in region]
    sheet = body.copy()
    sf = sheet.faces()
    ext.delete_faces(sheet, [sf[i] for i in range(len(sf)) if i not in set(idx)])
    for O, z, ang in _feature_turns(job):
        sm.rotate(sheet, tuple(map(float, O)), tuple(map(float, z)), ang)
    d = np.asarray(job.get("vector", (0.0, 0.0, 0.0)), float)
    if np.linalg.norm(d) > 0:
        sheet = sm.translate(sheet, tuple(map(float, d)))
    gone = set(idx) | {i for i, f in enumerate(faces) if f in seats}
    b = body.copy()
    bf = b.faces()
    keep_pts = [np.array(bf[i].interior_point(), float) for i in range(len(bf)) if i not in gone]
    ext.delete_faces(b, [bf[i] for i in gone])
    for nb in built + [sheet]:
        ext.append_brep(b, nb)
    b = sm.stitch_advanced(b, 10 * tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    try:
        sm.unify_normals(b, _face_at(b, keep_pts[0]), 100)
    except Exception:
        pass
    if not b.is_manifold_solid():
        raise RuntimeError("the moved feature and its face do not close into a solid")
    V0, V1 = _vol(body), _vol(b)
    if abs(V1 - V0) > 1e-4 * abs(V0) + tol:
        raise RuntimeError(f"the move changed the volume ({V0:.6g} to {V1:.6g}): the feature runs into "
                           "something")
    save(to_local(b, job.get("xforms", {}).get(job.get("into"))), job["out"]["result"])
    return {"faces": b.face_count(), "volume": _volume(b, 1e-3), "feature": len(region), "seats": len(seats)}


def job_boolean(job):
    """Union / difference / intersection of closed solids (world space): the
    target job['order'][0] combined with each tool in turn. Written in the local
    space of job['into']."""
    keys = job["order"]
    opname = job["operation"]
    op = {"UNION": sm.BooleanOp.UNION, "DIFFERENCE": sm.BooleanOp.DIFFERENCE,
          "INTERSECTION": sm.BooleanOp.INTERSECTION}[opname]
    breps = [world_brep(job, k) for k in keys]
    names = job.get("names", {})
    for k, b in zip(keys, breps):
        try:
            solid = bool(b.is_manifold_solid())
        except Exception:
            solid = False
        if not solid:
            raise RuntimeError(f"{names.get(k, k)} is not a closed solid -- Join its surfaces into a "
                               "closed body first (all edges shared by two faces)")
    res = breps[0]
    for k, b in zip(keys[1:], breps[1:]):
        try:
            out = sm.boolean(res, b, operation=op)
        except Exception as exc:
            raise RuntimeError(f"the boolean with {names.get(k, k)} failed ({exc})")
        if out is None or out.face_count() == 0:
            if opname == "INTERSECTION":
                raise RuntimeError(f"nothing left: {names.get(k, k)} does not overlap the body")
            if opname == "DIFFERENCE":
                raise RuntimeError(f"nothing left: {names.get(k, k)} encloses the whole body")
            raise RuntimeError(f"the boolean with {names.get(k, k)} gave an empty result")
        res = out
    # the trim curves in the faces' (u, v) that the boolean left out of the result's edges, before the save. The
    # volume makes them too, but takes up to ten times as long, and only the message without history shows it.
    volume = 0.0
    try:
        if job.get("volume", True):
            volume = abs(float(res.volume(REPORT_ACC)))
        else:
            _fill_trims(res, res.faces())
    except Exception:
        pass
    save(to_local(res, job.get("xforms", {}).get(job.get("into"))), job["out"]["result"])
    return {"faces": res.face_count(), "volume": volume}


def _seg_dist(P, pts):
    """Distance of each point of pts to the polyline P."""
    np = _np()
    if len(P) < 2:
        return np.full(len(pts), np.inf)
    A, S = P[:-1], P[1:] - P[:-1]
    ss = np.maximum(np.einsum("ij,ij->i", S, S), 1e-300)
    out = []
    for q in pts:
        t = np.clip(np.einsum("ij,ij->i", q - A, S) / ss, 0.0, 1.0)
        out.append(float(np.min(np.linalg.norm(A + S * t[:, None] - q, axis=1))))
    return np.array(out)


def job_boundary_fill(job):
    """Boundary fill (Rhino's CreateSolid): the closed solid the selected
    surfaces enclose. Every surface is split along the others; pieces with an
    edge that no piece of another surface shares (overhangs, the parts outside
    the enclosure) are dropped until none is left; the rest is stitched into a
    solid. World space in; local space of job['into'] out."""
    np = _np()
    keys = job["order"]
    names = job.get("names", {})
    worlds = {k: world_brep(job, k) for k in keys}
    lo = np.min([np.array(worlds[k].bounding_box()[0], float) for k in keys], axis=0)
    hi = np.max([np.array(worlds[k].bounding_box()[1], float) for k in keys], axis=0)
    size = float(np.linalg.norm(hi - lo)) or 1.0
    tol = 1e-4 * size

    pieces = []                                   # (source index, brep)
    for i, k in enumerate(keys):
        sub = {"breps": dict(job["breps"], target=job["breps"][k]),
               "xforms": dict(job.get("xforms", {}), target=job.get("xforms", {}).get(k)),
               "ref_point": [float(x) for x in worlds[k].bounding_box()[0]]}
        cutters = []
        for j, other in enumerate(keys):
            if j == i:
                continue
            c = SurfaceCutter(sub, other)
            try:              # keep only surfaces that really cut this one
                n0 = worlds[k].face_count()
                cut = c.split(world_brep(job, k), None)
                if cut is not None and cut.face_count() > n0:
                    cutters.append(c)
            except Exception:
                pass
        if not cutters:
            raise RuntimeError(f"{names.get(k, k)} does not cross any other selected surface")
        b, faces, groups, _, _ = _regions(sub, cutters)
        for g in groups:
            part = b.copy()
            drop = [f for fi, f in enumerate(part.faces()) if fi not in set(g)]
            if drop:
                ext.delete_faces(part, drop)
            pieces.append((i, part))

    # each piece's open edges, as polylines
    def key(e):
        m = _edge_mid(e)
        return None if m is None else tuple(round(float(v) / tol) for v in m)

    def open_edges(part):
        # a seam (a closed face meeting itself) is used twice by its face's loop
        seams = set()
        for f in part.faces():
            seen = set()
            for loop in f.boundary_loops():
                for e, _ in loop:
                    kk = key(e)
                    if kk in seen:
                        seams.add(kk)
                    seen.add(kk)
        out = []
        for e in part.edges():
            if len(e.faces()) < 2 and key(e) not in seams:
                P = np.array(_edge_poly(e, 24), float)
                if len(P) >= 2:
                    out.append(P)
        return out
    edges = [open_edges(part) for _, part in pieces]
    alive = set(range(len(pieces)))
    while True:
        drop = set()
        for a in alive:
            src = pieces[a][0]
            for ei, P in enumerate(edges[a]):
                probe = P[1:-1:3] if len(P) > 4 else P
                covered = False
                # a seam: another open edge of the same piece lies on it
                for ej, Q in enumerate(edges[a]):
                    if ej != ei and (_seg_dist(Q, probe) <= tol).all():
                        covered = True
                        break
                if not covered:
                    for b_ in alive:
                        if b_ == a or pieces[b_][0] == src:
                            continue
                        if any((_seg_dist(Q, probe) <= tol).all() for Q in edges[b_]):
                            covered = True
                            break
                if not covered:
                    drop.add(a)
                    break
        if not drop:
            break
        alive -= drop
    if len({pieces[a][0] for a in alive}) < 2:
        raise RuntimeError("the surfaces do not enclose a volume (every piece has an open edge) -- "
                           "extend them so that they cross each other all round")
    parts = [pieces[a][1] for a in sorted(alive)]
    merged = sm.merge_breps(parts, operation=sm.BooleanOp.MERGE) if len(parts) > 1 else parts[0]
    res = sm.stitch_advanced(merged, tol, squeeze_small_edges=False, making_manifold_solid=True)
    b = res[0]
    try:
        solid = bool(b.is_manifold_solid())
    except Exception:
        solid = False
    if not solid:
        n_open = sum(1 for e in b.edges() if len(e.faces()) < 2)
        n_multi = sum(1 for e in b.edges() if len(e.faces()) > 2)
        if n_multi:
            raise RuntimeError("the surfaces enclose more than one volume -- select only the surfaces "
                               "around the one you want")
        raise RuntimeError(f"the pieces do not close up ({n_open} open edges)")
    try:
        sm.unify_normals(b, _widest(b), 100)
    except Exception:
        pass
    volume = 0.0
    try:
        h = sm.heal_brep(b)
        v = h.volume(REPORT_ACC) if h is not None else 0.0
        if h is not None and abs(v) > 0:
            b, volume = h, abs(v)
    except Exception:
        pass
    save(to_local(b, job.get("xforms", {}).get(job.get("into"))), job["out"]["result"])
    return {"faces": b.face_count(), "volume": volume, "pieces": len(pieces), "kept": len(alive)}


def job_unjoin(job):
    """One brep per face (local space of the source object)."""
    b = load(job["breps"]["target"])
    n = b.face_count()
    if n < 2:
        raise RuntimeError("this object has a single face -- nothing to unjoin")
    areas = []
    for i in range(n):
        part = b.copy()
        pf = part.faces()
        ext.delete_faces(part, [f for j, f in enumerate(pf) if j != i])
        save(part, os.path.join(job["out_dir"], f"out_face{i}.sm"))
        if job.get("areas", True):
            areas.append(part.area())
    return {"faces": n, "areas": areas}


# ---------------------------------------------------------------------------
# Edge fillet by chord: exact sections (secfillet.py) where the kernel's one
# radius per edge cannot keep the rails the chord apart
# ---------------------------------------------------------------------------

class _EdgeCurve:
    """An edge as a curve over its own range (for secfillet's crossing)."""

    def __init__(self, e):
        self.e = e

    def parameter_range(self):
        return self.e.parameter_range()

    def evaluate(self, t):
        return self.e.point_at(t)


def _face_key(f):
    q = f.interior_point()
    q = (q.x, q.y, q.z) if hasattr(q, "x") else tuple(q)
    return tuple(round(float(x), 7) for x in q)


def _surface_copy(s):
    d = ext.surface_cvs(s)
    return ext.surface_from_cvs(d["degree_u"], d["degree_v"], [tuple(p) for p in d["points"]],
                                list(d["knots_u"]), list(d["knots_v"]), d.get("weights") or None)


def _surface_extended(s, distance):
    """A copy of s carried on naturally by distance past each open edge (a
    closed direction is left alone)."""
    out = _surface_copy(s)
    for edge, direction in (("U0", "u"), ("U1", "u"), ("V0", "v"), ("V1", "v")):
        if _is_closed(out, direction):
            continue
        try:
            out = ext.surface_from_cvs(*extend_grid(ext.surface_cvs(out), edge, distance))
        except Exception:
            pass
    return out


def _surface_continued(s, dist, tol):
    """A copy of s continued as the same polynomial about dist past each side,
    its parameters kept (cvnet.extend moves only the end knots), so a face's
    trims in (u, v) stay where they were. None for a surface closed round
    (or one that can't be continued)."""
    import cvnet
    try:
        if any(_closed_dirs(s, tol)):
            return None
        d = ext.surface_cvs(s)
        net = {k: d[k] for k in ("degree_u", "degree_v", "count_u", "count_v", "knots_u", "knots_v")}
        net["points"] = [list(map(float, q)) for q in d["points"]]
        net["weights"] = list(d.get("weights") or [])
        x = cvnet.extend(net, dist, 1e-2 * tol)
        return ext.surface_from_cvs(x["degree_u"], x["degree_v"], [tuple(q) for q in x["points"]],
                                    [float(k) for k in x["knots_u"]], [float(k) for k in x["knots_v"]],
                                    x["weights"] or None)
    except Exception:
        return None


def _fillet_on_continued(before, edge_mids, call, dists, tol):
    """The kernel's edge fillet fails (SM_ERR 1001 / 1007) where the faces
    round a fillet's ends stop exactly at the picked edge's vertices: the ball
    has to roll a little past them to cut its end caps, and an untrimmed patch
    (or a refit with a 1e-5 span at its side) can't be continued there. Seen
    on Thicken's strips at a bent plywood shell's corners: the same corner
    filleted at one radius and failed at the next, mirror images disagreeing.
    Retry on a copy of `before` whose faces touching the picked edges' end
    points sit on surfaces continued past their sides (trims unchanged), one
    distance after another; then every face that stayed on the old part gets
    its own surface back, so nothing but the fillet changes. call(brep, edges)
    is the kernel call. Raises the last kernel error if every try fails."""
    np = _np()
    last = None
    for dist in dists:
        bx = before.copy()
        sel = _edges_at_mids(bx, edge_mids, tol)
        pts = []
        for e in sel:
            t0, t1 = e.parameter_range()
            pts += [np.array(e.point_at(t0), float), np.array(e.point_at(t1), float)]
        own, ss = [], []
        for f in bx.faces():
            s = f.surface()
            near = any(min(float(np.linalg.norm(np.array(g.point_at(t), float) - p)) for p in pts) <= tol
                       for g in f.edges() for t in g.parameter_range())
            c = _surface_continued(s, dist, tol) if near else None
            if c is not None:     # (its CVs read now: the brep adopts c below)
                own.append((np.array(ext.surface_cvs(c)["points"], float), _surface_copy(s)))
            ss.append(c if c is not None else _surface_copy(s))
        if not own:
            break
        ext.replace_face_surfaces_keep_uv(bx, ss)
        try:
            r = call(bx, _edges_at_mids(bx, edge_mids, tol))
        except Exception as exc:
            last = exc
            continue
        if r is None or r.face_count() == 0:
            continue
        return _surfaces_back(r, own, tol)
    if last is not None:
        raise last
    return None


def _edges_at_mids(b, mids, tol):
    np = _np()
    edges = b.edges()
    em = np.array([np.array(_edge_mid(e), float) if _edge_mid(e) is not None else np.full(3, np.inf)
                   for e in edges])
    out = []
    for m in mids:
        i = int(np.argmin(np.linalg.norm(em - np.array(m, float), axis=1)))
        if i not in out:
            out.append(i)
    return [edges[i] for i in out]


def _surfaces_back(r, own, tol):
    """Faces of r still on a continued surface of `own` [(its CV points,
    original surface)] get the original back where every edge of theirs lies
    on it."""
    np = _np()
    out, changed = [], False
    for f in r.faces():
        s = f.surface()
        try:
            P = np.array(ext.surface_cvs(s)["points"], float)
        except Exception:
            return r
        hit = next((o for K, o in own if K.shape == P.shape and float(np.abs(K - P).max()) <= 1e-12), None)
        if hit is not None:
            ok = True
            for g in f.edges():
                t0, t1 = g.parameter_range()
                for t in np.linspace(t0, t1, 7):
                    if sm.surface_closest_point(hit, tuple(map(float, g.point_at(t))))[2] > tol:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                out.append(_surface_copy(hit))
                changed = True
                continue
        out.append(_surface_copy(s))
    if changed:
        ext.replace_face_surfaces_keep_uv(r, out)
    return r


def _section_groups(b, sel, tol):
    """[(face P, face Q, [edges])]: the picked edges by the two faces they
    join, when every chain is closed or ends where no other face meets (a
    sheet's boundary). None otherwise: fillets that end against a face or
    meet at a corner are the kernel's."""
    np = _np()
    groups = {}
    for e in sel:
        fs = e.faces()
        k = tuple(sorted(_face_key(f) for f in fs))
        groups.setdefault(k, [fs[0], fs[1], []])[2].append(e)
    shared = [e for e in b.edges() if len(e.faces()) == 2]
    for fp, fq, es in groups.values():
        own = [np.array(_edge_mid(e), float) for e in es]
        pts = []
        for e in es:
            t0, t1 = e.parameter_range()
            pts += [np.array(e.point_at(t0), float), np.array(e.point_at(t1), float)]
        free = [p for p in pts if sum(float(np.linalg.norm(p - q)) <= tol for q in pts) == 1]
        for p in free:
            for e in shared:
                m = np.array(_edge_mid(e), float)
                if any(float(np.linalg.norm(m - q)) <= tol for q in own):
                    continue                # this chain's own edge
                t0, t1 = e.parameter_range()
                if min(float(np.linalg.norm(np.array(e.point_at(t), float) - p)) for t in (t0, t1)) <= tol:
                    return None
    return list(groups.values())


def _section_edge_fillet(b, sel, chord, shape, soft=None, setback=None):
    """(body, info) with the picked edges filleted from exact sections at a
    constant chord, or None when the kernel has to do it (see _section_groups).
    soft = (R, smoothing): a soft fillet (shape SOFT2 / SOFT3) of minimum
    radius R instead (chord is then only the reach: how far to carry the
    faces on and to stand the trim sheets). setback(fp, fq, edges) -> (d on
    fp, d on fq): a chamfer whose rails sit those distances from the edges
    (chord again only the reach)."""
    np = _np()
    import os
    import tempfile
    import secfillet
    lo, hi = (np.array(v) for v in b.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    groups = _section_groups(b, sel, 1e-5 * size)
    if groups is None:
        return None
    fillets, radii, chords, sections, peaks, dists = [], [], [], 0, [], []
    for fp, fq, es in groups:
        # the faces' surfaces carried on past their edges: a face that ends at
        # the filleted edge has no foot for the ball there otherwise (nor a
        # twisted one at the sheet's ends, where the section leans past it)
        A = ext.brep_from_surface(_surface_extended(fp.surface(), 2.0 * chord))
        B = ext.brep_from_surface(_surface_extended(fq.surface(), 2.0 * chord))
        if soft:
            f, info = secfillet.build(sm, A, B, None, None, soft[0], soft[0], shape=shape, smoothing=soft[1],
                                      curves=[_EdgeCurve(e) for e in es], on_faces=(fp, fq))
            peaks += list(info["min_radius"])
        elif setback is not None:
            d0, d1 = setback(fp, fq, es)
            f, info = secfillet.build(sm, A, B, None, None, d0, d1, shape=shape, setback=True,
                                      curves=[_EdgeCurve(e) for e in es], on_faces=(fp, fq))
            dists += [d for pair in info["setback"] for d in pair]
        else:
            f, info = secfillet.build(sm, A, B, None, None, chord, chord, chord=chord, shape=shape,
                                      curves=[_EdgeCurve(e) for e in es], on_faces=(fp, fq))
        if not soft and info.get("ring") is not None:
            # a revolved rim (chord or chamfer): every section the same one
            # turned, so the fillet is exactly that section's surface of
            # revolution. The skin through the sections bulges ~1e-6 between
            # them (150 CVs, C0 knots), and the kernel's defeature could not
            # take it off again (Remove Fillets: "not a valid brep")
            rev = _revolved_ring(info["ring"], 1e-6 * size)
            if rev is not None:
                f = ext.brep_from_surface(rev)
        fillets.append((f, A, B, fp, fq))
        radii += list(info["radius"])
        chords += list(info["chord"])
        sections += info["sections"]
    # each face the fillets touch is trimmed on its own (a trim of the joined
    # body by the rail cutter fails in the kernel's intersector), then the
    # faces, the fillets and the rest of the body are stitched again
    faces = b.faces()
    keys = [_face_key(f) for f in faces]
    involved = sorted({keys.index(_face_key(f)) for _, _, _, fp, fq in fillets for f in (fp, fq)})

    def alone(i):
        part = b.copy()
        ext.delete_faces(part, [f for j, f in enumerate(part.faces()) if j != i])
        return part
    pieces = {i: alone(i) for i in involved}
    tmp = []

    def temp(brep=None):
        fd, path = tempfile.mkstemp(suffix=".sm")
        os.close(fd)
        if brep is not None:
            save(brep, path)
        tmp.append(path)
        return path
    try:
        for f, A, B, fp, fq in fillets:
            rails = {}
            for key, face in (("a", fp), ("b", fq)):
                rails[key] = min(f.edges(), key=lambda e: face.closest_point(tuple(mid(e)))[1])
            for key, other, base, face in (("a", "b", A, fp), ("b", "a", B, fq)):
                i = keys.index(_face_key(face))
                pa, pb = mid(rails[key]), mid(rails[other])
                probe = tuple(pa[k] + 0.5 * (pb[k] - pa[k]) for k in range(3))
                ref = face.closest_point(probe)[0]
                sheet = _rail_sheet(rails[key], base, max(0.25 * chord, 1e-4))
                out = temp()
                job_trim({"breps": {"target": temp(pieces[i]), "sheet": temp(sheet)}, "xforms": {"target": None},
                          "cutter_breps": ["sheet"], "ref_point": [float(x) for x in ref], "action": "DELETE",
                          "scope": "PICKED", "direction": [0.0, 0.0, 1.0], "out": {"DELETE": out},
                          "extend": True})          # an open rail ends on the face's edge: carried on across it
                pieces[i] = load(out)
        parts = [pieces[i] for i in involved] + [f for f, *_ in fillets]
        if len(involved) < len(faces):
            rest = b.copy()
            ext.delete_faces(rest, [f for j, f in enumerate(rest.faces()) if j in involved])
            parts.insert(0, rest)
        before = sum(_shared_edges(x) for x in parts)
        merged = sm.merge_breps(parts, operation=sm.BooleanOp.MERGE)
        res = sm.stitch_advanced(merged, max(1e-5, 2e-4 * size), squeeze_small_edges=False,
                                 making_manifold_solid=False)
        r = res[0]
        if _shared_edges(r) - before < 2 * len(fillets):
            raise RuntimeError("the chord fillet did not stitch to both faces")
        try:
            sm.unify_normals(r, _widest(r), 100)
        except Exception:
            pass
        r = _healed_if_rejected(r)
    finally:
        for path in tmp:
            try:
                os.remove(path)
            except OSError:
                pass
    out = {"radius": (min(radii), float(np.mean(radii)), max(radii)),
           "chord": (min(chords), float(np.mean(chords)), max(chords)), "sections": sections}
    if peaks:
        out["min_radius"] = (min(peaks), max(peaks))
    if dists:
        out["setback"] = (min(dists), max(dists))
    return r, out


TANGENT_DEG = 1.0      # an edge whose faces never bend more than this is smooth: nothing to fillet


def _edge_max_bend(e, n=7):
    """The largest angle (degrees) between the edge's two faces' normals at n
    points along it; 180 where they cannot be found (left to the kernel)."""
    np = _np()
    t0, t1 = e.parameter_range()
    worst = 0.0
    try:
        for t in np.linspace(t0, t1, n + 2)[1:-1]:
            p = np.array(e.point_at(t), float)
            n0, n1 = (_face_normal(fc, p) for fc in e.faces()[:2])
            worst = max(worst, float(np.degrees(np.arccos(np.clip(n0 @ n1, -1.0, 1.0)))))
    except Exception:
        return 180.0
    return worst


def _healed_if_rejected(r):
    """r, healed (heal_brep) when the kernel rejects it as a solid although
    it stitched closed: a ring built from sections round a revolved rim, its
    seam away from the faces' seams, splits their rails there and the
    kernel's mass properties fail (SM_ERR 1007; volume() then reads 0, and
    later operations on the body go wrong). The heal is kept only when it
    leaves the same faces and area, closed, with a volume the kernel can
    compute; otherwise r as it was."""
    if not _is_solid(r):
        return r
    try:
        r.mass_properties()
        return r
    except Exception:
        pass
    try:
        h = sm.heal_brep(r.copy())
        h.mass_properties()
        a0, a1 = r.area(1e-6), h.area(1e-6)
        if (_is_solid(h) and h.face_count() == r.face_count() and abs(a1 - a0) <= 1e-6 * max(a0, 1e-12)
                and abs(h.volume()) > 0.0):
            return h
    except Exception:
        pass
    return r


def _edge_half_tans(sel):
    """tan(th / 2) sampled along the edges, th the angle between their two
    faces' normals (a chamfer's rail sits r tan(th / 2) from the edge for a
    ball of radius r: r at 90 deg)."""
    np = _np()
    out = []
    for e in sel:
        t0, t1 = e.parameter_range()
        for t in np.linspace(t0, t1, 9)[1:-1]:
            p = np.array(e.point_at(t), float)
            n0, n1 = (_face_normal(fc, p) for fc in e.faces()[:2])
            th = max(float(np.arccos(np.clip(n0 @ n1, -1.0, 1.0))), np.radians(1.0))
            out.append(float(np.tan(0.5 * th)))
    return np.array(out)


def _two_distance_chamfer(job, b, b_ring, sel, da, db, flip):
    """Chamfer the edges sel with their rails da from the edge on one face and
    db on the other (secfillet.chamfer_sides says which face takes da; flip
    turns them). Exact sections where the chamfers stand alone (a sheet's
    edges, a rim); planar prisms on a solid whose chamfered edges are straight
    between flat faces (they may meet at corners); otherwise an error (the
    kernel's chamfer has one distance)."""
    np = _np()
    import secfillet
    lo, hi = (np.array(v) for v in b.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    firsts = secfillet.chamfer_sides(sel, flip)
    dists = [(da, db) if a else (db, da) for a in firsts]      # (on the edge's first face, on its second)
    groups = _section_groups(b, sel, 1e-5 * size)
    if groups is not None:
        def setback(fp, fq, es):
            e = es[0]
            d0, d1 = next(d for x, d in zip(sel, dists) if x == e)
            return (d0, d1) if e.faces()[0] == fp else (d1, d0)
        r, info = _section_edge_fillet(b, sel, max(da, db), "LINEAR", setback=setback)
        res = _edge_fillet_out(job, b_ring, r, len(sel))
        res.update(sections=info["sections"], setback=info.get("setback"), distances=[da, db])
        return res
    if not _is_solid(b):
        raise RuntimeError("two distances: these chamfers meet other faces or each other on an open "
                           "sheet (only one distance there)")
    r = _planar_chamfers(b, sel, dists, size)
    res = _edge_fillet_out(job, b_ring, r, len(sel))
    res.update(distances=[da, db], planar=True)
    return res


def _planar_chamfers(b, sel, dists, size):
    """b (a solid) with the straight edges sel between flat faces chamfered
    at two distances, dists[i] = (on sel[i]'s first face, on its second).
    Each chamfer is a prism -- the triangle between the edge and its two
    rails, run along the edge -- cut away at a convex edge, added in a
    concave one. Its sides stand a little past the faces (so none of its
    faces lies on one of the body's); its ends lie on the planes of the faces
    at the edge's corners, carried a little past them where that reaches only
    into empty space (a box's corner) or, for a concave edge, into material.
    Where chamfers meet at a corner the prisms overlap: their planes mitre."""
    np = _np()
    import featregion
    unit = lambda x: x / (np.linalg.norm(x) or 1.0)
    cuts, adds = [], []
    for e, (d0, d1) in zip(sel, dists):
        fs = list(e.faces())[:2]
        if not all(f.surface().is_planar() for f in fs):
            raise RuntimeError("two distances: chamfers meeting at corners need flat faces on both sides "
                               "(one distance works on curved ones)")
        t0, t1 = e.parameter_range()
        p0, p1 = np.array(e.point_at(t0), float), np.array(e.point_at(t1), float)
        pm = np.array(e.point_at(0.5 * (t0 + t1)), float)
        L = float(np.linalg.norm(p1 - p0))
        if L <= 1e-9 * size:
            raise RuntimeError("two distances: a closed edge on a solid (one distance works there)")
        t = (p1 - p0) / L
        if float(np.linalg.norm(np.cross(pm - p0, t))) > 1e-6 * L:
            raise RuntimeError("two distances: chamfers meeting at corners need straight edges")
        kind = featregion.edge_kind(e, size, sm)
        if kind == "smooth":
            raise RuntimeError("two distances: an edge between tangent faces has no chamfer")
        sg = -1.0 if kind == "convex" else 1.0
        ns, us = [], []
        h = min(1e-3 * size, 0.1 * min(d0, d1))
        for f in fs:
            n = _face_normal(f, pm)
            u = unit(np.cross(n, t))            # in the face, across the edge: into the face
            if f.closest_point(tuple(pm - h * u))[1] < f.closest_point(tuple(pm + h * u))[1]:
                u = -u
            ns.append(n)
            us.append(u)
        q0, q1 = pm + d0 * us[0], pm + d1 * us[1]       # the rails, at the edge's middle
        m = unit(np.cross(t, q1 - q0))
        if float((pm - q0) @ m) < 0:
            m = -m                                       # toward the edge
        mg = 0.5 * min(d0, d1)
        planes = [(q0, m)] + [(pm - sg * mg * n, sg * n) for n in ns]
        for v_pt, w in ((p0, t), (p1, -t)):             # w: from the end along the edge
            vert = min(e.vertices(), key=lambda v: float(np.linalg.norm(np.array(v.point(), float) - v_pt)))
            others = []
            for g in vert.faces():
                if not any(g == f for f in fs) and not any(g == o for o in others):
                    others.append(g)
            if len(others) != 1 or not others[0].surface().is_planar():
                raise RuntimeError("two distances: a chamfered edge ends at a corner of more than three "
                                   "faces or at a curved face")
            nC = _face_normal(others[0], v_pt)
            c = float(nC @ w)
            if abs(c) < 1e-6:
                raise RuntimeError("two distances: a chamfered edge ends along a face")
            keep = nC if c > 0 else -nC                 # the side the edge runs into
            past = (c < 0) if kind == "convex" else (c > 0)     # past the face: empty / material
            planes.append((v_pt - mg * keep if past else v_pt, keep))
        pr = _plane_prism(planes[:3], planes[3:], pm, t, 1e-7 * size)
        (cuts if kind == "convex" else adds).append(pr)
    r = b
    for pr in cuts:
        r = sm.boolean_difference(r, pr)
    for pr in adds:
        r = sm.boolean_union(r, pr)
    if r is None or r.face_count() == 0 or not _is_solid(r):
        raise RuntimeError("two distances: the chamfers did not cut cleanly (distances too big for the faces?)")
    return r


def _plane_prism(sides, ends, p, t, tol):
    """The closed triangular prism whose three side planes (point, normal:
    each containing the direction t, the normal pointing inside) cut its
    cross-section and whose two end planes close it (world). Built from its
    six corners: two planar triangles and three planar quads, stitched."""
    np = _np()
    corners = []
    for i in range(3):
        (qa, na), (qb, nb) = sides[i], sides[(i + 1) % 3]
        M = np.array([na, nb, t], float)
        corners.append(np.linalg.solve(M, [float(na @ qa), float(nb @ qb), float(t @ p)]))
    caps = []
    for qe, ne in ends:
        den = float(t @ ne)
        caps.append([c + float((qe - c) @ ne) / den * t for c in corners])
    line = lambda a, b: ext.curve_from_cvs(1, [tuple(map(float, a)), tuple(map(float, b))],
                                           [0.0, 0.0, 1.0, 1.0], None)
    loops = [caps[0], caps[1]] + [[caps[0][i], caps[0][(i + 1) % 3], caps[1][(i + 1) % 3], caps[1][i]]
                                  for i in range(3)]
    b = None
    for loop in loops:
        f = sm.create_planar_faces([line(loop[k], loop[(k + 1) % len(loop)]) for k in range(len(loop))])
        if b is None:
            b = f
        else:
            ext.append_brep(b, f)
    b = sm.stitch_advanced(b, max(tol, 1e-7), squeeze_small_edges=False, making_manifold_solid=True)[0]
    if not _is_solid(b):
        raise RuntimeError("two distances: a chamfer's prism did not close")
    try:
        if b.volume() < 0:
            sm.unify_normals(b, b.faces()[0], 100)
    except Exception:
        pass
    return b


def _measured_chords(before, r):
    """(min, mean, max) distance between the rails of the fillet faces the
    kernel made (across each face, the direction whose ends lie on the
    original faces), or None."""
    np = _np()
    try:
        on_in = _input_test(before)
        out = []
        for f in r.faces():
            if on_in(f):
                continue
            s = f.surface()
            (u0, v0), (u1, v1) = f.uv_domain()
            um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
            on = lambda q: dist_to_brep(tuple(q), before)
            eu = on(s.evaluate(u0, vm)) + on(s.evaluate(u1, vm))
            ev = on(s.evaluate(um, v0)) + on(s.evaluate(um, v1))
            if eu <= ev:
                out += [float(np.linalg.norm(np.array(s.evaluate(u0, v)) - np.array(s.evaluate(u1, v))))
                        for v in np.linspace(v0, v1, 9)]
            else:
                out += [float(np.linalg.norm(np.array(s.evaluate(u, v0)) - np.array(s.evaluate(u, v1))))
                        for u in np.linspace(u0, u1, 9)]
        return (min(out), float(np.mean(out)), max(out)) if out else None
    except Exception:
        return None


def _is_solid(b):
    try:
        return bool(b.is_manifold_solid())
    except Exception:
        return False


def _exact_tool_fillets(b, sel, r):
    """b (a solid) with the edges sel filleted exactly at radius r
    (_exact_fillets) when a face along them is curved, or None (the kernel's
    then: it is exact between planes). The kernel's circular fillet is only
    fitted on a free-form face (0.5-5 deg off tangent on a sculpted top, and
    a steep one came out open)."""
    np = _np()
    if not sel or not _is_solid(b) or all(f.surface().is_planar() for e in sel for f in e.faces()):
        return None
    lo, hi = (np.array(v, float) for v in b.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    try:
        specs = [(np.array(e.point_at(0.5 * sum(e.parameter_range())), float), float(r)) for e in sel]
        x, corners = _exact_fillets(b, specs, size, 1e-6 * size)
    except Exception:
        return None
    if x is None or not _is_solid(x) or x.face_count() != b.face_count() + len(sel) + corners:
        return None
    v0, v1 = _mesh_volume(b), _mesh_volume(x)
    reach = sum(e.length() for e in sel) * float(r) ** 2      # (a fillet takes or adds < L r^2 (1 - pi / 4))
    if v1 <= 0 or abs(v1 - v0) > reach + 0.02 * abs(v0):
        return None
    return x


def _rim_fillet(b, sel, r):
    """(b with its rim sel filleted exactly at radius r, None), where sel is
    one face's whole outline and free-form patches joined by tangent seams
    are beside it (a cut through a SubD to BREP body), or (None, why not):
    None when it is not such a rim, else what keeps the ball from rolling
    round (rimfillet.NoFit). The kernel fails there on many radii that fit
    (SM_ERR 1001), and its result is kinked by 5-35 deg."""
    np = _np()
    if len(sel) < 2 or any(len(e.faces()) != 2 for e in sel):
        return None, None

    def free_form(f):
        s = f.surface()
        if s.is_planar():
            return False
        w = ext.surface_cvs(s).get("weights")
        return not w or max(w) - min(w) <= 1e-9 * max(w)
    if not any(free_form(f) for e in sel for f in e.faces()):
        return None, None                      # (planes, cylinders, ...: the kernel is exact there)
    import rimfillet
    lo, hi = (np.array(v, float) for v in b.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    try:
        return rimfillet.build(sys.modules[__name__], b, sel, float(r), size)[0], None
    except rimfillet.NotARim:
        return None, None
    except rimfillet.NoFit as exc:
        return None, str(exc)
    except Exception:
        return None, None


def _edge_fillet_out(job, b_ring, r, n_edges, exact=False):
    """job_edge_fillet's result for a finished fillet r (saved)."""
    new_faces = []
    try:
        on_in = _input_test(b_ring)
        for f in r.faces():
            if not on_in(f):
                try:
                    q = f.interior_point()
                except Exception:             # (a sliver)
                    continue
                new_faces.append([float(q.x), float(q.y), float(q.z)] if hasattr(q, "x") else [float(x) for x in q])
    except Exception:
        new_faces = []
    save(to_local(r, job.get("xforms", {}).get("target")), job["out"]["result"])
    return {"edges": n_edges, "faces": r.face_count(), "solid": _is_solid(r), "new_faces": new_faces,
            "rings": [], "rims_only": False, "exact": exact}


def _open_end_cut(S, pa, pb, rim_pts, tol):
    """A curve on the surface S from pa to pb (both on it): where S meets the
    plane of the open rim near them (rim_pts, when they lie in a plane), else
    the straight line between their uv points."""
    np = _np()
    uv = []
    for p in (pa, pb):
        _, uvs, _ = sm.surface_closest_point(S, tuple(map(float, p)))
        uv.append(np.array(_uvxy(uvs[0]), float))
    ev = lambda w: np.array(sm.evaluate_surface_point(S, float(w[0]), float(w[1])), float)
    plane = None
    Q = np.vstack([rim_pts, pa, pb]) if len(rim_pts) else np.array([pa, pb])
    if len(Q) >= 4:
        c = Q.mean(axis=0)
        _, sv, vt = np.linalg.svd(Q - c)
        if sv[2] < 1e-3 * max(sv[0], 1e-300) * np.sqrt(len(Q)):
            plane = (c, vt[2])
    dc = uv[1] - uv[0]
    m = np.array([-dc[1], dc[0]])
    (u0, u1), (v0, v1) = S.u_domain(), S.v_domain()
    pts = [np.array(pa, float)]
    for t in np.linspace(0.0, 1.0, 17)[1:-1]:
        w = uv[0] + t * dc
        if plane is not None:            # slide across the chord in uv onto the rim's plane
            c, n = plane
            g = lambda s: float(n @ (ev(w + s * m) - c))
            s0, s1 = 0.0, 1e-3
            g0, g1 = g(s0), g(s1)
            for _ in range(30):
                if abs(g1) < tol or abs(g1 - g0) < 1e-300:
                    break
                s0, s1, g0 = s1, s1 - g1 * (s1 - s0) / (g1 - g0), g1
                g1 = g(s1)
            if abs(g1) < 1e2 * tol:
                w = w + s1 * m
        w = np.array([min(max(w[0], u0), u1), min(max(w[1], v0), v1)])
        pts.append(ev(w))
    pts.append(np.array(pb, float))
    return sm.create_curve_interp_points([tuple(map(float, p)) for p in pts])


def _trim_open_ends(before, r, size):
    """r with each fillet face cut back at the input's open rim: where a
    fillet runs out at a boundary of an open sheet the kernel carries it on
    past the rim, along the edge's continuation (12.7 m below a tube's open
    end, Proto_nurbs-01.blend), while the faces beside it stop there. Each run
    of the fillet face's open edges that leaves the rim is replaced by one
    curve on its surface between the run's ends. r itself when there is none
    (or it can't be done)."""
    np = _np()
    tol = 1e-6 * size
    rim = [e for e in before.edges() if len(e.faces()) == 1]
    if not rim:
        return r

    def off_rim(p):
        p = tuple(map(float, p))
        return min(float(e.closest_point(p)[2]) for e in rim) > 1e3 * tol

    def ends(e):
        t0, t1 = e.parameter_range()
        return np.array(e.point_at(t0), float), np.array(e.point_at(t1), float)

    try:
        on_in = _input_test(before)
        c = r.copy()
        bad = [e for e in c.edges() if len(e.faces()) == 1 and not on_in(e.faces()[0])
               and any(off_rim(p) for p in ends(e))]
        if not bad:
            return r
        is_bad = lambda x: any(x == y for y in bad)
        faces = []
        for e in bad:
            if not any(e.faces()[0] == f for f in faces):
                faces.append(e.faces()[0])
        rim_pts = np.array([e.point_at(t) for e in rim for t in np.linspace(*e.parameter_range(), 9)], float)
        built = []
        for f in faces:
            S = f.surface()
            loops = []
            for loop in f.boundary_loops():
                loop = list(loop)
                k = next((i for i in range(len(loop)) if is_bad(loop[i - 1][0]) and not is_bad(loop[i][0])), 0)
                loop = loop[k:] + loop[:k]          # from the edge after the run left out: one chain
                good = [_edge_copy(x) for x, _ in loop if not is_bad(x) and x.length() > tol]
                if len(good) > 1:          # the first curve turned to run on into the next (_chain goes from its end)
                    e0 = np.array(good[0].end_point(), float)
                    if min(float(np.linalg.norm(e0 - np.array(p(), float)))
                           for p in (good[1].start_point, good[1].end_point)) > 1e3 * tol:
                        good[0] = _reversed_curve(good[0])
                if len(good) == len(loop):
                    ch = _chain(good, 1e3 * tol)
                else:
                    ch = _chain(good, 1e3 * tol)
                    if ch is None:
                        return r
                    pa = np.array(ch[-1].end_point(), float)      # the run left out: from the chain's
                    pb = np.array(ch[0].start_point(), float)     # end back to its start
                    near = rim_pts[np.linalg.norm(rim_pts - 0.5 * (pa + pb), axis=1)
                                   < 3.0 * float(np.linalg.norm(pb - pa)) + 1e2 * tol]
                    ch = ch + [_open_end_cut(S, pa, pb, near, tol)]
                if ch is None:
                    return r
                loops.append(ch)
            srf = ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(S)))
            srf = _cut_to_curves(srf, [x for l in loops for x in l])
            built.append(ext.trim_surface_with_3d_curves_tol(srf, [len(l) for l in loops],
                                                            [x for l in loops for x in l], 10 * tol, 1e2 * tol))
        n = c.face_count()
        ext.delete_faces(c, faces)
        for nb in built:
            ext.append_brep(c, nb)
        c = sm.stitch_advanced(c, 10 * tol, squeeze_small_edges=False, making_manifold_solid=False)[0]
        if c.face_count() != n:
            return r
        lo, hi = (np.array(v, float) for v in c.bounding_box())
        lo0, hi0 = (np.array(v, float) for v in r.bounding_box())
        return c if float(np.max(hi - lo)) <= float(np.max(hi0 - lo0)) else r
    except Exception:
        return r


def _chain_order(sel, tol):
    """The edges sel with each run of edges joined end to end listed in its
    order along the run, from one end (runs in order of first appearance;
    a run that branches keeps the order given). The kernel's fillet fails
    (SM_ERR 1001) on a tangent chain given out of order: a click on its
    middle edge picks [middle, one side, other side] (Proto_nurbs-01.blend)."""
    np = _np()
    n = len(sel)
    if n < 3:
        return sel
    ends = []
    for e in sel:
        t0, t1 = e.parameter_range()
        ends.append((np.array(e.point_at(t0), float), np.array(e.point_at(t1), float)))
    adj = [[] for _ in range(n)]          # (other edge, which end of mine, which end of its)
    for i in range(n):
        for j in range(i + 1, n):
            for a in (0, 1):
                for b in (0, 1):
                    if float(np.linalg.norm(ends[i][a] - ends[j][b])) <= tol:
                        adj[i].append((j, a, b))
                        adj[j].append((i, b, a))
    out, seen = [], set()
    for i0 in range(n):
        if i0 in seen:
            continue
        comp, todo = {i0}, [i0]
        while todo:
            for j, _, _ in adj[todo.pop()]:
                if j not in comp:
                    comp.add(j)
                    todo.append(j)
        seen |= comp
        order = sorted(comp)
        # a simple run: no end shared by more than two edges
        simple = all(sum(1 for _, a, _ in adj[i] if a == k) <= 1 for i in comp for k in (0, 1))
        if simple and len(comp) > 2:
            start = next((i for i in order if len({a for _, a, _ in adj[i]}) < 2), order[0])
            run, prev = [start], None
            while True:
                nxt = [j for j, _, _ in adj[run[-1]] if j != prev and j not in run]
                if not nxt:
                    break
                prev = run[-1]
                run.append(nxt[0])
            if len(run) == len(comp):
                order = run
        out.extend(order if simple else [i for i in range(n) if i in comp])
    return [sel[i] for i in out]


class _SpineLine:
    """A straight piece carrying a fillet's crossing on past a chain's end
    (for secfillet's Crossing: parameter_range and evaluate)."""

    def __init__(self, p, q):
        np = _np()
        self.p, self.q = np.asarray(p, float), np.asarray(q, float)

    def parameter_range(self):
        return (0.0, 1.0)

    def evaluate(self, t):
        return tuple(float(x) for x in self.p + t * (self.q - self.p))


class _FaceSet:
    """Several faces answering closest_point as one (secfillet's on_faces)."""

    def __init__(self, faces):
        self.faces = list(faces)

    def closest_point(self, q):
        return min((f.closest_point(q) for f in self.faces), key=lambda x: x[1])


def _seam_chain_layout(b, sel, tol):
    """(vertices along the chain, side P face indices, side Q face indices,
    [(kind, face index) at the chain's first and last vertex]) for an open
    chain of edges whose faces run on across tangent seams (bend under
    TANGENT_DEG) on each side: P and Q are all faces joined to the first
    edge's two faces by such seams. An end is ("rim", None) on an open
    sheet's boundary, ("face", i) against the one other face i there. None
    when the chain isn't like that (closed, branching, crossed by a seam at
    an end, ending at a corner of more faces)."""
    np = _np()
    faces = b.faces()
    keys = [_face_key(f) for f in faces]
    idx = lambda f: keys.index(_face_key(f))
    ends = []
    for e in sel:
        t0, t1 = e.parameter_range()
        ends.append((np.array(e.point_at(t0), float), np.array(e.point_at(t1), float)))
    verts = list(ends[0])
    if len(sel) > 1 and min(float(np.linalg.norm(ends[0][0] - q)) for q in ends[1]) <= tol:
        verts.reverse()
    for a, c in ends[1:]:
        if float(np.linalg.norm(a - verts[-1])) <= tol:
            verts.append(c)
        elif float(np.linalg.norm(c - verts[-1])) <= tol:
            verts.append(a)
        else:
            return None
    if float(np.linalg.norm(verts[0] - verts[-1])) <= tol:
        return None
    smooth = lambda e: len(e.faces()) == 2 and _edge_max_bend(e) < TANGENT_DEG

    def side(i0):
        out, todo = [i0], [i0]
        while todo:
            for e in faces[todo.pop()].edges():
                if smooth(e):
                    for g in e.faces():
                        j = idx(g)
                        if j not in out:
                            out.append(j)
                            todo.append(j)
        return out
    f0 = [idx(f) for f in sel[0].faces()]
    P, Q = side(f0[0]), side(f0[1])
    if set(P) & set(Q):
        return None
    for e in sel:
        a, c = (idx(f) for f in e.faces())
        if not ((a in P and c in Q) or (a in Q and c in P)):
            return None
    kinds = []
    for v in (verts[0], verts[-1]):
        at = []
        for e in b.edges():
            if any(e == x for x in sel):
                continue
            t0, t1 = e.parameter_range()
            if min(float(np.linalg.norm(np.array(e.point_at(t), float) - v)) for t in (t0, t1)) <= tol:
                at.append(e)
        if any(smooth(e) for e in at):
            return None
        others = {idx(g) for e in at for g in e.faces()} - set(P) - set(Q)
        if at and all(len(e.faces()) == 1 for e in at):
            kinds.append(("rim", None))
        elif len(others) == 1:
            kinds.append(("face", others.pop()))
        else:
            return None
    return verts, P, Q, kinds


def _meet_curve(S, G, end_u, tol, n=17):
    """The curve where the fillet surface S (u along, v across) meets the
    surface G, nearest S's end u = end_u: per v, the first sign change of
    the distance to G (along G's normal) walking in from that end, then
    bisection; interpolated."""
    np = _np()
    import secfillet
    (u0, u1), (v0, v1) = S.u_domain(), S.v_domain()

    def g(u, v):
        p = np.array(S.derivatives(u, v)[0], float)
        _, uvs, _ = sm.surface_closest_point(G, tuple(map(float, p)))
        q, gu, gv = (np.array(x, float) for x in G.derivatives(*secfillet._uv(G, uvs[0])))
        nn = np.cross(gu, gv)
        return float((p - q) @ (nn / (np.linalg.norm(nn) or 1.0))), p
    pts = []
    us = np.linspace(end_u, u0 + u1 - end_u, 201)
    for v in np.linspace(v0, v1, n):
        prev, hit = None, None
        for a in us:
            ga, _ = g(a, v)
            if prev is not None and (ga > 0) != (prev[1] > 0):
                lo, hi, glo = prev[0], a, prev[1]
                for _ in range(60):
                    m = 0.5 * (lo + hi)
                    gm, hit = g(m, v)
                    if (gm > 0) == (glo > 0):
                        lo, glo = m, gm
                    else:
                        hi = m
                    if abs(gm) < 1e-3 * tol:
                        break
                break
            prev = (a, ga)
        if hit is None:
            raise RuntimeError("the fillet does not reach the face at its end")
        pts.append(hit)
    return sm.create_curve_interp_points([tuple(map(float, q)) for q in pts])


def _rim_crossing(c, rim, tol):
    """(parameter, point) where curve c passes nearest the edges rim, by
    sampling and golden section; raises when it does not reach them."""
    np = _np()
    t0, t1 = c.parameter_range()
    f = lambda t: min(float(e.closest_point(tuple(map(float, c.evaluate(t))))[2]) for e in rim)
    ts = np.linspace(t0, t1, 401)
    i = int(np.argmin([f(t) for t in ts]))
    a, z = ts[max(i - 1, 0)], ts[min(i + 1, len(ts) - 1)]
    k = 0.5 * (3.0 - 5.0 ** 0.5)
    for _ in range(60):
        x1, x2 = a + k * (z - a), z - k * (z - a)
        if f(x1) < f(x2):
            z = x2
        else:
            a = x1
    t = 0.5 * (a + z)
    if f(t) > 1e2 * tol:
        raise RuntimeError("the fillet does not reach the open rim")
    return t, np.array(c.evaluate(t), float)


def _seam_strip(b, sel, r, layout, size):
    """(strip brep: the fillet surface trimmed exactly to its ends, the
    untrimmed fillet brep, rails {"a": edge, "b": edge} of the untrimmed one,
    end cut curves [first end, last end]) for _seam_chain_fillet; raises
    RuntimeError when the ball leaves the faces beside the chain."""
    np = _np()
    import secfillet
    verts, P, Q, kinds = layout
    tol = 1e-6 * size
    faces = b.faces()

    def side(ids, dist):
        part = b.copy()
        ext.delete_faces(part, [f for j, f in enumerate(part.faces()) if j not in ids])
        ss = []
        for f in part.faces():
            c = _surface_continued(f.surface(), dist, tol)
            ss.append(c if c is not None else _surface_copy(f.surface()))
        ext.replace_face_surfaces_keep_uv(part, ss)
        return part
    strip = None
    for reach in (3.0, 2.0, 1.25):        # the crossing carried on past each end by reach r
        d = reach * r
        curves = [_EdgeCurve(e) for e in sel]
        for v, e in ((verts[0], sel[0]), (verts[-1], sel[-1])):
            t0, t1 = e.parameter_range()
            h = 1e-6 * (t1 - t0)
            if float(np.linalg.norm(np.array(e.point_at(t0), float) - v)) < float(np.linalg.norm(np.array(e.point_at(t1), float) - v)):
                tng = np.array(e.point_at(t0), float) - np.array(e.point_at(t0 + h), float)
            else:
                tng = np.array(e.point_at(t1), float) - np.array(e.point_at(t1 - h), float)
            curves.append(_SpineLine(v, v + d * tng / (np.linalg.norm(tng) or 1.0)))
        A, B = side(P, 2.0 * d), side(Q, 2.0 * d)
        try:
            strip, _info = secfillet.build(sm, A, B, None, None, r, r, shape="CIRCULAR", curves=curves,
                                           on_faces=(_FaceSet(A.faces()), _FaceSet(B.faces())))
            break
        except RuntimeError as exc:
            last = exc
    if strip is None:
        raise last
    S = strip.faces()[0].surface()
    (u0, u1), (v0, v1) = S.u_domain(), S.v_domain()
    rails = {k: min(strip.edges(), key=lambda e: min(f.closest_point(tuple(mid(e)))[1] for f in base.faces()))
             for k, base in (("a", A), ("b", B))}
    rc = {k: _edge_copy(e) for k, e in rails.items()}
    rim = [e for e in b.edges() if len(e.faces()) == 1]
    cuts, params = [], {"a": [], "b": []}
    for v, (kind, fe) in zip((verts[0], verts[-1]), kinds):
        end_u = min((u0, u1), key=lambda uu: float(np.linalg.norm(np.array(S.derivatives(uu, 0.5 * (v0 + v1))[0], float) - v)))
        if kind == "rim":
            near = [e for e in rim if e.closest_point(tuple(map(float, v)))[2] < 4.0 * r + 1e-3 * size]
            ta, pa = _rim_crossing(rc["a"], near, tol)
            tb, pb = _rim_crossing(rc["b"], near, tol)
            pts = np.array([e.point_at(t) for e in near for t in np.linspace(*e.parameter_range(), 9)], float)
            cut = _open_end_cut(S, pa, pb, pts, tol)
        else:
            G = _surface_continued(faces[fe].surface(), 2.0 * r, tol) or _surface_copy(faces[fe].surface())
            cut = _meet_curve(S, G, end_u, tol)
            c0, c1 = cut.parameter_range()
            ends = [np.array(cut.evaluate(c0), float), np.array(cut.evaluate(c1), float)]
            ta = tb = None
            for k in ("a", "b"):
                p = min(ends, key=lambda q: sm.curve_closest_point(rc[k], tuple(map(float, q)))[2])
                t = float(sm.curve_closest_point(rc[k], tuple(map(float, p)))[1])
                ta, tb = (t, tb) if k == "a" else (ta, t)
        params["a"].append(ta)
        params["b"].append(tb)
        cuts.append(cut)
    spans = {k: _curve_span(rc[k], min(params[k]), max(params[k])) for k in ("a", "b")}
    # the ball must stay on the faces beside the chain all along it
    off = 0.0
    for k, ids in (("a", P), ("b", Q)):
        c = spans[k]
        for t in np.linspace(*c.parameter_range(), 65):
            q = tuple(map(float, c.evaluate(t)))
            off = max(off, min(faces[j].closest_point(q)[1] for j in ids))
    if off > 1e-4 * size:
        raise RuntimeError("off")
    loop = _chain([spans["a"], cuts[1], spans["b"], cuts[0]], 1e2 * tol)
    if loop is None:
        raise RuntimeError("the fillet's ends do not meet its rails")
    srf = _cut_to_curves(ext.surface_from_cvs(*_srf_tuple(ext.surface_cvs(S))), loop)
    trimmed = ext.trim_surface_with_3d_curves_tol(srf, [len(loop)], loop, 10 * tol, 1e2 * tol)
    return trimmed, strip, rails, cuts


def _face_end_piece(face, v, cut, tol):
    """The face (a brep of it alone) with its corner at v cut off along the
    curve cut, whose ends lie on the face's two edges at v: rebuilt from its
    own surface and exact pieces of its edges."""
    np = _np()
    c0, c1 = cut.parameter_range()
    ends = [np.array(cut.evaluate(c0), float), np.array(cut.evaluate(c1), float)]
    loops = []
    for loop in face.boundary_loops():
        out, hit = [], 0
        for e, _ in loop:
            t0, t1 = e.parameter_range()
            p0, p1 = np.array(e.point_at(t0), float), np.array(e.point_at(t1), float)
            if min(float(np.linalg.norm(p0 - v)), float(np.linalg.norm(p1 - v))) <= 1e3 * tol:
                q = min(ends, key=lambda x: float(e.closest_point(tuple(map(float, x)))[2]))
                tq = float(sm.curve_closest_point(e.curve(), tuple(map(float, q)))[1])
                far = t1 if float(np.linalg.norm(p0 - v)) < float(np.linalg.norm(p1 - v)) else t0
                out.append(_curve_span(e.curve(), min(tq, far), max(tq, far)))
                hit += 1
            elif e.length() > tol:
                out.append(_edge_copy(e))
        if hit == 2:
            out.append(cut)
        elif hit:
            raise RuntimeError("the fillet's end face has no corner there")
        ch = _chain(out, 1e2 * tol)
        if ch is None:
            raise RuntimeError("the fillet's end face could not be cut")
        loops.append(ch)
    srf = _surface_copy(face.surface())
    return ext.trim_surface_with_3d_curves_tol(srf, [len(l) for l in loops], [x for l in loops for x in l],
                                               10 * tol, 1e2 * tol)


def _seam_chain_fillet(b, sel, r):
    """b with the open chain of edges sel filleted at radius r by a rolling
    ball (exact circular sections, secfillet) that runs on across tangent
    seams: the faces on each side of the chain are taken as one surface,
    the ball's feet changing face where a rail crosses a seam (seams cross
    the chain slanted, so not where the edges join). The kernel's fillet
    fails (SM_ERR 1001) on such chains at every radius: a bent tube of
    joined lofts, its corner chains crossed by the lofts' seams
    (fillet_open_end.sm.gz). One strip, tangent to the faces along both
    rails; it stops at an open sheet's rim (cut in the rim's plane) or
    against the one face at the chain's end (that face cut along the strip).
    None when the chain isn't like that (_seam_chain_layout); RuntimeError
    when the ball leaves the faces beside the chain (a radius too large for
    them) or the pieces don't stitch."""
    np = _np()
    import math
    import os
    import tempfile
    lo, hi = (np.array(v) for v in b.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    tol = 1e-6 * size
    if not sel:
        return None
    layout = _seam_chain_layout(b, sel, 1e-5 * size)
    if layout is None:
        return None
    verts, P, Q, kinds = layout
    try:
        strip_t, strip, rails, cuts = _seam_strip(b, sel, r, layout, size)
    except RuntimeError as exc:
        if str(exc) != "off":
            raise
        lo_r, hi_r = 0.0, r                # the largest radius that stays on the faces
        for _ in range(5):
            m = 0.5 * (lo_r + hi_r)
            try:
                _seam_strip(b, sel, m, layout, size)
                lo_r = m
            except RuntimeError:
                hi_r = m
        fit = ""
        if lo_r > 0:                       # 3 digits, rounded down
            step = 10.0 ** (math.floor(math.log10(lo_r)) - 2)
            fit = f" (fits up to about {math.floor(lo_r / step) * step:.10g})"
        raise RuntimeError("at this radius the fillet runs over the next edge beside it: the faces along "
                           f"the chain are too narrow{fit}")
    faces = b.faces()
    keys = [_face_key(f) for f in faces]
    tmp = []

    def temp(brep=None):
        fd, path = tempfile.mkstemp(suffix=".sm")
        os.close(fd)
        if brep is not None:
            save(brep, path)
        tmp.append(path)
        return path

    def alone(i):
        part = b.copy()
        ext.delete_faces(part, [f for j, f in enumerate(part.faces()) if j != i])
        return part
    try:
        pieces = {}
        h = max(0.25 * r, 1e-4)
        for key, ids in (("a", P), ("b", Q)):
            rl = rails[key]
            pts = [np.array(rl.point_at(t), float) for t in np.linspace(*rl.parameter_range(), 200)]
            base = b.copy()
            ext.delete_faces(base, [f for j, f in enumerate(base.faces()) if j not in ids])
            sheet = None
            for i in ids:
                f = faces[i]
                if min(f.closest_point(tuple(map(float, p)))[1] for p in pts) > 1e2 * tol:
                    continue                  # the rail doesn't cross this face
                ce = [e for e in f.edges() if any(e == x for x in sel)]
                if not ce:
                    raise RuntimeError("a fillet rail crosses a face away from the edges")
                m = np.array(mid(ce[0]), float)
                q = min(pts, key=lambda p: float(np.linalg.norm(p - m)))
                ref = f.closest_point(tuple(map(float, m + 0.3 * (q - m))))[0]
                if sheet is None:
                    sheet = _rail_sheet(rl, base, h)
                out = temp()
                job_trim({"breps": {"target": temp(alone(i)), "sheet": temp(sheet)}, "xforms": {"target": None},
                          "cutter_breps": ["sheet"], "ref_point": [float(x) for x in ref], "action": "DELETE",
                          "scope": "PICKED", "direction": [0.0, 0.0, 1.0], "out": {"DELETE": out}, "extend": True})
                pieces[i] = load(out)
        for v, (kind, fe), cut in zip((verts[0], verts[-1]), kinds, cuts):
            if kind == "face":
                pieces[fe] = _face_end_piece(alone(fe).faces()[0], v, cut, tol)
        involved = sorted(pieces)
        parts = [pieces[i] for i in involved] + [strip_t]
        rest = b.copy()
        ext.delete_faces(rest, [f for j, f in enumerate(rest.faces()) if j in involved])
        if rest.face_count():
            parts.insert(0, rest)
        open0 = sum(1 for e in b.edges() if len(e.faces()) == 1)
        merged = sm.merge_breps(parts, operation=sm.BooleanOp.MERGE)
        res = sm.stitch_advanced(merged, max(1e-5, 2e-4 * size), squeeze_small_edges=False,
                                 making_manifold_solid=False)[0]
        open1 = sum(1 for e in res.edges() if len(e.faces()) == 1)
        if open1 != open0 + sum(1 for k, _ in kinds if k == "rim"):
            raise RuntimeError("the fillet did not stitch to the faces beside it")
        try:
            sm.unify_normals(res, _widest(res), 100)
        except Exception:
            pass
    finally:
        for path in tmp:
            try:
                os.remove(path)
            except OSError:
                pass
    return res


def job_edge_fillet(job):
    """Fillet / chamfer / blend the edges whose world-space midpoints are given.
    Works on joined sheets and on solids; written back in the object's local space.
    skipped_tangent in the result: picked edges left out (their faces meet tangent)."""
    out = _edge_fillet_job(job)
    if job.get("_skipped_tangent") and isinstance(out, dict):
        out["skipped_tangent"] = job["_skipped_tangent"]
    if job.get("_rims") is not None and isinstance(out, dict):
        out["rims"] = job["_rims"]            # whole rims among the picks, world (steps.store_rims)
    return out


class _EdgeMatch:
    """The edge (of a pool) whose curve passes nearest a point: distances by the
    kernel's closest point, checked against a 33-point polyline (a projection
    that stops at a far local minimum is caught); edges whose bounding box is
    farther than the best two found are skipped. Equally near edges (the point
    where they meet) go by the nearer middle."""

    def __init__(self, edges, mids, pool, size):
        np = _np()
        self.edges, self.mids, self.pool, self.size = edges, mids, list(pool), size
        self.box = {}
        for k in self.pool:
            try:
                lo, hi = (np.array(v, float) for v in edges[k].bounding_box())
            except Exception:
                lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
            self.box[k] = (lo, hi)
        self.polys = {}

    def curve_dist(self, k, q):
        np = _np()
        if k not in self.polys:
            self.polys[k] = np.array(_edge_poly(self.edges[k], 33), float).reshape(-1, 3)
        P = self.polys[k]
        if len(P) < 2:
            d = float(np.linalg.norm(self.mids[k] - q))
        else:
            a, ab = P[:-1], P[1:] - P[:-1]
            t = np.clip(((q - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-300), 0.0, 1.0)
            d = float(np.linalg.norm(a + t[:, None] * ab - q, axis=1).min())
        try:
            d = min(d, float(self.edges[k].closest_point(tuple(float(x) for x in q))[2]))
        except Exception:
            pass
        return d

    def nearest(self, q):
        """(index, distance, distance of the next nearest edge)."""
        np = _np()
        lb = sorted((float(np.linalg.norm(np.maximum(np.maximum(lo - q, q - hi), 0.0))), k)
                    for k, (lo, hi) in ((k, self.box[k]) for k in self.pool))
        got = []
        for b, k in lb:
            if len(got) >= 2 and b > sorted(got)[1][0]:
                break
            got.append((self.curve_dist(k, q), k))
        got.sort()
        tie = 1e-5 * self.size
        near = [k for d, k in got if d <= got[0][0] + tie]
        i = min(near, key=lambda k: float(np.linalg.norm(self.mids[k] - q)))
        di = next(d for d, k in got if k == i)
        rest = [d for d, k in got if k != i]
        return i, di, (min(rest) if rest else float("inf"))


def _follow_rims(job, b, edges, took, size):
    """The edges the picks mean, from those their points took (one each): the
    picks that were a whole smooth rim (job["rims"]) take the whole rim it has
    become, wherever seams cross it by now (rimpick). With none kept yet and
    the picks on their edges, job["_rims"] are the rims among them, for the
    step to keep."""
    import rimpick
    far = job.get("_pick_far")
    try:
        if job.get("rims"):
            return rimpick.follow(sm, b, edges, job["rims"], took, far, size)
        if far is None or all(d <= 1e-4 for d, _ in far):
            job["_rims"] = rimpick.rims_among(b, edges, took)
    except Exception as exc:
        print("rims:", exc, file=sys.stderr)
    return list(dict.fromkeys(took))


def _rim_fillet_merged(b, sel, r):
    """_rim_fillet after the tangent seams that meet the rim's vertices are
    removed where their faces are pieces of one surface (an exact merge: the
    shape stays). A joined Loft Rails body has its band split wherever a wall
    seam meets it, so at every joint of the rim between band and walls two
    tangent seams cross at once: no one face runs along the rim, and the
    kernel fails from a radius of about 0.02 (SM_ERR 1001) and kinks its
    corners by up to 13 deg where it gets through (Test_fillet_ClassA-
    ProtoNurbs.blend, 0.8 m wide). Merged, the band is one face round the
    body and the ball rolls round it. (None, None) when no seam can go or it
    is still no such rim, else as _rim_fillet."""
    np = _np()
    import mergefaces
    lo, hi = (np.array(v, float) for v in b.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    verts = []
    for e in sel:
        t0, t1 = e.parameter_range()
        verts += [np.array(e.point_at(t0), float), np.array(e.point_at(t1), float)]
    verts = np.array(verts)
    seams = []
    for e in b.edges():
        if any(e == x for x in sel) or len(e.faces()) != 2:
            continue
        t0, t1 = e.parameter_range()
        if min(float(np.linalg.norm(verts - np.array(e.point_at(t), float), axis=1).min())
               for t in (t0, t1)) > 1e-5 * size or _edge_max_bend(e) >= TANGENT_DEG:
            continue
        m = _edge_mid(e)
        if m is not None:
            seams.append([float(c) for c in m])
    if not seams:
        return None, None
    try:
        merged, _ = mergefaces.merge(sm, b.copy(), picked=seams, vertices=False)
        if merged is not None:
            try:                                     # (rimfillet copies edges by their CVs: no lines)
                for e in merged.edges():
                    ext.curve_cvs(e.curve())
            except ValueError:
                merged = sm.turn_to_nurbs(merged)
    except Exception:
        return None, None
    if merged is None:
        return None, None
    # the rim on the merged body: the edges that lie along the picked ones
    # (a fixed number of points per edge, distances point by point)
    segs = []
    for e in sel:
        P = np.array(_edge_poly(e, 200), float)
        segs.append((P[:-1], P[1:] - P[:-1]))

    def off(p):
        best = np.inf
        for A, D in segs:
            t = np.clip(np.einsum("ij,ij->i", p - A, D) / np.maximum(np.einsum("ij,ij->i", D, D), 1e-300), 0.0, 1.0)
            best = min(best, float(np.linalg.norm(A + D * t[:, None] - p, axis=1).min()))
        return best
    chain = [e for e in merged.edges()
             if len(e.faces()) == 2 and all(off(np.array(p, float)) <= 1e-4 * size for p in _edge_poly(e, 7)[1:-1])]
    if len(chain) < 2:
        return None, None
    return _rim_fillet(merged, chain, r)


def _partial_fillet(b, sel, r, job, size):
    """((b with the picked edges sel filleted at radius r, what was done), None) when they are
    only part of a tangent chain -- the edge carries on sharp past both ends of the pick --
    with job["ends"] (CAP / RUNOUT / SETBACK, partialfillet.py) at those ends; (None, None)
    when they are not; (None, why) when the fillet does not fit. The kernel fails on such
    picks across tangent seams (SM_ERR 1001: a joined Loft Rails body's rims) or carries the
    fillet on past the vertex and leaves its end open."""
    import partialfillet
    try:
        partialfillet.Layout(sys.modules[__name__], b, sel, size,
                             float(job.get("chain_angle") or partialfillet.CHAIN_DEG))
    except partialfillet.NotPartial:
        return None, None
    W = sys.modules[__name__]
    ends = (job["ends"], job["ends"])
    sb = job.get("ends_setback")
    try:
        bm, chain = partialfillet.merged_body(W, b, sel, size)
        tries = [(bm, chain)] + ([(b, sel)] if bm is not b else [])
        last = None
        for body, es in tries:
            try:
                L = partialfillet.Layout(W, body, es, size, float(job.get("chain_angle") or partialfillet.CHAIN_DEG))
                return partialfillet.assemble(partialfillet.Build(W, L, r, ends, float(sb) if sb else None)), None
            except partialfillet.NotPartial:
                continue
            except (partialfillet.NoFit, RuntimeError, ValueError) as exc:
                last = exc
        return None, (str(last) if last is not None else None)
    except Exception as exc:
        return None, str(exc)


def _edge_fillet_job(job):
    np = _np()
    b = world_brep(job, "target")
    b_orig = b.copy() if job.get("class_a") else None
    b_ring = b.copy()
    edges = b.edges()
    mids = []
    for e in edges:
        m = _edge_mid(e)
        mids.append(np.array(m) if m is not None else np.array([np.inf] * 3))
    mids = np.array(mids)
    lo, hi = (np.array(v) for v in b.bounding_box())
    # history rebuilds: upstream edits move the edges, so match more loosely
    tol = (0.08 if job.get("loose") else 1e-3) * (float(np.linalg.norm(hi - lo)) or 1.0)
    shared_idx = [i for i, e in enumerate(edges) if len(e.faces()) == 2]
    size = float(np.linalg.norm(hi - lo)) or 1.0
    match = _EdgeMatch(edges, mids, shared_idx, size) if job.get("loose") and shared_idx else None
    took = []                                 # the edge each point took
    for m in job["edge_mids"]:
        d = np.linalg.norm(mids - np.array(m), axis=1)
        if match is not None:     # history rebuild: the edge that CAN be filleted nearest the point
            # by the edges' curves, not their middles: an earlier step that lengthens or shortens
            # an edge moves its middle, not the edge (Blend Files/fillet change issue .blend)
            i, d1, d2 = match.nearest(np.array(m, float))
            job.setdefault("_pick_far", []).append([d1 / size, d2 / size])
        else:
            i = int(np.argmin(d))
        if d[i] > tol and not job.get("loose"):
            raise RuntimeError("an edge could not be found again (did the object change?)")
        if len(edges[i].faces()) != 2:
            raise RuntimeError("only edges shared by two faces can be filleted -- Join the surfaces first")
        took.append(i)
    picked = _follow_rims(job, b, edges, took, size)
    sel = [edges[i] for i in picked]
    # an edge where the faces meet tangent (a fillet's or blend's seam) has no
    # corner to round off: the kernel only says SM_ERR_INVALID_INPUT there
    smooth = [e for e in sel if _edge_max_bend(e) < TANGENT_DEG]
    if smooth:
        if len(smooth) == len(sel):
            raise RuntimeError(("the faces meet tangent along " + ("this edge" if len(sel) == 1 else "these edges")
                                + ": no corner to fillet or chamfer (the seam of a fillet or blend -- "
                                  "edit that fillet's step, or Remove Fillets first)"))
        sel = [e for e in sel if all(e is not x for x in smooth)]
        job["_skipped_tangent"] = len(smooth)
    sel = _chain_order(sel, 1e-5 * size)
    if job.get("shape") == "SOFT":
        return _soft_edge_fillet(job, b, b_ring, sel)
    xsect = {"CHAMFER": 0, "CIRCULAR": 1, "BLEND": 2}[job.get("shape", "CIRCULAR")]
    r0 = float(job["radius"])
    r1 = job.get("end_radius")
    chord_info = chord_note = None
    setback = None
    if xsect == 0 and job.get("setback") and not job.get("chord"):
        # a chamfer sized by how far its rails sit from the edge on each face
        db = job.get("distance_b")
        if db is not None and abs(float(db) - r0) > 1e-9 * max(r0, float(db)):
            return _two_distance_chamfer(job, b, b_ring, sel, r0, float(db), bool(job.get("flip")))
        # one distance: the kernel's chamfer runs between a ball's feet, r / tan(th / 2)
        # from the edge (th the angle between the faces' normals)
        tans = _edge_half_tans(sel)
        k = float(np.mean(tans))
        if float(max(tans)) - float(min(tans)) > 1e-3 * k and r1 is None:
            # edges at different angles (a puck's square top rim and its bevelled
            # bottom one): one ball would set each back a different distance --
            # exact sections or planar prisms where they apply, the ball otherwise
            try:
                return _two_distance_chamfer(job, b, b_ring, sel, r0, r0, False)
            except Exception:
                pass
        setback = (r0 * float(min(tans)) / k, r0 * float(max(tans)) / k)
        r0, r1 = r0 / k, (float(r1) / k if r1 is not None else None)
    if job.get("chord") and not (r1 is not None and abs(float(r1) - r0) > 1e-12):
        shape = {0: "LINEAR", 1: "CIRCULAR"}.get(xsect) or {1: "G1", 2: "G2", 3: "G3"}.get(int(job.get("continuity", 1)))
        sec, chord_note = None, None
        if shape and abs(float(job.get("thumbweight", 1.0)) - 1.0) < 1e-9:
            try:
                sec = _section_edge_fillet(b, sel, float(job["chord"]), shape)
                if sec is None:
                    chord_note = "the fillets meet another face or each other: one ball radius per edge"
            except Exception as exc:
                chord_note = f"exact chord failed ({exc}): one ball radius per edge"
        if sec is not None:
            r, info = sec
            try:
                solid = bool(r.is_manifold_solid())
            except Exception:
                solid = False
            new_faces = []
            try:
                on_in = _input_test(b_ring)
                for f in r.faces():
                    if not on_in(f):
                        q = f.interior_point()
                        new_faces.append([float(q.x), float(q.y), float(q.z)] if hasattr(q, "x") else [float(x) for x in q])
            except Exception:
                new_faces = []
            save(to_local(r, job.get("xforms", {}).get("target")), job["out"]["result"])
            return {"edges": len(sel), "faces": r.face_count(), "solid": solid, "new_faces": new_faces, "rings": [],
                    "rims_only": False, "radius": info["radius"][1], "radius_range": info["radius"],
                    "chord": info["chord"], "sections": info["sections"]}
    if job.get("chord"):
        # chord = distance between the rails = 2 r sin(theta / 2), theta = the
        # angle between the two faces' normals across the edge
        c = float(job["chord"])
        th = []
        for e in sel:
            t0, t1 = e.parameter_range()
            for t in np.linspace(t0, t1, 9)[1:-1]:
                p = np.array(e.point_at(t), float)
                n0, n1 = (_face_normal(fc, p) for fc in e.faces()[:2])
                th.append(float(np.arccos(np.clip(n0 @ n1, -1.0, 1.0))))
        th = np.maximum(np.array(th), np.radians(1.0))       # (a smooth edge needs no fillet)
        rs = c / (2.0 * np.sin(0.5 * th))
        r0, r1 = float(np.mean(rs)), None
        chord_info = True             # measured on the kernel's fillet below
    partial_note = None
    if (job.get("ends") in ("CAP", "RUNOUT", "SETBACK") and xsect == 1 and chord_info is None
            and (r1 is None or abs(float(r1) - r0) <= 1e-12) and not job.get("class_a")):
        # part of a tangent chain: the fillet's ends where the edge carries on sharp
        x, partial_note = _partial_fillet(b, sel, r0, job, size)
        if x is not None:
            out, info = x
            res = _edge_fillet_out(job, b_ring, out, len(sel), exact=True)
            res["partial"] = info
            return res
        if partial_note:
            # the kernel would carry the fillet on past the ends (open) or fail 1001: its
            # result ignores the ends asked for, so the refusal stands
            raise RuntimeError(f"no fillet of this radius on these edges: {partial_note}. Try a smaller radius")
    def call(bb, ss):
        if r1 is not None and abs(float(r1) - r0) > 1e-12:
            return sm.variable_radius_fillet(bb, ss, start_radius=r0, end_radius=float(r1), xsect_type=xsect,
                                             continuity=int(job.get("continuity", 1)))
        return sm.fillet_edges(bb, ss, radius=r0, xsect_type=xsect, continuity=int(job.get("continuity", 1)),
                               thumbweight=float(job.get("thumbweight", 1.0)))
    sel_mids, no_fit = [_edge_mid(e) for e in sel], None
    if (xsect == 1 and (r1 is None or abs(float(r1) - r0) <= 1e-12) and chord_info is None
            and not job.get("class_a") and job.get("exact", True)):
        x = _exact_tool_fillets(b, sel, r0)       # edges of one curved face: exact rolling-ball fillets
        if x is not None:
            return _edge_fillet_out(job, b_ring, x, len(sel), exact=True)
        x, no_fit = _rim_fillet(b, sel, r0)       # a whole rim across tangent seams (a cut SubD body)
        if x is None and no_fit is None:          # ... seams on both sides (a joined Loft Rails band)
            x, no_fit = _rim_fillet_merged(b, sel, r0)
        if x is not None:
            return _edge_fillet_out(job, b_ring, x, len(sel), exact=True)
    first = None
    try:
        r = call(b, sel)
    except Exception as exc:
        if "SM_ERR" not in str(exc):
            raise
        r, first = None, exc
    if (r is None or r.face_count() == 0) and len(sel) > 1:
        # the kernel takes a chain one way round and not the other ([13, 4, 26] works,
        # [26, 4, 13] fails on Proto_nurbs-01.blend): the edges in reverse, on a fresh copy
        # (a failed fillet may leave its input changed)
        try:
            bb = b_ring.copy()
            es = bb.edges()
            em = np.array([_edge_mid(e) if _edge_mid(e) is not None else [np.inf] * 3 for e in es], float)
            ss = [es[int(np.argmin(np.linalg.norm(em - np.array(m, float), axis=1)))] for m in reversed(sel_mids)]
            r = call(bb, ss)
        except Exception as exc:
            if "SM_ERR" not in str(exc):
                raise
            r = None
    if r is None or r.face_count() == 0:
        # again with the faces round the fillets' ends continued past the picked edges' vertices
        size = float(np.linalg.norm(hi - lo)) or 1.0
        rmax = max(r0, float(r1) if r1 is not None else 0.0)
        try:
            r = _fillet_on_continued(b_ring, sel_mids, call, (2.0 * rmax, 4.0 * rmax, rmax, 0.1 * size),
                                     1e-6 * size)
        except Exception as exc:
            if "SM_ERR" not in str(exc):
                raise
            r, first = None, first or exc
        if ((r is None or r.face_count() == 0) and xsect == 1 and chord_info is None
                and (r1 is None or abs(float(r1) - r0) <= 1e-12)):
            # a chain crossed by tangent seams (joined lofts): our own rolling ball across them
            bs = b_ring.copy()
            x = _seam_chain_fillet(bs, _edges_at_mids(bs, sel_mids, 1e-6 * size), r0)
            if x is not None:
                r = x
        if no_fit and (r is None or r.face_count() == 0):
            raise RuntimeError(f"no fillet of this radius on the rim: {no_fit}. Try a smaller radius")
        if r is None and first is not None:
            raise first
    if r is None or r.face_count() == 0:
        raise RuntimeError("the kernel returned no result (radius too large for the neighbouring faces?)")
    r = _fix_coiled_faces(b_ring, _fix_ring_faces(b_ring, r))
    if _is_solid(b_ring) and not _is_solid(r):  # the kernel's corner slivers on a curved face: closed
        r = _drop_ears(r, float(np.linalg.norm(hi - lo)) or 1.0)
    if not _is_solid(b_ring):                   # fillets carried on past an open sheet's rim: cut back
        r = _trim_open_ends(b_ring, r, size)
    rings = []
    if r1 is None or abs(float(r1) - r0) <= 1e-12:
        # rims (Class-A or not): one smooth ring each; Class-A leaves them be
        r, rings = _smooth_rings(b_ring, r, xsect, r0)
    rims_only = False
    if rings:            # every fillet face is a rebuilt ring: Class-A has nothing left to do
        on_in = _input_test(b_ring)
        rims_only = sum(1 for f in r.faces() if not on_in(f)) == len(rings)
    class_a = None
    if job.get("class_a"):
        r, class_a = _class_a(b_orig, r, job, xsect, r0 if r1 is None or abs(float(r1) - r0) <= 1e-12 else None,
                              skip=[g["at"] for g in rings])
        if rings:
            class_a["rings"] = [{k: v for k, v in g.items() if k != "at"} for g in rings]
    try:
        solid = bool(r.is_manifold_solid())
    except Exception:
        solid = False
    new_faces = []                        # a point inside each face the fillet made (world): its panel highlights them
    try:
        on_in = _input_test(b_ring)
        for f in r.faces():
            if not on_in(f):
                q = f.interior_point()
                new_faces.append([float(q.x), float(q.y), float(q.z)] if hasattr(q, "x") else [float(x) for x in q])
    except Exception:
        new_faces = []
    try:                                  # (Mesh to BREP's fillets) the planes beside it: down to what is left
        on_in = _input_test(b_ring) if job.get("shrink_planes") else None
        if on_in is not None:
            r = _shrink_planes(r, lambda f: on_in(f) and any(not on_in(g) for e in f.edges() for g in e.faces()))
    except Exception:
        pass
    ch = _measured_chords(b_ring, r) if chord_info is not None else None    # (world: before to_local moves r)
    save(to_local(r, job.get("xforms", {}).get("target")), job["out"]["result"])
    out = {"edges": len(sel), "faces": r.face_count(), "solid": solid, "new_faces": new_faces,
           "rings": [{k: v for k, v in g.items() if k != "at"} for g in rings], "rims_only": rims_only}
    if setback is not None:
        out["setback"] = setback
        out["radius"] = r0
    if chord_info is not None:
        out["radius"] = r0
        if ch is not None:
            out["chord"] = ch
            if chord_note and ch[2] - ch[0] > 1e-3 * ch[1]:     # one radius is exact where the angle holds
                out["chord_note"] = chord_note
    if class_a is not None:
        out["class_a"] = class_a
    return out


def _new_face_points(before, r):
    """A point inside each face of r that is not one of before's (world)."""
    out = []
    try:
        on_in = _input_test(before)
        for f in r.faces():
            if not on_in(f):
                q = f.interior_point()
                out.append([float(q.x), float(q.y), float(q.z)] if hasattr(q, "x") else [float(x) for x in q])
    except Exception:
        return []
    return out


def _soft_edge_fillet(job, b, b_ring, sel):
    """Soft fillet (softfillet.py) of the picked edges, minimum radius
    job['radius'], job['smoothing'], G2 / G3 (job['continuity']). Edges whose
    fillets end at the sheet's boundary or close on themselves are built from
    exact sections, each sized from its own angle (secfillet). Otherwise the
    kernel's circular fillet, its ball sized from the mean angle, gives the
    rails, and every fillet strip is rebuilt with soft sections between them
    (classa); the corner patches where fillets meet are removed, and the
    openings left for Square (G2, Match Neighbours)."""
    np = _np()
    import math
    import softfillet
    cont = 3 if int(job.get("continuity", 2)) >= 3 else 2
    R = float(job["radius"])
    smooth = softfillet.clamp_smoothing(float(job.get("smoothing", 0.6)), cont)
    shape = "SOFT3" if cont == 3 else "SOFT2"
    xf = job.get("xforms", {}).get("target")
    note = None
    try:
        sec = _section_edge_fillet(b, sel, 2.0 * softfillet.ball_radius(R, 0.5 * math.pi, smooth, cont), shape,
                                   soft=(R, smooth))
    except Exception as exc:
        sec, note = None, f"exact sections failed ({exc}): kernel rails"
    if sec is not None:
        r, info = sec
        try:
            solid = bool(r.is_manifold_solid())
        except Exception:
            solid = False
        new_faces = _new_face_points(b_ring, r)
        save(to_local(r, xf), job["out"]["result"])
        return {"edges": len(sel), "faces": r.face_count(), "solid": solid, "new_faces": new_faces, "rings": [],
                "rims_only": False, "radius": R, "ball_radius": info["radius"], "min_radius": info["min_radius"],
                "smoothing": smooth, "sections": info["sections"], "soft": "sections"}
    # the kernel's rails: one ball for all the edges, from their mean angle
    th = []
    for e in sel:
        t0, t1 = e.parameter_range()
        for t in np.linspace(t0, t1, 9)[1:-1]:
            p = np.array(e.point_at(t), float)
            n0, n1 = (_face_normal(fc, p) for fc in e.faces()[:2])
            th.append(float(np.arccos(np.clip(n0 @ n1, -1.0, 1.0))))
    turn = max(float(np.mean(th)), math.radians(2.0))
    rho = softfillet.ball_radius(R, turn, smooth, cont)
    r = sm.fillet_edges(b, sel, radius=rho, xsect_type=1, continuity=1, thumbweight=1.0)
    if r is None or r.face_count() == 0:
        raise RuntimeError("the kernel returned no result (radius too large for the neighbouring faces?)")
    r = _fix_coiled_faces(b_ring, _fix_ring_faces(b_ring, r))
    import classa
    on_in = _input_test(b_ring)
    fil = [i for i, f in enumerate(r.faces()) if not on_in(f)]
    keep = r.copy()
    try:
        out, rep = classa.rebuild_body(r, sm, fil, kind="SOFT", cont=cont,
                                       tol=float(job.get("ca_tolerance", 1e-4)),
                                       ang_tol=float(job.get("ca_angle", 0.1)),
                                       max_degree=max(int(job.get("ca_degree", 7)), softfillet.degree_of(cont)),
                                       max_spans=int(job.get("ca_spans", 8)), radius=rho, soft=(smooth, cont))
    except Exception as exc:
        raise RuntimeError(f"the soft sections failed ({exc})")
    if isinstance(rep, list) or not rep.get("patches"):
        raise RuntimeError("no fillet strip could be rebuilt with soft sections")
    lo, hi = (np.array(v) for v in out.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    sl = [f for f in out.faces() if f.area() < 1e-10 * size * size]
    if sl:
        ext.delete_faces(out, sl)
        out = sm.stitch_advanced(out, rep["stitch_tol"], squeeze_small_edges=False, making_manifold_solid=False)[0]
    lamina = sum(1 for e in out.edges() if len(e.faces()) == 1)
    nonman = sum(1 for e in out.edges() if len(e.faces()) > 2)
    if lamina > rep["lamina_before"] + rep["opening_edges"] or nonman:
        raise RuntimeError(f"the soft strips did not stitch back ({lamina - rep['lamina_before']} open, "
                           f"{nonman} non-manifold edges)")
    try:
        solid = bool(out.is_manifold_solid())
    except Exception:
        solid = False
    peaks = [x["min_radius"] for x in rep["faces"] if "min_radius" in x]
    res = {"edges": len(sel), "faces": out.face_count(), "solid": solid, "new_faces": _new_face_points(b_ring, out),
           "rings": [], "rims_only": False, "radius": R, "ball_radius": (rho, rho, rho), "smoothing": smooth,
           "soft": "kernel rails", "openings": rep["openings"], "patches": rep["patches"],
           "class_a": {k: v for k, v in rep.items() if k in ("faces", "patches", "openings")}}
    if peaks:
        res["min_radius"] = (min(p[0] for p in peaks), max(p[1] for p in peaks))
    if note:
        res["note"] = note
    del keep
    save(to_local(out, xf), job["out"]["result"])
    return res


def _open_edge_count(b):
    """Open (one-face) edges of b, not counting seams (an edge a face's own
    loop uses twice)."""
    n = 0
    seams = set()
    for f in b.faces():
        seen = set()
        for loop in f.boundary_loops():
            for e, _ in loop:
                k = id(e) if _edge_mid(e) is None else tuple(round(float(v), 7) for v in _edge_mid(e))
                if k in seen:
                    seams.add(k)
                seen.add(k)
    for e in b.edges():
        m = _edge_mid(e)
        k = id(e) if m is None else tuple(round(float(v), 7) for v in m)
        if len(e.faces()) < 2 and k not in seams:
            n += 1
    return n


def _fix_ring_faces(before, r):
    """The kernel's chamfer and blend fillets of a CLOSED edge (the rim of a
    cylinder) come back with a broken trim: the face is bounded by the two
    closed rails but has no seam, so it covers a sliver of its surface and the
    fillet shows as a gap. The surface itself spans exactly rail to rail all
    the way round, so such a face is replaced by its untrimmed surface and
    stitched back in. Keeps r when that does not stitch as well."""
    np = _np()
    orig = {_surface_key(f.surface()) for f in before.faces()}
    bad = []
    for f in r.faces():
        loops = f.boundary_loops()
        if len(loops) < 2 or any(len(lp) != 1 for lp in loops):
            continue                       # only rings bounded by closed rails alone
        try:
            if _surface_key(f.surface()) in orig:
                continue                   # an input face (a tube with two rims)
            nat = ext.brep_from_surface(f.surface())
            if f.area() < 0.5 * nat.faces()[0].area():
                bad.append((f, nat))
        except Exception:
            continue
    if not bad:
        return r
    lo, hi = (np.array(v) for v in r.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    out = r.copy()
    try:
        drop = [f for f in out.faces() for g, _ in bad if _surface_key(f.surface()) == _surface_key(g.surface())]
        ext.delete_faces(out, drop)
        for _, nat in bad:
            ext.append_brep(out, nat)
        before_open = _open_edge_count(r)
        for tol in (1e-6 * size, 1e-5 * size, 1e-4 * size):
            st = sm.stitch_advanced(out.copy(), tol, squeeze_small_edges=False, making_manifold_solid=False)[0]
            if _open_edge_count(st) <= before_open and st.face_count() == r.face_count():
                try:
                    sm.unify_normals(st, _widest(st), 100)
                except Exception:
                    pass
                return st
    except Exception:
        pass
    return r


def _fix_coiled_faces(before, r):
    """The kernel's fillet can carry a neighbouring face on over a surface of
    its own that coils round past the input's ends (a half cylinder grown into
    one and a half turns), the trim then covering the face more than once: the
    face has the wrong area and fails to mesh -- a hole in the solid. Each
    face of r that lies on an input face's surface without being that surface
    is trimmed out of the input's surface again by its own 3D edges; where
    that gives another area the kernel's face is the broken one and the
    re-trimmed face takes its place. Keeps r when that does not stitch as well."""
    np = _np()
    lo, hi = (np.array(v) for v in before.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    tol = 1e-5 * size
    origs = [(_surface_key(f.surface()), f.surface()) for f in before.faces()]
    keys = {k for k, _ in origs}
    carriers = {}
    swap = []
    try:
        for i, f in enumerate(r.faces()):
            if _surface_key(f.surface()) in keys:
                continue
            q = f.interior_point()
            pts = [(q.x, q.y, q.z) if hasattr(q, "x") else tuple(q)]
            for e in f.edges():
                t0, t1 = e.parameter_range()
                pts += [tuple(map(float, e.point_at(t))) for t in np.linspace(t0, t1, 7)]
            for k, (_, S) in enumerate(origs):
                if k not in carriers:      # (copies: the kernel adopts a surface it is given)
                    carriers[k] = ext.brep_from_surface(_surface_copy(S))
                if any(carriers[k].faces()[0].closest_point(tuple(map(float, p)))[1] > tol for p in pts):
                    continue
                loops = [_chain([_edge_copy(e) for e, _ in lp], 10 * tol) for lp in f.boundary_loops()]
                if not loops or any(lp is None for lp in loops):
                    break
                try:
                    cand = ext.trim_surface_with_3d_curves_tol(_surface_copy(S), [len(lp) for lp in loops],
                                                               [c for lp in loops for c in lp], 10 * tol, 1e2 * tol)
                except Exception:
                    break
                # both areas to 1e-6: the default area() is ~0.1 % off on a curved face, so a sound
                # face (the kernel's transposed copy of a revolve's disc) was swapped for a re-trim
                # the kernel's next fillet crashed on
                a = f.area(1e-6)
                if cand.face_count() == 1 and abs(cand.area(1e-6) - a) > 1e-3 * a:
                    swap.append((i, cand))
                break
        if not swap:
            return r
        out = r.copy()
        faces = out.faces()
        ext.delete_faces(out, [faces[i] for i, _ in swap])
        for _, cand in swap:
            ext.append_brep(out, cand)
        open_before, solid = _open_edge_count(r), bool(r.is_manifold_solid())
        for t in (tol, 10 * tol):
            st = sm.stitch_advanced(out.copy(), t, squeeze_small_edges=False, making_manifold_solid=False)[0]
            if st.face_count() == r.face_count() and _open_edge_count(st) <= open_before \
                    and (bool(st.is_manifold_solid()) or not solid):
                try:
                    sm.unify_normals(st, _widest(st), 100)
                except Exception:
                    pass
                return st
    except Exception:
        pass
    return r


def _input_test(before):
    """on_input(face): face is one of `before`'s faces (maybe trimmed or
    merged), not a new fillet face."""
    np = _np()
    orig = {_surface_key(f.surface()) for f in before.faces()}
    lo, hi = (np.array(v) for v in before.bounding_box())
    tol = 1e-6 * (float(np.linalg.norm(hi - lo)) or 1.0)

    def on_input(f):
        if _surface_key(f.surface()) in orig:
            return True
        try:
            p = f.interior_point()
        except Exception:
            return False
        p = (p.x, p.y, p.z) if hasattr(p, "x") else tuple(p)
        return dist_to_brep(p, before) < tol
    return on_input


def _periodic_basis(n, p, ts, der=0):
    """Uniform periodic B-spline basis (n functions, n spans on [0, 1))."""
    import classa
    np = _np()
    B = classa.basis(np.arange(-p, n + p + 1) / n, p, np.asarray(ts, float) % 1.0, der)
    out = np.zeros((B.shape[0], n))
    for j in range(B.shape[1]):
        out[:, j % n] += B[:, j]
    return out


RING_DEGREE = 5          # along a rebuilt ring: curvature ripple ~1e-5 with 12-16 spans (cubic: ~1e-2)


def _ring_surface(face, is_fillet, kind, radius, size):
    """One smooth closed surface for a kernel fillet face that runs all round a
    closed edge, or None. Sections are exact (rolling ball; the Blend profile
    with the kernel's own fullness), at even arc length all round. When they
    are all one section turned about an axis, the ring is that section's exact
    surface of revolution (_revolved_ring); otherwise they are fitted along the
    ring with a uniform periodic degree-5 B-spline (C4 across the seam, evenly
    spaced CVs), the fewest spans within 1e-6 of the size. Returns (surface,
    description for the report) or None."""
    import classa
    np = _np()
    lay = classa.face_layout(face, sm, is_fillet)
    if isinstance(lay, str) or not lay.get("closed"):
        return None
    # a ring has no ends: its seam is just one of its sections (classa turns
    # the sections near an end into the end's plane, over 30% of the length
    # each way -- on a ring that tilts a third of them, by up to ~7 deg)
    lay["T_end"] = (None, None)
    d = ext.surface_cvs(lay["surf"])
    m = d["degree_u"] if lay["across"] == "u" else d["degree_v"]
    kcv = [d["count_v"], d["count_u"]] if lay["across"] == "u" else [d["count_u"], d["count_v"]]   # along x across
    blend_k = None
    if kind == "BLEND":
        if not (3 <= m <= 9 and m % 2 == 1):
            return None
        ks = classa.blend_fullness(lay, sm, m)
        if not ks:
            return None
        blend_k = float(np.median(ks))
    secs, _ = classa._sample_along(lay, kind, m, sm, radius, n=385, blend_k=blend_k)
    X = (secs[..., :3] / secs[..., 3:4]).mean(axis=1)
    gaps = np.linalg.norm(np.diff(X, axis=0), axis=1)
    h = float(np.median(gaps))
    # the kernel's ring face may stop a little short of its start or run a
    # little past it: drop the last sections that lie at (or past) the first
    t0 = (X[1] - X[0]) / (np.linalg.norm(X[1] - X[0]) or 1.0)
    keep = len(X)
    while keep > len(X) // 2 and (X[0] - X[keep - 1]) @ t0 < 0.5 * h:
        keep -= 1
    secs, X = secs[:keep], X[:keep]
    seg = np.r_[np.linalg.norm(np.diff(X, axis=0), axis=1), np.linalg.norm(X[0] - X[-1])]
    if seg.max() > 3.0 * h:
        return None                               # not one even loop of sections
    nrows = secs.shape[1]
    rev = _revolved_ring(secs, 1e-6 * size)
    if rev is not None:
        return rev, {"ring": "revolution", "round": 9, "kernel_cvs": kcv}
    s = np.r_[0.0, np.cumsum(seg[:-1])] / seg.sum()
    Q = secs.reshape(keep, -1)
    us = np.linspace(0.0, 1.0, 9)
    Xs = classa.eval_sections(secs, us)
    p, tol = RING_DEGREE, 1e-6 * size
    fit = None
    for n in (8, 12, 16, 24, 32, 48, 64):
        if 5 * n > keep:
            break
        C = np.linalg.lstsq(_periodic_basis(n, p, s), Q, rcond=None)[0]
        F = (_periodic_basis(n, p, s) @ C).reshape(secs.shape)
        if (F[..., 3] <= 0).any():
            continue
        if float(np.linalg.norm(classa.eval_sections(F, us) - Xs, axis=2).max()) <= tol:
            fit = (n, C)
            break
    if fit is None:
        return None
    n, C = fit
    # the same spline on a clamped knot vector (a periodic spline restricted to
    # [0, 1] lies in that space: the change of basis is exact)
    Uc = [0.0] * (p + 1) + [k / n for k in range(1, n)] + [1.0] * (p + 1)
    ss = np.linspace(0.0, 1.0, 20 * n + 1)
    Bc = classa.basis(Uc, p, ss)
    P = (np.linalg.lstsq(Bc, _periodic_basis(n, p, ss), rcond=None)[0] @ C).reshape(n + p, nrows, 4)
    pts, wts = [], []
    for i in range(nrows):                        # u = across (Bezier), v = along the ring
        for j in range(n + p):
            hj = P[j, i]
            pts.append(tuple(float(x) for x in hj[:3] / hj[3]))
            wts.append(float(hj[3]))
    rational = any(abs(w - 1.0) > 1e-12 for w in wts)
    return (ext.surface_from_cvs(nrows - 1, p, pts, [0.0] * nrows + [1.0] * nrows, Uc, wts if rational else None),
            {"ring": "periodic", "round": n + p, "degree": p, "kernel_cvs": kcv})


def _revolved_ring(secs, tol):
    """When every section is the same one turned about an axis (the rim of a
    cylinder, cone or any revolved part), the exact surface of revolution of
    that section: rational, 9 CVs round (the circle's own), its seam where
    the kernel's was. None when the sections differ by more than tol."""
    np = _np()
    X = secs[..., :3] / secs[..., 3:4]                    # (N, rows, 3)
    R0 = X[:, 0]
    m0 = R0.mean(axis=0)
    _, _, vt = np.linalg.svd(R0 - m0)
    a = vt[2]
    if np.abs((R0 - m0) @ a).max() > tol:
        return None                                       # the rail is not planar
    e1, e2 = vt[0], vt[1]
    if np.cross(a, R0[0] - m0) @ (R0[1] - R0[0]) < 0:
        a = -a                                            # turn the way the sections run (as the kernel face)
    xy = np.c_[(R0 - m0) @ e1, (R0 - m0) @ e2]
    A = np.c_[2.0 * xy, np.ones(len(xy))]
    cx, cy, _ = np.linalg.lstsq(A, (xy ** 2).sum(axis=1), rcond=None)[0]
    c = m0 + cx * e1 + cy * e2
    D = X - c
    z = D @ a                                              # (N, rows)
    rad = D - z[..., None] * a
    r = np.linalg.norm(rad, axis=2)
    if r.min() < tol:
        return None                                       # a row on the axis
    x0 = rad[:, :1] / r[:, :1, None]                       # each section's own radial direction
    y0 = np.cross(a, x0)
    phi = np.arctan2((rad * y0).sum(axis=2), (rad * x0).sum(axis=2))
    w = secs[..., 3]
    if (np.ptp(r, axis=0).max() > tol or np.ptp(z, axis=0).max() > tol
            or (np.ptp(phi, axis=0) * r.max(axis=0)).max() > tol or np.ptp(w, axis=0).max() > 1e-6):
        return None
    rm, zm, pm, wm = r.mean(axis=0), z.mean(axis=0), phi.mean(axis=0), w.mean(axis=0)
    xs = x0[0, 0]
    ys = np.cross(a, xs)
    s2 = np.sqrt(0.5)
    pts, wts = [], []
    for i in range(secs.shape[1]):                         # u = across (the section), v = round
        for k in range(9):
            ang = pm[i] + k * np.pi / 4.0
            rr = rm[i] if k % 2 == 0 else rm[i] / s2
            q = c + zm[i] * a + rr * (np.cos(ang) * xs + np.sin(ang) * ys)
            pts.append(tuple(float(x) for x in q))
            wts.append(float(wm[i] * (1.0 if k % 2 == 0 else s2)))
    nr = secs.shape[1]
    return ext.surface_from_cvs(nr - 1, 2, pts, [0.0] * nr + [1.0] * nr,
                                [0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0], wts)


def _smooth_rings(before, r, xsect, radius):
    """The kernel's fillet round a CLOSED edge (a cylinder's rim) is one dense
    face (150-200 CVs along it, knots of multiplicity 3: only C0 inside) whose
    section shape follows the base surfaces' parametrisation, so it differs a
    little all the way round: on a round part the curvature map shows blobs
    and the CVs bunch up unevenly, most of all at the seam. Each such face is
    rebuilt as one smooth closed surface (_ring_surface) and stitched back in.
    Keeps r (and that face) when anything misses. Returns (brep, rings): one
    description per rebuilt ring, with "at" = a point inside it (to find the
    face again after the stitch)."""
    np = _np()
    kind = {0: "CHAMFER", 1: "CIRCULAR", 2: "BLEND"}[xsect]
    lo, hi = (np.array(v) for v in r.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    on_input = _input_test(before)
    fil = [f for f in r.faces() if not on_input(f)]
    if not fil:
        return r, []
    import classa

    def is_fillet(f):
        return any(classa._same_face(f, g) for g in fil)
    new = []
    for f in fil:
        try:
            res = _ring_surface(f, is_fillet, kind, radius, size)
        except Exception:
            res = None
        if res is not None:
            surf, desc = res
            (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
            desc["at"] = [float(x) for x in surf.evaluate(0.5 * (u0 + u1), 0.5 * (v0 + v1))]
            new.append((_surface_key(f.surface()), surf, desc))
    if not new:
        return r, []
    try:
        out = r.copy()
        keys = {k for k, _, _ in new}
        ext.delete_faces(out, [f for f in out.faces() if _surface_key(f.surface()) in keys])
        for _, surf, _ in new:
            ext.append_brep(out, ext.brep_from_surface(surf))
        open0 = _open_edge_count(r)
        for tol in (1e-6 * size, 1e-5 * size):
            st = sm.stitch_advanced(out.copy(), tol, squeeze_small_edges=False, making_manifold_solid=False)[0]
            if _open_edge_count(st) <= open0 and st.face_count() == r.face_count():
                try:      # agree with the original faces (the new one may face either way)
                    base = [f for f in st.faces() if on_input(f)] or st.faces()
                    sm.unify_normals(st, _widest(st, base), 100)
                except Exception:
                    pass
                return st, [desc for _, _, desc in new]
    except Exception:
        pass
    return r, []


def _face_normal(face, p):
    """Unit outward normal of face at (near) the point p."""
    np = _np()
    _, uvs, _ = sm.surface_closest_point(face.surface(), tuple(float(x) for x in p))
    uv = uvs[0]
    n = np.array(face.outward_normal_at_uv(*((uv.x, uv.y) if hasattr(uv, "x") else uv)), float)
    return n / (np.linalg.norm(n) or 1.0)


def _surface_key(surf):  # noqa: E302
    d = ext.surface_cvs(surf)
    return (d["degree_u"], d["degree_v"], d["count_u"], d["count_v"],
            tuple(round(c, 9) for p in d["points"] for c in p))


def _class_a(before, r, job, xsect, radius, skip=()):
    """Rebuild the kernel's dense fillet faces as single-span patches
    (kernel/classa.py). Keeps the kernel result if anything goes wrong.
    Faces through a point of `skip` (rims already rebuilt as one smooth
    ring, _smooth_rings) are left as they are."""
    import classa
    np = _np()
    orig = {_surface_key(f.surface()) for f in before.faces()}
    lo, hi = (np.array(v) for v in before.bounding_box())
    tol = 1e-6 * (float(np.linalg.norm(hi - lo)) or 1.0)

    def on_input(f):          # a (trimmed / merged) input face, not a fillet
        if _surface_key(f.surface()) in orig:
            return True
        try:
            p = f.interior_point()
        except Exception:
            return False
        p = (p.x, p.y, p.z) if hasattr(p, "x") else tuple(p)
        return dist_to_brep(p, before) < tol
    def is_ring(f):
        return any(f.closest_point(tuple(q))[1] < tol for q in skip)
    fil = [i for i, f in enumerate(r.faces()) if not on_input(f) and not is_ring(f)]
    if not fil and skip:
        return r, {"faces": [], "patches": 0}
    kind = {0: "CHAMFER", 1: "CIRCULAR", 2: "BLEND"}[xsect]
    keep = r.copy()
    try:
        out, rep = classa.rebuild_body(r, sm, fil, kind=kind, cont=int(job.get("ca_continuity", 2)),
                                       tol=float(job.get("ca_tolerance", 1e-4)),
                                       ang_tol=float(job.get("ca_angle", 0.1)),
                                       max_degree=int(job.get("ca_degree", 7)),
                                       max_spans=int(job.get("ca_spans", 8)), radius=radius)
    except Exception as exc:
        return keep, {"error": f"Class-A rebuild failed ({exc}); kept the kernel fillet"}
    if isinstance(rep, list):          # nothing to rebuild
        return keep, {"faces": rep, "patches": 0, "note": "the fillet faces are already single-span"}
    # the merge imprints zero-area slivers where a patch lies tangent to a
    # plane: drop them and stitch again
    lo, hi = (np.array(v) for v in out.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    sl = [f for f in out.faces() if f.area() < 1e-10 * size * size]
    if sl:
        ext.delete_faces(out, sl)
        out = sm.stitch_advanced(out, rep["stitch_tol"], squeeze_small_edges=False,
                                 making_manifold_solid=False)[0]
    lamina = sum(1 for e in out.edges() if len(e.faces()) == 1)
    nonman = sum(1 for e in out.edges() if len(e.faces()) > 2)
    if lamina > rep["lamina_before"] or nonman:
        return keep, {"error": f"the patches did not stitch back ({lamina - rep['lamina_before']} open, "
                               f"{nonman} non-manifold edges); kept the kernel fillet", "faces": rep["faces"]}
    try:
        if bool(keep.is_manifold_solid()) and not bool(out.is_manifold_solid()):
            h = sm.heal_brep(out)
            if h is not None and bool(h.is_manifold_solid()):
                out = h
    except Exception:
        pass
    rep["lamina_after"] = lamina
    return out, rep


def job_retarget(job):
    """Trimmed-surface CV edit: the target's (single) face gets a new B-spline
    surface built from `cvs`; trims stay fixed in UV space. Local space."""
    m = job["meta"]
    b = load(job["breps"]["target"])
    mk = lambda: ext.surface_from_cvs(m["degree_u"], m["degree_v"], [tuple(p) for p in job["cvs"]],
                                      m["knots_u"], m["knots_v"], m["weights"] or None)
    # all faces share one underlying surface (checked in Blender): each gets its own copy
    ext.replace_face_surfaces_keep_uv(b, [mk() for _ in range(b.face_count())])
    save(b, job["out"]["result"])
    # the edited surface without trims (for Untrim)
    plain = ext.brep_from_surface(ext.surface_from_cvs(m["degree_u"], m["degree_v"], [tuple(p) for p in job["cvs"]],
                                                       m["knots_u"], m["knots_v"], m["weights"] or None))
    save(plain, job["out"]["untrimmed"])
    return {"faces": b.face_count()}


def _reverse_v(s):
    """The same surface with v reversed (its normal turns over)."""
    np = _np()
    d = ext.surface_cvs(s)
    nu, nv = d["count_u"], d["count_v"]
    P = np.array(d["points"], float).reshape(nu, nv, 3)[:, ::-1]
    w = np.array(d["weights"], float).reshape(nu, nv)[:, ::-1] if d.get("weights") else None
    K = list(d["knots_v"])
    Kv = [K[0] + K[-1] - k for k in reversed(K)]
    pts = [tuple(map(float, P[i, j])) for i in range(nu) for j in range(nv)]
    return ext.surface_from_cvs(d["degree_u"], d["degree_v"], pts, list(d["knots_u"]), Kv,
                                [float(x) for x in w.reshape(-1)] if w is not None else None)


def _uvxy(uv):
    return (uv.x, uv.y) if hasattr(uv, "x") else (uv[0], uv[1])


def _normal_near(b, p):
    """Outward normal of b's face nearest the point p."""
    np = _np()
    f = min(b.faces(), key=lambda f: f.closest_point(tuple(p))[1])
    _, uvs, _ = sm.surface_closest_point(f.surface(), tuple(p))
    return np.array(f.outward_normal_at_uv(*_uvxy(uvs[0])), float)


def flip_brep(b):
    """Every face of an open sheet / shell turned over, trims kept. The kernel
    only turns faces over to agree with a neighbour (unify_normals), so a
    small helper strip is stitched to one open edge facing the other way,
    the faces are unified to the strip, and the strip is removed again."""
    np = _np()
    try:
        solid = bool(b.is_manifold_solid())
    except Exception:
        solid = False
    if solid:
        raise RuntimeError("a closed solid always faces outward -- nothing to flip")
    n0 = b.face_count()
    lo, hi = (np.array(v, float) for v in b.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    bnd = [e for e in b.edges() if len(e.faces()) == 1]
    if not bnd:
        raise RuntimeError("no open edge (the faces are not joined into one sheet?)")
    e = max(bnd, key=lambda e: e.length())
    t0, t1 = e.parameter_range()
    P = np.array([e.point_at(t) for t in np.linspace(t0, t1, 41)], float)
    m = P[20]
    nrm = _normal_near(b, m)
    nrm /= np.linalg.norm(nrm) or 1.0
    h = 0.05 * (e.length() or size)
    # the strip leaves the edge at 45 deg between the normal and the outward
    # direction: straight along the normal its side edges could lie on a
    # neighbouring face's edge (a wall at a corner) and get stitched to it
    T = P[21] - P[19]
    out = np.cross(nrm, T)
    out /= np.linalg.norm(out) or 1.0
    f0 = e.faces()[0]
    if f0.closest_point(tuple(m + 1e-3 * h * out))[1] < f0.closest_point(tuple(m - 1e-3 * h * out))[1]:
        out = -out
    w = (nrm + out) / np.sqrt(2.0)
    c1 = sm.create_curve_interp_points([tuple(map(float, p)) for p in P])
    c2 = sm.create_curve_interp_points([tuple(map(float, p + h * w)) for p in P])
    strip = sm.create_ruled_surface(c1, c2)
    probe = m + 0.5 * h * w
    # the interpolated edge strays from the real one by ~(edge / 40)^4 x curvature:
    # stitch tight first, a little looser if that does not connect
    for tol in (1e-6 * size, 1e-5 * size, 1e-4 * size):
        for helper in (strip, _reverse_v(strip)):
            merged = sm.merge_breps([b.copy(), ext.brep_from_surface(helper)], operation=sm.BooleanOp.MERGE)
            st = sm.stitch_advanced(merged, tol, squeeze_small_edges=False, making_manifold_solid=False)[0]
            hf = min(st.faces(), key=lambda f: f.closest_point(tuple(probe))[1])
            try:
                sm.unify_normals(st, hf, 100)
            except Exception:
                continue
            ext.delete_faces(st, [hf])
            if st.face_count() != n0:
                continue
            if float(_normal_near(st, m) @ nrm) < 0:
                return st
    raise RuntimeError("the kernel could not turn these faces over")


def job_flip(job):
    """Flip Normal of a trimmed face / joined sheet (local space)."""
    b = load(job["breps"]["target"])
    save(flip_brep(b), job["out"]["result"])
    return {"faces": b.face_count()}


def _to_origin(b):
    """Move b (in place) so its box is centred on the origin; returns the
    move back. The kernel's offsets fit their surfaces finer the farther the
    part is from the origin: a lofted dome's offset had 20 x 15 CVs at the
    origin, 45 x 156 six units out (and Thicken took 57 s instead of 0.2)."""
    lo, hi = b.bounding_box()
    c = tuple(0.5 * (float(a) + float(z)) for a, z in zip(lo, hi))
    if max(abs(v) for v in c) > 0.0:
        sm.translate(b, tuple(-v for v in c))
    return c


def _from_origin(r, c):
    return sm.translate(r, c) if r is not None and max(abs(v) for v in c) > 0.0 else r


def _sheet_space(job):
    """(b, k, mirrored) for a job that goes along the target's normals: the
    target where its world size is k times its own. A placement that scales
    every axis alike (mirrored or not) leaves b in the object's own space:
    moving it there and back is wasted, and a mirrored B-rep has its normals
    turned over (the wall went to the other side than the preview showed) and
    a procedural offset surface refitted (1 mm off on a 1.8 m part). Else b is
    in world space, k = None."""
    x = job.get("xforms", {}).get("target")
    if x is None:
        return load(job["breps"]["target"]), 1.0, False
    a = [abs(float(v)) for v in x["scale"]]
    mirrored = x["scale"][0] * x["scale"][1] * x["scale"][2] < 0
    if max(a) - min(a) <= 1e-6 * max(a):
        return load(job["breps"]["target"]), sum(a) / 3.0, mirrored
    return world_brep(job, "target"), None, mirrored


def _is_solid(b):
    try:
        return bool(b.is_manifold_solid())
    except Exception:
        return False


def _along_normals(job, d, k, mirrored, solid):
    """The kernel's distance for the world distance d along the normals
    Blender shows. by_normal missing: made before mirrored sheets were put
    right, a rebuild keeps the side it had."""
    if solid or not mirrored:
        return d / (k or 1.0)
    if k is None:
        return -d if job.get("by_normal") else d
    return (d if job.get("by_normal") else -d) / k


def _to_world_point(p, x):
    np = _np()
    p = np.array(p, float)
    if is_identity(x):
        return p
    p = p * np.array(x["scale"], float)
    ax, a = np.array(x["axis"], float), np.radians(float(x["angle"]))
    ax = ax / (np.linalg.norm(ax) or 1.0)
    return (p * np.cos(a) + np.cross(ax, p) * np.sin(a) + ax * (ax @ p) * (1.0 - np.cos(a))
            + np.array(x["loc"], float))


def _smooth_sheet(b):
    """Does every edge between two faces of b run on tangentially (or is b one
    face)? Its offset then needs no extending to close its corners."""
    np = _np()
    sin_t = np.sin(np.radians(SHELL_TANGENT_DEG))
    for e in b.edges():
        fs = list(e.faces())
        if len(fs) < 2 or (len(fs) == 2 and fs[0] == fs[1]):
            continue
        if len(fs) > 2:
            return False
        t0, t1 = e.parameter_range()
        for s in (0.02, 0.25, 0.5, 0.75, 0.98):
            p = e.point_at(t0 + s * (t1 - t0))
            nA, nB = _face_normal(fs[0], p), _face_normal(fs[1], p)
            if float(np.linalg.norm(np.cross(nA, nB))) >= sin_t or float(nA @ nB) <= 0:
                return False
    return True


def _tightest(b, side):
    """(radius, point): the tightest radius of the faces of b that bend
    towards the side their normals point to (side > 0) or the other one;
    (inf, None) if none does. An offset to that side folds over past it."""
    np = _np()
    lo, hi = (np.array(v, float) for v in b.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    faces = [F for F in b.faces() if not F.surface().is_planar()]
    n = 33 if len(faces) <= 4 else 17 if len(faces) <= 20 else 9
    best = (0.0, None)
    for F in faces:
        srf = F.surface()
        dom = [tuple(map(float, srf.u_domain())), tuple(map(float, srf.v_domain()))]
        try:
            cv = ext.surface_cvs(srf)
            K = [cv["knots_u"], cv["knots_v"]]
        except Exception:                    # an offset surface: no knots of its own
            K = [[], []]
        spans, h = [], []
        for (a, z), ks in zip(dom, K):
            spans.append(np.array([a] + sorted({float(x) for x in ks if a < float(x) < z}) + [z]))
            h.append(1e-5 * (z - a))

        def bend(u, v):
            """(curvature towards side, point) at (u, v), the differences
            taken inside its knot span (across a crease they mean nothing)."""
            uv = []
            for x, br, g in zip((u, v), spans, h):
                i = min(max(int(np.searchsorted(br, x, side="right")) - 1, 0), len(br) - 2)
                g = min(g, 0.2 * (br[i + 1] - br[i]))
                uv.append((min(max(x, br[i] + 1.5 * g), br[i + 1] - 1.5 * g), g))
            (u, gu), (v, gv) = uv

            def at(u, v):
                D = np.array(srf.derivatives(float(u), float(v)), float)
                m = np.cross(D[1], D[2])
                ln = float(np.linalg.norm(m))
                if ln <= 1e-9 * np.linalg.norm(D[1]) * np.linalg.norm(D[2]) or ln <= 1e-14 * size * size:
                    raise ZeroDivisionError              # a pole
                return D, m / ln
            try:
                D, m = at(u, v)
                nu = (at(u + gu, v)[1] - at(u - gu, v)[1]) / (2.0 * gu)
                nv = (at(u, v + gv)[1] - at(u, v - gv)[1]) / (2.0 * gv)
                I = np.array([[D[1] @ D[1], D[1] @ D[2]], [D[1] @ D[2], D[2] @ D[2]]])
                II = -np.array([[D[1] @ nu, D[1] @ nv], [D[2] @ nu, D[2] @ nv]])
                k = np.linalg.eigvals(np.linalg.solve(I, II)).real * sg
            except Exception:
                return 0.0, None
            return float(k.max()), D[0]

        try:
            um, vm = (0.5 * (a + z) for a, z in dom)
            sg = 1.0 if float(np.dot(srf.normal(um, vm), F.outward_normal_at_uv(um, vm))) > 0 else -1.0
        except Exception:
            sg = 1.0
        sg *= 1.0 if side > 0 else -1.0
        got = []
        axes = []
        for (a, z), br in zip(dom, spans):       # the ends, the spans' ends and an even spread
            br = br if len(br) <= n else br[::len(br) // n + 1]
            g = 2e-5 * (z - a)
            axes.append(np.unique(np.clip(np.concatenate([np.linspace(a, z, n), br - g, br + g]), a, z)))
        for u in axes[0]:
            for v in axes[1]:
                k, p = bend(u, v)
                if k > 0.0:
                    got.append((k, u, v, p))
        for e in F.edges():                      # a trim can cut close past the grid's points
            t0, t1 = e.parameter_range()
            for t in np.linspace(t0, t1, n):
                try:
                    _, uvs, _ = sm.surface_closest_point(srf, tuple(map(float, e.point_at(float(t)))))
                    u, v = _uvxy(uvs[0])
                except Exception:
                    continue
                k, p = bend(u, v)
                if k > 0.0:
                    got.append((k, u, v, p))
        got.sort(key=lambda g: -g[0])
        on = lambda p: F.closest_point(tuple(map(float, p)))[1] <= 1e-6 * size
        for k, u, v, p in got:
            if k <= best[0]:
                break
            if not on(p):
                continue                         # trimmed away
            du, dv = ((z - a) / (n - 1) for a, z in dom)
            for _ in range(3):                   # closer in round the worst one
                for uu in np.clip(np.linspace(u - du, u + du, 7), *dom[0]):
                    for vv in np.clip(np.linspace(v - dv, v + dv, 7), *dom[1]):
                        k2, p2 = bend(uu, vv)
                        if k2 > k and on(p2):
                            k, u, v, p = k2, uu, vv, p2
                du, dv = du / 3.0, dv / 3.0
            best = (k, p)
            break
    return (1.0 / best[0], best[1]) if best[0] > 1e-9 / size else (float("inf"), None)


def _too_tight(job, b, k, sides):
    """Why b's offsets by the kernel's distances `sides` can't be made: the
    first past the tightest radius on its side ("" if none is). Lengths and
    points are written {len:..} and {at:..}; Blender's side puts them in the
    scene's units (jobs._in_units)."""
    for d in sides:
        r, p = _tightest(b, d)
        if abs(d) >= 0.999 * r:
            f = k or 1.0
            q = _to_world_point(p, job.get("xforms", {}).get("target")) if k is not None else p
            return (f"too thick for this side: the surface's tightest radius there is {{len:{r * f:.9g}}}, at "
                    f"{{at:{q[0]:.9g},{q[1]:.9g},{q[2]:.9g}}}, and it would go {{len:{abs(d) * f:.9g}}} that way "
                    "and fold over. Stay below that radius, or go to the other side")
    return ""


def _within(b, r, t):
    """No point of r farther than t from the sheet b (300 of its mesh's
    points)? An offset that ran wild goes much farther."""
    np = _np()
    lo, hi = (np.array(v, float) for v in b.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    V = np.asarray(mesh_arrays(sm, r)[0]["points"], float).reshape(-1, 3)
    far = np.linalg.norm(np.maximum(np.maximum(lo - V, V - hi), 0.0), axis=1)      # off the sheet's box
    V = np.concatenate([V[::max(1, len(V) // 300)], V[np.argsort(-far)[:8]]])
    F = list(b.faces())
    return all(min(f.closest_point(tuple(map(float, p)))[1] for f in F) <= 1.01 * t + 1e-5 * size for p in V)


def _sheet_offset(b, d, smooth):
    """b offset by d. A smooth sheet's isn't extended past its edges (an
    extended free-form surface can swing far out and drag the face along)."""
    if smooth:
        try:
            r = sm.offset_brep(b.copy(), d, extended_offset=False, self_intersection=True)
            if r is not None and r.face_count():
                return r
        except Exception:
            pass
    return sm.offset_brep(b, d, extended_offset=True, self_intersection=True)


def job_offset(job):
    """Offset every face of a (joined) sheet or solid by `distance` along its
    normals; corners between faces extended until they meet. Local space of
    the target out (the distance is a world distance)."""
    b, k, mirrored = _sheet_space(job)
    d = float(job["distance"])
    if abs(d) <= 0:
        raise RuntimeError("the distance is zero")
    solid = _is_solid(b)
    d = _along_normals(job, d, k, mirrored, solid)
    c = _to_origin(b)
    why = "no offset (the distance may be bigger than a concave radius)"
    try:
        r = _sheet_offset(b, d, not solid and _smooth_sheet(b))
    except Exception as exc:
        r, why = None, str(exc)
    if r is None or r.face_count() == 0:
        raise RuntimeError(why)
    r = _from_origin(r, c)
    save(r if k is not None else to_local(r, job["xforms"]["target"]), job["out"]["result"])
    return {"faces": r.face_count()}


def job_thicken(job):
    """A closed solid from a (joined) sheet: the sheet, its offset by
    `distance` and the side walls between them. symmetric: half each way.
    Refused where a smooth sheet bends tighter than the wall is thick: the
    kernel gives a folded solid, an open one, an error or never returns."""
    b, k, mirrored = _sheet_space(job)
    d = float(job["distance"])
    if abs(d) <= 0:
        raise RuntimeError("the thickness is zero")
    if _is_solid(b):
        raise RuntimeError("this is already a closed solid -- Thicken works on open surfaces (use Offset)")
    d = _along_normals(job, d, k, mirrored, False)
    sides = (-0.5 * d, 0.5 * d) if job.get("symmetric") else (d,)
    smooth = _smooth_sheet(b)
    if smooth:
        why = _too_tight(job, b, k, sides)
        if why:
            raise RuntimeError(why)
    sheet = b.copy()
    c = _to_origin(b)
    r, loose, err = None, None, None
    for extended in ((False, True) if smooth else (True,)):      # only a crease needs its offsets extended
        try:
            s = _sheet_offset(b.copy(), sides[0], smooth) if job.get("symmetric") else b.copy()
            r = sm.shell_brep(s, d, extended_offset=extended, self_intersection=True, create_solid=True)
        except Exception as exc:
            r, err = None, err or exc
            continue
        if r is None or r.face_count() == 0:
            r = None
            continue
        r = _from_origin(r, c)
        if _is_solid(r) and (not smooth or _within(sheet, r, max(abs(x) for x in sides))):
            break
        loose, r = r, None
    if r is None:
        why = "" if smooth else _too_tight(job, sheet, k, sides)
        if why:
            raise RuntimeError(why)
        if loose is None or smooth:
            raise err or RuntimeError("the kernel could not close the wall into a solid")
        r = loose                                # a creased sheet's open result, as before
    volume = abs(r.volume(REPORT_ACC)) * (k or 1.0) ** 3 if _is_solid(r) else 0.0
    save(r if k is not None else to_local(r, job["xforms"]["target"]), job["out"]["result"])
    return {"faces": r.face_count(), "volume": volume}


def _basis_rows(U, p, ts):
    """_basis for many parameters at once: (len(ts), n) rows."""
    np = _np()
    U = np.asarray(U, float)
    n, m = len(U) - p - 1, len(U) - 1
    t = np.clip(np.asarray(ts, float), U[p], U[n])
    k = np.clip(np.searchsorted(U, t, side="right") - 1, p, n - 1)
    N = np.zeros((len(t), m))
    N[np.arange(len(t)), k] = 1.0
    for d in range(1, p + 1):
        M = np.zeros_like(N)
        for i in range(m - d):
            if U[i + d] > U[i]:
                M[:, i] += (t - U[i]) / (U[i + d] - U[i]) * N[:, i]
            if U[i + d + 1] > U[i + 1]:
                M[:, i] += (U[i + d + 1] - t) / (U[i + d + 1] - U[i + 1]) * N[:, i + 1]
        N = M
    return N[:, :n]


def _offset_fit(srf, off, dom, tol, k=4, cap=64):
    """A cubic B-spline through `off` -- sm.create_offset_surface(srf, d),
    exact but with no CVs of its own -- over the box dom = ((u0, u1),
    (v0, v1)) of srf's own parameters, carried on along its tangents where
    dom reaches a little past srf's domain. srf's inner knots go in two or
    three times (the offset of a C^k surface is C^(k-1) there), then the
    spans are halved, the direction that misses more first, until the fit
    is within tol halfway between the samples. None if it isn't by cap
    spans."""
    np = _np()
    (a0, a1), (b0, b1) = srf.u_domain(), srf.v_domain()
    hu, hv = 1e-4 * (a1 - a0), 1e-4 * (b1 - b0)

    def at(u, v):
        uc, vc = min(max(u, a0), a1), min(max(v, b0), b1)
        p0 = np.array(sm.evaluate_surface_point(off, uc, vc), float)
        p = p0.copy()
        if uc != u:                              # past the domain: on along the tangent
            s = hu if uc == a0 else -hu
            p += (np.array(sm.evaluate_surface_point(off, uc + s, vc), float) - p0) / s * (u - uc)
        if vc != v:
            s = hv if vc == b0 else -hv
            p += (np.array(sm.evaluate_surface_point(off, uc, vc + s), float) - p0) / s * (v - vc)
        return p

    memo = {}

    def at_memo(u, v):                       # a halved span's samples include the last ones and their middles
        key = (float(u), float(v))
        if key not in memo:
            memo[key] = at(u, v)
        return memo[key]

    def grid(us, vs):
        return np.array([[at_memo(u, v) for v in vs] for u in us])

    d = ext.surface_cvs(srf)

    def joints(K, p, lo, hi):
        K = [float(x) for x in K][p + 1:len(K) - p - 1]
        out = []
        for x in sorted(set(K)):
            m = sum(1 for y in K if y == x)
            if lo < x < hi:
                out += [x] * min(3, max(2, 4 - (p - m)))
        return out

    ju = joints(d["knots_u"], int(d["degree_u"]), *dom[0])
    jv = joints(d["knots_v"], int(d["degree_v"]), *dom[1])

    def knots(lo, hi, n, J):
        even = [float(x) for x in np.linspace(lo, hi, n + 1)[1:-1]
                if all(abs(x - j) > 1e-9 * (hi - lo) for j in J)]
        return [lo] * 4 + sorted(even + J) + [hi] * 4

    def params(K):
        return np.unique(np.concatenate([np.linspace(K[i], K[i + 1], k + 1)
                                         for i in range(3, len(K) - 4) if K[i + 1] > K[i]]))

    nu = nv = 1
    while True:
        Ku, Kv = knots(*dom[0], nu, ju), knots(*dom[1], nv, jv)
        us, vs = params(Ku), params(Kv)
        Bu, Bv = _basis_rows(Ku, 3, us), _basis_rows(Kv, 3, vs)
        C = np.einsum("ai,ijc,bj->abc", np.linalg.pinv(Bu), grid(us, vs), np.linalg.pinv(Bv), optimize=True)
        um, vm = 0.5 * (us[1:] + us[:-1]), 0.5 * (vs[1:] + vs[:-1])
        Bum, Bvm = _basis_rows(Ku, 3, um), _basis_rows(Kv, 3, vm)
        eu = np.linalg.norm(np.einsum("ia,abc,jb->ijc", Bum, C, Bv, optimize=True) - grid(um, vs), axis=2).max()
        ev = np.linalg.norm(np.einsum("ia,abc,jb->ijc", Bu, C, Bvm, optimize=True) - grid(us, vm), axis=2).max()
        if max(eu, ev) <= tol:
            return ext.surface_from_cvs(3, 3, [tuple(map(float, c)) for c in C.reshape(-1, 3)], Ku, Kv)
        if eu >= ev and nu < cap:
            nu *= 2
        elif nv < cap:
            nv *= 2
        elif nu < cap:
            nu *= 2
        else:
            return None


def _true_offsets(src, r, d, size, vr=None):
    """(r, n, volume): the kernel's shell r (of volume vr, if known) of src (faces moved d along their outward
    normals) with the n faces that stray from the exact offset of their
    source face rebuilt on it. The kernel's offset of a free-form face -- a
    setback fillet's corner blend -- folds near its edges, up to the wall's
    thickness off (slivers along the edges), while it keeps the source's
    (u, v) and puts the edges where they belong. So the face keeps its trims
    and edges and only its surface is swapped for a fit of
    sm.create_offset_surface (exact): checked at the same (u, v) on a fine
    grid, and kept only when every edge lies on the new surface and the
    body stays closed."""
    np = _np()
    t = abs(d)
    dev_tol = 1e-6 * size                     # the kernel's offsets of fillets are within 1e-7 of exact
    edge_tol = max(1e-5 * size, 1e-3 * t)
    S = [F for F in src.faces() if not F.surface().is_planar()]
    if vr is None:
        vr = abs(_volume(r, 1e-4))
    if not S:
        return r, 0, vr
    R = list(r.faces())
    new = {}
    for k, X in enumerate(R):
        xs = X.surface()
        if xs.is_planar():
            continue
        try:
            ip = tuple(float(x) for x in X.interior_point())
            (c0, c1), (e0, e1) = xs.u_domain(), xs.v_domain()
        except Exception:
            continue
        for F in S:
            if abs(F.closest_point(ip)[1] - t) > 1e-3 * t + 1e-6 * size:
                continue
            so = F.surface()
            (a0, a1), (b0, b1) = so.u_domain(), so.v_domain()
            um, vm = 0.5 * (a0 + a1), 0.5 * (b0 + b1)
            try:
                sg = 1.0 if float(np.dot(so.normal(um, vm), F.outward_normal_at_uv(um, vm))) > 0 else -1.0
                off = sm.create_offset_surface(so, d * sg)
            except Exception:
                continue
            lo_u, hi_u, lo_v, hi_v = max(a0, c0), min(a1, c1), max(b0, e0), min(b1, e1)
            if hi_u <= lo_u or hi_v <= lo_v:
                continue

            def gap(u, v):
                return float(np.linalg.norm(np.array(xs.evaluate(u, v), float)
                                            - np.array(sm.evaluate_surface_point(off, u, v), float)))
            try:
                mid = [gap(u, v) for u in np.linspace(lo_u, hi_u, 7)[1:-1] for v in np.linspace(lo_v, hi_v, 7)[1:-1]]
            except Exception:
                continue
            if float(np.median(mid)) > 1e-4 * t + 1e-6 * size:
                continue                                   # not this face's offset at the same (u, v)
            try:
                ds, dx = ext.surface_cvs(so), ext.surface_cvs(xs)
                if (ds["degree_u"], ds["degree_v"], bool(ds.get("weights"))) == \
                        (dx["degree_u"], dx["degree_v"], bool(dx.get("weights"))):
                    break        # an offset in the source's own form (a fillet's): the kernel's exact ones
            except Exception:
                pass
            G = max(gap(u, v) for u in np.linspace(lo_u, hi_u, 129) for v in np.linspace(lo_v, hi_v, 129))
            if G <= dev_tol:
                break                                      # the kernel's offset is right
            # the face may reach a little past the source's domain (the kernel extends it); not far
            if (a0 - c0 > 1e-3 * (a1 - a0) or c1 - a1 > 1e-3 * (a1 - a0)
                    or b0 - e0 > 1e-3 * (b1 - b0) or e1 - b1 > 1e-3 * (b1 - b0)):
                break
            try:
                fit = _offset_fit(so, off, ((c0, c1), (e0, e1)), 0.2 * dev_tol)
            except Exception:
                fit = None
            if fit is None:
                break
            # a loop the fold left inside the face, closed by a speck of a face: dropped
            outer = X.boundary_outer_loop()
            loops, plugs = [], []
            for lp in X.boundary_loops():
                nb = [g for e, _ in lp for g in e.faces() if g != X]
                own = [e for e, _ in lp]
                if (not lp or [e for e, _ in outer] == own or not nb
                        or any(g.area(1e-6) > 1e-4 * X.area(1e-6) or any(all(f != x for x in own) for f in g.edges())
                               for g in nb)):
                    loops.append(lp)
                else:
                    plugs += [R.index(g) for g in nb if R.index(g) not in plugs]
            ok = True
            for lp in loops:
                for e, _ in lp:
                    t0, t1 = e.parameter_range()
                    if any(sm.surface_closest_point(fit, tuple(map(float, e.point_at(x))))[2] > edge_tol
                           for x in np.linspace(t0, t1, 17)):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                new[k] = (fit, plugs, loops)
            break
    if not new:
        return r, 0, vr
    out = r.copy()
    try:
        ext.replace_face_surfaces_keep_uv(out, [new[k][0] if k in new and not new[k][1] else _surface_copy(X.surface())
                                                for k, X in enumerate(R)])
        cut = {k: v for k, v in new.items() if v[1]}
        if cut:                                  # re-trimmed by their own edges, the specks taken out
            Fo = out.faces()
            pieces = []
            for k, (fit, plugs, loops) in cut.items():
                piece = None
                for tol in (0.1 * edge_tol, edge_tol, 10.0 * edge_tol):
                    try:                         # fresh surface and curves each try: the face adopts them
                        piece = ext.trim_surface_with_3d_curves_tol(
                            _surface_copy(fit), [len(lp) for lp in loops],
                            [_edge_copy(e) if sense else _reversed_curve(_edge_copy(e))    # head to tail
                             for lp in loops for e, sense in lp],
                            tol, max(1e-5 * size, 2.0 * tol))
                    except Exception:
                        piece = None
                    if piece is not None and piece.face_count() == 1:
                        break
                    piece = None
                if piece is None:
                    return r, 0, vr
                pieces.append(piece)
            ref = next(np.array(f.interior_point(), float) for j, f in enumerate(Fo)
                       if j not in cut and all(j not in v[1] for v in cut.values()))
            ext.delete_faces(out, [Fo[k] for k in cut] + [Fo[j] for v in cut.values() for j in v[1]])
            for piece in pieces:
                ext.append_brep(out, piece)
            out = sm.stitch_advanced(out, 10.0 * edge_tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
            try:
                sm.unify_normals(out, _face_at(out, ref), 100)
            except Exception:
                pass
        vo = _volume(out, 1e-4)
        if not bool(out.is_manifold_solid()) or vo <= 0.0 or abs(vo - vr) > 1e-3 * vr:
            return r, 0, vr
    except Exception:
        return r, 0, vr
    return out, len(new), vo


def _offsets_meet(body, faces, d, size):
    """Do the offsets of body's kept faces meet without being extended --
    every edge between two kept faces tangent, or bent so the offsets cross
    (convex for walls inside, concave for walls outside)? The kernel's shell
    without extended offsets then builds the same walls (elsewhere it rounds
    the corners)."""
    np = _np()
    sin_t = np.sin(np.radians(SHELL_TANGENT_DEG))
    h = 1e-4 * size
    for e in body.edges():
        fs = list(e.faces())
        if len(fs) != 2 or fs[0] == fs[1] or any(f in faces for f in fs):
            continue
        A, B = fs
        t0, t1 = e.parameter_range()
        for s in (0.25, 0.5, 0.75):
            x = t0 + s * (t1 - t0)
            p = np.array(e.point_at(x), float)
            nA, nB = _face_normal(A, p), _face_normal(B, p)
            if float(np.linalg.norm(np.cross(nA, nB))) < sin_t and float(nA @ nB) > 0:
                continue                                         # tangent
            tg = np.array(e.tangent_at(x), float)
            c = np.cross(nA, tg)
            c /= np.linalg.norm(c) or 1.0
            into = min((1.0, -1.0), key=lambda sg: A.closest_point(tuple(map(float, p + sg * h * c)))[1])
            convex = float(nB @ (into * c)) < 0.0
            if convex != (d < 0):
                return False
    return True


def _walls_true(src, gone, r, t, size):
    """Does every face of the shell r of src (the faces `gone` taken away)
    stand on a kept face or one wall t off the kept faces -- or lie in a
    face taken away (a wall's rim)? Checked at its interior point and its
    edges' middles. A wall thicker than the part folds over and comes out
    nearer."""
    tol = 1e-3 * t + 1e-5 * size
    kept = [F for F in src.faces() if F not in gone]
    for X in r.faces():
        pts = [X.interior_point()]
        for e in X.edges():
            t0, t1 = e.parameter_range()
            pts.append(e.point_at(0.5 * (t0 + t1)))
        for p in pts:
            p = tuple(float(x) for x in p)
            dmin = min(F.closest_point(p)[1] for F in kept)
            if (tol < dmin < t - tol or dmin > t + tol) and not any(F.closest_point(p)[1] <= tol for F in gone):
                return False
    return True


def _kernel_shell(body, d, pts, size, accept):
    """(shell, how) by the kernel, the faces at pts taken away. Walls inside
    where the offsets meet anyway: first not extended (the same walls; it
    never failed on a setback corner blend where the extended one fails at
    scattered thicknesses, sometimes after seconds, and it is ~2.5x quicker),
    every wall checked to stand t off. Else, or when that fails: offsets
    extended until they meet. accept(r) checks a closed result (its volume).
    (None, None) if no try is accepted."""
    np = _np()
    tries = [(True, "kernel")]
    try:
        if d < 0 and _offsets_meet(body, [_face_at(body, q) for q in pts], d, size):
            tries.insert(0, (False, "kernel, offsets not extended"))
    except Exception:
        pass
    for extended, how in tries:
        b = body.copy()                      # the kernel's shell may leave its input changed
        try:
            r = sm.shell_brep(b, d, extended_offset=extended, self_intersection=True, create_solid=True,
                              faces_to_shell=[_face_at(b, np.asarray(q, float)) for q in pts])
        except Exception:
            continue
        if r is not None and r.face_count() and bool(r.is_manifold_solid()) and accept(r) \
                and (extended or _walls_true(body, [_face_at(body, q) for q in pts], r, abs(d), size)):
            return r, how
    return None, None


def job_shell(job):
    """Shell a closed solid (world space): the faces at job['face_pts'] are
    removed and the rest become walls job['thickness'] thick -- inside the
    body (side INSIDE: the outside stays as it was) or around it (OUTSIDE:
    the body becomes the cavity). No faces: a closed hollow (a void inside).
    The kernel's own shell (offset faces extended until they meet, so the
    inner corners stay sharp; not extended where they meet anyway: see
    _kernel_shell), its offsets of free-form faces rebuilt on the exact
    offset (_true_offsets). Written in the local space of job['into']."""
    np = _np()
    body = world_brep(job, "target")
    if not bool(body.is_manifold_solid()):
        raise RuntimeError("Shell needs a closed solid (all edges shared by two faces)")
    t = float(job["thickness"])
    lo, hi = (np.array(v, float) for v in body.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    if t <= 1e-6 * size:
        raise RuntimeError("the thickness is 0")
    v0 = abs(_volume(body, 1e-4))
    c = _to_origin(body)
    pristine = body.copy()                       # the kernel's shell may leave its input changed
    faces, pts = [], []
    for p in job.get("face_pts") or []:
        q = [float(a) - b for a, b in zip(p, c)]
        F = _face_at(body, q)
        if F not in faces:
            faces.append(F)
            pts.append(q)
    if faces and len(faces) >= body.face_count():
        raise RuntimeError("every face of the body was picked: keep at least one")
    d = t if job.get("side") == "OUTSIDE" else -t
    why = ("the kernel could not shell this body (the wall may be thicker than an inside radius -- "
           "a fillet, a hole, a concave curve -- or than a narrow part of the body)")

    vols = []

    def accept(r):
        vols.append(abs(_volume(r, 1e-4)))
        return vols[-1] > 0.0 and not (d < 0 and vols[-1] >= v0 * (1.0 + 1e-6))
    r, how = _kernel_shell(pristine, d, pts, size, accept)
    if r is not None:
        v = vols[-1]
    if r is None and pts:
        # the kernel's shell (and its Thicken) fails wherever an open face meets
        # a kept one tangentially -- a box's top with a fillet along an edge
        try:
            r = _shell_open_tangent(pristine, [_face_at(pristine, q) for q in pts], d, size)
        except _ShellRefused as exc:
            raise RuntimeError(f"the kernel's shell can't open this: {exc}")
        except Exception:
            raise RuntimeError(why)
        v, how = abs(_volume(r, 1e-4)), "tangent rims"
    if r is None:
        raise RuntimeError(why)
    r, fixed, v = _true_offsets(pristine, r, d, size, v)
    r = _from_origin(r, c)
    save(to_local(r, job.get("xforms", {}).get(job.get("into", "target"))), job["out"]["result"])
    return {"faces": r.face_count(), "volume": v, "volume_before": v0, "removed": len(faces), "how": how,
            "offsets_rebuilt": fixed}


class _ShellRefused(RuntimeError):
    """The tangent-rim shell does not cover this pick (the message says why)."""


SHELL_TANGENT_DEG = 1.0         # an open face meeting a kept one closer than this: a tangent rim (shell.TANGENT_DEG)
SHELL_SQUARE_DEG = 1.0          # ... within this of a right angle: a square rim


def _shell_open_tangent(body, faces, d, size):
    """Shell body with the flat faces `faces` taken away where the kernel's
    shell can't: the kernel's closed hollow (offset faces extended until they
    meet, which it does build), the picked face and its offset taken out, and
    each edge of the offset face swept back across the wall to the picked
    face's plane. At a tangent rim that sweep is the wall's end, square to the
    kept face (the offsets of tangent faces meet on the offset of their edge);
    at a square rim it carries the kept wall's inner face up to the plane, and
    a flat rim face in the plane closes the wall's top -- where the kernel puts
    it. The removed volume is the offset face's prism, checked exactly.

    Walls inside (d < 0): tangent and square rims; walls outside: tangent rims
    only (a square rim's outer wall would have to be cut back, not carried on).
    Two picked faces may not share an edge."""
    np = _np()
    t = abs(d)
    tol = max(1e-7, 1e-6 * size)
    sin_t = np.sin(np.radians(SHELL_TANGENT_DEG))

    def tangent(F, K, e):
        t0, t1 = e.parameter_range()
        for s in np.linspace(t0, t1, 5):
            q = np.array(e.point_at(s), float)
            nK, nF = _face_normal(K, q), _face_normal(F, q)
            if not (float(nK @ nF) > 0 and float(np.linalg.norm(np.cross(nK, nF))) < sin_t):
                return False
        return True
    if not any(tangent(F, K, e) for F in faces for e in _loop_edges(F, tol)
               for K in e.faces() if K != F and K not in faces):
        raise RuntimeError("no picked face meets a kept face tangentially")   # not what this is for
    planes = []
    for F in faces:
        if not F.surface().is_planar():
            raise _ShellRefused("a picked face meets a kept face tangentially and the shell is made here "
                                "only for flat picked faces")
        cF = np.array(F.closest_point(tuple(float(x) for x in F.centroid()))[0], float)
        nF = _face_normal(F, cF)
        for e in _loop_edges(F, tol):
            K = [g for g in e.faces() if g != F]
            if not K:
                continue
            if any(g in faces for g in K):
                raise _ShellRefused("one of the picked faces meets a kept face tangentially, and two "
                                    "picked faces share an edge (pick faces apart)")
            K = K[0]
            t0, t1 = e.parameter_range()
            angs = []
            for s in np.linspace(t0, t1, 5):
                q = np.array(e.point_at(s), float)
                angs.append(float(np.linalg.norm(np.cross(_face_normal(K, q), nF))) *
                            (1.0 if float(_face_normal(K, q) @ nF) > 0 else -1.0))
            if all(0.0 <= a < sin_t for a in angs):
                continue                                         # tangent
            if all(abs(abs(a) - 1.0) < 1.0 - np.cos(np.radians(SHELL_SQUARE_DEG)) + 1e-12 for a in angs) \
                    and d < 0:
                m = np.array(e.point_at(0.5 * (t0 + t1)), float)
                step = 1e-3 * size
                down = K.closest_point(tuple(float(x) for x in m - step * nF))[1]
                up = K.closest_point(tuple(float(x) for x in m + step * nF))[1]
                if down < up:
                    continue                                     # square, the kept face below the plane
                raise _ShellRefused("a picked face meets a kept face tangentially and another kept face rises "
                                    "above it")
            raise _ShellRefused("a picked face meets a kept face tangentially" +
                                (" and another at a right angle: with walls outside only all-tangent "
                                 "edges are made" if d > 0 else
                                 " and another at an angle (only tangent and square edges are made then)"))
        planes.append((F, cF, nF))

    H, _ = _kernel_shell(body, d, [], size, lambda r: abs(_volume(r, 1e-4)) > 0.0)
    if H is None:
        raise RuntimeError("no closed hollow")
    vH = abs(_volume(H, 1e-6))
    Hf = list(H.faces())
    cents = [np.array(g.centroid(), float) for g in Hf]
    flat = [bool(g.surface().is_planar()) for g in Hf]
    dels, walls, gone = [], [], 0.0
    for F, cF, nF in planes:
        aF = F.area(1e-6)
        Fo = min(range(len(Hf)), key=lambda k: float(np.linalg.norm(cents[k] - np.array(F.centroid(), float)))
                 + abs(Hf[k].area(1e-6) - aF))
        best, Fi = None, None
        for k, g in enumerate(Hf):
            if k == Fo or not flat[k]:
                continue
            n = _face_normal(g, cents[k])
            if abs(abs(float(n @ nF)) - 1.0) > 1e-7 or abs(float((cents[k] - cF) @ nF) - d) > 1e-6 * size:
                continue
            on = F.closest_point(tuple(float(x) for x in cents[k] - d * nF))[1]
            if best is None or on < best:
                best, Fi = on, k
        if Fi is None or best > 1e-6 * size:
            raise RuntimeError("the picked face's offset was not found in the hollow")
        gone += Hf[Fi].area(1e-6) * t
        v = tuple(float(x) for x in -d * nF)                     # back across the wall to the face's plane
        walls += [ext.brep_from_surface(sm.create_extrude_surface(_edge_copy(e), v))
                  for e in _loop_edges(Hf[Fi], tol)]
        dels += [Hf[Fo], Hf[Fi]]
    keep = next(g for g in Hf if all(g != x for x in dels))
    ref = np.array(keep.interior_point(), float)
    ext.delete_faces(H, dels)
    for w in walls:
        ext.append_brep(H, w)
    st = 10.0 * tol                              # the kernel's tangent intersections are this close
    H = sm.stitch_advanced(H, st, squeeze_small_edges=False, making_manifold_solid=False)[0]
    for loop in _open_loops(H, st):              # the square rims' tops, flat in the picked faces' planes
        for _, curves in _cap_pieces(loop, st):
            ext.append_brep(H, sm.create_planar_faces(curves))
    r = sm.stitch_advanced(H, st, squeeze_small_edges=False, making_manifold_solid=True)[0]
    try:
        sm.unify_normals(r, _face_at(r, ref), 100)
    except Exception:
        pass
    if r is None or not r.face_count() or not bool(r.is_manifold_solid()):
        raise RuntimeError("the walls did not close")
    v = _volume(r, 1e-6)
    if v < 0:
        raise RuntimeError("the walls closed inside out")
    if abs(v - (vH - gone)) > 1e-5 * vH:
        raise RuntimeError(f"volume {v:.9g}, the hollow less the openings {vH - gone:.9g}")
    return r


def job_remove_fillets(job):
    """Remove fillets from a solid (world space; defeature.py): the fillets at
    job['face_pts'] (each takes its chain; the chain's other fillets put back
    when job['keep_others']), or every fillet no larger than
    job['max_radius'] (0: any) when no points are given. Written in the local
    space of job['into']."""
    import defeature
    if not defeature.has_kernel(sm):
        raise RuntimeError("this kernel build has no fillet removal: update the add-on (or restart Blender "
                           "after building the kernel)")
    body = world_brep(job, "target")
    pts = job.get("face_pts")
    v0 = abs(_vol(body))
    r, rep = defeature.remove(sm, body, picked=pts if pts else None,
                              max_radius=float(job.get("max_radius") or 0.0),
                              keep_others=bool(job.get("keep_others", True)))
    if r is None:
        why = "; ".join(dict.fromkeys(f["why"] for f in rep["failed"])) or "nothing removed"
        raise RuntimeError(f"no fillet could be removed ({why})")
    save(to_local(r, job.get("xforms", {}).get(job.get("into", "target"))), job["out"]["result"])
    rep.update(faces=r.face_count(), volume=abs(_vol(r)), volume_before=v0,
               solid=bool(r.is_manifold_solid()))
    return rep


def job_remove_faces(job):
    """Remove Faces with heal (healfaces.py): the faces nearest
    job['face_pts'] (world points) taken away and each gap closed by
    extending the faces round it. Written in the local space of job['into']."""
    import healfaces
    if not healfaces.has_kernel(sm):
        raise RuntimeError("this kernel build has no face defeaturing: update the add-on (or restart Blender "
                           "after building the kernel)")
    body = world_brep(job, "target")
    r, rep = healfaces.remove(sm, body, job.get("face_pts") or [])
    if r is None:
        why = "; ".join(dict.fromkeys(x["why"] for x in rep["failed"])) or "no face picked"
        raise RuntimeError(f"nothing removed ({why})")
    save(to_local(r, job.get("xforms", {}).get(job.get("into", "target"))), job["out"]["result"])
    rep.update(faces_before=body.face_count(), faces=r.face_count(), solid=bool(r.is_manifold_solid()),
               volume_before=abs(_vol(body)), volume=abs(_vol(r)))
    return rep


def job_merge_faces(job):
    """Remove Edges (mergefaces.py): the edges nearest job['edge_pts'] (world
    points), or every edge that can go when none are given, taken out where
    the faces either side lie on one surface; the vertices they leave behind
    go too. job['flat_deg'] > 0: flat faces within that angle of one plane are
    refitted onto one (planerefit.py); job['fit_tol'] > 0: tangent faces on
    different surfaces are refitted onto one NURBS surface within that
    distance (surfjoin.py). Written in the local space of job['into']."""
    import mergefaces
    body = world_brep(job, "target")
    pts = job.get("edge_pts")
    r, rep = mergefaces.merge(sm, body, picked=pts if pts else None,
                              flat_deg=float(job.get("flat_deg") or 0.0), fit_tol=float(job.get("fit_tol") or 0.0))
    if r is None:
        whys = [x["why"] for x in rep["refused"] + rep["failed"]]
        why = "; ".join(dict.fromkeys(whys)) or ("no edge picked" if rep["missed"] else
                                                  "every edge is needed (no two faces on one surface)")
        raise RuntimeError(f"nothing removed ({why})")
    save(to_local(r, job.get("xforms", {}).get(job.get("into", "target"))), job["out"]["result"])
    rep.update(faces_before=body.face_count(), faces=r.face_count(), solid=bool(r.is_manifold_solid()))
    return rep


def _flat_quad(loops, tol):
    """The four corners of a face outline that is one convex, flat loop of four
    straight sides (no holes, no curves), else None. Its bilinear patch is
    then exactly the face -- flat, its edges the outline -- with no trim."""
    np = _np()
    if len(loops) != 1 or len(loops[0]) != 4 or any(isinstance(q, dict) for q in loops[0]):
        return None
    Q = np.array(loops[0], float)
    n = np.cross(Q[2] - Q[0], Q[3] - Q[1])
    if np.linalg.norm(n) <= 1e-12:
        return None
    n /= np.linalg.norm(n)
    if np.abs((Q - Q.mean(0)) @ n).max() > tol:            # not flat: a bilinear patch would be warped
        return None
    turns = [np.cross(Q[(k + 1) % 4] - Q[k], Q[(k + 2) % 4] - Q[(k + 1) % 4]) @ n for k in range(4)]
    side = max(np.linalg.norm(Q[(k + 1) % 4] - Q[k]) for k in range(4))
    if min(turns) <= 1e-6 * side * side:                   # concave or a straight "corner": it would fold
        return None
    return [tuple(map(float, q)) for q in Q]


def _open_edges(b):
    return sum(1 for e in b.edges() if len(e.faces()) == 1)


def _tight_plane(f, pad=0.005):
    """The surface of planar face f cut down to its trim, or None: a plane
    made as a bilinear patch on a parallelogram (the kernel's planar faces,
    our quads) maps uv affinely, so the same patch over the sub-domain round
    the trim's uv box (grown by pad of it) is the same plane -- the trims keep
    their uv curves -- just no bigger than it needs to be. None if the
    surface is not such a plane or is no more than 0.1% too big already."""
    np = _np()
    d = ext.surface_cvs(f.surface())
    if d.get("degree_u") != 1 or d.get("degree_v") != 1 or d.get("count_u") != 2 or d.get("count_v") != 2 \
            or d.get("weights"):
        return None
    (a0, a1), (c0, c1) = (d["knots_u"][0], d["knots_u"][-1]), (d["knots_v"][0], d["knots_v"][-1])
    if a1 - a0 <= 0 or c1 - c0 <= 0:
        return None
    C = np.array(d["points"], float)                      # u-major: (a0,c0) (a0,c1) (a1,c0) (a1,c1)
    o, du, dv = C[0], (C[2] - C[0]) / (a1 - a0), (C[1] - C[0]) / (c1 - c0)
    if np.linalg.norm(C[3] - C[2] - (C[1] - C[0])) > 1e-9 * (np.linalg.norm(C[2] - C[0]) + np.linalg.norm(C[1] - C[0])):
        return None                                       # not a parallelogram: uv is not affine on it
    Q = []
    for e in f.edges():
        t0, t1 = e.parameter_range()
        Q += [e.point_at(t) for t in np.linspace(t0, t1, 33)]
    if not Q:
        return None
    UV = np.linalg.lstsq(np.stack([du, dv], 1), (np.array(Q, float) - o).T, rcond=None)[0].T + (a0, c0)
    (u0, v0), (u1, v1) = UV.min(0), UV.max(0)
    g = pad * max(u1 - u0, v1 - v0)
    u0, v0, u1, v1 = max(u0 - g, a0), max(v0 - g, c0), min(u1 + g, a1), min(v1 + g, c1)
    if (u1 - u0) * (v1 - v0) > 0.999 * (a1 - a0) * (c1 - c0):
        return None
    S = lambda u, v: tuple(map(float, o + (u - a0) * du + (v - c0) * dv))
    return ext.surface_from_cvs(1, 1, [S(u0, v0), S(u0, v1), S(u1, v0), S(u1, v1)],
                                [u0, u0, u1, u1], [v0, v0, v1, v1])


def _shrink_plane(b):
    """A one-face planar BREP (create_planar_faces) with its plane cut down to its trim."""
    srf = _tight_plane(b.faces()[0])
    if srf is None:
        return b
    out = b.copy()
    try:
        ext.replace_face_surfaces_keep_uv(out, [srf])
    except Exception:
        return b
    return out if abs(out.area(1e-6) - b.area(1e-6)) <= 1e-6 * max(b.area(1e-6), 1e-12) else b


def _shrink_planes(b, pick=None):
    """Body b with the planes of its faces (those pick(face) accepts; all if
    None) cut down to their trims -- after a fillet the faces beside it keep
    the sharp face's plane. b itself if nothing changes or the result is not
    the same body (open edges, solidity or area changed)."""
    faces = b.faces()
    tight = [_tight_plane(f) if pick is None or pick(f) else None for f in faces]
    if not any(t is not None for t in tight):
        return b
    out = b.copy()
    # a face left as it is keeps the copy's own surface (setting a face's own
    # surface changes nothing); b's would be shared by the two bodies, and the
    # copy's old one deleted
    srfs = [t if t is not None else f.surface() for t, f in zip(tight, out.faces())]
    try:
        ext.replace_face_surfaces_keep_uv(out, srfs)
        same = _open_edges(out) == _open_edges(b) and bool(out.is_manifold_solid()) == bool(b.is_manifold_solid()) \
            and abs(out.area(1e-6) - b.area(1e-6)) <= 1e-6 * max(b.area(1e-6), 1e-12)
    except Exception:
        return b
    return out if same else b


def job_mesh_to_brep(job):
    """Mesh to BREP (mesh_brep.py): planar faces from their outlines (outer
    loop, then holes) sewn into a body, cylinders added and holes cut
    ({origin, axis, r, h, cut}), then each fillet group ({r, mids}, the sharp
    edges' midpoints) rounded, the largest radius first. Built in world space;
    "base" (before the fillets, if asked for) and "result" written in job['xform']'s space;
    the volume only with job["volume"]."""
    np = _np()
    tol = float(job.get("tol", 1e-6))
    body = None
    parts, tight, late = [], {}, False
    at = lambda q: tuple(q["p"]) if isinstance(q, dict) else tuple(q)
    for loops in job["faces"]:
        quad = _flat_quad(loops, tol)
        if quad is not None:                  # four straight sides: the bilinear patch on its corners, untrimmed
            q0, q1, q2, q3 = quad
            parts.append(ext.brep_from_surface(ext.surface_from_cvs(1, 1, [q0, q3, q1, q2],
                                                                    [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0])))
            continue
        cs = []
        for P in loops:                       # a point: a line to the next; {p, cvs, knots, degree}: a curve to it
            for k, q in enumerate(P):
                if isinstance(q, dict):
                    cs.append(ext.curve_from_cvs(int(q["degree"]), [tuple(c) for c in q["cvs"]], list(q["knots"]),
                                                 list(q["weights"]) if q.get("weights") else None))
                else:
                    cs.append(sm.create_line_segment(at(q), at(P[(k + 1) % len(P)])))
        parts.append(sm.create_planar_faces(cs))
        if any(len(P) == 1 and isinstance(P[0], dict) for P in loops):
            late = True                       # a whole circle (a sewn cone's end): stitched cut down, it lost ~1e-5
                                              # of its radius; cut down after stitching it stays exact
        else:
            tight[len(parts) - 1] = _shrink_plane(parts[-1])   # its plane cut down to the outline
    for g in job.get("patches", []):          # a free-form patch: a B-spline (u-major net; bicubic unless said)
        d = int(g.get("degree", 3))
        parts.append(ext.brep_from_surface(ext.surface_from_cvs(d, d, [tuple(c) for c in g["net"]],
                                                                list(g["ku"]), list(g["kv"]))))
    for w in job.get("sweeps", []):           # a boxy bevel / cut cylinder: ruled between its curves at its two ends
        pts = [tuple(c) for a, b in zip(w["cvs"], w["cvs2"]) for c in (a, b)]
        wts = [float(x) for x in w["weights"] for _ in (0, 1)] if w.get("weights") else None
        parts.append(ext.brep_from_surface(ext.surface_from_cvs(int(w["degree"]), 1, pts, list(w["knots"]),
                                                                [0.0, 0.0, 1.0, 1.0], wts)))
    def sew(ps):
        b = ps[0].copy()
        for q in ps[1:]:                      # faces side by side (no intersecting: they only share edges)
            ext.append_brep(b, q)
        return sm.stitch_advanced(b, tol, squeeze_small_edges=False, making_manifold_solid=True)[0]
    if parts:
        # the planes cut down to their outlines; their trim edges move by ~1e-6 doing so, which can
        # keep a fine profile (a 16-segment boxy bevel) from stitching: then the kernel's own planes
        body = sew([tight.get(k, q) for k, q in enumerate(parts)])
        if any(tight[k] is not parts[k] for k in tight) and not body.is_manifold_solid():
            plain = sew(parts)
            if plain.is_manifold_solid() or _open_edges(plain) < _open_edges(body):
                body = plain
        try:
            sm.unify_normals(body, _widest(body), 100)
        except Exception:
            pass
        if body.is_manifold_solid():
            h = sm.heal_brep(body)
            body = h if h is not None and h.face_count() else body
    for c in job.get("cylinders", []):
        cyl = sm.create_cylinder((0.0, 0.0, 0.0), float(c["r"]), float(c["h"]))
        ax = np.array(c["axis"], float)
        if ax[2] < 1 - 1e-12:
            k = np.cross((0.0, 0.0, 1.0), ax)
            k = k / np.linalg.norm(k) if np.linalg.norm(k) > 1e-12 else np.array([1.0, 0.0, 0.0])
            cyl = sm.rotate(cyl, (0.0, 0.0, 0.0), tuple(map(float, k)), float(np.degrees(np.arccos(np.clip(ax[2], -1, 1)))))
        cyl = sm.translate(cyl, tuple(map(float, c["origin"])))
        if body is None:
            body = cyl
            continue
        op = sm.BooleanOp.DIFFERENCE if c["cut"] else sm.BooleanOp.UNION
        out = sm.boolean(body, cyl, operation=op)
        if out is None or out.face_count() == 0:
            raise RuntimeError("a hole or cylinder could not be combined with the body")
        body = out
    if body is None:
        raise RuntimeError("nothing to build")
    solid = bool(body.is_manifold_solid())
    base = body.copy()
    done, failed = [], []
    for g in job.get("fillets", []):
        b = body.copy()
        edges = b.edges()
        mids = np.array([_edge_mid(e) if _edge_mid(e) is not None else [np.inf] * 3 for e in edges], float)
        sel = []
        for m in g["mids"]:
            i = int(np.argmin(np.linalg.norm(mids - np.array(m), axis=1)))
            if len(edges[i].faces()) == 2 and edges[i] not in sel:
                sel.append(edges[i])
        try:
            r = sm.fillet_edges(b, sel, radius=float(g["r"])) if sel else None
        except Exception:
            r = None
        if r is None or r.face_count() == 0:
            failed.append(g["r"])
            continue
        body = r
        done.append(g)
    if done or job.get("cylinders") or late:  # planes a fillet or a hole cut into: down to what is left of them
        body = _shrink_planes(body)
    xf = job.get("xform")
    if "base" in job["out"]:                  # (SubD to BREP has no fillets: it asks for the result only)
        save(to_local(base, xf), job["out"]["base"])
    save(to_local(body, xf), job["out"]["result"])
    volume = None                             # only on request: it took 0.1-0.25 s of a SubD body's 0.3 s here
    if job.get("volume") and solid:
        try:
            volume = abs(float(body.volume(1e-6)))
        except Exception:
            volume = 0.0
    return {"solid": solid and bool(body.is_manifold_solid()), "faces": body.face_count(), "volume": volume,
            "filleted": done, "failed": failed}


def job_subd_solve(job):
    """SubD to BREP in the background (subd_brep.start): the cage solved by subd_core (the solver without
    Blender), the faces sewn as mesh_to_brep does ("result"), their nets saved for the body's display mesh
    (nets.npz). This worker stays up, so the solver's state per cage (local re-solve) carries over."""
    np = _np()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if here not in sys.path:
        sys.path.append(here)             # (last: nothing in the add-on's folder shadows the standard library)
    import subd_core
    subd_core.KERNEL[0] = lambda: ext
    a = job["args"]
    V = np.array(job["V"], float)
    F = [tuple(int(x) for x in f) for f in job["F"]]
    sharp = {tuple(int(x) for x in e) for e in job["sharp"]}

    def make_brep(patches, tol):
        sub = {"op": "mesh_to_brep", "patches": patches, "tol": tol, "xform": None, "faces": [], "cylinders": [],
               "fillets": [], "sweeps": [], "out": {"result": job["out"]["result"]}, "out_dir": job["out_dir"]}
        return job_mesh_to_brep(sub), None
    _, nets, knots, st, conv, info = subd_core.solve(
        a["name"], V, F, sharp, float(a["angle"]), bool(a["g2"]), float(a["curvature"]), a["degree"],
        bool(a["keep_corners"]), bool(a["fast"]), bool(a["reuse"]), make_brep, checks=False,
        semi={(int(e[0]), int(e[1])): float(e[2]) for e in job.get("semi", [])}, semi_mode=a.get("semi_mode", "LOCAL"))
    arrays = {}
    for i, (n, (ku, kv)) in enumerate(zip(nets, knots)):
        arrays["n%d" % i], arrays["u%d" % i], arrays["v%d" % i] = (np.asarray(n, float), np.asarray(ku, float),
                                                                   np.asarray(kv, float))
    np.savez(os.path.join(job["out_dir"], "nets.npz"), **arrays)
    return {"faces": len(nets)}


_STORE = [None]


class _NeedsBlender(BaseException):
    """Meshing came to something only Blender has. (No Exception: the meshing code gets round those in its own way,
    and the mesh would not be the one Blender makes.)"""


def _store():
    """The add-on's store module, for its meshing (kernel_mesh and what that calls use no Blender): imported in a
    package of its own with this process's kernel, beside stand-ins for bpy and mathutils that only say so when
    something does use them."""
    if _STORE[0] is None:
        import importlib
        import types
        here = os.path.dirname(os.path.abspath(__file__))

        def absent(name):
            def __getattr__(attr):
                if attr.startswith("__"):
                    raise AttributeError(attr)
                raise _NeedsBlender(f"{name}.{attr}")
            return __getattr__

        class Absent:
            def __new__(cls, *args, **kw):
                raise _NeedsBlender("mathutils")
        for name in ("bpy", "mathutils"):
            m = types.ModuleType(name)
            m.__getattr__ = absent(name)
            sys.modules[name] = m
        sys.modules["mathutils"].Matrix = sys.modules["mathutils"].Vector = Absent
        pack, kern = types.ModuleType("nproto_addon"), types.ModuleType("nproto_addon.kernel")
        pack.__path__, kern.__path__ = [os.path.dirname(here)], [here]
        kern.sm, kern.ext, kern.load = sm, ext, lambda: sm
        pack.kernel = kern
        sys.modules[pack.__name__], sys.modules[kern.__name__] = pack, kern
        _STORE[0] = importlib.import_module("nproto_addon.store")
    return _STORE[0]


def job_mesh(job):
    """What importmesh needs of a B-rep: the overlay's data as JSON (saved to job["disp"], if asked for), the display mesh and
    what it is remembered by (arrays, saved to job["mesh"])."""
    import contextlib
    import io
    np = _np()
    said = io.StringIO()
    try:
        with contextlib.redirect_stdout(said):
            store = _store()
            brep = load(job["brep"])
            if "disp" in job:
                with open(job["disp"], "w") as f:
                    json.dump(store._display_data(brep), f)
            with open(job["brep"]) as f:
                rest, nums = store._shape(f.read())
            entry = store.kernel_mesh(brep, job["settings"], job.get("refine", True))
    except _NeedsBlender as exc:
        raise RuntimeError(f"needs Blender ({exc})")
    if entry is None:
        raise RuntimeError("the mesh is not all triangles")
    pts, nrm, tris, loop_n, took = entry
    arrays = {"nums": nums, "pts": pts, "nrm": nrm, "tris": tris}
    if loop_n is not None:
        arrays["loop_n"] = loop_n
    np.savez(job["mesh"], **arrays)
    return {"took": took, "rest": rest.hex(), "said": said.getvalue()}


def job_measure(job):
    """What a body measures (measurebg)."""
    from massprops import measures
    return measures(load(job["brep"]), 1e-6)


JOBS = {"mesh": job_mesh, "measure": job_measure, "subd_solve": job_subd_solve, "retarget": job_retarget, "edge_fillet": job_edge_fillet, "trim": job_trim, "untrim_region": job_untrim_region, "untrim_preview": job_untrim_preview, "fillet": job_fillet, "split": job_split, "join": job_join, "unjoin": job_unjoin, "boolean": job_boolean, "push_pull": job_push_pull, "rotate_face": job_rotate_face, "move_face": job_move_face, "replace_face": job_replace_face, "extrude_face": job_extrude_face,
        "flip": job_flip, "cap_solid": job_cap_solid, "boundary_fill": job_boundary_fill, "offset": job_offset, "thicken": job_thicken, "shell": job_shell, "remove_fillets": job_remove_fillets, "merge_faces": job_merge_faces, "remove_faces": job_remove_faces,
        "mesh_to_brep": job_mesh_to_brep, "face_cvs": job_face_cvs, "imprint": job_imprint}


RESULT_MARK = "@@nproto-result@@ "   # (serve mode: the line that carries a job's result)


def _run(path):
    with open(path) as f:
        job = json.load(f)
    try:
        res = JOBS[job["op"]](job)
        if isinstance(res, dict) and job.get("_pick_far"):
            res["pick_far"] = job["_pick_far"]          # how the stored picks matched (_pick_stat)
        return {"ok": True, "result": res}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "trace": traceback.format_exc()}


def serve():
    """Stay up: one job file path per line on stdin, each answered by a RESULT_MARK line on stdout (jobs.py
    keeps one of these running so a job does not pay for starting Python and loading the kernel)."""
    for line in sys.stdin:
        path = line.strip()
        if not path:
            continue
        res = _run(path)
        sys.stdout.write("\n" + RESULT_MARK + json.dumps(res) + "\n")
        sys.stdout.flush()


def main():
    if sys.argv[1] == "--serve":
        serve()
        return
    res = _run(sys.argv[1])
    sys.stdout.write("\n" + json.dumps(res) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
