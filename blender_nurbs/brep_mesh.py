"""BREP to Mesh: plain mesh objects from NURBS objects, for rendering,
texturing and animation -- meshed afresh at a chosen detail, not a copy of the
display mesh.

Light (default) gives each face the lightest mesh that still shades like it:
  * a flat face is one n-gon (with holes a few, as Blender's faces have none);
  * a curved face is a grid of quads along its (u, v) lines, only as dense as
    the surface bends in each direction -- a cylinder's side is one strip of
    long quads, a sphere a quad grid with triangle fans at its poles. Quads
    Along Trims (default): a trim cutting across the grid gets a row of quads
    along it (cells it runs through no longer than 3x wide), a trim along a
    grid line is sampled where the other lines cross it, so the cells along
    it end in quads; from the row to the grid, rings of points twice as far
    apart each grade the triangles in between. A face where
    that would not mesh cleanly is meshed as before.
Triangles: the same mesh split into triangles (game engines, glTF).

Every B-rep edge is sampled once and the faces on both sides use those points,
so the mesh is welded where the B-rep is joined. Each face corner gets the
exact normal of its own face (creases stay sharp, tangent joins smooth) and
texture coordinates: Real Size in metres (a texture keeps its scale from face
to face), faces meeting smoothly joined into one island flattened at true
size (uvislands), or 0-1 per face from its (u, v). Seams are where the UVs
jump, creases over 30 degrees are marked sharp, and the face attribute "brep_face"
says which B-rep face a polygon belongs to (select by it to give faces their
own materials).

Detail sets the largest distance from the mesh to the surface (Chord, a
fraction of the object's size) and the largest turn between neighbouring
edges or grid lines (Angle)."""

import math

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty
from mathutils import geometry as mgeom

from . import store, uvislands

DETAIL = {"LOW": (0.004, 15.0), "MEDIUM": (0.001, 7.5), "HIGH": (0.00025, 3.0)}
CREASE_DEG = 30.0
LAST = {}       # what the last conversion made, for the Adjust Last Operation panel


def _unit(x):
    x = np.asarray(x, float)
    n = float(np.linalg.norm(x))
    return x / n if n > 0 else x


def _turn(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0 or nb <= 0:
        return 0.0
    return math.acos(max(-1.0, min(1.0, float(np.dot(a, b)) / (na * nb))))


def _seg_dist(P, A, B):
    """Distances of the points P (k, 3) from the segment AB."""
    d = B - A
    L2 = float(d @ d)
    if L2 <= 0:
        return np.linalg.norm(P - A, axis=-1)
    t = np.clip(((P - A) @ d) / L2, 0.0, 1.0)
    return np.linalg.norm(P - (A + t[:, None] * d), axis=-1)


def _turning(T):
    """Largest total turn (radians) of the tangents T (rows, samples, 3) along a row."""
    a, b = T[:, :-1], T[:, 1:]
    na, nb = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2)
    good = (na > 1e-12 * max(float(na.max()), 1e-300)) & (nb > 1e-12 * max(float(nb.max()), 1e-300))
    c = np.where(good, (a * b).sum(axis=2) / np.where(good, na * nb, 1.0), 1.0)
    return float(np.arccos(np.clip(c, -1.0, 1.0)).sum(axis=1).max()) if len(T) else 0.0


def dense_count(turn, ang, base=17, cap=1025):
    """Samples along a direction turning by `turn`: four per allowed angle, so
    the lines kept from them come out at most a third denser than needed."""
    return int(min(cap, max(base, 4 * math.ceil(turn / ang) + 1)))


def distribute(params, X, T, chord, ang):
    """Lines along a direction, spread evenly by how much it bends: each step
    between the samples X (rows, samples, 3), with tangents T, costs
    max(turn / ang, sqrt(turn * length / (8 chord))) on its worst row -- the
    pieces it needs for the angle and for the chord (an arc's sagitta is
    length * turn / 8). N = the total rounded up; the lines go at equal shares
    of it. So a symmetric shape gets symmetric lines and the spacing changes
    smoothly with the curvature (picking lines one after another from an end
    left a short piece at the far end); a straight direction keeps its ends."""
    a, b = T[:, :-1], T[:, 1:]
    na, nb = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2)
    good = (na > 1e-12 * max(float(na.max()), 1e-300)) & (nb > 1e-12 * max(float(nb.max()), 1e-300))
    c = np.where(good, (a * b).sum(axis=2) / np.where(good, na * nb, 1.0), 1.0)
    turn = np.arccos(np.clip(c, -1.0, 1.0))
    L = np.linalg.norm(np.diff(X, axis=1), axis=2)
    cost = np.maximum(turn / ang, np.sqrt(turn * L / (8.0 * chord))).max(axis=0)
    total = float(cost.sum())
    n = max(1, int(math.ceil(total - 1e-6)))
    params = np.asarray(params, float)
    if n == 1:
        return np.array([params[0], params[-1]])
    cum = np.concatenate([[0.0], np.cumsum(cost)])
    out = np.interp(total * np.arange(n + 1) / n, cum, params)
    out[0], out[-1] = params[0], params[-1]
    return out


def sample_edge(e, chord, ang):
    """Parameters along B-rep edge e, spread like a face's grid lines
    (distribute): within chord of the curve, turning by at most ang between
    neighbours. A straight edge keeps its two ends."""
    t0, t1 = (float(x) for x in e.parameter_range())
    tc = np.linspace(t0, t1, 65)
    Tc = np.array([e.tangent_at(float(t)) for t in tc], float)
    D = dense_count(_turning(Tc[None]), ang)
    ts = np.linspace(t0, t1, D)
    X = np.array([e.point_at(float(t)) for t in ts], float)
    T = np.array([e.tangent_at(float(t)) for t in ts], float)
    return distribute(ts, X[None], T[None], chord, ang)


def _inside(Q, loops):
    """Even-odd: which of the 2D points Q lie inside the closed polygons."""
    Q = np.asarray(Q, float).reshape(-1, 2)
    res = np.zeros(len(Q), bool)
    if not len(Q):
        return res
    x, y = Q[:, 0][:, None], Q[:, 1][:, None]
    for L in loops:
        A = np.asarray(L, float)
        B = np.roll(A, -1, axis=0)
        ax, ay, bx, by = A[:, 0][None], A[:, 1][None], B[:, 0][None], B[:, 1][None]
        cross = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = (bx - ax) * (y - ay) / (by - ay) + ax
        res ^= ((cross & (x < xc)).sum(axis=1) % 2) == 1
    return res


def _boundary_dist(Q, loops, batch=2048):
    """Distance of each 2D point to the nearest polygon edge."""
    Q = np.asarray(Q, float).reshape(-1, 2)
    A = np.vstack([np.asarray(L, float) for L in loops])
    B = np.vstack([np.roll(np.asarray(L, float), -1, axis=0) for L in loops])
    d = B - A
    L2 = np.maximum((d * d).sum(axis=1), 1e-300)
    out = np.empty(len(Q))
    for s in range(0, len(Q), batch):
        q = Q[s:s + batch][:, None]
        t = np.clip(((q - A[None]) * d[None]).sum(axis=2) / L2[None], 0.0, 1.0)
        out[s:s + batch] = np.linalg.norm(q - (A[None] + t[..., None] * d[None]), axis=2).min(axis=1)
    return out


def _area2(L):
    L = np.asarray(L, float)
    x, y = L[:, 0], L[:, 1]
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) * 0.5


def _plane_axis(n, pts):
    """First axis of a flat face's (u, v): along its outline's main direction (snapping.face_axis)."""
    from .snapping import face_axis
    P = np.asarray(pts, float)
    seg = np.stack([P, np.roll(P, -1, axis=0)], axis=1) if len(P) >= 2 else np.zeros((0, 2, 3))
    return _unit(face_axis(n, seg))


class Mesher:
    """Meshes one B-rep (local space): vertices P, polygons with their corner
    (u, v) and normals, the mesh edges lying on B-rep edges."""

    def __init__(self, brep, chord_rel, angle_deg, uv_mode="REAL", trim_quads=True):
        self.brep = brep
        try:
            lo, hi = (np.array(x, float) for x in brep.bounding_box())
            self.diag = float(np.linalg.norm(hi - lo)) or 1.0
        except Exception:
            self.diag = 1.0
        self.chord = chord_rel * self.diag
        self.ang = math.radians(angle_deg)
        self.uv_mode = uv_mode
        self.trim_quads = trim_quads
        self.P = []
        self._vkey = {}
        self._edges = {}
        self.polys = []         # (vertex indices, corner uvs, corner normals, face index, kind):
        #                         kind "flat" (an n-gon), "holes" (a flat face's triangles, around
        #                         its holes: joined into n-gons), "curved" (triangles: joined into quads)
        self.seams = set()      # (i, j), i < j: mesh edges on B-rep edges
        self.problems = []      # faces meshed coarsely or skipped, for the report
        self._req = {}          # edge -> parameters an untrimmed face's grid lines meet it at
        self._treq = {}         # edge -> where a trimmed face's grid lines cross it (a trim along a line)
        self._xreq = {}         # edge -> where one trimmed face's grid lines cross it (a trim across them)

    # -- shared points -----------------------------------------------------
    def _add(self, p):
        self.P.append(np.asarray(p, float))
        return len(self.P) - 1

    def _vertex(self, v):
        k = self._vkey.get(v)
        if k is None:
            p = v.point
            k = self._vkey[v] = self._add(p() if callable(p) else p)
        return k

    def edge(self, e):
        """(parameters, vertex indices) of B-rep edge e from its start vertex
        to its end vertex, sampled once for both of its faces."""
        r = self._edges.get(e)
        if r is None:
            a, b = self._vertex(e.start_vertex()), self._vertex(e.end_vertex())
            try:
                length = float(e.length())
            except Exception:
                length = 1.0
            if length <= 1e-12 * self.diag:
                r = (np.zeros(1), [a])
            else:
                req = self._req.get(e)
                if req is not None:                  # a side of an untrimmed face: its grid lines' points
                    t0, t1 = (float(x) for x in e.parameter_range())
                    ts = _merge(np.array([t0, t1] + sorted(req), float), 1e-9 * abs(t1 - t0))
                else:
                    ts = sample_edge(e, self.chord, self.ang)
                    treq = self._treq.get(e)
                    xreq = self._xreq.get(e)
                    t0, t1 = (float(x) for x in e.parameter_range())
                    x = _join_requests(xreq or [], ts, max(1.5 * len(ts), 8))
                    if treq and len(treq) <= max(1.5 * len(ts), 8):
                        # a trim along a trimmed face's grid line: where its lines cross (not when that
                        # is far denser than the edge needs: the face across would drown in points)
                        ts = _merge(np.array([t0, t1] + sorted(treq), float), 1e-9 * abs(t1 - t0))
                    if len(x):
                        # a trim across a face's grid: where its lines cross too, the edge's other
                        # points left out right next to one
                        d = np.diff(ts)
                        near = np.minimum(np.r_[d[0], d], np.r_[d, d[-1]]) if len(d) else np.ones(len(ts))
                        far = np.abs(ts[:, None] - x[None]).min(axis=1) > (0.25 if treq else 0.4) * np.abs(near)
                        far[0] = far[-1] = True
                        ts = _merge(np.sort(np.r_[ts[far], x]), 1e-9 * abs(t1 - t0))
                p0 = np.array(e.point_at(ts[0]), float)
                if np.linalg.norm(p0 - self.P[a]) > np.linalg.norm(p0 - self.P[b]) + 1e-12 * self.diag:
                    a, b = b, a                  # its parameter runs from the end vertex
                # two faces' grid lines can ask for (almost) the same point at parameters a hair
                # apart (closest_point noise): one vertex for both, or the faces each take their
                # own and the mesh is left unwelded there
                X = np.array([e.point_at(float(t)) for t in ts], float)
                X[0], X[-1] = self.P[a], self.P[b]
                eps = 1e-6 * self.diag
                keep = [0]
                for k in range(1, len(ts) - 1):
                    if np.linalg.norm(X[k] - X[keep[-1]]) > eps and np.linalg.norm(X[k] - X[-1]) > eps:
                        keep.append(k)
                keep.append(len(ts) - 1)
                ts = ts[keep]
                idx = [a] + [self._add(X[k]) for k in keep[1:-1]] + [b]
                r = (ts, idx)
                for i, j in zip(idx[:-1], idx[1:]):
                    if i != j:
                        self.seams.add((min(i, j), max(i, j)))
            self._edges[e] = r
        return r

    def _loop_indices(self, loop):
        """Vertex indices around one boundary loop: [(indices, edge)] per edge use, oriented."""
        out = []
        for e, fwd in loop:
            ts, idx = self.edge(e)
            idx = list(idx)
            sv = e.start_vertex()
            if not fwd:
                idx = idx[::-1]
            # the edge's samples may run end -> start: orient them by its start vertex
            first = self._vkey.get(sv)
            if first is not None and len(idx) > 1:
                want_first = first if fwd else self._vkey.get(e.end_vertex())
                if want_first is not None and idx[0] != want_first and idx[-1] == want_first:
                    idx = idx[::-1]
            out.append((idx, e))
        return out

    # -- faces ---------------------------------------------------------------
    def run(self):
        """Grid lines of every curved face first; an untrimmed face's lines
        then set the points on its edges (so its grid meets them in clean
        quads, and a loft's two rails get the same columns instead of each
        its own); then the faces are meshed."""
        faces = list(self.brep.faces())
        plan = {}
        for fi, f in enumerate(faces):
            try:
                s = f.surface()
                plan[fi] = (s, None if s.is_planar(1e-9 * self.diag) else self._grid(f, s))
            except Exception as exc:
                self.problems.append(f"face {fi}: {exc}")
        # a flat face with holes is cut into triangles: more points on its edges only add slivers
        holed = set()
        for fi, (s, g) in plan.items():
            if g is None:
                try:
                    loops = faces[fi].boundary_loops()
                except Exception:
                    continue
                if len(loops) > 1:
                    holed.update(e for loop in loops for e, _ in loop)
        for s, g in plan.values():
            for e, ts, across in (g or {}).get("trim_requests", ()):
                if e in holed:
                    continue
                if not across:
                    self._treq.setdefault(e, set()).update(ts)
                else:
                    self._xreq.setdefault(e, []).append(sorted(ts))
        for s, g in plan.values():
            for e, pts in (g or {}).get("requests", ()):
                req = self._req.setdefault(e, set())
                t0, t1 = (float(x) for x in e.parameter_range())
                margin = 1e-7 * abs(t1 - t0)
                for p in pts:
                    try:
                        _, t, d = e.closest_point(tuple(float(x) for x in p))
                    except Exception:
                        continue
                    if d <= 1e-6 * self.diag and t0 + margin < t < t1 - margin:
                        req.add(float(t))
        for fi, (s, g) in plan.items():
            try:
                if g is None:
                    self._planar(fi, faces[fi], s)
                else:
                    self._curved(fi, faces[fi], s, g)
            except Exception as exc:
                self.problems.append(f"face {fi}: {exc}")
        return self

    def _outward(self, f, s, u, v):
        try:
            return _unit(f.outward_normal_at_uv(u, v))
        except Exception:
            return _unit(s.normal(u, v))

    def _planar(self, fi, f, s):
        (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
        n = self._outward(f, s, 0.5 * (u0 + u1), 0.5 * (v0 + v1))
        loops = []
        for loop in f.boundary_loops():
            ids = []
            for idx, _ in self._loop_indices(loop):
                for i in idx:
                    if not ids or ids[-1] != i:
                        ids.append(i)
            if len(ids) > 1 and ids[0] == ids[-1]:
                ids.pop()
            if len(ids) >= 3:
                loops.append(ids)
        if not loops:
            self.problems.append(f"face {fi}: no boundary")
            return
        P = np.array(self.P)
        ua = _plane_axis(n, P[loops[0]])
        va = np.cross(n, ua)
        o = P[loops[0][0]]
        xy = lambda ids: np.stack([(P[ids] - o) @ ua, (P[ids] - o) @ va], axis=1)
        if len(loops) == 1:
            ids = loops[0]
            if _area2(xy(ids)) < 0:
                ids = ids[::-1]
            self._add_flat(fi, ids, xy(ids), n)
            return
        # holes: a few n-gons (Blender's faces have none)
        allids = [i for L in loops for i in L]
        coords = xy(allids)
        faces, k = [], 0
        for L in loops:
            faces.append(list(range(k, k + len(L))))
            k += len(L)
        # triangles with the holes left out (output 2), joined into n-gons later
        vs, _, fs, orig, _, _ = mgeom.delaunay_2d_cdt([tuple(c) for c in coords], [], faces, 2,
                                                      1e-9 * self.diag, True)
        vid = []
        for j, ov in enumerate(orig):
            if ov:
                vid.append(allids[ov[0]])
            else:                                    # a crossing the triangulation added: on the plane
                vid.append(self._add(o + vs[j][0] * ua + vs[j][1] * va))
        for fc in fs:
            ids = [vid[j] for j in fc]
            c = np.array([[vs[j][0], vs[j][1]] for j in fc])
            if _area2(c) < 0:
                ids, c = ids[::-1], c[::-1]
            self._add_flat(fi, ids, c, n, kind="holes", span=coords)

    def _add_flat(self, fi, ids, c, n, kind="flat", span=None):
        c = np.asarray(c, float)
        if self.uv_mode == "NORMALIZED":
            ref = np.asarray(span if span is not None else c, float)
            lo, size = ref.min(axis=0), max(float(np.ptp(ref, axis=0).max()), 1e-300)
            c = (c - lo) / size
        self.polys.append((list(ids), [tuple(x) for x in c], [tuple(n)] * len(ids), fi, kind))

    def _grid(self, f, s):
        """A curved face's grid lines U, V (distribute: from rows across the
        whole face), its sizes and Newton starts, and -- for an untrimmed face
        (one loop, every edge on a side of its domain) -- the points where
        its lines meet each edge, which then sample that edge."""
        (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
        Pu, Pv = (u1 - u0) or 1.0, (v1 - v0) or 1.0
        per = store._periodic(s)
        try:
            from .store import _k
            cv = _k()[1].surface_cvs(s)
            cu, cv_ = int(cv["count_u"]), int(cv["count_v"])
        except Exception:
            cu, cv_ = 4, 4
        der = lambda uu, vv: np.array([[np.array(s.derivatives(float(a), float(b)), float) for b in vv]
                                       for a in uu])                      # (len uu, len vv, 3, 3)
        G = 33
        gu, gv = np.linspace(u0, u1, G), np.linspace(v0, v1, G)
        C = der(gu, gv)                                # a coarse grid: turning, sizes, Newton starts
        Xc = C[:, :, 0]
        Du = dense_count(_turning(C[:, :, 1].transpose(1, 0, 2)), self.ang)
        Dv = dense_count(_turning(C[:, :, 2]), self.ang)
        Ru, Rv = (min(33, max(9, 4 * (c - 1) + 1)) for c in (cu, cv_))
        fu, rv = np.linspace(u0, u1, Du), np.linspace(v0, v1, Rv)
        A = der(fu, rv).transpose(1, 0, 2, 3)          # rows along u at Rv heights
        U = distribute(fu, A[:, :, 0], A[:, :, 1], self.chord, self.ang)
        ru, fv = np.linspace(u0, u1, Ru), np.linspace(v0, v1, Dv)
        A = der(ru, fv)                                # rows along v
        V = distribute(fv, A[:, :, 0], A[:, :, 2], self.chord, self.ang)
        Lu = float(np.linalg.norm(np.diff(Xc, axis=0), axis=2).sum(axis=0).mean()) or 1.0
        Lv = float(np.linalg.norm(np.diff(Xc, axis=1), axis=2).sum(axis=1).mean()) or 1.0
        sx, sy = Lu / Pu, Lv / Pv
        flat = Xc.reshape(-1, 3)

        def feet(Q):
            k = store.nearest_rows(flat, Q)
            return np.array([store._newton_uv(s, q, gu[kk // G], gv[kk % G], ((u0, u1), (v0, v1)), per)
                             for q, kk in zip(Q, k.tolist())], float).reshape(-1, 2)

        requests = []
        loops = f.boundary_loops()
        if len(loops) == 1:
            sides = []
            for e, _fwd in loops[0]:
                try:
                    if float(e.length()) <= 1e-12 * self.diag:
                        continue
                    t0, t1 = (float(x) for x in e.parameter_range())
                    q = feet(np.array([e.point_at(t0 + (t1 - t0) * k) for k in (0.25, 0.5, 0.75)], float))
                except Exception:
                    sides = None
                    break
                on = lambda x, ref, P_: bool(np.all(np.abs(x - ref) < 1e-6 * P_))
                ends = feet(np.array([e.point_at(t0), e.point_at(t1)], float))
                if on(q[:, 1], v0, Pv) or on(q[:, 1], v1, Pv):
                    sides.append((e, "v", v0 if on(q[:, 1], v0, Pv) else v1, ends[:, 0]))
                elif on(q[:, 0], u0, Pu) or on(q[:, 0], u1, Pu):
                    sides.append((e, "u", u0 if on(q[:, 0], u0, Pu) else u1, ends[:, 1]))
                else:
                    sides = None                       # a trim: the face isn't untrimmed
                    break
            if sides:
                # where a side is split into several edges, a grid line runs through the vertex
                U = _snap_lines(U, [x for _, c, _, ends in sides if c == "v" for x in ends])
                V = _snap_lines(V, [x for _, c, _, ends in sides if c == "u" for x in ends])
                for e, c, at, _ in sides:
                    pts = [s.evaluate(float(u), float(at)) for u in U[1:-1]] if c == "v" else \
                        [s.evaluate(float(at), float(v)) for v in V[1:-1]]
                    requests.append((e, pts))
        trim_requests = []
        U0, V0 = U, V
        if not requests and self.trim_quads:
            samples = self._trim_samples(loops, per, (u0, u1, v0, v1), feet)
            # no cells much longer than wide where a trim runs through them (a hole in a cylinder's
            # side, which has no rows along its straight lines, would be meshed with long slivers)
            across = []
            for _, _, Q in samples:
                span = np.ptp(Q * (sx, sy), axis=0)
                if min(span) > 0.02 * max(span):          # a trim across the grid, not along a line
                    across.append(Q)
            if across:
                U, V = _cap_aspect(U, sx, V, sy, pts=np.vstack(across))
            if not self._reaches_pole(s, loops, (u0, u1, v0, v1), feet):
                # (at a pole the outline's (u, v) can run back along a trim: points put on both
                # would meet and leave a crack)
                trim_requests = self._trim_requests(samples, U, V, sx, sy, per, (u0, u1, v0, v1))
        return {"U": U, "V": V, "Lu": Lu, "Lv": Lv, "flat": flat, "gu": gu, "gv": gv, "G": G, "per": per,
                "requests": requests, "trim_requests": trim_requests, "U0": U0, "V0": V0}

    def _reaches_pole(self, s, loops, dom, feet):
        """Whether the face's boundary reaches a pole (the surface collapses
        at one of its vertices)."""
        u0, u1, v0, v1 = dom
        Pu, Pv = (u1 - u0) or 1.0, (v1 - v0) or 1.0
        pts = []
        for loop in loops:
            for e, _fwd in loop:
                for v in (e.start_vertex(), e.end_vertex()):
                    p = v.point
                    pts.append(np.asarray(p() if callable(p) else p, float))
        if not pts:
            return False
        try:
            Q = feet(np.array(pts, float))
        except Exception:
            return True
        for q in Q:
            uu = u0 + (q[0] - u0) % Pu
            vv = v0 + (q[1] - v0) % Pv
            try:
                _, a, b = s.derivatives(float(uu), float(vv))
            except Exception:
                return True
            if min(np.linalg.norm(a) * Pu, np.linalg.norm(b) * Pv) < 1e-6 * self.diag:
                return True
        return False

    def _trim_samples(self, loops, per, dom, feet):
        """(edge, parameters, (u, v)) along each trim edge of a face, a seam
        once (its lines cross both its sides at the same points: without them
        the seam keeps only its ends and the cells along it end in fans), the
        (u, v) continuous across a periodic seam."""
        u0, u1, v0, v1 = dom
        Pu, Pv = (u1 - u0) or 1.0, (v1 - v0) or 1.0
        seen = set()
        out = []
        for loop in loops:
            for e, _fwd in loop:
                if e in seen:
                    continue
                seen.add(e)
                try:
                    if float(e.length()) <= 1e-12 * self.diag:
                        continue
                    ts = sample_edge(e, self.chord, self.ang)
                    ts = np.interp(np.linspace(0, len(ts) - 1, 4 * (len(ts) - 1) + 1), np.arange(len(ts)), ts)
                    Q = feet(np.array([e.point_at(float(t)) for t in ts], float))
                except Exception:
                    continue
                for c, (p_, P_) in enumerate(((per[0], Pu), (per[1], Pv))):
                    if p_:
                        for j in range(1, len(Q)):
                            Q[j, c] += round((Q[j - 1, c] - Q[j, c]) / P_) * P_
                out.append((e, ts, Q))
        return out

    def _trim_requests(self, samples, U, V, sx, sy, per, dom):
        """The edge parameters at which the face's grid lines cross its
        trims: sampled there, the cells the trims cut end on the trim's own
        points (a trim along a line: quads instead of teeth of triangles; a
        trim across the grid: cut cells, see _grid_cut)."""
        u0, u1, v0, v1 = dom
        Pu, Pv = (u1 - u0) or 1.0, (v1 - v0) or 1.0
        steps = [float(np.median(np.diff(L))) * sc for L, sc in ((U, sx), (V, sy)) if len(L) > 1]
        g = min(steps) if steps else 0.0
        out = []
        if g <= 0:
            return out
        for e, ts, Q in samples:
            t0, t1 = (float(x) for x in e.parameter_range())
            XY = Q * (sx, sy)
            span = np.ptp(XY, axis=0)
            across = min(span) > 0.02 * max(span)
            if across:
                # across the grid: where both families cross it, in grid-index space (cells unit
                # squares); a node less than about 0.4 of a cell from it gets its foot on the trim
                # instead of the two crossings next to it (else a sliver cuts that corner)
                Ix = np.stack([_to_index(Q[:, 0], U, Pu, per[0]), _to_index(Q[:, 1], V, Pv, per[1])], axis=1)
                found = _index_requests(Ix, ts)
            else:
                c = 0 if span[0] >= span[1] else 1   # along u (crossed by U lines) or along v
                lines, P_, pc = (U, Pu, per[0]) if c == 0 else (V, Pv, per[1])
                cand = sorted({float(x + k * P_) for x in lines for k in ((-2, -1, 0, 1, 2) if pc else (0,))})
                x = Q[:, c]
                found = []
                for L in cand:
                    j = np.flatnonzero((x[:-1] - L) * (x[1:] - L) < 0)
                    for k in j.tolist():
                        w = (L - x[k]) / (x[k + 1] - x[k])
                        found.append(float(ts[k] + w * (ts[k + 1] - ts[k])))
            if not found:
                continue
            # not crowding the edge's ends (a short stub of a cell)
            length = float(np.linalg.norm(np.diff(XY, axis=0), axis=1).sum()) or 1.0
            rng = abs(t1 - t0) or 1.0
            keep = [t for t in found if min(abs(t - t0), abs(t1 - t)) / rng * length > 0.25 * g]
            if keep:
                out.append((e, keep, across, (len(ts) - 1) // 4 + 1))
        # crossings of trims across the grid only where the cut grid can take them: cells about
        # square, the trims no denser than the lines (else its cut cells end in fans; the band
        # meshes those faces, without points it doesn't use)
        ax = [r for r in out if r[2]]
        if ax:
            square = len(steps) == 2 and max(steps) <= 2.0 * min(steps)
            own = sum(r[3] for r in ax)
            cross = sum(len(r[1]) for r in ax)
            if not square or own > 2.0 * cross:
                out = [r for r in out if not r[2]]
                # its straight runs along a line still get where the lines cross them (else the cells
                # beside them end in fans), added to the edge's own points like crossings across the
                # grid: as a trim along a line they would replace them, and its curved part lose them
                for e, ts, Q in samples:
                    if any(r[0] is e for r in out):
                        continue
                    t0, t1 = (float(x) for x in e.parameter_range())
                    length = float(np.linalg.norm(np.diff(Q * (sx, sy), axis=0), axis=1).sum()) or 1.0
                    rng = abs(t1 - t0) or 1.0
                    found = [t for t in _run_crossings(ts, Q, U, V, sx, sy, per, (Pu, Pv))
                             if min(abs(t - t0), abs(t1 - t)) / rng * length > 0.25 * g]
                    if found:
                        out.append((e, found, True, 0))
        return [r[:3] for r in out]

    def _curved(self, fi, f, s, g, band_ok=True, cut_ok=True, fill_ok=True):
        (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
        Pu, Pv = (u1 - u0) or 1.0, (v1 - v0) or 1.0
        per, U, V, Lu, Lv = g["per"], g["U"], g["V"], g["Lu"], g["Lv"]
        if not band_ok:                               # meshed again as before: the grid without added lines
            U, V = g.get("U0", U), g.get("V0", V)
        capped = len(U) != len(g.get("U0", U)) or len(V) != len(g.get("V0", V))
        flat, gu, gv, Dv = g["flat"], g["gu"], g["gv"], g["G"]
        sx, sy = Lu / Pu, Lv / Pv
        uc, vc = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        _, su, sv = s.derivatives(uc, vc)
        sign = 1.0 if float(np.cross(su, sv) @ self._outward(f, s, uc, vc)) >= 0 else -1.0
        tol_u, tol_v = 1e-7 * Pu, 1e-7 * Pv
        size = self.diag

        def degenerate(u, v):
            _, a, b = s.derivatives(u, v)
            return np.linalg.norm(a) * Pu < 1e-7 * size, np.linalg.norm(b) * Pv < 1e-7 * size

        def feet(Q):
            k = store.nearest_rows(flat, Q)
            return np.array([store._newton_uv(s, q, gu[kk // Dv], gv[kk % Dv], ((u0, u1), (v0, v1)), per)
                             for q, kk in zip(Q, k.tolist())], float).reshape(-1, 2)

        # -- the boundary in (u, v): each loop, its pieces joined across seams and poles
        loops_uv, loops_id, poles = [], [], []
        for loop in f.boundary_loops():
            occ = []
            for idx, e in self._loop_indices(loop):
                if len(idx) < 2:
                    continue                          # a collapsed edge (a pole): the pole segment covers it
                UV = feet(np.array([self.P[i] for i in idx]))
                for j in (0, len(UV) - 1):            # at a pole one parameter means nothing: take the neighbour's
                    du_, dv_ = degenerate(*UV[j])
                    nb = UV[1] if j == 0 else UV[-2]
                    if du_:
                        UV[j, 0] = nb[0]
                    if dv_:
                        UV[j, 1] = nb[1]
                for c, (p, P_) in enumerate(((per[0], Pu), (per[1], Pv))):
                    if p:
                        for j in range(1, len(UV)):
                            UV[j, c] += round((UV[j - 1, c] - UV[j, c]) / P_) * P_
                occ.append([idx, UV, e])
            if not occ:
                continue
            seen = {}
            ids, uvs = [], []
            ku_r = (-2, -1, 0, 1, 2) if per[0] else (0,)
            kv_r = (-2, -1, 0, 1, 2) if per[1] else (0,)
            for idx, UV, e in occ:
                if uvs:
                    prev = np.array(uvs[-1])
                    best = None
                    for ku in ku_r:
                        for kv in kv_r:
                            S = UV + (ku * Pu, kv * Pv)
                            first = seen.get(e)
                            if first is not None and len(first) == len(S) and \
                                    np.abs(S - first[::-1]).max() < 1e-6 * (Pu + Pv):
                                continue                   # a seam's second use lies a period away
                            d = math.hypot((S[0, 0] - prev[0]) * sx, (S[0, 1] - prev[1]) * sy)
                            if best is None or d < best[0] - 1e-12 * size:
                                best = (d, S)
                    UV = best[1]
                seen.setdefault(e, UV)
                for i, q in zip(idx, UV):
                    if ids and ids[-1] == i:
                        if np.abs(np.array(uvs[-1]) - q).max() > 1e-6 * (Pu + Pv):
                            poles.append((len(loops_id), len(ids) - 1))     # same point, another (u, v): a pole line
                            ids.append(i)
                            uvs.append(tuple(q))
                        continue
                    ids.append(i)
                    uvs.append(tuple(q))
            if len(ids) > 1 and ids[0] == ids[-1]:
                if np.abs(np.array(uvs[0]) - np.array(uvs[-1])).max() > 1e-6 * (Pu + Pv):
                    poles.append((len(loops_id), len(ids) - 1))
                else:
                    ids.pop()
                    uvs.pop()
            loops_id.append(ids)
            loops_uv.append(np.array(uvs, float))
        natural = False
        if not loops_uv:                              # no boundary at all (a closed torus): the whole domain
            loops_uv, loops_id, natural = None, None, True
        else:
            # the outer loop starts in the domain; holes are moved into it
            L0 = loops_uv[0]
            k0 = (math.floor((L0[:, 0].min() - u0 + 1e-6 * Pu) / Pu) if per[0] else 0,
                  math.floor((L0[:, 1].min() - v0 + 1e-6 * Pv) / Pv) if per[1] else 0)
            loops_uv[0] = L0 - (k0[0] * Pu, k0[1] * Pv)
            lo, hi = loops_uv[0].min(axis=0), loops_uv[0].max(axis=0)
            for k in range(1, len(loops_uv)):
                c = loops_uv[k].mean(axis=0)
                sh = [0.0, 0.0]
                for a, (p, P_) in enumerate(((per[0], Pu), (per[1], Pv))):
                    if p:
                        while c[a] + sh[a] < lo[a]:
                            sh[a] += P_
                        while c[a] + sh[a] > hi[a]:
                            sh[a] -= P_
                loops_uv[k] = loops_uv[k] + sh
            B = loops_uv[0]
            on = (np.abs(B[:, 0] - u0) < 1e-6 * Pu) | (np.abs(B[:, 0] - u1) < 1e-6 * Pu) | \
                 (np.abs(B[:, 1] - v0) < 1e-6 * Pv) | (np.abs(B[:, 1] - v1) < 1e-6 * Pv)
            natural = len(loops_uv) == 1 and bool(on.all()) and abs(_area2(B)) > (1 - 1e-4) * Pu * Pv
        if loops_uv is None:
            loops_uv, loops_id = self._domain_loop(s, U, V)
        # pole lines: one vertex, many (u, v) -- split them at the grid lines
        if poles:
            for li in sorted({p[0] for p in poles}, reverse=True):
                ids, uvs = loops_id[li], [tuple(q) for q in loops_uv[li]]
                new_ids, new_uv = [], []
                pole_at = {j for (l_, j) in poles if l_ == li}
                for j in range(len(ids)):
                    new_ids.append(ids[j])
                    new_uv.append(uvs[j])
                    if j in pole_at:
                        a, b = np.array(uvs[j]), np.array(uvs[(j + 1) % len(uvs)])
                        c = 0 if abs(b[0] - a[0]) > abs(b[1] - a[1]) else 1
                        lines = U if c == 0 else V
                        P_ = Pu if c == 0 else Pv
                        lo_, hi_ = sorted((a[c], b[c]))
                        cand = sorted({float(x + k * P_) for x in lines for k in (-2, -1, 0, 1, 2)
                                       if lo_ + 1e-9 * P_ < x + k * P_ < hi_ - 1e-9 * P_})
                        if a[c] > b[c]:
                            cand = cand[::-1]
                        for x in cand:
                            q = a.copy()
                            q[c] = x
                            new_ids.append(ids[j])
                            new_uv.append(tuple(q))
                loops_id[li], loops_uv[li] = new_ids, np.array(new_uv, float)
        tex = (lambda q: ((q[0] - u0) * sx, (q[1] - v0) * sy)) if self.uv_mode != "NORMALIZED" else \
            (lambda q: ((q[0] - u0) / Pu, (q[1] - v0) / Pv))

        def normal_at(q):
            uu = u0 + (q[0] - u0) % Pu if per[0] else min(max(q[0], u0), u1)
            vv = v0 + (q[1] - v0) % Pv if per[1] else min(max(q[1], v0), v1)
            n = np.array(s.normal(float(uu), float(vv)), float)
            if not np.isfinite(n).all() or abs(np.linalg.norm(n) - 1.0) > 1e-3:
                n = np.array(s.normal(float(uu + (uc - uu) * 1e-3), float(vv + (vc - vv) * 1e-3)), float)
            return tuple(sign * _unit(n))       # (at a pole: just inside it)

        if natural and len(loops_uv) == 1 and self._grid_quads(fi, s, U, V, loops_uv[0], loops_id[0], sign,
                                                              tex, normal_at):
            return
        # interior points: the grid's nodes inside, not crowding the boundary
        scale = np.array([sx, sy])
        loops_xy = [L * scale for L in loops_uv]
        lo, hi = loops_uv[0].min(axis=0), loops_uv[0].max(axis=0)
        UU = sorted({float(x + k * Pu) for x in U for k in ((-1, 0, 1, 2) if per[0] else (0,))
                     if lo[0] + 1e-9 * Pu < x + k * Pu < hi[0] - 1e-9 * Pu})
        VV = sorted({float(x + k * Pv) for x in V for k in ((-1, 0, 1, 2) if per[1] else (0,))
                     if lo[1] + 1e-9 * Pv < x + k * Pv < hi[1] - 1e-9 * Pv})
        nodes = np.array([(a, b) for a in UU for b in VV], float).reshape(-1, 2)
        # the grid cut by the trims: where the trims were sampled at its lines' crossings, its lines
        # run on to the trim and the cells it cuts become quads (two corners on the trim) or
        # small polygons -- no row of their own, nothing to grade
        cut = None
        n0, p0 = len(self.P), len(self.polys)        # to take the row back
        if self.trim_quads and band_ok and cut_ok and not natural and UU and VV:
            ix = lambda Q_: np.stack([_to_index(Q_[:, 0], U, Pu, per[0]), _to_index(Q_[:, 1], V, Pv, per[1])],
                                     axis=1)
            to_xy = lambda I_: np.stack([_from_index(I_[:, 0], U, Pu, per[0]),
                                         _from_index(I_[:, 1], V, Pv, per[1])], axis=1) * scale
            cut = _grid_cut(loops_xy, [ix(L) for L in loops_uv], to_xy)
        # else a row of quads along the trims: each boundary loop offset into the face, the band
        # between them quads, the grid's nodes kept clear of the inner rings
        band = None
        if cut is None and self.trim_quads and band_ok:
            steps = [float(np.median(np.diff(L))) * sc for L, sc in ((U, sx), (V, sy)) if len(L) > 1]
            gstep = min(steps) if steps else 0.0
            if gstep > 0:
                oxy, ouv, oid = [], [], []
                for k_, (L, Luv, Lid) in enumerate(zip(loops_xy, loops_uv, loops_id)):
                    if (_area2(L) > 0) == (k_ == 0):              # outer counter-clockwise, holes clockwise
                        oxy.append(L); ouv.append(Luv); oid.append(list(Lid))
                    else:
                        oxy.append(L[::-1]); ouv.append(Luv[::-1]); oid.append(list(Lid)[::-1])
                rings = _band(oxy, gstep)
                if rings is not None:
                    band = (oxy, ouv, oid, rings)
        if band is not None:
            oxy, ouv, oid, rings = band
            new_xy, new_uv, new_id = [], [], []
            for L, Luv, Lid, (I, q) in zip(oxy, ouv, oid, rings):
                n_ = len(Lid)
                Q = I / scale
                used = q | np.roll(q, 1)
                Qid = {}
                for i in np.flatnonzero(used).tolist():
                    uu = u0 + (Q[i, 0] - u0) % Pu if per[0] else min(max(Q[i, 0], u0), u1)
                    vv = v0 + (Q[i, 1] - v0) % Pv if per[1] else min(max(Q[i, 1], v0), v1)
                    Qid[i] = self._add(s.evaluate(float(uu), float(vv)))
                for i in np.flatnonzero(q).tolist():
                    j = (i + 1) % n_
                    vids = [Lid[i], Lid[j], Qid[j], Qid[i]]          # counter-clockwise in (u, v)
                    qs = [Luv[i], Luv[j], Q[j], Q[i]]
                    if sign < 0:
                        vids, qs = vids[::-1], qs[::-1]
                    self.polys.append((vids, [tex(x) for x in qs], [normal_at(x) for x in qs], fi, "band"))
                # what is left to mesh: the inner ring where the row runs, the loop itself elsewhere,
                # a rung between them where a run starts or ends
                xy, uvq, ids_ = [], [], []
                for i in range(n_):
                    before, after = bool(q[i - 1]), bool(q[i])
                    seq = [("I",)] if before and after else [("A",)] if not (before or after) else \
                        [("A",), ("I",)] if after else [("I",), ("A",)]
                    for (w,) in seq:
                        if w == "I":
                            xy.append(I[i]); uvq.append(Q[i]); ids_.append(Qid[i])
                        else:
                            xy.append(L[i]); uvq.append(Luv[i]); ids_.append(Lid[i])
                new_xy.append(np.array(xy, float)); new_uv.append(np.array(uvq, float)); new_id.append(ids_)
            loops_xy, loops_uv, loops_id = new_xy, new_uv, new_id
        if cut is not None:
            nodes = cut[0] / scale
        elif len(nodes) and (not natural or band is not None):
            nodes = nodes[_inside(nodes * scale, loops_xy)]
            if len(nodes):
                du = np.diff(np.array([lo[0]] + UU + [hi[0]])).min() * sx
                dv = np.diff(np.array([lo[1]] + VV + [hi[1]])).min() * sy
                nodes = nodes[_boundary_dist(nodes * scale, loops_xy) > (0.35 if band else 0.3) * min(du, dv)]
        if band is not None:
            # from the row's fine points to the grid's coarse ones in steps: rings of points twice as
            # far apart each, about a spacing further in, the grid's nodes kept clear of them
            steiner, spacing = _grade(loops_xy, gstep)
            if len(steiner):
                if len(nodes):
                    near = _nearest_dist(nodes * scale, steiner)
                    idx_ = _nearest_idx(nodes * scale, steiner)
                    nodes = nodes[near > 0.75 * np.maximum(spacing[idx_], 0.5 * gstep)]
                nodes = np.vstack([nodes.reshape(-1, 2), steiner / scale])
        # constrained Delaunay in (u, v) scaled to metres, holes left out
        bxy = np.vstack(loops_xy)
        bid = [i for L in loops_id for i in L]
        buv = np.vstack(loops_uv)
        nb = len(bxy)
        faces, k = [], 0
        for k_, L in enumerate(loops_xy):
            ring = list(range(k, k + len(L)))
            if k_ == 0 and _area2(L) < 0:
                ring = ring[::-1]
            faces.append(ring)
            k += len(L)
        coords = [tuple(c) for c in bxy] + [tuple(c) for c in nodes * scale]
        try:
            vs, _, fs, orig, _, _ = mgeom.delaunay_2d_cdt(coords, cut[1] if cut is not None else [], faces, 2,
                                                          1e-9 * (Lu + Lv), True)
        except Exception as exc:
            self.problems.append(f"face {fi}: triangulation failed ({exc})")
            return
        vid, vuv = [], []
        for j, ov in enumerate(orig):
            if ov and ov[0] < nb:
                vid.append(bid[ov[0]])
                vuv.append(buv[ov[0]])
            else:
                q = nodes[ov[0] - nb] if ov else np.array([vs[j][0] / sx, vs[j][1] / sy])
                uu = u0 + (q[0] - u0) % Pu if per[0] else min(max(q[0], u0), u1)
                vv = v0 + (q[1] - v0) % Pv if per[1] else min(max(q[1], v0), v1)
                vid.append(self._add(s.evaluate(float(uu), float(vv))))
                vuv.append(np.array(q, float))
        if band is not None or capped or cut is not None:
            # the triangles must cover every segment of what was left to mesh: else (the
            # triangulation merged or split points of the row) take the row back, mesh as before
            # -- and inside, every edge between two triangles (no points doubled along a seam)
            have = {}
            for fc in fs:
                ids_ = [vid[j] for j in fc]
                for a_, b_ in zip(ids_, ids_[1:] + ids_[:1]):
                    k_ = (min(a_, b_), max(a_, b_))
                    have[k_] = have.get(k_, 0) + 1
            rim = set()
            for L in loops_id:
                for a_, b_ in zip(L, L[1:] + L[:1]):
                    if a_ != b_:
                        rim.add((min(a_, b_), max(a_, b_)))
            if any(k_ not in have for k_ in rim) or any(c_ == 1 and k_ not in rim for k_, c_ in have.items()):
                del self.P[n0:]
                del self.polys[p0:]
                return self._curved(fi, f, s, g, band_ok=False, cut_ok=cut_ok, fill_ok=fill_ok)
        normals = {}

        def normal(j):
            if j not in normals:
                normals[j] = normal_at(vuv[j])
            return normals[j]

        kinds = [("curved", fc) for fc in fs]
        if cut is not None:
            kinds = _cell_quads(vs, fs, orig, cut[1], faces)
        for kind, fc in kinds:
            c = np.array([[vs[j][0], vs[j][1]] for j in fc])
            if _area2(c) < 0:
                fc = fc[::-1]
            if sign < 0:
                fc = fc[::-1]
            ids = [vid[j] for j in fc]
            if len(set(ids)) < 3:
                continue
            self.polys.append((ids, [tex(vuv[j]) for j in fc], [normal(j) for j in fc], fi, kind))
        if cut is not None:
            # the cut grid or the row of quads, whichever leaves fewer slivers (the cut wins on
            # narrow strips the row can't fit in and where the trims are as coarse as the grid,
            # the row where a trim runs diagonally through long cells)
            cut_P, cut_polys = self.P[n0:], self.polys[p0:]
            del self.P[n0:]
            del self.polys[p0:]
            self._curved(fi, f, s, g, band_ok, cut_ok=False)
            if self._slivers_of(self.polys[p0:]) > self._slivers_of(cut_polys, cut_P, n0):
                del self.P[n0:]
                del self.polys[p0:]
                self.P += cut_P
                self.polys += cut_polys
        elif fill_ok and self.trim_quads and not natural:
            # cells still far longer than wide (lines added up to a limit only): the rings grade to
            # their short side, the gap on to the next grid line is their long one, and where the
            # rings' points and the lines don't pair up a thin triangle spans it. Meshed again with
            # lines enough for 3:1 cells all across, whichever leaves fewer slivers (then faces)
            U2, V2 = _cap_aspect(U, sx, V, sy, most=24)
            if len(U2) != len(U) or len(V2) != len(V):
                fill_P, fill_polys = self.P[n0:], self.polys[p0:]
                del self.P[n0:]
                del self.polys[p0:]
                # the face's seams (its own on both sides, no other face's) sampled afresh where the
                # new lines cross them, else the cells along them end in fans
                seams_before = set(self.seams)
                kept = {}
                loops = f.boundary_loops()
                used = {}
                for loop in loops:
                    for e, _fwd in loop:
                        used[e] = used.get(e, 0) + 1
                own = [e for e, k in used.items() if k > 1]
                if own:
                    dom = (u0, u1, v0, v1)
                    smp = [x for x in self._trim_samples(loops, per, dom, feet) if x[0] in own]
                    for e, ts_, across in self._trim_requests(smp, U2, V2, sx, sy, per, dom):
                        if across:
                            continue
                        kept[e] = (self._edges.pop(e, None), self._req.get(e))
                        self._req[e] = set(ts_)
                self._curved(fi, f, s, dict(g, U=U2, V=V2), band_ok, cut_ok=False, fill_ok=False)
                if self._slivers_of(fill_polys, fill_P, n0) <= self._slivers_of(self.polys[p0:]):
                    del self.P[n0:]
                    del self.polys[p0:]
                    self.P += fill_P
                    self.polys += fill_polys
                    for e, (r_, q_) in kept.items():      # the seams as they were
                        if r_ is not None:
                            self._edges[e] = r_
                        else:
                            self._edges.pop(e, None)
                        if q_ is None:
                            self._req.pop(e, None)
                        else:
                            self._req[e] = q_
                    self.seams = seams_before

    def _slivers_of(self, polys, extra=None, n0=0):
        """(polygons with a corner under 10 degrees, polygons) of a face's
        polygons once its triangles are joined into quads as build_bmesh
        does -- extra the points they use from index n0 on, if not yet in P."""
        pt = lambda i: self.P[i] if i < n0 or not extra else extra[i - n0]
        bm = bmesh.new()
        vmap = {}
        tris = []
        try:
            for ids, _uv, _n, _fi, kind in polys:
                keep = [ids[j] for j in range(len(ids)) if ids[j] != ids[j - 1]]
                if len(keep) < 3:
                    continue
                vs = []
                for i in keep:
                    if i not in vmap:
                        vmap[i] = bm.verts.new(tuple(float(x) for x in pt(i)))
                    vs.append(vmap[i])
                try:
                    f = bm.faces.new(vs)
                except ValueError:
                    continue
                if kind == "curved" and len(vs) == 3:
                    tris.append(f)
            bm.normal_update()
            if len(tris) > 1:
                bmesh.ops.join_triangles(bm, faces=tris, cmp_seam=False, cmp_sharp=False, cmp_uvs=False,
                                         cmp_vcols=False, cmp_materials=False,
                                         angle_face_threshold=math.radians(max(2.0 * math.degrees(self.ang), 20.0)),
                                         angle_shape_threshold=math.radians(60.0))
            lim = math.radians(10.0)
            bad = sum(1 for f in bm.faces if len(f.verts) <= 4 and min(l.calc_angle() for l in f.loops) < lim)
            return (bad, len(bm.faces))
        finally:
            bm.free()

    def _grid_quads(self, fi, s, U, V, B, Bid, sign, tex, normal_at):
        """An untrimmed face whose boundary points are exactly its grid's
        (its edges were sampled at its lines): quads straight from the grid,
        no triangulation. A pole row collapses into a fan of triangles, a seam
        closes on its own (both sides are the same edge points). False when
        the boundary doesn't match the grid (a neighbour added points)."""
        (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
        Pu, Pv = (u1 - u0) or 1.0, (v1 - v0) or 1.0
        nU, nV = len(U), len(V)
        if nU < 2 or nV < 2 or len(B) != 2 * (nU - 1) + 2 * (nV - 1):
            return False
        Bn = (np.asarray(B, float) - (u0, v0)) / (Pu, Pv)
        ids = np.full((nU, nV), -1, np.int64)
        for a in range(nU):
            for b in range(nV):
                if a in (0, nU - 1) or b in (0, nV - 1):
                    q = np.array([(U[a] - u0) / Pu, (V[b] - v0) / Pv])
                    d = np.abs(Bn - q).max(axis=1)
                    k = int(np.argmin(d))
                    if d[k] > 1e-6:
                        return False
                    ids[a, b] = Bid[k]
        for a in range(1, nU - 1):
            for b in range(1, nV - 1):
                ids[a, b] = self._add(s.evaluate(float(U[a]), float(V[b])))
        for a in range(nU - 1):
            for b in range(nV - 1):
                cell = [(a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1)]
                if sign < 0:
                    cell = cell[::-1]
                vids = [int(ids[x, y]) for x, y in cell]
                if len(set(vids)) < 3:
                    continue
                qs = [(float(U[x]), float(V[y])) for x, y in cell]
                self.polys.append((vids, [tex(q) for q in qs], [normal_at(q) for q in qs], fi, "grid"))
        return True

    def _domain_loop(self, s, U, V):
        """A face without edges (a torus): its domain's border, the same point
        on both sides of a seam shared by position."""
        (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
        border = [(u, v0) for u in U[:-1]] + [(u1, v) for v in V[:-1]] + \
                 [(u, v1) for u in U[::-1][:-1]] + [(u0, v) for v in V[::-1][:-1]]
        ids, key = [], {}
        for q in border:
            p = np.array(s.evaluate(*q), float)
            kk = tuple(np.round(p / (1e-9 * self.diag)).astype(np.int64))
            if kk not in key:
                key[kk] = self._add(p)
            ids.append(key[kk])
        return [np.array(border, float)], [ids]


def _snap_lines(L, xs):
    """Grid lines L with a line through each x (a vertex splitting a side):
    the nearest line moves onto it when it is less than half a step away,
    else a line is added."""
    L = np.array(L, float)
    if len(L) < 2:
        return L
    lo, hi = L[0], L[-1]
    span = abs(hi - lo) or 1.0
    for x in xs:
        x = float(x)
        if not (lo + 1e-7 * span < x < hi - 1e-7 * span):
            continue
        k = int(np.argmin(np.abs(L - x)))
        if abs(L[k] - x) <= 1e-9 * span:
            continue
        step = float(np.diff(L)[min(max(k - (1 if L[k] > x else 0), 0), len(L) - 2)])
        if 0 < k < len(L) - 1 and abs(L[k] - x) < 0.5 * step:
            L[k] = x
        else:
            L = np.sort(np.append(L, x))
    return np.sort(L)


def _cap_aspect(U, sx, V, sy, ratio=3.0, pts=None, most=6):
    """Grid lines U, V (scales sx, sy to metres) with lines added where a step
    is more than ratio times the finer direction's typical step -- with pts
    ((u, v) on the trims), only in the steps some of them lie in."""
    U, V = np.asarray(U, float), np.asarray(V, float)
    steps = [np.diff(L) * s for L, s in ((U, sx), (V, sy)) if len(L) > 1]
    if len(steps) < 2:
        return U, V
    g = min(float(np.median(d)) for d in steps)
    if g <= 0:
        return U, V
    out = []
    for c, (L, s) in enumerate(((U, sx), (V, sy))):
        new = [L[0]]
        for a, b in zip(L[:-1], L[1:]):
            n = min(most, max(1, int(math.ceil((b - a) * s / (ratio * g) - 1e-9))))
            if n > 1 and pts is not None:
                x = pts[:, c]
                eps = 1e-6 * (b - a)
                if not ((x > a + eps) & (x < b - eps)).any():
                    n = 1
            new += [a + (b - a) * k / n for k in range(1, n + 1)]
        out.append(np.array(new, float))
    return out[0], out[1]


def _join_requests(sets, ts, most):
    """Crossings asked for by the faces on both sides of a trim (parameter
    lists) as one sorted array: both where that stays within most points,
    else the smaller; of points closer than a fifth of the edge's own
    spacing the first kept."""
    sets = sorted((list(x) for x in sets if len(x)), key=len)
    if not sets:
        return np.zeros(0)
    x = np.sort(np.concatenate([np.asarray(a, float) for a in sets]))
    if len(x) > most:
        x = np.sort(np.asarray(sets[0], float))
        if len(x) > most:
            return np.zeros(0)
    d = np.diff(ts)
    tol = 0.2 * float(np.median(np.abs(d))) if len(d) else 0.0
    out = [x[0]]
    for t in x[1:]:
        if t - out[-1] > tol:
            out.append(t)
    return np.array(out)


def _run_crossings(ts, Q, U, V, sx, sy, per, P, tilt=0.1, most=0.8):
    """Edge parameters where grid lines cross the straight runs of a trim
    (samples ts, Q in (u, v)) that lie along a line of the other family:
    runs of segments within tilt of it, at least a cell long either way
    (not a round's flat stretch) and no more than most of the edge (an edge
    all along a line is a curve to the face across, whose band its points
    would break)."""
    XY = Q * (sx, sy)
    d = np.diff(XY, axis=0)
    total = float(np.linalg.norm(d, axis=1).sum()) or 1.0
    cell = max(float(np.median(np.diff(L))) * sc if len(L) > 1 else 0.0 for L, sc in ((U, sx), (V, sy)))
    out = []
    for c in (0, 1):                                  # runs along u (crossed by U lines), along v
        o = 1 - c
        ok = np.abs(d[:, o]) <= tilt * np.abs(d[:, c])
        lines, P_, pc = (U, P[0], per[0]) if c == 0 else (V, P[1], per[1])
        cand = np.array(sorted({float(x + k * P_) for x in lines for k in ((-2, -1, 0, 1, 2) if pc else (0,))}))
        k = 0
        while k < len(ok):
            if not ok[k]:
                k += 1
                continue
            j = k
            while j < len(ok) and ok[j]:
                j += 1
            run = float(np.abs(d[k:j, c]).sum())
            if cell > 0 and cell <= run <= most * total:
                x = Q[k:j + 1, c]
                for L in cand:
                    m = np.flatnonzero(((x[:-1] - L) * (x[1:] - L) <= 0) & (x[:-1] != x[1:]))   # a line through a sample: both its segments
                    for i in m.tolist():
                        w = (L - x[i]) / (x[i + 1] - x[i])
                        out.append(float(ts[k + i] + w * (ts[k + i + 1] - ts[k + i])))
            k = j
    out = sorted(out)
    return [t for i, t in enumerate(out) if i == 0 or t > out[i - 1]]


def _to_index(x, L, P_, periodic):
    """Parameters x as positions in grid lines L (line k at k, a cell
    between neighbours one unit): lines repeat a period on on a closed
    direction; past the ends of an open one the end cells go on."""
    L = np.asarray(L, float)
    x = np.asarray(x, float)
    n = len(L) - 1
    if n < 1:
        return np.zeros_like(x)
    k = np.floor((x - L[0]) / P_) if periodic else np.zeros_like(x)
    y = x - k * P_
    i = np.interp(y, L, np.arange(n + 1))
    lo, hi = L[1] - L[0], L[-1] - L[-2]
    i = np.where(y < L[0], (y - L[0]) / (lo or 1.0), i)
    i = np.where(y > L[-1], n + (y - L[-1]) / (hi or 1.0), i)
    return i + k * n


def _from_index(i, L, P_, periodic):
    """The inverse of _to_index."""
    L = np.asarray(L, float)
    i = np.asarray(i, float)
    n = len(L) - 1
    if n < 1:
        return np.full_like(i, L[0] if len(L) else 0.0)
    k = np.floor(i / n) if periodic else np.zeros_like(i)
    j = i - k * n
    x = np.interp(j, np.arange(n + 1), L)
    x = np.where(j < 0, L[0] + j * (L[1] - L[0]), x)
    x = np.where(j > n, L[-1] + (j - n) * (L[-1] - L[-2]), x)
    return x + k * P_


def _seg_feet(P, A, B, batch=256):
    """Per point of P the nearest point on segments A-B: segment index, its
    fraction along it, the distance."""
    P = np.asarray(P, float).reshape(-1, 2)
    d = B - A
    ln2 = np.maximum((d * d).sum(axis=1), 1e-300)
    K = np.zeros(len(P), np.int64)
    W = np.zeros(len(P))
    D = np.zeros(len(P))
    for s0 in range(0, len(P), batch):
        Q = P[s0:s0 + batch]
        w = np.clip(((Q[:, None] - A[None]) * d[None]).sum(axis=2) / ln2[None], 0.0, 1.0)
        dist = np.linalg.norm(Q[:, None] - (A[None] + w[:, :, None] * d[None]), axis=2)
        k = dist.argmin(axis=1)
        r = np.arange(len(Q))
        K[s0:s0 + batch], W[s0:s0 + batch], D[s0:s0 + batch] = k, w[r, k], dist[r, k]
    return K, W, D


def _index_requests(Ix, ts, snap=0.42):
    """Edge parameters for a trim across the grid, its points Ix in grid-index
    space at parameters ts: where it crosses the lines -- but a node closer
    than snap to it gets its foot instead of the crossings within half a
    cell of it."""
    Ix = np.asarray(Ix, float)
    ts = np.asarray(ts, float)
    cross = []                                     # (t, point)
    for c in (0, 1):
        x = Ix[:, c]
        a_, b_ = np.minimum(x[:-1], x[1:]), np.maximum(x[:-1], x[1:])
        for k in np.flatnonzero(np.ceil(a_) <= np.floor(b_)).tolist():
            for L in range(int(math.ceil(a_[k])), int(math.floor(b_[k])) + 1):
                if x[k + 1] == x[k]:
                    continue
                w = (L - x[k]) / (x[k + 1] - x[k])
                if not (0.0 <= w < 1.0):
                    continue
                cross.append((float(ts[k] + w * (ts[k + 1] - ts[k])), Ix[k] + w * (Ix[k + 1] - Ix[k])))
    # the nodes near the trim
    cand = np.unique(np.round(Ix), axis=0)
    cand = np.unique(np.vstack([cand + (du, dv) for du in (-1, 0, 1) for dv in (-1, 0, 1)]), axis=0)
    k, w, dist = _seg_feet(cand, Ix[:-1], Ix[1:])
    near = dist < snap
    feet = []                                      # (t, point)
    for m in np.flatnonzero(near).tolist():
        t = float(ts[k[m]] + w[m] * (ts[k[m] + 1] - ts[k[m]]))
        f = Ix[k[m]] + w[m] * (Ix[k[m] + 1] - Ix[k[m]])
        if any(np.linalg.norm(f - g) < snap for _, g, _ in feet):
            continue
        feet.append((t, f, cand[m]))
    out = [t for t, _, _ in feet]
    for t, q in cross:
        if any(np.abs(q - n).max() < 0.5 and np.linalg.norm(q - f) < 0.5 for _, f, n in feet):
            continue                               # taken by a node's foot
        out.append(t)
    return out


def _grid_cut(loops_xy, loops_ix, to_xy, need=0.8, snap=0.45, extra=1.0):
    """The face's grid cut by its boundary loops (loops_xy in metres, loops_ix
    the same points in grid-index space, where lines are the integers):
    the nodes kept (inside, snap of a cell clear of the boundary; one with
    a boundary point closer than that, inside or out, snapped onto it) and
    the lines' pieces between nodes and the boundary points on them as
    constraint edges -- index pairs, the boundary's points first (in loop
    order), then the nodes kept, in metres. None when too few of the
    lines' crossings with a loop have a point on them (the trim wasn't
    sampled there) or a loop has more than extra points off the lines per
    point on them (its cut cells would end in fans)."""
    B = np.vstack(loops_xy)
    Bi = np.vstack(loops_ix)
    nb = len(B)
    if nb < 3:
        return None
    R = np.round(Bi)
    onl = np.abs(Bi - R) < 0.03                    # on a line of each family
    hits = 0
    off = 0
    for L in loops_ix:                             # each loop on its own (a hole the other face sampled)
        n = len(L)
        a = np.arange(off, off + n)
        b = np.roll(a, -1)
        h_ = m_ = 0
        for c in (0, 1):
            h_ += int(onl[a, c].sum())
            # a line crossing a segment with no point on it -- but one taken by a node's foot,
            # a segment's end, lies within half a cell of the crossing
            lo_, hi_ = np.minimum(Bi[a, c], Bi[b, c]), np.maximum(Bi[a, c], Bi[b, c])
            for k in np.flatnonzero(np.floor(hi_ - 1e-9) >= np.ceil(lo_ + 1e-9)).tolist():
                pa, pb = Bi[a[k]], Bi[b[k]]
                for X in range(int(math.ceil(lo_[k] + 1e-9)), int(math.floor(hi_[k] - 1e-9)) + 1):
                    if (onl[a[k], c] and R[a[k], c] == X) or (onl[b[k], c] and R[b[k], c] == X):
                        continue
                    q = pa + (X - pa[c]) / (pb[c] - pa[c]) * (pb - pa)
                    if min(np.linalg.norm(q - pa), np.linalg.norm(q - pb)) >= 0.5:
                        m_ += 1
        if h_ < need * (h_ + m_):
            return None
        # points of the loop off every line and no node's foot: the cut cells' extra corners,
        # fans of triangles where there are many
        R_ = np.round(L)
        off_ = ~(np.abs(L - R_) < 0.03).any(axis=1) & (np.linalg.norm(L - R_, axis=1) >= snap)
        if off_.sum() > extra * max(n - off_.sum(), 1):
            return None
        hits += h_
        off += n
    if hits == 0:
        return None
    lo = np.ceil(Bi.min(axis=0) - 1e-9).astype(int)
    hi = np.floor(Bi.max(axis=0) + 1e-9).astype(int)
    if (hi - lo < 1).any():
        return None
    I, J = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
    N = np.stack([I.ravel(), J.ravel()], axis=1).astype(float)
    loops_i = [np.asarray(L, float) for L in loops_ix]
    ins = _inside(N, loops_i)
    dist = _boundary_dist(N, loops_i)
    kb = _nearest_idx(N, Bi)
    db = np.linalg.norm(Bi[kb] - N, axis=1)
    ids = {}
    pts, pix = [], []
    for m in range(len(N)):
        key = (int(N[m, 0]), int(N[m, 1]))
        if db[m] < snap:
            ids[key] = int(kb[m])                  # snapped onto the boundary
        elif ins[m] and dist[m] >= snap:
            ids[key] = nb + len(pts)
            pts.append(N[m])
    nodes = to_xy(np.array(pts, float).reshape(-1, 2)) if pts else np.zeros((0, 2))
    P = np.vstack([B, nodes])
    Pi = np.vstack([Bi, np.array(pts, float).reshape(-1, 2)])
    nbr = set()                                    # the outline's own segments
    off = 0
    for L in loops_xy:
        n = len(L)
        for a in range(n):
            x, y = off + a, off + (a + 1) % n
            nbr.add((min(x, y), max(x, y)))
        off += n
    edges = set()
    for c in (0, 1):
        lines = {}
        for key, k in ids.items():
            lines.setdefault(key[c], set()).add(k)
        for k in np.flatnonzero(onl[:, c]).tolist():
            lines.setdefault(int(R[k, c]), set()).add(k)
        for seq in lines.values():
            seq = sorted(seq, key=lambda k: Pi[k, 1 - c])
            for a, b in zip(seq[:-1], seq[1:]):
                key = (min(a, b), max(a, b))
                if key in nbr or np.allclose(P[a], P[b]):
                    continue
                edges.add(key)
    edges = sorted(edges)
    if edges:
        mid = np.array([0.5 * (P[a] + P[b]) for a, b in edges])
        edges = [e for e, ok in zip(edges, _inside(mid, loops_xy)) if ok]
    if edges:
        segs = sorted(nbr) + edges
        bad = {i for pair in _crossings(P, segs) for i in pair if i >= len(nbr)}
        edges = [e for k, e in enumerate(edges) if k + len(nbr) not in bad]
    return nodes, [list(e) for e in edges]


def _cell_quads(vs, fs, orig, edges, faces):
    """The triangles of a constrained triangulation, those meeting across an
    edge that isn't a constraint (a grid line, the outline) gathered into
    their cell: a cell of two triangles making a convex quad comes out as
    that quad ("band", left as it is), the rest as triangles ("curved")."""
    src = [ov[0] if ov else -1 - j for j, ov in enumerate(orig)]
    fixed = {(min(a, b), max(a, b)) for a, b in edges}
    for ring in faces:
        for a, b in zip(ring, ring[1:] + ring[:1]):
            fixed.add((min(a, b), max(a, b)))
    owner = {}
    parent = list(range(len(fs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for t, fc in enumerate(fs):
        for a, b in zip(fc, fc[1:] + fc[:1]):
            k = (min(a, b), max(a, b))
            sa, sb = src[a], src[b]
            if sa < 0 or sb < 0 or (min(sa, sb), max(sa, sb)) in fixed:
                continue
            if k in owner:
                parent[find(t)] = find(owner[k])
            else:
                owner[k] = t
    cells = {}
    for t in range(len(fs)):
        cells.setdefault(find(t), []).append(t)
    out = []
    for ts in cells.values():
        if len(ts) == 2:
            a_, b_ = (list(fs[t]) for t in ts)
            shared = [v for v in a_ if v in b_]
            if len(shared) == 2:
                x = [v for v in a_ if v not in shared][0]
                y = [v for v in b_ if v not in shared][0]
                k = a_.index(x)
                tri = a_[k:] + a_[:k]                   # x, s1, s2 (the first triangle's order)
                quad = [tri[0], tri[1], y, tri[2]]
                c = np.array([[vs[j][0], vs[j][1]] for j in quad])
                d = np.roll(c, -1, axis=0) - c
                cr = d[:, 0] * np.roll(d, -1, axis=0)[:, 1] - d[:, 1] * np.roll(d, -1, axis=0)[:, 0]
                if (cr > 0).all() or (cr < 0).all():
                    out.append(("band", quad))
                    continue
        out += [("curved", list(fs[t])) for t in ts]
    return out


def _offset_dirs(A):
    """Per point of closed polyline A the step that moves it a unit distance
    to the left of both its segments (mitred, at most 2)."""
    A = np.asarray(A, float)
    dn = np.roll(A, -1, axis=0) - A
    dp = A - np.roll(A, 1, axis=0)
    ln = np.linalg.norm(dn, axis=1)[:, None]
    lp = np.linalg.norm(dp, axis=1)[:, None]
    tn = np.where(ln > 0, dn / np.maximum(ln, 1e-300), 0.0)
    tp = np.where(lp > 0, dp / np.maximum(lp, 1e-300), 0.0)
    tn = np.where(ln > 0, tn, tp)
    tp = np.where(lp > 0, tp, tn)
    left = lambda t: np.stack([-t[:, 1], t[:, 0]], axis=1)
    nn, npv = left(tn), left(tp)
    b = nn + npv
    bl = np.linalg.norm(b, axis=1)[:, None]
    m = np.where(bl > 1e-9, b / np.maximum(bl, 1e-300), nn)
    c = np.maximum((m * nn).sum(axis=1), 0.5)
    return m / c[:, None]


def _nearest_dist(Q, P, batch=1024):
    """Distance from each 2D point Q to the nearest of points P."""
    Q, P = np.asarray(Q, float).reshape(-1, 2), np.asarray(P, float).reshape(-1, 2)
    out = np.full(len(Q), np.inf)
    for s0 in range(0, len(Q), batch):
        d = np.linalg.norm(Q[s0:s0 + batch][:, None] - P[None], axis=2)
        out[s0:s0 + batch] = d.min(axis=1)
    return out


def _nearest_idx(Q, P, batch=1024):
    Q, P = np.asarray(Q, float).reshape(-1, 2), np.asarray(P, float).reshape(-1, 2)
    out = np.zeros(len(Q), np.int64)
    for s0 in range(0, len(Q), batch):
        d = np.linalg.norm(Q[s0:s0 + batch][:, None] - P[None], axis=2)
        out[s0:s0 + batch] = d.argmin(axis=1)
    return out


def _grade(loops_xy, g, levels=4):
    """Points between a fine boundary (the row of quads' inner side) and a
    grid of step g: per loop, rings with every other point of the one
    before, offset into the face by about the new spacing, until the
    spacing reaches the grid's. The points and their spacings."""
    pts, sp = [], []
    for L in loops_xy:
        level = np.asarray(L, float)
        for _ in range(levels):
            n = len(level)
            if n < 8:
                break
            seg = np.linalg.norm(np.roll(level, -1, axis=0) - level, axis=1)
            fine = 0.5 * (seg + np.roll(seg, 1)) < 0.6 * g        # where the loop is finer than the grid
            if not fine.any():
                break
            take = np.arange(0, n - (n % 2), 2)
            sub, fine = level[take], fine[take]
            s2 = np.linalg.norm(np.roll(sub, -1, axis=0) - sub, axis=1)
            loc = np.minimum(0.5 * (s2 + np.roll(s2, 1)), g)
            for _ in range(2):
                loc = 0.25 * np.roll(loc, 1) + 0.5 * loc + 0.25 * np.roll(loc, -1)
            nxt = sub + _offset_dirs(sub) * (0.85 * loc)[:, None]
            pts.append(nxt[fine])
            sp.append(loc[fine])
            level = nxt
    if not pts:
        return np.zeros((0, 2)), np.zeros(0)
    P, S = np.vstack(pts), np.concatenate(sp)
    # inside the face, clear of its outline, not crowding each other (rings from two sides of a
    # narrow spot, a ring folding at a concave corner)
    ok = _inside(P, loops_xy)
    ok[ok] &= _boundary_dist(P[ok], loops_xy) > 0.6 * S[ok]
    keep = []
    for i in np.flatnonzero(ok).tolist():
        if keep:
            d = np.linalg.norm(P[keep] - P[i], axis=1)
            if (d < 0.55 * np.maximum(S[keep], S[i])).any():
                continue
        keep.append(i)
    return P[keep], S[keep]


def _crossings(P, S):
    """Index pairs (i, j) of segments S (index pairs into points P) that
    cross, segments sharing an end excepted."""
    P = np.asarray(P, float)
    S = np.asarray(S, np.int64).reshape(-1, 2)
    out = []
    if len(S) < 2:
        return out
    A, B = P[S[:, 0]], P[S[:, 1]]
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    size = float(np.ptp(P, axis=0).max()) or 1.0
    eps = 1e-12 * size * size

    def orient(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])

    n = len(S)
    for s0 in range(0, n, 256):
        i = np.arange(s0, min(n, s0 + 256))
        box = ((lo[i][:, None] <= hi[None]) & (lo[None] <= hi[i][:, None])).all(axis=2)
        box &= np.arange(n)[None] > i[:, None]
        shared = (S[i][:, None, :, None] == S[None, :, None, :]).any(axis=(2, 3))
        ii, jj = np.nonzero(box & ~shared)
        if not len(ii):
            continue
        ii = i[ii]
        a, b, c, d = A[ii], B[ii], A[jj], B[jj]
        hit = (orient(a, b, c) * orient(a, b, d) < -eps) & (orient(c, d, a) * orient(c, d, b) < -eps)
        out += list(zip(ii[hit].tolist(), jj[hit].tolist()))
    return out


def _band(loops_xy, g):
    """A row of quads along the boundary loops (the face to the left of each):
    per loop its inner ring I and which quads (A_i, A_i+1, I_i+1, I_i) are
    kept -- not where the row doesn't fit (a thin spot, a sharp spike, a
    seam the outline runs along twice, rows crossing). None when no quad fits.
    g is the grid's typical step."""
    rings = []
    tri = lambda a, b, c: (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tiny = 1e-6 * g * g
    for L in loops_xy:
        A = np.asarray(L, float)
        n = len(A)
        if n < 3:
            rings.append((A, np.zeros(n, bool)))
            continue
        seg = np.linalg.norm(np.roll(A, -1, axis=0) - A, axis=1)
        h = np.clip(0.5 * (seg + np.roll(seg, 1)), 0.15 * g, 0.5 * g)
        for _ in range(3):
            h = 0.25 * np.roll(h, 1) + 0.5 * h + 0.25 * np.roll(h, -1)
        D = _offset_dirs(A)
        # room for the row and as much again past it (else rows from both sides of a thin spot
        # meet, or come so close the rest can't be meshed): halve the row where there isn't
        for k in range(4):
            P2 = A + D * (2.0 * h)[:, None]
            tight = ~_inside(P2, loops_xy) | (_boundary_dist(P2, loops_xy) < 1.6 * h)
            if not tight.any() or k == 3:
                break
            h = np.where(tight, 0.5 * h, h)
        I = A + D * h[:, None]
        A1, I1 = np.roll(A, -1, axis=0), np.roll(I, -1, axis=0)
        q = (tri(A, A1, I1) > tiny) & (tri(A1, I1, I) > tiny) & (tri(I1, I, A) > tiny) & (tri(I, A, A1) > tiny)
        ok = _inside(I, loops_xy) & (_boundary_dist(I, loops_xy) >= 0.45 * h) & ~tight
        # only where the boundary cuts across the grid: along a grid line (an untrimmed side, a
        # trim along an isoparm) the grid meets it in quads already
        d = A1 - A
        ln = np.linalg.norm(d, axis=1)
        across = np.minimum(np.abs(d[:, 0]), np.abs(d[:, 1])) > 0.09 * ln       # more than ~5 degrees off
        across = _close_runs(across, 3)
        rings.append((I, q & ok & np.roll(ok, -1) & across))
    for _ in range(6):                          # drop quads whose rows or rungs cross anything
        pts, segs, owner, off = [], [], [], 0
        for L, (I, q) in zip(loops_xy, rings):
            n = len(I)
            a = off + np.arange(n)
            b = off + n + np.arange(n)
            pts += [np.asarray(L, float), I]
            k = np.arange(n)
            used = q | np.roll(q, 1)
            segs += [np.stack([a, np.roll(a, -1)], 1)]
            owner += [(-1, -1)] * n
            segs += [np.stack([b[q], np.roll(b, -1)[q]], 1)]
            owner += [(id(q), int(i)) for i in k[q]]
            segs += [np.stack([a[used], b[used]], 1)]
            owner += [(id(q), -1 - int(i)) for i in k[used]]
            off += 2 * n
        hits = _crossings(np.vstack(pts), np.vstack(segs))
        if not hits:
            break
        byid = {id(q): q for _, q in rings}
        for x in {i for pair in hits for i in pair}:
            key, i = owner[x]
            if key == -1:
                continue
            q = byid[key]
            if i >= 0:
                q[i] = False
            else:                               # a rung: both quads at its point
                i = -1 - i
                q[i] = False
                q[i - 1] = False
    rings = [(I, _close_runs(q, 0, shortest=3)) for I, q in rings]
    if not any(q.any() for _, q in rings):
        return None
    return rings


def _close_runs(m, gap, shortest=1):
    """Cyclic mask m with gaps of at most gap False between True runs filled,
    then True runs shorter than shortest dropped."""
    m = np.asarray(m, bool).copy()
    n = len(m)
    if n == 0 or m.all() or not m.any():
        return m if shortest <= 1 or m.all() else np.zeros(n, bool) if m.sum() < shortest else m
    start = int(np.flatnonzero(m & ~np.roll(m, 1))[0])
    r = np.roll(m, -start)                       # starts with a True run
    out = r.copy()
    runs, k = [], 0
    while k < n:
        v = r[k]
        j = k
        while j < n and r[j] == v:
            j += 1
        runs.append((bool(v), k, j))
        k = j
    if gap > 0:
        for v, a, b in runs:
            if not v and b - a <= gap and b < n:      # a gap with True on both sides (wraps to the first run)
                out[a:b] = True
    if shortest > 1:
        k = 0
        while k < n:
            if out[k]:
                j = k
                while j < n and out[j]:
                    j += 1
                if j - k < shortest and not (k == 0 and out[-1]) and not (j == n and out[0]):
                    out[k:j] = False
                k = j
            else:
                k += 1
    return np.roll(out, start)


def _merge(x, tol):
    x = np.sort(np.asarray(x, float))
    out = [x[0]]
    for a in x[1:]:
        if a - out[-1] > tol:
            out.append(a)
    return np.array(out)


# -- the mesh ------------------------------------------------------------------

def _ekey(e):
    a, b = e.verts
    return (a.index, b.index) if a.index < b.index else (b.index, a.index)


def _hole_dissolve_edges(fs):
    """The edges to dissolve in one flat face's triangles (fs) so it becomes as
    few n-gons as Blender allows, in a fixed order. A face can't have a hole,
    so a face with holes needs two pieces at least: two discs that meet along
    a cut running from the outer loop through every hole and back out.

    Blender's dissolve joins greedily, and with the triangles all in one plane
    the joins it picks hang on the order of the edges: the cuts it ends with
    could land side by side round a hole and leave a sliver quad, or more
    pieces than needed. (In a set the edges were in memory-address order,
    which Windows changes from run to run.) So the cut is chosen here: the
    holes in a row along their spread, one triangle edge from each loop to the
    next (outer -> holes -> outer), leaving each hole about opposite where it
    came in. When those edges don't part the face into two discs, every inner
    edge goes, in vertex order."""
    fset = set(fs)
    edges = {}
    for f in fs:
        for e in f.edges:
            edges.setdefault(_ekey(e), e)
    inner = [edges[k] for k in sorted(edges)
             if len(edges[k].link_faces) == 2 and all(f in fset for f in edges[k].link_faces)]
    border = [edges[k] for k in sorted(edges) if sum(f in fset for f in edges[k].link_faces) == 1]
    parent = {}                     # the boundary loops: vertices joined by border edges

    def find(v):
        while parent.setdefault(v, v) != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    for e in border:
        a, b = (find(v.index) for v in e.verts)
        if a != b:
            parent[max(a, b)] = min(a, b)
    loops, co = {}, {}
    for e in border:
        for v in e.verts:
            loops.setdefault(find(v.index), set()).add(v.index)
            co[v.index] = np.array(v.co, float)
    if len(loops) < 2:
        return inner
    loop_of = {v: r for r, vs in loops.items() for v in vs}
    cen = {r: np.mean([co[v] for v in sorted(vs)], axis=0) for r, vs in loops.items()}
    ext = {r: float(np.ptp(np.array([co[v] for v in vs]), axis=0).max()) for r, vs in loops.items()}
    outer = max(sorted(loops), key=lambda r: ext[r])
    holes = [r for r in sorted(loops) if r != outer]
    if len(holes) > 1:              # in a row along the holes' spread
        C = np.array([cen[h] for h in holes])
        ax = np.linalg.svd(C - C.mean(axis=0))[2][0]
        ax = ax if ax[int(np.argmax(np.abs(ax)))] > 0 else -ax
        holes.sort(key=lambda h: float(cen[h] @ ax))
    bridges = {}                    # (loop, loop) -> [(length, key, vertex on the 1st, on the 2nd, edge)]
    for e in inner:
        a, b = (v.index for v in e.verts)
        la, lb = loop_of.get(a), loop_of.get(b)
        if la is None or lb is None or la == lb:
            continue
        L = float(np.linalg.norm(co[a] - co[b]))
        bridges.setdefault((la, lb), []).append((L, _ekey(e), a, b, e))
        bridges.setdefault((lb, la), []).append((L, _ekey(e), b, a, e))
    chain = [outer] + holes + [outer]
    used, keep = set(), {}
    p_in = None                     # where the cut came into the current loop
    for i in range(len(chain) - 1):
        x, y = chain[i], chain[i + 1]
        cand = [t for t in bridges.get((x, y), ()) if t[2] not in used and t[3] not in used]
        if not cand:
            return inner
        # towards the next hole (away from it on the way in), about opposite where the cut came in
        to = cen[chain[i + 2]] if i + 2 < len(chain) - 1 else None

        def score(t):
            s = 0.0
            if p_in is not None:              # leaving hole x
                s += float(_unit(co[p_in] - cen[x]) @ _unit(co[t[2]] - cen[x]))
            if to is not None and y != outer:  # entering hole y: on the side away from the next one
                s -= float(_unit(co[t[3]] - cen[y]) @ _unit(cen[y] - to))
            return (round(s, 3), t[0], t[1])
        best = min(cand, key=score)
        keep[best[1]] = best[4]
        used.update((best[2], best[3]))
        p_in = best[3]
    # the pieces the kept edges cut: two, each a disc (one boundary, no vertex on it twice)
    cut = [e for e in inner if _ekey(e) not in keep]
    cutset = set(cut)
    seen, pieces = set(), 0
    for f0 in fs:
        if f0 in seen:
            continue
        pieces += 1
        comp, stack = [], [f0]
        seen.add(f0)
        while stack:
            f = stack.pop()
            comp.append(f)
            for e in f.edges:
                if e in cutset:
                    for g in e.link_faces:
                        if g not in seen:
                            seen.add(g)
                            stack.append(g)
        cset = set(comp)
        ce = {_ekey(e): e for f in comp for e in f.edges}
        cv = {v.index for f in comp for v in f.verts}
        deg = {}
        for e in ce.values():
            if sum(g in cset for g in e.link_faces) == 1:
                for v in e.verts:
                    deg[v.index] = deg.get(v.index, 0) + 1
        if len(cv) - len(ce) + len(comp) != 1 or any(d != 2 for d in deg.values()):
            return inner
    return cut if pieces == 2 else inner


def build_bmesh(m, light=True, uvs=True):
    """bmesh of a Mesher's polygons: corner UVs and normals (layer "nproto_n"),
    the "brep_face" face layer; Light joins each curved face's triangles into
    quads, Triangles splits every face. Seams on B-rep edges and where the UVs
    jump; edges between faces bending by more than CREASE_DEG are sharp."""
    bm = bmesh.new()
    verts = [bm.verts.new(tuple(p)) for p in m.P]
    bm.verts.ensure_lookup_table()
    uvl = bm.loops.layers.uv.new("UVMap") if uvs else None
    nl = bm.loops.layers.float_vector.new("nproto_n")
    fl = bm.faces.layers.int.new("brep_face")
    groups = {"curved": {}, "holes": {}}
    for ids, cuv, cn, fi, kind in m.polys:
        keep = [j for j in range(len(ids)) if ids[j] != ids[j - 1]] if len(ids) > 1 else []
        if len(keep) < 3:
            continue
        try:
            bf = bm.faces.new([verts[ids[j]] for j in keep])
        except ValueError:
            continue
        bf[fl] = fi
        for loop, j in zip(bf.loops, keep):
            if uvl is not None:
                loop[uvl].uv = cuv[j]
            loop[nl] = cn[j]
        if kind in groups:
            groups[kind].setdefault(fi, []).append(bf)
    bm.normal_update()                  # join_triangles compares the faces' normals
    bm.verts.index_update()
    if light:
        for fs in groups["holes"].values():           # a flat face with holes: as few n-gons as Blender allows
            inner = _hole_dissolve_edges(fs)
            if inner:
                bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(1.0), use_dissolve_boundaries=False,
                                         verts=[], edges=inner, delimit=set())
        for fs in groups["curved"].values():
            fs = [f for f in fs if f.is_valid and len(f.verts) == 3]
            if len(fs) > 1:
                bmesh.ops.join_triangles(bm, faces=fs, cmp_seam=False, cmp_sharp=False, cmp_uvs=uvl is not None,
                                         cmp_vcols=False, cmp_materials=False,
                                         angle_face_threshold=math.radians(max(2.0 * math.degrees(m.ang), 20.0)),
                                         angle_shape_threshold=math.radians(60.0))
    else:
        bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method='BEAUTY', ngon_method='BEAUTY')
    cos_c = math.cos(math.radians(CREASE_DEG))
    bm.verts.index_update()
    for e in bm.edges:
        a, b = e.verts
        if (min(a.index, b.index), max(a.index, b.index)) in m.seams:
            e.seam = True
        if len(e.link_loops) != 2:
            continue
        l1, l2 = e.link_loops
        # the corners of each face at both ends of the edge
        c1 = {l1.vert: l1, l1.link_loop_next.vert: l1.link_loop_next}
        c2 = {l2.vert: l2, l2.link_loop_next.vert: l2.link_loop_next}
        sharp = jump = False
        for v in (a, b):
            x, y = c1.get(v), c2.get(v)
            if x is None or y is None:
                continue
            if x[nl].dot(y[nl]) < cos_c:
                sharp = True
            if uvl is not None and (x[uvl].uv - y[uvl].uv).length > 1e-6:
                jump = True
        if sharp:
            e.smooth = False
        if jump:
            e.seam = True
    # points no face uses (a seam's first sampling, its face meshed again with more lines)
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context='VERTS')
    return bm


def pack_islands(me, margin=0.02):
    """Lay the faces' UV islands (one per B-rep face) side by side in 0-1,
    largest first on shelves, keeping their proportions (for baking)."""
    uv = me.uv_layers.get("UVMap")
    att = me.attributes.get("brep_face")
    if uv is None or att is None or not len(me.polygons):
        return
    n = len(me.loops)
    UV = np.empty(n * 2)
    uv.data.foreach_get("uv", UV)
    UV = UV.reshape(-1, 2)
    fid = np.empty(len(me.polygons), np.int64)
    att.data.foreach_get("value", fid)
    ls = np.empty(len(me.polygons), np.int64)
    me.polygons.foreach_get("loop_start", ls)
    lt = np.empty(len(me.polygons), np.int64)
    me.polygons.foreach_get("loop_total", lt)
    lf = np.repeat(fid, lt)
    islands = []
    for f in np.unique(fid):
        sel = np.flatnonzero(lf == f)
        lo, hi = UV[sel].min(axis=0), UV[sel].max(axis=0)
        islands.append((sel, lo, hi - lo))
    islands.sort(key=lambda x: -x[2][1])
    total = sum(float(s[0] * s[1]) for _, _, s in islands) or 1.0
    width = max(math.sqrt(total) * 1.15, max(float(s[0]) for _, _, s in islands))
    gap = margin * math.sqrt(total)
    x = y = row_h = 0.0
    place = []
    for sel, lo, size in islands:
        if x > 0 and x + size[0] > width:
            x, y, row_h = 0.0, y + row_h + gap, 0.0
        place.append((sel, lo, np.array([x, y])))
        x += size[0] + gap
        row_h = max(row_h, float(size[1]))
    extent = max(width, y + row_h) or 1.0
    for sel, lo, at in place:
        UV[sel] = (UV[sel] - lo + at) / extent
    uv.data.foreach_set("uv", UV.ravel())


def mesh_from_brep(brep, name, light=True, detail="MEDIUM", chord=None, angle=None, uv_mode="REAL",
                   islands="CHAINS", stretch=0.08, trim_quads=True):
    """A new mesh datablock (local space) and the Mesher's report. Real Size UVs
    get islands (uvislands: B-rep faces joined across smooth edges, or one per
    face), laid out side by side; m.uv_report says what was joined."""
    c, a = DETAIL.get(detail, DETAIL["MEDIUM"])
    if detail == "CUSTOM":
        c, a = chord if chord is not None else c, angle if angle is not None else a
    m = Mesher(brep, c, a, uv_mode, trim_quads=trim_quads).run()
    bm = build_bmesh(m, light=light, uvs=uv_mode != "NONE")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    att = me.attributes.get("nproto_n")
    N = np.empty(len(me.loops) * 3)
    if att is not None:
        att.data.foreach_get("vector", N)
        me.attributes.remove(att)
    me.shade_smooth()
    if len(me.loops):
        me.normals_split_custom_set([tuple(x) for x in N.reshape(-1, 3)])
    m.uv_report = {}
    if uv_mode == "REAL":
        m.uv_report = uvislands.apply(me, mode=islands, limit=stretch)
    me.update()
    return me, m


def counts(me):
    sizes = np.empty(len(me.polygons), np.int64)
    me.polygons.foreach_get("loop_total", sizes)
    return {"verts": len(me.vertices), "faces": len(me.polygons), "tris": int((sizes == 3).sum()),
            "quads": int((sizes == 4).sum()), "ngons": int((sizes > 4).sum()),
            "triangles": int((sizes - 2).sum())}


def _copy_modifiers(src, dst):
    for md in src.modifiers:
        try:
            new = dst.modifiers.new(md.name, md.type)
        except Exception:
            continue
        for p in md.bl_rna.properties:
            if p.is_readonly or p.identifier in ("name", "type"):
                continue
            try:
                setattr(new, p.identifier, getattr(md, p.identifier))
            except Exception:
                pass


class NPROTO_OT_brep_to_mesh(bpy.types.Operator):
    """Convert the selected NURBS objects to plain meshes for rendering, texturing
    and animation, meshed afresh at the chosen detail: n-gons on flat faces, quads
    on curved ones, UVs, sharp creases and seams. The NURBS objects are kept (hidden)"""
    bl_idname = "nproto.brep_to_mesh"
    bl_label = "BREP to Mesh"
    bl_options = {'REGISTER', 'UNDO'}

    mesh_type: EnumProperty(
        name="Mesh", default="LIGHT",
        items=[("LIGHT", "Light", "N-gons on flat faces, quads on curved ones (triangles only where a trim "
                                  "meets the grid): the fewest faces"),
               ("TRIANGLES", "Triangles", "All triangles (game engines, glTF)")])
    detail: EnumProperty(
        name="Detail", default="MEDIUM",
        items=[("LOW", "Low", "Chord 0.4% of the size, 15 degrees"),
               ("MEDIUM", "Medium", "Chord 0.1% of the size, 7.5 degrees"),
               ("HIGH", "High", "Chord 0.025% of the size, 3 degrees"),
               ("CUSTOM", "Custom", "Your own chord and angle")])
    chord: FloatProperty(name="Chord", default=0.001, min=0.00001, max=0.05, precision=5, step=0.01,
                         description="Largest distance between mesh and surface, as a fraction of the object's size")
    angle: FloatProperty(name="Angle", default=7.5, min=0.5, max=45.0,
                         description="Largest turn between neighbouring mesh edges or grid lines (degrees)")
    uv_mode: EnumProperty(
        name="UVs", default="REAL",
        items=[("REAL", "Real Size", "UVs in metres from each face's (u, v): a texture keeps its scale "
                                     "from face to face"),
               ("NORMALIZED", "0-1 per Face", "Every face fills the UV square"),
               ("NONE", "None", "No UV map")])
    islands: EnumProperty(
        name="Islands", default="CHAINS",
        items=[("CHAINS", "Smooth Chains", "Faces meeting smoothly (fillets and the faces they round) share one "
                                           "island, flattened at true size: no seams across tangent edges"),
               ("FACES", "Per Face", "One island per B-rep face, from its own (u, v)")])
    stretch: FloatProperty(name="Stretch Limit", default=8.0, min=1.0, max=50.0, subtype='PERCENTAGE',
                           description="How much a joined island may stretch the texture (90 % of its area "
                                       "within this); lower gives more, flatter islands")
    trim_quads: BoolProperty(name="Quads Along Trims", default=True,
                             description="A row of quads along trims that cut across a curved face's grid, "
                                         "and trims along its grid lines meeting it in quads (off: the "
                                         "grid meets every trim with triangles, a little lighter)")
    pack: BoolProperty(name="Pack Islands", default=False,
                       description="Lay the faces' UV islands side by side in 0-1 (for baking)")
    hide_original: BoolProperty(name="Hide NURBS Objects", default=True,
                                description="Hide the NURBS objects in the viewport and in renders "
                                            "(they stay, with their history)")
    join: BoolProperty(name="Join", default=False, description="One mesh object for all of them")

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and any(store.is_nurbs(o) for o in context.selected_objects)

    def invoke(self, context, event):
        """The settings first (Mesh, Detail, UVs...), then Convert; they stay
        adjustable afterwards in the Adjust Last Operation panel."""
        self._dialog = True
        return context.window_manager.invoke_props_dialog(self, width=360, title="BREP to Mesh",
                                                          confirm_text="Convert")

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        lay.prop(self, "mesh_type", expand=True)
        lay.prop(self, "detail")
        if self.detail == "CUSTOM":
            col = lay.column(align=True)
            col.prop(self, "chord")
            col.prop(self, "angle")
        lay.prop(self, "trim_quads")
        lay.prop(self, "uv_mode")
        if self.uv_mode == "REAL":
            lay.prop(self, "islands")
            if self.islands == "CHAINS":
                lay.prop(self, "stretch")
        if self.uv_mode != "NONE":
            lay.prop(self, "pack")
        lay.prop(self, "hide_original")
        lay.prop(self, "join")
        c = LAST.get("counts")
        if c and not getattr(self, "_dialog", False):    # what it made (not shown before it runs)
            box = lay.box()
            box.label(text=f"{c['faces']:,} faces ({c['ngons']:,} n-gons, {c['quads']:,} quads, "
                           f"{c['tris']:,} triangles)", icon='MESH_DATA')
            box.label(text=f"{c['verts']:,} vertices, {c['triangles']:,} triangles when rendered")
            if LAST.get("islands"):
                box.label(text=f"{LAST['islands']:,} UV islands from {LAST['brep_faces']:,} B-rep faces",
                          icon='UV')
            if LAST.get("display"):
                box.label(text=f"Display mesh: {LAST['display']:,} triangles")

    def execute(self, context):
        srcs = [o for o in context.selected_objects if store.is_nurbs(o)]
        made, total, display, problems = [], None, 0, []
        n_isl = n_bf = 0
        for src in srcs:
            try:
                brep = store.get_brep(src)
                me, m = mesh_from_brep(brep, src.name + " Mesh", light=self.mesh_type == "LIGHT",
                                       detail=self.detail, chord=self.chord, angle=self.angle,
                                       uv_mode=self.uv_mode, islands=self.islands,
                                       stretch=self.stretch / 100.0, trim_quads=self.trim_quads)
            except Exception as exc:
                self.report({'WARNING'}, f"{src.name}: not converted ({exc})")
                continue
            problems += [f"{src.name} {p}" for p in m.problems]
            n_isl += m.uv_report.get("islands", 0)
            n_bf += m.uv_report.get("faces", 0)
            for mat in src.data.materials:
                me.materials.append(mat)
            if self.pack and self.uv_mode == "REAL":
                uvislands.pack(me)
            elif self.pack and self.uv_mode == "NORMALIZED":
                pack_islands(me)
            dst = bpy.data.objects.new(src.name + " Mesh", me)
            for coll in src.users_collection:
                coll.objects.link(dst)
            dst.parent = src.parent
            dst.matrix_parent_inverse = src.matrix_parent_inverse.copy()
            dst.matrix_basis = src.matrix_basis.copy()
            _copy_modifiers(src, dst)
            display += len(src.data.polygons)
            c = counts(me)
            total = c if total is None else {k: total[k] + c[k] for k in total}
            made.append((src, dst))
        if not made:
            self.report({'WARNING'}, "Nothing converted")
            return {'CANCELLED'}
        for o in context.selected_objects:
            o.select_set(False)
        for src, dst in made:
            if self.hide_original:
                src.hide_set(True)
                src.hide_render = True
            dst.select_set(True)
        context.view_layer.objects.active = made[0][1]
        if self.join and len(made) > 1:
            with context.temp_override(active_object=made[0][1], selected_editable_objects=[d for _, d in made],
                                       selected_objects=[d for _, d in made]):
                bpy.ops.object.join()
        LAST.update(counts=total, display=display, islands=n_isl, brep_faces=n_bf)
        msg = f"BREP to Mesh: {total['faces']:,} faces ({total['ngons']:,} n-gons, {total['quads']:,} quads, " \
              f"{total['tris']:,} triangles), {total['verts']:,} vertices"
        if problems:
            self.report({'WARNING'}, msg + " -- " + "; ".join(problems[:3]))
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


def menu_convert(self, context):
    self.layout.operator(NPROTO_OT_brep_to_mesh.bl_idname, text="Mesh (NURBS Proto)", icon='MESH_DATA')


classes = (NPROTO_OT_brep_to_mesh,)


def register():
    bpy.types.VIEW3D_MT_object_convert.append(menu_convert)


def unregister():
    bpy.types.VIEW3D_MT_object_convert.remove(menu_convert)
