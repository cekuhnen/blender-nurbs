"""Meshes shared between the repeated parts of an import.

A bolt that occurs forty times in a STEP file is usually written forty times, each where it sits, and the same part
rarely comes back in the same words: its edges are listed in another order, a cylinder's seam starts elsewhere. So
two bodies are compared by their geometry. Corners and circle centres, which don't depend on any order or seam,
give the motions that could carry the earlier body onto the later one. One of them counts only when it holds for
the whole B-rep: every face lands on a face of its own that looks the same way, the edges of each lie on the
other, and so does the earlier body's mesh. Then the mesh is turned and moved along instead of made again.

A mirror image is not a repeat (its triangles would turn inside out)."""

import numpy as np

SAME = 1e-5          # of the body's size: so near is the same place (a fiftieth of the medium chord tolerance)
MOTIONS = 48         # tried at most for a pair of bodies (a cube has 24)
SAMPLES = 24         # mesh points checked
MAX_POINTS = 2000    # corners and circle centres of a body, at most
WORTH = 0.003        # s: a mesh made quicker than this is not looked for (comparing takes about as long)


def _circle_centre(P, tol):
    """Centre of the circle the points of a closed edge lie on, or None."""
    n = len(P) - 1
    a, b, c = P[0], P[n // 3], P[2 * n // 3]
    u, v = b - a, c - a
    w = np.cross(u, v)
    ww = float(w @ w)
    if ww <= (tol * tol) ** 2:
        return None
    m = a + (np.cross(w, u) * (v @ v) + np.cross(v, w) * (u @ u)) / (2.0 * ww)
    r = np.linalg.norm(P - m, axis=1)
    flat = np.abs((P - a) @ w).max() / ww ** 0.5
    return m if np.ptp(r) <= tol and flat <= tol else None


class Outline:
    """What of a body doesn't depend on how it was written: its corners and circle centres, its edges' lengths."""

    def __init__(self, brep, disp):
        E = [np.array(p, float) for p in disp["edges"] if len(p) > 1]
        self.brep = brep
        self.ok = len(E) == len(disp["edges"]) > 0
        self.key = None
        if not self.ok:
            return
        P = np.vstack(E)
        self.size = float(np.linalg.norm(np.ptp(P, axis=0))) or 1.0
        tol = SAME * self.size
        corners, centres = [], []
        for p in E:
            if np.linalg.norm(p[0] - p[-1]) > tol:
                corners += [p[0], p[-1]]
            else:
                m = _circle_centre(p, tol)
                if m is not None:
                    centres.append(m)
        F, kind = [], []
        for k, group in enumerate((corners, centres)):
            for q in self._once(np.array(group, float).reshape(-1, 3), tol):
                F.append(q)
                kind.append(k)
        self.ok = 1 < len(F) <= MAX_POINTS
        if not self.ok:
            return
        self.F, self.kind = np.array(F), np.array(kind)
        self.c = self.F.mean(axis=0)
        self.r = np.linalg.norm(self.F - self.c, axis=1)
        self.lengths = np.sort([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in E])
        self.on_edges = np.array([p[len(p) // 3] for p in E])
        self.key = brep.face_count(), len(E), len(corners), len(centres), len(F)
        self._faces = None

    @staticmethod
    def _once(P, tol):
        """The points without repeats (each corner is an end of several edges)."""
        if not len(P):
            return P
        keep = [P[0]]
        for q in P[1:]:
            if np.linalg.norm(np.array(keep) - q, axis=1).min() > 10.0 * tol:
                keep.append(q)
        return np.array(keep)

    def faces(self):
        """Per face: (face, a point inside, the normal there, how many edges, box)."""
        if self._faces is None:
            self._faces = []
            for f in self.brep.faces():
                p = f.interior_point()
                p = np.array([p.x, p.y, p.z] if hasattr(p, "x") else p, float)
                lo, hi = (np.array(b, float) for b in f.bounding_box())
                self._faces.append((f, p, _normal(f, p), len(f.edges()), lo, hi))
        return self._faces

    def alike(self, other):
        tol = 10.0 * SAME * self.size
        return (self.key == other.key and abs(self.size - other.size) <= 0.8 * self.size      # (boxes turn too)
                and np.abs(self.lengths - other.lengths).max() <= 1e-3 * self.size
                and np.abs(np.sort(self.r) - np.sort(other.r)).max() <= tol)


def _normal(f, p):
    from .store import _k
    w = _k()[0].surface_closest_point(f.surface(), tuple(map(float, p)))[1][0]
    uv = (float(w.x), float(w.y)) if hasattr(w, "x") else (float(w[0]), float(w[1]))
    n = np.array(f.outward_normal_at_uv(*uv), float)
    return n / (np.linalg.norm(n) or 1.0)


def _frame(a, b):
    """Orthonormal frame on a with b beside it (b None or along a: any)."""
    x = a / np.linalg.norm(a)
    if b is None:
        b = np.eye(3)[np.argmin(np.abs(x))]
    z = np.cross(x, b)
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], axis=1)


def motions(A, B):
    """(R, t) that carry A's corners and centres onto B's."""
    from .store import nearest_rows
    tol = 10.0 * SAME * A.size
    X, Y = A.F - A.c, B.F - B.c
    if A.r.max() <= 100.0 * tol:
        return
    # the first point: far out, with as few others like it as can be
    far = np.nonzero(A.r > 0.3 * A.r.max())[0]
    like = np.array([np.count_nonzero((A.kind == A.kind[i]) & (np.abs(A.r - A.r[i]) <= tol)) for i in far])
    i = int(far[np.argmin(like)])
    side = np.linalg.norm(np.cross(X, X[i] / A.r[i]), axis=1)
    j = int(np.argmax(side)) if side.max() > 1e-3 * A.size else None       # None: all on one axis
    fa = _frame(X[i], None if j is None else X[j])
    tried = 0
    for k in np.nonzero((B.kind == A.kind[i]) & (np.abs(B.r - A.r[i]) <= tol))[0]:
        if j is None:
            seconds = [None]
        else:
            seconds = np.nonzero((B.kind == A.kind[j]) & (np.abs(B.r - A.r[j]) <= tol)
                                 & (np.abs(np.linalg.norm(Y - Y[k], axis=1) - np.linalg.norm(X[i] - X[j])) <= tol))[0]
        for m in seconds:
            tried += 1
            if tried > MOTIONS:
                return
            R = _frame(Y[k], None if m is None else Y[m]) @ fa.T
            to = nearest_rows(Y, X @ R.T)
            if np.linalg.norm(X @ R.T - Y[to], axis=1).max() > tol or len(np.unique(to)) < len(to) \
                    or np.any(A.kind != B.kind[to]):
                continue
            if j is not None:                       # all points, not just the two: the best turn
                U, _, Vt = np.linalg.svd(X.T @ Y[to])
                R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0]) @ U.T
            yield R, B.c - R @ A.c


def carries(A, B, R, t, pts):
    """Whether the motion carries A's whole B-rep, and its mesh points pts, onto B. (Not by the faces' areas: the
    kernel takes a millisecond for each, longer than the mesh of a small part.)"""
    tol = SAME * A.size
    onto = _Finder(B, tol)
    free = set(range(len(B.faces())))
    pairs = []
    for f, p, n, edges, _, _ in A.faces():                 # each face onto one of its own ...
        q = R @ p + t
        k = onto(q, free)
        if k is None or B.faces()[k][3] != edges or _normal(B.faces()[k][0], q) @ (R @ n) < 0.999:
            return False
        free.discard(k)
        pairs.append((f, B.faces()[k][1]))
    for f, q in pairs:                                     # ... and back
        if f.closest_point(tuple(map(float, R.T @ (q - t))))[1] > tol:
            return False
    back = _Finder(A, tol)
    some = pts[np.unique(np.linspace(0, len(pts) - 1, SAMPLES).astype(int))]
    return (all(onto(R @ p + t) is not None for p in A.on_edges) and all(onto(R @ p + t) is not None for p in some)
            and all(back(R.T @ (q - t)) is not None for q in B.on_edges))


class _Finder:
    """A face of a body within tol of a point."""

    def __init__(self, body, tol):
        self.faces, self.tol = body.faces(), tol
        self.lo = np.array([f[4] for f in self.faces]) - tol
        self.hi = np.array([f[5] for f in self.faces]) + tol

    def __call__(self, q, among=None):
        q3 = tuple(map(float, q))
        for k in np.nonzero(np.all((self.lo <= q) & (q <= self.hi), axis=1))[0].tolist():
            if (among is None or k in among) and self.faces[k][0].closest_point(q3)[1] <= self.tol:
                return k
        return None


class Repeats:
    """The bodies meshed while this is open (`with Repeats() as r:`): store asks it for each body's mesh first."""

    def __init__(self):
        self.known = {}         # Outline.key -> [(Outline, mesh entry)]
        self.disp = None        # store._display_data of the body being written
        self.used = 0
        self._now = None

    def __enter__(self):
        from . import store
        store.REPEATS[0] = self
        return self

    def __exit__(self, *exc):
        from . import store
        store.REPEATS[0] = None
        self.known.clear()
        self._now = None

    def find(self, brep):
        """The mesh of an earlier body this one repeats, carried here: (points, normals, triangles, corner normals
        or None, s it took), or None."""
        self._now = None                # (should reading this body fail, add must not take the last one for it)
        B = self._now = Outline(brep, self.disp)
        for A, entry in self.known.get(B.key, ()) if B.ok else ():
            if not A.alike(B):
                continue
            pts, nrm, tris, loop_n, took = entry
            for R, t in motions(A, B):
                if carries(A, B, R, t, np.asarray(pts, float)):
                    self.used += 1

                    def turn(n):
                        return None if n is None else (n @ R.T).astype(np.float32)
                    return (pts @ R.T + t).astype(np.float32), turn(nrm), tris, turn(loop_n), took
        return None

    def add(self, *entry):
        """The mesh just made of the body find was asked about."""
        if self._now is not None and self._now.ok and entry[4] > WORTH:
            self.known.setdefault(self._now.key, []).append((self._now, entry))
