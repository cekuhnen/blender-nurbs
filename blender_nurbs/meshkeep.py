"""The mesh of the faces an edit leaves alone is kept.

Deleting a face of a body, splitting some off or building the same shape again used to mesh and shade every face
again. Here the triangles a body has are told apart by face, and a shape whose faces are all old ones takes theirs over
as they are: the tools that split a body know which they are (Body.part), anything else is compared (reuse: the same
surface and the same edges, on the same side).

Only whole shapes: meshing just the faces that changed was tried and does not pay. The kernel divides an edge by both
its faces, so the faces beside them had to be meshed as well, which takes as long as the whole body, and the seams
still did not always close.

Kept triangles were made with the tolerances of the body they come from: they are only taken while those of the new
shape are about the same (NEAR), always against the tolerances they were made with, so they can't drift."""

import collections

import numpy as np

from . import store

MEMORY = 128 * 1024 * 1024          # bytes of arrays kept; the longest unused go first
NEAR = 0.05                         # tolerances this near (relative) are the same
MIN_FACES = 8                       # a body of fewer faces is meshed as quickly as it is compared
SAME = 1e-7                         # points this near (relative to the body's size) are the same
_bodies = collections.OrderedDict()     # (object session_uid, B-rep revision) -> Body


class Body:
    """A mesh as it was written: points, triangles, a normal per corner (m, 3, 3), made with tol (absolute chord,
    angle, edge angle, absolute edge length); label: each triangle's face, found when first asked for."""

    def __init__(self, P, T, L, tol, took, label=None):
        self.P, self.T, self.L, self.tol, self.took, self.label = P, T, L, tol, took, label

    def size(self):
        return self.P.nbytes + self.T.nbytes + self.L.nbytes

    def labels(self, brep):
        if self.label is None:
            faces = brep.faces()
            lo, hi = (np.array(b, float) for b in zip(*(f.bounding_box() for f in faces)))
            pad = 1e-6 * np.linalg.norm(hi - lo, axis=1)[:, None] + 1e-9
            P = self.P.astype(float)
            self.label = store._triangle_faces(faces, lo - pad, hi + pad, P[self.T].mean(axis=1),
                                               np.arange(len(self.T)), len(self.T))
        return self.label

    def areas(self, brep):
        """Each face's area, by its triangles."""
        P = self.P[self.T].astype(float)
        a = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        return np.bincount(self.labels(brep), a, brep.face_count())

    def part(self, brep, idx, A=None):
        """The mesh of the faces idx alone, as a body of these faces in this order, moved by A (rigid, 4 x 4). None:
        one of them has no triangles."""
        lab = self.labels(brep)
        new = np.full(brep.face_count(), -1)
        new[list(idx)] = np.arange(len(idx))
        on = new[lab] >= 0
        if len(np.unique(lab[on])) < len(idx):
            return None
        used, T = np.unique(self.T[on], return_inverse=True)
        P, L = self.P[used], self.L[on]
        if A is not None:
            P, L = (P @ A[:3, :3].T + A[:3, 3]).astype(np.float32), (L @ A[:3, :3].T).astype(np.float32)
        return Body(P, T.reshape(-1, 3).astype(np.int32), L, self.tol, self.took, new[lab[on]])


def _absolute(settings, size):
    chord, angle, edge_angle, max_edge = settings
    return np.array([chord * size, angle, edge_angle or angle, (max_edge or 0.0) * size])


def _near(a, b):
    return bool(np.all(np.abs(a - b) <= NEAR * np.maximum(a, b)))


def note(obj, brep, settings, P, N, T, L, took):
    """obj's mesh was just written, made with settings (no draft): N per point, L per corner or None."""
    if store.PROP_PIECE not in obj and brep.face_count() < 2:
        return                                      # (a single surface is refined on its own: no body's face is)
    T = np.asarray(T, np.int32).reshape(-1, 3)
    L = np.asarray(N, np.float32)[T] if L is None or len(L) != 3 * len(T) else np.asarray(L, np.float32)
    _keep(obj, Body(np.asarray(P, np.float32), T, L.reshape(-1, 3, 3), _absolute(settings, store._diag(brep)), took))


def _keep(obj, body):
    key = (obj.session_uid, obj.get(store.PROP_REV, 0))
    _bodies.pop(key, None)
    _bodies[key] = body
    total = sum(b.size() for b in _bodies.values())
    while total > MEMORY and len(_bodies) > 1:
        total -= _bodies.popitem(last=False)[1].size()


def of(obj):
    """obj's Body, or None: not meshed since the file was opened, or not exactly."""
    if "nproto_tex" in obj.keys() or store.waits(obj, store.W_PREVIEW | store.W_DRAFT):
        return None
    key = (obj.session_uid, obj.get(store.PROP_REV, 0))
    body = _bodies.get(key)
    if body is not None:
        _bodies.move_to_end(key)
        if len(obj.data.vertices) != len(body.P):
            return None                             # (the mesh was written by something else since)
    return body


def write(obj, body):
    """Give obj the mesh of a Body (in place of store.write_mesh)."""
    store.set_waits(obj, store.W_PREVIEW | store.W_DRAFT, False)
    store._write_remembered(obj, body.P, None, body.T, body.L.reshape(-1, 3))
    full, size = store.body_settings(obj), store._diag(store.get_brep(obj))
    if _near(body.tol, _absolute(full, size)):
        store.note_settings(obj, full)
        store._exact_cost[obj.session_uid] = (int(body.label.max()) + 1, body.took)
    else:                                           # (a coarser or finer one, by zoom: meshdetail goes on from it)
        chord, angle, edge_angle, max_edge = body.tol.tolist()
        store.note_settings(obj, (chord / size, angle, edge_angle, max_edge / size))
    _keep(obj, body)


# -- a changed shape ---------------------------------------------------------

def _print(face, ext, A=None):
    """What a face is told by: (counts, its surface's numbers, its edges, a normal), moved by A (4 x 4)."""
    s = face.surface()
    d = ext.surface_cvs(s)
    move = (lambda X: X) if A is None else (lambda X: X @ A[:3, :3].T + A[:3, 3])
    E = []
    for loop in face.boundary_loops():
        for e, _ in loop:
            t0, t1 = e.parameter_range()
            E += [e.point_at(t0 + (t1 - t0) * x) for x in (0.0, 0.25, 0.5, 0.75, 1.0)]
    E = move(np.array(E, float)).reshape(-1, 5, 3)
    a, b = np.minimum(E[:, 0], E[:, 4]), np.maximum(E[:, 0], E[:, 4])      # (either way round)
    E = np.concatenate([E[:, 2], 0.5 * (E[:, 1] + E[:, 3]), a, b], axis=1)
    (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
    n = np.array(face.outward_normal_at_uv(0.5 * (u0 + u1), 0.5 * (v0 + v1)), float)
    if A is not None:
        n = A[:3, :3] @ n
    return ((d["degree_u"], d["degree_v"], d["count_u"], d["count_v"], len(E)),
            move(np.array(d["points"], float).reshape(-1, 3)), np.array(d["weights"] or [1.0], float),
            np.concatenate([d["knots_u"], d["knots_v"]]).astype(float), E, n)


def _prints(brep, ext, A=None):
    out = []
    for f in brep.faces():
        try:
            out.append(_print(f, ext, A))
        except Exception:
            out.append(None)                        # (an edge that does not evaluate: a changed face)
    return out


def _same(a, b, tol):
    if a[0] != b[0] or len(a[2]) != len(b[2]) or len(a[3]) != len(b[3]) or a[5] @ b[5] <= 0.0:
        return False
    if np.abs(a[1] - b[1]).max() > tol or np.abs(a[2] - b[2]).max() > 1e-9 or \
            np.abs(a[3] - b[3]).max() > 1e-9 * max(1.0, np.abs(a[3]).max()):
        return False
    D = np.abs(a[4][:, None] - b[4][None]).max(axis=2) <= tol               # (a face's few edges)
    return bool(D.any(axis=0).all() and D.any(axis=1).all())


def sources(objs, matrix):
    """What a new shape standing at matrix can take its mesh from: [(Body, B-rep, 4 x 4 into matrix or None)] of objs."""
    from . import geom
    out = []
    inv = np.linalg.inv(np.array(matrix, float))
    for o in objs:
        body = of(o)
        if body is None:
            continue
        A = inv @ np.array(geom.world_matrix(o), float)
        if np.abs(A - np.eye(4)).max() < 1e-12:
            A = None
        elif np.abs(A[:3, :3] @ A[:3, :3].T - np.eye(3)).max() > 1e-9 or np.linalg.det(A[:3, :3]) < 0.0:
            continue                                # (scaled: other tolerances; mirrored: turned over)
        out.append((body, store.get_brep(o), A))
    return out


def reuse(brep, settings, srcs):
    """The Body of brep (at settings, relative to its size) when its faces are all faces of one of srcs, or None."""
    n = brep.face_count()
    if not srcs or n < MIN_FACES:
        return None
    size = store._diag(brep)
    want = _absolute(settings, size)
    _, ext = store._k()
    prints = None
    for body, old, A in srcs:
        if old.face_count() < n or not _near(body.tol, want):
            continue
        prints = prints or _prints(brep, ext)
        if None in prints:
            return None
        by = collections.defaultdict(list)
        for i, p in enumerate(_prints(old, ext, A)):
            if p is not None:
                by[p[0]].append((i, p))
        at = []
        for p in prints:
            j = next((i for i, q in by.get(p[0], ()) if i not in at and _same(p, q, SAME * size)), None)
            if j is None:
                break
            at.append(j)
        if len(at) == n:
            return body.part(old, at, A)
    return None
