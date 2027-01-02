"""What Nudge CVs moves: the CVs of a surface's cage (a mesh in Edit Mode) or of
a curve in Edit Mode, behind one interface (positions in the object's space)."""

import json

import bmesh
import numpy as np
from mathutils import Vector

from . import cvs


def _unit(V):
    n = np.linalg.norm(V, axis=-1, keepdims=True)
    return V / np.maximum(n, 1e-300)


class CageHost:
    """The CV cage of a surface."""
    kind = "SURFACE"
    names = {"N": "normal", "U": "U hull", "V": "V hull"}

    def __init__(self, obj):
        self.obj = obj
        meta = json.loads(obj[cvs.CAGE_META])
        self.shape = (meta["nu"], meta["nv"], 3)
        nu, nv = meta["nu"], meta["nv"]
        self.legs = [(i * nv + j, i * nv + j + 1) for i in range(nu) for j in range(nv - 1)] \
            + [(i * nv + j, (i + 1) * nv + j) for i in range(nu - 1) for j in range(nv)]

    def alive(self):
        return self.obj.mode == 'EDIT'

    def _bm(self):
        bm = bmesh.from_edit_mesh(self.obj.data)
        bm.verts.ensure_lookup_table()
        return bm

    def read(self):
        return np.array([tuple(v.co) for v in self._bm().verts], float)

    def write(self, L):
        for v, p in zip(self._bm().verts, L):
            v.co = Vector(tuple(p))
        bmesh.update_edit_mesh(self.obj.data, loop_triangles=False, destructive=False)

    def selected(self):
        return {v.index for v in self._bm().verts if v.select}

    def active(self):
        act = self._bm().select_history.active
        return act.index if isinstance(act, bmesh.types.BMVert) and act.select else None

    def select(self, k, add):
        bm = self._bm()
        if not add:
            for v in bm.verts:
                v.select = False
            for e in bm.edges:
                e.select = False
        v = bm.verts[k]
        v.select = not v.select if add else True
        bm.select_history.clear()
        if v.select:
            bm.select_history.add(v)
        bm.select_flush(False)
        bmesh.update_edit_mesh(self.obj.data, loop_triangles=False, destructive=False)

    def dirs(self, W):
        from .cvnudge import frames
        return frames(np.asarray(W, float).reshape(self.shape))

    def settle(self, W0, W, sel):
        return W

    def restore(self, L):
        self.write(L)


class CurveHost:
    """The CVs of a curve object in Edit Mode: every spline's points, a Bezier
    point as its left handle, itself and its right handle."""
    kind = "CURVE"
    names = {"N": "hull normal", "U": "hull", "V": "binormal"}

    def __init__(self, obj):
        self.obj = obj
        self._active = None
        self.parts = []             # (spline index, first CV, count, Bezier)
        n = 0
        self.legs = []
        for i, sp in enumerate(obj.data.splines):
            bez = sp.type == 'BEZIER'
            m = 3 * len(sp.bezier_points) if bez else len(sp.points)
            self.parts.append((i, n, m, bez))
            self.legs += [(n + j, n + j + 1) for j in range(m - 1)]
            if sp.use_cyclic_u and m > 2:
                self.legs.append((n + m - 1, n))
            n += m
        self.shape = (n, 1, 3)
        self._types = [[(b.handle_left_type, b.handle_right_type) for b in sp.bezier_points]
                       for sp in obj.data.splines]

    def _splines(self):
        sps = self.obj.data.splines
        return [(sps[i], a, m, bez) for i, a, m, bez in self.parts]

    def alive(self):
        if self.obj.mode != 'EDIT' or len(self.obj.data.splines) != len(self.parts):
            return False
        return all((3 * len(sp.bezier_points) if bez else len(sp.points)) == m for sp, _, m, bez in self._splines())

    def read(self):
        out = np.empty((self.shape[0], 3))
        for sp, a, m, bez in self._splines():
            if bez:
                out[a:a + m] = [tuple(v) for b in sp.bezier_points for v in (b.handle_left, b.co, b.handle_right)]
            else:
                out[a:a + m] = [tuple(p.co[:3]) for p in sp.points]
        return out

    def write(self, L):
        old = self.read()
        L = np.asarray(L, float)
        for sp, a, m, bez in self._splines():
            X = L[a:a + m]
            hit = np.any(np.abs(X - old[a:a + m]) > 0.0, axis=1)
            if not hit.any():
                continue
            if not bez:
                for p, q, h in zip(sp.points, X, hit):
                    if h:
                        p.co = (*map(float, q), p.co[3])
                continue
            for b, h in zip(sp.bezier_points, hit.reshape(-1, 3).any(axis=1)):
                if h:           # Auto / Vector handles would be worked out anew: keep them where they are put
                    for side in ("handle_left_type", "handle_right_type"):
                        t = getattr(b, side)
                        if t in ('AUTO', 'VECTOR'):
                            setattr(b, side, 'ALIGNED' if t == 'AUTO' else 'FREE')
            H = X.reshape(-1, 3, 3).astype(np.float32)
            for name, c in (("co", 1), ("handle_left", 0), ("handle_right", 2)):
                sp.bezier_points.foreach_set(name, H[:, c].ravel())
        self.obj.data.update_tag()
        self.obj.update_tag()

    def _flags(self):
        out = np.zeros(self.shape[0], bool)
        for sp, a, m, bez in self._splines():
            out[a:a + m] = [f for b in sp.bezier_points for f in (b.select_left_handle, b.select_control_point,
                                                                 b.select_right_handle)] if bez \
                else [p.select for p in sp.points]
        return out

    def selected(self):
        return {int(k) for k in np.flatnonzero(self._flags())}

    def active(self):
        return self._active if self._active in self.selected() else None

    def select(self, k, add):
        F = self._flags()
        on = not F[k] if add else True
        if not add:
            F[:] = False
        F[k] = on
        for sp, a, m, bez in self._splines():
            if bez and a <= k < a + m and (k - a) % 3 == 1:     # a Bezier point takes its handles along
                F[k - 1] = F[k + 1] = on
            if bez:
                for b, f in zip(sp.bezier_points, F[a:a + m].reshape(-1, 3)):
                    b.select_left_handle, b.select_control_point, b.select_right_handle = (bool(x) for x in f)
            else:
                for p, f in zip(sp.points, F[a:a + m]):
                    p.select = bool(f)
        self._active = k if on else None
        self.obj.data.update_tag()

    def dirs(self, W):
        """U along the hull (neighbour to neighbour), V the binormal (across
        the spline's plane, on the object's Z side), N = V x U."""
        W = np.asarray(W, float)
        Z = np.array(self.obj.matrix_world, float)[:3, 2]
        U, V = np.zeros_like(W), np.zeros_like(W)
        for sp, a, m, bez in self._splines():
            X = W[a:a + m]
            if m < 2:
                U[a], V[a] = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
                continue
            D = np.empty_like(X)
            if sp.use_cyclic_u:
                D = np.roll(X, -1, axis=0) - np.roll(X, 1, axis=0)
            else:
                D[1:-1], D[0], D[-1] = X[2:] - X[:-2], X[1] - X[0], X[-1] - X[-2]
            for j in np.flatnonzero(np.linalg.norm(D, axis=1) < 1e-12):     # two CVs on one spot
                D[j] = D[j - 1] if j and np.linalg.norm(D[j - 1]) > 1e-12 else X[-1] - X[0]
            D = _unit(D)
            s, vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=True)[1:]
            flat = m > 2 and len(s) > 1 and s[1] > 1e-6 * max(s[0], 1e-300)
            b = vt[2] if flat else Z                                        # (a straight one has no plane)
            b = -b if float(b @ Z) < 0 else b
            B = b - (D @ b)[:, None] * D
            bad = np.linalg.norm(B, axis=1) < 1e-6
            if bad.any():
                alt = np.where(np.abs(D[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
                B[bad] = np.cross(D, alt)[bad]
            U[a:a + m], V[a:a + m] = D, _unit(B)
        return {"N": np.cross(V, U), "U": U, "V": V}

    def settle(self, W0, W, sel):
        """The moved CVs W with Bezier handles as Blender moves them: a moved
        point takes its handles along, a handle turns the other one of a
        smooth point with it."""
        W = np.array(W, float)
        for sp, a, m, bez in self._splines():
            if not bez:
                continue
            for j, b in enumerate(sp.bezier_points):
                l, c, r = a + 3 * j, a + 3 * j + 1, a + 3 * j + 2
                if c in sel:
                    W[l], W[r] = W0[l] + W[c] - W0[c], W0[r] + W[c] - W0[c]
                    continue
                for h, o, t in ((l, r, b.handle_right_type), (r, l, b.handle_left_type)):
                    if h in sel and o not in sel and t in ('ALIGNED', 'AUTO'):
                        d = W[c] - W[h]
                        if np.linalg.norm(d) > 1e-12:
                            W[o] = W[c] + _unit(d) * np.linalg.norm(W0[o] - W0[c])
        return W

    def restore(self, L):
        self.write(L)
        for (sp, *_), types in zip(self._splines(), self._types):
            for b, (l, r) in zip(sp.bezier_points, types):
                if (b.handle_left_type, b.handle_right_type) != (l, r):
                    b.handle_left_type, b.handle_right_type = l, r


def host_of(context):
    """The CVs Nudge CVs works on here, or None."""
    obj = context.active_object
    if obj is None or obj.mode != 'EDIT':
        return None
    if cvs.is_cage(obj):
        return CageHost(obj)
    if obj.type == 'CURVE' and any(len(s.points) or len(s.bezier_points) for s in obj.data.splines):
        return CurveHost(obj)
    return None
