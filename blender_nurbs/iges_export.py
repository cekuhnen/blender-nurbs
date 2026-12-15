"""IGES 5.3 export of NURBS objects.

Exact geometry, as IGES carries free-form CAD data: every face's surface is a
rational B-spline surface (type 128), every edge a rational B-spline curve
(126) cut exactly to the edge. The kernel's exact offsets (no CV net) are
written either as B-splines fitted to them within 1e-7 of the size (Offsets:
Fitted, the default, read everywhere) or as offset surfaces (140) of their
basis (Exact, which not every reader takes). Two ways to write a body:

* Trimmed Surfaces (the default, read everywhere): each face a trimmed
  surface (144) bounded by curves on its surface (142): the model-space
  loop as a composite (102) of the edges' exact 3D curves and, with UV Trim
  Curves on, the same loop in the surface's (u, v) as fitted 2D curves.
* Solids (IGES 5.3 MSBO, 186): closed bodies with full topology -- a vertex
  list (502), an edge list (504) shared by the faces, loops (508) with the
  edges' UV curves, faces (510), a closed shell (514). Open bodies are
  written as trimmed surfaces either way.

Faces are written with their surface turned to the face's outward side
(u reversed where the kernel's face runs against its surface), so trimmed
surfaces of a solid all face out. Curve objects (sketches, guide curves) go
out as one exact B-spline curve per spline. Each object in world space, in
the chosen length unit.
"""

import datetime
import os

import numpy as np

from . import geom, store
from .step_export import _eval_cubic, _interp_cubic, _off_degenerate, _offset_basis, _vpt, exportable, spline_nurbs

# unit: (IGES unit flag, unit name, file units per metre)
UNITS = {"MM": (2, "MM", 1000.0), "CM": (10, "CM", 100.0), "M": (6, "M", 1.0), "IN": (1, "INCH", 1000.0 / 25.4)}

ST_INDEPENDENT = "00000000"
ST_DEPENDENT = "00010000"          # physically dependent (a part of its parent only)
ST_DEPENDENT_2D = "00010500"       # physically dependent, 2D parametric (a UV curve)


def _real(x):
    """IGES real: always with a decimal point."""
    x = float(x)
    if x == 0.0:
        return "0."
    s = f"{x:.15G}"
    if "E" in s:
        m, e = s.split("E")
        if "." not in m:
            m += "."
        return f"{m}E{int(e)}"
    if "." not in s:
        s += "."
    return s


def _holl(s):
    s = "".join(c if 32 <= ord(c) < 127 else "_" for c in str(s))
    return f"{len(s)}H{s}"


class _Entity:
    __slots__ = ("etype", "form", "params", "status", "label", "sub")

    def __init__(self, etype, params, form, status, label, sub):
        self.etype, self.form, self.params, self.status, self.label, self.sub = etype, form, params, status, label, sub


class IgesWriter:
    """Entities and the five sections of an IGES file."""

    def __init__(self):
        self.ents = []

    def add(self, etype, params, form=0, status=ST_INDEPENDENT, label="", sub=0):
        """Add an entity; params are ints (pointers too), floats or str
        (already formatted). Returns its DE pointer."""
        self.ents.append(_Entity(etype, params, form, status, label, sub))
        return 2 * len(self.ents) - 1

    def set_status(self, de, status):
        self.ents[(de - 1) // 2].status = status

    @staticmethod
    def _tok(p):
        if isinstance(p, bool):
            return "1" if p else "0"
        if isinstance(p, (int, np.integer)):
            return str(int(p))
        if isinstance(p, (float, np.floating)):
            return _real(p)
        return str(p)

    def text(self, start_text, globals_):
        def section(data, letter, width=72):
            return [d.ljust(width)[:width] + letter + f"{i + 1:7d}" for i, d in enumerate(data)]

        def pack(tokens, width):
            """Delimited tokens into lines of width columns, no token split
            (a longer one -- a long string -- runs on)."""
            lines, cur = [], ""
            for t in tokens:
                if len(cur) + len(t) > width and cur:
                    lines.append(cur)
                    cur = ""
                while len(t) > width:
                    lines.append(t[:width])
                    t = t[width:]
                cur += t
            if cur:
                lines.append(cur)
            return lines

        S = section([start_text[i:i + 72] for i in range(0, max(len(start_text), 1), 72)], "S")
        gt = [g + "," for g in globals_[:-1]] + [globals_[-1] + ";"]
        G = section(pack(gt, 72), "G")
        D, P = [], []
        for k, e in enumerate(self.ents):
            de = 2 * k + 1
            toks = [str(e.etype)] + [self._tok(p) for p in e.params]
            toks = [t + "," for t in toks[:-1]] + [toks[-1] + ";"]
            lines = pack(toks, 64)
            first = len(P) + 1
            for ln in lines:
                P.append(ln.ljust(64) + " " + f"{de:7d}" + "P" + f"{len(P) + 1:7d}")
            f8 = lambda v: f"{v:>8}"[:8]
            d1 = "".join(f8(v) for v in (e.etype, first, 0, 0, 0, 0, 0, 0)) + f8(e.status)
            label = "".join(c if 32 <= ord(c) < 127 else "_" for c in (e.label or ""))[:8]
            d2 = "".join(f8(v) for v in (e.etype, 0, 0, len(lines), e.form, "", "", label, e.sub))
            D.append(d1 + "D" + f"{de:7d}")
            D.append(d2 + "D" + f"{de + 1:7d}")
        T = [f"S{len(S):7d}G{len(G):7d}D{len(D):7d}P{len(P):7d}".ljust(72) + "T" + f"{1:7d}"]
        return "\n".join(S + G + D + P + T) + "\n"


# --------------------------------------------------------------------------
# B-spline helpers
# --------------------------------------------------------------------------

def _rev_knots(U):
    a, b = U[0], U[-1]
    return [a + b - u for u in reversed(U)]


def _planar_normal(P, tol):
    """Unit normal of points on a plane (or (0, 0, 0) when they don't lie
    on one, or lie on a line)."""
    P = np.asarray(P, float).reshape(-1, 3)
    if len(P) < 3:
        return np.zeros(3)
    c = P.mean(axis=0)
    _, sv, Vt = np.linalg.svd(P - c, full_matrices=False)
    if len(sv) < 3 or sv[1] <= tol:
        return np.zeros(3)
    n = Vt[2]
    if float(np.abs((P - c) @ n).max()) > tol:
        return np.zeros(3)
    return n


def _eval_bs(P, U, p, t):
    P = np.asarray(P, float)
    if P.shape[1] == 2:
        P = np.column_stack([P, np.zeros(len(P))])
    return geom.eval_bspline(list(P), None, U, p, float(t))


class IgesExporter:
    UV_REL = 1e-6           # UV curves fitted to this much of the body's size
    UV_GIVE_UP = 2e-5       # ... and left out of a face beyond this

    def __init__(self, scale=1.0, unit="MM", mode="SURFACES", uv_curves=True, offsets="FITTED"):
        self.w = IgesWriter()
        self.unit = unit
        self.flag, self.unit_name, unit_factor = UNITS[unit]
        self.scale = scale * unit_factor
        self.mode = mode
        self.uv_curves = uv_curves
        self.offsets = offsets          # FITTED: B-spline surfaces (128) fitted to the exact offset; EXACT: 140
        self.stats = {"bodies": 0, "faces": 0, "edges": 0, "solids": 0, "sheets": 0, "wires": 0, "curves": 0,
                      "uv_faces": 0, "uv_missing": 0, "offsets": 0, "offsets_fitted": 0, "offset_fit_dev": 0.0}
        self.max_coord = 0.0
        self._names = {}
        self._on_surface = False
        self._extra = []

    # -- entities ----------------------------------------------------------
    def name_prop(self, name):
        """The trailing pointers (no associativities, one property) of an
        entity named by a name property (406 form 15), one per name."""
        if name not in self._names:
            self._names[name] = self.w.add(406, [1, _holl(name)], 15, ST_DEPENDENT)
        return [0, 1, self._names[name]]

    def curve126(self, deg, P, U, W=None, status=ST_INDEPENDENT, label="", planar_tol=None, dim2=False, extra=()):
        P = np.asarray(P, float)
        if dim2:
            P = np.column_stack([P[:, :2], np.zeros(len(P))])
        n = len(P)
        if not dim2:
            self.max_coord = max(self.max_coord, float(np.abs(P).max()))
        rational = W is not None and max(abs(w - 1.0) for w in W) > 1e-12
        W = list(W) if W is not None else [1.0] * n
        ext_ = float(np.linalg.norm(np.ptp(P, axis=0))) or 1.0
        closed = int(float(np.linalg.norm(P[0] - P[-1])) <= 1e-9 * ext_)
        nrm = np.zeros(3) if dim2 else _planar_normal(P, planar_tol if planar_tol else 0.0)
        if float(np.linalg.norm(nrm)) > 0:
            # the normal the curve turns counter-clockwise round
            Q = np.array([geom.eval_bspline(list(P), W, U, deg, float(t)) for t in np.linspace(U[deg], U[n], 33)])
            c = Q.mean(axis=0)
            turn = sum(np.cross(Q[i] - c, Q[i + 1] - c) for i in range(len(Q) - 1)) @ nrm
            if turn < 0:
                nrm = -nrm
        planar = int(float(np.linalg.norm(nrm)) > 0)
        params = [n - 1, int(deg), planar, closed, 0 if rational else 1, 0]
        params += [float(u) for u in U] + [float(w) for w in W]
        for p in P:
            params += [float(p[0]), float(p[1]), float(p[2])]
        params += [float(U[deg]), float(U[n])] + [float(c) for c in nrm] + list(extra)
        return self.w.add(126, params, 0, status, label)

    def surface128(self, d, flip_u, X, status=ST_DEPENDENT, label=""):
        du, dv, nu, nv = int(d["degree_u"]), int(d["degree_v"]), int(d["count_u"]), int(d["count_v"])
        P = np.array([X(p) for p in d["points"]], float).reshape(nu, nv, 3)
        W = np.array(d["weights"], float).reshape(nu, nv) if d.get("weights") else np.ones((nu, nv))
        Uu, Uv = [float(u) for u in d["knots_u"]], [float(v) for v in d["knots_v"]]
        if flip_u:
            P, W, Uu = P[::-1], W[::-1], _rev_knots(Uu)
        self.max_coord = max(self.max_coord, float(np.abs(P).max()))
        size = float(np.abs(P).max()) + 1.0
        cu = int(float(np.abs(P[0] - P[-1]).max()) <= 1e-12 * size)
        cv = int(float(np.abs(P[:, 0] - P[:, -1]).max()) <= 1e-12 * size)
        rational = float(np.abs(W - 1.0).max()) > 1e-12
        params = [nu - 1, nv - 1, du, dv, cu, cv, 0 if rational else 1, 0, 0]
        params += Uu + Uv
        for j in range(nv):                    # IGES: the first index (u) runs fastest
            for i in range(nu):
                params.append(float(W[i, j]))
        for j in range(nv):
            for i in range(nu):
                params += [float(c) for c in P[i, j]]
        params += [Uu[du], Uu[nu], Uv[dv], Uv[nv]]
        return self.w.add(128, params, 0, status, label)

    # -- one body ----------------------------------------------------------
    def body(self, obj):
        """Write one NURBS object. Returns 'solid' or 'sheet'."""
        from .kernel import load
        from .square import _edge_curve, _foot
        ext = load().blender_ext
        brep = store.get_brep(obj)
        M = np.array(geom.world_matrix(obj), dtype=float)
        A, t = M[:3, :3] * self.scale, M[:3, 3] * self.scale
        X = lambda p: A @ np.asarray(p, float) + t
        mirrored = float(np.linalg.det(A)) < 0
        size = float(np.linalg.norm(np.ptp(np.array(brep.bounding_box(), float), axis=0))) or 1.0
        xsize = size * float(np.linalg.norm(A, 2))
        try:
            solid = bool(brep.is_manifold_solid())
        except Exception:
            solid = False
        as_solid = solid and self.mode == "SOLIDS"
        label = obj.name[:8]
        self._extra = self.name_prop(obj.name)

        all_v = list(brep.vertices())
        all_e = list(brep.edges())

        def finder(items):
            try:
                table = {x: i for i, x in enumerate(items)}
                return lambda x: table.get(x)
            except TypeError:
                def find(x):
                    for i, y in enumerate(items):
                        if y == x:
                            return i
                    return None
                return find
        v_index, e_index = finder(all_v), finder(all_e)

        # faces with no CV net: the kernel's exact offset surfaces. Their edges are the kernel's
        # fits, ~1e-4 of the size off them: edges only such faces share are written refitted onto
        # the exact offset (as the STEP writer does)
        on_off, on_other = {}, set()
        for f in brep.faces():
            surf = f.surface()
            try:
                ext.surface_cvs(surf)
                is_off = False
            except Exception:
                is_off = True
            for e, _ in [x for L in f.boundary_loops() for x in L]:
                k = e_index(e)
                if k is None:
                    continue
                if is_off:
                    on_off.setdefault(k, surf)
                else:
                    on_other.add(k)

        border_feet = self._border_feet

        def refit(e, surf):
            """The edge as a cubic through its points carried onto the exact surface, to 1e-7 of the size."""
            t0, t1 = e.parameter_range()
            loc = 1e-7 * size
            for m in (32, 64, 128, 256, 512):
                F = border_feet(surf, e, np.linspace(t0, t1, 2 * m + 1), size)
                Q = np.array([surf.evaluate(*uv) for uv in F], float)
                dg, P, U = _interp_cubic(Q[::2])
                # each in-between sample's distance from the curve (its foot by Newton from the
                # chord parameter: the chord parameter alone measures sliding along the curve too)
                ch = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q[::2], axis=0), axis=1))]
                tc = ch / ch[-1]
                worst = 0.0
                for i in range(m):
                    q, tt = Q[2 * i + 1], 0.5 * (tc[i] + tc[i + 1])
                    for _ in range(4):
                        c = _eval_cubic(P, U, tt)
                        h = 1e-7
                        dc = (_eval_cubic(P, U, min(tt + h, 1.0)) - _eval_cubic(P, U, max(tt - h, 0.0))) / \
                            (min(tt + h, 1.0) - max(tt - h, 0.0))
                        tt = min(max(tt - float((c - q) @ dc) / max(float(dc @ dc), 1e-300), tc[i]), tc[i + 1])
                    worst = max(worst, float(np.linalg.norm(_eval_cubic(P, U, tt) - q)))
                if worst <= 0.5 * loc:
                    break
            return int(dg), np.array([X(p) for p in P], float), [float(u) for u in U], None

        def edge_data(e):
            """(deg, P (file), U, W or None) of the edge's exact curve, start to end."""
            k = e_index(e)
            if k is not None and k in on_off and k not in on_other:
                try:
                    return refit(e, on_off[k])
                except Exception:
                    pass
            d = ext.curve_cvs(_edge_curve(e))
            P = np.array([X(p) for p in d["points"]], float)
            W = list(d["weights"]) if d.get("weights") else None
            return int(d["degree"]), P, [float(u) for u in d["knots"]], W

        def reversed_data(c):
            deg, P, U, W = c
            return deg, P[::-1], _rev_knots(U), (list(reversed(W)) if W else None)

        e_cache = {}

        def edge_curve(e):
            k = e_index(e)
            k = ("e", k) if k is not None else ("o", id(e))
            if k not in e_cache:
                e_cache[k] = edge_data(e)
            return e_cache[k]

        # solids: the vertex list and edge list, one each for the body
        v_list, v_ids, e_list, e_ids = [], {}, [], {}

        def vertex_no(v, p):
            i = v_index(v) if v is not None else None
            k = ("v", i) if i is not None else ("p",) + tuple(np.round(np.asarray(p, float) / size, 9))
            if k not in v_ids:
                q = p
                if i is not None:
                    try:
                        q = _vpt(all_v[i])
                    except Exception:
                        q = p
                v_list.append(X(q))
                v_ids[k] = len(v_list)
            return v_ids[k]

        faces_out = []
        for f in brep.faces():
            surf = f.surface()
            off = None
            try:
                d = ext.surface_cvs(surf)
            except Exception:
                d = None
                off = _offset_basis(obj, surf, 1e-7 * size)
                if off is None:
                    raise ValueError(f"{obj.name}: a face on a surface with no CV net (not an offset of one)")
            # the face's outward side against the surface's su x sv
            flip = False
            try:
                uv = _foot(surf, np.array(f.interior_point(), float))
                n_out = np.array(f.outward_normal_at_uv(*uv), float)
                uvo = _off_degenerate(surf, uv)
                _, su, sv = surf.derivatives(*uvo)
                flip = float(np.cross(su, sv) @ n_out) < 0
            except Exception:
                pass
            # under a mirroring placement su x sv turns round in the file: flip once more
            flip_file = flip != mirrored
            (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
            if off is not None:
                Eb, dist = off
                db = ext.surface_cvs(Eb.surf)
                self.stats["offsets"] += 1
                if self.offsets == "EXACT":
                    base = self.surface128(db, flip_file, X, ST_DEPENDENT)
                    s = float(np.linalg.norm(A, 2))
                    # the offset of the u-reversed basis runs along the reversed normal
                    dd = (-dist if flip_file != mirrored else dist) * s
                    srf = self.w.add(140, [0.0, 0.0, 0.0, float(dd), base], 0, ST_DEPENDENT)
                else:
                    # a B-spline fitted to the exact offset over the same (u, v): read everywhere
                    fit, dev = self._fit_offset(Eb, dist, db, self.OFFSET_FIT_REL * size)
                    srf = self.surface128(fit, flip_file, X, ST_DEPENDENT)
                    self.stats["offsets_fitted"] += 1
                    self.stats["offset_fit_dev"] = max(self.stats["offset_fit_dev"],
                                                       dev * float(np.linalg.norm(A, 2)))
            else:
                srf = self.surface128(d, flip_file, X, ST_DEPENDENT)

            outer_ids = {e_index(e) for e, _ in f.boundary_outer_loop()}
            loops = []
            for loop in f.boundary_loops():
                items = []
                for e, fwd in loop:
                    degen = e.length() <= 1e-9 * size
                    items.append((e, bool(fwd), degen))
                is_outer = {e_index(e) for e, _, _ in items} == outer_ids
                if flip_file:     # the surface turned round: the loop runs the other way round it
                    items = [(e, not fwd, dg) for e, fwd, dg in reversed(items)]
                loops.append((is_outer, items))
            loops.sort(key=lambda L: not L[0])            # the outer loop first

            # UV curves of each loop (None where they couldn't be fitted closely)
            uvs = None
            if self.uv_curves and not as_solid:     # solids: loops of 3D edges only, as readers take them
                try:
                    self._on_surface = off is not None    # offset faces: trims onto the exact surface
                    self._size = size
                    uvs = self._uv_loops(surf, loops, edge_curve, reversed_data, X, flip_file, (u0, u1), (v0, v1), size,
                                         xsize)
                except Exception:
                    uvs = None
            if self.uv_curves and not as_solid:
                self.stats["uv_missing" if uvs is None else "uv_faces"] += 1

            if as_solid:
                faces_out.append(self._face510(srf, loops, uvs, edge_curve, vertex_no, e_list, e_ids, e_index, size))
            else:
                self._face144(srf, loops, uvs, edge_curve, reversed_data, label, xsize)
            self.stats["faces"] += 1

        self.stats["bodies"] += 1
        self.stats["edges"] += len(e_list) if as_solid else len(e_cache)
        if as_solid:
            vl_params = [len(v_list)] + [float(c) for p in v_list for c in p]
            vl = self.w.add(502, vl_params, 1, ST_DEPENDENT)
            el_params = [len(e_list)]
            for curve_de, sv, tv in e_list:
                el_params += [curve_de, vl, sv, vl, tv]
            el = self.w.add(504, el_params, 1, ST_DEPENDENT)
            for ent in self.w.ents:                     # the loops' placeholders -> this body's lists
                if ent.etype == 508 and ent.params and ent.params[-1] == "__lists__":
                    ent.params.pop()
                    ent.params = [el if p == "__EL__" else vl if p == "__VL__" else p for p in ent.params]
            shell_params = [len(faces_out)]
            for fde in faces_out:
                shell_params += [fde, 1]
            shell = self.w.add(514, shell_params, 1, ST_DEPENDENT)
            self.w.add(186, [shell, 1, 0] + self._extra, 0, ST_INDEPENDENT, label)
            self.stats["solids"] += 1
            return "solid"
        if solid:
            self.stats["solids"] += 1
        else:
            self.stats["sheets"] += 1
        return "solid" if solid else "sheet"

    # -- offset faces as B-splines -----------------------------------------
    OFFSET_FIT_REL = 1e-7        # fitted offset surfaces: within this of the body's size of the exact offset
    OFFSET_FIT_SPANS = 96        # most spans per direction

    @staticmethod
    def _offset_grid(Eb, dist, us, vs):
        """The exact offset (basis + dist x unit normal) on the grid us x vs."""
        D = Eb.grid(us, vs, 1)
        N = np.cross(D[1, 0], D[0, 1])
        return D[0, 0] + dist * N / np.maximum(np.linalg.norm(N, axis=-1), 1e-300)[..., None]

    def _fit_offset(self, Eb, dist, db, tol):
        """(surface dict as ext.surface_cvs gives it, deviation) of a
        non-rational B-spline within tol of the exact offset, over the
        basis' own domain (so the face's UV trims carry over). Degree at least
        3, the basis' knots one multiplicity up (an offset is one order less
        smooth across them); every span that misses is split in two until it
        fits."""
        from .kernel.classa import basis

        def start(U, pb):
            U = [float(x) for x in U]
            p = max(3, pb)
            a, b = U[pb], U[len(U) - pb - 1]
            br = []                                   # [break, multiplicity]
            for x in U[pb + 1:len(U) - pb - 1]:
                if br and abs(x - br[-1][0]) <= 1e-12 * (b - a):
                    br[-1][1] += 1
                else:
                    br.append([x, 1])
            return [p, a, b, [[x, min(p, p - pb + m + 1)] for x, m in br]]

        def knots(p, a, b, br):
            return [a] * (p + 1) + [x for x, m in br for _ in range(m)] + [b] * (p + 1)

        def ends(a, b, br):
            return [a] + [x for x, _ in br] + [b]

        def samples(a, b, br, k=7):
            e = ends(a, b, br)
            return np.unique(np.concatenate([np.linspace(e[i], e[i + 1], k) for i in range(len(e) - 1)]))

        dirs = [start(db["knots_u"], int(db["degree_u"])), start(db["knots_v"], int(db["degree_v"]))]
        best = None
        for _ in range(10):
            (pu, au, bu, bru), (pv, av, bv, brv) = dirs
            Uu, Uv = knots(pu, au, bu, bru), knots(pv, av, bv, brv)
            su, sv = samples(au, bu, bru), samples(av, bv, brv)
            G = self._offset_grid(Eb, dist, su, sv)
            Bu, Bv = basis(Uu, pu, su), basis(Uv, pv, sv)
            # least squares, one direction then the other (the tensor product's own solution)
            X = np.linalg.lstsq(Bu, G.reshape(len(su), -1), rcond=None)[0].reshape(-1, len(sv), 3)
            P = np.linalg.lstsq(Bv, X.transpose(1, 0, 2).reshape(len(sv), -1), rcond=None)[0]
            P = P.reshape(Bv.shape[1], Bu.shape[1], 3).transpose(1, 0, 2)
            # checked halfway between the samples too, in both directions
            tu = np.sort(np.r_[su, 0.5 * (su[:-1] + su[1:])])
            tv = np.sort(np.r_[sv, 0.5 * (sv[:-1] + sv[1:])])
            F = np.einsum("ia,abk,jb->ijk", basis(Uu, pu, tu), P, basis(Uv, pv, tv))
            E = np.linalg.norm(F - self._offset_grid(Eb, dist, tu, tv), axis=-1)
            dev = float(E.max())
            if best is None or dev < best[0]:
                best = (dev, P, Uu, Uv, pu, pv)
            if dev <= tol:
                break
            grew = False
            for d, (t_, err) in enumerate(((tu, E.max(axis=1)), (tv, E.max(axis=0)))):
                p, a, b, br = dirs[d]
                e = ends(a, b, br)
                if len(e) - 1 >= self.OFFSET_FIT_SPANS:
                    continue
                new = []
                for i in range(len(e) - 1):
                    inside = (t_ >= e[i]) & (t_ <= e[i + 1])
                    if inside.any() and err[inside].max() > tol:
                        new.append([0.5 * (e[i] + e[i + 1]), 1])
                if new:
                    dirs[d][3] = sorted(br + new)
                    grew = True
            if not grew:
                break
        dev, P, Uu, Uv, pu, pv = best
        nu, nv = P.shape[0], P.shape[1]
        return {"degree_u": pu, "degree_v": pv, "count_u": nu, "count_v": nv, "knots_u": Uu, "knots_v": Uv,
                "points": [tuple(P[i, j]) for i in range(nu) for j in range(nv)], "weights": None}, dev

    # -- faces -------------------------------------------------------------
    def _face144(self, srf, loops, uvs, edge_curve, reversed_data, label, xsize):
        bounds = []
        for li, (is_outer, items) in enumerate(loops):
            comps = []
            for e, fwd, degen in items:
                if degen:
                    continue
                c = edge_curve(e)
                c = c if fwd else reversed_data(c)
                comps.append(self.curve126(*c, status=ST_DEPENDENT, planar_tol=1e-9 * xsize))
            if not comps:
                continue
            cm = comps[0] if len(comps) == 1 else self.w.add(102, [len(comps)] + comps, 0, ST_DEPENDENT)
            bp, pref = 0, 2
            if uvs is not None:
                pc = []
                for c in uvs["loops"][li]:
                    deg, P, U = c[:3]
                    pc.append(self.curve126(deg, P, U, c[3] if len(c) > 3 else None, status=ST_DEPENDENT_2D,
                                            dim2=True))
                if pc:
                    bp = pc[0] if len(pc) == 1 else self.w.add(102, [len(pc)] + pc, 0, ST_DEPENDENT_2D)
                    pref = 2
            bounds.append((is_outer, self.w.add(142, [1 if bp else 0, srf, bp, cm, pref], 0, ST_DEPENDENT)))
        outer = [b for o, b in bounds if o]
        inner = [b for o, b in bounds if not o]
        if not outer:
            if not inner:
                self.w.add(144, [srf, 0, 0, 0] + self._extra, 0, ST_INDEPENDENT, label)
                return
            outer, inner = inner[:1], inner[1:]
        self.w.add(144, [srf, 1, len(inner), outer[0]] + inner + self._extra, 0, ST_INDEPENDENT, label)

    def _face510(self, srf, loops, uvs, edge_curve, vertex_no, e_list, e_ids, e_index, size):
        loop_des = []
        for li, (is_outer, items) in enumerate(loops):
            params = []
            n = 0
            uv_l = uvs["loops"][li] if uvs is not None else None
            uv_by_item = uvs["by_item"][li] if uvs is not None else None
            for k, (e, fwd, degen) in enumerate(items):
                if degen:
                    continue
                ki = e_index(e)
                key = ("e", ki) if ki is not None else ("o", id(e))
                if key not in e_ids:
                    deg, P, U, W = edge_curve(e)
                    cde = self.curve126(deg, P, U, W, status=ST_DEPENDENT, planar_tol=1e-9 * size)
                    t0, t1 = e.parameter_range()
                    try:
                        sv, ev = e.start_vertex(), e.end_vertex()
                        a = np.asarray(_vpt(sv), float)
                        if np.linalg.norm(a - np.asarray(e.point_at(t0), float)) > \
                                np.linalg.norm(a - np.asarray(e.point_at(t1), float)) + 1e-12:
                            sv, ev = ev, sv
                    except Exception:
                        sv = ev = None
                    e_list.append((cde, vertex_no(sv, e.point_at(t0)), vertex_no(ev, e.point_at(t1))))
                    e_ids[key] = len(e_list)
                params += [0, "__EL__", e_ids[key], 1 if fwd else 0]
                j = uv_by_item[k] if uv_by_item is not None else None
                if j is not None:
                    # as readers expect it: along the edge's curve, over that curve's parameter range
                    deg, P, U = uv_l[j][:3]
                    W = uv_l[j][3] if len(uv_l[j]) > 3 else None
                    if not fwd:
                        P, U, W = np.asarray(P)[::-1], _rev_knots(U), (list(reversed(W)) if W else None)
                    edg, _, EU, _ = edge_curve(e)
                    a, b = EU[edg], EU[len(EU) - edg - 1]
                    U = [a + (b - a) * u for u in U]
                    params += [1, 0, self.curve126(deg, P, U, W, status=ST_DEPENDENT_2D, dim2=True)]
                else:
                    params += [0]
                n += 1
            if not n:
                continue
            loop_des.append(self.w.add(508, [n] + params + ["__lists__"], 1, ST_DEPENDENT))
        return self.w.add(510, [srf, len(loop_des), 1] + loop_des, 1, ST_DEPENDENT)

    # -- UV curves ---------------------------------------------------------
    def _uv_loops(self, surf, loops, edge_curve, reversed_data, X, flip, udom, vdom, size, xsize):
        """For every loop the UV curves of its edges in loop order (each
        (degree, 2D CVs, knots)), in the written surface's (u, v) (u reversed
        when the surface is): {"loops": [[curve...]], "by_item": [[index
        into the loop's curves, or None, per loop item]]}. A loop's curves
        join end to end: where it passes a pole, a straight UV line closes
        the gap. None when any edge's UV curve misses its edge by more than
        UV_GIVE_UP of the body's size."""
        from .square import _foot
        (u0, u1), (v0, v1) = udom, vdom
        pu, pv = u1 - u0, v1 - v0
        tol = self.UV_REL * size
        give_up = self.UV_GIVE_UP * size

        def S(u, v):
            u = min(max(float(u), u0), u1)
            v = min(max(float(v), v0), v1)
            return np.array(surf.evaluate(u, v), float)

        # closed directions: the surface meets itself across that border
        probes = np.linspace(0.1, 0.9, 5)
        closed_u = all(np.linalg.norm(S(u0, v0 + s * pv) - S(u1, v0 + s * pv)) <= 1e-7 * size for s in probes)
        closed_v = all(np.linalg.norm(S(u0 + s * pu, v0) - S(u0 + s * pu, v1)) <= 1e-7 * size for s in probes)

        def pole_dir(u, v):
            """0 where su vanishes (u is free there), 1 where sv does, else None."""
            _, su, sv = surf.derivatives(min(max(float(u), u0), u1), min(max(float(v), v0), v1))
            su, sv = np.linalg.norm(su), np.linalg.norm(sv)
            m = max(su, sv)
            if m <= 0:
                return None
            if su < 1e-7 * m:
                return 0
            if sv < 1e-7 * m:
                return 1
            return None

        ctx = (surf, S, _foot, pole_dir, closed_u, closed_v, udom, vdom, not flip)
        affine = self._affine_uv(surf, udom, vdom)
        out_loops, by_item = [], []
        for is_outer, items in loops:
            # the edges' UV samples, the whole loop unwrapped into one chain
            per_edge = []
            for e, fwd, degen in items:
                if degen:
                    per_edge.append(None)
                    continue
                per_edge.append(self._edge_uv_samples(e, fwd, 17, ctx))
            self._unwrap_loop(per_edge, ctx)
            ends = [None if q is None else (q[1][0], q[1][-1]) for q in per_edge]
            curves, idx = [], []
            for k, (e, fwd, degen) in enumerate(items):
                if degen:
                    idx.append(None)
                    continue
                c = self._exact_uv(e, fwd, affine) if affine is not None else None
                if c is None:
                    c = self._fit_edge_uv(e, fwd, ends[k], ctx, tol, give_up)
                if c is None:
                    return None
                idx.append(len(curves))
                curves.append(c)
            # join the curves end to end (a pole between two edges: a straight UV line)
            # (ends a hair apart -- one vertex projected twice -- are snapped together)
            snap = 1e-7 * (pu + pv)
            curves = [(c[0], np.array(c[1], float)) + tuple(c[2:]) for c in curves]
            for j in range(len(curves)):
                c, nx = curves[j], curves[(j + 1) % len(curves)]
                if np.linalg.norm(c[1][-1] - nx[1][0]) <= snap:
                    nx[1][0] = c[1][-1]
            joined, jidx = [], []
            for j, c in enumerate(curves):
                if joined:
                    a = joined[-1][1][-1]
                    b = c[1][0]
                    if np.linalg.norm(a - b) > snap:
                        joined.append((1, np.array([a, b]), [0.0, 0.0, 1.0, 1.0]))
                jidx.append(len(joined))
                joined.append(c)
            if joined:
                a, b = joined[-1][1][-1], joined[0][1][0]
                if np.linalg.norm(a - b) > snap:
                    joined.append((1, np.array([a, b]), [0.0, 0.0, 1.0, 1.0]))
            idx = [None if i is None else jidx[i] for i in idx]
            if flip:
                joined = [(c[0], np.column_stack([u0 + u1 - c[1][:, 0], c[1][:, 1]])) + tuple(c[2:]) for c in joined]
            out_loops.append(joined)
            by_item.append(idx)
        return {"loops": out_loops, "by_item": by_item}

    @staticmethod
    def _affine_uv(surf, udom, vdom):
        """(origin, 3x2 matrix inverse) when the surface is a flat bilinear
        parallelogram, (u, v) then an affine function of the point; else None."""
        from .kernel import load
        try:
            d = load().blender_ext.surface_cvs(surf)
        except Exception:
            return None
        if (int(d["degree_u"]), int(d["degree_v"]), int(d["count_u"]), int(d["count_v"])) != (1, 1, 2, 2):
            return None
        if d.get("weights") and max(abs(w - 1.0) for w in d["weights"]) > 1e-12:
            return None
        P = np.array(d["points"], float).reshape(2, 2, 3)
        a, b = P[1, 0] - P[0, 0], P[0, 1] - P[0, 0]
        s = max(np.linalg.norm(a), np.linalg.norm(b))
        if np.linalg.norm(P[1, 1] - P[1, 0] - b) > 1e-12 * s or np.linalg.norm(np.cross(a, b)) < 1e-9 * s * s:
            return None
        Ku, Kv = [float(x) for x in d["knots_u"]], [float(x) for x in d["knots_v"]]
        (u0, u1), (v0, v1) = (Ku[1], Ku[2]), (Kv[1], Kv[2])
        J = np.column_stack([a / (u1 - u0), b / (v1 - v0)])       # d point / d(u, v)
        return P[0, 0], np.linalg.pinv(J), np.array([u0, v0])

    @staticmethod
    def _exact_uv(e, fwd, affine):
        """The edge's exact curve carried into (u, v) by the affine map (its CVs
        mapped, knots and weights kept), parameterised 0 to 1 in loop direction."""
        from .kernel import load
        from .square import _edge_curve
        try:
            d = load().blender_ext.curve_cvs(_edge_curve(e))
        except Exception:
            return None
        o, Ji, w0 = affine
        P = (np.array(d["points"], float) - o) @ Ji.T + w0
        U = [float(u) for u in d["knots"]]
        deg = int(d["degree"])
        W = list(d["weights"]) if d.get("weights") else None
        a, b = U[deg], U[len(U) - deg - 1]
        U = [(u - a) / (b - a) for u in U]
        if not fwd:
            P, U, W = P[::-1], _rev_knots(U), (list(reversed(W)) if W else None)
        return (deg, P, U, W) if W is not None and max(abs(w - 1.0) for w in W) > 1e-12 else (deg, P, U)

    @staticmethod
    def _border_feet(surf, e, ts, size):
        """UV feet of the edge's points at ts on the surface; where all of them
        lie within the kernel's edge fits (1e-3 of the size) of one border of
        the domain, the edge runs along it: put there exactly."""
        from .square import _foot
        F, uv = [], None
        for tt in ts:
            uv = _foot(surf, np.array(e.point_at(float(tt)), float), uv)
            F.append(uv)
        F = np.array(F, float)
        (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
        near = lambda a, b: float(np.linalg.norm(np.subtract(surf.evaluate(*a), surf.evaluate(*b)))) <= 1e-3 * size
        for ax, border in ((0, u0), (0, u1), (1, v0), (1, v1)):
            G = F.copy()
            G[:, ax] = border
            if all(near(f, g) for f, g in zip(F, G)):
                # an end at a corner: there exactly too, so the edges round the corner meet
                # (each snapped in its own direction only, they missed by the kernel's fit error)
                oa = 1 - ax
                for end in (0, -1):
                    for other in ((v0, v1) if oa else (u0, u1)):
                        g = G[end].copy()
                        g[oa] = other
                        if near(g, G[end]):
                            G[end] = g
                            break
                return G
        return F

    def _edge_uv_samples(self, e, fwd, m, ctx):
        """(t values, raw UV feet) of m samples along the edge in loop direction."""
        surf, S, foot, pole_dir, closed_u, closed_v, udom, vdom, ccw = ctx
        t0, t1 = e.parameter_range()
        ts = np.linspace(t0, t1, m)
        if not fwd:
            ts = ts[::-1]
        if self._on_surface:
            return ts, self._border_feet(surf, e, ts, self._size)
        Q, uv = [], None
        for tt in ts:
            uv = foot(surf, np.array(e.point_at(float(tt)), float), uv)
            Q.append(np.array(uv, float))
        return ts, np.array(Q)

    @staticmethod
    def _seam_side(Q, ctx):
        """Q with every coordinate that runs along a closed border set to the
        side the loop's direction puts it on (a counter-clockwise loop runs
        down the u = u0 border and up u = u1, right along v = v0 and left
        along v = v1). Returns (Q, which coordinates were decided)."""
        surf, S, foot, pole_dir, closed_u, closed_v, udom, vdom, ccw = ctx
        Q = Q.copy()
        fixed = [False, False]
        for ax, closed, (a, b) in ((0, closed_u, udom), (1, closed_v, vdom)):
            if not closed:
                continue
            per = b - a
            other = 1 - ax
            on = [(abs(q[ax] - a) <= 1e-7 * per or abs(q[ax] - b) <= 1e-7 * per or pole_dir(*q) == ax)
                  for q in Q]
            if not all(on) or all(pole_dir(*q) == ax for q in Q):
                continue
            run = Q[-1, other] - Q[0, other]
            if abs(run) <= 1e-12 * (1.0 + abs(Q[0, other])):
                continue
            up = run > 0
            if ax == 0:
                side = b if up == ccw else a
            else:
                side = a if up == ccw else b
            Q[:, ax] = side
            fixed[ax] = True
        return Q, fixed

    def _unwrap_loop(self, per_edge, ctx):
        """Make the loop's UV samples one continuous chain (in place): seam
        edges on their side, poles given their neighbours' free coordinate,
        the rest moved by whole periods to follow on."""
        surf, S, foot, pole_dir, closed_u, closed_v, udom, vdom, ccw = ctx
        (u0, u1), (v0, v1) = udom, vdom
        pu, pv = u1 - u0, v1 - v0
        decided = {}
        for k, pe in enumerate(per_edge):
            if pe is None:
                continue
            Q, fixed = self._seam_side(pe[1], ctx)
            per_edge[k] = (pe[0], Q)
            decided[k] = fixed
        flat = [(k, i) for k, pe in enumerate(per_edge) if pe is not None for i in range(len(pe[1]))]
        if not flat:
            return

        def ambiguous(k, i):
            q = per_edge[k][1][i]
            if pole_dir(*q) is not None:
                return True
            for ax, closed, (a, b) in ((0, closed_u, udom), (1, closed_v, vdom)):
                if closed and not decided[k][ax] and (abs(q[ax] - a) <= 1e-7 * (b - a) or
                                                      abs(q[ax] - b) <= 1e-7 * (b - a)):
                    return True
            return False
        start = next((j for j, (k, i) in enumerate(flat) if not ambiguous(k, i)), 0)
        order = flat[start:] + flat[:start]
        prev = None
        for k, i in order:
            Q = per_edge[k][1]
            q = Q[i].copy()
            pd = pole_dir(*q)
            if pd is not None:
                nb = None
                for j in ((i + 1, i - 1) if i == 0 else (i - 1, i + 1)):
                    if 0 <= j < len(Q) and pole_dir(*Q[j]) is None:
                        nb = Q[j]
                        break
                if nb is not None:
                    q[pd] = nb[pd]
                elif prev is not None:
                    q[pd] = prev[pd]
            for ax, closed, (a, b) in ((0, closed_u, udom), (1, closed_v, vdom)):
                if not closed or prev is None or decided[k][ax]:
                    continue
                per = b - a
                best = q[ax]
                for c in (q[ax] - per, q[ax] + per):
                    if a - 1e-9 * per <= c <= b + 1e-9 * per and abs(c - prev[ax]) < abs(best - prev[ax]):
                        best = c
                q[ax] = best
            Q[i] = q
            prev = q
        # pole samples met before their neighbour was settled: the neighbour's final value
        for pe in per_edge:
            if pe is None:
                continue
            Q = pe[1]
            for i in range(len(Q)):
                pd = pole_dir(*Q[i])
                if pd is None:
                    continue
                j = i + 1 if i + 1 < len(Q) else i - 1
                if 0 <= j < len(Q) and pole_dir(*Q[j]) is None:
                    Q[i][pd] = Q[j][pd]

    def _fit_edge_uv(self, e, fwd, ends, ctx, tol, give_up):
        """(degree, 2D CVs, knots) of the edge's curve in (u, v), parameterised
        as the edge (from 0 to 1 in loop direction), its ends at ends; or None
        when it can't be fitted within give_up."""
        surf, S, foot, pole_dir, closed_u, closed_v, udom, vdom, ccw = ctx
        (u0, u1), (v0, v1) = udom, vdom
        a0, a1 = np.asarray(ends[0], float), np.asarray(ends[1], float)
        t0, t1 = e.parameter_range()
        best = None
        for m in (5, 9, 17, 33, 65, 129, 257):
            ts, Q = self._edge_uv_samples(e, fwd, m, ctx)
            Q, fixed = self._seam_side(Q, ctx)
            prev = a0
            for i in range(len(Q)):
                q = Q[i]
                pd = pole_dir(*q)
                if pd is not None and i > 0:
                    q[pd] = Q[i - 1][pd]
                for ax, closed, (a, b) in ((0, closed_u, udom), (1, closed_v, vdom)):
                    if not closed or fixed[ax]:
                        continue
                    per = b - a
                    bestc = q[ax]
                    for c in (q[ax] - per, q[ax] + per):
                        if a - 1e-9 * per <= c <= b + 1e-9 * per and abs(c - prev[ax]) < abs(bestc - prev[ax]):
                            bestc = c
                    q[ax] = bestc
                prev = q
            Q[0], Q[-1] = a0, a1
            if pole_dir(*Q[0]) is not None and len(Q) > 1:
                pd = pole_dir(*Q[0])
                Q[0][pd] = Q[1][pd]
            if pole_dir(*Q[-1]) is not None and len(Q) > 1:
                pd = pole_dir(*Q[-1])
                Q[-1][pd] = Q[-2][pd]
            s = (ts - ts[0]) / (ts[-1] - ts[0])
            deg = min(3, len(Q) - 1)
            n = len(Q)
            U = [0.0] * (deg + 1) + [float(np.mean(s[j:j + deg])) for j in range(1, n - deg)] + [1.0] * (deg + 1)
            B = geom.interp_matrix(list(s), U, deg, n)
            P = np.linalg.solve(B, Q)
            P[0], P[-1] = a0, a1
            P[:, 0] = np.clip(P[:, 0], u0, u1)                 # inside the domain (the hull holds the curve)
            P[:, 1] = np.clip(P[:, 1], v0, v1)
            # check halfway between the samples, at the edge's own parameter
            sm = 0.5 * (s[:-1] + s[1:])
            tm = ts[0] + sm * (ts[-1] - ts[0])
            err = 0.0
            if self._on_surface:      # the edge as written: carried onto the exact surface
                targets = [S(*f) for f in self._border_feet(surf, e, tm, self._size)]
            else:
                targets = [np.array(e.point_at(float(tt)), float) for tt in tm]
            for si, target in zip(sm, targets):
                q = _eval_bs(P, U, deg, si)
                err = max(err, float(np.linalg.norm(S(q[0], q[1]) - target)))
            if best is None or err < best[0]:
                best = (err, (deg, P, U))
            if err <= tol:
                break
        if best[0] > give_up:
            return None
        return best[1]

    # -- curve objects -----------------------------------------------------
    def curve_object(self, obj):
        M = np.array(geom.world_matrix(obj), dtype=float)
        A, t = M[:3, :3] * self.scale, M[:3, 3] * self.scale
        X = lambda p: A @ np.asarray(p, float)[:3] + t
        n = 0
        for sp in obj.data.splines:
            try:
                deg, P, W, U, closed = spline_nurbs(sp)
            except ValueError:
                continue
            P = np.array([X(p) for p in P])
            size = float(np.linalg.norm(np.ptp(P, axis=0))) or 1.0
            self.curve126(deg, P, U, W, status=ST_INDEPENDENT, label=obj.name[:8], planar_tol=1e-7 * size,
                          extra=self.name_prop(obj.name))
            n += 1
        if n:
            self.stats["wires"] += 1
            self.stats["curves"] += n
        return n

    # -- file --------------------------------------------------------------
    def write(self, path, objects):
        failed = []
        for obj in objects:
            try:
                if obj.type == 'CURVE':
                    self.curve_object(obj)
                else:
                    self.body(obj)
            except Exception as exc:
                failed.append((obj.name, str(exc)))
        now = datetime.datetime.now()
        stamp = now.strftime("%Y%m%d.%H%M%S")
        name = os.path.basename(path)
        res = 1e-6 * max(self.max_coord, 1.0)
        globals_ = [
            "1H,", "1H;", _holl("NURBS Proto"), _holl(name), _holl("NURBS Proto (Blender) - USD BRep kernel"),
            _holl("NURBS Proto IGES 1.0"), "32", "38", "6", "308", "15", _holl(os.path.splitext(name)[0]),
            "1.", str(self.flag), _holl(self.unit_name), "1", _real(1.0), _holl(stamp), _real(res),
            _real(max(self.max_coord, 1.0)), _holl(""), _holl(""), "11", "0", _holl(stamp),
        ]
        text = self.w.text("NURBS Proto IGES export: exact NURBS surfaces and curves.", globals_)
        with open(path, "w", encoding="ascii", newline="\n") as fh:
            fh.write(text)
        self.stats["failed"] = failed
        self.stats["entities"] = len(self.w.ents)
        return self.stats


def export_iges(path, objects, unit="MM", scale=1.0, mode="SURFACES", uv_curves=True, curves=True,
                offsets="FITTED"):
    ex = IgesExporter(scale=scale, unit=unit, mode=mode, uv_curves=uv_curves, offsets=offsets)
    return ex.write(path, [o for o in objects if exportable(o, curves)])


# --------------------------------------------------------------------------
# Blender operator: File > Export > IGES (.igs)
# --------------------------------------------------------------------------

import bpy  # noqa: E402
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty  # noqa: E402
from bpy_extras.io_utils import ExportHelper  # noqa: E402


class NPROTO_OT_export_iges(bpy.types.Operator, ExportHelper):
    """Export NURBS objects as IGES 5.3: exact B-spline surfaces and curves, each face a trimmed surface
    (or closed bodies as IGES solids), curve objects as B-spline curves"""
    bl_idname = "nproto.export_iges"
    bl_label = "Export IGES"
    bl_options = {'PRESET'}

    filename_ext = ".igs"
    filter_glob: StringProperty(default="*.igs;*.iges", options={'HIDDEN'})
    use_selection: BoolProperty(name="Selection Only", default=True)
    unit: EnumProperty(name="Unit", items=[("MM", "Millimetres", ""), ("CM", "Centimetres", ""),
                                           ("M", "Metres", ""), ("IN", "Inches", "")], default="MM",
                       description="Length unit of the file; Blender units are taken as metres")
    global_scale: FloatProperty(name="Scale", default=1.0, min=1e-6, soft_max=1000.0)
    mode: EnumProperty(
        name="Write As", default="SURFACES",
        items=[("SURFACES", "Trimmed Surfaces", "Every face a trimmed surface (type 144), as most programs "
                                               "read and write IGES; the receiving program joins them"),
               ("SOLIDS", "Solids (MSBO)", "Closed bodies as IGES 5.3 solids (type 186) with shared edges; "
                                           "open bodies as trimmed surfaces")])
    uv_curves: BoolProperty(name="UV Trim Curves", default=True,
                            description="Also write each trim loop in the surface's own (u, v) parameters, as most "
                                        "programs expect; the exact 3D trim curves are always written")
    curves: BoolProperty(name="Curves", default=True,
                         description="Also write curve objects (sketches, guide curves) as exact B-spline curves")
    offsets: EnumProperty(
        name="Offsets", default="FITTED",
        items=[("FITTED", "Fitted B-Spline", "Offset faces as B-spline surfaces (type 128) fitted to the exact "
                                             "offset within 1e-7 of the body's size: read by every program"),
               ("EXACT", "Exact Offset", "Offset faces as exact offset surfaces (type 140) of their basis surface; "
                                         "not every program reads type 140")],
        description="How faces made by Offset (no CV net of their own) are written")

    def execute(self, context):
        sc = context.scene.unit_settings.scale_length or 1.0
        objs = context.selected_objects if self.use_selection else context.scene.objects
        objs = [o for o in objs if exportable(o, self.curves) and o.visible_get()]
        from . import history
        history.finish_now()                    # rebuilds put off during a live edit: export what they give
        if not objs:
            self.report({'WARNING'}, "No NURBS objects to export" + (" or curves" if self.curves else ""))
            return {'CANCELLED'}
        if context.mode != 'OBJECT' and any(o.type == 'CURVE' for o in objs):
            context.view_layer.update()
            for o in context.objects_in_mode:
                o.update_from_editmode()
        stats = export_iges(self.filepath, objs, unit=self.unit, scale=self.global_scale * sc, mode=self.mode,
                            uv_curves=self.uv_curves, curves=self.curves, offsets=self.offsets)
        msg = f"IGES: {stats['bodies']} bodies, {stats['faces']} faces"
        if self.mode == "SOLIDS":
            msg += f" ({stats['solids']} solid)"
        if stats["wires"]:
            msg += f", {stats['curves']} curves from {stats['wires']} curve objects"
        if self.uv_curves and stats["uv_missing"]:
            msg += f"; {stats['uv_missing']} faces without UV trim curves (3D trims only)"
        if stats.get("failed"):
            msg += f"; skipped: {', '.join(n for n, _ in stats['failed'])}"
            self.report({'WARNING'}, msg)
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


def menu_export(self, context):
    self.layout.operator(NPROTO_OT_export_iges.bl_idname, text="IGES (.igs)")


classes = (NPROTO_OT_export_iges,)


def register():
    bpy.types.TOPBAR_MT_file_export.append(menu_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_export)
