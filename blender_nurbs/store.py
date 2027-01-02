"""Per-object storage of exact kernel geometry + its Blender display mesh.

A NURBS object is a regular mesh object (the tessellation) carrying:
  obj["nproto_brep"]   kernel Brep in SMLib ASCII format (the truth, local space)
  obj["nproto_rev"]    revision counter, bumps on every rebuild (cache key)
  obj["nproto_disp"]   JSON: edge polylines + CV nets for the overlay
  obj["nproto_hist"]   JSON construction history (op + params), optional
  obj["nproto_in_<i>"] ID pointers to the history inputs
"""

import collections
import hashlib
import json
import math
import random
import os
import tempfile
import time

import bpy
import numpy as np

from .kernel import load as _load_kernel
from .kernel.polymesh import mesh_arrays

PROP_BREP = "nproto_brep"
PROP_REV = "nproto_rev"
PROP_DISP = "nproto_disp"

_cache = {}  # obj.session_uid -> (rev, Brep)
_disp_cache = {}  # obj.session_uid -> (rev, dict)


# What a live rebuild left unfinished on an object (history.py finishes it once things settle). Kept on the
# object, so an undo step or an autosave that holds such a state is finished after it is loaded.
PROP_WAITS = "nproto_waits"
W_STALE = 1         # its rebuild was put off: the B-rep is the last finished one
W_PREVIEW = 2       # its mesh is a preview (a SubD body without its steps), not its B-rep's
W_DRAFT = 4         # its mesh is the coarser draft
W_G1 = 8            # a G2 SubD body built G1 while its cage is edited
PREVIEWS = {}       # object session_uid -> {"edges", "nets", "shared"} of the preview shown (as display() gives)


def waits(obj, bit=0xff):
    return int(obj.get(PROP_WAITS, 0)) & bit


def set_waits(obj, bit, on=True):
    """Set / clear a W_ flag (the property is gone when none is left)."""
    old = int(obj.get(PROP_WAITS, 0))
    new = old | bit if on else old & ~bit
    if bit & W_PREVIEW and not on:
        PREVIEWS.pop(obj.session_uid, None)
    if new != old:
        if new:
            obj[PROP_WAITS] = new
        else:
            del obj[PROP_WAITS]


def _k():
    sm = _load_kernel()
    if sm is None:
        raise RuntimeError("USD BRep kernel not loaded")
    return sm, sm.blender_ext


def is_nurbs(obj):
    return obj is not None and obj.type == 'MESH' and PROP_BREP in obj


# --------------------------------------------------------------------------
# Brep (de)serialisation
# --------------------------------------------------------------------------

def brep_to_text(brep):
    fd, path = tempfile.mkstemp(suffix=".sm")
    os.close(fd)
    try:
        brep.write_to_file(path, ascii=True)
        with open(path, "r") as f:
            return f.read()
    finally:
        os.remove(path)


def brep_from_text(text):
    sm, _ = _k()
    fd, path = tempfile.mkstemp(suffix=".sm")
    with os.fdopen(fd, "w", newline="\n") as f:      # the same bytes on Windows (no \r added)
        f.write(text)
    try:
        # keep B-splines exactly as written: the stock reader turns e.g. a flat
        # cubic surface into a degree-1 analytic plane (losing its CVs)
        exact = getattr(sm.blender_ext, "read_brep_exact", None)
        return exact(path) if exact else sm.Brep.read_from_file(path, ascii=True)
    finally:
        os.remove(path)


def _new_rev(obj):
    """A fresh revision token for the caches. Random rather than a counter: undo
    restores an older counter value, and a later edit would count up to a value
    the caches already hold for different geometry (stale edges / brep)."""
    old = obj.get(PROP_REV, 0)
    while True:
        r = random.randrange(1, 2 ** 31 - 1)
        if r != old:
            return r


def get_brep(obj):
    rev = obj.get(PROP_REV, 0)
    hit = _cache.get(obj.session_uid)
    if hit and hit[0] == rev:
        return hit[1]
    brep = brep_from_text(obj[PROP_BREP])
    _cache[obj.session_uid] = (rev, brep)
    return brep


def get_surfaces(obj):
    return [f.surface() for f in get_brep(obj).faces()]


def fresh_surfaces(obj):
    """Uncached copies, for kernel ops that may adopt or modify their input."""
    return [f.surface() for f in brep_from_text(obj[PROP_BREP]).faces()]


PROP_NATURAL = "nproto_natural"   # 1 = one untrimmed face (iso boundaries are its edges)
PROP_UNTRIM = "nproto_untrimmed"  # brep text before the first trim (for Untrim)
PROP_SKETCH_N = "nproto_sketch_n"  # curve: normal (local) of the plane the Line / CV Curve tool drew it on


def is_natural(obj):
    if PROP_NATURAL in obj:
        return bool(obj[PROP_NATURAL])
    return _infer_natural(obj)  # objects made before the flag existed


def _infer_natural(obj):
    """One face whose boundary runs only along the surface's iso boundaries."""
    try:
        brep = get_brep(obj)
        if brep.face_count() != 1:
            return False
        face = brep.faces()[0]
        surf = face.surface()
        (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
        iso = []
        for k in range(33):
            t = k / 32
            iso += [surf.evaluate(u0, v0 + (v1 - v0) * t), surf.evaluate(u1, v0 + (v1 - v0) * t),
                    surf.evaluate(u0 + (u1 - u0) * t, v0), surf.evaluate(u0 + (u1 - u0) * t, v1)]
        iso = np.array(iso)
        size = float(np.linalg.norm(iso.max(axis=0) - iso.min(axis=0))) or 1.0
        for e in face.edges():
            t0, t1 = e.parameter_range()
            for k in (0.25, 0.5, 0.75):
                p = np.array(e.point_at(t0 + (t1 - t0) * k))
                if np.min(np.linalg.norm(iso - p, axis=1)) > 0.02 * size:
                    return False
        return True
    except Exception:
        return False


def set_imported(obj, text, detail):
    """The geometry of a new object, its mesh and the overlay's data to follow (importmesh). detail: PROP_DETAIL. The B-rep itself is read back when something first asks for it (get_brep)."""
    obj[PROP_BREP] = text
    obj[PROP_NATURAL] = 0
    obj[PROP_REV] = _new_rev(obj)
    set_detail(obj, detail)


def set_geometry_text(obj, text, context=None, keep_untrimmed=True, detail=1.0, size=None, like=(), mesh=None):
    """Replace an object's B-rep with kernel ASCII (e.g. a worker result). detail: see PROP_DETAIL (any other change
    of the geometry gives the body its own full detail back). size: what the mesh tolerances are relative to, when not
    the B-rep's own size (mesh_detail). like: objects whose faces the new shape may hold unchanged, besides obj's own:
    their mesh is kept (meshkeep). mesh: the meshkeep.Body it has, if known."""
    from . import meshkeep
    keeps = mesh is None and not DRAFT[0] and "nproto_tex" not in obj.keys()
    srcs = []
    if keeps:
        try:
            srcs = meshkeep.sources([o for o in (obj, *like) if PROP_BREP in o], obj.matrix_world)
        except Exception as exc:
            print("NURBS kept mesh:", exc)
    if keep_untrimmed and PROP_UNTRIM not in obj and PROP_BREP in obj:
        obj[PROP_UNTRIM] = obj[PROP_BREP]
        obj[PROP_UNTRIM + "_natural"] = obj.get(PROP_NATURAL, 0)
    brep = brep_from_text(text)
    obj[PROP_BREP] = text
    obj[PROP_NATURAL] = 0
    obj[PROP_REV] = _new_rev(obj)
    obj[PROP_DISP] = json.dumps(_display_data(brep))
    _cache[obj.session_uid] = (obj[PROP_REV], brep)
    own = _diag(brep) if size else 0.0
    set_detail(obj, detail, size / own if own > 0.0 else None)
    if srcs:
        try:
            mesh = meshkeep.reuse(brep, body_settings(obj, context), srcs)
        except Exception as exc:
            print("NURBS kept mesh:", exc)
    if mesh is not None:
        meshkeep.write(obj, mesh)
    else:
        write_mesh(obj, brep, context)


# --------------------------------------------------------------------------
# Building / updating objects
# --------------------------------------------------------------------------

def _axis_angle(R):
    """(unit axis, angle in degrees) of a 3x3 rotation matrix (float64)."""
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    ang = math.acos(c)
    if ang < 1e-15:
        return (0.0, 0.0, 1.0), 0.0
    if math.pi - ang > 1e-6:
        a = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    else:                                   # (about 180 degrees: the axis is R's eigenvector for 1)
        w, v = np.linalg.eigh((R + R.T) / 2.0)
        a = v[:, int(np.argmax(w))]
    return tuple(a / np.linalg.norm(a)), math.degrees(ang)


def transform(target, A):
    """Move a kernel Brep / Surface / Curve by the affine 4x4 A (in place;
    exact: scale, rotation, translation of the CVs). A shear (a non-uniform
    scale on a turned frame) is refused."""
    sm, _ = _k()
    A = np.asarray(A, float)
    if np.abs(A - np.eye(4)).max() <= 1e-14:
        return target
    L, loc = A[:3, :3], A[:3, 3]
    if np.abs(A[3] - (0.0, 0.0, 0.0, 1.0)).max() > 1e-12:
        raise ValueError("not an affine transform")
    scl = np.linalg.norm(L, axis=0)
    if np.linalg.det(L) < 0.0:
        scl[0] = -scl[0]                     # a mirror: in the scale
    if np.any(np.abs(scl) < 1e-12):
        raise ValueError("a zero scale")
    R = L / scl
    m = np.abs(scl)
    if m.max() - m.min() <= UNIFORM_SCALE_TOL * m.max():
        # uniform but for float32 noise (Blender's 1.5 turned is 1.49999997,
        # 1.50000001, 1.50000001): scale exactly uniformly -- the kernel turns
        # every analytic curve / surface (lines, cones) into NURBS for a
        # non-uniform scale, and refuses that while a Python handle is live at
        # the address of one of them (see moved_copy)
        scl = np.copysign(np.full(3, float(m.mean())), scl)
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-5:      # (Blender's matrices are float32)
        raise ValueError("a shear can't be applied exactly")
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt                               # the nearest exact rotation
    if np.abs(scl - 1.0).max() > 1e-14:
        sm.scale(target, tuple(float(x) for x in scl))
    axis, angle = _axis_angle(R)
    if abs(angle) > 1e-13:
        sm.rotate(target, (0.0, 0.0, 0.0), axis, angle)
    if np.abs(loc).max() > 0.0:
        sm.translate(target, tuple(float(x) for x in loc))
    return target


UNIFORM_SCALE_TOL = 1e-6   # relative spread of the axis scales still taken as one uniform scale


def moved_copy(brep, A):
    """A copy of the kernel Brep moved by the affine 4x4 A (see transform);
    brep itself stays as it is.

    A scale the kernel must turn analytic geometry into NURBS for (a non-
    uniform or mirrored one) is refused while a Python Curve / Surface handle
    is registered at the address of any geometry it would replace. On a fresh
    copy no handle can be ours, but pybind11 finds handles by address only: a
    handle whose geometry a kernel call consumed and freed, still held in a
    list (the upstream sm.trim_surface_with_3d_curves drops a duplicate seam
    line), matches whatever new curve lands on that memory. Such a copy is
    kept (so its memory stays taken) and the copy made again, elsewhere."""
    held = []
    for _ in range(4):
        b = brep.copy()
        try:
            return transform(b, A)
        except RuntimeError as exc:
            if "borrowed Python handle" not in str(exc):
                raise
            held.append(b)       # refused before any change; its addresses stay taken
            err = exc
    raise err


def to_brep(geom):
    """Accept a kernel Surface or Brep."""
    sm, ext = _k()
    if isinstance(geom, sm.Brep):
        return geom
    return ext.brep_from_surface(geom)


def tess_settings(context=None):
    scn = (context or bpy.context).scene
    s = getattr(scn, "nproto_settings", None)
    if s is None:
        return 0.0005, 5.0
    return s.chord_tolerance, s.angle_tolerance


def edge_angle_setting(context=None):
    scn = (context or bpy.context).scene
    s = getattr(scn, "nproto_settings", None)
    return float(getattr(s, "edge_angle_tolerance", 2.0)) if s is not None else 2.0


def max_edge_setting(context=None):
    scn = (context or bpy.context).scene
    s = getattr(scn, "nproto_settings", None)
    return float(getattr(s, "max_edge_rel", 1.0 / 30.0)) if s is not None else 1.0 / 30.0


def _split_knots(P, W, U, p, k, tol):
    """Split CV rows (axis 0 of P / W) of a clamped direction at its C0 knot k
    (multiplicity p): (left, right) as (P, W, knots), exactly the same shape."""
    s = next(i for i, x in enumerate(U) if abs(x - k) <= tol)
    m = sum(1 for x in U if abs(x - k) <= tol)
    b = s - 1                                   # the CV the curve passes through at k
    left = (P[:b + 1], W[:b + 1], list(U[:s]) + [k] * (p + 1))
    right = (P[b:], W[b:], [k] * (p + 1) + list(U[s + m:]))
    return left, right


def _crease_pieces(surf, angle_deg, v_rows=None, only_ask=False):
    """An untrimmed surface with folds -- C0 knot lines where the normal jumps
    by more than angle_deg, like a loft through rectangles -- as smooth pieces
    split exactly at those lines (None when it has none). Tessellated piece by
    piece, the creases stay sharp: one mesh across a fold gets vertex normals
    from one side only (dark streaks), and the refinement keeps splitting the
    triangles there (normals more than angle_deg apart) into slivers.
    v_rows: the u values of a loft's sections -- a knot line across them
    (constant v) is a fold only when it is a corner at a section; between
    sections of different layouts (a rational circle's quarter knots beside a
    free curve) the surface turns a degree or so there that is no corner.
    only_ask: just whether it has folds."""
    _, ext = _k()
    try:
        d = ext.surface_cvs(surf)
    except Exception:
        return None
    nu, nv, du, dv = d["count_u"], d["count_v"], int(d["degree_u"]), int(d["degree_v"])
    Uu, Uv = [float(x) for x in d["knots_u"]], [float(x) for x in d["knots_v"]]
    P = np.array(d["points"], float).reshape(nu, nv, 3)
    W = np.array(d["weights"], float).reshape(nu, nv) if d.get("weights") else np.ones((nu, nv))
    cos_c = math.cos(math.radians(angle_deg))

    def normal(u, v):
        _, su, sv = surf.derivatives(u, v)
        n = np.cross(su, sv)
        return n / (np.linalg.norm(n) or 1.0)

    def folds(U, p, other, along_u, at=None):
        lo, hi = U[p], U[-p - 1]
        tol = 1e-9 * (hi - lo or 1.0)
        eps = 1e-6 * (hi - lo or 1.0)
        out = []
        if abs(U[0] - lo) > tol or abs(U[-1] - hi) > tol:
            return out                         # an unclamped (periodic) knot vector: left whole
        for k in sorted({x for x in U if lo + 2 * eps < x < hi - 2 * eps}):   # (k +- eps inside the surface)
            if sum(1 for x in U if abs(x - k) <= tol) != p:
                continue                       # smoother than C0 (or a gap): nothing to split
            o0, o1 = other
            for t in (np.linspace(o0, o1, 7)[1:-1] if at is None else at):
                a = normal(k - eps, t) if along_u else normal(t, k - eps)
                b = normal(k + eps, t) if along_u else normal(t, k + eps)
                if float(a @ b) < cos_c:
                    out.append(k)
                    break
        return out
    ku = folds(Uu, du, (Uv[dv], Uv[-dv - 1]), True)
    at = None
    if v_rows is not None:
        lo_u, hi_u = Uu[du], Uu[-du - 1]
        at = [min(max(float(u), lo_u), hi_u) for u in v_rows]
    kv = folds(Uv, dv, (Uu[du], Uu[-du - 1]), False, at)
    if only_ask:
        return bool(ku or kv)
    if not ku and not kv or (len(ku) + 1) * (len(kv) + 1) > 64:
        return None
    rows = [(P, W, Uu)]
    for k in ku:
        Pl, Wl, Ul = rows.pop()
        left, right = _split_knots(Pl, Wl, Ul, du, k, 1e-9)
        rows += [left, right]
    pieces = []
    for Pr, Wr, Ur in rows:
        cols = [(Pr.transpose(1, 0, 2), Wr.T, Uv)]
        for k in kv:
            Pc, Wc, Uc = cols.pop()
            left, right = _split_knots(Pc, Wc, Uc, dv, k, 1e-9)
            cols += [left, right]
        for Pc, Wc, Uc in cols:
            Pq, Wq = Pc.transpose(1, 0, 2), Wc.T                # back to (u, v)
            rational = bool(np.abs(Wq - 1.0).max() > 1e-12)
            pieces.append(ext.surface_from_cvs(du, dv, [tuple(map(float, x)) for x in Pq.reshape(-1, 3)], Ur, Uc,
                                               [float(w) for w in Wq.ravel()] if rational else None))
    return pieces


PROP_DETAIL = "nproto_detail"   # how many times larger the model a body came in with is than the body: its mesh is
                                # as fine as the model asks, not as its own size does. None: the body's own size


PROP_PIECE = "nproto_piece"     # how many times larger the body a piece was split from (Unjoin) is than the piece: it
                                # is meshed as it was in the body (chord, edge length, no _refine_single). None: no piece


def set_detail(obj, ratio, piece=None):
    for prop, r in ((PROP_DETAIL, ratio if ratio > 1.0 else None), (PROP_PIECE, piece)):
        if r is not None:
            obj[prop] = float(r)
        elif prop in obj:
            del obj[prop]


def _diag(brep):
    lo, hi = (np.array(v, float) for v in brep.bounding_box())
    return float(np.linalg.norm(hi - lo))


def mesh_detail(obj):
    """What obj's mesh tolerances come from, for the pieces it is split into: their set_geometry_text's detail and
    size."""
    return {"detail": float(obj.get(PROP_DETAIL, 1.0)), "size": _diag(get_brep(obj)) * float(obj.get(PROP_PIECE, 1.0))}


def scene_settings(context=None):
    """(chord, angle, edge angle, max edge) of the scene's Display Quality."""
    return (*tess_settings(context), edge_angle_setting(context), max_edge_setting(context))


def own_detail(obj):
    """The tolerances set on obj itself (its Mesh Detail, meshdetail.py), None: the scene's."""
    g = getattr(obj, "nproto_mesh", None)
    return g.settings() if g is not None and g.detail != 'AUTO' else None


def chord_scale(obj):
    """How many times the scene's chord tolerance obj's mesh has (relative to obj's size)."""
    own = own_detail(obj)
    return float(obj.get(PROP_PIECE, 1.0)) if own is None else max(1.0, own[0] / max(tess_settings()[0], 1e-12))


MESH_OF = "nproto_meshed"       # on the mesh itself (undo brings it back with the mesh it belongs to): the tolerances
                                # it was made with. None: made before this was noted, by body_settings as they were


def note_settings(obj, settings):
    obj.data[MESH_OF] = [float(x) for x in settings]


def made_with(obj):
    """The tolerances obj's mesh was made with, or None (not known)."""
    s = obj.data.get(MESH_OF)
    return tuple(s) if s is not None else None


def draft_settings(chord, angle, edge_angle, max_edge):
    """A quarter of the time: most triangles come from the angles and the edge length limit. Not from the chord height,
    and a coarser one lets the mesher cut across bends (1 % of the size off a bent sheet); without any length limit it
    steps right over a fold inside a face (a turned profile with a corner)."""
    return (chord, max(angle, min(2.0 * angle, 10.0)), max(edge_angle, min(2.5 * edge_angle, 5.0)),
            max(max_edge, min(4.0 * max_edge, 0.25)))


def body_settings(obj, context=None):
    """(chord, angle, edge angle, max edge) of obj's full mesh: its own Mesh Detail, else the scene's settings,
    wider for a small part of a large model (PROP_DETAIL). Relative to its own size, every bolt of a boat would get as many triangles as the
    hull. The edge length is kept relative to the model; the angles grow with the square root of the ratio, which
    keeps the height of the arcs over their chords the same (so do the slits between neighbours), within limits that
    leave a small part looking round from near. The chord height stays relative to the body: more of it took the
    roundness off thin bent tubes, long next to their radius (their mesh 16 % off in volume). A piece split from a
    body (PROP_PIECE) keeps all of the body's tolerances: it was meshed with them before."""
    own = own_detail(obj)
    if own is not None:
        return own
    chord, angle = tess_settings(context)
    edge_angle, max_edge = edge_angle_setting(context), max_edge_setting(context)
    r = float(obj.get(PROP_DETAIL, 1.0))
    if r > 1.0:
        k = r ** 0.5
        angle = max(angle, min(angle * min(k, 2.0), 15.0))
        edge_angle = max(edge_angle, min(edge_angle * min(k, 5.0), 15.0))
        max_edge = max_edge and max(max_edge, min(max_edge * r, 1.0))
    k = chord_scale(obj)
    return chord * k, angle, edge_angle, max_edge and max_edge * k


LAST_RAW = [0]     # triangles the kernel gave the last _tessellate (facetex: which face each one is on)


def _tessellate(brep, chord, angle, edge_angle=None, max_edge_rel=1.0 / 30.0, natural=False, diag=None,
                grid=False, refine=True):
    """edge_angle: separate (finer) angle tolerance for the edges. Neighbouring
    objects are tessellated independently; along a shared curved edge each
    mesh's chords cut inside the curve, leaving slits between the meshes. Fine
    edge sampling keeps those slits sub-pixel without densifying the faces.
    natural: the brep is one untrimmed face -- a surface with folds is then
    tessellated piece by piece (_crease_pieces). diag: size the relative
    tolerances refer to (default: the brep's own). grid: a natural brep may
    be meshed from its control points instead of by the kernel, several
    times quicker (anamesh.display_mesh; its triangles are the surface's
    grid cells, the same tolerances hold). refine: split the long triangles
    of a single face (_refine_single); a face in a body never gets that."""
    LAST_CORNERS[0] = None
    if diag is None:
        bb = brep.bounding_box()
        try:
            lo, hi = np.array(bb[0]), np.array(bb[1])
            diag = float(np.linalg.norm(hi - lo)) or 1.0
        except Exception:  # bbox format differs: fall back to absolute
            diag = 1.0
    if natural and grid and brep.face_count() == 1:
        try:
            from .anamesh import display_mesh
            p_, n_, t_ = display_mesh(brep.faces()[0], angle, chord * diag, max_edge_rel * diag, edge_angle or angle)
            LAST_RAW[0] = len(t_)
            return p_.astype(np.float32), n_.astype(np.float32), t_
        except Exception as exc:
            if "B-spline" not in str(exc):           # (a surface of another kind has no control points to mesh from)
                print("NURBS: grid mesh skipped:", exc)
    if natural and brep.face_count() == 1:
        pieces = _crease_pieces(brep.faces()[0].surface(), angle)
        if pieces:
            Ps, Ns, Ts, off = [], [], [], 0
            for srf in pieces:
                p_, n_, t_ = _tessellate(to_brep(srf), chord, angle, edge_angle, max_edge_rel, diag=diag)
                Ps.append(np.asarray(p_, np.float32))
                Ns.append(np.asarray(n_, np.float32))
                Ts.append(_tri_array(t_) + off)
                off += len(p_)
            return np.vstack(Ps), np.vstack(Ns), np.vstack(Ts)
    # a flat face shades the same however it is split (one normal): no length
    # limit there, which only added triangles
    flat = brep.face_count() == 1 and _flat(brep.faces()[0].surface(), diag)
    if flat:
        max_edge_rel = 0.0
    a, failures = mesh_arrays(_k()[0], brep, chord_height_tolerance=chord * diag,
                              curve_angle_tolerance_deg=min(angle, edge_angle) if edge_angle else angle,
                              surface_angle_tolerance_deg=angle,
                              max_edge_length=(max_edge_rel * diag) if max_edge_rel else 0.0,
                              allow_partial=True, return_failures=True, corners=brep.face_count() > 1)
    if failures:
        print(f"NURBS: {len(failures)} face(s) failed to tessellate")
    pts = a["points"].astype(np.float32)
    nrm = a["normals"].astype(np.float32)
    f = np.asarray(a["faces"])
    if len(f) % 4 == 0 and np.all(f[0::4] == 3):       # all triangles (the usual case): one array
        tris = f.reshape(-1, 4)[:, 1:].astype(np.int64)
    else:
        tris = []
        i = 0
        while i < len(f):
            c = int(f[i])
            tris.append(f[i + 1:i + 1 + c])
            i += 1 + c
    LAST_RAW[0] = len(tris)      # the kernel's own triangles (one run per face), before the crack fills
    LAST_CORNERS[0] = _raw_corners(f, a.get("corner_normals"))
    try:
        tris = _zip(pts, nrm, tris, edge_pts=lambda: _edge_samples(brep), tol=4.0 * chord * diag)
    except Exception as exc:
        print("NURBS: crack repair skipped:", exc)
    try:
        tris = _unfold(pts, nrm, tris)          # before refining: a split fold is several folds
    except Exception as exc:
        print("NURBS: mesh repair skipped:", exc)
    if max_edge_rel:
        try:
            if refine and brep.face_count() == 1:
                surf = brep.faces()[0].surface()
                fine = _refine_single(surf, pts, nrm, tris, max_edge_rel * diag, max_angle=angle)
                # a strip thinner than its edges' chords bulge folds over when they are split: left as it was (a
                # crease inside a surface looks like folds too, and is none)
                if _fold_share(fine[0], fine[1], _unfold(*fine)) <= _fold_share(pts, nrm, tris) + FOLD_SHARE \
                        or _may_fold(surf):
                    pts, nrm, tris = fine
        except Exception as exc:
            print("NURBS: mesh refinement skipped:", exc)
    try:
        tris = _unfold(pts, nrm, tris)
    except Exception as exc:
        print("NURBS: mesh repair skipped:", exc)
    if brep.face_count() == 1:
        try:
            pts, nrm = _relax_folds(brep.faces()[0].surface(), pts, nrm, tris)
        except Exception as exc:
            print("NURBS: fold relax skipped:", exc)
    return pts, nrm, tris


LAST_CORNERS = [None]   # the kernel's triangles of the last _tessellate and their corners' normals (_raw_corners)


def _raw_corners(f, N):
    """((m, 3) triangles, (m, 3, 3) a normal per corner: their own B-rep face's) of the kernel's polygon stream f
    with a normal per corner N; larger polygons as the fans _tri_array makes. None without normals."""
    if N is None:
        return None
    N = np.asarray(N, float).reshape(-1, 3)
    if len(f) % 4 == 0 and np.all(f[0::4] == 3):
        return f.reshape(-1, 4)[:, 1:].astype(np.int64), N.reshape(-1, 3, 3)
    T, C, i, k = [], [], 0, 0                   # i: in the stream, k: corners before this polygon
    while i < len(f):
        c = int(f[i])
        for j in range(1, c - 1):
            T.append((f[i + 1], f[i + 1 + j], f[i + 2 + j]))
            C.append((k, k + j, k + j + 1))
        i += 1 + c
        k += c
    if k != len(N) or not T:
        return None
    return np.array(T, np.int64), N[np.array(C, np.int64)]


def _kept_corners(good):
    """LAST_CORNERS without the triangles that good, for every triangle of the repaired mesh, drops."""
    raw = LAST_CORNERS[0]
    if raw is None or len(raw[0]) > len(good):
        return None
    k = good[:len(raw[0])]
    return raw[0][k], raw[1][k]


def _flat(surf, size):
    try:
        return bool(surf.is_planar(1e-7 * size))
    except Exception:
        return False


def _tri_array(tris):
    """(m, 3) int array of a face list (larger polygons as fans); an (m, 3)
    array passes through. The mesh helpers keep triangles in one array: a
    list of 100k small arrays cost more than the work done on them."""
    if isinstance(tris, np.ndarray) and tris.ndim == 2 and tris.shape[1] == 3:
        return tris.astype(np.int64, copy=False)
    T = []
    for t in tris:
        if len(t) == 3:
            T.append((int(t[0]), int(t[1]), int(t[2])))
            continue
        t = [int(x) for x in t]
        for k in range(1, len(t) - 1):
            T.append((t[0], t[k], t[k + 1]))
    return np.asarray(T, np.int64).reshape(-1, 3)


def _folded(P, Nn, T, good=0.3):
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    ar = np.linalg.norm(fn, axis=1)
    nv = Nn[T[:, 0]] + Nn[T[:, 1]] + Nn[T[:, 2]]
    cos = np.sum(fn * nv, axis=1) / np.maximum(ar * np.linalg.norm(nv, axis=1), 1e-300)
    return np.nonzero((cos < good) & (ar > 1e-6 * (float(np.median(ar)) or 1.0)))[0]


FOLD_SHARE = 1e-3       # of a mesh's area lying in folded triangles, at most, that refining may add


def _fold_share(pts, nrm, tris):
    P, T = np.asarray(pts, float), _tri_array(tris)
    ar = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
    return float(ar[_folded(P, np.asarray(nrm, float), T)].sum() / (ar.sum() or 1.0))


def _relax_folds(surf, pts, nrm, tris, rounds=4):
    """Last resort for folds the edge flips can't undo (a sliver strip along a
    crack in the kernel's mesh, its two sides crossing over): every inner
    vertex of a folded triangle moves to the surface point at the average
    (u, v) of its neighbours -- on the surface exactly, with its exact
    normal -- until the triangles face along the surface again. Left as it
    was when that gives no fewer folds."""
    if isinstance(tris, np.ndarray):
        T = _tri_array(tris)
    else:
        T = np.array([[int(x) for x in t[:3]] for t in tris if len(t) == 3], int).reshape(-1, 3)
    if not len(T):
        return pts, nrm
    P = np.asarray(pts, float).copy()
    Nn = np.asarray(nrm, float).copy()
    Nn /= np.maximum(np.linalg.norm(Nn, axis=1), 1e-30)[:, None]
    bad = _folded(P, Nn, T)
    before = len(bad)
    if not before:
        return pts, nrm
    boundary, start, nbrs = _mesh_topology(T, len(P))
    foot = _make_foot(surf, on=True)
    (u0_, u1_), (v0_, v1_) = surf.u_domain(), surf.v_domain()
    pu_, pv_ = _periodic(surf)
    du_p, dv_p = (u1_ - u0_) if pu_ else 0.0, (v1_ - v0_) if pv_ else 0.0

    def _near(x, ref, period):
        """x moved by whole periods to within half a period of ref."""
        return x if not period else x - period * round((x - ref) / period)
    uv = {}
    for _ in range(rounds):
        verts = np.unique(T[bad])
        verts = verts[~boundary[verts]].tolist()
        if not verts:
            break
        for v in verts:
            nb = nbrs[start[v]:start[v + 1]].tolist()
            if not nb:
                continue
            for w in nb + [v]:
                if w not in uv:
                    uv[w] = foot(P[w])
            u = float(np.mean([_near(uv[w][0], uv[v][0], du_p) for w in nb]))
            vv = float(np.mean([_near(uv[w][1], uv[v][1], dv_p) for w in nb]))
            if du_p:
                u = u0_ + (u - u0_) % du_p
            if dv_p:
                vv = v0_ + (vv - v0_) % dv_p
            pt, su, sv = surf.derivatives(u, vv)
            n = np.cross(su, sv)
            n /= (np.linalg.norm(n) or 1.0)
            if float(n @ Nn[v]) < 0:
                n = -n
            P[v], Nn[v], uv[v] = np.array(pt, float), n, (u, vv)
        bad = _folded(P, Nn, T)
        if not len(bad):
            break
    if len(bad) >= before:
        return pts, nrm
    return np.asarray(P, np.float32), np.asarray(Nn, np.float32)


def _mesh_topology(T, n):
    """(boundary vertex mask, start, nbrs) of a triangle mesh with n vertices:
    a vertex is on the boundary when one of its edges has other than two
    triangles; vertex v's neighbours are nbrs[start[v]:start[v + 1]]. Whole
    arrays at once (a Python dict per edge cost ~0.2 s on a zebra mesh)."""
    T = np.asarray(T, np.int64)
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E.sort(axis=1)
    keys, cnt = np.unique(E[:, 0] * n + E[:, 1], return_counts=True)
    boundary = np.zeros(n, bool)
    bk = keys[cnt != 2]
    boundary[bk // n] = True
    boundary[bk % n] = True
    pair = np.unique(np.concatenate([E[:, 0] * n + E[:, 1], E[:, 1] * n + E[:, 0]]))
    start = np.searchsorted(pair // n, np.arange(n + 1))
    return boundary, start, pair % n


def nearest_rows(flat, Q, batch=4096, cells=1 << 20):
    """Index of the row of flat nearest to each point of Q: |q|^2 - 2 q.f + |f|^2
    as one matrix product per batch (an (m, k, 3) difference array per batch
    was most of the cost of finding thousands of (u, v) feet). cells: a batch
    times the rows of flat is no more than this (8 MB; 4096 points against a
    large body's edge samples took 2 GB, and longer for it)."""
    flat = np.asarray(flat, float)
    Q = np.asarray(Q, float).reshape(-1, 3)
    f2 = np.einsum("ij,ij->i", flat, flat)
    out = np.empty(len(Q), np.int64)
    batch = min(batch, max(1, cells // max(1, len(flat))))
    for s0 in range(0, len(Q), batch):
        q = Q[s0:s0 + batch]
        out[s0:s0 + batch] = np.argmin(f2[None, :] - 2.0 * (q @ flat.T), axis=1)
    return out


def nearest_within(flat, Q, reach, batch=256):
    """nearest_rows for the points of Q with a row of flat within reach; any row (0) for the others. Each batch
    of points, neighbours along the longest axis, only looks at the rows beside it."""
    flat = np.asarray(flat, float)
    Q = np.asarray(Q, float).reshape(-1, 3)
    out = np.zeros(len(Q), np.int64)
    if not len(Q) or not len(flat):
        return out
    ax = int(np.argmax(np.ptp(flat, axis=0)))
    along = np.argsort(flat[:, ax], kind="stable")
    x = flat[along, ax]
    order = np.argsort(Q[:, ax], kind="stable")
    reach = float(reach) * (1.0 + 1e-9) + 1e-12 * float(np.abs(x).max())
    for s0 in range(0, len(Q), batch):
        o = order[s0:s0 + batch]
        q = Q[o]
        a, b = np.searchsorted(x, (q[0, ax] - reach, q[-1, ax] + reach))
        if b <= a:
            continue
        rows = np.sort(along[a:b])          # (of equally near ones the first, as nearest_rows)
        out[o] = rows[nearest_rows(flat[rows], q)]
    return out


class _Feet:
    """Closest (u, v) on a surface: Newton from the nearest point of a g x g grid. Across a thin fold (a leading or
    trailing edge) that grid point can lie on the other side, where Newton stops millimetres off. on: the points are
    known to lie on the surface, so a foot away from its point is searched again, from every place of a finer grid
    that is nearer than the places round it."""
    FINE, TRIES = 129, 8

    def __init__(self, surf, g=33, on=False):
        self.surf, self.on, self.per = surf, on, _periodic(surf)
        self.dom = surf.u_domain(), surf.v_domain()
        self.coarse, self.fine = self._grid(g), None
        F = self.coarse[2]
        self.tol = 1e-6 * (float(np.linalg.norm(F.max(axis=0) - F.min(axis=0))) + float(np.abs(F).max()))

    def _grid(self, g):
        (u0, u1), (v0, v1) = self.dom
        gu, gv = np.linspace(u0, u1, g), np.linspace(v0, v1, g)
        return gu, gv, np.array([[self.surf.evaluate(u, v) for v in gv] for u in gu], float).reshape(-1, 3)

    def _off(self, q, uv):
        return float(np.linalg.norm(np.asarray(self.surf.evaluate(*uv), float) - q))

    def _again(self, q, uv, off):
        if self.fine is None:
            self.fine = self._grid(self.FINE)
        gu, gv, F = self.fine
        g = self.FINE
        D = np.full((g + 2, g + 2), np.inf)
        D[1:-1, 1:-1] = np.sum((F - q) ** 2, axis=1).reshape(g, g)
        M = D[1:-1, 1:-1]
        low = (M <= D[:-2, 1:-1]) & (M <= D[2:, 1:-1]) & (M <= D[1:-1, :-2]) & (M <= D[1:-1, 2:])
        at = np.argwhere(low)
        for i, j in at[np.argsort(M[low], kind="stable")][:self.TRIES].tolist():
            new = _newton_uv(self.surf, q, gu[i], gv[j], self.dom, self.per)
            d = self._off(q, new)
            if d < off:
                uv, off = new, d
            if off <= self.tol:
                break
        return uv

    def __call__(self, Q, on=True):
        gu, gv, F = self.coarse
        g = len(gv)
        Q = np.asarray(Q, float).reshape(-1, 3)
        out = np.empty((len(Q), 2))
        for r, k in enumerate(nearest_rows(F, Q).tolist()):
            uv = _newton_uv(self.surf, Q[r], gu[k // g], gv[k % g], self.dom, self.per)
            if on and self.on:
                off = self._off(Q[r], uv)
                if off > self.tol:
                    uv = self._again(Q[r], uv, off)
            out[r] = uv
        return out


def surface_feet(surf, Q, g=33):
    """Closest (u, v) on surf of every point of Q (_Feet)."""
    return _Feet(surf, g)(Q)


def _make_foot(surf, g=33, on=False):
    """Closest (u, v) on surf for a point (_Feet)."""
    feet = _Feet(surf, g, on)
    return lambda q: tuple(feet(q)[0].tolist())


def _zip(pts, nrm, tris, max_angle=25.0, edge_pts=None, tol=0.0):
    """Close cracks in the kernel's tessellation (zippering). Its mesh of a
    trimmed face can leave thin gaps: two needle triangles fanning out of a
    corner in nearly the same direction without sharing an edge, or a long
    edge facing a chain of short ones (T-junction). Harmless while hairline,
    but refinement moves points on one side onto the surface and not the
    other, which opens a visible crack. Wherever an open edge arrives at a
    vertex and another leaves it in nearly the same direction (< max_angle),
    the thin triangle between them is added, and so on along the gap. Along
    the trim, consecutive open edges point opposite ways and are left."""
    P = np.asarray(pts, float)
    Nn = np.asarray(nrm, float)
    Ta = _tri_array(tris)
    if not len(Ta):
        return tris
    H = Ta[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    n = int(Ta.max()) + 1
    key = H[:, 0] * n + H[:, 1]
    there = np.sort(key)
    back = H[:, 1] * n + H[:, 0]
    at = np.minimum(np.searchsorted(there, back), len(there) - 1)
    H = H[there[at] != back]                        # the open edges: none runs the other way
    if not len(H):
        return tris
    B = set(map(tuple, H.tolist()))
    outb, inb = {}, {}
    for p_, q_ in B:
        outb.setdefault(p_, set()).add(q_)
        inb.setdefault(q_, set()).add(p_)
    cmax = float(np.cos(np.radians(max_angle)))
    queue = [v for v in outb if v in inb]
    added = []
    guard = 4 * len(B) + 16
    while queue and guard > 0:
        guard -= 1
        v = queue.pop()
        best = None
        for p_ in list(inb.get(v, ())):
            dp = P[p_] - P[v]
            lp = np.linalg.norm(dp)
            for q_ in list(outb.get(v, ())):
                if q_ == p_:
                    continue
                dq = P[q_] - P[v]
                lq = np.linalg.norm(dq)
                if lp < 1e-30 or lq < 1e-30:
                    continue
                c = float(dp @ dq) / (lp * lq)
                if c > cmax and (best is None or c > best[0]):
                    best = (c, p_, q_)
        if best is None:
            continue
        _, p_, q_ = best
        # the new triangle (v, p, q) must face along the surface
        fn = np.cross(P[p_] - P[v], P[q_] - P[v])
        nv = Nn[v] + Nn[p_] + Nn[q_]
        if float(fn @ nv) < 0:
            continue
        added.append((v, p_, q_))
        B.discard((p_, v)); B.discard((v, q_))
        inb[v].discard(p_); outb[p_].discard(v)
        outb[v].discard(q_); inb[q_].discard(v)
        if (q_, p_) in B:                               # closes the gap completely
            B.discard((q_, p_)); outb[q_].discard(p_); inb[p_].discard(q_)
        else:
            B.add((p_, q_)); outb.setdefault(p_, set()).add(q_); inb.setdefault(q_, set()).add(p_)
        queue += [p_, q_, v]
    if edge_pts is not None:
        added += _fill_small_loops(P, Nn, B, outb, edge_pts, tol)
    if not added:
        return tris
    return np.vstack([Ta, np.asarray(added, np.int64).reshape(-1, 3)])


def _edge_samples(brep, n=120):
    out = []
    for e in brep.edges():
        try:
            t0, t1 = e.parameter_range()
            out += [list(e.point_at(t0 + (t1 - t0) * i / (n - 1))) for i in range(n)]
        except Exception:
            pass
    return np.asarray(out, float).reshape(-1, 3)


def _fill_small_loops(P, Nn, B, outb, edge_pts, tol, share=0.1):
    """Holes left after zippering: closed loops of open edges much shorter
    than the longest loop (the trim), lying inside the face (most of their
    vertices away from the B-rep's own edges -- a real trimmed hole is kept),
    are filled by ear clipping in the plane of their averaged normal, facing
    the same way as the mesh around them."""
    used = set()
    loops = []
    for h in list(B):
        if h in used:
            continue
        loop, cur = [h[0]], h
        used.add(h)
        ok = True
        for _ in range(100000):
            v = cur[1]
            if v == loop[0]:
                break
            nxt = [q for q in outb.get(v, ()) if (v, q) in B and (v, q) not in used]
            if not nxt:
                ok = False
                break
            cur = (v, nxt[0])
            used.add(cur)
            loop.append(v)
        if ok and len(loop) >= 3:
            loops.append(loop)
    if len(loops) < 2:
        return []
    per = [float(sum(np.linalg.norm(P[l[i]] - P[l[(i + 1) % len(l)]]) for i in range(len(l)))) for l in loops]
    big = max(per)
    out = []
    E = None
    for loop, pr in zip(loops, per):
        if pr >= share * big or len(loop) > 400:
            continue
        if E is None:
            E = edge_pts()
        if len(E):
            d = np.min(np.linalg.norm(P[loop][:, None, :] - E[None, :, :], axis=2), axis=1)
            if np.mean(d < max(tol, 1e-3 * pr)) > 0.5:     # on the B-rep's edges: a real hole
                continue
        poly = loop[::-1]                         # the fill runs against the open edges
        n = Nn[poly].sum(axis=0)
        if np.linalg.norm(n) < 1e-30:
            continue
        n = n / np.linalg.norm(n)
        e1 = np.cross(n, [1.0, 0.0, 0.0])
        if np.linalg.norm(e1) < 0.1:
            e1 = np.cross(n, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        Q = np.c_[(P[poly] - P[poly].mean(axis=0)) @ e1, (P[poly] - P[poly].mean(axis=0)) @ e2]
        area = 0.5 * float(np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]))
        if area <= 0:
            continue
        idx = list(range(len(poly)))
        tri = []
        guard = 4 * len(idx) * len(idx) + 8
        while len(idx) > 3 and guard > 0:
            guard -= 1
            clipped = False
            for k in range(len(idx)):
                i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
                a, b, c = Q[i0], Q[i1], Q[i2]
                cr = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                if cr <= 0:
                    continue
                inside = False
                for j in idx:
                    if j in (i0, i1, i2):
                        continue
                    p_ = Q[j]
                    d1 = (b[0] - a[0]) * (p_[1] - a[1]) - (b[1] - a[1]) * (p_[0] - a[0])
                    d2 = (c[0] - b[0]) * (p_[1] - b[1]) - (c[1] - b[1]) * (p_[0] - b[0])
                    d3 = (a[0] - c[0]) * (p_[1] - c[1]) - (a[1] - c[1]) * (p_[0] - c[0])
                    if d1 > 0 and d2 > 0 and d3 > 0:
                        inside = True
                        break
                if inside:
                    continue
                tri.append((poly[i0], poly[i1], poly[i2]))
                idx.pop(k)
                clipped = True
                break
            if not clipped:
                break
        if len(idx) == 3:
            tri.append((poly[idx[0]], poly[idx[1]], poly[idx[2]]))
            out += tri
    return out


def _unfold(pts, nrm, tris, passes=4, good=0.3):
    """Repair folded triangles: the kernel's tessellation of a surface with a
    strongly uneven parameterization can leave triangles whose plane stands
    across (or against) the surface normals at their corners -- they overlap
    their neighbours and show as spikes in shading and zebra. Such a triangle
    gets the edge it shares with a neighbour flipped (the other diagonal of
    their quad) when both new triangles face along the surface; vertices and
    normals are unchanged. Only triangles inside one smooth region count
    (corner normals within ~45 degrees); zero-area slivers are harmless."""
    import math
    P = np.asarray(pts, float)
    Nn = np.asarray(nrm, float)
    Nu = Nn / np.maximum(np.linalg.norm(Nn, axis=1), 1e-30)[:, None]
    Ta = _tri_array(tris)
    if not len(Ta):
        return tris
    pa, pb, pc = (P.take(Ta[:, k], axis=0) for k in range(3))
    na, nb, nc = (Nu.take(Ta[:, k], axis=0) for k in range(3))
    fn = np.cross(pb - pa, pc - pa)
    area = np.linalg.norm(fn, axis=1)
    nv = na + nb + nc
    den = area * np.linalg.norm(nv, axis=1)
    dot = lambda a, b: np.einsum("ij,ij->i", a, b)
    cos = np.where(den > 1e-30, dot(fn, nv) / np.maximum(den, 1e-300), 1.0)
    smooth = np.minimum.reduce([dot(na, nb), dot(nb, nc), dot(nc, na)]) > 0.7
    scale = float(np.median(area)) if len(area) else 0.0
    bad = np.nonzero((cos < good) & smooth & (area > 1e-6 * scale))[0]
    if not len(bad):
        return tris
    class Rows(dict):
        """Rows of an array as lists, made when first asked for: only those round the folds ever are."""
        def __init__(self, A):
            super().__init__()
            self.A = A

        def __missing__(self, i):
            self[i] = r = self.A[i].tolist()
            return r
    T, cos, Pl, Nl = Rows(Ta), Rows(cos), Rows(P), Rows(Nu)

    def cosf(a, b, c):
        pa, pb, pc = Pl[a], Pl[b], Pl[c]
        e1 = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        e2 = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
        f = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
        na, nb, nc = Nl[a], Nl[b], Nl[c]
        v = (na[0] + nb[0] + nc[0], na[1] + nb[1] + nc[1], na[2] + nb[2] + nc[2])
        l = math.sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2])
        lv = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        return -1.0 if l < 1e-30 or lv < 1e-30 else (f[0] * v[0] + f[1] * v[1] + f[2] * v[2]) / (l * lv)

    # edge -> triangles, first only around the folds (every triangle with a
    # vertex there: exact for any edge with an end there); the whole mesh as
    # soon as a lookup leaves that region
    near_v = np.zeros(len(P), bool)
    near_v[Ta[bad].ravel()] = True
    for _ in range(3):
        near_v[Ta[near_v[Ta].any(axis=1)].ravel()] = True
    near_t = np.nonzero(near_v[Ta].any(axis=1))[0]
    emap = {}
    whole = [len(near_t) == len(Ta)]

    def add_all(ids):
        for i in ids:
            a, b, c = T[i]
            for x, y in ((a, b), (b, c), (c, a)):
                emap.setdefault((min(x, y), max(x, y)), []).append(i)
    add_all(near_t.tolist())

    def edge_tris(x, y):
        if not whole[0] and not (near_v[x] or near_v[y]):
            emap.clear()
            add_all(range(len(Ta)))
            whole[0] = True
        return emap.get((min(x, y), max(x, y)), [])

    todo = sorted(bad.tolist(), key=lambda i: cos[i])
    for _ in range(passes):
        nxt = []
        for i in todo:
            if cos[i] >= good:
                continue
            best = None
            a0, b0, c0 = T[i]
            for x, y, z in ((a0, b0, c0), (b0, c0, a0), (c0, a0, b0)):
                nb = [j for j in edge_tris(x, y) if j != i]
                if len(nb) != 1:
                    continue
                j = nb[0]
                d = [v for v in T[j] if v not in (x, y)]
                if len(d) != 1 or d[0] == z:
                    continue
                d = d[0]
                nd, nz = Nl[d], Nl[z]
                if nd[0] * nz[0] + nd[1] * nz[1] + nd[2] * nz[2] < 0.7:     # the quad must be one smooth patch
                    continue
                t1, t2 = [x, d, z], [d, y, z]
                c1, c2 = cosf(*t1), cosf(*t2)
                if min(c1, c2) > max(min(cos[i], cos[j]), 0.0) and (best is None or min(c1, c2) > best[0]):
                    best = (min(c1, c2), j, t1, t2, c1, c2)
            if best is None:
                continue
            _, j, t1, t2, c1, c2 = best
            for tri in (T[i], T[j], t1, t2):     # (switch to the whole mesh now if needed, before anything changes)
                for x, y in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                    edge_tris(x, y)
            for k_, tri in ((i, T[i]), (j, T[j])):
                for x, y in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                    lst = emap.get((min(x, y), max(x, y)), [])
                    if k_ in lst:
                        lst.remove(k_)
            T[i], T[j], cos[i], cos[j] = t1, t2, c1, c2
            for k_, tri in ((i, t1), (j, t2)):
                for x, y in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                    emap.setdefault((min(x, y), max(x, y)), []).append(k_)
            nxt += [k for k in (i, j) if cos[k] < good]
        todo = [k for k in set(nxt) if cos[k] < good]
        if not todo:
            break
    out = Ta.copy()
    if T:
        out[list(T)] = list(T.values())
    return out


def _periodic(surf):
    """(u, v): whether the surface wraps around in that direction -- periodic,
    or closed (a fillet ring along a circular edge: its two ends are the same
    curve though the knots are clamped). Averaging parameters across such a
    seam lands on the far side of the ring."""
    try:
        pu, pv = bool(surf.is_periodic_u()), bool(surf.is_periodic_v())
    except Exception:
        pu, pv = False, False
    if pu and pv:
        return pu, pv
    try:
        (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
        t = np.linspace(0.0, 1.0, 7)
        A = np.array([surf.evaluate(u0, v0 + (v1 - v0) * x) for x in t] +
                     [surf.evaluate(u0 + (u1 - u0) * x, v0) for x in t], float)
        B = np.array([surf.evaluate(u1, v0 + (v1 - v0) * x) for x in t] +
                     [surf.evaluate(u0 + (u1 - u0) * x, v1) for x in t], float)
        G = np.array([surf.evaluate(u0 + (u1 - u0) * x, v0 + (v1 - v0) * y) for x in t for y in t], float)
        tol = 1e-6 * (float(np.ptp(G, axis=0).max()) or 1.0)
        d = np.linalg.norm(A - B, axis=1)
        return (pu or bool(d[:7].max() < tol)), (pv or bool(d[7:].max() < tol))
    except Exception:
        return pu, pv


def _newton_uv(surf, q, u, v, dom, per=(False, False)):
    """Closest (u, v) on surf to point q from a start: Newton on the 2 x 2
    normal equations in plain floats (numpy's lstsq on a 3 x 2 matrix costs
    ~10 us a call; it is only used where the equations are degenerate). In a
    periodic direction the parameter wraps around instead of stopping at the
    domain's end: a point just past a tube's seam has u near the end, not 0
    (clamped, it landed on the seam, and points made from it folded the mesh)."""
    import math
    (u0, u1), (v0, v1) = dom
    pu, pv = per
    qx, qy, qz = float(q[0]), float(q[1]), float(q[2])
    eps = 1e-12 * (abs(u1 - u0) + abs(v1 - v0))
    for _ in range(20):
        pt, su, sv = surf.derivatives(u, v)
        rx, ry, rz = qx - pt[0], qy - pt[1], qz - pt[2]
        a = su[0] * su[0] + su[1] * su[1] + su[2] * su[2]
        b = su[0] * sv[0] + su[1] * sv[1] + su[2] * sv[2]
        c = sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2]
        g1 = su[0] * rx + su[1] * ry + su[2] * rz
        g2 = sv[0] * rx + sv[1] * ry + sv[2] * rz
        det = a * c - b * b
        if det > 1e-12 * a * c:
            du, dv = (c * g1 - b * g2) / det, (a * g2 - b * g1) / det
        else:
            st = np.linalg.lstsq(np.array([su, sv], float).T, np.array([rx, ry, rz]), rcond=None)[0]
            du, dv = float(st[0]), float(st[1])
        if not (math.isfinite(du) and math.isfinite(dv)):
            break
        u = (u0 + (u + du - u0) % (u1 - u0)) if pu else min(max(u + du, u0), u1)
        v = (v0 + (v + dv - v0) % (v1 - v0)) if pv else min(max(v + dv, v0), v1)
        if math.sqrt(du * du + dv * dv) < eps:
            break
    return u, v


def _refine_single(surf, pts, nrm, tris, lmax, max_tris=120000, passes=8, max_angle=None):
    """The kernel's tessellation of a TRIMMED face can leave triangles far
    longer than max_edge_length (a trim crossing its coarse cells is filled
    with long fans), which shade as facets and wedges on a curved face. Split
    every triangle's over-long longest edge at its midpoint in the surface's
    (u, v) -- the new point lies exactly on the surface, with the exact normal
    -- until none is longer than lmax (single-face objects: the surface is
    unambiguous). Each pass works on whole arrays (the split pattern, the new
    triangles, the midpoints); new points are numbered in the order a scan of
    the triangles first meets their edges."""
    P = np.asarray(pts, float)
    Nn = np.asarray(nrm, float)
    T = _tri_array(tris)
    cmin = float(np.cos(np.radians(max_angle))) if max_angle else None
    BIG = np.int64(1) << 32

    def to_split(T):
        """Edges to split (as sorted vertex pairs), chosen for all triangles at
        once: each triangle's longest edge if it is longer than lmax, else its
        longest edge whose end normals differ by more than max_angle (linear
        interpolation of the normals across it would bend zebra stripes)."""
        if not len(T):
            return np.zeros(0, np.int64)
        Na = Nn / np.maximum(np.linalg.norm(Nn, axis=1), 1e-30)[:, None]
        E = np.stack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=1)       # (m, 3, 2)
        L = np.linalg.norm(P[E[:, :, 0]] - P[E[:, :, 1]], axis=2)               # (m, 3)
        k = np.argmax(L, axis=1)
        rows = np.arange(len(T))
        pick = np.full(len(T), -1)
        long_ = L[rows, k] > lmax
        pick[long_] = k[long_]
        if cmin is not None:
            dots = np.sum(Na[E[:, :, 0]] * Na[E[:, :, 1]], axis=2)              # (m, 3)
            bent = (dots < cmin) & (L > 1e-4 * lmax)
            kb = np.argmax(np.where(bent, L, -1.0), axis=1)
            sel = (~long_) & bent.any(axis=1)
            pick[sel] = kb[sel]
        idx = np.nonzero(pick >= 0)[0]
        ed = E[idx, pick[idx]]
        ed.sort(axis=1)
        return np.unique(ed[:, 0] * BIG + ed[:, 1])                              # edge keys

    def key(x, y):
        return np.minimum(x, y) * BIG + np.maximum(x, y)

    split = to_split(T)
    if not len(split):
        return pts, nrm, tris
    dom = (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
    feet = _Feet(surf, on=True)

    UV = np.full((len(P), 2), np.nan)            # (u, v) of the points found so far
    for it in range(passes):
        if it:
            split = to_split(T)
        if not len(split) or len(T) > max_tris:
            break
        m = len(T)
        hit = np.stack([np.isin(key(T[:, 0], T[:, 1]), split), np.isin(key(T[:, 1], T[:, 2]), split),
                        np.isin(key(T[:, 2], T[:, 0]), split)], axis=1)
        nh = hit.sum(axis=1)
        r = np.zeros(m, np.int64)                # rotate so the pattern starts at edge 0
        r[nh == 1] = np.argmax(hit[nh == 1], axis=1)
        r[nh == 2] = (np.argmin(hit[nh == 2], axis=1) + 1) % 3
        rows = np.arange(m)
        A, B, C = T[rows, r], T[rows, (r + 1) % 3], T[rows, (r + 2) % 3]
        # midpoints, numbered in the order the scan meets them: per triangle (a, b), (b, c), (c, a)
        calls = np.full((m, 3), -1, np.int64)
        calls[nh >= 1, 0] = key(A, B)[nh >= 1]
        calls[nh >= 2, 1] = key(B, C)[nh >= 2]
        calls[nh == 3, 2] = key(C, A)[nh == 3]
        flat_calls = calls.ravel()
        flat_calls = flat_calls[flat_calls >= 0]
        uk, first = np.unique(flat_calls, return_index=True)
        order = np.argsort(first, kind="stable")
        newk = uk[order]
        ids = np.empty(len(uk), np.int64)
        ids[order] = len(P) + np.arange(len(uk))
        ea, eb = newk // BIG, newk % BIG
        need = np.unique(np.concatenate([ea, eb]))
        need = need[np.isnan(UV[need, 0])]
        if len(need):
            UV[need] = feet(P[need])
        ua, ub = UV[ea], UV[eb]
        muv = 0.5 * (ua + ub)
        seam = (np.abs(ua[:, 0] - ub[:, 0]) > 0.5 * (u1 - u0)) | (np.abs(ua[:, 1] - ub[:, 1]) > 0.5 * (v1 - v0))
        if seam.any():
            muv[seam] = feet(0.5 * (P[ea[seam]] + P[eb[seam]]), on=False)
        D = [surf.derivatives(u, v) for u, v in muv.tolist()]
        newP = np.array([d[0] for d in D], float).reshape(-1, 3)
        n = np.cross(np.array([d[1] for d in D], float).reshape(-1, 3), np.array([d[2] for d in D], float).reshape(-1, 3))
        ln = np.linalg.norm(n, axis=1)
        n /= np.where(ln > 0, ln, 1.0)[:, None]
        n[np.sum(n * (Nn[ea] + Nn[eb]), axis=1) < 0] *= -1.0
        P = np.vstack([P, newP])
        Nn = np.vstack([Nn, n])
        UV = np.vstack([UV, muv])

        def mid(k_):
            return ids[np.searchsorted(uk, k_)]
        cnt = np.array([1, 2, 3, 4])[nh]
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        out = np.empty((int(cnt.sum()), 3), np.int64)
        s0 = nh == 0
        out[start[s0]] = T[s0]
        for h_ in (1, 2, 3):
            w = np.nonzero(nh == h_)[0]
            if not len(w):
                continue
            a_, b_, c_ = A[w], B[w], C[w]
            m0 = mid(key(a_, b_))
            if h_ == 1:
                new_t = [(a_, m0, c_), (m0, b_, c_)]
            elif h_ == 2:
                m1 = mid(key(b_, c_))
                new_t = [(a_, m0, c_), (m0, b_, m1), (m0, m1, c_)]
            else:
                m1, m2 = mid(key(b_, c_)), mid(key(c_, a_))
                new_t = [(a_, m0, m2), (m0, b_, m1), (m2, m1, c_), (m0, m1, m2)]
            for j, t_ in enumerate(new_t):
                out[start[w] + j] = np.stack(t_, axis=1)
        T = out
    return P.astype(np.float32), Nn.astype(np.float32), T


def corner_params(curve, t0, t1, limit=400):
    """Parameters inside (t0, t1) where `curve` may have a corner: its knots of
    multiplicity >= its degree (every knot of a polyline). Evenly spaced
    samples skip them and draw a chord across the corner (an extruded
    rectangle's rims cut every corner but the seam's)."""
    try:
        _, ext = _k()
        d = ext.curve_cvs(curve)
    except Exception:
        return []
    from .geom import _corner_knots
    out = _corner_knots([float(k) for k in d["knots"]], int(d["degree"]), t0, t1)
    return out if len(out) <= limit else []


def edge_params(e, n=40):
    """Sample parameters of a B-rep edge for drawing: n evenly spaced, plus
    its curve's corners (corner_params)."""
    t0, t1 = e.parameter_range()
    ts = [t0 + (t1 - t0) * i / (n - 1) for i in range(n)]
    try:
        extra = corner_params(e.curve(), t0, t1)
    except Exception:
        extra = []
    if extra:
        tol = 1e-7 * max(abs(t1 - t0), 1e-12)
        ts = sorted(ts + [k for k in extra if min(abs(k - t) for t in ts) > tol])
    return ts


def _edge_line(e, n):
    """edge_params' points of a B-rep edge, for drawing. A straight edge (two CVs, most of a machine part's) is
    interpolated here: a kernel call per point was most of the work."""
    _, ext = _k()
    c = e.curve()
    d = ext.curve_cvs(c)
    if int(d["degree"]) != 1 or len(d["points"]) != 2:
        return [list(e.point_at(t)) for t in edge_params(e, n)]
    t0, t1 = e.parameter_range()
    a, b = c.parameter_range()
    if not b > a:
        return [list(e.point_at(t)) for t in edge_params(e, n)]
    A, B = np.array(d["points"], float)
    s = (t0 + (t1 - t0) * np.arange(n) / (n - 1) - a) / (b - a)
    return (A * (1.0 - s)[:, None] + B * s[:, None]).tolist()


def _display_data(brep):
    """Edge polylines and CV nets in local space, for the overlay."""
    _, ext = _k()
    edges = []
    n = 40
    for e in brep.edges():
        poly = []
        try:
            poly = _edge_line(e, n)
        except Exception:
            try:  # some edges (e.g. fillet rails) only evaluate through their curve
                c = e.curve()
                t0, t1 = c.parameter_range()
                poly = [list(c.evaluate(t0 + (t1 - t0) * i / (n - 1))) for i in range(n)]
            except Exception:
                poly = []  # keep the index: refs "E<i>" follow brep.edges() order
        edges.append(poly)
    shared = []
    for i, e in enumerate(brep.edges()):
        try:
            if len(e.faces()) == 2:
                shared.append(i)
        except Exception:
            pass
    nets = []
    for k, f in enumerate(brep.faces()):
        try:
            d = ext.surface_cvs(f.surface())
        except Exception:
            continue
        nets.append({"nu": d["count_u"], "nv": d["count_v"], "f": k,      # f: the face (Face mode picks)
                     "p": [list(p) for p in d["points"]]})
    return {"edges": edges, "nets": nets, "shared": shared}


QUICK = {}          # object session_uid -> the B-rep revision whose mesh came from a MESH_SOURCES source
                    # (exact already, never a draft: history's settle pass leaves it as it is)
MESH_SOURCES = []   # f(obj, brep, chord, angle, max_edge) -> (points, normals, triangles) or None: a mesh drawn
                    # without the kernel's tessellation (subd_brep: a SubD body straight from its nets)


def _fill_mesh(me, pts, tris):
    """Points and triangles into an empty mesh, as arrays (from_pydata takes lists, several times slower)."""
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", np.ascontiguousarray(pts, np.float32).ravel())
    me.loops.add(3 * len(tris))
    me.loops.foreach_set("vertex_index", np.ascontiguousarray(tris, np.int32).ravel())
    me.polygons.add(len(tris))
    me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(tris), 3, dtype=np.int32))
    me.update(calc_edges=True)


def _write_quick_mesh(obj, pts, nrm, tris):
    """A mesh from arrays (no per-corner crease normals: the source gives each face its own vertices)."""
    me = obj.data
    me.clear_geometry()
    _fill_mesh(me, pts, tris)
    try:
        me.shade_smooth()
        me.normals_split_custom_set_from_vertices(np.asarray(nrm, np.float32).tolist())
    except Exception as exc:
        print("NURBS normals:", exc)
    me.update()
    from .pivot import remember
    remember(obj)


def write_preview(obj, mesh, disp):
    """Show mesh (points, normals, triangles) and disp (display()'s edges and nets) in place of obj's own, for
    the moment: the B-rep, which everything else reads, stays the last finished one. write_mesh ends it."""
    QUICK.pop(obj.session_uid, None)
    _write_quick_mesh(obj, *mesh)
    PREVIEWS[obj.session_uid] = disp
    set_waits(obj, W_STALE | W_PREVIEW)


COARSE_FIRST = [True]   # a command on a body of several faces shows a coarse mesh at once, the exact one follows
COARSE_OVER = 0.06      # ... when the exact one takes longer than this (s)
COARSE_QUICK = 0.005    # ... or, not known yet, when the coarse one took longer than this: the exact one takes
                        # three to nine times as long
_exact_cost = {}        # object session_uid -> (faces, s its last exact mesh took)


def _timers():
    return not bpy.app.background       # (no timers run in a background Blender: a script reads the mesh right away)


def _coarse_first(obj, brep):
    """Show a coarse mesh now and write the exact one once things settle (history)? True, False, or None: it
    isn't known how long the exact one takes. Not in history's own passes, which know what they want."""
    if not COARSE_FIRST[0] or not _timers() or brep.face_count() < 2:
        return False
    from . import history
    if history._busy:
        return False
    n, took = _exact_cost.get(obj.session_uid, (0, 0.0))
    return took > COARSE_OVER if n == brep.face_count() else None


# -- meshes, remembered ------------------------------------------------------
# The copies of a pattern hold the same B-rep each, and an undo or a rebuild often gives a body the shape it had a
# moment ago: the same shape at the same tolerances gives the same mesh, so the kernel is asked once. "The same"
# but for rounding: a copy was moved to its place and back, which changes the last digit of some numbers.
MESH_MEMORY = 64 * 1024 * 1024            # bytes of arrays kept; the longest unused go first
SAME_SHAPE = 1e-12                        # numbers this near (relative to those over 1) are the same
_meshes = collections.OrderedDict()       # _mesh_key -> (points, normals, triangles, corner normals or None,
                                          #               s it took, the B-rep's numbers)
_last_shape = [None, None, None]          # the text _shape read last, what it found


def _shape(text):
    """(digest of all in a B-rep's text but its decimal numbers, those numbers)."""
    if _last_shape[0] != text:
        words = text.split()
        try:
            at = [i for i, w in enumerate(words) if "." in w and w[0] in "-.0123456789"]   # (keywords have dots too)
            nums = np.array([words[i] for i in at], float)
            for i in at:
                words[i] = "."
            rest = " ".join(words)
        except ValueError:                # (no number after all: only the very same text then)
            nums, rest = np.zeros(0), text
        _last_shape[:] = text, hashlib.sha1(rest.encode()).digest(), nums
    return _last_shape[1:]


def _mesh_key(obj, brep, *settings, shape=None):
    """The key obj's mesh is remembered by: that of one of the same shape if there is one. None: not remembered (a
    textured body needs the kernel's triangles; one surface is meshed as quickly as it is compared)."""
    text = obj.get(PROP_BREP)
    if not isinstance(text, str) or "nproto_tex" in obj.keys() or brep.face_count() < 2:
        return None
    rest, nums = _shape(text) if shape is None else shape
    head = (rest, is_natural(obj)) + settings
    for key in reversed(_meshes):
        if key[:-1] == head:
            old = _meshes[key][5]
            if len(old) == len(nums) and np.all(np.abs(old - nums) <= SAME_SHAPE * np.maximum(1.0, np.abs(nums))):
                return key
    return head + (hashlib.sha1(nums.tobytes()).digest(),)


def _remember_mesh(key, *entry):
    _meshes.pop(key, None)
    _meshes[key] = entry + (sum(a.nbytes for a in entry if isinstance(a, np.ndarray)),)
    total = sum(m[-1] for m in _meshes.values())
    while total > MESH_MEMORY:
        total -= _meshes.popitem(last=False)[1][-1]


# -- meshes made elsewhere (importmesh) ---------------------------------------
# An entry is what _meshes holds first: (points, normals, triangles, corner normals or None, s it took).

def mesh_key(obj, brep, settings, shape=None):
    """(the key obj's exact mesh is remembered by or None, its B-rep's numbers). settings: body_settings. shape:
    _shape of its text, if known."""
    key = _mesh_key(obj, brep, *settings, False, shape=shape)
    return key, None if key is None else (shape or _shape(obj[PROP_BREP]))[1]


def remembered_mesh(key):
    """The entry of a mesh made of the same shape before, or None. key: mesh_key's."""
    hit = _meshes.get(key[0])
    return None if hit is None else hit[:5]


def kernel_mesh(brep, settings, refine=True):
    """The exact mesh of a B-rep as an entry, as _write_kernel_mesh makes it; None: not all triangles. Also run by
    the worker, in a Python without Blender."""
    t0 = time.perf_counter()
    pts, nrm, tris = _tessellate(brep, *settings, refine=refine)
    if not (isinstance(tris, np.ndarray) and tris.ndim == 2 and tris.shape[1] == 3):
        return None
    good = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    n_own = int(good[:LAST_RAW[0]].sum())
    tris = tris[good]
    loop_n = _corner_normals(brep, pts, nrm, tris, n_own, raw=_kept_corners(good))
    if loop_n is not None:
        loop_n = np.array(loop_n, np.float32).reshape(-1, 3)
    return (np.array(pts, np.float32), np.array(nrm, np.float32), tris.astype(np.int32), loop_n,
            time.perf_counter() - t0)


def put_mesh(obj, brep, key, entry, settings, full=True):
    """Give obj the mesh of an entry made with settings, and remember it. key: mesh_key's. full: these are its
    body_settings."""
    swap_mesh(obj, entry, settings)
    if full:
        _exact_cost[obj.session_uid] = (brep.face_count(), entry[4])
    if key[0] is not None:
        _remember_mesh(key[0], *entry, key[1])


def swap_mesh(obj, entry, settings):
    """Show the mesh of an entry made with settings (the same B-rep, finer or coarser)."""
    set_waits(obj, W_PREVIEW | W_DRAFT, False)
    _write_remembered(obj, *entry[:4])
    note_settings(obj, settings)
    rev, brep = _cache.get(obj.session_uid, (None, None))
    if brep is not None and rev == obj.get(PROP_REV):       # (not read for this alone: a large one takes long)
        from . import meshkeep
        meshkeep.note(obj, brep, settings, *entry[:5])


VIEW_SETTINGS = [None]  # f(obj, full settings) -> coarser ones when obj is small on screen, else None (meshdetail.py)


def _from_source(obj, brep, settings):
    """obj's mesh from one of the MESH_SOURCES, if one has it."""
    if "nproto_tex" in obj.keys():              # (a textured body needs the kernel's triangles, one run per face)
        return False
    for src in MESH_SOURCES:
        try:
            quick = src(obj, brep, settings[0], settings[1], settings[3])
        except Exception as exc:
            print("NURBS quick mesh:", exc)
            quick = None
        if quick is not None:
            _write_quick_mesh(obj, *quick)
            QUICK[obj.session_uid] = obj.get(PROP_REV)
            note_settings(obj, settings)
            return True
    return False


def write_at(obj, brep, settings):
    """obj's mesh made here and now with the given tolerances. -> the seconds it takes."""
    set_waits(obj, W_PREVIEW | W_DRAFT, False)
    t0 = time.perf_counter()
    if _from_source(obj, brep, settings):
        return time.perf_counter() - t0
    return _write_kernel_mesh(obj, brep, *settings, False)


def write_mesh(obj, brep, context=None, exact=False):
    """obj's mesh from its B-rep. exact: at once, whatever it takes (see _coarse_first)."""
    set_waits(obj, W_PREVIEW | W_DRAFT, False)
    full = body_settings(obj, context)
    small = None if exact or VIEW_SETTINGS[0] is None else VIEW_SETTINGS[0](obj, full)
    chord, angle, edge_angle, max_edge = small or full
    if _from_source(obj, brep, small or full):
        return
    first = False if DRAFT[0] or exact or small else _coarse_first(obj, brep)
    if first is not False and _mesh_key(obj, brep, chord, angle, edge_angle, max_edge, False) in _meshes:
        first = False                           # (the exact one is there already)
    if first is not False:
        t0 = time.perf_counter()
        _write_kernel_mesh(obj, brep, chord, angle, edge_angle, max_edge, True)
        if first or time.perf_counter() - t0 > COARSE_QUICK:
            from . import history
            history.drafted(obj)
            return
    took = _write_kernel_mesh(obj, brep, chord, angle, edge_angle, max_edge, DRAFT[0])
    if not DRAFT[0] and not small:
        _exact_cost[obj.session_uid] = (brep.face_count(), took)


def _write_kernel_mesh(obj, brep, chord, angle, edge_angle, max_edge, draft):
    """draft: a coarser mesh, for a live edit or until the exact one is written. -> the seconds it takes to make
    (also when it was remembered: the body's next shape has to be meshed)."""
    from . import meshkeep
    t0 = time.perf_counter()
    if draft and brep.face_count() > 1:
        chord, angle, edge_angle, max_edge = draft_settings(chord, angle, edge_angle, max_edge)
    elif draft:                     # half the triangles (27 -> 15 ms)
        chord, angle, edge_angle, max_edge = 2.0 * chord, 1.5 * angle, 1.5 * edge_angle, 2.0 * max_edge
    settings = chord, angle, edge_angle, max_edge
    note_settings(obj, settings)
    key = _mesh_key(obj, brep, *settings, bool(draft))
    hit = _meshes.get(key) if key is not None else None
    if hit is not None:
        _meshes.move_to_end(key)
        _write_remembered(obj, *hit[:4])
        if not draft:
            meshkeep.note(obj, brep, settings, *hit[:5])
        return hit[4]
    pts, nrm, tris = _tessellate(brep, chord, angle, edge_angle, max_edge, natural=is_natural(obj),
                                 grid="nproto_tex" not in obj.keys(), refine=PROP_PIECE not in obj)
    me = obj.data
    me.clear_geometry()
    textured = "nproto_tex" in obj.keys()       # B-rep face materials and UVs (facetex), after the mesh
    if textured:
        all_faces, n_raw = [list(map(int, t)) for t in tris], LAST_RAW[0]
    # a face using one vertex twice (the kernel's mesh of a closed seam can have
    # them) is not kept by Blender: drop it here so the per-corner normals
    # below count the same corners as the mesh
    n_own, raw = LAST_RAW[0], None
    if isinstance(tris, np.ndarray) and tris.ndim == 2 and tris.shape[1] == 3:
        good = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
        n_own = int(good[:n_own].sum())
        raw = _kept_corners(good)
        faces = tris = tris[good]
        _fill_mesh(me, pts, tris)
    else:
        faces = [list(map(int, t)) for t in tris]
        n_own = sum(1 for f in faces[:n_own] if len(set(f)) == len(f))
        faces = [f for f in faces if len(set(f)) == len(f)]
        me.from_pydata(pts.tolist(), [], faces)
        me.update()
    loop_n, shaded = None, False
    try:
        me.shade_smooth()
        loop_n = _corner_normals(brep, pts, nrm, faces, n_own, draft, raw)
        if loop_n is None or len(loop_n) != len(me.loops):
            # (a wrong-length list crashes Blender inside normals_split_custom_set)
            me.normals_split_custom_set_from_vertices(nrm.tolist())
        else:
            me.normals_split_custom_set(loop_n)
        shaded = True
    except Exception as exc:
        print("NURBS normals:", exc)
    me.update()
    took = time.perf_counter() - t0
    if key is not None and shaded and isinstance(tris, np.ndarray) and tris.ndim == 2 and tris.shape[1] == 3:
        if loop_n is not None:
            loop_n = np.array(loop_n, np.float32).reshape(-1, 3) if len(loop_n) == len(me.loops) else None
        _remember_mesh(key, np.array(pts, np.float32), np.array(nrm, np.float32), tris.astype(np.int32), loop_n, took,
                       _shape(obj[PROP_BREP])[1])
    if not (draft or textured) and shaded and isinstance(tris, np.ndarray) and tris.ndim == 2 and tris.shape[1] == 3:
        meshkeep.note(obj, brep, settings, pts, nrm, tris, loop_n, took)
    if textured:
        from . import facetex
        LAST_RAW[0] = n_raw
        facetex.apply(obj, brep, pts, all_faces)
    from .pivot import remember
    remember(obj)              # (Set Origin / Apply Transform move the mesh: pivot.py follows with the B-rep)
    return took


def _write_remembered(obj, pts, nrm, tris, loop_n):
    """The mesh _write_kernel_mesh made of the same B-rep before, again."""
    me = obj.data
    me.clear_geometry()
    _fill_mesh(me, pts, tris)
    me.shade_smooth()
    if loop_n is not None and len(loop_n) == len(me.loops):
        me.normals_split_custom_set(loop_n.tolist())
    else:
        me.normals_split_custom_set_from_vertices(nrm.tolist())
    me.update()
    from .pivot import remember
    remember(obj)


CREASE_DEG = 30.0
SHARP_DEG = 2.0     # a B-rep edge whose faces bend more than this shades sharp, however shallow


DRAFT = [False]     # a live drag (Face CVs): a coarser mesh, its crease corners shaded from the triangles
                    # (_draft_normals: no kernel feet); exact once it settles
DRAFT_SAME = 10.0   # degrees: the kernel's own normal this near to the triangles' mean is kept


def _draft_normals(P, nrm, A, tri_n, crease):
    """Per-corner normals of a draft mesh, the kernel not asked: at a crease vertex the mean (by corner angle)
    of the triangles round it that lean less than CREASE_DEG from the corner's own, so a cylinder's wall shades
    round right up to its sharp rim. Where that agrees with the kernel's normal, that one: no crease after all."""
    flat, tri_of = A.ravel(), np.repeat(np.arange(len(A)), 3)
    out = np.asarray(nrm, float)[flat]
    # at a crease the kernel's normal is a mean of the faces', away from all of them: one that some triangle has
    # is a smooth face's, only its other triangles there are long and lean off it
    agree = np.sum(tri_n[tri_of] * out, axis=1) > np.cos(np.radians(DRAFT_SAME)) * np.linalg.norm(out, axis=1)
    crease = crease & (np.bincount(flat[agree], minlength=len(P)) == 0)
    at = np.nonzero(crease[flat])[0]
    at = at[np.argsort(flat[at], kind="stable")]             # the corners at crease vertices, one vertex after another
    V = flat[at]
    size = np.bincount(V, minlength=len(P))
    start = np.searchsorted(V, np.arange(len(P)))
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1), 1e-300)[:, None]
    k = at % 3
    t = tri_of[at]
    e1, e2 = unit(P[A[t, (k + 1) % 3]] - P[V]), unit(P[A[t, (k + 2) % 3]] - P[V])
    w = np.arccos(np.clip(np.sum(e1 * e2, axis=1), -1.0, 1.0))
    one = np.repeat(np.arange(len(at)), size[V])             # every pair of corners at the same vertex
    other = start[V[one]] + np.arange(len(one)) - np.repeat(np.cumsum(size[V]) - size[V], size[V])
    near = np.sum(tri_n[t[one]] * tri_n[t[other]], axis=1) > np.cos(np.radians(CREASE_DEG))
    one, other = one[near], other[near]
    mean = np.stack([np.bincount(one, w[other] * tri_n[t[other], c], len(at)) for c in range(3)], axis=1)
    ln = np.linalg.norm(mean, axis=1)
    mean = np.where((ln > 1e-12)[:, None], mean / np.maximum(ln, 1e-300)[:, None], tri_n[t])
    same = np.sum(mean * unit(out[at]), axis=1) > np.cos(np.radians(DRAFT_SAME))
    out[at[~same]] = mean[~same]
    return out


def _triangle_faces(faces, lo, hi, C, ks, n_raw):
    """The face each of some triangles lies on (C: their middles, ks: their places in the mesh, ascending):
    the one whose box (lo, hi) holds the middle, the nearest where several do (or none does). The kernel's
    triangles, the first n_raw (None: not known), come in one run per face, so between two of the same face
    nothing needs asking -- a closest point per triangle was most of the time on a body with many faces."""
    inside = np.ones((len(C), len(lo)), bool)
    for c in range(3):
        inside &= (lo[None, :, c] <= C[:, c, None]) & (C[:, c, None] <= hi[None, :, c])
    count = inside.sum(axis=1)
    fk = np.where(count == 1, np.argmax(inside, axis=1), -1)

    def ask(m):
        if fk[m] < 0:
            cand = np.nonzero(inside[m])[0].tolist() or range(len(faces))
            c = tuple(map(float, C[m]))
            fk[m] = min(cand, key=lambda i: faces[i].closest_point(c)[1])
        return fk[m]
    last = int(np.searchsorted(ks, n_raw)) - 1 if n_raw else -1
    if last > 0:
        ask(0)
        ask(last)
        known = np.nonzero(fk[:last + 1] >= 0)[0].tolist()
        stack = [(a, b) for a, b in zip(known[:-1], known[1:]) if b - a > 1]
        while stack:
            a, b = stack.pop()
            if fk[a] == fk[b]:
                m = np.arange(a + 1, b)
                fk[m[inside[m, fk[a]]]] = fk[a]
            else:
                mid = (a + b) // 2
                ask(mid)
                stack += [q for q in ((a, mid), (mid, b)) if q[1] - q[0] > 1]
    for m in np.nonzero(fk < 0)[0].tolist():
        ask(m)
    return fk


MANY_FEET = 120     # crease vertices on one face from which finding their feet all at once (numpy) is quicker


def _crease_normals(sm, faces, fi, surf_cache, flat_n, P, vs, tn):
    """_crease_normal for many corners of face fi: at the vertices vs, turned like the triangles' normals tn."""
    uv_, first, inv = np.unique(vs, return_index=True, return_inverse=True)
    n = None
    if len(uv_) >= MANY_FEET:
        try:
            s = surf_cache.setdefault(fi, faces[fi].surface())
            if not s.is_planar(1e-9):
                from . import surfeval
                E = surfeval.Surf(s)
                Q = P[uv_]
                uv = E.feet(Q)
                D = E.at(uv[:, 0], uv[:, 1], 1)
                n, _ = surfeval.normals(D)
                off = np.linalg.norm(D[0, 0] - Q, axis=1) > 1e-4 * (float(np.ptp(Q, axis=0).max()) or 1.0)
                for m in np.nonzero(off | (np.linalg.norm(n, axis=1) < 0.5))[0].tolist():  # (a foot missed, a pole)
                    n[m] = _crease_normal(sm, faces, fi, surf_cache, flat_n, Q[m], tn[first[m]])
        except Exception:
            n = None
    if n is None:
        n = np.array([_crease_normal(sm, faces, fi, surf_cache, flat_n, P[v], tn[k])
                      for v, k in zip(uv_.tolist(), first.tolist())], float)
    n = n[inv.ravel()]
    n[np.einsum("ij,ij->i", n, tn) < 0] *= -1.0
    return n


def _face_boxes(faces):
    lo, hi = (np.array(b, float) for b in zip(*(f.bounding_box() for f in faces)))
    pad = 1e-6 * (np.linalg.norm(hi - lo, axis=1)[:, None] + 1e-9) + 1e-9
    return lo - pad, hi + pad


def _ask_normals(brep, P, T, tri, tn, ask, N):
    """Set N[i, j] for the (i, j) of ask: the exact normal of the face that triangle tri[i] lies on, at its corner j."""
    sm, _ = _k()
    faces = brep.faces()
    at = sorted({i for i, _ in ask})
    fk = _triangle_faces(faces, *_face_boxes(faces), P[T[tri[at]]].mean(axis=1), np.arange(len(at)), None)
    face, surf_cache, flat_n = dict(zip(at, fk.tolist())), {}, {}
    for i, j in ask:
        N[i, j] = _crease_normal(sm, faces, face[i], surf_cache, flat_n, P[T[tri[i], j]], tn[i])


def _own_normals(brep, pts, nrm, tris, raw):
    """Per-corner normals, (m, 3, 3), from those the kernel's mesh has (raw: _raw_corners): at a vertex where one of
    them leans more than half SHARP_DEG from the kernel's mean there (or that stands against a triangle), every corner gets its own face's, turned like
    its triangle. The repairs' triangles (an edge flipped, a crack filled) take the one of the normals at the
    vertex that is nearest to their own; where that is far off (a face the kernel could not mesh, filled by the
    repairs: only its neighbours' normals are there) the face they lie on is asked. None: every vertex is smooth; False: not to be had this way."""
    T = np.asarray(tris)
    if raw is None or T.ndim != 2 or T.shape[1] != 3 or not len(T):
        return False
    T0, N0 = raw
    l0 = np.linalg.norm(N0, axis=2)
    if l0.min() < 0.5:
        return False
    # (a crease inside a face: the kernel has one normal there, of either side)
    if any(_may_fold(s) and _crease_pieces(s, CREASE_DEG, only_ask=True) for s in (f.surface() for f in brep.faces())):
        return False
    P, mean = np.asarray(pts, float), np.asarray(nrm, float)
    N0 = N0 / l0[..., None]
    mean = mean / np.maximum(np.linalg.norm(mean, axis=1), 1e-300)[:, None]
    lean = np.einsum("ijk,ijk->ij", N0, mean[T0]) < np.cos(np.radians(0.5 * SHARP_DEG))
    crease = np.zeros(len(P), bool)
    crease[T0[lean]] = True
    a = P.take(T[:, 0], axis=0)
    tn = np.cross(P.take(T[:, 1], axis=0) - a, P.take(T[:, 2], axis=0) - a)
    tn /= np.maximum(np.linalg.norm(tn, axis=1), 1e-300)[:, None]
    # (also where the kernel's normal stands against a triangle: all of a point's can, the other way round together)
    crease[T[np.einsum("ijk,ik->ij", mean[T], tn) < 0.0]] = True
    if not crease.any():
        return None
    out = np.asarray(nrm, float)[T]
    on = crease[T]
    tri = np.nonzero(on.any(axis=1))[0]
    tn = tn[tri]
    own = np.zeros(len(tri), bool)
    at = np.minimum(tri, len(T0) - 1)
    own[:] = (tri < len(T0)) & (T0[at] == T[tri]).all(axis=1)
    N = N0[at]
    # the corners whose own normal leans far off their triangle (a strip thinner than the bulge of its edges, along a
    # crease: it lies like the face beside it), and the repairs' triangles: the fitting one of those at the vertex
    cos_c = np.cos(np.radians(CREASE_DEG))
    fit = np.abs(np.einsum("ijk,ik->ij", N, tn))
    look = np.argwhere(on[tri] & ((fit < cos_c) | ~own[:, None]))
    if len(look):
        V = T0.ravel()
        corners = np.nonzero(crease[V])[0]
        corners = corners[np.argsort(V[corners], kind="stable")]
        V, M = V[corners], N0.reshape(-1, 3)[corners]
        vs = T[tri[look[:, 0]], look[:, 1]]
        ask = []
        for (i, j), a, b in zip(look.tolist(), np.searchsorted(V, vs).tolist(), np.searchsorted(V, vs, "right").tolist()):
            c = M[a:b] @ tn[i]
            if own[i]:
                if c.max() > fit[i, j] + 1e-3:
                    N[i, j] = M[a + int(np.argmax(c))]
            elif b > a and c.max() > cos_c:
                N[i, j] = M[a + int(np.argmax(c))]
            else:
                ask.append((i, j))
        if ask:
            _ask_normals(brep, P, T, tri, tn, ask, N)
    N = np.where((np.einsum("ijk,ik->ij", N, tn) < 0.0)[..., None], -N, N)
    out[tri] = np.where(on[tri][..., None], N, out[tri])
    return out


def _corner_normals(brep, pts, nrm, tris, n_raw=None, draft=False, raw=None):
    """Per-corner normals that keep B-rep creases sharp. The tessellator shares
    one vertex (with ONE averaged normal) between faces meeting at an edge, so
    a 90 degree cap rim would shade as if rounded. At such crease vertices each
    triangle gets the exact normal of its own face. None = no creases. n_raw:
    how many of the first triangles are the kernel's own (one run per face).
    draft: quickly, from the triangles alone (_draft_normals). raw: the kernel's triangles with their corners' own
    normals (_kept_corners): what is asked from the kernel point by point below is then known (_own_normals)."""
    if brep.face_count() < 2 or not len(tris):
        return None
    try:
        own = _own_normals(brep, pts, nrm, tris, raw)
    except Exception as exc:
        print("NURBS corner normals:", exc)
        own = False
    if own is not False:
        return None if own is None else own.reshape(-1, 3).tolist()     # (Blender takes an array 7 times slower)
    P = np.asarray(pts, float)
    array = isinstance(tris, np.ndarray) and tris.ndim == 2 and tris.shape[1] == 3
    T = tris if array else [list(map(int, t)) for t in tris]
    array = array or all(len(t) == 3 for t in T)
    cos_c = np.cos(np.radians(CREASE_DEG))
    crease = np.zeros(len(P), bool)
    if array:
        A = np.array(T, int)
        tri_n = np.cross(P[A[:, 1]] - P[A[:, 0]], P[A[:, 2]] - P[A[:, 0]])
        ln = np.linalg.norm(tri_n, axis=1)
        tri_n /= np.where(ln > 0, ln, 1.0)[:, None]
        flat, tri_of = A.ravel(), np.repeat(np.arange(len(A)), 3)
        # a vertex whose triangles all lie within half the crease angle of their mean is no crease;
        # only the others get the pairwise test (triangles of no area have no normal: left out)
        real = ln[tri_of] > 1e-14 * max(float(ln.max()), 1e-300)
        mean = np.stack([np.bincount(flat[real], tri_n[tri_of[real], c], len(P)) for c in range(3)], 1)
        ml = np.linalg.norm(mean, axis=1)
        mean /= np.where(ml > 0, ml, 1.0)[:, None]
        worst = np.full(len(P), np.inf)
        np.minimum.at(worst, flat[real], (tri_n[tri_of[real]] * mean[flat[real]]).sum(1))
        count = np.bincount(flat[real], minlength=len(P))
        order = np.argsort(flat, kind="stable")
        starts = np.searchsorted(flat[order], np.arange(len(P) + 1))
        for v in np.nonzero((count > 1) & (worst < np.cos(np.radians(CREASE_DEG / 2))))[0]:
            ks = tri_of[order[starts[v]:starts[v + 1]]]
            N_ = tri_n[ks[ln[ks] > 1e-14 * max(float(ln.max()), 1e-300)]]
            crease[v] = len(N_) > 1 and (N_ @ N_.T).min() < cos_c
        # a vertex whose triangles all lie on one face can still carry the
        # tessellator's normal averaged with a face across a crease (the crack
        # repair took that face's triangles off it: a fillet's run-out sliver
        # met by a wall at 90 degrees shaded as spikes 45 degrees off)
        Nk = np.asarray(nrm, float)
        Nk = Nk / np.maximum(np.linalg.norm(Nk, axis=1), 1e-300)[:, None]
        crease |= (count > 0) & ((Nk * mean).sum(1) < np.cos(np.radians(CREASE_DEG / 2)))
        if draft:
            return _draft_normals(P, nrm, A, tri_n, crease).tolist() if crease.any() else None
    else:
        tri_n = []
        for t in T:
            n = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
            tri_n.append(n / (np.linalg.norm(n) or 1.0))
        tri_n = np.array(tri_n)
        inc = [[] for _ in range(len(P))]
        for k, t in enumerate(T):
            for v in t:
                inc[v].append(k)
        cos_h = np.cos(np.radians(CREASE_DEG / 2))
        for v, ks in enumerate(inc):
            if len(ks) > 1:
                N_ = tri_n[ks]
                if (N_ @ N_.T).min() < cos_c:
                    crease[v] = True
            if ks and not crease[v]:            # (as above: the kernel's normal off its own triangles)
                m_, n_ = tri_n[ks].sum(0), np.asarray(nrm[v], float)
                crease[v] = m_ @ n_ < cos_h * (np.linalg.norm(m_) * np.linalg.norm(n_) or 1.0)
    bends = _edge_bends(brep)
    if crease.any():
        crease = _true_creases(brep, P, crease, bends=bends)
    crease |= _shallow_crease_vertices(P, bends)
    if not crease.any():
        return None
    sm, _ = _k()
    faces = brep.faces()
    # which face a triangle lies on: the nearest of the faces whose box holds
    # its middle (all of them only when none does)
    lo_all, hi_all = _face_boxes(faces)
    surf_cache, flat_n = {}, {}
    face_of = {}
    if array:                                       # the smooth corners at once, the crease ones below
        out = np.asarray(nrm, float)[np.array(T, int)].reshape(-1, 3)
        A = np.array(T, int)
        ks = np.nonzero(crease[A].any(1))[0]
        fk = _triangle_faces(faces, lo_all, hi_all, P[A[ks]].mean(axis=1), ks, n_raw)
        for fi in np.unique(fk).tolist():
            kf = ks[fk == fi]
            on = crease[A[kf]]
            kk = np.repeat(kf, 3).reshape(-1, 3)[on]                # one entry per crease corner of this face
            jj = np.broadcast_to(np.arange(3), (len(kf), 3))[on]
            out[3 * kk + jj] = _crease_normals(sm, faces, fi, surf_cache, flat_n, P, A[kk, jj], tri_n[kk])
        return out.tolist()
    loops = []
    for k, t in enumerate(T):
        if any(crease[v] for v in t) and k not in face_of:
            c = P[t].mean(axis=0)
            cand = np.nonzero(np.all((lo_all <= c) & (c <= hi_all), axis=1))[0]
            cand = cand if len(cand) else range(len(faces))
            face_of[k] = int(cand[0]) if len(cand) == 1 else \
                min(cand, key=lambda i: faces[i].closest_point(tuple(c))[1])
    for k, t in enumerate(T):
        for v in t:
            if not crease[v]:
                loops.append(tuple(nrm[v]))
                continue
            fi = face_of[k]
            f = faces[fi]
            s = surf_cache.setdefault(fi, f.surface())
            try:
                if fi not in flat_n:            # a flat face has one normal: no foot to search for
                    flat_n[fi] = None
                    if s.is_planar(1e-9):
                        (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
                        flat_n[fi] = np.array(f.outward_normal_at_uv(0.5 * (u0 + u1), 0.5 * (v0 + v1)), float)
                if flat_n[fi] is not None:
                    n = flat_n[fi].copy()
                else:
                    try:                        # the kernel's own foot point (a grid search in Python was slow)
                        w = sm.surface_closest_point(s, tuple(map(float, P[v])))[1][0]
                        uv = (float(w.x), float(w.y)) if hasattr(w, "x") else (float(w[0]), float(w[1]))
                    except Exception:
                        uv = _square_foot(s, P[v], None)
                    n = np.array(f.outward_normal_at_uv(*uv), float)
                n /= np.linalg.norm(n) or 1.0
                if n @ tri_n[k] < 0:
                    n = -n
            except Exception:
                n = tri_n[k]
            loops.append(tuple(n))
    return loops


def _may_fold(surf):
    """Whether a face's surface can have a crease inside: a knot as multiple
    as the degree (a rational circle's are too, though it is smooth there)."""
    _, ext = _k()
    try:
        d = ext.surface_cvs(surf)
    except Exception:
        return True
    for key, p in (("knots_u", d["degree_u"]), ("knots_v", d["degree_v"])):
        k = np.asarray(d[key], float)
        inner = k[(k > k[0]) & (k < k[-1])]
        if len(inner) and np.unique(inner, return_counts=True)[1].max() >= p:
            return True
    return False


_bends = collections.OrderedDict()     # what decides an edge's bend (_edge_bends) -> (smallest, largest)
BENDS = 20000                          # edges kept; the longest unused go first


def _side(face):
    """All of a face that the normal at a point of it depends on."""
    _, ext = _k()
    s = face.surface()
    d = ext.surface_cvs(s)
    (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
    h = hashlib.sha1(repr((d["degree_u"], d["degree_v"], d["count_u"], d["count_v"])).encode())
    for x in (d["points"], d["weights"] or (), d["knots_u"], d["knots_v"],
              face.outward_normal_at_uv(0.5 * (u0 + u1), 0.5 * (v0 + v1))):
        h.update(np.array(x, float).tobytes())
    return h.digest()


def _edge_bends(brep, m=7, n=120):
    """Per B-rep edge: (n points along it or None, how many faces it joins,
    the smallest and largest bend in degrees between its two faces' exact
    normals at m points along it -- None where they could not be found)."""
    sm, _ = _k()
    out, sides = [], {}
    for e in brep.edges():
        try:
            t0, t1 = e.parameter_range()
            pts = np.array([e.point_at(t0 + (t1 - t0) * i / (n - 1)) for i in range(n)], float)
        except Exception:
            try:  # some edges (e.g. fillet rails) only evaluate through their curve
                c = e.curve()
                t0, t1 = c.parameter_range()
                pts = np.array([c.evaluate(t0 + (t1 - t0) * i / (n - 1)) for i in range(n)], float)
            except Exception:
                pts = None
        fs = e.faces()
        lo = hi = None
        key = None
        if len(fs) == 2 and pts is not None:
            try:                            # (an edit leaves most edges alone: the very same numbers, the same bend)
                for f in fs:
                    if f not in sides:
                        sides[f] = _side(f)
                key = hashlib.sha1(pts.tobytes() + b"".join(sides[f] for f in fs)).digest(), m
            except Exception:
                key = None
        if key is not None and key in _bends:
            _bends.move_to_end(key)
            lo, hi = _bends[key]
        elif len(fs) == 2 and pts is not None:
            try:
                ss = [f.surface() for f in fs]
                bends = []
                for p in pts[np.linspace(2, n - 3, m).astype(int)]:
                    ns = []
                    for f, s in zip(fs, ss):
                        w = sm.surface_closest_point(s, tuple(map(float, p)))[1][0]
                        uv = (float(w.x), float(w.y)) if hasattr(w, "x") else (float(w[0]), float(w[1]))
                        nv = np.array(f.outward_normal_at_uv(*uv), float)
                        ns.append(nv / (np.linalg.norm(nv) or 1.0))
                    bends.append(math.degrees(math.acos(min(1.0, max(-1.0, float(ns[0] @ ns[1]))))))
                lo, hi = min(bends), max(bends)
                if key is not None:
                    _bends[key] = lo, hi
                    if len(_bends) > BENDS:
                        _bends.popitem(last=False)
            except Exception:
                lo = hi = None
        out.append((pts, len(fs), lo, hi))
    return out


def _shallow_crease_vertices(P, bends):
    """The vertices lying on B-rep edges whose faces bend by more than
    SHARP_DEG but (somewhere) by less than the triangle test sees: a 26 deg
    bevel meeting a flat bottom would shade as if rounded. A vertex is on the
    edge when it is within the chord's sagitta of the edge's polyline."""
    out = np.zeros(len(P), bool)
    edges = [pts for pts, nf, lo, hi in bends
             if pts is not None and nf == 2 and hi is not None
             and hi > SHARP_DEG and lo < CREASE_DEG + 5.0]
    if not edges or not len(P):
        return out
    P = np.asarray(P, float)
    lo_, hi_ = P.min(axis=0), P.max(axis=0)
    eps = 1e-6 * (float(np.linalg.norm(hi_ - lo_)) or 1.0)
    for pts in edges:
        a, b = pts[:-1], pts[1:]
        d = b - a
        L2 = np.einsum("ij,ij->i", d, d)
        # the chord cuts inside a curved edge: a vertex on the curve may lie up
        # to the sagitta off it, an eighth of the samples' second difference
        # (twice that here, and the larger of the segment's two ends)
        t_ = np.zeros(len(pts), float)
        t_[1:-1] = np.linalg.norm(pts[2:] - 2.0 * pts[1:-1] + pts[:-2], axis=1)
        t_[0], t_[-1] = t_[1], t_[-2]
        sag = 0.25 * np.maximum(t_[:-1], t_[1:]) + eps
        real = L2 > 0.0
        a, d, L2, sag = a[real], d[real], L2[real], sag[real]
        if not len(a):
            continue
        pad = 1.001 * float(sag.max())              # only the vertices in the edge's own box, against all its chords
        near = np.nonzero(np.all((P >= pts.min(axis=0) - pad) & (P <= pts.max(axis=0) + pad), axis=1) & ~out)[0]
        for ids in np.array_split(near, len(near) // 1024 + 1):
            q = P[ids][:, None] - a
            t = np.clip(np.einsum("ijk,jk->ij", q, d) / L2, 0.0, 1.0)
            q -= t[..., None] * d
            out[ids[(np.einsum("ijk,ijk->ij", q, q) <= sag * sag).any(axis=1)]] = True
    return out


def _true_creases(brep, P, crease, band=0.01, m=7, bends=None):
    """The crease vertices the B-rep confirms. A thin triangle on a curved
    face can lean far off the surface, so the triangle test also flags smooth
    places: along finely sampled edges, by a SubD body's sliver knots (the
    jack: 330-880 vertices, none a crease). A vertex within band of an edge's
    length from it stays a crease only when that edge's two faces bend by
    more than CREASE_DEG at one of m points along it; a vertex away from
    every edge only when some face can fold inside. Anything unsure keeps
    the triangles' verdict. bends: _edge_bends(brep, m), if already found."""
    if bends is None:
        bends = _edge_bends(brep, m)
    S, B, sharp_rows = [], [], []
    for pts, nf, lo, hi in bends:
        if pts is None:
            return crease
        sharp = nf > 2 or (nf == 2 and (hi is None or hi > CREASE_DEG))
        L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        S.append(pts)
        B.append(np.full(len(pts), band * L))
        sharp_rows.append(np.full(len(pts), sharp))
    if not S:
        return crease
    S, B, sharp_rows = np.vstack(S), np.concatenate(B), np.concatenate(sharp_rows)
    cand = np.nonzero(crease)[0]
    Q = P[cand]
    k = nearest_within(S, Q, B.max())
    near_any = np.linalg.norm(Q - S[k], axis=1) <= B[k]
    near_sharp = np.zeros(len(cand), bool)
    if sharp_rows.any():
        Ss, Bs = S[sharp_rows], B[sharp_rows]
        k = nearest_within(Ss, Q, Bs.max())
        near_sharp = np.linalg.norm(Q - Ss[k], axis=1) <= Bs[k]
    keep = near_sharp.copy()
    inner = ~near_any
    if inner.any() and any(_may_fold(f.surface()) for f in brep.faces()):
        keep |= inner
    out = np.zeros_like(crease)
    out[cand[keep]] = True
    return out


def _square_foot(*args):
    from .square import _foot           # (here, not above: the worker has no Blender for it)
    return _foot(*args)


def _crease_normal(sm, faces, fi, surf_cache, flat_n, p, tri_n):
    """The exact normal of face fi at point p (on a crease), turned like the triangle's."""
    f = faces[fi]
    s = surf_cache.setdefault(fi, f.surface())
    try:
        if fi not in flat_n:                    # a flat face has one normal: no foot to search for
            flat_n[fi] = None
            if s.is_planar(1e-9):
                (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
                flat_n[fi] = np.array(f.outward_normal_at_uv(0.5 * (u0 + u1), 0.5 * (v0 + v1)), float)
        if flat_n[fi] is not None:
            n = flat_n[fi].copy()
        else:
            try:                                # the kernel's own foot point
                w = sm.surface_closest_point(s, tuple(map(float, p)))[1][0]
                uv = (float(w.x), float(w.y)) if hasattr(w, "x") else (float(w[0]), float(w[1]))
            except Exception:
                uv = _square_foot(s, p, None)
            n = np.array(f.outward_normal_at_uv(*uv), float)
        n /= np.linalg.norm(n) or 1.0
        return -n if n @ tri_n < 0 else n
    except Exception:
        return tri_n


def set_geometry(obj, geom, context=None):
    sm, _ = _k()
    obj[PROP_NATURAL] = 0 if isinstance(geom, sm.Brep) else 1
    brep = to_brep(geom)
    obj[PROP_BREP] = brep_to_text(brep)
    obj[PROP_REV] = _new_rev(obj)
    obj[PROP_DISP] = json.dumps(_display_data(brep))
    _cache[obj.session_uid] = (obj[PROP_REV], brep)
    set_detail(obj, 1.0)
    write_mesh(obj, brep, context)


def _expect_jobs():
    """There is NURBS geometry to work on: have kernel processes ready for the next command."""
    if not bpy.app.background:
        from . import jobs
        jobs.warm()


def new_object(context, name, geom, matrix=None):
    _expect_jobs()
    me = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, me)
    coll = context.collection or context.scene.collection
    coll.objects.link(obj)
    if matrix is not None:
        obj.matrix_world = matrix
    try:
        set_geometry(obj, geom, context)
    except Exception:
        _discard(obj)          # no empty object left behind (and no undo step to remove it)
        raise
    return obj


def _discard(obj):
    me = obj.data
    bpy.data.objects.remove(obj)
    if me is not None and me.users == 0:
        bpy.data.meshes.remove(me)


def new_object_text(context, name, text, matrix=None, detail=1.0, size=None, like=(), mesh=None):
    """New NURBS object from kernel ASCII brep text (local space = matrix). detail, size, like, mesh: see
    set_geometry_text."""
    _expect_jobs()
    me = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, me)
    coll = context.collection or context.scene.collection
    coll.objects.link(obj)
    if matrix is not None:
        obj.matrix_world = matrix
    try:
        set_geometry_text(obj, text, context, keep_untrimmed=False, detail=detail, size=size, like=like, mesh=mesh)
    except Exception:
        _discard(obj)
        raise
    return obj


def display(obj):
    rev = obj.get(PROP_REV, 0)
    hit = _disp_cache.get(obj.session_uid)
    if hit and hit[0] == rev:
        return hit[1]
    try:
        d = json.loads(obj.get(PROP_DISP, "{}"))
    except ValueError:
        d = {}
    _disp_cache[obj.session_uid] = (rev, d)
    return d


def shown(obj):
    """display(), or the preview's while obj shows one: for drawing only (features read display())."""
    return (PREVIEWS.get(obj.session_uid) if waits(obj, W_PREVIEW) else None) or display(obj)


def shared_edges(obj):
    """Indices (into display edges / brep.edges()) of edges between two faces."""
    d = display(obj)
    if "shared" not in d:
        d["shared"] = [i for i, e in enumerate(get_brep(obj).edges()) if len(e.faces()) == 2]
    return d["shared"]


def retessellate(obj, context=None):
    write_mesh(obj, get_brep(obj), context, exact=True)
