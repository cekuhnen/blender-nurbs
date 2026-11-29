"""Rhino .3dm import (openNURBS, compiled into the kernel module).

Reads breps (polysurfaces and solids), extrusions and surfaces as exact
trimmed NURBS objects, curves as NURBS curve objects, meshes as meshes and
SubD objects as Subdivision Surface cages, with layers, blocks and units:

* Faces -- each face's NURBS surface with Rhino's own trim curves: the face
  is trimmed in its (u, v) with the trims as they are, and its edges are
  lifted from them. Faces whose NURBS form has another parameterization than
  the surface the trims were drawn on (a revolution's angle), or whose UV
  trimming the kernel refuses, are trimmed with their 3D edges instead (as
  STEP import does). An untrimmed face is its whole surface.
* Bodies -- the faces of a brep are sewn back together within the file's
  tolerance (closed polysurfaces come back as closed solids). A brep that is
  one untrimmed surface becomes a natural surface (Edit CVs, Rebuild, Match
  and the other surface tools work on it as on a surface made here).
* Curves -- exact: a uniform clamped curve keeps Rhino's CVs, a periodic
  uniform one becomes a cyclic spline with them; other knot vectors (which
  Blender's splines cannot hold) become Bezier-knot splines of the same shape.
* Meshes -- plain meshes (with their texture coordinates). SubD -- its control
  net with a Subdivision Surface modifier, creased edges at crease 1.0: ready
  for SubD to BREP.
* Layers -- nested collections, hidden layers hidden. Blocks -- one collection
  per block definition, placed by collection-instance empties. Object names,
  colours, materials (their diffuse colour) and user strings come along.
* Units -- the file's unit system is converted to the scene's.

Faces are built and sewn in millimetres (the kernel's tolerances suit
part-sized numbers), then each body is scaled to Blender units.
"""

import math
import os
import time

import numpy as np

from . import store

# --------------------------------------------------------------------------
# NURBS data (dicts from blender_ext.read_3dm) -> kernel geometry
# --------------------------------------------------------------------------

TRIM_SINGULAR = 4          # ON_BrepTrim::TYPE singular (a pole)
LOOP_OUTER = 1             # ON_BrepLoop::TYPE outer


def _span(K):
    a, b = float(K[0]), float(K[-1])
    return a, (b - a) or 1.0


def _norm(K):
    a, d = _span(K)
    return [(float(k) - a) / d for k in K]


def _reverse_curve(c):
    K = c["knots"]
    a, b = K[0], K[-1]
    return {**c, "points": list(c["points"])[::-1], "weights": list(c["weights"])[::-1],
            "knots": [a + b - k for k in reversed(K)]}


def surface_grid(sd, scale=1.0):
    """(du, dv, P (nu, nv, 3), W (nu, nv) or None, Uu, Uv) of a surface dict."""
    nu, nv = sd["count_u"], sd["count_v"]
    P = np.array(sd["points"], float).reshape(nu, nv, 3) * scale
    W = np.array(sd["weights"], float).reshape(nu, nv) if sd["weights"] else None
    return sd["degree_u"], sd["degree_v"], P, W, list(sd["knots_u"]), list(sd["knots_v"])


def kernel_surface(ext, sd, scale=1.0, flip=False):
    """Kernel B-spline surface of a surface dict, knots normalized to [0, 1];
    flip reverses u (the face's normal is the other side of the surface's)."""
    du, dv, P, W, Uu, Uv = surface_grid(sd, scale)
    Uu, Uv = _norm(Uu), _norm(Uv)
    if flip:
        P = P[::-1]
        W = W[::-1] if W is not None else None
        Uu = [1.0 - u for u in reversed(Uu)]
    nu, nv = P.shape[:2]
    pts = [tuple(map(float, P[i, j])) for i in range(nu) for j in range(nv)]
    rational = W is not None and np.abs(W - 1.0).max() > 1e-12
    return ext.surface_from_cvs(int(du), int(dv), pts, Uu, Uv,
                                [float(w) for w in W.reshape(-1)] if rational else None)


def kernel_curve(ext, cd, scale=1.0):
    pts = [tuple(float(x) * scale for x in p) for p in cd["points"]]
    W = [float(w) for w in cd["weights"]] if cd["weights"] else None
    if W is not None and max(abs(w - 1.0) for w in W) <= 1e-12:
        W = None
    return ext.curve_from_cvs(int(cd["degree"]), pts, [float(k) for k in cd["knots"]], W)


def uv_curve(ext, cd, sd, flip=False):
    """Kernel UV curve of a trim dict, in the normalized (and flipped) (u, v)
    of kernel_surface(sd, flip=flip)."""
    a, du = _span(sd["knots_u"])
    c, dv = _span(sd["knots_v"])
    pts = []
    for p in cd["points"]:
        u, v = (p[0] - a) / du, (p[1] - c) / dv
        pts.append((1.0 - u if flip else u, v))
    W = [float(w) for w in cd["weights"]] if cd["weights"] else None
    if W is not None and max(abs(w - 1.0) for w in W) <= 1e-12:
        W = None
    return ext.uv_curve_from_cvs(int(cd["degree"]), pts, [float(k) for k in cd["knots"]], W)


# --------------------------------------------------------------------------
# Breps
# --------------------------------------------------------------------------

class BrepBuilder:
    """Kernel breps from read_3dm brep dicts, in millimetres (scale: mm per file unit)."""

    def __init__(self, scale_mm, model_tol_mm):
        from .kernel import load
        self.sm = load()
        self.ext = self.sm.blender_ext
        self.f = scale_mm
        self.tol = model_tol_mm
        self.reasons = {}

    def _why(self, exc):
        why = str(exc).split("\n")[0][:80]
        self.reasons[why] = self.reasons.get(why, 0) + 1

    def _loops(self, b, face):
        """[(outer, [(trim dict, edge dict or None)])] of a face, in trim order."""
        out = []
        for li in face["loops"]:
            L = b["loops"][li]
            out.append((L["type"] == LOOP_OUTER,
                        [(b["trims"][ti], b["edges"][b["trims"][ti]["edge"]] if b["trims"][ti]["edge"] >= 0 else None)
                         for ti in L["trims"]]))
        out.sort(key=lambda x: not x[0])          # outer loop first
        return out

    def face(self, b, fi, mapped=False):
        """One-face kernel brep of face fi (mm); mapped: a revolution face trimmed with
        its trims mapped into its NURBS form's (u, v) rather than with its 3D edges."""
        face = b["faces"][fi]
        sd = b["surfaces"][face["surface"]]
        if sd is None:
            raise ValueError("face surface has no NURBS form")
        flip = bool(face["rev"])
        ext = self.ext
        if face["is_surface"]:
            return ext.brep_from_surface(kernel_surface(ext, sd, self.f, flip))
        loops = self._loops(b, face)
        etol = max([e["tol"] for _, L in loops for _, e in L if e is not None] + [0.0]) * self.f
        size = self._size(sd)
        tol = max(self.tol, etol, 1e-7 * size)
        if not sd["reparametrized"]:
            try:
                return self._uv_trim(sd, loops, flip, tol)
            except Exception as exc:
                self._why("UV trim: " + str(exc))
        if mapped and sd["reparametrized"] and all("nurbs_uv" in t for _, L in loops for t, _ in L):
            try:
                ml = [(o, [({**t, "curve": self._fit_uv(t["nurbs_uv"])}, e) for t, e in L]) for o, L in loops]
                return self._uv_trim(sd, ml, flip, tol)
            except Exception:
                pass
        return self._edge_trim(sd, loops, flip, size)

    def _fit_uv(self, pts):
        """A 2D curve dict through UV points: a line when they are on one, else a cubic
        interpolating them (the ends exact)."""
        Q = np.array(pts, float)
        a, b = Q[0], Q[-1]
        d = b - a
        L = float(np.linalg.norm(d))
        if L > 0:
            off = np.abs((Q - a) @ np.array([-d[1], d[0]]) / L)
        span = max(float(np.ptp(Q[:, 0])), float(np.ptp(Q[:, 1])), 1e-300)
        if L > 0 and float(off.max()) <= 1e-9 * span:
            return {"degree": 1, "points": [(a[0], a[1], 0.0), (b[0], b[1], 0.0)], "weights": [],
                    "knots": [0.0, 0.0, 1.0, 1.0]}
        keep = [0] + [i for i in range(1, len(Q)) if np.linalg.norm(Q[i] - Q[i - 1]) > 1e-12 * span]
        Q = Q[keep]
        if len(Q) < 4:
            raise ValueError("trim too short to fit")
        c = self.sm.create_curve_interp_points([(float(u), float(v), 0.0) for u, v in Q])
        d = self.ext.curve_cvs(c)
        return {"degree": int(d["degree"]), "points": [(p[0], p[1], 0.0) for p in d["points"]],
                "weights": [], "knots": [float(k) for k in d["knots"]]}

    def _size(self, sd):
        P = np.array(sd["points"], float) * self.f
        return float(np.linalg.norm(np.ptp(P, axis=0))) or 1.0

    def _uv_trim(self, sd, loops, flip, tol):
        ext = self.ext
        (u0, du), (v0, dv) = _span(sd["knots_u"]), _span(sd["knots_v"])
        for _, L in loops:
            for t, _ in L:
                P = np.array(t["curve"]["points"], float)[:, :2]
                if (P[:, 0].min() < u0 - 0.01 * du or P[:, 0].max() > u0 + 1.01 * du
                        or P[:, 1].min() < v0 - 0.01 * dv or P[:, 1].max() > v0 + 1.01 * dv):
                    # Rhino accepts such a face, but trimming (and tessellating) it here
                    # goes nowhere: a malformed object (inner profiles placed in world space)
                    raise ValueError("a trim lies outside its surface")
        counts, curves = [], []
        for _, L in loops:
            cs = [uv_curve(ext, t["curve"], sd, flip) for t, _ in L]
            if flip:                    # mirrored (u): the loop runs the other way round
                cs = [uv_curve(ext, _reverse_curve(t["curve"]), sd, flip) for t, _ in reversed(L)]
            counts.append(len(cs))
            curves += cs
        surf = kernel_surface(ext, sd, self.f, flip)
        return ext.trim_surface_with_uv_curves(surf, counts, curves, tol, 0.01, True)

    def _edge_trim(self, sd, loops, flip, size):
        """The face trimmed with its 3D edges (each run the way its trim runs)."""
        ext = self.ext
        counts, curves = [], []
        for _, L in loops:
            cs = []
            for t, e in L:
                if e is None or e["curve"] is None:          # a pole: the kernel makes its own
                    continue
                c = e["curve"] if t["rev3d"] == flip else _reverse_curve(e["curve"])
                cs.append(kernel_curve(ext, c, self.f))
            if flip:
                cs = cs[::-1]
            if cs:
                counts.append(len(cs))
                curves += cs
        if not curves:
            raise ValueError("face without edges")
        surf = kernel_surface(ext, sd, self.f, flip)
        return ext.trim_surface_with_3d_curves_tol(surf, counts, curves, 1e-5 * size, 0.01)

    def body(self, b, stitch=True, progress=None):
        """(kernel brep in mm or None, faces built, faces failed, closed)."""
        sm, ext = self.sm, self.ext
        parts, failed = [], 0
        for fi in range(len(b["faces"])):
            if progress:
                progress()
            try:
                parts.append(self.face(b, fi))
            except Exception as exc:
                failed += 1
                self._why(exc)
        ok = len(parts)
        if not parts:
            return None, ok, failed, False

        def assemble():
            br = parts[0].copy()
            for fb in parts[1:]:
                ext.append_brep(br, fb)
            return br

        def is_closed(br):
            try:
                return bool(sm.is_manifold_solid(br))
            except Exception:
                return False

        if not stitch or ok == 1:
            brep = parts[0] if ok == 1 else assemble()
            return brep, ok, failed, is_closed(brep)
        etol = max([e["tol"] for e in b["edges"]] + [0.0]) * self.f
        base = max(self.tol, 1.5 * etol, 5e-4)
        # stitching is not monotonic in its tolerance (an edge near it in length may join
        # or not): a body Rhino calls solid that comes back open is stitched again
        tries = [max(2.0 * self.tol, 1.5 * etol, 1e-3)]
        if b["solid"]:
            tries += [t for t in (base, 10.0 * base) if t != tries[0]]
        brep = None
        for tol in tries:
            br = assemble()
            try:
                sm.stitch_advanced(br, tol, True, True, bool(b["solid"]), False)
            except Exception as exc:
                self._why("stitch: " + str(exc))
            if brep is None or is_closed(br):
                brep = br
            if is_closed(br):
                break
        rev = [fi for fi, f in enumerate(b["faces"])
               if b["surfaces"][f["surface"]] is not None and b["surfaces"][f["surface"]]["reparametrized"]]
        if b["solid"] and not is_closed(brep) and rev and failed == 0:
            # still open: its revolution faces trimmed with their mapped UV trims instead of
            # their 3D edges (where the kernel ran two edges together, their neighbours not)
            try:
                kept = parts
                parts = [self.face(b, fi, mapped=fi in rev) for fi in range(len(b["faces"]))]
                br = assemble()
                sm.stitch_advanced(br, tries[0], True, True, True, False)
                if is_closed(br):
                    brep = br
                else:
                    parts = kept
            except Exception:
                pass
        return brep, ok, failed, is_closed(brep)


def natural_surface(b):
    """The surface dict and flip of a brep that is one untrimmed face, else None."""
    if len(b["faces"]) != 1 or not b["faces"][0]["is_surface"]:
        return None
    sd = b["surfaces"][b["faces"][0]["surface"]]
    return None if sd is None else (sd, bool(b["faces"][0]["rev"]))


# --------------------------------------------------------------------------
# Curves -> Blender spline specs
# --------------------------------------------------------------------------

def _uniform(K, tol=1e-9):
    d = np.diff(np.asarray(K, float))
    d = d[d > tol * max(1.0, abs(K[-1] - K[0]))]
    return len(d) == 0 or (d.max() - d.min()) <= 1e-9 * max(1.0, d.max())


def curve_spec(cd, scale):
    """Spline spec (primitives.spec) of a curve dict, exact."""
    from . import curvejoin
    from .primitives import spec
    p = int(cd["degree"])
    if p > curvejoin.MAX_DEGREE:
        raise ValueError(f"degree {p} is above Blender's limit of {curvejoin.MAX_DEGREE}")
    per = cd.get("periodic_form")
    if per is not None and _uniform(per["knots"]):
        n = len(per["points"]) - p                         # its last p CVs repeat the first p
        P = [tuple(float(x) * scale for x in q) for q in per["points"][:n]]
        W = list(per["weights"][:n]) if per["weights"] else None
        return spec(P, W, order=p + 1, cyclic=True, endpoint=False, bezier=False)
    K = list(cd["knots"])
    inner = K[p + 1:len(K) - p - 1]
    P = [tuple(float(x) * scale for x in q) for q in cd["points"]]
    W = list(cd["weights"]) if cd["weights"] else None
    if _uniform(K[p:len(K) - p]) and len(set(np.round(inner, 12))) == len(inner):
        return spec(P, W, order=p + 1, cyclic=False, endpoint=True, bezier=False)
    spans = curvejoin._clamped_to_spans(p, P, W, K)
    sp = curvejoin.spans_to_spec(spans, simplify=False)
    # a closed Bezier-knot spline is Blender's cyclic one without its repeated last CV (an exact
    # circle: 8 CVs, as the add-on makes it)
    q = sp["order"] - 1
    pts = sp["points"]
    if (sp["bezier"] and not sp["cyclic"] and len(pts) > q + 1 and (len(pts) - 1) % q == 0
            and np.linalg.norm(np.subtract(pts[0], pts[-1])) <= 1e-9 * (1.0 + np.linalg.norm(pts[0]))
            and abs(sp["weights"][0] - sp["weights"][-1]) <= 1e-12):
        sp = spec(pts[:-1], sp["weights"][:-1], order=q + 1, cyclic=True, endpoint=True, bezier=True)
    return sp


# --------------------------------------------------------------------------
# Reading a file
# --------------------------------------------------------------------------

def read_3dm(path):
    from .kernel import load
    sm = load()
    if sm is None:
        raise RuntimeError("USD BRep kernel not available")
    if not hasattr(sm.blender_ext, "read_3dm"):
        raise RuntimeError("the kernel loaded in this Blender session is older than the add-on (no .3dm support): "
                           "restart Blender to load the updated kernel")
    return sm.blender_ext.read_3dm(path)


import bpy  # noqa: E402
from bpy.props import BoolProperty, FloatProperty, StringProperty  # noqa: E402
from bpy_extras.io_utils import ImportHelper  # noqa: E402
from mathutils import Matrix  # noqa: E402


class _Scene:
    """Collections, materials and objects of one import."""

    def __init__(self, context, model, root, layers_as_collections):
        self.context = context
        self.model = model
        self.root = root
        self.layers = {L["index"]: L for L in model["layers"]}
        self.by_id = {L["id"]: L for L in model["layers"]}
        self.layer_coll = {}
        self.use_layers = layers_as_collections
        self.materials = {}

    def layer_collection(self, index):
        if not self.use_layers or index not in self.layers:
            return self.root
        L = self.layers[index]
        if index in self.layer_coll:
            return self.layer_coll[index]
        parent = self.by_id.get(L["parent"]) if L["parent"] else None
        pc = self.layer_collection(parent["index"]) if parent else self.root
        c = bpy.data.collections.new(L["name"] or "Layer")
        pc.children.link(c)
        if not L["visible"]:
            c.hide_viewport = True
        c.color_tag = 'NONE'
        self.layer_coll[index] = c
        return c

    def material(self, index):
        if index in self.materials:
            return self.materials[index]
        mat = None
        for m in self.model["materials"]:
            if m["index"] == index:
                mat = bpy.data.materials.new(m["name"] or "Rhino Material")
                r, g, b, _ = m["color"]
                a = 1.0 - float(m.get("transparency", 0.0))
                mat.diffuse_color = (r, g, b, a)
                break
        self.materials[index] = mat
        return mat

    def dress(self, obj, o):
        """Name, colour, material, visibility and user strings of a model object."""
        col = o.get("color")
        if col is None and o.get("layer") in self.layers:
            col = self.layers[o["layer"]]["color"]
        if col is not None:
            obj.color = (col[0], col[1], col[2], 1.0)
        if o.get("material", -1) >= 0 and obj.type in ('MESH', 'CURVE'):
            mat = self.material(o["material"])
            if mat is not None:
                obj.data.materials.append(mat)
        if o.get("user_strings"):
            obj["rhino_user_strings"] = dict(o["user_strings"])
        if o.get("id"):
            obj["rhino_id"] = o["id"]


def import_into_scene(context, path, stitch=True, extra_scale=1.0, layers_as_collections=True,
                      curves=True, meshes=True, subd=True, blocks=True, progress=None):
    """Import a .3dm file; returns (objects, report)."""
    t0 = time.time()
    model = read_3dm(path)
    st = model["settings"]
    mpu = st["meters_per_unit"]
    if not mpu or not math.isfinite(mpu) or mpu <= 0:
        mpu = 0.001                                       # unitless files: millimetres
    sc = context.scene.unit_settings.scale_length or 1.0  # metres per Blender unit
    f = mpu / sc * extra_scale                            # Blender units per file unit
    fk = mpu / 0.001                                      # millimetres per file unit
    tol_mm = max(float(st["tolerance"] or 0.0) * fk, 1e-6)
    s_mm = f / fk                                         # Blender units per millimetre

    stem = os.path.splitext(os.path.basename(path))[0]
    root = bpy.data.collections.new(stem)
    (context.collection or context.scene.collection).children.link(root)
    S = _Scene(context, model, root, layers_as_collections)
    builder = BrepBuilder(fk, tol_mm)
    report = {"bodies": 0, "surfaces": 0, "faces": 0, "failed": 0, "solids": 0, "curves": 0, "meshes": 0,
              "subd": 0, "instances": 0, "skipped": {}, "reasons": builder.reasons}

    # block definitions: their objects go into a collection of their own (not in the scene)
    # (kept in a "Blocks" collection excluded from the view layer: saved with the file, editable there)
    def_of = {}
    def_coll = {}
    if blocks and model["definitions"]:
        holder = bpy.data.collections.new("Blocks")
        root.children.link(holder)
        for d in model["definitions"]:
            c = bpy.data.collections.new(d["name"] or "Block")
            holder.children.link(c)
            def_coll[d["id"]] = c
            for oid in d["objects"]:
                def_of[oid] = c
        lc = _layer_collection(context.view_layer.layer_collection, holder)
        if lc is not None:
            lc.exclude = True

    total = sum(len(o["geometry"]["faces"]) for o in model["objects"] if o["kind"] == "brep") or 1
    done = [0]

    def tick():
        done[0] += 1
        if progress:
            progress(done[0], total)

    objs = []
    for o in model["objects"]:
        kind = o["kind"]
        if o.get("definition_object") and not blocks:
            continue
        coll = def_of.get(o.get("id")) or S.layer_collection(o.get("layer", -1))
        name = o.get("name") or {"brep": "Polysurface", "curve": "Curve", "mesh": "Mesh", "subd": "SubD",
                                 "instance": "Block", "points": "Points"}.get(kind, kind)
        obj = None
        try:
            if kind == "brep":
                obj = _brep_object(context, S, builder, o, name, coll, f, s_mm, stitch, tick, report)
            elif kind == "curve" and curves:
                obj = _curve_object(name, o["geometry"], f, coll)
                report["curves"] += 1
            elif kind == "mesh" and meshes:
                obj = _mesh_object(name, o["geometry"], f, coll)
                report["meshes"] += 1
            elif kind == "subd" and subd:
                obj = _subd_object(name, o["geometry"], f, coll)
                report["subd"] += 1
            elif kind == "instance" and blocks:
                c = def_coll.get(o["geometry"]["definition"])
                if c is not None:
                    obj = bpy.data.objects.new(name, None)
                    obj.instance_type = 'COLLECTION'
                    obj.instance_collection = c
                    X = np.array(o["geometry"]["xform"], float)
                    X[:3, 3] *= f
                    obj.matrix_world = Matrix([list(r) for r in X])
                    coll.objects.link(obj)
                    report["instances"] += 1
            elif kind == "points":
                obj = _points_object(name, o["geometry"], f, coll)
            else:
                k = o.get("class", kind)
                report["skipped"][k] = report["skipped"].get(k, 0) + 1
        except Exception as exc:
            builder._why(f"{kind}: {exc}")
            report["failed"] += 1
            obj = None
        if obj is None:
            continue
        S.dress(obj, o)
        if not o.get("visible", True) and obj.name in context.view_layer.objects:
            obj.hide_set(True)
        obj["nproto_3dm_source"] = os.path.basename(path)
        if coll is root or coll in S.layer_coll.values():
            objs.append(obj)
    report["seconds"] = time.time() - t0
    report["units"] = mpu
    return objs, report


def _layer_collection(lc, coll):
    if lc.collection == coll:
        return lc
    for ch in lc.children:
        r = _layer_collection(ch, coll)
        if r is not None:
            return r
    return None


def _new_mesh_object(name, coll):
    me = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, me)
    coll.objects.link(obj)
    return obj


def _brep_object(context, S, builder, o, name, coll, f, s_mm, stitch, tick, report):
    b = o["geometry"]
    ext = builder.ext
    nat = natural_surface(b)
    if nat is not None:
        sd, flip = nat
        tick()
        surf = kernel_surface(ext, sd, f, flip)
        obj = _new_mesh_object(name, coll)
        try:
            store.set_geometry(obj, surf, context)
        except Exception:
            store._discard(obj)
            raise
        report["surfaces"] += 1
        report["faces"] += 1
        return obj
    brep, ok, failed, closed = builder.body(b, stitch, tick)
    report["faces"] += ok
    report["failed"] += failed
    if brep is None:
        return None
    if abs(s_mm - 1.0) > 1e-15:
        builder.sm.scale(brep, (s_mm, s_mm, s_mm))
    obj = _new_mesh_object(name, coll)
    try:
        store.set_geometry_text(obj, store.brep_to_text(brep), context, keep_untrimmed=False)
    except Exception:
        store._discard(obj)
        raise
    report["bodies"] += 1
    report["solids"] += int(closed)
    return obj


def _curve_object(name, cd, f, coll):
    from .primitives import write_spline_object
    sp = curve_spec(cd, f)
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    obj = bpy.data.objects.new(name, cu)
    write_spline_object(obj, sp)
    coll.objects.link(obj)
    return obj


def _mesh_object(name, md, f, coll):
    me = bpy.data.meshes.new(name)
    V = [tuple(float(x) * f for x in p) for p in md["vertices"]]
    me.from_pydata(V, [], [list(q) for q in md["faces"]])
    if md["uvs"] and len(md["uvs"]) == len(V):
        uv = me.uv_layers.new(name="UVMap")
        loops_v = np.zeros(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", loops_v)
        T = np.array(md["uvs"], float)[loops_v]
        uv.data.foreach_set("uv", T.ravel())
    me.validate()
    me.update()
    obj = bpy.data.objects.new(name, me)
    coll.objects.link(obj)
    return obj


def _subd_object(name, sd, f, coll):
    """The SubD's control net with a Subdivision Surface modifier (creases at 1.0)."""
    me = bpy.data.meshes.new(name)
    V = [tuple(float(x) * f for x in p) for p in sd["vertices"]]
    me.from_pydata(V, [], [list(q) for q in sd["faces"]])
    me.update()
    if sd["creases"]:
        keys = {tuple(sorted(e)) for e in sd["creases"]}
        cr = me.attributes.get("crease_edge") or me.attributes.new("crease_edge", 'FLOAT', 'EDGE')
        ev = np.zeros(2 * len(me.edges), dtype=np.int64)
        me.edges.foreach_get("vertices", ev)
        ev = ev.reshape(-1, 2)
        vals = np.array([1.0 if (min(a, b), max(a, b)) in keys else 0.0 for a, b in ev], dtype=np.float32)
        cr.data.foreach_set("value", vals)
    obj = bpy.data.objects.new(name, me)
    coll.objects.link(obj)
    m = obj.modifiers.new("Subdivision", 'SUBSURF')
    m.levels = 2
    m.render_levels = 3
    if sd["corners"]:
        m.boundary_smooth = 'PRESERVE_CORNERS'
    return obj


def _points_object(name, pts, f, coll):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(float(x) * f for x in p) for p in pts], [], [])
    obj = bpy.data.objects.new(name, me)
    coll.objects.link(obj)
    return obj


# --------------------------------------------------------------------------
# Operator
# --------------------------------------------------------------------------

class NPROTO_OT_import_3dm(bpy.types.Operator, ImportHelper):
    """Import a Rhino .3dm file: polysurfaces, solids and surfaces as exact trimmed NURBS, curves, meshes,
    SubD cages and blocks, by layer"""
    bl_idname = "nproto.import_3dm"
    bl_label = "Import Rhino 3DM"
    bl_options = {'REGISTER', 'UNDO', 'PRESET'}

    filename_ext = ".3dm"
    filter_glob: StringProperty(default="*.3dm;*.3DM", options={'HIDDEN'})
    stitch: BoolProperty(name="Join Faces", default=True,
                         description="Sew the faces of each polysurface together (closed ones come back as solids)")
    layers_as_collections: BoolProperty(name="Layers as Collections", default=True,
                                        description="One collection per layer, nested as the layers are")
    curves: BoolProperty(name="Curves", default=True, description="Import curves as NURBS curve objects")
    meshes: BoolProperty(name="Meshes", default=True, description="Import meshes")
    subd: BoolProperty(name="SubD", default=True,
                       description="Import SubD objects as their control net with a Subdivision Surface modifier")
    blocks: BoolProperty(name="Blocks", default=True,
                         description="Import block definitions as collections, placed by collection instances")
    extra_scale: FloatProperty(name="Scale", default=1.0, min=1e-6, soft_max=1000.0,
                               description="Extra scale on top of the file's own units")

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            objs, rep = import_into_scene(
                context, self.filepath, self.stitch, self.extra_scale, self.layers_as_collections,
                self.curves, self.meshes, self.subd, self.blocks,
                progress=lambda d, t: wm.progress_update(int(100 * d / max(t, 1))))
        except Exception as exc:
            self.report({'ERROR'}, f".3dm import failed: {exc}")
            return {'CANCELLED'}
        finally:
            wm.progress_end()
        for o in context.selected_objects:
            o.select_set(False)
        for o in objs:
            if o.name in context.view_layer.objects and o.visible_get():
                o.select_set(True)
        if objs:
            context.view_layer.objects.active = objs[-1]
        self.report(*report_message(rep))
        return {'FINISHED'}


def report_message(rep):
    parts = []
    if rep["bodies"]:
        parts.append(f"{rep['bodies']} polysurfaces ({rep['solids']} closed)")
    if rep["surfaces"]:
        parts.append(f"{rep['surfaces']} surfaces")
    for k, label in (("curves", "curves"), ("meshes", "meshes"), ("subd", "SubD"), ("instances", "block instances")):
        if rep[k]:
            parts.append(f"{rep[k]} {label}")
    msg = "Imported " + (", ".join(parts) or "nothing") + f", {rep['faces']} faces in {rep['seconds']:.1f}s"
    if rep["skipped"]:
        msg += " -- skipped: " + ", ".join(f"{k} ({v})" for k, v in sorted(rep["skipped"].items()))
    if rep["failed"]:
        top = sorted(rep["reasons"].items(), key=lambda kv: -kv[1])[:3]
        msg += f" -- {rep['failed']} could not be built: " + "; ".join(f"{k} ({v})" for k, v in top)
        return {'WARNING'}, msg
    return {'INFO'}, msg


def menu_import(self, context):
    self.layout.operator(NPROTO_OT_import_3dm.bl_idname, text="NURBS (.3dm)")


classes = (NPROTO_OT_import_3dm,)


def register():
    bpy.types.TOPBAR_MT_file_import.append(menu_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
