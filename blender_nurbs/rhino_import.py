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
  per block definition, placed by collection-instance empties; many instances
  of one block on one layer become one block instancer (instancer.py). Object
  names, colours and user strings come along.
* Materials -- Blender materials with their textures, per-face materials and
  Rhino's texture coordinates; lights; named views as cameras (rhino_materials).
* Units -- the file's unit system is converted to the scene's.

Faces are built and sewn in millimetres (the kernel's tolerances suit
part-sized numbers), then each body is scaled to Blender units.
"""

import base64
import json
import math
import os
import time

import numpy as np

from . import facetex, instancer, iojobs, store
from . import rhino_materials as rmat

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
        return iojobs.run_sync(self.body_steps(b, stitch), progress and (lambda f, t: progress()))

    def body_steps(self, b, stitch=True, label="Building"):
        """body() as a job generator (iojobs): yields its progress (0 -> 1), returns what body() does."""
        sm, ext = self.sm, self.ext
        parts, failed = [], 0
        n = len(b["faces"])
        for fi in range(n):
            yield (0.8 * fi / max(n, 1), f"{label}: face {fi + 1} of {n}")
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
        first = max(2.0 * self.tol, 1.5 * etol, 1e-3)
        tries = [first]
        if b["solid"]:
            # a body Rhino calls solid is stitched first at no more than a tenth of its shortest edge: a file's
            # tolerance can be larger than a part is thick (10 mm, on 4 mm plates), and stitching at it joins
            # the wrong edges (none came back closed). Stitching is not monotonic in its tolerance either (an
            # edge near it in length may join or not): one that comes back open is stitched again at others.
            tries = [min(first, max(_shortest_edge(b) * self.f / 10.0, 1e-3))]
            for t in (first, base, 10.0 * base):
                if t not in tries:
                    tries.append(t)
        brep = fallback = None
        yield (0.8, f"{label}: joining {ok} faces", True)
        for tol in tries:
            br = assemble()
            try:
                sm.stitch_advanced(br, tol, True, True, bool(b["solid"]), False)
            except Exception as exc:
                self._why("stitch: " + str(exc))
            if is_closed(br):
                brep = br
                break
            if tol == first:
                fallback = br              # none closes: as stitched at the file's own tolerance
        if brep is None:
            brep = fallback
        rev = [fi for fi, f in enumerate(b["faces"])
               if b["surfaces"][f["surface"]] is not None and b["surfaces"][f["surface"]]["reparametrized"]]
        if b["solid"] and not is_closed(brep) and rev and failed == 0:
            # still open: its revolution faces trimmed with their mapped UV trims instead of
            # their 3D edges (where the kernel ran two edges together, their neighbours not)
            yield (0.9, f"{label}: trimming its revolution faces again", True)
            try:
                kept = parts
                parts = [self.face(b, fi, mapped=fi in rev) for fi in range(len(b["faces"]))]
                br = assemble()
                sm.stitch_advanced(br, first, True, True, True, False)
                if is_closed(br):
                    brep = br
                else:
                    parts = kept
            except Exception:
                pass
        return brep, ok, failed, is_closed(brep)


def _shortest_edge(b):
    """Length of a brep dict's shortest edge (its control polygon's, in file units); 0 without edges."""
    L = [float(np.linalg.norm(np.diff(np.asarray(e["curve"]["points"], float), axis=0), axis=1).sum())
         for e in b["edges"] if e["curve"] is not None]
    return min(L) if L else 0.0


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
    if p == 1:
        # a polyline: its points are its shape whatever its knots, as the spans below give it, without
        # inserting knots one at a time (a file of 17,000 polylines spent seconds there)
        sp = spec(P, W, order=2, cyclic=False, endpoint=True, bezier=len(P) > 2)
    else:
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

def read_3dm(path, group_instances=False, lazy_breps=False):
    """lazy_breps: bodies with a saved mesh come as Rhino's bytes, to be built on demand (a kernel without
    that reads them in full)."""
    from .kernel import load
    sm = load()
    if sm is None:
        raise RuntimeError("USD BRep kernel not available")
    if not hasattr(sm.blender_ext, "read_3dm"):
        raise RuntimeError("the kernel loaded in this Blender session is older than the add-on (no .3dm support): "
                           "restart Blender to load the updated kernel")
    if lazy_breps and hasattr(sm.blender_ext, "rhino_body"):
        return sm.blender_ext.read_3dm(path, group_instances=group_instances, lazy_breps=True)
    try:
        return sm.blender_ext.read_3dm(path, group_instances=group_instances)
    except TypeError:                    # a kernel from before instance groups: one dict per instance
        return sm.blender_ext.read_3dm(path)


def build_body(obj):
    """(kernel text in the object's local space, natural) of a body imported unbuilt: built as the import builds
    one, then moved as the object's mesh was since (Set Origin / Apply Transform)."""
    from .kernel import load
    from . import pivot
    info = store.unbuilt_info(obj)
    ext = load().blender_ext
    b = ext.rhino_body(bytes(obj[store.PROP_RHINO]))
    fk, f = info["fk"], info["f"]
    builder = BrepBuilder(fk, info["tol"])
    nat = natural_surface(b)
    if nat is not None:
        sd, flip = nat
        brep, natural = store.to_brep(kernel_surface(builder.ext, sd, f, flip)), True
    else:
        brep, ok, failed, closed = builder.body(b, info.get("stitch", True))
        if brep is None:
            raise RuntimeError(f"could not build this Rhino body ({', '.join(builder.reasons) or 'no faces'})")
        if failed:
            print(f"NURBS: {obj.name}: {failed} of {failed + ok} faces could not be built")
        s_mm = f / fk
        if abs(s_mm - 1.0) > 1e-15:
            builder.sm.scale(brep, (s_mm, s_mm, s_mm))
        natural = False
    text = store.brep_to_text(brep)
    raw = obj.get(store.PROP_RHINO_XF)
    if raw:
        text = pivot._transform_text(text, np.array(json.loads(raw), float).reshape(4, 4))
    return text, natural


def _rhino_display(b, f):
    """Rhino's edges and CV nets of an unbuilt body, in Blender units, for drawing (store.draw_display)."""
    E = b["edge_lines"]
    P = np.asarray(E["points"], float) * f
    ends = np.cumsum(np.asarray(E["counts"], int))
    edges = [pl.tolist() for pl in np.split(P, ends[:-1])] if len(ends) else []
    nets = [{"nu": n["nu"], "nv": n["nv"], "f": n["f"], "p": (np.asarray(n["p"], float) * f).tolist()}
            for n in b["nets"]]
    return {"edges": edges, "nets": nets, "rhino": True}


import bpy  # noqa: E402
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty  # noqa: E402
from bpy_extras.io_utils import ImportHelper  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402


class _Scene:
    """Collections, materials and objects of one import."""

    def __init__(self, context, model, root, layers_as_collections, path="", f=1.0, materials=True):
        self.context = context
        self.model = model
        self.root = root
        self.layers = {L["index"]: L for L in model["layers"]}
        self.by_id = {L["id"]: L for L in model["layers"]}
        self.layer_coll = {}
        self.use_layers = layers_as_collections
        self.materials = {}
        self._by_content = {}
        self.mat_dicts = {m["index"]: m for m in model["materials"]}
        self.f = f
        self.use_materials = materials
        self.finder = rmat.TextureFinder(path, model.get("files")) if materials else None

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
            c.hide_render = True             # (Rhino renders no hidden layer either)
        c.color_tag = 'NONE'
        self.layer_coll[index] = c
        return c

    def material(self, index):
        """The Blender material of a Rhino material (made once per import)."""
        if index in self.materials:
            return self.materials[index]
        md = self.mat_dicts.get(index)
        mat = None
        if md is not None:
            # Rhino often keeps copies of one material (one per object that uses it): one Blender material for all
            key = json.dumps({k: v for k, v in md.items() if k not in ("index", "id")}, sort_keys=True, default=str)
            mat = self._by_content.get(key)
            if mat is None:
                if self.use_materials:
                    mat = rmat.make_material(md, self.finder)
                else:                    # Materials off: only the colour, for the Solid view
                    mat = bpy.data.materials.new(md["name"] or "Rhino Material")
                    mat.diffuse_color = (*rmat.linear3(md["color"]), 1.0 - float(md.get("transparency", 0.0)))
                self._by_content[key] = mat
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
                if obj.type == 'MESH' and self.use_materials:
                    try:
                        self.surface_look(obj, o)
                    except Exception as exc:
                        print(f"NURBS .3dm: {obj.name}: texture coordinates skipped ({exc})")
        if o.get("user_strings"):
            obj["rhino_user_strings"] = dict(o["user_strings"])
        if o.get("id"):
            obj["rhino_id"] = o["id"]

    def surface_look(self, obj, o):
        """Per-face materials and texture coordinates of a polysurface or mesh, as Rhino shows them: on the mesh
        it shows now (Rhino's saved mesh), and kept for the body's later meshes (facetex: once it is built and
        edited)."""
        g = o.get("geometry")
        if not isinstance(g, dict):
            return
        me = obj.data
        md = self.mat_dicts.get(o["material"], {})
        textured = rmat.material_has_textures(md)
        if o["kind"] in ("mesh", "subd"):
            return                                  # (a mesh's UVs came with it: _mesh_object; a SubD cage has no body)
        fmats = o.get("face_materials")
        slots = {}
        for mi in sorted({m for m in (fmats or ()) if m >= 0}):
            m2 = self.material(mi)
            if m2 is not None:
                me.materials.append(m2)
                slots[mi] = len(me.materials) - 1
        if fmats and store.is_unbuilt(obj):          # (the export writes them with Rhino's own body)
            obj[store.PROP_RHINO_FACES] = json.dumps([slots.get(m, 0) for m in fmats])
        sm = g.get("saved_mesh")
        if isinstance(sm, dict):
            fi = np.asarray(sm.get("face_index", ()), np.int64)
            if fmats and len(fi) == len(me.polygons):
                per_face = np.array([slots.get(m, 0) for m in fmats], np.int32)
                me.polygons.foreach_set("material_index", per_face[fi])
            uv = sm.get("uvs")
            if textured and uv is not None and len(uv) == len(me.vertices):
                set_vertex_uvs(me, np.asarray(uv, np.float32))
        # for the meshes the body gets once it is built (facetex): each face found again by a point inside it
        info = g.get("face_info")
        d = {}
        f = self.f
        if info and fmats:
            d["faces"] = [[slots[m], [c * f for c in info[k]["anchor"]]]
                          for k, m in enumerate(fmats) if m in slots and k < len(info)]
        if textured:
            r = {}
            if info:
                r["pack"] = [[[c * f for c in x["anchor"]], list(x["pack"][:4]), bool(x["pack"][4]), bool(x["rev"])]
                             for x in info]
            mp = o.get("mapping")
            if mp is not None:
                to_file = np.diag([1.0 / f, 1.0 / f, 1.0 / f, 1.0])
                r["mapping"] = {"bytes": base64.b64encode(bytes(mp["bytes"])).decode("ascii"),
                                "xform": [list(map(float, row)) for row in mp["xform"]],
                                "to_file": to_file.ravel().tolist(), "plugin": mp.get("plugin", ""),
                                "channel": int(mp.get("channel", 1))}
            d["rhino"] = r
        if d:
            obj[facetex.PROP] = json.dumps(d)
            if not isinstance(sm, dict) and not store.is_unbuilt(obj):
                # meshed here (the file has no mesh of it): mesh it again, now with its materials and UVs
                facetex.rewrite(obj, self.context)


AUTO_MIN = 1000      # Block Instances "Auto": a layer's instances of one block become one object above this many


def import_into_scene(context, path, stitch=True, extra_scale=1.0, layers_as_collections=True,
                      curves=True, meshes=True, subd=True, blocks=True, progress=None, block_instances='AUTO',
                      exact_bodies='AT_IMPORT', materials=True, lights=True, cameras=True):
    """Import a .3dm file; returns (objects, report). progress(fraction, text), if given, hears each step.
    block_instances: 'AUTO', 'ONE_OBJECT' (one instancer per layer and block) or 'SEPARATE' (one object each).
    exact_bodies: 'AT_IMPORT' (every body built now) or 'WHEN_NEEDED' (bodies with a mesh saved in the file
    wait unbuilt, showing that mesh, until something reads their B-rep: store.ensure_built).
    materials: Blender materials with textures (else only their colour); lights; cameras (named views)."""
    return iojobs.run_sync(import_steps(context, path, stitch, extra_scale, layers_as_collections, curves, meshes,
                                        subd, blocks, block_instances=block_instances, exact_bodies=exact_bodies,
                                        materials=materials, lights=lights, cameras=cameras),
                           progress)


def _instancer_groups(model, def_coll, def_of, mode):
    """The instances that become one instancer per layer and block, and the plain ones that stay single
    objects. The kernel hands plain instances (no name, no user strings, shown) as arrays of transforms
    ("instance_groups"); others come one dict each. Returns ({(layer, definition id): {"xforms": [(n, 4, 4)
    arrays], "members": [instance dicts], "color"}}, [instance dicts of the plain ones left single])."""
    by_key = {}
    for g in model.get("instance_groups", ()):
        if g["definition"] in def_coll:
            e = by_key.setdefault((g["layer"], g["definition"]), {"xforms": [], "members": [], "color": g["color"]})
            e["xforms"].append(np.asarray(g["xforms"], float))
    if mode != 'SEPARATE':
        for o in model["objects"]:
            if (o["kind"] == "instance" and o.get("id") not in def_of and o.get("visible", True)
                    and o["geometry"]["definition"] in def_coll):
                e = by_key.setdefault((o.get("layer", -1), o["geometry"]["definition"]),
                                      {"xforms": [], "members": [], "color": o.get("color")})
                e["members"].append(o)
    least = AUTO_MIN + 1 if mode == 'AUTO' else (1 if mode == 'ONE_OBJECT' else float("inf"))
    groups, singles = {}, []
    for (layer, did), e in by_key.items():
        if sum(len(X) for X in e["xforms"]) + len(e["members"]) >= least:
            groups[(layer, did)] = e
            continue
        for X in e["xforms"]:                 # too few for an instancer: one object each, as before
            singles += [{"kind": "instance", "geometry": {"definition": did, "xform": x}, "layer": layer,
                         "color": e["color"], "material": -1, "visible": True, "name": "", "id": None,
                         "user_strings": {}} for x in X]
    return groups, singles


def _weight(o):
    """Rough cost of importing an object (a brep face ~ 1), for the progress bar."""
    g, kind = o.get("geometry"), o["kind"]
    if kind == "brep":
        if g.get("lazy"):                     # placed with Rhino's mesh, built later
            return 0.1 + len(g["saved_mesh"]["vertices"]) / 20000.0
        return float(max(1, len(g["faces"])))
    if kind in ("mesh", "subd") and isinstance(g, dict):
        return 0.2 + len(g.get("vertices", ())) / 4000.0
    return 0.05


def import_steps(context, path, stitch=True, extra_scale=1.0, layers_as_collections=True,
                 curves=True, meshes=True, subd=True, blocks=True, out=None, block_instances='AUTO',
                 exact_bodies='AT_IMPORT', materials=True, lights=True, cameras=True):
    """import_into_scene as a job generator (iojobs): yields its progress, returns (objects, report).
    out, a dict if given, holds "objects" and "report" as they grow: what a stopped import keeps."""
    t0 = time.time()
    yield (0.0, f"Reading {os.path.basename(path)}", True)
    model = read_3dm(path, group_instances=blocks and block_instances != 'SEPARATE',
                     lazy_breps=exact_bodies == 'WHEN_NEEDED')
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
    S = _Scene(context, model, root, layers_as_collections, path=path, f=f, materials=materials)
    builder = BrepBuilder(fk, tol_mm)
    report = {"bodies": 0, "surfaces": 0, "faces": 0, "failed": 0, "solids": 0, "curves": 0, "meshes": 0,
              "subd": 0, "instances": 0, "unbuilt": 0, "skipped": {}, "reasons": builder.reasons, "seconds": 0.0,
              "units": mpu, "unit_system": st.get("unit_system"), "scale": f, "bbox": None,
              "scene_scale": sc, "materials": 0, "textures": 0, "textures_missing": [], "lights": 0,
              "cameras": 0}
    if "bbox" in model:     # the model's size, for the report
        report["bbox"] = model["bbox"]
    else:                   # (a kernel from before read_3dm gave it)
        d = peek(path)
        if isinstance(d, dict):
            report["bbox"] = d["bbox"]
    objs = []
    if out is not None:
        out["objects"], out["report"] = objs, report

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

    # many instances of one block on one layer: one instancer object for all of them (instancer.py)
    groups, singles = _instancer_groups(model, def_coll, def_of, block_instances) if blocks else ({}, [])
    grouped = {id(o) for e in groups.values() for o in e["members"]}
    todo = [o for o in model["objects"] if (blocks or not o.get("definition_object")) and id(o) not in grouped]
    todo += singles
    weights = [_weight(o) for o in todo]
    for (layer, did), e in groups.items():                # after the block definitions' own objects
        n = sum(len(X) for X in e["xforms"]) + len(e["members"])
        todo.append({"kind": "instancer", "layer": layer, "definition": did, "count": n, **e})
        weights.append(0.2 + n / 50000.0)
    total = sum(weights) or 1.0
    done = 0.0
    for o, w in zip(todo, weights):
        kind = o["kind"]
        at = (lambda x, d=done, w=w: (d + w * x) / total)
        done += w
        report["seconds"] = time.time() - t0
        coll = def_of.get(o.get("id")) or S.layer_collection(o.get("layer", -1))
        name = o.get("name") or {"brep": "Polysurface", "curve": "Curve", "mesh": "Mesh", "subd": "SubD",
                                 "instance": "Block", "points": "Points"}.get(kind, kind)
        if kind == "instancer":
            block = def_coll[o["definition"]]
            name = f"{block.name} ({o['count']:,})"
            yield (at(0.0), f"Block instances '{name}'", w > 2.0)
        elif kind != "brep" or o["geometry"].get("lazy"):
            what = {"curve": "Curve", "mesh": "Mesh", "subd": "SubD", "instance": "Block instance",
                    "points": "Points", "brep": "Polysurface"}.get(kind, "Object")
            yield (at(0.0), f"{what} '{name}'", w > 2.0)
        obj = None
        try:
            if kind == "brep":
                obj = yield from iojobs.mapped(_brep_steps(context, S, builder, o, name, coll, f, s_mm, stitch,
                                                           report), at)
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
            elif kind == "instancer":
                parts = list(o["xforms"])
                if o["members"]:
                    parts.append(np.array([m["geometry"]["xform"] for m in o["members"]], float))
                X = np.concatenate(parts) if len(parts) > 1 else parts[0].copy()
                X[:, :3, 3] *= f
                obj = instancer.make(name, block, X, coll, instancer.point_size(block, X))
                report["instances"] += len(X)
                # the instances' shared look (SpaceMusic's all have one colour); no single id or user strings
                o = {"layer": o["layer"], "color": o["color"], "material": -1, "visible": True}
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
        if not o.get("visible", True):
            obj.hide_render = True
            if obj.name in context.view_layer.objects:
                obj.hide_set(True)
        obj["nproto_3dm_source"] = os.path.basename(path)
        if coll is root or coll in S.layer_coll.values():
            objs.append(obj)
    if (lights and model.get("lights")) or (cameras and model.get("views")):
        yield (0.99, "Lights and named views", False)
        objs += _lights_and_cameras(context, model, S, root, f, report, lights, cameras)
    report["materials"] = len({m.name for m in S.materials.values() if m is not None})
    if S.finder is not None:
        report["textures"] = sum(S.finder.where.values())
        report["textures_missing"] = list(S.finder.missing)
        report["textures_where"] = dict(S.finder.where)
    report["seconds"] = time.time() - t0
    return objs, report


def _lights_and_cameras(context, model, S, root, f, report, lights, cameras):
    """Rhino's lights (on their layers) and named views (cameras, in a "Named Views" collection)."""
    made = []
    # where a light's brightness is matched: the middle of the objects (the median of their centres, so a huge
    # surrounding sphere or ground does not move it), else of the model's box
    C = [np.mean(np.array([o.matrix_world @ Vector(c) for c in o.bound_box], float), axis=0)
         for o in root.all_objects if o.type == 'MESH' and len(o.data.vertices)]
    bb = report.get("bbox")
    if C:
        center = tuple(float(x) for x in np.median(np.array(C), axis=0))
    elif bb:
        center = tuple(0.5 * (float(bb[0][i]) + float(bb[1][i])) * f for i in range(3))
    else:
        center = (0.0, 0.0, 0.0)
    sl = context.scene.unit_settings.scale_length or 1.0
    if lights:
        for L in model.get("lights", ()):
            obj = rmat.make_light(L, f, center, sl)
            if obj is None:
                continue
            S.layer_collection(L.get("layer", -1)).objects.link(obj)
            if not L.get("visible", True):
                obj.hide_render = True
                if obj.name in context.view_layer.objects:
                    obj.hide_set(True)
            report["lights"] += 1
            made.append(obj)
    views = model.get("views", ()) if cameras else ()
    if views:
        coll = bpy.data.collections.new("Named Views")
        root.children.link(coll)
        r = context.scene.render
        aspect = (r.resolution_x * r.pixel_aspect_x) / max(r.resolution_y * r.pixel_aspect_y, 1e-9)
        for V in views:
            obj = rmat.make_camera(V, f, aspect)
            coll.objects.link(obj)
            report["cameras"] += 1
            made.append(obj)
        if context.scene.camera is None and made:
            context.scene.camera = next(o for o in made if o.type == 'CAMERA')
    return made


def _layer_collection(lc, coll):
    if lc.collection == coll:
        return lc
    for ch in lc.children:
        r = _layer_collection(ch, coll)
        if r is not None:
            return r
    return None


def set_vertex_uvs(me, uv):
    """A "UVMap" from texture coordinates per vertex (n, 2)."""
    lv = np.zeros(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    layer = me.uv_layers.get(facetex.UV_NAME) or me.uv_layers.new(name=facetex.UV_NAME)
    layer.data.foreach_set("uv", np.ascontiguousarray(uv[lv], np.float32).ravel())


def _new_mesh_object(name, coll):
    me = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, me)
    coll.objects.link(obj)
    return obj


def _saved_mesh(b, f):
    """(vertices, normals, faces) of the display mesh Rhino saved with a brep, in Blender units; None without one."""
    m = b.get("saved_mesh")
    if m is None:
        return None
    return np.asarray(m["vertices"], float) * f, m["normals"], m["faces"]


def _brep_steps(context, S, builder, o, name, coll, f, s_mm, stitch, report):
    """One brep object as a job generator: yields its own progress (0 -> 1), returns the object (or None).
    It shows the mesh Rhino saved with the brep (as Rhino does on open) where the file has one: meshing the
    exact faces again took most of an import (minutes for files with thousands of bodies)."""
    b = o["geometry"]
    if b.get("lazy"):
        # Exact Bodies "When Needed": Rhino's body kept as it is, with its saved mesh, built when a tool reads it
        obj = _new_mesh_object(name, coll)
        try:
            store.write_given_mesh(obj, *_saved_mesh(b, f))
            obj[store.PROP_RHINO] = b["on_bytes"]
            obj[store.PROP_RHINO_BUILD] = json.dumps({
                "fk": builder.f, "tol": builder.tol, "f": f, "stitch": bool(stitch), "faces": b["face_count"],
                "edges": b["edge_count"], "solid": bool(b["solid"]), "natural": bool(b["natural"])})
            obj[store.PROP_DISP] = json.dumps(_rhino_display(b, f))
            obj[store.PROP_REV] = store._new_rev(obj)
        except Exception:
            store._discard(obj)
            raise
        report["surfaces" if b["natural"] else "bodies"] += 1
        report["faces"] += b["face_count"]
        report["solids"] += int(bool(b["solid"]))
        report["unbuilt"] += 1
        return obj
    ext = builder.ext
    shown = _saved_mesh(b, f)
    nat = natural_surface(b)
    if nat is not None:
        sd, flip = nat
        yield (0.0, f"{'Placing' if shown else 'Meshing'} surface '{name}'", True)
        surf = kernel_surface(ext, sd, f, flip)
        obj = _new_mesh_object(name, coll)
        try:
            store.set_geometry(obj, surf, context, mesh=shown)
        except Exception:
            store._discard(obj)
            raise
        report["surfaces"] += 1
        report["faces"] += 1
        return obj
    n = len(b["faces"])
    brep, ok, failed, closed = yield from iojobs.mapped(
        builder.body_steps(b, stitch, f"Building '{name}'"), lambda x: 0.4 * x)
    report["faces"] += ok
    report["failed"] += failed
    if brep is None:
        return None
    if abs(s_mm - 1.0) > 1e-15:
        builder.sm.scale(brep, (s_mm, s_mm, s_mm))
    yield (0.45, f"{'Placing' if shown else 'Meshing'} '{name}' ({n} faces)", True)
    obj = _new_mesh_object(name, coll)
    try:
        store.set_geometry_text(obj, store.brep_to_text(brep), context, keep_untrimmed=False, mesh=shown)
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
    V = np.asarray(md["vertices"], float).reshape(-1, 3) * f
    clean = store.fill_mesh(me, V, md["faces"])     # faces: (m, 4) from the kernel, or a sequence of 3 or 4 each
    uvs = md.get("uvs")
    if uvs is not None and len(uvs) and len(uvs) == len(V):
        set_vertex_uvs(me, np.asarray(uvs, np.float32))
    if not clean:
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
    P = np.asarray(pts, float).reshape(-1, 3) * f
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", P.astype(np.float32).ravel())
    me.update()
    obj = bpy.data.objects.new(name, me)
    coll.objects.link(obj)
    return obj


# --------------------------------------------------------------------------
# Operator
# --------------------------------------------------------------------------

# Rhino's unit systems (ON::LengthUnitSystem): (name, short)
UNIT_NAMES = {0: ("no units", ""), 1: ("microns", "µm"), 2: ("millimeters", "mm"), 3: ("centimeters", "cm"),
              4: ("meters", "m"), 5: ("kilometers", "km"), 6: ("microinches", "µin"), 7: ("mils", "mil"),
              8: ("inches", "in"), 9: ("feet", "ft"), 10: ("miles", "mi"), 11: ("custom units", ""),
              12: ("angstroms", "Å"), 13: ("nanometers", "nm"), 14: ("decimeters", "dm"), 15: ("dekameters", "dam"),
              16: ("hectometers", "hm"), 17: ("megameters", "Mm"), 18: ("gigameters", "Gm"), 19: ("yards", "yd"),
              20: ("printer points", "pt"), 21: ("printer picas", "pc"), 22: ("nautical miles", "nmi"),
              23: ("astronomical units", "au"), 24: ("light years", "ly"), 25: ("parsecs", "pc")}


def _num(x):
    return f"{x:.4g}" if abs(x) < 1e4 else f"{x:,.0f}"


def size_text(bbox, unit_system, scale, scene):
    """("30 x 20 x 40 cm", "0.3 x 0.2 x 0.4 m") for a box in file units: as Rhino gives it, and as it
    lands in the scene (scale: Blender units per file unit). None without a box."""
    if not bbox:
        return None
    d = [float(bbox[1][i]) - float(bbox[0][i]) for i in range(3)]
    short = UNIT_NAMES.get(unit_system, ("", ""))[1]
    in_file = " x ".join(_num(x) for x in d) + (f" {short}" if short else "")
    us = scene.unit_settings
    if us.system == 'NONE':
        return in_file, " x ".join(_num(x * scale) for x in d) + " BU"
    m = [x * scale * (us.scale_length or 1.0) for x in d]          # metres
    units = {"KILOMETERS": (1000.0, "km"), "METERS": (1.0, "m"), "CENTIMETERS": (0.01, "cm"),
             "MILLIMETERS": (0.001, "mm"), "MICROMETERS": (1e-6, "µm"), "MILES": (1609.344, "mi"),
             "FEET": (0.3048, "ft"), "INCHES": (0.0254, "in"), "THOU": (0.0000254, "thou")}
    u = us.length_unit
    if u not in units:                                              # adaptive: by the largest side
        big = max(m)
        if us.system == 'IMPERIAL':
            u = "FEET" if big >= 0.3048 else "INCHES"
        else:
            u = "METERS" if big >= 1.0 else "CENTIMETERS" if big >= 0.01 else "MILLIMETERS"
    k, short = units[u]
    return in_file, " x ".join(_num(x / k) for x in m) + f" {short}"


_peeks = {}
KEEP_SECONDS = 600.0     # how long the kernel keeps a model the import options read, waiting for the import


def _forget_kept():
    try:
        from .kernel import load
        ext = load().blender_ext
        if hasattr(ext, "forget_3dm"):
            ext.forget_3dm()
    except Exception:
        pass
    return None


def peek(path):
    """The kernel's summary of a .3dm file (blender_ext.peek_3dm), cached by path and change time;
    a string when it cannot be read."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_mtime_ns, st.st_size)
    if key not in _peeks:
        try:
            from .kernel import load
            sm = load()
            if len(_peeks) > 64:
                _peeks.clear()
            _peeks[key] = sm.blender_ext.peek_3dm(path)
            # the kernel keeps the model it read for the import that usually follows; if none does,
            # it is freed after a while
            if bpy.app.timers.is_registered(_forget_kept):
                bpy.app.timers.unregister(_forget_kept)
            bpy.app.timers.register(_forget_kept, first_interval=KEEP_SECONDS)
        except Exception as exc:
            _peeks[key] = str(exc).splitlines()[0] if str(exc) else "not a .3dm file it can read"
    return _peeks[key]


def draw_summary(layout, context, path, extra_scale=1.0):
    """The file's units, contents and size, above the import options."""
    if not path or not os.path.isfile(path) or not path.lower().endswith(".3dm"):
        return
    d = peek(path)
    box = layout.box()
    col = box.column(align=True)
    if not isinstance(d, dict):
        col.label(text=f"Can't read this file: {d}", icon='ERROR')
        return
    mpu = d["meters_per_unit"]
    if not mpu or not math.isfinite(mpu) or mpu <= 0:
        mpu = 0.001
    name = UNIT_NAMES.get(d["unit_system"], ("units",))[0]
    ver = d.get("archive_version", 0)
    col.label(text=f"Rhino {ver // 10 if ver >= 50 else ver} file in {name}", icon='FILE_3D')
    c = d["counts"]

    def n(v, one, many):
        return f"{v} {one if v == 1 else many}"

    if c.get("brep"):
        col.label(text=n(c["brep"], "polysurface", "polysurfaces") + ", " + n(d["faces"], "face", "faces"))
    parts = [n(c[k], one, many) for k, one, many in
             (("curve", "curve", "curves"), ("mesh", "mesh", "meshes"), ("subd", "SubD", "SubD"),
              ("points", "point set", "point sets"), ("instance", "block instance", "block instances"),
              ("other", "other object (skipped)", "other objects (skipped)")) if c.get(k)]
    if parts or not c.get("brep"):
        col.label(text=", ".join(parts) or "No objects")
    look = [n(v, one, many) for v, one, many in ((d.get("materials", 0), "material", "materials"),
                                                (c.get("light", 0), "light", "lights"),
                                                (d.get("views", 0), "named view", "named views")) if v]
    if look:
        col.label(text=", ".join(look))
    sc = context.scene.unit_settings.scale_length or 1.0
    sz = size_text(d.get("bbox"), d["unit_system"], mpu / sc * extra_scale, context.scene)
    if sz:
        col.label(text=f"Size {sz[0]}")
        col.label(text=f"In this scene: {sz[1]}")


def draw_options(layout, props, context):
    """The import options (the file browser's side panel, the drop popup): the file's summary, then
    the options in panels. props: the operator (or its properties)."""
    layout.use_property_split = True
    layout.use_property_decorate = False
    draw_summary(layout, context, props.filepath, props.extra_scale)
    header, body = layout.panel("NPROTO_3dm_import_include", default_closed=False)
    header.label(text="Include")
    if body:
        col = body.column(heading="Objects", align=True)
        col.prop(props, "curves")
        col.prop(props, "meshes")
        col.prop(props, "subd")
        col.prop(props, "blocks")
        row = body.row()
        row.active = props.blocks
        row.prop(props, "block_instances")
        col = body.column(heading="Look", align=True)
        col.prop(props, "materials")
        col.prop(props, "lights")
        col.prop(props, "cameras")
    header, body = layout.panel("NPROTO_3dm_import_geometry", default_closed=False)
    header.label(text="Geometry")
    if body:
        body.prop(props, "exact_bodies")
        body.prop(props, "stitch")
        body.prop(props, "layers_as_collections")
    header, body = layout.panel("NPROTO_3dm_import_transform", default_closed=False)
    header.label(text="Transform")
    if body:
        body.prop(props, "extra_scale")


class NPROTO_OT_import_3dm(bpy.types.Operator, ImportHelper):
    """Import a Rhino .3dm file: polysurfaces, solids and surfaces as exact trimmed NURBS, curves, meshes,
    SubD cages and blocks, by layer"""
    bl_idname = "nproto.import_3dm"
    bl_label = "Import Rhino 3DM"
    bl_options = {'REGISTER', 'PRESET'}      # the job (iojobs) makes the undo step when it is done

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
    block_instances: EnumProperty(name="Block Instances", default='AUTO', items=[
        ('AUTO', "Auto", f"One object for all instances of a block on a layer when there are more than "
                         f"{AUTO_MIN:,} of them (fast for particle exports), else one object each"),
        ('ONE_OBJECT', "One Object per Block", "One object for all instances of a block on a layer"),
        ('SEPARATE', "Separate Objects", "One collection-instance object for each instance (slow for many)")])
    extra_scale: FloatProperty(name="Scale", default=1.0, min=1e-6, soft_max=1000.0,
                               description="Extra scale on top of the file's own units (1: true size in the "
                                           "scene's units)")
    materials: BoolProperty(name="Materials", default=True,
                            description="Rhino's materials as Blender materials, with their textures, per-face "
                                        "materials and Rhino's texture coordinates (off: only their colour)")
    lights: BoolProperty(name="Lights", default=True, description="Rhino's lights as Blender lights")
    cameras: BoolProperty(name="Named Views", default=True,
                          description="Rhino's named views as cameras, with the same view")
    exact_bodies: EnumProperty(name="Exact Bodies", default='WHEN_NEEDED', items=[
        ('WHEN_NEEDED', "When Needed", "Show each polysurface with the mesh Rhino saved for it, and build its exact "
                                       "body when a tool first needs it (large files open in seconds)"),
        ('AT_IMPORT', "At Import", "Build every polysurface's exact body now (slow for files of thousands)")])

    def invoke(self, context, event):
        # a file dropped on the viewport: these options as a popup; from the menu: the file browser
        return ImportHelper.invoke_popup(self, context)

    def draw(self, context):
        draw_options(self.layout, self, context)

    def _args(self):
        return (self.filepath, self.stitch, self.extra_scale, self.layers_as_collections, self.curves,
                self.meshes, self.subd, self.blocks)

    def execute(self, context):
        if not os.path.isfile(self.filepath):
            self.report({'ERROR'}, f"No such file: {self.filepath}")
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        args = self._args()
        bi, eb = self.block_instances, self.exact_bodies      # (the job runs after this operator is gone)
        look = {"materials": self.materials, "lights": self.lights, "cameras": self.cameras}
        if self.options.is_invoke and iojobs.interactive(context):
            # from the UI: a job with a progress bar (a script calling the operator gets the result at once)
            out = {}

            def make(jc):
                return import_steps(jc, *args, out=out, block_instances=bi, exact_bodies=eb, **look)

            def finish(ctx, result, stopped, error):
                objs, rep = result if result else (out.get("objects", []), out.get("report"))
                if rep is None:
                    return {'ERROR'}, f".3dm import failed: {error}"
                _select(ctx, objs)
                level, msg = report_message(rep)
                if stopped:
                    return {'WARNING'}, "Stopped -- " + msg
                if error is not None:
                    return {'ERROR'}, f".3dm import failed ({error}) -- " + msg
                return level, msg

            iojobs.start(context, f"Importing {os.path.basename(self.filepath)}", make, finish, undo=True)
            return {'FINISHED'}
        try:
            objs, rep = import_into_scene(context, *args, block_instances=bi, exact_bodies=eb, **look)
        except Exception as exc:
            self.report({'ERROR'}, f".3dm import failed: {exc}")
            return {'CANCELLED'}
        _select(context, objs)
        self.report(*report_message(rep))
        return {'FINISHED'}


def _select(context, objs):
    for o in context.selected_objects:
        o.select_set(False)
    objs = [o for o in objs if o.name in bpy.data.objects]
    for o in objs:
        if o.name in context.view_layer.objects and o.visible_get():
            o.select_set(True)
    if objs and objs[-1].name in context.view_layer.objects:
        context.view_layer.objects.active = objs[-1]


class NPROTO_FH_3dm(bpy.types.FileHandler):
    """Drag a .3dm file onto the viewport or the outliner: the import options as a popup."""
    bl_idname = "NPROTO_FH_3dm"
    bl_label = "Rhino 3DM (NURBS)"
    bl_import_operator = "nproto.import_3dm"
    bl_file_extensions = ".3dm"

    @classmethod
    def poll_drop(cls, context):
        from bpy_extras.io_utils import poll_file_object_drop
        return poll_file_object_drop(context)


def report_message(rep):
    def n(k, one, many):
        return f"{rep[k]} {one if rep[k] == 1 else many}"

    parts = []
    if rep["bodies"]:
        parts.append(n("bodies", "polysurface", "polysurfaces") + f" ({rep['solids']} closed)")
    for k, one, many in (("surfaces", "surface", "surfaces"), ("curves", "curve", "curves"),
                         ("meshes", "mesh", "meshes"), ("subd", "SubD", "SubD"),
                         ("instances", "block instance", "block instances"), ("materials", "material", "materials"),
                         ("lights", "light", "lights"), ("cameras", "camera", "cameras")):
        if rep.get(k):
            parts.append(n(k, one, many))
    msg = "Imported " + (", ".join(parts) or "nothing") + ", " + n("faces", "face", "faces")
    name = UNIT_NAMES.get(rep.get("unit_system"), (None,))[0]
    if name:
        msg += f" from a file in {name}"
    try:
        sz = size_text(rep.get("bbox"), rep.get("unit_system"), rep["scale"], bpy.context.scene)
    except Exception:
        sz = None
    if sz:
        msg += f": {sz[0]}" + ("" if sz[1].replace(" ", "") == sz[0].replace(" ", "") else f" ({sz[1]} here)")
    msg += f", in {rep['seconds']:.1f} s"
    if rep.get("unbuilt"):
        msg += f" ({rep['unbuilt']} built when a tool needs them)"
    if rep["skipped"]:
        msg += " -- skipped: " + ", ".join(f"{k} ({v})" for k, v in sorted(rep["skipped"].items()))
    missing = rep.get("textures_missing") or []
    if missing:
        names = ", ".join(rmat.basename(p) for p in missing[:3]) + (", ..." if len(missing) > 3 else "")
        msg += f" -- {len(missing)} texture{'' if len(missing) == 1 else 's'} not found: {names}"
    if rep["failed"]:
        top = sorted(rep["reasons"].items(), key=lambda kv: -kv[1])[:3]
        msg += f" -- {rep['failed']} could not be built: " + "; ".join(f"{k} ({v})" for k, v in top)
        return {'WARNING'}, msg
    return ({'WARNING'} if missing else {'INFO'}), msg


def menu_import(self, context):
    self.layout.operator(NPROTO_OT_import_3dm.bl_idname, text="Rhino (.3dm)")


def build_steps(objs):
    """Build these unbuilt bodies (a job generator, iojobs): yields its progress, returns (built, failed)."""
    objs = [o for o in objs if store.is_unbuilt(o)]
    weights = [1.0 + store.unbuilt_info(o).get("edges", 0) / 50.0 for o in objs]
    total, done, built, failed = sum(weights) or 1.0, 0.0, 0, []
    for o, w in zip(objs, weights):
        info = store.unbuilt_info(o)
        yield (done / total, f"Building '{o.name}' ({info.get('faces', 0):,} faces)", w > 50.0)
        try:
            store.ensure_built(o)
            built += 1
        except Exception as exc:
            failed.append(f"{o.name}: {str(exc)[:80]}")
        done += w
    return built, failed


class NPROTO_OT_build_exact_bodies(bpy.types.Operator):
    """Build the exact NURBS body of the selected polysurfaces imported from a .3dm that still show Rhino's mesh
    (tools build a body by themselves when they need it; this builds them now)"""
    bl_idname = "nproto.build_exact_bodies"
    bl_label = "Build Exact Body"
    bl_options = {'REGISTER'}       # the job makes the undo step

    @classmethod
    def poll(cls, context):
        return any(store.is_unbuilt(o) for o in context.selected_objects) or store.is_unbuilt(context.active_object)

    def execute(self, context):
        objs = list(context.selected_objects)
        if context.active_object is not None and context.active_object not in objs:
            objs.append(context.active_object)
        objs = [o for o in objs if store.is_unbuilt(o)]

        def message(result):
            built, failed = result
            if failed:
                return {'WARNING'}, f"Built {built} of {built + len(failed)}: " + "; ".join(failed[:3])
            return {'INFO'}, f"Built {built} exact bod{'y' if built == 1 else 'ies'}"

        if self.options.is_invoke and iojobs.interactive(context):
            def finish(ctx, result, stopped, error):
                if error is not None:
                    return {'ERROR'}, f"Build failed: {error}"
                if stopped or result is None:
                    return {'WARNING'}, "Stopped: the bodies built so far stay built"
                return message(result)

            iojobs.start(context, "Building exact bodies", lambda jc: build_steps(objs), finish, undo=True)
            return {'FINISHED'}
        self.report(*message(iojobs.run_sync(build_steps(objs))))
        return {'FINISHED'}


classes = (NPROTO_OT_import_3dm, NPROTO_FH_3dm, NPROTO_OT_build_exact_bodies)


def register():
    bpy.types.TOPBAR_MT_file_import.append(menu_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
