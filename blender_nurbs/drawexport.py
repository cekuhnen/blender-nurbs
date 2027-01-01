"""Export Drawing: the 3D view as an SVG or DXF drawing, for quick drawings.

What the view shows, flattened as it is seen: the NURBS objects' edges (not seams) and
their silhouettes (where a curved face turns away, from the tessellation),
curves, the annotations (dimensions, notes, names) as Annotate draws
them, with their text, and the pinned readings and curvature combs as
Measure draws them. Hidden lines are left out, or dashed on their own
layer: a sample of a line is hidden when a NURBS object's mesh lies between
it and the eye (a ray toward the eye from just in front of it). Lines break
around the labels, as on a drawing.

An orthographic view exports to scale: model units in millimetres times the
scene's unit scale, divided by Scale (1:Scale), the origin where the world
origin is seen, x to the view's right and y up; so a DXF of the Front view
at 1:1 measures true lengths. Text and arrows keep their size relative to
the model as on screen. A perspective view exports the picture, 0.25 mm a
pixel, not to scale.

The DXF is R12 (AC1009), read by every CAD program: layers VISIBLE,
HIDDEN (DASHED), DIMENSIONS, NEEDLES, MEASURE, COMBS, TEXT, with LINE, POLYLINE, SOLID (arrow heads)
and TEXT; characters outside ANSI as \\U+XXXX. The SVG is plain SVG 1.1 in
millimetres, white paper.

Geometry here is numpy (build() takes a View, so tests need no window).
"""

import math

import numpy as np

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ExportHelper

from . import store

EDGE_SAMPLES = 64           # at least this many pieces on a B-rep edge, for its hidden parts (a curve, not a span)
CREASE_COS = math.cos(math.radians(40.0))   # silhouettes: only between triangles closer than this (no creases)
PX_MM = 0.25                # a perspective view: millimetres a pixel
LABEL_PAD = 2.0             # px around a label the lines break for

LAYERS = {"VISIBLE": 7, "HIDDEN": 8, "DIMENSIONS": 7, "TEXT": 7}
WIDTH_MM = {"VISIBLE": 0.35, "HIDDEN": 0.25, "DIMENSIONS": 0.18, "NEEDLES": 0.13, "MEASURE": 0.18, "COMBS": 0.13,
            "TEXT": 0.18}
OWN_COLOUR = ("NEEDLES", "COMBS")     # layers drawn in their own colours even in black (the colour is the information)


# --------------------------------------------------------------------------
# The view
# --------------------------------------------------------------------------

class View:
    """A 3D view as the export sees it: its size in pixels, its projection
    (4x4 perspective matrix) and view matrix."""

    def __init__(self, width, height, persp, view, perspective):
        self.width, self.height = float(width), float(height)
        self.P = np.asarray(persp, float)
        self.V = np.asarray(view, float)
        self.perspective = bool(perspective)
        Vi = np.linalg.inv(self.V)
        self.eye = Vi[:3, 3]
        self.right, self.up = Vi[:3, 0], Vi[:3, 1]
        self.back = Vi[:3, 2]                       # toward the viewer (an ortho view's eye direction)

    @classmethod
    def from_rv3d(cls, region, rv3d):
        return cls(region.width, region.height, rv3d.perspective_matrix, rv3d.view_matrix,
                   rv3d.is_perspective)

    def project(self, P):
        """World points (N, 3) -> (pixels (N, 2), in front of the eye (N,))."""
        P = np.atleast_2d(np.asarray(P, float))
        h = P @ self.P[:, :3].T + self.P[:, 3]
        w = h[:, 3]
        ok = w > 1e-12
        w = np.where(ok, w, 1.0)
        x = (h[:, 0] / w * 0.5 + 0.5) * self.width
        y = (h[:, 1] / w * 0.5 + 0.5) * self.height
        return np.stack([x, y], 1), ok

    def q2(self, P):
        q, ok = self.project(P)
        return q[0] if ok[0] else None

    def toward_eye(self, P):
        if self.perspective:
            d = self.eye - np.asarray(P, float)
            return d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-300)
        return np.broadcast_to(self.back, np.shape(P))

    def paper(self, unit_mm, scale):
        """(origin px, mm a pixel): pixels -> paper millimetres. Ortho: to scale,
        the world origin at 0; perspective: PX_MM a pixel."""
        if self.perspective:
            return np.zeros(2), PX_MM
        q0, q1 = self.project(np.array([[0.0, 0, 0], self.right]))[0]
        px_unit = float(np.linalg.norm(q1 - q0)) or 1.0
        return q0, unit_mm / scale / px_unit


# --------------------------------------------------------------------------
# Model lines and what hides them
# --------------------------------------------------------------------------

def _world(obj):
    from . import geom
    return np.array(geom.world_matrix(obj), float)


def mesh_world(obj):
    """(vertices (N, 3) world, triangles (M, 3)) of a NURBS object's mesh."""
    me = obj.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    M = _world(obj)
    V = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    me.calc_loop_triangles()
    T = np.empty(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", T)
    return V, T.reshape(-1, 3)


class Occluder:
    """The NURBS objects' meshes in one BVH: what hides a point from the eye."""

    def __init__(self, meshes, size):
        from mathutils.bvhtree import BVHTree
        Vs, Ts, k = [], [], 0
        for V, T in meshes:
            Vs.append(V)
            Ts.append(T + k)
            k += len(V)
        self.tree = None
        if Vs and sum(len(T) for T in Ts):
            V, T = np.vstack(Vs), np.vstack(Ts)
            self.tree = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
        self.eps = 2e-4 * max(size, 1e-9)

    def visible(self, view, P):
        """Whether each point P (N, 3) is seen: nothing between it and the eye."""
        P = np.atleast_2d(np.asarray(P, float))
        if self.tree is None:
            return np.ones(len(P), bool)
        from mathutils import Vector
        D = view.toward_eye(P)
        out = np.ones(len(P), bool)
        for k, (p, d) in enumerate(zip(P, D)):
            far = float(np.linalg.norm(view.eye - p)) if view.perspective else 1e12
            hit = self.tree.ray_cast(Vector(p + self.eps * d), Vector(d), far)
            out[k] = hit[0] is None
        return out


def densify(L, n):
    """Polyline L (N, 3) with points added along its pieces longer than its
    length / n (a straight edge's two ends -> n pieces); its own points kept,
    since they lie on the curve (a chord's middle lies inside a round solid)."""
    L = np.asarray(L, float)
    seg = np.linalg.norm(np.diff(L, axis=0), axis=1)
    step = float(seg.sum()) / n
    if step <= 0.0:
        return L[:1]
    out = [L[:1]]
    for a, b, h in zip(L[:-1], L[1:], seg):
        m = max(1, int(math.ceil(h / step - 1e-9)))
        out.append(a + np.outer(np.arange(1, m + 1) / m, b - a))
    return np.vstack(out)


def settle(seen):
    """Visibility along a line without lone samples: an end takes its neighbour's
    (a corner shared with edges that go behind is ambiguous), and so does a
    single sample unlike both of its neighbours."""
    seen = np.array(seen, bool)
    if len(seen) >= 3:
        seen[0], seen[-1] = seen[1], seen[-2]
        lone = np.nonzero((seen[1:-1] != seen[:-2]) & (seen[1:-1] != seen[2:]))[0] + 1
        seen[lone] = ~seen[lone]
    return seen


def seam_edges(brep, bedges):
    """Indices of seam edges: those a face meets on both sides (twice in its
    own boundary loops, as a cylinder's side meets its seam); not drawn."""
    out = set()
    for f in brep.faces():
        try:
            co = [e for L in f.boundary_loops() for e, _ in L]
            if len(co) <= len(list(f.edges())):
                continue
        except Exception:
            continue
        for j, e in enumerate(co):
            if any(e == x for x in co[j + 1:]):
                k = next((k for k, g in enumerate(bedges) if g == e), None)
                if k is not None:
                    out.add(k)
    return out


def edge_points(obj):
    """A NURBS object's edges as local polylines whose points all lie on the
    edge: the kernel edge at evenly spaced parameters (at least EDGE_SAMPLES,
    else as many as the display polyline has); the display polyline, made
    denser, where there is no kernel edge."""
    disp = store.display(obj).get("edges", [])
    try:
        brep = store.get_brep(obj)
        bedges = list(brep.edges())
        seams = seam_edges(brep, bedges)
    except Exception:
        bedges, seams = [], set()
    out = []
    for i, pl in enumerate(disp):
        if len(pl) < 2 or i in seams:
            continue
        e = bedges[i] if i < len(bedges) else None
        L = None
        if e is not None:
            try:
                t0, t1 = e.parameter_range()
                n = max(EDGE_SAMPLES, len(pl))
                L = np.array([tuple(e.point_at(t0 + (t1 - t0) * k / n)) for k in range(n + 1)], float)
                tol = 1e-6 * (float(np.ptp(np.asarray(pl, float), axis=0).max()) or 1.0)
                if min(np.linalg.norm(L[0] - pl[0]), np.linalg.norm(L[-1] - pl[0])) > tol:
                    L = None                    # (not where the display edge starts: keep to what is drawn)
            except Exception:
                L = None
        out.append(L if L is not None else densify(np.asarray(pl, float), EDGE_SAMPLES))
    return out


def runs(L, seen):
    """Split polyline L (N, 3) by its points' visibility seen (N,): [(visible,
    polyline)]; a piece between a seen and a hidden point splits at its middle."""
    out, cur, state = [], [L[0]], bool(seen[0])
    for j in range(1, len(L)):
        if bool(seen[j]) == state:
            cur.append(L[j])
            continue
        m = 0.5 * (L[j - 1] + L[j])
        cur.append(m)
        out.append((state, np.array(cur)))
        cur, state = [m, L[j]], bool(seen[j])
    out.append((state, np.array(cur)))
    return [(v, P) for v, P in out if len(P) >= 2]


def chain(pairs):
    """Index pairs (segments) joined into index polylines at shared ends."""
    from collections import defaultdict
    nb = defaultdict(list)
    for e, (a, b) in enumerate(pairs):
        nb[a].append((e, b))
        nb[b].append((e, a))
    used = np.zeros(len(pairs), bool)
    out = []
    starts = [v for v in nb if len(nb[v]) != 2] + list(nb)
    for v0 in starts:
        for e0, _ in nb[v0]:
            if used[e0]:
                continue
            line, v = [v0], v0
            e = e0
            while True:
                used[e] = True
                a, b = pairs[e]
                v = b if a == v else a
                line.append(v)
                nxt = [(f, w) for f, w in nb[v] if not used[f]]
                if len(nb[v]) != 2 or not nxt:
                    break
                e = nxt[0][0]
            out.append(line)
    return out


def silhouettes(V, T, view):
    """Index polylines along which V/T's surface turns away from the eye (its
    outline), between triangles that bend less than a crease (creases are
    B-rep edges, drawn anyway)."""
    if not len(T):
        return []
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    N = np.cross(B - A, C - A)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)
    G = (A + B + C) / 3.0
    face = np.einsum("ij,ij->i", N, view.toward_eye(G))
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    tri = np.tile(np.arange(len(T)), 3)
    key = E[:, 0] * (int(E.max()) + 1) + E[:, 1]
    order = np.argsort(key, kind="stable")
    key, E, tri = key[order], E[order], tri[order]
    starts = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
    two = starts[np.diff(np.r_[starts, len(key)]) == 2]               # edges between exactly two triangles
    t1, t2 = tri[two], tri[two + 1]
    keep = (face[t1] * face[t2] < 0.0) & (np.einsum("ij,ij->i", N[t1], N[t2]) > CREASE_COS)
    return chain([tuple(e) for e in E[two[keep]]])


def curve_polylines(obj, depsgraph):
    """A curve object's evaluated polylines, world space."""
    ev = obj.evaluated_get(depsgraph)
    try:
        me = ev.to_mesh()
    except Exception:
        return []
    try:
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        ed = np.empty(len(me.edges) * 2, np.int64)
        me.edges.foreach_get("vertices", ed)
    finally:
        ev.to_mesh_clear()
    M = _world(obj)
    V = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    return [V[ix] for ix in chain([tuple(e) for e in ed.reshape(-1, 2)])]


def model_lines(objs, view, depsgraph, sil=True, hidden="HIDE"):
    """[(visible, world polyline)] of the NURBS objects' edges and outlines and
    the curves; hidden pieces left out (hidden "HIDE") or kept (else)."""
    nurbs = [o for o in objs if store.is_nurbs(o) and o.type == 'MESH']
    meshes = {o.name: mesh_world(o) for o in nurbs}
    pts = [V for V, _ in meshes.values() if len(V)]
    size = float(np.ptp(np.vstack(pts), axis=0).max()) if pts else 1.0
    occ = Occluder(meshes.values(), size)
    lines = []
    for o in nurbs:
        M = _world(o)
        for L in edge_points(o):
            lines.append(L @ M[:3, :3].T + M[:3, 3])
        if sil:
            V, T = meshes[o.name]
            lines += [V[ix] for ix in silhouettes(V, T, view)]
    for o in objs:
        if o.type == 'CURVE':
            lines += curve_polylines(o, depsgraph)
    out = []
    for L in lines:
        if len(L) < 2:
            continue
        seen = settle(occ.visible(view, L))
        for vis, piece in runs(L, seen):
            if vis or hidden != "HIDE":
                out.append((vis or hidden == "SHOW", piece))
    return out


# --------------------------------------------------------------------------
# 2D: break lines around labels, drop points in line
# --------------------------------------------------------------------------

def clip_out(a, b, rects):
    """The pieces of segment a b (2D) outside every rectangle (x0, y0, x1, y1)."""
    pieces = [(np.asarray(a, float), np.asarray(b, float))]
    for x0, y0, x1, y1 in rects:
        nxt = []
        for p, q in pieces:
            d = q - p
            t0, t1 = 0.0, 1.0
            inside = True
            for pk, qk in ((-d[0], p[0] - x0), (d[0], x1 - p[0]), (-d[1], p[1] - y0), (d[1], y1 - p[1])):
                if abs(pk) < 1e-15:
                    if qk < 0:
                        inside = False
                        break
                    continue
                r = qk / pk
                if pk < 0:
                    t0 = max(t0, r)
                else:
                    t1 = min(t1, r)
            if not inside or t0 >= t1:
                nxt.append((p, q))
                continue
            if t0 > 1e-9:
                nxt.append((p, p + t0 * d))
            if t1 < 1.0 - 1e-9:
                nxt.append((p + t1 * d, q))
        pieces = nxt
    return pieces


def clip_polyline(Q, rects):
    """A 2D polyline broken where it runs through a label: [polylines]."""
    out, cur = [], []
    for a, b in zip(Q[:-1], Q[1:]):
        for p, q in clip_out(a, b, rects):
            if cur and np.allclose(cur[-1], p, atol=1e-9):
                cur.append(q)
            else:
                if len(cur) >= 2:
                    out.append(np.array(cur))
                cur = [p, q]
    if len(cur) >= 2:
        out.append(np.array(cur))
    return out


def simplify(Q, tol=1e-6):
    """Drop the points of a 2D polyline that lie in line with their neighbours."""
    if len(Q) <= 2:
        return Q
    keep = [0]
    for j in range(1, len(Q) - 1):
        a, b, c = Q[keep[-1]], Q[j], Q[j + 1]
        u, v = b - a, c - a
        L = float(np.linalg.norm(v))
        if L == 0.0 or abs(u[0] * v[1] - u[1] * v[0]) / L > tol * max(L, 1.0) or float(u @ v) < 0:
            keep.append(j)
    keep.append(len(Q) - 1)
    return Q[keep]


# --------------------------------------------------------------------------
# The drawing
# --------------------------------------------------------------------------

def annotation_prims(context, view, s=1.0):
    """[(pin, shape_prims)] of the shown annotations, in view pixels (not stale)."""
    from . import annotate, annotmanage, measurepin
    sc = context.scene
    if not getattr(sc, "nproto_pins_show", True):
        return []
    vis = annotmanage.collection_vis(context.view_layer)
    out = []
    for p in measurepin.pins(sc):
        d = measurepin._data(p)
        if d.get("kind") not in annotate.KIND_SET or not annotmanage.shown(p, vis):
            continue
        ev = annotate.evaluate_pin(p)
        if ev is None:
            continue
        st = annotate.style_of(sc, p.style)
        col = tuple(st["color"])
        tol = float(p.tol) if d.get("kind") == "deviation" else 0.0
        if tol > 0.0 and ev.get("value") is not None and ev["value"] > tol:
            col = annotate.COL_OVER
        txt = annotate.text_of(context, d, p.text, ev, p.label, st)
        out.append((p, annotate.shape_prims(ev, txt, col, st, s, view.q2, bool(ev.get("dot")),
                                            (float(p.comb_scale), tol))))
    return out


def reading_prims(context, view, s=1.0):
    """[(pin, measurepin.pin_prims)] of the shown pinned readings and combs, in
    view pixels (stale ones left out)."""
    from . import annotate, annotmanage, measurepin
    sc = context.scene
    if not getattr(sc, "nproto_pins_show", True):
        return []
    vis = annotmanage.collection_vis(context.view_layer)
    out = []
    for p in measurepin.pins(sc):
        if measurepin._data(p).get("kind") in annotate.KIND_SET or not annotmanage.shown(p, vis):
            continue
        try:
            pr = measurepin.pin_prims(context, p, view.q2, s, stale_too=False)
        except Exception as exc:
            print("NURBS Export Drawing:", p.label, exc)
            pr = None
        if pr is not None:
            out.append((p, pr))
    return out


def build(context, view, objs, annotations=True, edges=True, sil=True, hidden="HIDE", scale=1.0,
          colors="BLACK", s=1.0, readings=True):
    """The drawing: {"lines": [(layer, rgb, (N, 2) mm)], "solids": [(layer, rgb, [(x, y) x3])],
    "texts": [(layer, rgb, x, y, height mm, text)], "frames": [(layer, rgb, x0, y0, x1, y1)],
    "scaled": bool} in paper millimetres (y up)."""
    us = context.scene.unit_settings
    unit_mm = (us.scale_length or 1.0) * 1000.0
    o, k = view.paper(unit_mm, scale)
    to_mm = lambda Q: (np.asarray(Q, float) - o) * k                 # noqa: E731
    black = colors == "BLACK"
    ink = lambda c: (0.0, 0.0, 0.0) if black else tuple(float(x) for x in c[:3])     # noqa: E731
    dr = {"lines": [], "solids": [], "texts": [], "frames": [], "scaled": not view.perspective}
    prims = annotation_prims(context, view, s) if annotations else []
    prims += reading_prims(context, view, s) if readings else []
    rects = []
    for p, pr in prims:
        lb = pr["label"]
        if lb is not None:
            rects.append((lb["x0"] - LABEL_PAD, lb["y0"] - LABEL_PAD, lb["x1"] + LABEL_PAD, lb["y1"] + LABEL_PAD))
    if edges:
        for vis, L in model_lines(objs, view, context.evaluated_depsgraph_get(), sil, hidden):
            Q, ok = view.project(L)
            if not ok.all():
                continue
            for piece in clip_polyline(Q, rects):
                dr["lines"].append(("VISIBLE" if vis else "HIDDEN", (0.0, 0.0, 0.0) if vis else (0.45, 0.45, 0.45),
                                    to_mm(simplify(piece))))
    for p, pr in prims:
        layers = pr.get("layers") or ["DIMENSIONS"] + ["NEEDLES"] * (len(pr["segs"]) - 1)
        for (c, w, pts), layer in zip(pr["segs"], layers):
            own = layer in OWN_COLOUR
            for a, b in zip(pts[0::2], pts[1::2]):
                for u, v in clip_out(a, b, rects):
                    dr["lines"].append((layer, tuple(float(x) for x in c[:3]) if own else ink(c),
                                        to_mm(np.array([u, v]))))
        for c, tris in pr["tris"]:
            for j in range(0, len(tris) - 2, 3):
                dr["solids"].append((layers[0] if layers[0] != "NEEDLES" else "DIMENSIONS", ink(c),
                                     [tuple(x) for x in to_mm(tris[j:j + 3])]))
        lb = pr["label"]
        if lb is None:
            continue
        cx, cy = to_mm([0.5 * (lb["x0"] + lb["x1"]), 0.5 * (lb["y0"] + lb["y1"])])
        col = ink(lb["bg"] if lb["dot"] else lb["fg"])
        dr["texts"].append(("TEXT", col, float(cx), float(cy), 0.7 * lb["size"] * k, lb["text"]))
        if lb["dot"]:
            (x0, y0), (x1, y1) = to_mm([lb["x0"], lb["y0"]]), to_mm([lb["x1"], lb["y1"]])
            dr["frames"].append(("TEXT", col, float(x0), float(y0), float(x1), float(y1)))
    return dr


def bounds(dr, margin=5.0):
    pts = [L for _, _, L in dr["lines"]] + [np.array(t) for _, _, t in dr["solids"]]
    pts += [np.array([[x - 0.42 * h * len(t), y - h], [x + 0.42 * h * len(t), y + h]]) for _, _, x, y, h, t in dr["texts"]]
    pts += [np.array([[x0, y0], [x1, y1]]) for _, _, x0, y0, x1, y1 in dr["frames"]]
    if not pts:
        return np.array([0.0, 0.0]), np.array([10.0, 10.0])
    P = np.vstack(pts)
    return P.min(0) - margin, P.max(0) + margin


# --------------------------------------------------------------------------
# Fitting on a page
# --------------------------------------------------------------------------

PAGES = {"A4": (297.0, 210.0), "A3": (420.0, 297.0), "A2": (594.0, 420.0), "A1": (841.0, 594.0),
         "A0": (1189.0, 841.0), "LETTER": (279.4, 215.9), "TABLOID": (431.8, 279.4)}     # landscape, mm
NOTE_MM = 3.5               # the scale note's text height


def page_size(name, orient, wh):
    """(width, height) mm of page name turned for orient (AUTO: as the drawing, size wh, is wider or taller)."""
    W, H = PAGES[name]
    if orient == "PORTRAIT" or (orient == "AUTO" and wh[1] > wh[0]):
        W, H = H, W
    return W, H


def standard_ratio(f):
    """The largest standard drawing ratio at most f: 1, 2, 5 times a power of
    ten (1:1, 1:2, 1:5, 1:10, 1:20, 1:50 ... and 2:1, 5:1, 10:1 ...), and
    1:25, 1:250, 1:2500 (ratio 4 times a power of ten, from 1:25 down)."""
    if f <= 0.0:
        return f
    e = math.floor(math.log10(f * (1.0 + 1e-9)))
    for m in (5.0, 4.0, 2.0, 1.0):
        if m == 4.0 and e > -2:                  # 1:2.5 and 2.5:1 are no standard scales
            continue
        r = m * 10.0 ** e
        if r <= f * (1.0 + 1e-9):
            return r
    return 0.5 * 10.0 ** e


def ratio_text(r):
    """A drawing ratio as written: 1:20, 2:1, 1:1."""
    if r >= 1.0:
        return f"{r:g}:1"
    return f"1:{1.0 / r:.6g}"


def scaled(dr, f):
    """The drawing f times as large (about the origin: the world origin stays at 0)."""
    out = dict(dr)
    out["lines"] = [(ly, c, np.asarray(L) * f) for ly, c, L in dr["lines"]]
    out["solids"] = [(ly, c, [(x * f, y * f) for x, y in T]) for ly, c, T in dr["solids"]]
    out["texts"] = [(ly, c, x * f, y * f, h * f, t) for ly, c, x, y, h, t in dr["texts"]]
    out["frames"] = [(ly, c, x0 * f, y0 * f, x1 * f, y1 * f) for ly, c, x0, y0, x1, y1 in dr["frames"]]
    return out


def fit(dr, page="A4", orient="AUTO", margin=10.0, standard=True, scale=1.0):
    """dr (drawn at 1:scale) fitted on a page: (the drawing, page (w, h) mm,
    the ratio it is at now (to the model; None: a perspective picture)).
    standard: the next smaller standard ratio, so it stays to a scale one
    can measure with; else as large as fits."""
    lo, hi = bounds(dr, 0.0)
    wh = np.maximum(hi - lo, 1e-9)
    W, H = page_size(page, orient, wh)
    room = np.array([W, H]) - 2.0 * margin - [0.0, 2.0 * NOTE_MM]    # (a line for the scale note)
    f = float(min(room / wh))
    to_model = 1.0 / scale                       # the drawing's ratio before fitting
    if dr.get("scaled", True) and standard:
        f = standard_ratio(f * to_model) / to_model
    ratio = f * to_model if dr.get("scaled", True) else None
    out = scaled(dr, f)
    out["page"], out["margin"] = (W, H), float(margin)
    out["note"] = ratio_text(ratio) if ratio is not None else "Not to scale"
    return out, (W, H), ratio


# --------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------

def _hex(c):
    return "#%02x%02x%02x" % tuple(int(round(255 * max(0.0, min(1.0, x)))) for x in c[:3])


def _esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def to_svg(dr):
    """The drawing as SVG text (millimetres, y down, white paper): on its page,
    centred, with its scale note at the lower right, when fit() put it on one;
    else on a sheet its own size."""
    if dr.get("page"):
        W, H = dr["page"]
        c = 0.5 * np.add(*bounds(dr, 0.0)) - [0.0, NOTE_MM]      # (the drawing a little up, above the note)
        lo, hi = c - [0.5 * W, 0.5 * H], c + [0.5 * W, 0.5 * H]
    else:
        lo, hi = bounds(dr)
        W, H = hi - lo
    X = lambda x: x - lo[0]                    # noqa: E731
    Y = lambda y: hi[1] - y                    # noqa: E731
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="{W:.3f}mm" height="{H:.3f}mm" '
           f'viewBox="0 0 {W:.4f} {H:.4f}">',
           f'<rect x="0" y="0" width="{W:.4f}" height="{H:.4f}" fill="#ffffff"/>']
    for layer in ("HIDDEN", "VISIBLE", "COMBS", "NEEDLES", "MEASURE", "DIMENSIONS"):
        items = [(c, L) for ly, c, L in dr["lines"] if ly == layer]
        if not items:
            continue
        dash = ' stroke-dasharray="1.5,0.9"' if layer == "HIDDEN" else ""
        out.append(f'<g id="{layer.lower()}" fill="none" stroke-width="{WIDTH_MM[layer]}" stroke-linecap="round" '
                   f'stroke-linejoin="round"{dash}>')
        for c, L in items:
            pts = " ".join(f"{X(x):.4f},{Y(y):.4f}" for x, y in L)
            out.append(f'<polyline stroke="{_hex(c)}" points="{pts}"/>')
        out.append('</g>')
    if dr["solids"]:
        out.append('<g id="arrows" stroke="none">')
        for _, c, T in dr["solids"]:
            pts = " ".join(f"{X(x):.4f},{Y(y):.4f}" for x, y in T)
            out.append(f'<polygon fill="{_hex(c)}" points="{pts}"/>')
        out.append('</g>')
    if dr["texts"] or dr["frames"]:
        out.append('<g id="text" font-family="Helvetica, Arial, sans-serif" text-anchor="middle">')
        for _, c, x0, y0, x1, y1 in dr["frames"]:
            out.append(f'<rect x="{X(x0):.4f}" y="{Y(y1):.4f}" width="{x1 - x0:.4f}" height="{y1 - y0:.4f}" '
                       f'fill="none" stroke="{_hex(c)}" stroke-width="{WIDTH_MM["TEXT"]}"/>')
        for _, c, x, y, h, t in dr["texts"]:
            out.append(f'<text x="{X(x):.4f}" y="{Y(y) + 0.5 * h:.4f}" font-size="{h / 0.7:.4f}" '
                       f'fill="{_hex(c)}">{_esc(t)}</text>')
        out.append('</g>')
    if dr.get("page") and dr.get("note"):
        m = dr.get("margin", 10.0)
        out.append(f'<text id="scale" x="{W - m:.4f}" y="{H - m:.4f}" font-size="{NOTE_MM / 0.7:.4f}" '
                   f'font-family="Helvetica, Arial, sans-serif" text-anchor="end" fill="#000000">'
                   f'{_esc(dr["note"])}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"


ACI = {1: (1, 0, 0), 2: (1, 1, 0), 3: (0, 1, 0), 4: (0, 1, 1), 5: (0, 0, 1), 6: (1, 0, 1), 7: (0, 0, 0),
       8: (0.5, 0.5, 0.5), 9: (0.75, 0.75, 0.75), 30: (1, 0.5, 0), 140: (0.5, 0.75, 1)}


def aci(c):
    """The nearest AutoCAD colour index (7: black on white paper, white on black)."""
    c = np.asarray(c[:3], float)
    return min(ACI, key=lambda k: float(np.sum((c - ACI[k]) ** 2)))


DXF_SUBS = {"Ø": "%%c", "°": "%%d", "±": "%%p"}


def dxf_text(t):
    """Text for an R12 TEXT entity: %% codes for Ø ° ±, \\U+XXXX beyond ASCII."""
    out = []
    for ch in t:
        if ch in DXF_SUBS:
            out.append(DXF_SUBS[ch])
        elif ord(ch) < 128:
            out.append(ch)
        else:
            out.append("\\U+%04X" % ord(ch))
    return "".join(out)


def to_dxf(dr):
    """The drawing as DXF R12 text (millimetres, y up)."""
    lo, hi = bounds(dr, 0.0)
    g = []

    def w(code, val):
        if isinstance(val, float):
            val = f"{val:.6f}"
        g.append(f"{code:>3}\n{val}")

    w(0, "SECTION"); w(2, "HEADER")
    w(9, "$ACADVER"); w(1, "AC1009")
    w(9, "$DWGCODEPAGE"); w(3, "ANSI_1252")
    w(9, "$INSUNITS"); w(70, 4)
    w(9, "$MEASUREMENT"); w(70, 1)
    w(9, "$EXTMIN"); w(10, float(lo[0])); w(20, float(lo[1])); w(30, 0.0)
    w(9, "$EXTMAX"); w(10, float(hi[0])); w(20, float(hi[1])); w(30, 0.0)
    w(9, "$LTSCALE"); w(40, 1.0)
    w(0, "ENDSEC")
    w(0, "SECTION"); w(2, "TABLES")
    w(0, "TABLE"); w(2, "LTYPE"); w(70, 2)
    w(0, "LTYPE"); w(2, "CONTINUOUS"); w(70, 0); w(3, "Solid line"); w(72, 65); w(73, 0); w(40, 0.0)
    w(0, "LTYPE"); w(2, "DASHED"); w(70, 0); w(3, "__ __ __"); w(72, 65); w(73, 2); w(40, 2.4)
    w(49, 1.5); w(49, -0.9)
    w(0, "ENDTAB")
    layers = dict(LAYERS, NEEDLES=3, MEASURE=7, COMBS=6)
    w(0, "TABLE"); w(2, "LAYER"); w(70, len(layers))
    for name, col in layers.items():
        w(0, "LAYER"); w(2, name); w(70, 0); w(62, col); w(6, "DASHED" if name == "HIDDEN" else "CONTINUOUS")
    w(0, "ENDTAB")
    w(0, "TABLE"); w(2, "STYLE"); w(70, 1)
    w(0, "STYLE"); w(2, "STANDARD"); w(70, 0); w(40, 0.0); w(41, 1.0); w(50, 0.0); w(71, 0); w(42, 2.5)
    w(3, "txt"); w(4, "")
    w(0, "ENDTAB")
    w(0, "ENDSEC")
    w(0, "SECTION"); w(2, "ENTITIES")
    for layer, c, L in dr["lines"]:
        col = aci(c) if layer in ("DIMENSIONS", "NEEDLES", "MEASURE", "COMBS") else 256
        if len(L) == 2:
            w(0, "LINE"); w(8, layer); w(62, col)
            w(10, float(L[0][0])); w(20, float(L[0][1])); w(30, 0.0)
            w(11, float(L[1][0])); w(21, float(L[1][1])); w(31, 0.0)
            continue
        w(0, "POLYLINE"); w(8, layer); w(62, col); w(66, 1); w(10, 0.0); w(20, 0.0); w(30, 0.0); w(70, 0)
        for x, y in L:
            w(0, "VERTEX"); w(8, layer); w(10, float(x)); w(20, float(y)); w(30, 0.0)
        w(0, "SEQEND"); w(8, layer)
    for layer, c, T in dr["solids"]:
        w(0, "SOLID"); w(8, layer); w(62, aci(c))
        (x0, y0), (x1, y1), (x2, y2) = T
        for k, (x, y) in enumerate(((x0, y0), (x1, y1), (x2, y2), (x2, y2))):
            w(10 + k, float(x)); w(20 + k, float(y)); w(30 + k, 0.0)
    for layer, c, x0, y0, x1, y1 in dr["frames"]:
        w(0, "POLYLINE"); w(8, layer); w(62, aci(c)); w(66, 1); w(10, 0.0); w(20, 0.0); w(30, 0.0); w(70, 1)
        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            w(0, "VERTEX"); w(8, layer); w(10, float(x)); w(20, float(y)); w(30, 0.0)
        w(0, "SEQEND"); w(8, layer)
    for layer, c, x, y, h, t in dr["texts"]:
        w(0, "TEXT"); w(8, layer); w(62, aci(c))
        w(10, float(x)); w(20, float(y)); w(30, 0.0); w(40, float(h)); w(1, dxf_text(t))
        w(72, 1); w(11, float(x)); w(21, float(y)); w(31, 0.0); w(73, 2)
    w(0, "ENDSEC")
    w(0, "EOF")
    return "\n".join(g) + "\n"


# --------------------------------------------------------------------------
# The operator
# --------------------------------------------------------------------------

def view3d(context):
    """(area, region, region_3d) of the 3D view to export: the one it was run
    from, else the largest in the window."""
    areas = [context.area] if context.area is not None and context.area.type == 'VIEW_3D' else []
    if not areas and context.screen is not None:
        areas = sorted((a for a in context.screen.areas if a.type == 'VIEW_3D'),
                       key=lambda a: -a.width * a.height)
    for a in areas:
        reg = next((r for r in a.regions if r.type == 'WINDOW'), None)
        if reg is not None and a.spaces.active.region_3d is not None:
            return a, reg, a.spaces.active.region_3d
    return None, None, None


def objects(context, selected_only=False):
    objs = context.selected_objects if selected_only else context.visible_objects
    return [o for o in objs if o.visible_get() and ((store.is_nurbs(o) and o.type == 'MESH') or o.type == 'CURVE')]


class NPROTO_OT_export_drawing(bpy.types.Operator, ExportHelper):
    """Export the 3D view as a drawing (SVG or DXF): the model's edges and outlines
    as seen, hidden lines left out or dashed, and the annotations with their
    text. An orthographic view is to scale"""
    bl_idname = "nproto.export_drawing"
    bl_label = "Export Drawing"
    bl_options = {'REGISTER'}

    filename_ext = ".svg"
    filter_glob: StringProperty(default="*.svg;*.dxf", options={'HIDDEN'})
    format: EnumProperty(name="Format", default="SVG",
                         items=[("SVG", "SVG", "SVG drawing, in millimetres"),
                                ("DXF", "DXF", "DXF R12 drawing (lines, text), in millimetres")])
    annotations: BoolProperty(name="Annotations", default=True, description="The shown dimensions, notes and names")
    readings: BoolProperty(name="Readings and Combs", default=True,
                           description="The shown pinned measurements and curvature combs (stale ones left out)")
    edges: BoolProperty(name="Model Edges", default=True, description="The NURBS objects' edges and the curves")
    silhouettes: BoolProperty(name="Outlines", default=True,
                              description="Where a curved face turns away from the view (a cylinder's sides)")
    hidden: EnumProperty(name="Hidden Lines", default="HIDE",
                         items=[("HIDE", "Hide", "Leave out what the model hides"),
                                ("DASHED", "Dashed", "Hidden lines dashed, on their own layer"),
                                ("SHOW", "Show", "Every line drawn (a wireframe)")])
    selected_only: BoolProperty(name="Selected Only", default=False, description="Only the selected objects' lines")
    scale: FloatProperty(name="Scale 1:", default=1.0, min=1e-4, soft_max=1000.0,
                         description="Drawing scale of an orthographic view (1:1 is true size; 2 halves it)")
    page: EnumProperty(name="Fit to Page", default="NONE",
                       items=[("NONE", "Off", "The drawing at Scale, on a sheet its own size"),
                              ("A4", "A4", "297 x 210 mm"), ("A3", "A3", "420 x 297 mm"), ("A2", "A2", "594 x 420 mm"),
                              ("A1", "A1", "841 x 594 mm"), ("A0", "A0", "1189 x 841 mm"),
                              ("LETTER", "Letter", "11 x 8.5 in"), ("TABLOID", "Tabloid", "17 x 11 in")],
                       description="SVG: scale the drawing to fit this page, centred, with its scale noted")
    orientation: EnumProperty(name="Orientation", default="AUTO",
                              items=[("AUTO", "Auto", "Landscape for a wide drawing, portrait for a tall one"),
                                     ("LANDSCAPE", "Landscape", ""), ("PORTRAIT", "Portrait", "")])
    standard_scale: BoolProperty(name="Standard Scale", default=True,
                                 description="Fit at the next smaller standard scale (1:1, 1:2, 1:5, 1:10, 1:20, 1:25, 1:50 ... "
                                             "or 2:1, 5:1 ...), not as large as fits")
    margin: FloatProperty(name="Margin (mm)", default=10.0, min=0.0, soft_max=50.0,
                          description="Page margin, in millimetres")
    colors: EnumProperty(name="Colours", default="BLACK",
                         items=[("BLACK", "Black", "Black on white"), ("SHOWN", "As Shown", "The annotations' colours")])

    def check(self, context):
        ext = "." + self.format.lower()
        if not self.filepath.lower().endswith(ext):
            import os
            self.filepath = os.path.splitext(self.filepath)[0] + ext
            return True
        return False

    def invoke(self, context, event):
        if view3d(context)[0] is None:
            self.report({'WARNING'}, "Export Drawing: no 3D view to export")
            return {'CANCELLED'}
        self.filename_ext = "." + self.format.lower()
        return ExportHelper.invoke(self, context, event)

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        lay.prop(self, "format")
        lay.prop(self, "annotations")
        lay.prop(self, "readings")
        lay.prop(self, "edges")
        col = lay.column()
        col.active = self.edges
        col.prop(self, "silhouettes")
        col.prop(self, "hidden")
        col.prop(self, "selected_only")
        svg = self.format == "SVG"
        col = lay.column()
        col.active = svg
        col.prop(self, "page")
        sub = col.column()
        sub.active = svg and self.page != "NONE"
        sub.prop(self, "orientation")
        sub.prop(self, "standard_scale")
        sub.prop(self, "margin")
        row = lay.row()
        row.active = not (svg and self.page != "NONE")
        row.prop(self, "scale")
        lay.prop(self, "colors")

    def execute(self, context):
        area, region, rv3d = view3d(context)
        if area is None:
            self.report({'WARNING'}, "Export Drawing: no 3D view to export")
            return {'CANCELLED'}
        from . import history
        history.finish_now()
        from . import meshdetail
        meshdetail.make_full()                  # (the silhouettes come from the meshes)
        fmt = "DXF" if self.filepath.lower().endswith(".dxf") else self.format
        s = getattr(context.preferences.system, "ui_scale", 1.0) or 1.0
        dr = build(context, View.from_rv3d(region, rv3d), objects(context, self.selected_only),
                   self.annotations, self.edges, self.silhouettes, self.hidden, self.scale, self.colors, s,
                   self.readings)
        on = ""
        if fmt == "SVG" and self.page != "NONE":
            dr, wh, ratio = fit(dr, self.page, self.orientation, self.margin, self.standard_scale, self.scale)
            on = f" at {dr['note']} on {self.page.title() if len(self.page) > 2 else self.page}" \
                 if ratio is not None else f" on {self.page}"
        text = to_dxf(dr) if fmt == "DXF" else to_svg(dr)
        with open(self.filepath, "w", encoding="ascii" if fmt == "DXF" else "utf-8", newline="\n") as f:
            f.write(text)
        n = len(dr["texts"])
        msg = f"Drawing: {len(dr['lines'])} lines, {n} labels{on}" + ("" if dr["scaled"] else
                                                                       "; a perspective view: not to scale")
        self.report({'INFO'} if dr["scaled"] else {'WARNING'}, msg)
        return {'FINISHED'}


def menu_export(self, context):
    self.layout.operator(NPROTO_OT_export_drawing.bl_idname, text="Drawing (.svg / .dxf)")


classes = (NPROTO_OT_export_drawing,)


def register():
    bpy.types.TOPBAR_MT_file_export.append(menu_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_export)
