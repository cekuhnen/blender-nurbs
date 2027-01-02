"""Viewport overlay: B-rep edges, CV nets, and pick highlights."""

import time

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import store

_handle = None
_handle_px = None
_label_cache = {}
pick_overlay = {"hover": None, "picked": [], "colors": [],   # filled by the modal pick operator
                "refused": None,        # the edge under the mouse the tool cannot take (red): Extend
                # Trim's regions before it commits: [(world tris (n,3,3), outline (m,2,3), keep?)]
                "regions": [], "region_hover": None,
                "region_pal": None,     # (colour of keep, of not): Split uses its own pair
                # a command's live value preview (valuedrag.py): {"lines", "tris", "arrow", "label"}
                "preview": None}
COL_PREVIEW = (1.0, 0.62, 0.12)
COL_REGION_KEEP = (0.25, 0.9, 0.4)
COL_REGION_DROP = (1.0, 0.2, 0.2)
# filled by the sketch tools (CV Curve / Line): world-space polylines and points
sketch_overlay = {"curves": [], "hull": [], "cvs": [], "snap": None, "snap_label": None, "axes": [],
                  "refs": [], "cursor": None, "comb": None, "guides": [], "face": [], "face_pts": [],
                  # snap elements with a frame (snapframes.py glyphs): [(world polyline, style, colour)]
                  "elements": []}
COL_CURSOR = (1.0, 1.0, 1.0, 1.0)
COL_SNAP = (0.25, 1.0, 0.45, 1.0)
COL_FACE_PLANE = (0.35, 0.8, 1.0, 0.85)      # the flat face a sketch is drawn on

COL_EDGE = (0.05, 0.05, 0.05, 1.0)
COL_EDGE_SEL = (1.0, 0.55, 0.1, 1.0)
COL_HULL = (0.55, 0.25, 0.85, 0.8)
COL_CV = (0.85, 0.3, 1.0, 1.0)
COL_CV_SEL = (1.0, 0.62, 0.12, 1.0)
COL_CV_ACT = (1.0, 1.0, 1.0, 1.0)
COL_HULL_SEL = (1.0, 0.62, 0.12, 0.9)
COL_ISO = (1.0, 0.78, 0.25, 1.0)
COL_SPAN = (0.1, 0.1, 0.1, 0.6)          # Spans: the knot isoparms of every surface
COL_SPAN_SEL = (0.75, 0.42, 0.1, 0.85)
COL_GHOST = (0.2, 0.85, 1.0, 0.9)
# the hidden object picked in the Construction Tree, whose edges are drawn as a
# ghost; an object hidden with H while active is not one
ghost = {"name": None}
COL_HOVER = (1.0, 0.95, 0.2, 1.0)
COL_REFUSED = (1.0, 0.25, 0.2, 0.9)   # an edge the running tool cannot take
# the curve a drawing tool is making: as thin as the curvature comb outline
SKETCH_W = 1.5
COL_PICKS = [(0.1, 0.8, 1.0, 1.0), (1.0, 0.25, 0.6, 1.0), (0.3, 1.0, 0.4, 1.0), (1.0, 0.75, 0.1, 1.0)]  # last: Loft rails


def _polylines(pl):
    """A pick highlight as a list of polylines: one polyline (points), or
    several (a list of point lists: every edge of a surface on its own, never
    joined end to start)."""
    import numbers
    first = next((p for p in pl if len(p)), None) if pl is not None and len(pl) else None
    if first is None or isinstance(first[0], numbers.Real):     # points: one polyline
        return [pl]
    return list(pl)


def _lines_from_polylines(polys, M, bias=None):
    """World-space line pairs; `bias` = (eye, view_dir, amount) pulls every point
    toward the viewer (see _edge_bias)."""
    out = []
    for pl in polys:
        w = [M @ Vector(p) for p in pl]
        if bias is not None and w:
            w = [Vector(q) for q in pull_toward_viewer([tuple(p) for p in w], bias)]
        for i in range(len(w) - 1):
            out += [w[i], w[i + 1]]
    return out


EDGE_PULL_PX = 3.0      # edges are pulled toward the viewer by at least this many pixels' worth


def _edge_bias(ctx, obj, chord):
    """Exact B-rep edges lie ON the surface, but the shaded mesh is a tessellation
    whose flat triangles bulge up to the chord tolerance off it -- on convex areas
    (fillets, cylinders, seams) the mesh then hides parts of the edges. Pull the
    edge lines toward the viewer by a bit more than that chord error.

    That fixed amount is not enough on an outline: there the face beside the
    edge is seen almost edge-on, so a pixel inward it already lies nearer
    than the edge, the inner half of the (wide) line fails the depth test and
    what is left tangles with Blender's own outline in a broken dash. So the
    pull is also at least EDGE_PULL_PX pixels' worth of world size at each
    point's depth (see pull_toward_viewer).

    (eye, view_dir, amount, px): eye in perspective else None, view_dir in
    orthographic else None, the chord pull, and the pull per unit distance
    from the eye (perspective) or in world units (orthographic)."""
    rv3d = ctx.region_data
    if rv3d is None:
        return None
    M = obj.matrix_world
    corners = [M @ Vector(c) for c in obj.bound_box]
    lo = Vector([min(c[i] for c in corners) for i in range(3)])
    hi = Vector([max(c[i] for c in corners) for i in range(3)])
    amount = 1.5 * chord * store.chord_scale(obj) * ((hi - lo).length or 1.0) + 1e-5
    region = ctx.region
    h = max(region.height, 1) if region is not None else 1000
    # one pixel's world size: 2 / (winmat[1][1] * height), times the distance in perspective
    px = EDGE_PULL_PX * 2.0 / (max(abs(rv3d.window_matrix[1][1]), 1e-12) * h)
    vinv = rv3d.view_matrix.inverted()
    if rv3d.is_perspective:
        return vinv.translation.copy(), None, amount, px
    return None, (vinv.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized(), amount, px


def pull_toward_viewer(W, bias):
    """World points W (n, 3) pulled toward the viewer by `bias` (from
    _edge_bias): along each point's own view ray, so it stays where it is on
    screen, by max(chord pull, pixel pull at that depth)."""
    W = np.asarray(W, np.float64).reshape(-1, 3)
    if bias is None:
        return W
    eye, vdir, amount, px = bias
    if eye is not None:
        D = np.asarray(eye, np.float64) - W
        ln = np.linalg.norm(D, axis=1, keepdims=True)
        return W + D / np.where(ln > 0, ln, 1.0) * np.maximum(amount, px * ln)
    return W + np.asarray(vdir, np.float64) * max(amount, px)


_edge_batches = {}      # object session_uid -> (the display data drawn, its line pairs (n, 3) float32, batch)
EDGE_PULL_MAX = 0.02    # the pull as one matrix: by no more than this share of a point's distance


def _edge_pairs(obj, d):
    """(line pairs (n, 3) float32 in object space, their GPU batch) of obj's edges as its display data d has
    them: made once per display data, not on every redraw (the edges of a body with a thousand of them took
    50 ms a redraw as Python lists)."""
    hit = _edge_batches.get(obj.session_uid)
    if hit is not None and hit[0] is d:
        return hit[1], hit[2]
    segs = []
    for pl in d.get("edges", []):
        A = np.asarray(pl, np.float32).reshape(-1, 3)
        if len(A) > 1:
            segs.append(np.stack([A[:-1], A[1:]], axis=1).reshape(-1, 3))
    P = np.ascontiguousarray(np.concatenate(segs), np.float32) if segs else np.zeros((0, 3), np.float32)
    batch = batch_for_shader(gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR'), 'LINES', {"pos": P}) if len(P) else None
    if len(_edge_batches) > 4096:           # (objects long gone)
        _edge_batches.clear()
    _edge_batches[obj.session_uid] = (d, P, batch)
    return P, batch


def _pull_matrix(obj, bias):
    """The pull toward the viewer (pull_toward_viewer) as one matrix, or None where no matrix gives it. In an
    orthographic view it is a shift. In perspective the pixel pull (px times a point's distance) is a scaling
    about the eye; the chord pull is a fixed length, so only where the pixel pull is the larger one at every
    point of obj: wherever the eye is at least amount / px from its bounding box."""
    eye, vdir, amount, px = bias
    if eye is None:
        return Matrix.Translation(Vector(vdir) * max(amount, px))
    M = obj.matrix_world
    C = np.array([M @ Vector(c) for c in obj.bound_box], float)
    gap = np.maximum(np.maximum(C.min(axis=0) - np.array(eye), np.array(eye) - C.max(axis=0)), 0.0)
    if px > EDGE_PULL_MAX or px * float(np.linalg.norm(gap)) < amount:
        return None
    return Matrix.Translation(eye) @ Matrix.Scale(1.0 - px, 4) @ Matrix.Translation(-Vector(eye))


def _draw_edges(ctx, obj, d, chord, color, width):
    """obj's edges (display data d), pulled toward the viewer as _edge_bias says: its batch as it is, placed
    by one matrix; only seen from close up (the chord pull counts) or clipped by a section each point is
    moved on its own."""
    from . import sections as _sx
    bias = _edge_bias(ctx, obj, chord)
    planes = _sx.clip_planes(obj)
    if planes:
        _draw_lines(_sx.keep_segments(_lines_from_polylines(d.get("edges", []), obj.matrix_world, bias), planes),
                    color, width)
        return
    P, batch = _edge_pairs(obj, d)
    if batch is None:
        return
    T = _pull_matrix(obj, bias) if bias is not None else None
    if bias is not None and T is None:
        _draw_lines(_world_biased(P, obj.matrix_world, bias), color, width)
        return
    sh = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    region = bpy.context.region
    gpu.matrix.push()
    try:
        gpu.matrix.multiply_matrix(T @ obj.matrix_world if T is not None else obj.matrix_world)
        sh.uniform_float("viewportSize", (region.width, region.height))
        sh.uniform_float("lineWidth", width)
        sh.uniform_float("color", color)
        batch.draw(sh)
    finally:
        gpu.matrix.pop()


# -- many bodies at once --------------------------------------------------------
# An assembly of 500 parts drawn body by body is 500 matrices, batches and shader calls a redraw. So the edges of all
# bodies that look alike (picked or not) and stand still go into one batch in world space.
GROUP_OVER = 16         # bodies of one look, at least, for a batch of their own
MOVING = 0.5            # s since its last change that a body is drawn on its own (a drag would remake the batch)
_edge_state = {}        # object session_uid -> [display data, matrix, time it changed, world points for the batch]
_edge_groups = {}       # look -> {"key", "hold", "batch", "lo", "hi" (n, 3), "amount" (n,)}


def _group_points(d, M):
    """The line pairs of display data d in world space; a straight edge as one line."""
    segs = []
    for pl in d.get("edges", []):
        A = np.asarray(pl, float).reshape(-1, 3)
        if len(A) < 2:
            continue
        c = A[-1] - A[0]
        L2 = float(c @ c)
        if L2 > 0.0:
            q = A - A[0]
            off = q - np.outer(q @ c / L2, c)
            if float(np.einsum("ij,ij->i", off, off).max()) <= 1e-14 * L2:
                A = A[[0, -1]]
        segs.append(np.stack([A[:-1], A[1:]], axis=1).reshape(-1, 3))
    if not segs:
        return np.zeros((0, 3), np.float32)
    T = np.array(M, float)
    return (np.concatenate(segs) @ T[:3, :3].T + T[:3, 3]).astype(np.float32)


def _edge_group(look, members, chord):
    """The batch of members [(object, display data, state)], made again only when one of them changed."""
    scale = np.array([store.chord_scale(o) for o, _, _ in members])
    key = [(o.session_uid, st[2]) for o, _, st in members], chord, scale.tolist()
    g = _edge_groups.get(look)
    if g is not None and g["key"] == key:
        return g
    pts, lo, hi = [], [], []
    for o, d, st in members:
        if st[3] is None:
            st[3] = _group_points(d, st[1])
        pts.append(st[3])
        C = np.array([st[1] @ Vector(c) for c in o.bound_box], float)
        lo.append(C.min(axis=0))
        hi.append(C.max(axis=0))
    lo, hi = np.array(lo), np.array(hi)
    size = np.linalg.norm(hi - lo, axis=1)
    P = np.concatenate(pts)
    batch = batch_for_shader(gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR'), 'LINES', {"pos": P}) if len(P) else None
    g = _edge_groups[look] = {"key": key, "batch": batch, "lo": lo, "hi": hi,
                              "amount": 1.5 * chord * scale * np.where(size > 0.0, size, 1.0) + 1e-5}      # (as _edge_bias)
    return g


def _draw_all_edges(ctx, items, chord):
    """The edges of items [(object, display data, look)]; look: (colour, width)."""
    from . import sections as _sx
    now = time.monotonic()
    looks, alone = {}, []
    if len(_edge_state) > 4096 + 2 * len(items):        # (objects long gone)
        _edge_state.clear()
        _edge_groups.clear()
    for obj, d, look in items:
        M = obj.matrix_world
        st = _edge_state.get(obj.session_uid)
        if st is None:
            st = _edge_state[obj.session_uid] = [d, M.copy(), 0.0, None]
        elif st[0] is not d or st[1] != M:
            st[:] = d, M.copy(), now, None
        if now - st[2] < MOVING or obj.modifiers and _sx.clip_planes(obj):
            alone.append((obj, d, look))
        else:
            looks.setdefault(look, []).append((obj, d, st))
    rv3d = ctx.region_data
    for look in [k for k in _edge_groups if k not in looks]:
        del _edge_groups[look]
    for look, members in looks.items():
        bias = _edge_bias(ctx, members[0][0], 0.0) if rv3d is not None and len(members) >= GROUP_OVER else None
        if bias is None or bias[0] is not None and bias[3] > EDGE_PULL_MAX:
            _edge_groups.pop(look, None)
            alone += [(o, d, look) for o, d, _ in members]
            continue
        g = _edge_group(look, members, chord)
        eye, vdir, _, px = bias
        if eye is None:
            T, near = Matrix.Translation(Vector(vdir) * px), g["amount"] > px
        else:
            T = Matrix.Translation(eye) @ Matrix.Scale(1.0 - px, 4) @ Matrix.Translation(-Vector(eye))
            e = np.array(eye)
            gap = np.linalg.norm(np.maximum(np.maximum(g["lo"] - e, e - g["hi"]), 0.0), axis=1)
            near = px * gap < g["amount"]
        if g["batch"] is not None:
            _draw_batch(g["batch"], T, *look)
        # seen from close up a body's own chord pull is the larger one (_pull_matrix): drawn on its own as well,
        # on the very same pixels
        alone += [(members[i][0], members[i][1], look) for i in np.nonzero(near)[0].tolist()]
    for obj, d, look in alone:
        _draw_edges(ctx, obj, d, chord, *look)


def _draw_batch(batch, T, color, width):
    sh = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    region = bpy.context.region
    gpu.matrix.push()
    try:
        gpu.matrix.multiply_matrix(T)
        sh.uniform_float("viewportSize", (region.width, region.height))
        sh.uniform_float("lineWidth", width)
        sh.uniform_float("color", color)
        batch.draw(sh)
    finally:
        gpu.matrix.pop()


def _pos(coords):
    """Vertex positions for batch_for_shader: a numpy array as contiguous
    float32. Blender reads a float64 array's bytes as float32, so its
    triangles land anywhere (Shell's picked faces became planes across the
    view); lists are converted by Blender itself."""
    if isinstance(coords, np.ndarray):
        return np.ascontiguousarray(coords, np.float32).reshape(-1, coords.shape[-1] if coords.ndim > 1 else 3)
    return coords


def _draw_lines(coords, color, width):
    if coords is None or len(coords) == 0:
        return
    sh = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    region = bpy.context.region
    sh.uniform_float("viewportSize", (region.width, region.height))
    sh.uniform_float("lineWidth", width)
    sh.uniform_float("color", color)
    batch_for_shader(sh, 'LINES', {"pos": _pos(coords)}).draw(sh)


def _draw_tris(coords, color):
    if coords is None or len(coords) == 0:
        return
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    sh.uniform_float("color", color)
    batch_for_shader(sh, 'TRIS', {"pos": _pos(coords)}).draw(sh)


def _dashes(pl, n=24):
    """Polyline pl as dashes: every other of n pieces."""
    pl = np.asarray(pl, float)
    a, b = pl[0], pl[-1]
    t = np.linspace(0.0, 1.0, 2 * n + 1)
    pts = a + t[:, None] * (b - a)
    return [[pts[i].tolist(), pts[i + 1].tolist()] for i in range(0, 2 * n, 2)]


def _draw_element(pl, style, color):
    """One glyph polyline of a snap element: "main" thick, "axis" thin with
    an arrow head at its end, "dash" a dashed line from its first to last point."""
    pl = np.asarray(pl, float).reshape(-1, 3)
    if len(pl) < 2:
        return
    if style == "dash":
        _draw_lines(_lines_from_polylines(_dashes(pl), _IDENT), color, 1.5)
        return
    _draw_lines(_lines_from_polylines([pl.tolist()], _IDENT), color, 3.0 if style == "main" else 1.5)
    if style == "axis":
        a, b = pl[-2], pl[-1]
        d = b - a
        L = float(np.linalg.norm(d))
        if L > 0:
            d /= L
            x = np.cross(d, (1.0, 0, 0) if abs(d[0]) < 0.9 else (0, 1.0, 0))
            x /= np.linalg.norm(x)
            y = np.cross(d, x)
            h = 0.25 * L
            heads = [[b.tolist(), (b - h * d + 0.4 * h * e).tolist()] for e in (x, -x, y, -y)]
            _draw_lines(_lines_from_polylines(heads, _IDENT), color, 1.5)


def _draw_points(coords, color, size):
    if coords is None or len(coords) == 0:
        return
    sh = gpu.shader.from_builtin('POINT_UNIFORM_COLOR')
    gpu.state.point_size_set(size)
    sh.uniform_float("color", color)
    batch_for_shader(sh, 'POINTS', {"pos": _pos(coords)}).draw(sh)


_topo_cache = {}   # session_uid -> (rev, data)


def topology(obj):
    """CV hull, CV points and span isoparms (lines at the knots) of a
    single-face surface, in object space; None if it has no CV net."""
    rev = obj.get(store.PROP_REV, 0)
    hit = _topo_cache.get(obj.session_uid)
    if hit and hit[0] == rev:
        return hit[1]
    data = None
    try:
        from .kernel import load as _load
        ext = _load().blender_ext
        brep = store.get_brep(obj)
        if brep.face_count() == 1:
            surf = brep.faces()[0].surface()
            d = ext.surface_cvs(surf)
            nu, nv, P = d["count_u"], d["count_v"], [tuple(p) for p in d["points"]]
            hull = []
            for iu in range(nu):
                hull.append([P[iu * nv + iv] for iv in range(nv)])
            for iv in range(nv):
                hull.append([P[iu * nv + iv] for iu in range(nu)])
            (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
            ku = sorted({k for k in d["knots_u"] if u0 - 1e-12 <= k <= u1 + 1e-12})
            kv = sorted({k for k in d["knots_v"] if v0 - 1e-12 <= k <= v1 + 1e-12})
            n = 48
            iso = [[tuple(surf.evaluate(u, v0 + (v1 - v0) * i / n)) for i in range(n + 1)] for u in ku]
            iso += [[tuple(surf.evaluate(u0 + (u1 - u0) * i / n, v)) for i in range(n + 1)] for v in kv]
            data = {"hull": hull, "cvs": P, "iso": iso, "spans": (len(ku) - 1, len(kv) - 1),
                    "count": (nu, nv), "degree": (d["degree_u"], d["degree_v"])}
    except Exception:
        data = None
    _topo_cache[obj.session_uid] = (rev, data)
    return data


_span_cache = {}   # session_uid -> (rev, (m, 3) float32 line pairs in object space)
SPAN_SAMPLES = 64  # points along one span line (before trim ends are refined)


def _iso_runs(face, surf, fixed, a, b, along_u, n):
    """Runs of object-space points of one iso line of the face's surface from
    a to b (u = fixed when along V), inside the trimmed face; each run end
    found on the trim by bisection."""
    def uv(t):
        return (t, fixed) if along_u else (fixed, t)

    def inside(t):
        try:
            return face.classify_uv(*uv(t)) != "outside"
        except Exception:
            return True

    def edge(t_in, t_out):
        for _ in range(12):
            m = 0.5 * (t_in + t_out)
            if inside(m):
                t_in = m
            else:
                t_out = m
        return t_in

    ts = [a + (b - a) * i / n for i in range(n + 1)]
    ins = [inside(t) for t in ts]
    runs, cur = [], []
    for i, t in enumerate(ts):
        if not ins[i]:
            if cur:
                cur.append(edge(ts[i - 1], t))
                runs.append(cur)
                cur = []
            continue
        if not cur and i > 0:
            cur.append(edge(t, ts[i - 1]))
        cur.append(t)
    if cur:
        runs.append(cur)
    out = []
    for r in runs:
        if len(r) < 2:
            continue
        try:
            out.append([tuple(surf.evaluate(*uv(t))) for t in r])
        except Exception:
            pass
    return out


def span_lines(obj):
    """Span isoparms of every face of a NURBS object (lines at the interior
    knots, both directions), clipped to each face's trims: (m, 3) float32
    line pairs in object space (cached per object revision)."""
    import numpy as np
    rev = obj.get(store.PROP_REV, 0)
    hit = _span_cache.get(obj.session_uid)
    if hit and hit[0] == rev:
        return hit[1]
    segs = []
    try:
        from .kernel import load as _load
        ext = _load().blender_ext
        for face in store.get_brep(obj).faces():
            try:
                surf = face.surface()
                d = ext.surface_cvs(surf)
                (fu0, fv0), (fu1, fv1) = face.uv_domain()       # the trim's UV box: no samples wasted outside
            except Exception:
                continue
            polys = []
            for knots, lo, hi, a, b, along_u in ((d["knots_u"], fu0, fu1, fv0, fv1, False),
                                                 (d["knots_v"], fv0, fv1, fu0, fu1, True)):
                eps = 1e-9 * max(hi - lo, 1e-12)
                for k in sorted({float(k) for k in knots if lo + eps < k < hi - eps}):
                    polys += _iso_runs(face, surf, k, a, b, along_u, SPAN_SAMPLES)
            for pl in polys:
                for i in range(len(pl) - 1):
                    segs += (pl[i], pl[i + 1])
    except Exception as exc:
        print("NURBS spans:", exc)
    arr = np.asarray(segs, np.float32).reshape(-1, 3)
    _span_cache[obj.session_uid] = (rev, arr)
    return arr


def _world_biased(L, M, bias):
    """Object-space points L (n, 3) to world space, pulled toward the viewer
    like the edges (see _edge_bias)."""
    import numpy as np
    A = np.array(M, np.float64)
    W = L.astype(np.float64) @ A[:3, :3].T + A[:3, 3]
    return pull_toward_viewer(W, bias).astype(np.float32)


def curve_cage(obj):
    """CV hull of a curve object in world space: (hull line pairs, CVs,
    Bezier handle points). NURBS / Poly splines: the CVs in order (closed when
    cyclic); Bezier splines: each point with its two handles."""
    M = obj.matrix_world
    hull, cvs, handles = [], [], []
    for sp in obj.data.splines:
        if sp.type == 'BEZIER':
            for bp in sp.bezier_points:
                c, h0, h1 = M @ bp.co, M @ bp.handle_left, M @ bp.handle_right
                hull += [h0, c, c, h1]
                cvs.append(c)
                handles += [h0, h1]
            continue
        P = [M @ Vector(p.co[:3]) for p in sp.points]
        for a, b in zip(P, P[1:]):
            hull += [a, b]
        if sp.use_cyclic_u and len(P) > 2:
            hull += [P[-1], P[0]]
        cvs += P
    return hull, cvs, handles


_CURVE_PREVIEW_OPS = ("NPROTO_OT_blend_curve", "nproto.blend_curve", "NPROTO_OT_align_curve", "nproto.align_curve",
                      "NPROTO_OT_draw_curve", "nproto.draw_curve", "NPROTO_OT_rebuild_curve", "nproto.rebuild_curve",
                      "NPROTO_OT_smooth_curve", "nproto.smooth_curve")


def curve_panel(ctx):
    """The properties of the curve tool whose F9 panel is up (Blend / Align /
    CV Curve / Rebuild Curve was the last operator), else None. Their Show CVs / Show Comb
    switches draw the curve it made (selected) like Analyze does."""
    ops = ctx.window_manager.operators
    return ops[-1].properties if ops and ops[-1].bl_idname in _CURVE_PREVIEW_OPS else None


def curve_preview_active(ctx):
    """A curve tool's F9 panel is up with Show CVs on: the curve it is making
    shows its CVs."""
    p = curve_panel(ctx)
    return p is not None and bool(getattr(p, "show_cvs", True))


def curve_comb_shown(ctx):
    """A curve tool's F9 panel is up with Show Comb on."""
    p = curve_panel(ctx)
    return p is not None and bool(getattr(p, "show_comb", False))


def curve_cvs_shown(ctx, obj):
    """Is this curve's CV hull drawn: selected, and CVs / Hulls on or a curve
    tool's F9 panel up with Show CVs? Never in Edit mode, where Blender
    draws its own."""
    if obj.type != 'CURVE' or obj.mode == 'EDIT' or not obj.select_get():
        return False
    v = getattr(ctx.window_manager, "nproto_view", None)
    if v is not None and v.show_cvs:
        return True
    return curve_preview_active(ctx)


def show_cvs_prop(default=True):
    """Show CVs for a curve tool's F9 panel (remembered between runs)."""
    from bpy.props import BoolProperty
    return BoolProperty(name="CVs", default=default, description="Show the curve's CVs and hull")


def show_comb_prop():
    """Show Comb for a curve tool's F9 panel (remembered between runs)."""
    from bpy.props import BoolProperty
    return BoolProperty(name="Comb", default=False,
                        description="Show the curve's curvature comb (Scale and Samples from Analyze > "
                                    "Curvature Comb)")


def draw_curve_show(layout, op):
    """The Show row of a curve tool's F9 panel."""
    row = layout.row(align=True)
    row.label(text="Show")
    row.prop(op, "show_cvs", toggle=True, icon='OUTLINER_DATA_LATTICE')
    row.prop(op, "show_comb", toggle=True, icon='IPO_ELASTIC')


_PREVIEW_OPS = ("NPROTO_OT_rebuild_surface", "nproto.rebuild_surface", "NPROTO_OT_smooth_surface",
                "nproto.smooth_surface", "NPROTO_OT_square", "nproto.square",
                "NPROTO_OT_refit_trim", "nproto.refit_trim",
                "NPROTO_OT_merge_patches", "nproto.merge_patches")


def _rebuild_preview_active(ctx):
    ops = ctx.window_manager.operators
    return bool(ops) and ops[-1].bl_idname in _PREVIEW_OPS


def merge_devmap_shown(ctx):
    """The Merge Patches panel is open with its Deviation Map on: the map to
    draw (from merge.DEVMAP) and its object, else None."""
    ops = ctx.window_manager.operators
    if not ops or ops[-1].bl_idname not in ("NPROTO_OT_merge_patches", "nproto.merge_patches"):
        return None
    if not getattr(ops[-1].properties, "merge_show_dev", False):
        return None
    from . import merge
    dm = merge.DEVMAP
    obj = bpy.data.objects.get(dm.get("obj", "")) if dm else None
    if obj is None or not obj.visible_get():
        return None
    return dm, obj


def _draw_merge_devmap(ctx):
    try:
        hit = merge_devmap_shown(ctx)
        if hit is None:
            return
        dm, obj = hit
        from . import diagnostics
        tol = float(dm["tol"]) or 1e-9
        diagnostics.draw_value_mesh(ctx, obj, dm["id"], *dm["data"], -tol, tol, bands=10.0)
    except Exception as exc:
        print("NURBS Merge Patches deviation map:", exc)


def _square_feature(obj):
    h = obj.get("nproto_hist")
    return isinstance(h, str) and '"op": "square"' in h


def _rebuild_step_open(obj):
    """A Rebuild history step is open for editing in the Feature panel."""
    k = getattr(getattr(obj, "nproto_step", None), "index", -1)
    if k < 0 or "nproto_stack" not in obj:
        return False
    import json
    try:
        raw = json.loads(obj["nproto_stack"])
    except ValueError:
        return False
    return k < len(raw) and raw[k]["op"] in ("rebuild_surface", "refit_trim", "smooth_cvs") and not raw[k]["params"].get("_off")


def cv_net_shown(ctx, obj):
    """Is this NURBS object's CV net drawn (CVs / Hulls on and selected, or the
    active Square / open Rebuild step)? The sketch tools snap to those CVs."""
    if not store.is_nurbs(obj):
        return False
    v = getattr(ctx.window_manager, "nproto_view", None)
    if v is not None and v.show_cvs and obj.select_get():
        return True
    act = ctx.view_layer.objects.active
    return obj == act and (_rebuild_step_open(act) or (act.select_get() and _square_feature(act)))


def _draw_cage(ctx):
    """CV editing: draw the cage like Show CVs (purple hull, square CVs), on top
    of Blender's own edit-mesh wire; selected CVs / hull legs in orange."""
    obj = ctx.view_layer.objects.active
    if obj is None or obj.mode != 'EDIT' or obj.type != 'MESH' or "nproto_cage_of" not in obj:
        return
    import bmesh
    try:
        bm = bmesh.from_edit_mesh(obj.data)
        if not bm.is_valid:
            return
        M = obj.matrix_world.copy()
        W = [M @ v.co for v in bm.verts]
        vsel = [v.select for v in bm.verts]
        hull, hull_sel = [], []
        for e in bm.edges:
            i, j = e.verts[0].index, e.verts[1].index
            (hull_sel if e.select else hull).extend((W[i], W[j]))
        act = bm.select_history.active
        act_i = act.index if isinstance(act, bmesh.types.BMVert) else -1
        del bm, act
    except Exception:
        return
    pts = [W[i] for i in range(len(W)) if not vsel[i]]
    sel = [W[i] for i in range(len(W)) if vsel[i] and i != act_i]
    gpu.state.depth_test_set('NONE')
    _draw_lines(hull, COL_HULL, 1.5)
    _draw_lines(hull_sel, COL_HULL_SEL, 2.0)
    _draw_points(pts, COL_CV, 7.0)
    _draw_points(sel, COL_CV_SEL, 8.0)
    if 0 <= act_i < len(W):
        _draw_points([W[act_i]], COL_CV_ACT, 8.0)
    gpu.state.depth_test_set('LESS_EQUAL')


def _draw():
    """Every overlay tests against the scene's depth but writes none of its
    own: Blender hands POST_VIEW callbacks depth writes on, and then the
    plain edge lines, a picked face's fill and its border (all pulled toward
    the viewer by about the same amount, each sampled a little differently)
    hide one another in a pixel-wise speckle -- dashed highlight edges. With
    no writes, what is drawn later simply lies over what was drawn before."""
    mask = gpu.state.depth_mask_get()
    gpu.state.depth_mask_set(False)
    try:
        _draw_overlays()
        from . import sketchui
        try:
            sketchui.draw_view(bpy.context)            # constrained sketches: state colours, origin and axes
        except Exception as exc:
            print("NURBS sketch overlay:", exc)
    finally:
        gpu.state.depth_mask_set(mask)


def _draw_overlays():
    ctx = bpy.context
    scn = ctx.scene
    v = getattr(ctx.window_manager, "nproto_view", None)
    show_edges = v.show_edges if v else True
    show_cvs = v.show_cvs if v else False
    show_spans = v.show_spans if v else False
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('LESS_EQUAL')
    if _grid_shader is not False and (v is None or v.show_fine_grid):
        _draw_fine_grid_safe(ctx)           # under everything
        gpu.state.depth_test_set('LESS_EQUAL')
    from . import workplanes
    workplanes.draw_grid_safe(ctx)          # the active work plane's grid, under everything too
    gpu.state.depth_test_set('LESS_EQUAL')
    from . import diagnostics
    if v is not None:
        diagnostics.draw_zebra(ctx)          # under the edges
        from . import scanfit
        try:
            scanfit.draw_scan_dev(ctx)
        except Exception as exc:
            print("NURBS scan deviation:", exc)
    _draw_merge_devmap(ctx)
    chord = store.tess_settings(ctx)[0]
    from . import subsel as _ss
    curves, nurbs, edges = [], [], []
    for obj in ctx.visible_objects:
        if obj.type == 'CURVE':
            curves.append(obj)
            continue
        if not store.is_nurbs(obj):
            continue
        nurbs.append(obj)
        if show_edges:
            sel = obj.select_get()
            hot = sel and not _ss.get(obj)[1]      # a body with picked faces / edges: only those light up
            edges.append((obj, store.shown(obj), (COL_EDGE_SEL if hot else COL_EDGE, 2.0 if sel else 1.5)))
    _draw_all_edges(ctx, edges, chord)
    for obj in nurbs if show_spans or show_cvs else ():
        d, M, sel = store.shown(obj), obj.matrix_world, obj.select_get()
        if show_spans and not store.waits(obj, store.W_PREVIEW):
            S = span_lines(obj)
            if len(S):
                _draw_lines(_world_biased(S, M, _edge_bias(ctx, obj, chord)),
                            COL_SPAN_SEL if sel else COL_SPAN, 1.0)
        if show_cvs and sel:
            gpu.state.depth_test_set('NONE')
            only = _ss.faces_shown(obj)          # picked faces (Face mode): only their nets
            for k, net in enumerate(d.get("nets", [])):
                if only is not None and net.get("f", k) not in only:
                    continue
                nu, nv, P = net["nu"], net["nv"], net["p"]
                W = [M @ Vector(p) for p in P]
                hull = []
                for iu in range(nu):
                    for iv in range(nv - 1):
                        hull += [W[iu * nv + iv], W[iu * nv + iv + 1]]
                for iv in range(nv):
                    for iu in range(nu - 1):
                        hull += [W[iu * nv + iv], W[(iu + 1) * nv + iv]]
                _draw_lines(hull, COL_HULL, 1.0)
                _draw_points(W, COL_CV, 6.0)
            gpu.state.depth_test_set('LESS_EQUAL')

    gpu.state.depth_test_set('NONE')
    for obj in curves:                   # curve CV hulls outside Edit mode
        try:
            if not curve_cvs_shown(ctx, obj):
                continue
            hull, cvs, handles = curve_cage(obj)
        except Exception:
            continue
        _draw_lines(hull, COL_HULL, 1.0)
        _draw_points(handles, COL_CV, 4.0)
        _draw_points(cvs, COL_CV, 6.0)
    gpu.state.depth_test_set('LESS_EQUAL')

    _draw_cage(ctx)

    from . import subsel
    try:
        subsel.draw_view(ctx, _draw_lines, _draw_tris, _edge_bias)
    except Exception as exc:
        print("NURBS select:", exc)
    from . import curvesel
    try:
        curvesel.draw_view(ctx, _draw_lines)
    except Exception as exc:
        print("NURBS curve select:", exc)
    gpu.state.depth_test_set('LESS_EQUAL')

    if v is not None:
        diagnostics.draw_combs(ctx, _draw_lines)
        from . import curvetools
        try:
            curvetools.draw_deviation(ctx, _draw_lines)     # Rebuild Curve's F9 panel: deviation comb
        except Exception as exc:
            print("NURBS rebuild deviation:", exc)
        from . import contcheck
        try:
            contcheck.draw_view(ctx, _draw_lines)
        except Exception as exc:
            print("NURBS continuity check:", exc)
        from . import sections
        try:
            sections.draw_view(ctx, _draw_lines)
        except Exception as exc:
            print("NURBS section:", exc)
        from . import isocombs
        try:
            isocombs.draw_view(ctx, _draw_lines)
        except Exception as exc:
            print("NURBS surface combs:", exc)

    # Rebuild Surface: while its F9 panel is up, show the new topology
    # (span isoparms + CV hull) of the rebuilt surfaces
    show_f9 = _rebuild_preview_active(ctx)
    act = ctx.view_layer.objects.active
    step_open = act is not None and store.is_nurbs(act) and (_rebuild_step_open(act) or
                                                              (act.select_get() and _square_feature(act)))
    if show_f9 or step_open:
        gpu.state.depth_test_set('NONE')
        for obj in (ctx.selected_objects if show_f9 else [act]):
            if not store.is_nurbs(obj):
                continue
            t = topology(obj)
            if t is None:
                continue
            M = obj.matrix_world
            _draw_lines(_lines_from_polylines(t["iso"], M), COL_ISO, 2.5)
            _draw_lines(_lines_from_polylines(t["hull"], M), COL_HULL, 1.0)
            _draw_points([M @ Vector(p) for p in t["cvs"]], COL_CV, 6.0)
        gpu.state.depth_test_set('LESS_EQUAL')

    # the active object may be a hidden history input picked in the Construction
    # Tree: show its edges so you can see what you are editing
    act = ctx.view_layer.objects.active
    if (show_edges and act is not None and act.name == ghost["name"] and store.is_nurbs(act)
            and act.hide_get()):
        gpu.state.depth_test_set('NONE')
        _draw_lines(_lines_from_polylines(store.display(act).get("edges", []), act.matrix_world),
                    COL_GHOST, 2.5)

    # pick highlights (world-space polylines)
    gpu.state.depth_test_set('NONE')
    from . import workplanes
    try:
        workplanes.draw_active_marker(ctx)     # the active work plane's axes
    except Exception as exc:
        print("NURBS work plane:", exc)
    regs = pick_overlay.get("regions") or []
    if regs:       # see-through, so a region on a far wall shows too (blending is on)
        hov = pick_overlay.get("region_hover")
        for i, (tris, border, keep) in enumerate(regs):
            pal = pick_overlay.get("region_pal") or (COL_REGION_KEEP, COL_REGION_DROP)
            c = pal[0] if keep else pal[1]
            a = (0.18 if keep else 0.38) + (0.2 if i == hov else 0.0)
            _draw_tris(tris.reshape(-1, 3), (*c, a))
            _draw_lines(border.reshape(-1, 3).tolist(), (*c, 1.0), 3.5 if i == hov else 2.0)
    cols = pick_overlay.get("colors") or []
    if len(cols) != len(pick_overlay["picked"]):
        cols = [min(i, 2) for i in range(len(pick_overlay["picked"]))]
    else:
        cols = [c % len(COL_PICKS) for c in cols]     # Loft: one colour per side
    for pl, c in zip(pick_overlay["picked"], cols):     # one polyline, or several (a surface's edges)
        _draw_lines(_lines_from_polylines(_polylines(pl), _IDENT), COL_PICKS[c], 4.0)
    hov = pick_overlay["hover"]
    if hov:                 # one polyline, or several (an isoparm broken by a trim)
        _draw_lines(_lines_from_polylines(_polylines(hov), _IDENT), COL_HOVER, 4.0)
    if pick_overlay.get("refused"):
        _draw_lines(_lines_from_polylines(_polylines(pick_overlay["refused"]), _IDENT), COL_REFUSED, 3.0)
    pv = pick_overlay.get("preview")
    if pv:
        _draw_preview(pv)
    so = sketch_overlay
    for pl, col in so.get("axes") or []:          # X / Y / Z lock: the axis (or the plane's two axes)
        _draw_lines(_lines_from_polylines([pl], _IDENT), col, 1.5)
    if so.get("face"):                    # the flat face the sketch is (or would be) drawn on
        _draw_lines(_lines_from_polylines(so["face"], _IDENT), COL_FACE_PLANE, 2.0)
    for dashes, col in so.get("guides") or []:    # smart guides the point snapped to (dashed)
        _draw_lines(_lines_from_polylines(dashes, _IDENT), col, 1.0)
    for pl, col, w in so.get("refs") or []:       # the edge (white) / face (beige) a G1 / G2 end follows
        _draw_lines(_lines_from_polylines([pl], _IDENT), col, w)
    for pl, style, col in so.get("elements") or []:   # ring, axis, face, edge of a snap element (Align)
        _draw_element(pl, style, col)
    if so.get("comb"):                     # CV Curve with the comb on: under the curve being drawn
        from . import diagnostics
        diagnostics.draw_comb_geometry(_draw_lines, so["comb"])
    if so["hull"]:
        _draw_lines(_lines_from_polylines([so["hull"]], _IDENT), COL_HULL, 1.5)
    for pl in so["curves"]:
        _draw_lines(_lines_from_polylines([pl], _IDENT), COL_HOVER, SKETCH_W)
    if so["cvs"]:
        _draw_points(so["cvs"], COL_CV, 7.0)
    if so["snap"] is not None:
        _draw_points([so["snap"]], COL_SNAP, 13.0)
    if so.get("cursor") is not None:     # where the next point / CV lands
        _draw_points([so["cursor"]], (0.0, 0.0, 0.0, 1.0), 10.0)
        _draw_points([so["cursor"]], COL_CURSOR, 7.0)
    try:
        from . import symmetry          # a symmetric object's plane; in Edit Mode the selected CVs' twins
        gpu.state.depth_test_set('NONE')
        symmetry.draw(ctx, _draw_lines, _draw_points, _lines_from_polylines, _IDENT)
    except Exception as exc:
        print("NURBS symmetry overlay:", exc)
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('NONE')


_tri_batch = [None, None]           # [the preview's triangles, their batch]: built once per preview


def _preview_tri_batch(tris, sh):
    """The fill's GPU batch, made from the array straight (a pattern's preview
    can hold hundreds of thousands of triangles) and kept while it is the same."""
    if _tri_batch[0] is not tris:
        _tri_batch[1] = batch_for_shader(sh, 'TRIS', {"pos": np.ascontiguousarray(tris, np.float32).reshape(-1, 3)})
        _tri_batch[0] = tris
    return _tri_batch[1]


def _draw_preview(pv):
    """The live value preview: a see-through fill (hidden where the model is in
    front), then its lines over everything, bright where they are seen and
    faint where the model hides them; the arrow's shaft and the draft guide."""
    tris = pv.get("tris")
    lines = _lines_from_polylines(pv.get("lines") or [], _IDENT)
    if tris is None or not len(tris):
        _tri_batch[:] = [None, None]
    else:
        gpu.state.depth_test_set('LESS_EQUAL')
        sh = gpu.shader.from_builtin('UNIFORM_COLOR')
        sh.uniform_float("color", (*COL_PREVIEW, 0.16))
        _preview_tri_batch(tris, sh).draw(sh)
        gpu.state.depth_test_set('NONE')
    _draw_lines(lines, (*COL_PREVIEW, 0.35), 1.5)
    gpu.state.depth_test_set('LESS_EQUAL')
    _draw_lines(lines, (*COL_PREVIEW, 1.0), 2.0)
    gpu.state.depth_test_set('NONE')
    for pl, gcol in pv.get("guides") or []:          # e.g. Revolve's axis
        _draw_lines(_lines_from_polylines([pl], _IDENT), gcol, 1.5)
    for h in pv.get("handles") or []:
        col = COL_HANDLE_HOT if h["hot"] else COL_HANDLE
        if h.get("path") is not None and len(h["path"]) > 1:      # a shaft along a path (an angle's arc)
            _draw_lines(_lines_from_polylines([h["path"]], _IDENT), col, 3.0 if h["hot"] else 2.0)
        elif h["kind"] == "arrow" and h.get("base") is not None:
            _draw_lines([Vector(h["base"]), Vector(h["pos"])], col, 3.0 if h["hot"] else 2.0)


COL_HANDLE = (1.0, 1.0, 1.0, 0.95)
COL_HANDLE_HOT = (1.0, 0.85, 0.2, 1.0)


def _draw_preview_px(region, rv3d):
    """The handles (a constant size on screen: the arrow's head, the draft's
    diamond with its drag direction) and their values beside them."""
    import blf
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    pv = pick_overlay.get("preview")
    if not pv:
        return
    to2d = lambda p: location_3d_to_region_2d(region, rv3d, Vector(p))
    gpu.state.blend_set('ALPHA')
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    for h in pv.get("handles") or []:
        q = to2d(h["pos"])
        if q is None:
            continue
        col = COL_HANDLE_HOT if h["hot"] else COL_HANDLE
        if h["kind"] == "arrow":
            tail = h.get("head_from") if h.get("head_from") is not None else h.get("base")
            a = to2d(tail) if tail is not None else None
            u = (q - a) if a is not None else Vector((0.0, 1.0))
            if u.length < 1.0 and h.get("dir") is not None:     # no length yet: the way it would go
                b = to2d(Vector(h["pos"]) + Vector(h["dir"]) * 1e-3)
                u = (b - q) if b is not None else Vector((0.0, 1.0))
            u = u.normalized() if u.length > 1e-9 else Vector((0.0, 1.0))
            n = Vector((-u.y, u.x))
            L, W = (18.0, 8.0) if h["hot"] else (15.0, 6.5)
            p0, p1, p2 = q + u * 3.0, q - u * L + n * W, q - u * L - n * W
            sh.uniform_float("color", (0.05, 0.05, 0.05, 0.9))
            o0, o1, o2 = q + u * 5.5, q - u * (L + 2) + n * (W + 2), q - u * (L + 2) - n * (W + 2)
            batch_for_shader(sh, 'TRIS', {"pos": [o0[:], o1[:], o2[:]]}).draw(sh)
            sh.uniform_float("color", col)
            batch_for_shader(sh, 'TRIS', {"pos": [p0[:], p1[:], p2[:]]}).draw(sh)
        else:
            b = to2d(Vector(h["pos"]) + Vector(h["dir"]) * 1e-3)
            if b is not None and (b - q).length > 1e-9:     # its drag direction: a short guide
                u = (b - q).normalized()
                _draw_px_line(q - u * 22.0, q + u * 22.0, (*col[:3], 0.6), 1.5)
            r = 8.0 if h["hot"] else 6.5
            if h["kind"] == "tilt":                          # a round knob: it swings, not slides
                _disc(q, r + 1.5, (0.05, 0.05, 0.05, 0.9))
                _disc(q, r, col)
                continue
            _diamond(q, r + 1.5, (0.05, 0.05, 0.05, 0.9))
            _diamond(q, r, col)
    font = 0
    blf.size(font, 13)
    for pos, txt, active in pv.get("labels") or []:
        q = to2d(pos)
        if q is None:
            continue
        w, hgt = blf.dimensions(font, txt)
        x, y = q.x + 14, q.y + 10
        _box(x - 5, y - 4, w + 10, hgt + 8, (0.05, 0.05, 0.05, 0.8))
        blf.color(font, *((1.0, 0.78, 0.4, 1.0) if active else (0.85, 0.85, 0.85, 1.0)))
        blf.position(font, x, y, 0)
        blf.draw(font, txt)


def _draw_px_line(a, b, color, width):
    sh = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    region = bpy.context.region
    sh.uniform_float("viewportSize", (region.width, region.height))
    sh.uniform_float("lineWidth", width)
    sh.uniform_float("color", color)
    batch_for_shader(sh, 'LINES', {"pos": [(a.x, a.y, 0.0), (b.x, b.y, 0.0)]}).draw(sh)


class _Ident:
    def __matmul__(self, v):
        return v


_IDENT = _Ident()


def _draw_paused(ctx, region):
    """Pause Rebuild is on: say so at the bottom of every 3D view."""
    import blf
    from . import history
    s = getattr(ctx.scene, "nproto_settings", None)
    if s is None or not getattr(s, "pause_rebuild", False):
        return
    n = len(history.waiting(ctx.scene))
    txt = "Rebuild paused" + (f" · {n} waiting · press Rebuild in the Feature panel" if n else "")
    font = 0
    blf.size(font, 13)
    w, h = blf.dimensions(font, txt)
    from . import hints
    x, y = (region.width - w) / 2, max(28, hints.HUD["top"] + 14)     # above a tool's key hints
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    sh.uniform_float("color", (0.05, 0.05, 0.05, 0.75))
    a, b, c_, d_ = (x - 8, y - 6), (x + w + 8, y - 6), (x + w + 8, y + h + 6), (x - 8, y + h + 6)
    batch_for_shader(sh, 'TRIS', {"pos": [a, b, c_, a, c_, d_]}).draw(sh)
    blf.color(font, 1.0, 0.75, 0.3, 1.0)
    blf.position(font, x, y, 0)
    blf.draw(font, txt)


def _draw_px():
    """Continuity labels (Free / G0 / G1 / G2) on the edges of selected Square,
    Loft, Loft Rails and Blend Curve features (clickable: see contlabels)."""
    import blf
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from . import contlabels
    ctx = bpy.context
    region, rv3d = ctx.region, ctx.region_data
    if rv3d is None:
        return
    from . import hints
    try:
        hints.draw(ctx, region, _box)
    except Exception as exc:
        print("NURBS key hints:", exc)
    _draw_paused(ctx, region)
    from . import curvetools
    try:
        curvetools.draw_deviation_labels(ctx, region, rv3d)
    except Exception as exc:
        print("NURBS rebuild deviation label:", exc)
    _draw_face_points(region, rv3d)
    _draw_snap_label(region, rv3d)
    try:
        _draw_preview_px(region, rv3d)
    except Exception as exc:
        print("NURBS value preview:", exc)
    from . import measureinfo, measurepin
    try:
        measurepin.draw_px(ctx, region, rv3d, _box)         # pinned measurements
    except Exception as exc:
        print("NURBS pinned measurements:", exc)
    try:
        measureinfo.draw_px(ctx, region, rv3d, _box)        # after the key hints: it keeps clear of them
    except Exception as exc:
        print("NURBS selection readout:", exc)
    from . import sketchui
    try:
        sketchui.draw_px(ctx, region, rv3d, _box)           # a constrained sketch's relation glyphs
    except Exception as exc:
        print("NURBS sketch glyphs:", exc)
    from . import contcheck
    try:
        contcheck.draw_px(ctx, region, rv3d, _box)
    except Exception as exc:
        print("NURBS continuity labels:", exc)
    from . import loftslide
    try:
        loftslide.draw_dots(ctx, region, rv3d, _disc)         # a Loft's slide handles (From / To)
    except Exception as exc:
        print("NURBS loft slide handles:", exc)
    font = 0
    blf.size(font, 11)
    cols = {"FREE": (0.62, 0.62, 0.62, 1), "G0": (0.9, 0.9, 0.9, 1), "G1": (0.35, 0.8, 1.0, 1),
            "G2": (0.4, 1.0, 0.5, 1), "G3": (1.0, 0.82, 0.3, 1)}
    for obj in contlabels.visible_label_objects(ctx):
        for i, L in enumerate(contlabels.labels(obj)):
            q = location_3d_to_region_2d(region, rv3d, L["pos"])
            if q is None:
                continue
            txt = "Guide" if L.get("guide") else contlabels.SHORT[L["value"]]
            w, h = blf.dimensions(font, txt)
            r = max(w, h) * 0.5 + 5
            hot = contlabels.hover["key"] == (obj.name, i)
            bad = L.get("check") is not None and not L["check"]["ok"]
            eased = bad and L["check"].get("eased")
            if hot:
                _disc(q, r + (5.0 if bad else 2.5), (1.0, 0.85, 0.2, 1.0))      # hover ring: click to change
            if L.get("pending"):
                _disc(q, r + 2.5, (0.55, 0.6, 0.75, 1.0))     # grey-blue: paused, not built / checked yet
            elif eased:
                _disc(q, r + 2.5, (1.0, 0.55, 0.1, 1.0))      # orange: holds, eased at an impossible corner
            elif bad:
                _disc(q, r + 2.5, (1.0, 0.15, 0.15, 1.0))     # red ring: the edge does NOT hold this
            _disc(q, r, (0.05, 0.05, 0.05, 0.9) if len(L["values"]) > 1 else (0.05, 0.05, 0.05, 0.55))
            blf.color(font, *cols.get(L["value"], cols["G0"]))
            blf.position(font, q.x - w / 2, q.y - h / 2 + 1, 0)
            blf.draw(font, txt)
            if abs(L.get("tension", 1.0) - 1.0) > 1e-6:     # Patch: this edge's tension, beside the disc
                t_ = f"T {L['tension']:.2g}"
                blf.color(font, 0.85, 0.85, 0.85, 1.0)
                blf.position(font, q.x + r + 4, q.y - h / 2 + 1, 0)
                blf.draw(font, t_)
        # Patch: its base's four corners (white diamonds) and the other
        # junctions between its inputs (hollow dots); click a dot to move the
        # nearest corner there
        from .patch import corner_points
        for i, c in enumerate(corner_points(obj) if contlabels._is_patch(obj) else []):
            q = location_3d_to_region_2d(region, rv3d, c["pos"])
            if q is None:
                continue
            hot = contlabels.hover["key"] == ("corner", obj.name, i)
            if c["corner"]:
                _diamond(q, 8.5 if hot else 7.0, (0.05, 0.05, 0.05, 0.9))
                _diamond(q, 6.0 if hot else 4.8, (1.0, 0.85, 0.2, 1.0) if hot else (1.0, 1.0, 1.0, 1.0))
            else:
                _disc(q, 6.5 if hot else 5.0, (0.05, 0.05, 0.05, 0.85))
                _disc(q, 4.5 if hot else 3.2, (1.0, 0.85, 0.2, 1.0) if hot else (0.75, 0.75, 0.75, 1.0))
                _disc(q, 2.0 if hot else 1.6, (0.05, 0.05, 0.05, 0.85))
        # XNURBS-style: a square on every corner where an edge's continuity is
        # eased (no surface can follow both neighbours there), with the angle
        for m in contlabels.corner_marks(obj):
            q = location_3d_to_region_2d(region, rv3d, m["pos"])
            if q is None:
                continue
            _square(q, 6.0, (0.05, 0.05, 0.05, 0.9))
            _square(q, 4.5, (1.0, 0.55, 0.1, 1.0))
            if m.get("deg"):
                t_ = f"{m['deg']:.1f}°"
                blf.color(font, 1.0, 0.62, 0.25, 1.0)
                blf.position(font, q.x + 9, q.y - 4, 0)
                blf.draw(font, t_)


def _draw_face_points(region, rv3d):
    """Sketch tools: the corners and edge middles of the flat face the sketch
    is (or would be) drawn on, as small squares (not over the snapped point)."""
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    so = sketch_overlay
    pts = so.get("face_pts") or []
    if not pts:
        return
    snap = so.get("snap")
    s = location_3d_to_region_2d(region, rv3d, snap) if snap is not None else None
    for p in pts:
        q = location_3d_to_region_2d(region, rv3d, p)
        if q is None or (s is not None and (q - s).length < 4.0):
            continue
        _square(q, 3.5, (0.05, 0.05, 0.05, 0.85))
        _square(q, 2.5, COL_FACE_PLANE[:3] + (1.0,))


def _draw_snap_label(region, rv3d):
    """Sketch tools: what the cursor snapped to (End, Mid, Center, CV, Edge...),
    beside the green snap dot."""
    import blf
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    so = sketch_overlay
    if so.get("snap") is None or not so.get("snap_label"):
        return
    q = location_3d_to_region_2d(region, rv3d, so["snap"])
    if q is None:
        return
    font = 0
    blf.size(font, 11)
    txt = so["snap_label"]
    w, h = blf.dimensions(font, txt)
    x, y = q.x + 11, q.y + 7
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    sh.uniform_float("color", (0.05, 0.05, 0.05, 0.75))
    a, b, c_, d_ = (x - 4, y - 3), (x + w + 4, y - 3), (x + w + 4, y + h + 3), (x - 4, y + h + 3)
    batch_for_shader(sh, 'TRIS', {"pos": [a, b, c_, a, c_, d_]}).draw(sh)
    blf.color(font, *COL_SNAP)
    blf.position(font, x, y, 0)
    blf.draw(font, txt)


def _box(x, y, w, h, color):
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    sh.uniform_float("color", color)
    a, b, c_, d_ = (x, y), (x + w, y), (x + w, y + h), (x, y + h)
    batch_for_shader(sh, 'TRIS', {"pos": [a, b, c_, a, c_, d_]}).draw(sh)


def _square(c, h, color):
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    sh.uniform_float("color", color)
    a, b, c_, d_ = (c.x - h, c.y - h), (c.x + h, c.y - h), (c.x + h, c.y + h), (c.x - h, c.y + h)
    batch_for_shader(sh, 'TRIS', {"pos": [a, b, c_, a, c_, d_]}).draw(sh)


def _diamond(c, h, color):
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    sh.uniform_float("color", color)
    a, b, c_, d_ = (c.x, c.y - h), (c.x + h, c.y), (c.x, c.y + h), (c.x - h, c.y)
    batch_for_shader(sh, 'TRIS', {"pos": [a, b, c_, a, c_, d_]}).draw(sh)


def _disc(c, r, color):
    import math
    pts = [(c.x + r * math.cos(a), c.y + r * math.sin(a)) for a in [i * 2 * math.pi / 24 for i in range(24)]]
    tris = []
    for i in range(24):
        tris += [(c.x, c.y), pts[i], pts[(i + 1) % 24]]
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    sh.uniform_float("color", color)
    batch_for_shader(sh, 'TRIS', {"pos": tris}).draw(sh)


# --------------------------------------------------------------------------
# Fine floor grid. In any view other than Top / Front / Side (perspective, or
# orthographic turned) Blender's floor grid stops at 1 m (1 ft): it skips the
# finer levels its Top / Front / Side grids draw (ED_view3d_grid_steps).
# This draws those levels on the floor, faded in by the rule Ctrl snaps by
# (drawtools.own_level_alphas, drawn_grid_step), so the grid points a sketch
# snaps to are lines you see. Display > Fine Grid (a header icon too) shows or
# hides it; so does Blender's Floor overlay.
# --------------------------------------------------------------------------
_grid_shader = None     # compiled on first use; False when it can't be

_GRID_VERT = """
void main()
{
  wpos = pos;
  gl_Position = ViewProjectionMatrix * vec4(pos, 1.0);
}
"""

# params: (base -- the finest level Blender draws itself, fade px, extra line
# half width, emphasis shade); eye: (the eye point, or the view direction when
# orthographic; perspective?); rim: (centre x, y, radius -- 0: none) of the
# fade towards the edge (perspective: a circle round the eye, so the grid ends
# as far straight ahead as off to the sides -- the square it is drawn on would
# reach 1.4x further along its diagonals). Levels and blending as Blender's
# grid shader; only the levels below Blender's own (base) are drawn.
_GRID_FRAG = """
float grid_line(vec2 co, vec2 fw, float s)
{
  vec2 h = vec2(s * 0.5);
  vec2 d = abs(mod(co + h, vec2(s)) - h) / max(fw, vec2(1e-12));
  return 1.0 - smoothstep(-0.0924, 1.0924, min(d.x, d.y) - params.z);
}

void main()
{
  vec2 co = wpos.xy;
  vec2 dx = dFdx(co);
  vec2 dy = dFdy(co);
  float det = abs(dx.x * dy.y - dy.x * dx.y);
  if (det < 1e-30) {
    discard;
  }
  /* pixels per unit in the plane's most squeezed direction (whatever way it
     points: 1 / the larger singular value of the pixel-to-plane map), so a
     level fades at the same density looking along an axis or across it */
  float aa = dot(dx, dx) + dot(dy, dy);
  float smax = sqrt(max(0.5 * (aa + sqrt(max(aa * aa - 4.0 * det * det, 0.0))), 1e-30));
  float ppu = 1.0 / smax;
  float fpx = params.y;
  float s0, s1, s2, s3;
  if (steps.x * ppu >= fpx) {
    s0 = 0.0; s1 = steps.x; s2 = steps.y; s3 = steps.z;
  }
  else if (steps.y * ppu >= fpx) {
    s0 = steps.x; s1 = steps.y; s2 = steps.z; s3 = steps.w;
  }
  else if (steps.z * ppu >= fpx) {
    s0 = steps.y; s1 = steps.z; s2 = steps.w; s3 = steps.w;
  }
  else {
    s0 = steps.z; s1 = steps.w; s2 = steps.w; s3 = steps.w;
  }
  if (s1 >= params.x * 0.999) {
    discard;
  }
  float t = clamp((fpx - s0 * ppu) / max((s1 - s0) * ppu, 1e-12), 0.0, 1.0);
  float blend = 1.0 - t;
  blend = blend * blend * blend;
  vec2 fw = abs(dx) + abs(dy);
  vec4 emph = vec4(clamp(gridColor.rgb + vec3(params.w), 0.0, 1.0), gridColor.a);
  vec4 c = gridColor;
  c.a *= grid_line(co, fw, s1) * blend;
  /* only the levels Blender's floor doesn't draw: drawn twice they'd show
     brighter, and step back where this grid hands over to Blender's */
  if (s2 < params.x * 0.999) {
    c = mix(c, mix(gridColor, emph, blend), grid_line(co, fw, s2));
  }
  if (s3 < params.x * 0.999) {
    c = mix(c, emph, grid_line(co, fw, s3));
  }
  /* seen almost edge-on: a short fade right at the end (the levels already
     thin out with the density, measured in the most squeezed direction) */
  vec3 vv = (eye.w > 0.5) ? normalize(eye.xyz - wpos) : eye.xyz;
  c.a *= smoothstep(0.0, 0.03, abs(vv.z));
  if (rim.z > 0.0) {
    c.a *= 1.0 - smoothstep(0.6 * rim.z, rim.z, length(co - rim.xy));
  }
  fragColor = c;
}
"""


def _fine_grid_shader():
    global _grid_shader
    if _grid_shader is None:
        try:
            iface = gpu.types.GPUStageInterfaceInfo("nproto_fine_grid_iface")
            iface.smooth('VEC3', "wpos")
            info = gpu.types.GPUShaderCreateInfo()
            info.push_constant('MAT4', "ViewProjectionMatrix")
            info.push_constant('VEC4', "gridColor")
            info.push_constant('VEC4', "steps")
            info.push_constant('VEC4', "params")
            info.push_constant('VEC4', "eye")
            info.push_constant('VEC4', "rim")
            info.vertex_in(0, 'VEC3', "pos")
            info.vertex_out(iface)
            info.fragment_out(0, 'VEC4', "fragColor")
            info.vertex_source(_GRID_VERT)
            info.fragment_source(_GRID_FRAG)
            _grid_shader = gpu.shader.create_from_info(info)
        except Exception as exc:
            print("NURBS Proto fine grid:", exc)
            _grid_shader = False
    return _grid_shader or None


def fine_grid_square(rv3d, region, clip_end, levels, base, fade_px):
    """(x, y, half size): the square on the floor the fine grid is drawn on,
    or None where none of its levels can show. Perspective: around the eye,
    out to where even the coarsest fine level is too dense to see.
    Orthographic: what the view sees of the floor (none edge-on)."""
    finest_missing = max(st for st in levels if st < base)
    W = rv3d.window_matrix
    if rv3d.is_perspective:
        eye = rv3d.view_matrix.inverted().translation
        f = abs(W[1][1]) * region.height * 0.5          # pixels per unit at unit distance
        R = 1.5 * finest_missing * f / fade_px
        if abs(eye.z) >= R:
            return None
        return float(eye.x), float(eye.y), float(min(R, clip_end))
    ppu = max(abs(W[0][0]) * region.width, abs(W[1][1]) * region.height) * 0.5
    if finest_missing * ppu < fade_px:
        return None
    vdir = rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))
    if abs(vdir.z) < 1e-6:
        return None
    c = rv3d.view_location
    c = c - vdir * (c.z / vdir.z)                         # the floor at the middle of the view
    hw, hh = 1.0 / max(abs(W[0][0]), 1e-12), 1.0 / max(abs(W[1][1]), 1e-12)
    R = 1.2 * (hw * hw + (hh / abs(vdir.z)) ** 2) ** 0.5
    return float(c.x), float(c.y), float(min(R, clip_end))


def _draw_fine_grid(ctx):
    sp, rv3d, region = ctx.space_data, ctx.region_data, ctx.region
    ov = getattr(sp, "overlay", None)
    if ov is None or rv3d is None or region is None or not (ov.show_overlays and ov.show_floor) \
            or rv3d.is_orthographic_side_view:
        return
    from .drawtools import fine_grid_levels, GRID_FADE_PX
    us = ctx.scene.unit_settings
    lv = fine_grid_levels(us.system, us.scale_length or 1.0, ov.grid_scale or 1.0, ov.grid_subdivisions or 10)
    if lv is None:
        return
    levels, base = lv
    sq = fine_grid_square(rv3d, region, sp.clip_end, levels, base, GRID_FADE_PX)
    if sq is None:
        return
    sh = _fine_grid_shader()
    if sh is None:
        return
    x, y, R = sq
    quad = [(x - R, y - R, 0.0), (x + R, y - R, 0.0), (x + R, y + R, 0.0), (x - R, y + R, 0.0)]
    batch = batch_for_shader(sh, 'TRIS', {"pos": quad}, indices=((0, 1, 2), (0, 2, 3)))
    theme = ctx.preferences.themes[0].view_3d
    col = tuple(theme.grid)
    col = col if len(col) == 4 else col + (1.0,)
    try:
        bg = tuple(theme.space.gradients.high_gradient)
    except Exception:
        bg = (0.24, 0.24, 0.24)
    shade = (20.0 if sum(col[:3]) + 0.12 > sum(bg[:3]) else -10.0) / 255.0   # Blender's emphasis lines
    if rv3d.is_perspective:
        e, persp = rv3d.view_matrix.inverted().translation, 1.0
    else:
        e, persp = rv3d.view_rotation @ Vector((0.0, 0.0, 1.0)), 0.0
    pix = ctx.preferences.system.pixel_size
    mask = gpu.state.depth_mask_get()
    gpu.state.depth_mask_set(False)
    gpu.state.depth_test_set('LESS_EQUAL')
    gpu.state.blend_set('ALPHA')
    sh.bind()
    sh.uniform_float("ViewProjectionMatrix", rv3d.perspective_matrix)
    sh.uniform_float("gridColor", col)
    sh.uniform_float("steps", tuple(float(v) for v in levels))
    sh.uniform_float("params", (float(base), float(GRID_FADE_PX), max(0.0, pix - 1.0) * 0.5, shade))
    sh.uniform_float("eye", (float(e.x), float(e.y), float(e.z), persp))
    sh.uniform_float("rim", (float(x), float(y), float(R) if rv3d.is_perspective else 0.0, 0.0))
    batch.draw(sh)
    gpu.state.depth_mask_set(mask)


def _draw_fine_grid_safe(ctx):
    """The fine grid, switched off for the session on its first error (no
    message every redraw)."""
    global _grid_shader
    try:
        _draw_fine_grid(ctx)
    except Exception as exc:
        print("NURBS Proto fine grid off:", exc)
        _grid_shader = False


def register():
    global _handle, _handle_px
    if _handle is None:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_VIEW')
    if _handle_px is None:
        _handle_px = bpy.types.SpaceView3D.draw_handler_add(_draw_px, (), 'WINDOW', 'POST_PIXEL')


def unregister():
    global _handle, _handle_px
    if _handle_px is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle_px, 'WINDOW')
        _handle_px = None
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, 'WINDOW')
        _handle = None
