"""A Constrained Sketch on a curve object (docs/SKETCH_SOLVER.md).

The sketch is one curve object. Its local XY plane is the sketch plane and
its local origin the sketch's origin, so the solver (sketchsolve.py) only
ever sees local coordinates: moving or rotating the object re-solves nothing.

The record -- points, curves, relations, in double precision -- is JSON in
the ID property nproto_sketch of the curve data block: part of undo, saved
with the file, copied with the data. The splines are written from it (single
precision, as all of Blender's curve points are): a chain of lines as one
degree-1 spline, a chain with arcs as exact rational quadratic pieces, a
circle as the exact 8-point NURBS circle, which is what the drawing tools
make and what Extrude, Revolve and the rest read; a free-form curve as the
NURBS spline it is (its CVs are the sketch's points).

Lengths in the record are sketch units. A uniform object scale multiplies
what a dimension shows (unit()); a non-uniform scale is refused.

No module-level state: nothing to flush when a file is opened."""

import json
import math

import numpy as np

from .sketchsolve import ROUND, Sketch, SketchError

PROP = "nproto_sketch"
SCALE_TOL = 1e-6
W45 = math.sqrt(0.5)


def is_sketch(obj):
    return obj is not None and obj.type == 'CURVE' and PROP in obj.data


def load(obj):
    return Sketch.from_dict(json.loads(obj.data[PROP]))


def save(obj, sk):
    obj.data[PROP] = json.dumps(sk.to_dict())


def matrix(obj):
    from . import geom
    return np.array(geom.world_matrix(obj), float)


def unit(obj):
    """World length of one sketch unit: the object's uniform scale (to 6
    digits: Blender's matrices are single precision, so a turned object's
    scale reads as 1.00000002 and must not leak into the dimensions)."""
    s = np.linalg.norm(matrix(obj)[:3, :3], axis=0)
    if float(s.max() - s.min()) > SCALE_TOL * float(s.max()) or float(s.max()) <= 0.0:
        raise SketchError("The sketch is scaled unevenly: apply the scale first")
    return float(f"{float(s.mean()):.6g}")


def to_world(obj, uv):
    M = matrix(obj)
    return M[:3, :3] @ np.array([uv[0], uv[1], 0.0]) + M[:3, 3]


# --------------------------------------------------------------------------
# Splines from the sketch
# --------------------------------------------------------------------------

def layout(sk):
    """Which spline shows which curves: chains of lines and arcs that follow
    one another through joined ends ([curve, reversed] in order), circles on
    their own."""
    root = sk.joints()
    ends = lambda cid: (root[sk.end(cid, 0)], root[sk.end(cid, 1)])
    todo, used, out = sorted(c for c in sk.curves if not sk.curves[c].get("cons")), set(), []   # (references are not drawn)
    for cid in todo:
        if cid in used:
            continue
        used.add(cid)
        if sk.curves[cid]["t"] == "circle":
            out.append({"kind": "circle", "curves": [[cid, 0]], "cyclic": True})
            continue
        if sk.curves[cid]["t"] == "spline":
            out.append({"kind": "spline", "curves": [[cid, 0]], "cyclic": bool(sk.curves[cid]["cyclic"])})
            continue
        chain = [[cid, 0]]
        head, tail = ends(cid)
        while tail != head:
            nxt = next((k for k in todo if k not in used and sk.curves[k]["t"] in ("line", "arc") and tail in ends(k)), None)
            if nxt is None:
                break
            rev = int(ends(nxt)[0] != tail)
            chain.append([nxt, rev])
            used.add(nxt)
            tail = ends(nxt)[1 - rev]
        lines = all(sk.curves[k]["t"] == "line" for k, _ in chain)
        out.append({"kind": "poly" if lines else "segs", "curves": chain,
                    "cyclic": bool(tail == head and len(chain) > (2 if lines else 1))})
    return out


def _arc_cvs(C, r, a0, sweep):
    """(points, weights) of the exact arc from angle a0 through sweep (signed)
    as rational quadratic Bezier pieces of at most 90 degrees."""
    k = max(1, int(math.ceil(abs(sweep) / (math.pi / 2) - 1e-9)))
    d = sweep / k
    at = lambda a, rr: (C[0] + rr * math.cos(a), C[1] + rr * math.sin(a))
    pts, w = [at(a0, r)], [1.0]
    for j in range(k):
        pts += [at(a0 + (j + 0.5) * d, r / math.cos(d / 2)), at(a0 + (j + 1) * d, r)]
        w += [math.cos(d / 2), 1.0]
    return pts, w


def specs(sk):
    """One spline spec per entry of the sketch's layout: {"points" (u, v),
    "weights", "order", "cyclic", "endpoint", "bezier", "ids": per point the
    sketch point it shows, or None (an arc's inner points, a circle's)}."""
    out = []
    for sp in sk.splines:
        if sp["kind"] == "circle":
            c = sk.curves[sp["curves"][0][0]]
            (x, y), r = sk.pos(c["c"]), c["r"]
            pts = [(x, y - r), (x - r, y - r), (x - r, y), (x - r, y + r), (x, y + r), (x + r, y + r), (x + r, y),
                   (x + r, y - r)]
            out.append({"points": pts, "weights": [1, W45] * 4, "order": 3, "cyclic": True, "endpoint": True,
                        "bezier": True, "ids": [None] * 8})
            continue
        if sp["kind"] == "spline":
            c = sk.curves[sp["curves"][0][0]]
            out.append({"points": [tuple(sk.pos(p)) for p in c["p"]], "weights": list(c.get("w") or [1.0] * len(c["p"])),
                        "order": int(c["order"]), "cyclic": bool(c["cyclic"]), "endpoint": bool(c["endpoint"]),
                        "bezier": bool(c["bezier"]), "ids": list(c["p"])})
            continue
        pts, w, ids = [], [], []
        for k, (cid, rev) in enumerate(sp["curves"]):
            c = sk.curves[cid]
            if c["t"] == "line":
                ia, ib = c["p"][::-1] if rev else c["p"]
                a, b = tuple(sk.pos(ia)), tuple(sk.pos(ib))
                P, W = ([a, b], [1.0, 1.0]) if sp["kind"] == "poly" else \
                    ([a, (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])), b], [1.0, 1.0, 1.0])
            else:
                ia, ib = (c["e"], c["s"]) if rev else (c["s"], c["e"])
                C, S, E = sk.pos(c["c"]), sk.pos(c["s"]), sk.pos(c["e"])
                a0, sw = math.atan2(S[1] - C[1], S[0] - C[0]), sk.sweep(cid)
                P, W = _arc_cvs(C, c["r"], a0 + sw, -sw) if rev else _arc_cvs(C, c["r"], a0, sw)
                P[0], P[-1] = (tuple(E), tuple(S)) if rev else (tuple(S), tuple(E))     # the joined ends exactly
            I = [ia] + [None] * (len(P) - 2) + [ib]
            pts += P[1:] if k else P
            w += W[1:] if k else W
            ids += I[1:] if k else I
        if sp["cyclic"]:
            pts, w, ids = pts[:-1], w[:-1], ids[:-1]
        poly = sp["kind"] == "poly"
        out.append({"points": pts, "weights": w, "order": 2 if poly else 3, "cyclic": bool(sp["cyclic"]),
                    "endpoint": not (poly and sp["cyclic"]), "bezier": not poly, "ids": ids})
    return out


def _same_shape(cu, want):
    return len(cu.splines) == len(want) and all(
        s.type == 'NURBS' and len(s.points) == len(w["points"]) and s.order_u == w["order"]
        and bool(s.use_cyclic_u) == w["cyclic"] for s, w in zip(cu.splines, want))


def in_step(obj, sk):
    """Do the object's splines still have the shape the sketch wrote (none
    added, removed or re-ordered by hand)?"""
    return sk.splines is not None and _same_shape(obj.data, specs(sk))


def moved_points(obj, sk):
    """{point id: (u, v)} of the sketch points whose spline points were moved
    by hand (Edit Mode); None when the splines are no longer the sketch's."""
    if sk.splines is None:
        return None
    want = specs(sk)
    if not _same_shape(obj.data, want):
        return None
    out = {}
    for s, w in zip(obj.data.splines, want):
        co = np.empty(len(s.points) * 4, np.float32)
        s.points.foreach_get("co", co)
        co = co.reshape(-1, 4)[:, :2]
        exp = np.array(w["points"], np.float32).astype(float)
        tol = 1e-6 * max(1.0, float(np.abs(exp).max()))
        for k in np.nonzero(np.abs(co.astype(float) - exp).max(axis=1) > tol)[0]:
            if w["ids"][k] is not None:
                # the shortest numbers that give these single-precision values (2.7, not 2.70000005)
                out[w["ids"][k]] = (float(str(co[k, 0])), float(str(co[k, 1])))
    return out


def sync(obj):
    """Before a sketch action: "ok"; "moved" when spline points were moved by
    hand -- the sketch follows them as a drag, so its relations still hold --;
    "edited" when splines were added or removed (the record no longer fits:
    Constrain reads the curves again)."""
    sk = load(obj)
    moved = moved_points(obj, sk)
    if moved is None:
        return "edited"
    if not moved:
        return "ok"
    _finish(obj, sk, sk.drag(moved, diagnose=False))
    return "moved"


def follow(obj):
    """Points being moved in Edit Mode: the sketch follows them as a drag
    and the other points are written where its relations put them. A point
    the sketch derives (an arc's middle CV) goes back to its place. Returns
    "ok", "moved", "reset" or "edited" (splines added or removed: left alone)."""
    sk = load(obj)
    moved = moved_points(obj, sk)
    if moved is None:
        return "edited"
    if moved:
        _finish(obj, sk, sk.drag(moved, diagnose=False))
        return "moved"
    for s, w in zip(obj.data.splines, specs(sk)):
        co = np.empty(len(s.points) * 4, np.float32)
        s.points.foreach_get("co", co)
        exp = np.array([(u, v, 0.0, wt) for (u, v), wt in zip(w["points"], w["weights"])], np.float32)
        if float(np.abs(co.reshape(-1, 4) - exp).max()) > 1e-6 * max(1.0, float(np.abs(exp).max())):
            write_splines(obj, sk)
            return "reset"
    return "ok"


def write_splines(obj, sk):
    """The object's splines from the sketch (points in place while the shape
    of every spline is unchanged, else all rebuilt in the layout's order)."""
    if sk.splines is None:
        sk.splines = layout(sk)
    want = specs(sk)
    cu = obj.data
    if not _same_shape(cu, want):
        cu.splines.clear()
        for w in want:
            s = cu.splines.new('NURBS')
            s.points.add(len(w["points"]) - 1)
            s.order_u = w["order"]
            s.use_cyclic_u = w["cyclic"]
            s.use_endpoint_u = w["endpoint"]
            s.use_bezier_u = w["bezier"]
            s.resolution_u = 24
    for s, w in zip(cu.splines, want):
        s.points.foreach_set("co", [x for (u, v), wt in zip(w["points"], w["weights"]) for x in (u, v, 0.0, wt)])
    cu.update_tag()


def new_object(context, name, sk, world=None):
    """A new sketch object showing `sk`; `world`: its 4x4 matrix (the work
    plane's frame: X, Y the sketch's axes, Z its normal)."""
    import bpy
    from mathutils import Matrix
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    obj = bpy.data.objects.new(name, cu)
    (context.collection or context.scene.collection).objects.link(obj)
    if world is not None:
        obj.matrix_world = Matrix(np.asarray(world, float).tolist())
    sk.splines = layout(sk)
    write_splines(obj, sk)
    save(obj, sk)
    return obj


# --------------------------------------------------------------------------
# Solving an object
# --------------------------------------------------------------------------

def _finish(obj, sk, res):
    save(obj, sk)
    write_splines(obj, sk)
    return res


def solve(obj):
    """Solve the object's sketch and write it back. Returns the solver's report."""
    unit(obj)
    sk = fresh(obj)
    return _finish(obj, sk, sk.solve())


# --------------------------------------------------------------------------
# References: other objects' geometry in the sketch
# --------------------------------------------------------------------------
#
# A reference is a point, a straight edge or line, a circle or a free curve
# of another object, dropped onto the sketch's plane and held there:
# relations and dimensions can use it like the sketch's own geometry, the
# solver never moves it, and it is not part of the sketch's curves. Its place
# is read from the other object whenever the sketch is solved (fresh()), and
# the sketch is solved again when that object changes (sketchui's handler).
#
# Two kinds are not projections but where the other geometry meets the
# sketch's plane in space -- the relations between curves on different
# planes:
#   pierce  the point where another object's curve goes through the plane
#           (a profile's end Coincident with it sits on that rail in 3D)
#   trace   the line in which another plane (a flat face, another sketch, a
#           flat curve) cuts this one. Two curves on two planes that meet on
#           it are G1 in 3D exactly when each is Tangent to it there, and G2
#           when each has Curvature with it (no bend): the only direction
#           the two planes share is the trace's.

REF_KINDS = ("point", "line", "circle", "curve", "pierce", "trace")


def _own_plane(other):
    """Is the object's geometry given by its own XY plane alone (another
    constrained sketch, or a curve drawn flat in its own frame)? Its trace
    then follows its transform only."""
    if other is None or other.type != 'CURVE':
        return False
    if is_sketch(other):
        return True
    z = [abs(p.co[2]) for sp in other.data.splines for p in sp.points] + \
        [abs(v[2]) for sp in other.data.splines for bp in sp.bezier_points for v in (bp.co, bp.handle_left, bp.handle_right)]
    size = max([max(abs(c) for c in p.co[:3]) for sp in other.data.splines for p in sp.points] + [1e-300])
    return bool(z) and max(z) <= 1e-6 * max(size, 1.0)


def _curve_now(obj, ref):
    """A free curve dropped onto the sketch's plane: {"cv", "w", "order"} --
    its Bezier pieces' CVs (the drop of a NURBS curve is the NURBS curve of
    its dropped CVs: exact), or None when gone or seen end on."""
    from . import curvejoin, measurepin
    kc = measurepin.resolve_curve(ref)
    if kc is None:
        return None
    spans = curvejoin.kernel_curve_spans(kc)
    if not spans:
        return None
    H = np.vstack([spans[0]] + [s[1:] for s in spans[1:]])
    w = H[:, 3]
    Mi = np.linalg.inv(matrix(obj))
    P = (H[:, :3] / w[:, None]) @ Mi[:3, :3].T + Mi[:3, 3]
    uv = P[:, :2]
    if float(np.ptp(uv, axis=0).max()) <= 1e-9 * max(1.0, float(np.abs(P).max())):
        return None
    return {"cv": [(float(a), float(b)) for a, b in uv], "order": len(spans[0]),
            "w": None if bool(np.allclose(w, 1.0, rtol=0.0, atol=1e-12)) else [float(x) for x in w]}


def _pierce_now(obj, ref):
    """[(u, v)] where the curve of ref goes through the sketch's plane (of
    several places: the one nearest the point it was picked at), or None."""
    from . import linesolve, measurepin, store
    kc = measurepin.resolve_curve(ref)
    if kc is None:
        return None
    c = linesolve.kernel_curve(kc, store._k()[0])
    M = matrix(obj)
    O, N = M[:3, 3], M[:3, 2] / np.linalg.norm(M[:3, 2])
    h = (c.W - O) @ N
    tol = 1e-12 * max(1.0, c.size)
    hits = []
    for i in range(len(h)):
        # (an end that stops on the plane -- another sketch's curve ending on this one's trace -- is there
        # to single precision only: Blender holds curve points as floats)
        if abs(h[i]) <= (2e-6 * max(1.0, c.size) if i in (0, len(h) - 1) else tol):
            hits.append(c.W[i] - h[i] * N)
        elif i + 1 < len(h) and abs(h[i + 1]) > tol and h[i] * h[i + 1] < 0.0:
            a, b, ha = float(c.ts[i]), float(c.ts[i + 1]), float(h[i])
            P = c.W[i]
            for _ in range(80):                         # bisection: the crossing is bracketed
                m = 0.5 * (a + b)
                P = c.at(m)[1]
                hm = float((P - O) @ N)
                if abs(hm) <= tol or b - a <= 1e-15 * max(1.0, abs(m)):
                    break
                if hm * ha < 0.0:
                    b = m
                else:
                    a, ha = m, hm
            hits.append(P)
    if not hits:
        return None
    other = _bpy_obj(ref)
    at = measurepin._to_world(other, ref["at"]) if other is not None and ref.get("at") is not None else None
    P = hits[0] if at is None else min(hits, key=lambda q: float(np.linalg.norm(q - at)))
    Mi = np.linalg.inv(M)
    return [tuple(float(x) for x in (Mi[:3, :3] @ P + Mi[:3, 3])[:2])]


def _bpy_obj(ref):
    import bpy
    return bpy.data.objects.get(ref.get("obj") or "")


def _trace_plane(ref):
    """(point, unit normal, world points it reaches over | None) of the
    plane a trace reference means: a flat face, an object's own XY plane
    ({"t": "obj"}), or the plane a flat curve lies in. None when gone or
    not flat."""
    from . import linesolve, measurepin, store
    other = _bpy_obj(ref)
    if other is None:
        return None
    if ref.get("t") == "obj":
        M = matrix(other)
        return M[:3, 3], M[:3, 2] / np.linalg.norm(M[:3, 2]), None
    if ref.get("t") == "F":
        r = measurepin.resolve(ref)
        if r is None or r[0].get("type") != "plane":
            return None
        el = r[0]
        S = np.asarray(el["S"], float)
        try:                                            # as far as its outline reaches (its samples stop short of it)
            S = np.array([e.point_at(a + (b - a) * t) for e in el["face"].edges()
                          for a, b in [e.parameter_range()] for t in np.linspace(0.0, 1.0, 9)], float)
        except Exception:
            pass
        return np.asarray(el["O"], float), np.asarray(el["n"], float), S
    kc = measurepin.resolve_curve(ref)
    if kc is None:
        return None
    c = linesolve.kernel_curve(kc, store._k()[0])
    if c.normal is None:
        return None
    return c.center, c.normal / np.linalg.norm(c.normal), c.W


def _trace_now(obj, ref, span=None):
    """[(u, v), (u, v)] of the line in which the plane of ref cuts the
    sketch's plane, as far as that plane's thing reaches (span: the stretch
    along it kept for an object's own plane, which has no outline), or None:
    gone, not flat, or parallel to the sketch."""
    pl = _trace_plane(ref)
    if pl is None:
        return None
    Op, Np, S = pl
    M = matrix(obj)
    O, N = M[:3, 3], M[:3, 2] / np.linalg.norm(M[:3, 2])
    D = np.cross(N, Np)
    n = float(np.linalg.norm(D))
    if n < 1e-6:                                        # (object matrices are single precision)
        return None
    D /= n
    X0 = np.linalg.solve(np.array([N, Np, D]), np.array([float(N @ O), float(Np @ Op), float(D @ Op)]))
    if S is not None and len(S):
        s = (S - X0) @ D
        a, b = float(s.min()), float(s.max())
        if b - a <= 1e-9 * max(1.0, float(np.abs(S).max())):
            a, b = a - 1.0, b + 1.0
    else:
        a, b = span if span else (-1.0, 1.0)
    Mi = np.linalg.inv(M)
    drop = lambda P: tuple(float(x) for x in (Mi[:3, :3] @ P + Mi[:3, 3])[:2])
    return [drop(X0 + a * D), drop(X0 + b * D)]


def _own_span(obj, other):
    """The stretch of the trace of `other`'s own plane its curves reach over
    now (kept with the reference: later only its transform moves the trace)."""
    M2 = matrix(other)
    W = [np.array([tuple(p.co)[:3] for p in sp.points], float) @ M2[:3, :3].T + M2[:3, 3]
         for sp in other.data.splines if len(sp.points)]
    M = matrix(obj)
    N, Np = M[:3, 2] / np.linalg.norm(M[:3, 2]), M2[:3, 2] / np.linalg.norm(M2[:3, 2])
    D = np.cross(N, Np)
    if not W or float(np.linalg.norm(D)) < 1e-6:
        return [-1.0, 1.0]
    D /= np.linalg.norm(D)
    X0 = np.linalg.solve(np.array([N, Np, D]), np.array([float(N @ M[:3, 3]), float(Np @ M2[:3, 3]), float(D @ M2[:3, 3])]))
    s = (np.vstack(W) - X0) @ D
    a, b = float(s.min()), float(s.max())
    return [a, b] if b - a > 1e-9 * max(1.0, abs(a), abs(b)) else [a - 1.0, b + 1.0]


def _ref_now(obj, ref, kind, span=None):
    """Where a reference is now in the sketch's coordinates: [(u, v)] for a
    point or a pierce point, two for a line or a trace, [(u, v), radius]
    for a circle, {"cv", "w", "order"} for a free curve; None when its thing
    is gone or can't be shown in this sketch (a line seen end on, a curve
    that does not reach the plane, a plane parallel to it)."""
    from . import measurepin
    if kind in ("curve", "pierce", "trace"):
        try:
            return _curve_now(obj, ref) if kind == "curve" else _pierce_now(obj, ref) if kind == "pierce" \
                else _trace_now(obj, ref, span)
        except Exception as exc:
            print(f"NURBS sketch reference ({kind}): {exc}")
            return None
    try:
        r = measurepin.resolve(ref)
    except Exception:
        r = None
    if r is None:
        return None
    el, at = r
    Mi = np.linalg.inv(matrix(obj))
    drop = lambda P: tuple(float(x) for x in (Mi[:3, :3] @ np.asarray(P, float) + Mi[:3, 3])[:2])
    if kind == "point":
        return [drop(el["P"] if el.get("type") == "point" or at is None else at)]
    if kind == "line":
        if el.get("type") != "line":
            return None
        a, b = drop(el["A"]), drop(el["B"])
        size = max(abs(x) for x in a + b) or 1.0
        return None if math.hypot(a[0] - b[0], a[1] - b[1]) <= 1e-9 * size else [a, b]
    if kind == "circle":
        if not _flat_circle(obj, el):
            return None
        return [drop(el["C"]), float(el["r"]) / unit(obj)]
    return None


def _flat_circle(obj, el):
    """Is the element a circle parallel to the sketch (it stays a circle when dropped onto it)?"""
    N = matrix(obj)[:3, 2]
    return el.get("type") == "circle" and abs(float(np.asarray(el["n"], float) @ (N / np.linalg.norm(N)))) >= 1.0 - 1e-9


def curve_kind(obj, el):
    """What a curve or edge element is as a reference of the sketch obj:
    "line", "circle" (parallel to the sketch) or "curve" (any other: a
    tilted circle is an ellipse here)."""
    return "line" if el.get("type") == "line" else "circle" if _flat_circle(obj, el) else "curve"


def _same_ref(a, b):
    if a.get("t") == b.get("t") == "point":
        return a.get("obj") == b.get("obj") and bool(np.allclose(a["co"], b["co"], rtol=0.0, atol=1e-9 * max(
            1.0, float(np.abs(np.asarray(a["co"], float)).max()))))
    return a == b


def ref_objects(obj):
    """The names of the objects the sketch obj has references on."""
    if not is_sketch(obj):
        return set()
    try:
        return {r["ref"].get("obj") for r in load(obj).refs if r["ref"].get("obj") and not _transform_only(r)}
    except Exception:
        return set()


def _transform_only(e):
    """A trace of an object's own plane: where that object is, not what it holds (it closes no circle)."""
    return e["t"] == "trace" and e["ref"].get("t") == "obj"


def _feeds(a, b, seen=None):
    """Does object a depend on object b (through its history, or through a
    sketch's references)?"""
    import bpy
    from . import features
    seen = set() if seen is None else seen
    if a is None or a.name in seen:
        return False
    seen.add(a.name)
    try:
        ins = {getattr(o, "name", o) for o in features.history_inputs(a)}
    except Exception:
        ins = set()
    for name in ins | ref_objects(a):
        o = bpy.data.objects.get(name)
        if o is None:
            continue
        if o is b or _feeds(o, b, seen):
            return True
    return False


def _now_points(now):
    return now["cv"] if isinstance(now, dict) else [q for q in now if isinstance(q, tuple)]


def _same_place(sk, e, kind, now, tol):
    """Is the reference e (of this kind) where `now` would put a new one?"""
    if e["t"] != kind or e.get("stale"):
        return False
    A = [sk.points[p] for p in e["p"] if p in sk.points]
    B = _now_points(now)
    if len(A) != len(B):
        return False
    same = lambda X, Y: all(abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol for a, b in zip(X, Y))
    if not (same(A, B) or (kind in ("line", "trace", "curve") and same(A, B[::-1]))):
        return False
    return kind != "circle" or abs(sk.curves[e["c"]]["r"] - now[1]) <= tol


def add_reference(obj, ref, kind, group=None, lone=True):
    """A reference in the sketch obj on what the measurepin ref means (kind:
    one of REF_KINDS; a "line" seen end on becomes its "pierce" point when
    `lone`). Returns the reference's id; raises SketchError when it can't be
    one. group: an id the references made together share (a face's edges)."""
    import bpy
    if kind not in REF_KINDS:
        raise SketchError(f"no reference of kind {kind!r}")
    unit(obj)
    name = ref.get("obj") or ""
    if name == obj.name:
        raise SketchError("it is in this sketch already")
    other = bpy.data.objects.get(name) if name else None
    own = kind == "trace" and ref.get("t") == "obj"
    if other is not None and not own and _feeds(other, obj):
        raise SketchError(f"{name} is built from this sketch: a reference on it would go in a circle")
    span = _own_span(obj, other) if own and other is not None else None
    now = _ref_now(obj, ref, kind, span)
    if now is None and kind == "line" and lone and _ref_now(obj, ref, "pierce") is not None:
        kind, now = "pierce", _ref_now(obj, ref, "pierce")      # seen end on: the point where it goes through
    if now is None:
        raise SketchError({"line": "a straight edge or line that is not seen end on from the sketch",
                           "circle": "a circle parallel to the sketch",
                           "curve": "a curve that is not seen end on from the sketch",
                           "pierce": "a curve or edge that goes through the sketch's plane",
                           "trace": "a flat face, a sketch or a flat curve whose plane is not parallel to the sketch"}
                          .get(kind, "nothing to refer to"))
    sk = fresh(obj)
    tol = 1e-9 * max(1.0, float(sk.size()))
    for r in sk.refs:                                   # the same thing again: the reference there is
        if (r["t"] == kind and _same_ref(r["ref"], ref)) or (group is not None and _same_place(sk, r, kind, now, tol)):
            return r["id"]
    e = {"id": sk._new(), "t": kind, "ref": dict(ref), "p": [], "c": None}
    if group is not None:
        e["g"] = group
    if span is not None:
        e["span"] = [float(x) for x in span]
    if kind in ("point", "pierce"):
        e["p"] = [sk.point(*now[0])]
    elif kind in ("line", "trace"):
        e["c"] = sk.line(now[0], now[1])
        e["p"] = list(sk.curves[e["c"]]["p"])
    elif kind == "curve":
        e["c"] = sk.spline(now["cv"], order=now["order"], bezier=True, weights=now["w"])
        e["p"] = list(sk.curves[e["c"]]["p"])
    else:
        e["c"] = sk.circle(now[0], now[1])
        e["p"] = [sk.curves[e["c"]]["c"]]
        sk.curves[e["c"]]["hold"] = True
    if e["c"] is not None:
        sk.curves[e["c"]]["cons"] = True
    for p in e["p"]:
        sk.hold(p)
    sk.refs.append(e)
    save(obj, sk)
    return e["id"]


def face_edges(other, i):
    """The indices of the edges around face i of the NURBS object."""
    from . import store
    b = store.get_brep(other)
    F = b.faces()[i]
    return [k for k, e in enumerate(b.edges()) if any(f == F for f in e.faces())]


def add_face(obj, other, i):
    """References on the outline of face i of the NURBS object `other`: one
    for each of its edges as the sketch sees it (a line, a circle, a free
    curve); edges seen end on, and edges that fall onto one already there,
    are left out. Returns the references' ids (one group); raises
    SketchError when none can be made."""
    from . import measurepair, measurepin
    if _feeds(other, obj):
        raise SketchError(f"{other.name} is built from this sketch: a reference on it would go in a circle")
    import uuid
    made, group, why = [], uuid.uuid4().hex[:8], "the face has no edge the sketch can show"
    for k in face_edges(other, i):
        try:
            el = measurepair.edge_el(other, k)
            rid = add_reference(obj, measurepin.element_ref(("E", other.name, k)), curve_kind(obj, el), group=group, lone=False)
        except SketchError as exc:
            why = str(exc)
            continue
        except Exception as exc:
            print(f"NURBS sketch reference (edge {k} of {other.name}): {exc}")
            continue
        if rid not in made:
            made.append(rid)
    if not made:
        raise SketchError(why)
    return made


def remove_reference(obj, rid):
    """Take a reference out of the sketch, with the relations on it. Returns
    the removed relations' ids."""
    sk = load(obj)
    e = next((r for r in sk.refs if r["id"] == rid), None)
    if e is None:
        return []
    gone = sk.drop(e["p"], [e["c"]] if e["c"] is not None else [])
    sk.refs.remove(e)
    _finish(obj, sk, sk.solve())
    return gone


def place_refs(obj, sk):
    """Put the sketch's references where their objects are now. Returns True
    when one moved (the sketch needs solving) or went stale / came back."""
    changed = False
    for e in sk.refs:
        now = _ref_now(obj, e["ref"], e["t"], e.get("span"))
        if bool(e.get("stale")) != (now is None):
            changed = True
        if now is None:
            e["stale"] = True                           # its thing is gone: it stays where it was
            continue
        e.pop("stale", None)
        size = max(1.0, sk.size())
        if e["t"] == "curve":
            changed |= _place_curve(sk, e, now, 1e-10 * size)
            continue
        pts = now[:len(e["p"])]
        for p, q in zip(e["p"], pts):
            if p in sk.points and max(abs(sk.points[p][0] - q[0]), abs(sk.points[p][1] - q[1])) > 1e-10 * size:
                sk.points[p] = [float(q[0]), float(q[1])]
                changed = True
        if e["t"] == "circle" and e["c"] in sk.curves and abs(sk.curves[e["c"]]["r"] - now[1]) > 1e-10 * size:
            sk.curves[e["c"]]["r"] = float(now[1])
            changed = True
    return changed


def _place_curve(sk, e, now, tol):
    """A free-curve reference's CVs where its curve is now (its ends keep
    their points when it has more or fewer CVs than before)."""
    c = sk.curves.get(e["c"])
    if c is None:
        return False
    changed = False
    old, n = list(c["p"]), len(now["cv"])
    if len(old) != n or c["order"] != now["order"]:
        inner = old[1:-1]
        keep, spare = inner[:max(n - 2, 0)], inner[max(n - 2, 0):]
        if spare:
            gone = set(spare)
            sk.relations = [r for r in sk.relations if not sk.uses(r, gone)]
            for p in spare:
                sk.points.pop(p, None)
                sk.held.discard(p)
        while len(keep) < n - 2:
            p = sk.point(0.0, 0.0)
            sk.hold(p)
            keep.append(p)
        c["p"] = [old[0]] + keep + [old[-1]]
        c["order"] = int(now["order"])
        e["p"] = list(c["p"])
        changed = True
    for p, q in zip(c["p"], now["cv"]):
        if max(abs(sk.points[p][0] - q[0]), abs(sk.points[p][1] - q[1])) > tol:
            sk.points[p] = [float(q[0]), float(q[1])]
            changed = True
    w = now["w"]
    if (c.get("w") or None) != (w or None):
        changed = True
        if w:
            c["w"] = list(w)
        else:
            c.pop("w", None)
    return changed


def fresh(obj):
    """load(), with the references where their objects are now."""
    sk = load(obj)
    if sk.refs:
        place_refs(obj, sk)
    return sk


def follow_refs(obj):
    """An object the sketch refers to changed: solve it again when a
    reference moved. Returns True when it did."""
    sk = load(obj)
    if not sk.refs or not place_refs(obj, sk):
        return False
    _finish(obj, sk, sk.solve(diagnose=False))
    return True


def set_value(obj, rid, value):
    """Give a dimension a new value (a length as the world shows it, an angle
    in degrees) and solve."""
    sk = fresh(obj)
    rel = sk.relation(rid)
    sk.set_value(rid, value if rel["t"] == "angle" else value / unit(obj))
    return _finish(obj, sk, sk.solve())


def value(obj, rid):
    """What a dimension shows: lengths in world units."""
    sk = load(obj)
    rel = sk.relation(rid)
    return rel["value"] if rel["t"] == "angle" else rel["value"] * unit(obj)


def drag(obj, points=None, radii=None):
    """Drag points ({id: world position}) and radii ({curve id: world radius})."""
    u = unit(obj)
    Mi = np.linalg.inv(matrix(obj))
    sk = fresh(obj)
    local = {p: (Mi[:3, :3] @ np.asarray(w, float) + Mi[:3, 3])[:2] for p, w in (points or {}).items()}
    return _finish(obj, sk, sk.drag(local, {c: r / u for c, r in (radii or {}).items()}))


def drag_quiet(obj, points=None, radii=None):
    """drag() without the diagnosis (every mouse move of a drag)."""
    u = unit(obj)
    Mi = np.linalg.inv(matrix(obj))
    sk = load(obj)
    local = {p: (Mi[:3, :3] @ np.asarray(w, float) + Mi[:3, 3])[:2] for p, w in (points or {}).items()}
    return _finish(obj, sk, sk.drag(local, {c: r / u for c, r in (radii or {}).items()}, diagnose=False))


# --------------------------------------------------------------------------
# Reading curves as a sketch (Constrain on existing curves)
# --------------------------------------------------------------------------

READ_TOL = 1e-5         # of the curves' size: single-precision curve points are this exact
DRAWN_TOL = 1e-9        # what a snap of the drawing tools reaches (double precision)


def _spline_pieces(sp, name):
    """[(P0, P1 | None, P2, w)] of a spline that is made of straight pieces
    and conic pieces (local points); None for a free-form curve."""
    if sp.type == 'BEZIER':
        raise SketchError(f"{name} has a Bezier curve (handles): convert it to NURBS first")
    if sp.type == 'NURBS' and sp.order_u > 3:
        return None
    P = np.array([tuple(p.co)[:3] for p in sp.points], float)
    w = np.array([p.co[3] for p in sp.points], float)
    n = len(P)
    cyc = bool(sp.use_cyclic_u)
    if sp.type == 'POLY' or sp.order_u == 2:
        k = n if cyc else n - 1
        return [(P[i], None, P[(i + 1) % n], 1.0) for i in range(k)]
    if not (sp.order_u == 3 and sp.use_bezier_u and (n % 2 == (0 if cyc else 1)) and n >= 3):
        return None
    out = []
    for i in range(0, n if cyc else n - 1, 2):
        j, k = (i + 1) % n, (i + 2) % n
        if w[i] <= 0 or w[k] <= 0 or w[j] <= 0:
            raise SketchError(f"{name}: a curve with a weight of zero")
        out.append((P[i], P[j], P[k], float(w[j] / math.sqrt(w[i] * w[k]))))
    return out


def _conic(P0, P1, P2, w, tol):
    """("line",) or ("arc", centre, radius) of a rational quadratic piece."""
    c = P2 - P0
    L = float(np.linalg.norm(c))
    if L <= tol:
        raise SketchError("a piece of no length")
    off = P1 - P0
    if float(np.linalg.norm(off - (off @ c) / L ** 2 * c)) <= tol:
        return ("line",)
    M = 0.5 * (P0 + P2)
    if not (0.0 < w < 1.0) or abs(float(np.linalg.norm(P1 - P0) - np.linalg.norm(P1 - P2))) > tol:
        raise SketchError("a conic that is no circle arc")
    # the centre from the points alone (the radius at P0 is square to P0 -> P1): the
    # weight is single precision, and would put its error into the radius
    t = -float(off @ off) / float((M - P1) @ off)
    C = P1 + t * (M - P1)
    r = float(np.linalg.norm(P0 - C))
    if abs(float(np.linalg.norm(M - C)) - r * w) > max(tol, 1e-6 * r):
        raise SketchError("a conic that is no circle arc")
    return ("arc", C, r)


def _fit_frame(P, hint, tol):
    """(normal, on plane) of the plane through the points P; with points on
    one line (or one point) the normal `hint` picks among the planes."""
    c = P.mean(0)
    _, s, vt = np.linalg.svd(P - c, full_matrices=False)
    if len(P) >= 3 and s[1] > tol:
        n = vt[2] if len(s) > 2 else np.cross(vt[0], vt[1])
        n = n / np.linalg.norm(n)
    else:
        n = None
        d = vt[0] if (len(s) and s[0] > tol) else None
        for h in hint:
            h = np.asarray(h, float)
            if d is not None:
                h = h - float(h @ d) * d
            if np.linalg.norm(h) > 1e-6:
                n = h / np.linalg.norm(h)
                break
    return n, c


def frame_for(objs, active, work=None, tol_rel=READ_TOL):
    """The 4x4 frame (X, Y: the sketch's axes, Z: its normal, no scale) the
    curves of objs lie in: the active work plane `work` (O, x, y, n) when they
    lie on it, the active object's own XY plane when they lie in that, else
    their own plane with the active object's origin dropped onto it and the
    world's X (or Y) laid into it. Raises SketchError when they share no plane."""
    W = []
    for o in objs:
        M = matrix(o)
        for sp in o.data.splines:
            pts = [tuple(p.co)[:3] for p in sp.points] + [tuple(p.co) for p in sp.bezier_points]
            if pts:
                W.append(np.array(pts, float) @ M[:3, :3].T + M[:3, 3])
    Ma = matrix(active)
    ax = Ma[:3, :3] / np.maximum(np.linalg.norm(Ma[:3, :3], axis=0), 1e-300)
    if not W:
        F = np.eye(4)
        if work is not None:
            F[:3, 0], F[:3, 1], F[:3, 2], F[:3, 3] = work[1], work[2], work[3], work[0]
        else:
            F[:3, :3], F[:3, 3] = ax, Ma[:3, 3]
        return F
    W = np.vstack(W)
    size = float(np.ptp(W, axis=0).max()) or 1.0
    tol = tol_rel * size
    on = lambda O, n: float(np.abs((W - O) @ n).max()) <= tol
    F = np.eye(4)
    if work is not None and on(np.asarray(work[0], float), np.asarray(work[3], float)):
        F[:3, 0], F[:3, 1], F[:3, 2], F[:3, 3] = work[1], work[2], work[3], work[0]
        return F
    if on(Ma[:3, 3], ax[:, 2]):
        F[:3, :3], F[:3, 3] = ax, Ma[:3, 3]
        return F
    n, c = _fit_frame(W, [ax[:, 2], (0, 0, 1), (0, 1, 0), (1, 0, 0)], tol)
    if n is None or not on(c, n):
        raise SketchError("The curves do not lie in one plane")
    for ref in ((0, 0, 1), (0, 1, 0), (1, 0, 0)):          # face the way the world's axes do
        if abs(float(n @ ref)) > 1e-6:
            n = n if float(n @ ref) > 0 else -n
            break
    x = next(v for v in (np.array(e, float) - float(np.array(e, float) @ n) * n for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
             if np.linalg.norm(v) > 0.5)
    x /= np.linalg.norm(x)
    F[:3, 0], F[:3, 1], F[:3, 2] = x, np.cross(n, x), n
    F[:3, 3] = Ma[:3, 3] - float((Ma[:3, 3] - c) @ n) * n
    return F


def read_curves(objs, F, tol_rel=READ_TOL):
    """A Sketch from the splines of the curve objects objs, in the frame F
    (frame_for): polylines as lines, exact circles and arcs as circles and
    arcs, every other NURBS spline as a free-form curve with its CVs."""
    Fi = np.linalg.inv(F)
    raw = []
    for o in objs:
        M = Fi @ matrix(o)
        if float(np.abs(M - np.eye(4)).max()) <= 1e-6:      # (a turned object's matrix is single precision)
            # the object's own frame: its points as the shortest numbers that give the
            # same single-precision value (0.1, not 0.100000001490116)
            at = lambda q: np.array([float(str(np.float32(x))) for x in q])
        else:
            at = lambda q, M=M: M[:3, :3] @ q + M[:3, 3]
        for sp in o.data.splines:
            ps = _spline_pieces(sp, o.name)
            cvs = {"P": [at(np.array(tuple(p.co)[:3], float)) for p in sp.points],
                   "w": [float(str(np.float32(p.co[3]))) for p in sp.points], "order": int(sp.order_u),
                   "endpoint": bool(sp.use_endpoint_u), "bezier": bool(sp.use_bezier_u)}
            raw.append((o.name, bool(sp.use_cyclic_u), cvs, None if ps is None else
                        [(at(a), None if b is None else at(b), at(c), w) for a, b, c, w in ps]))
    allp = np.array([q for _, _, cvs, _ in raw for q in cvs["P"]], float).reshape(-1, 3)
    size = float(np.ptp(allp[:, :2], axis=0).max()) if len(allp) else 1.0
    tol = tol_rel * (size or 1.0)
    if len(allp) and float(np.abs(allp[:, 2]).max()) > tol:
        raise SketchError("The curves do not lie in the sketch's plane")
    sk = Sketch()
    for name, cyc, cvs, ps in raw:
        # runs: straight pieces one by one, arc pieces about one centre together
        runs = []
        for a, b, c, w in (ps or ()):
            try:
                kind = ("line",) if b is None else _conic(a, b, c, w, tol)
            except SketchError:
                ps = None                               # a conic that is no circle arc (an ellipse): free-form
                break
            if b is None and float(np.linalg.norm(c - a)) <= tol:
                continue
            if kind[0] == "arc":
                C, r = kind[1], kind[2]
                ccw = float(np.cross(a - C, c - C)[2]) > 0
                last = runs[-1] if runs else None
                if last and last["t"] == "arc" and last["ccw"] == ccw and abs(last["r"] - r) <= tol \
                        and float(np.linalg.norm(last["C"] - C)) <= tol:
                    last["b"] = c
                    last["n"] += 1
                    continue
                runs.append({"t": "arc", "a": a, "b": c, "C": C, "r": r, "ccw": ccw, "n": 1})
            else:
                runs.append({"t": "line", "a": a, "b": c})
        if ps is None:
            if len(cvs["P"]) >= 2:
                sk.spline([tuple(q[:2]) for q in cvs["P"]], order=cvs["order"], cyclic=cyc, endpoint=cvs["endpoint"],
                          bezier=cvs["bezier"], weights=cvs["w"])
            continue
        if not runs:
            continue
        if len(runs) == 1 and runs[0]["t"] == "arc" and cyc:
            sk.circle(tuple(runs[0]["C"][:2]), runs[0]["r"])
            continue
        if cyc and len(runs) > 1 and runs[0]["t"] == "arc" and runs[-1]["t"] == "arc" and runs[0]["ccw"] == runs[-1]["ccw"] \
                and abs(runs[0]["r"] - runs[-1]["r"]) <= tol and float(np.linalg.norm(runs[0]["C"] - runs[-1]["C"])) <= tol:
            runs[0]["a"] = runs[-1]["a"]                 # one arc across the spline's start
            runs.pop()
        first = prev = sk.point(*runs[0]["a"][:2])
        for k, r in enumerate(runs):
            closes = cyc and k == len(runs) - 1 and float(np.linalg.norm(r["b"] - runs[0]["a"])) <= tol
            end = first if closes else sk.point(*r["b"][:2])
            if r["t"] == "line":
                sk.line(prev, end)
            else:
                c = sk.point(*r["C"][:2])
                cid = sk.arc(c, prev, end) if r["ccw"] else sk.arc(c, end, prev)
                sk.curves[cid]["r"] = float(r["r"])
            prev = end
    return sk


# --------------------------------------------------------------------------
# The relations the geometry already holds (kept from the drawing tools' snaps)
# --------------------------------------------------------------------------

def _curve_points(sk, cid):
    """A curve's end points (a free-form curve's: its first and last CV when it ends on them)."""
    c = sk.curves[cid]
    if c["t"] == "spline":
        return [c["p"][0], c["p"][-1]] if sk.has_ends(cid) else []
    return list(c["p"]) if c["t"] == "line" else [c["s"], c["e"]] if c["t"] == "arc" else []


def _on_spline(sk, cid, p, tol):
    """Does the point p lie on the free-form curve cid (not one of its CVs,
    and not past an open curve's ends)?"""
    c = sk.curves[cid]
    if p in c["p"] or len(c["p"]) < 2:
        return False
    P = sk.pos(p)
    Q = np.array([sk.points[q] for q in c["p"]], float)
    if c.get("w") is None or min(c["w"]) > 0.0:         # (the curve lies within its CVs' box)
        if bool((P < Q.min(axis=0) - tol).any() or (P > Q.max(axis=0) + tol).any()):
            return False
    try:
        b = sk.basis(cid)
        u = sk.nearest_u(cid, P)
        C, T = sk.curve_at(cid, u, 1)
    except SketchError:
        return False
    if float(np.linalg.norm(P - C)) > tol:
        return False
    if c["cyclic"]:
        return True
    A, B = sk.curve_at(cid, b.t0), sk.curve_at(cid, b.t1)
    return float(np.linalg.norm(P - A)) > tol and float(np.linalg.norm(P - B)) > tol


def _end_continuity(sk, sp, k, other, k2, tol):
    """"curvature", "tangent" or None: what the free-form curve sp holds at
    its end k with the curve `other` it sits on there (k2: other's end when
    that is a free-form curve too)."""
    try:
        t, kap = sk.end_bend(sp, k)
        p0, p1, p2, fac = sk.spline_end(sp, k)
        P0 = sk.pos(p0)
        L = float(np.linalg.norm(sk.pos(p1) - P0))
        what = sk._what(other)
        if what in ("line", "axis", "pair"):
            u, ko = sk._dir(other), 0.0
        elif what in ROUND:
            C = sk.pos(sk.curves[other]["c"])
            w = C - P0
            r = float(np.linalg.norm(w))
            if r <= tol:
                return None
            u = np.array([-w[1], w[0]]) / r
            ko = (1.0 if float(t[0] * w[1] - t[1] * w[0]) > 0 else -1.0) / sk.curves[other]["r"]
        else:
            u, k_in = sk.end_bend(other, k2)
            if float(t @ u) > 0.0:
                ko = None                               # both leave the joint the same way: no smooth joint
            else:
                ko = -k_in
    except SketchError:
        return None
    if abs(float(t[0] * u[1] - t[1] * u[0])) * L > tol:
        return None
    if fac != 0.0 and ko is not None and abs(kap - ko) * L * L <= 8.0 * tol:
        return "curvature"
    return "tangent"


def _on_arc(sk, cid, P, tol):
    c = sk.curves[cid]
    C = sk.pos(c["c"])
    if abs(float(np.linalg.norm(P - C)) - c["r"]) > tol:
        return False
    if c["t"] == "circle":
        return True
    a = sk.pos(c["s"]) - C
    w = P - C
    t = math.atan2(a[0] * w[1] - a[1] * w[0], float(a @ w)) % (2.0 * math.pi)
    return tol / max(c["r"], 1e-300) < t < sk.sweep(cid) - tol / max(c["r"], 1e-300)


def infer(sk, new=None, tol_rel=DRAWN_TOL, frame=False, wide=(), only=None, steps=False):
    """Add the relations the curves `new` (ids; None: all) hold exactly, to
    within tol_rel of the sketch's size: joined ends, an end on a curve or in
    the middle of a line, horizontal and vertical lines, lines and arcs
    tangent where they meet, lines square or parallel where they meet. With
    `frame` also a point on the sketch's origin. `wide`: lines that
    are checked for parallel / square against every line (drawn with A).
    `steps`: a line at a whole 15 degrees from the sketch's X (drawn with
    Shift) keeps that angle.
    The sketch is solved onto them, and relations that repeat what is already
    held are left out; `only`: the kinds to keep (None: all). Returns the ids
    kept."""
    if not sk.curves:
        return []
    size = float(sk.size())
    tol = tol_rel * size
    new = sorted(sk.curves) if new is None else sorted(new)
    newset = set(new)
    made = []

    def add(kind, *on, **more):
        if only is not None and kind not in only:
            return
        try:
            made.append(sk.add(kind, *on, **more))
        except SketchError:
            pass

    root = sk.joints()
    ends = {cid: _curve_points(sk, cid) for cid in sk.curves}
    own = {p for cid in new for p in ends[cid]}
    centres = {sk.curves[cid]["c"] for cid in new if sk.curves[cid]["t"] in ROUND}
    # joined ends, shared centres, a centre on an end
    pts = sorted({p for cid in sk.curves for p in ends[cid]})
    cts = sorted({c["c"] for c in sk.curves.values() if c["t"] in ROUND})
    mine = own | centres
    for p in sorted(mine):
        for q in sorted(set(pts) | set(cts)):
            if q == p or (q in mine and q > p) or root[p] == root[q]:
                continue
            if float(np.abs(sk.pos(p) - sk.pos(q)).max()) <= tol:
                add("coincident", max(p, q), min(p, q))
                root = sk.joints()
    onto = {}                       # point class -> curves it lies on by an "on" / "midpoint" kept here
    touching = lambda p, cid: any(root[p] == root[q] for q in ends[cid])
    for p in sorted(own):
        if any(root[p] == root[q] and q < p for q in own):
            continue                # one of a joint's points speaks for it
        P = sk.pos(p)
        if frame and float(np.abs(P).max()) <= tol:
            add("coincident", p, "O")
        for cid in sorted(sk.curves):
            c = sk.curves[cid]
            if touching(p, cid):
                continue
            if c["t"] == "spline":
                if _on_spline(sk, cid, p, tol):
                    add("on", p, cid)
                    onto.setdefault(root[p], set()).add(cid)
                continue
            if c["t"] == "line":
                A, B = sk.pos(c["p"][0]), sk.pos(c["p"][1])
                d = B - A
                L = float(np.linalg.norm(d))
                if L <= tol:
                    continue
                t = float((P - A) @ d) / L ** 2
                if abs(float(d[0] * (P - A)[1] - d[1] * (P - A)[0])) / L > tol or not (tol / L < t < 1.0 - tol / L):
                    continue
                add("midpoint" if abs(t - 0.5) * L <= tol else "on", p, cid)
                onto.setdefault(root[p], set()).add(cid)
            elif _on_arc(sk, cid, P, tol):
                add("on", p, cid)
                onto.setdefault(root[p], set()).add(cid)
    # an older curve's end on a new curve
    for cid in new:
        for p in pts:
            if p in own or touching(p, cid) or cid in onto.get(root[p], ()):
                continue
            c, P = sk.curves[cid], sk.pos(p)
            if c["t"] == "spline":
                if _on_spline(sk, cid, p, tol):
                    add("on", p, cid)
                    onto.setdefault(root[p], set()).add(cid)
                continue
            if c["t"] == "line":
                A, B = sk.pos(c["p"][0]), sk.pos(c["p"][1])
                d = B - A
                L = float(np.linalg.norm(d))
                if L <= tol:
                    continue
                t = float((P - A) @ d) / L ** 2
                if abs(float(d[0] * (P - A)[1] - d[1] * (P - A)[0])) / L <= tol and tol / L < t < 1.0 - tol / L:
                    add("on", p, cid)
                    onto.setdefault(root[p], set()).add(cid)
            elif _on_arc(sk, cid, P, tol):
                add("on", p, cid)
                onto.setdefault(root[p], set()).add(cid)

    def meet(a, b):
        """A point class the curves a and b share (an end of each, or an end of one on the other)."""
        ra, rb = {root[p] for p in ends[a]}, {root[p] for p in ends[b]}
        if ra & rb:
            return True
        return any(b in onto.get(r, ()) for r in ra) or any(a in onto.get(r, ()) for r in rb)

    def unit_dir(cid):
        c = sk.curves[cid]
        d = sk.pos(c["p"][1]) - sk.pos(c["p"][0])
        L = float(np.linalg.norm(d))
        return (d / L, L) if L > tol else (None, 0.0)

    level = {}
    for cid in new:
        if sk.curves[cid]["t"] != "line":
            continue
        u, L = unit_dir(cid)
        if u is None:
            continue
        if abs(u[1]) * L <= tol:
            add("horizontal", cid)
            level[cid] = "h"
        elif abs(u[0]) * L <= tol:
            add("vertical", cid)
            level[cid] = "v"
        elif steps:
            ang = math.degrees(math.atan2(u[1], u[0]))
            rev = int(abs(ang) > 90.0)                  # measured from X to the line's nearer way: 15 .. 75
            if rev:
                ang -= math.copysign(180.0, ang)
            step = round(ang / 15.0) * 15.0
            if step != 0.0 and abs(math.radians(ang - step)) * L <= tol:
                add("angle", "X", cid, value=abs(step), rev=(0, rev))
    for a in new:
        for b in sorted(sk.curves):
            if b == a or (b in newset and b > a):
                continue
            ca, cb = sk.curves[a], sk.curves[b]
            if "spline" in (ca["t"], cb["t"]):
                # a free-form curve's end on a line, an arc or another curve's end: G1, G2
                sp, ot = (a, b) if ca["t"] == "spline" else (b, a)
                for k, k2 in sk._touch(sp, ot):
                    if k2 is None and sk.curves[ot]["t"] == "spline":
                        continue                        # its end On another curve's middle: G1 / G2 are at ends only
                    kind = _end_continuity(sk, sp, k, ot, k2, tol)
                    if kind:
                        add(kind, sp, ot, end=[k] + ([k2] if k2 is not None else []))
                continue
            if ca["t"] == "line" and cb["t"] == "line":
                if not (meet(a, b) or a in wide or b in wide):
                    continue
                (ua, La), (ub, Lb) = unit_dir(a), unit_dir(b)
                if ua is None or ub is None:
                    continue
                Lm = min(La, Lb)
                if abs(float(ua @ ub)) * Lm <= tol:
                    add("perpendicular", b, a)
                elif abs(float(ua[0] * ub[1] - ua[1] * ub[0])) * Lm <= tol and (a in wide or b in wide):
                    add("parallel", b, a)
                continue
            if ca["t"] == "line" or cb["t"] == "line":
                ln, rd = (a, b) if ca["t"] == "line" else (b, a)
                u, L = unit_dir(ln)
                if u is None:
                    continue
                A = sk.pos(sk.curves[ln]["p"][0])
                C, r = sk.pos(sk.curves[rd]["c"]), sk.curves[rd]["r"]
                w = C - A
                if abs(abs(float(u[0] * w[1] - u[1] * w[0])) - r) > tol:
                    continue
                foot = A + float(w @ u) * u
                t = float(w @ u) / L
                if not (-tol / L <= t <= 1.0 + tol / L):
                    continue
                if sk.curves[rd]["t"] == "arc" and not (meet(a, b) or _on_arc(sk, rd, foot, tol)):
                    continue
                add("tangent", ln, rd)
            else:
                C1, C2 = sk.pos(ca["c"]), sk.pos(cb["c"])
                d = float(np.linalg.norm(C2 - C1))
                if d <= tol or min(abs(d - ca["r"] - cb["r"]), abs(d - abs(ca["r"] - cb["r"]))) > tol:
                    continue
                if "arc" in (ca["t"], cb["t"]) and not meet(a, b):
                    continue
                add("tangent", b, a)
    # solve, and leave out what repeats or clashes with what is already held (told
    # at the solved state: single-precision curves hold their relations only roughly)
    for _ in range(len(made) + 1):
        rep = sk.solve()
        bad = [e for e in rep["problems"] if e["relation"] in made]
        if not bad:
            break
        drop = [e["relation"] for e in bad if e["kind"] != "unsolved"] or [max(e["relation"] for e in bad)]
        for rid in drop:
            sk.remove(rid)
            made.remove(rid)
    return made


# --------------------------------------------------------------------------
# Constrain on / off, drawing into a sketch
# --------------------------------------------------------------------------

def constrain(objs, active, work=None):
    """Turn the curve objects objs into one sketch on `active` (the others'
    curves move into it; the caller removes them). Returns (report, kept
    relation count)."""
    from mathutils import Matrix
    F = frame_for(objs, active, work)
    sk = read_curves(objs, F)
    kept = infer(sk, None, READ_TOL)
    rep = sk.solve()
    active.matrix_world = Matrix(F.tolist())
    sk.splines = layout(sk)
    active.data.splines.clear()
    write_splines(active, sk)
    save(active, sk)
    active.data["nproto_sketch_n"] = [0.0, 0.0, 1.0]
    return rep, len(kept)


def absorb(obj, others, auto=True):
    """Bring the curves of the curve objects `others` into the sketch obj
    (they must lie in its plane); its relations stay, and the relations the
    new curves hold are kept (auto off: only joined ends). Returns (report,
    new curve ids, kept relation ids)."""
    unit(obj)
    add = read_curves(others, matrix(obj))
    sk = load(obj)
    ids = {p: sk.point(*uv) for p, uv in sorted(add.points.items())}
    new = []
    for cid, c in sorted(add.curves.items()):
        if c["t"] == "line":
            new.append(sk.line(ids[c["p"][0]], ids[c["p"][1]]))
        elif c["t"] == "arc":
            new.append(sk.arc(ids[c["c"]], ids[c["s"]], ids[c["e"]]))
            sk.curves[new[-1]]["r"] = float(c["r"])
        elif c["t"] == "spline":
            new.append(sk.spline([ids[p] for p in c["p"]], order=c["order"], cyclic=c["cyclic"], endpoint=c["endpoint"],
                                 bezier=c["bezier"], weights=c.get("w")))
        else:
            new.append(sk.circle(ids[c["c"]], c["r"]))
    kept = infer(sk, new, READ_TOL, only=None if auto else ("coincident",))
    rep = sk.solve()
    sk.splines = layout(sk)
    return _finish(obj, sk, rep), new, kept


def release(obj):
    """Constrain off: the curves stay, the relations go."""
    if PROP in obj.data:
        del obj.data[PROP]


def _circle_3pt(a, m, b):
    """(centre, counter-clockwise a -> m -> b) of the circle through three (u, v) points."""
    a, m, b = (np.asarray(x, float) for x in (a, m, b))
    A = 2.0 * np.array([m - a, b - a])
    rhs = np.array([m @ m - a @ a, b @ b - a @ a])
    C = np.linalg.solve(A, rhs)
    ccw = float((m - a)[0] * (b - m)[1] - (m - a)[1] * (b - m)[0]) > 0
    return C, ccw


def add_segments(obj, segs, auto=True, wide=()):
    """Draw into the sketch: segs = [(a, b, mid | None)] in world space (mid:
    a point the arc passes; None: a line), dropped onto the sketch's plane.
    Consecutive segments share their point. With auto the relations the new
    curves hold exactly are kept (infer). `wide`: indices of segments drawn
    parallel / square to another line (A). Returns (report, new curve ids,
    kept relation ids)."""
    unit(obj)
    Mi = np.linalg.inv(matrix(obj))
    uv = lambda P: (Mi[:3, :3] @ np.asarray(P, float) + Mi[:3, 3])[:2]
    sk = load(obj)
    new, drawn = [], {}

    def pt(Q):
        """The new point at Q: one id for the ends drawn onto each other (a chain, a closed outline)."""
        k = (float(Q[0]), float(Q[1]))
        if k not in drawn:
            drawn[k] = sk.point(*Q)
        return drawn[k]

    for a, b, m in segs:
        A, B = uv(a), uv(b)
        pa, pb = pt(A), pt(B)
        if pa == pb:
            continue
        if m is None:
            new.append(sk.line(pa, pb))
        else:
            C, ccw = _circle_3pt(A, uv(m), B)
            c = sk.point(*C)
            new.append(sk.arc(c, pa, pb) if ccw else sk.arc(c, pb, pa))
    kept = infer(sk, new, DRAWN_TOL, frame=True, wide=[new[i] for i in wide if 0 <= i < len(new)],
                 only=None if auto else ("coincident",), steps=True)
    rep = sk.solve()
    sk.splines = layout(sk)
    return _finish(obj, sk, rep), new, kept


def polyline(sk, cid, n=48):
    """(k, 2) points along a curve of the sketch."""
    c = sk.curves[cid]
    if c["t"] == "line":
        return np.array([sk.pos(c["p"][0]), sk.pos(c["p"][1])])
    if c["t"] == "spline":
        from . import geom
        P = [(float(q[0]), float(q[1]), 0.0) for q in (sk.pos(p) for p in c["p"])]
        try:
            deg, Q, W, U = geom.blender_nurbs_to_clamped(P, c.get("w") or [1.0] * len(P), max(2, min(c["order"], len(P))),
                                                         c["cyclic"], c["endpoint"], c["bezier"])
        except ValueError:
            return np.array([q[:2] for q in P])
        k = int(min(240, max(8, 10 * (len(Q) - deg))))
        return np.array([geom.eval_bspline(Q, W, U, deg, float(t))[:2] for t in np.linspace(0.0, 1.0, k + 1)])
    C = sk.pos(c["c"])
    if c["t"] == "circle":
        a0, sw = 0.0, 2.0 * math.pi
    else:
        S = sk.pos(c["s"]) - C
        a0, sw = math.atan2(S[1], S[0]), sk.sweep(cid)
    k = max(2, int(math.ceil(n * sw / (2.0 * math.pi))))
    t = a0 + np.linspace(0.0, sw, k + 1)
    return C + c["r"] * np.stack([np.cos(t), np.sin(t)], axis=1)
