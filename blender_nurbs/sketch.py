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

Module-level state: _SECTIONS (the last cut of a face by a sketch's plane,
dropped by fileload when a file is opened)."""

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
#   silhouette  the outline of a curved face as the sketch sees it (where the
#           face turns away from the sketch's view), dropped onto the plane:
#           what an extrusion of a sketch curve along the sketch's normal
#           touches the face along (_outline_face).
#   section the curve in which a curved face cuts the plane (a plane's trace,
#           for a face that is not flat). A sketch curve that ends on it is
#           tangent to the face exactly when it is Tangent to the section
#           there: the face's tangent plane meets the sketch's plane in the
#           section's tangent.

REF_KINDS = ("point", "line", "circle", "curve", "pierce", "trace", "section", "silhouette")
SECTION_TOL = 1e-8      # of the face's size: how far the section's curve may be off the face's true cut
CLOSED_TOL = 1e-7       # ... and how far a closed form may be (a line of the surface, a ruled face's conic): object
#                         matrices are single precision, so a plane "through the axis" is this far from it
_SECTIONS = {}          # (sketch, object, face) -> (what it was cut from, the section): see fileload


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


def _onto_cut(sm, surf, pt, O, N, scale, periodic=(False, False)):
    """The point of the surface on the plane (O, N) beside pt: (u, v, S, Su,
    Sv), by Newton from pt's closest point along the shortest way across the
    cut. None when it is not reached."""
    _, uvs, _ = sm.surface_closest_point(surf, tuple(float(x) for x in pt))
    u, v = (uvs[0].x, uvs[0].y) if hasattr(uvs[0], "x") else tuple(uvs[0])
    (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
    pt = np.asarray(pt, float)
    poled = False
    for k in range(24):
        S, su, sv = (np.array(x, float) for x in surf.derivatives(float(u), float(v)))
        if k == 0 and float(np.linalg.norm(S - pt)) > 1e-2 * scale:
            # the kernel's closest point of a pole can be the other pole: look for ourselves, once
            best = None
            for gu in np.linspace(u0, u1, 13):
                for gv in np.linspace(v0, v1, 13):
                    dd = float(np.linalg.norm(np.array(surf.evaluate(float(gu), float(gv)), float) - pt))
                    if best is None or dd < best[0]:
                        best = (dd, float(gu), float(gv))
            _, u, v = best
            for _ in range(12):
                S, su, sv = (np.array(x, float) for x in surf.derivatives(float(u), float(v)))
                step = np.linalg.lstsq(np.array([su, sv]).T, pt - S, rcond=1e-9)[0]
                u, v = min(max(u + step[0], u0), u1), min(max(v + step[1], v0), v1)
            S, su, sv = (np.array(x, float) for x in surf.derivatives(float(u), float(v)))
        h = float((S - O) @ N)
        if abs(h) <= 1e-14 * scale:
            return float(u), float(v), S, su, sv
        lu, lv = float(np.linalg.norm(su)), float(np.linalg.norm(sv))
        if not poled and (lu <= 1e-6 * lv or lv <= 1e-6 * lu):
            # beside a pole (the plane misses it by a hair): one parameter is anyone's there, so Newton has no
            # way to turn. Step off the pole by as much as the plane is away, along the line that gets nearest
            poled = True
            lone = 0 if lu <= lv else 1
            (l0, l1), (o0, o1) = ((u0, u1), (v0, v1)) if lone == 0 else ((v0, v1), (u0, u1))
            oc = v if lone == 0 else u
            step = max(abs(h) / max(lu, lv), 1e-13 * (o1 - o0))
            best = None
            for way in ([1.0] if oc - o0 <= step else [-1.0] if o1 - oc <= step else [1.0, -1.0]):
                for j in range(32):
                    lc = l0 + (l1 - l0) * j / 32.0
                    uv = (lc, oc + way * step) if lone == 0 else (oc + way * step, lc)
                    hj = abs(float((np.array(surf.evaluate(float(uv[0]), float(uv[1])), float) - O) @ N))
                    if best is None or hj < best[0]:
                        best = (hj, uv)
            if best[0] < abs(h):
                u, v = best[1]
                continue
        a, b = float(su @ N), float(sv @ N)
        G = np.array([[su @ su, su @ sv], [su @ sv, sv @ sv]], float)
        try:
            g = np.linalg.solve(G, np.array([a, b]))
        except np.linalg.LinAlgError:                   # (a pole: one of the two directions is nothing there)
            g = np.linalg.lstsq(G, np.array([a, b]), rcond=None)[0]
        den = a * g[0] + b * g[1]
        if not (np.isfinite(den) and den > 0.0):
            return None
        u, v = u - h * g[0] / den, v - h * g[1] / den
        u = u0 + (u - u0) % (u1 - u0) if periodic[0] else min(max(u, u0), u1)
        v = v0 + (v - v0) % (v1 - v0) if periodic[1] else min(max(v, v0), v1)
    return None


def _patch_second(surf, u, v, box):
    """Su, Sv, Suu, Suv, Svv at (u, v), taken as a point of the knot box
    (u low, u high, v low, v high): the first derivatives a hair inside it,
    the second ones by differences that stay inside it (across a knot line
    they may jump)."""
    ulo, uhi, vlo, vhi = box
    (U0, U1), (V0, V1) = surf.u_domain(), surf.v_domain()
    eu, ev = 1e-11 * (U1 - U0), 1e-11 * (V1 - V0)
    u, v = min(max(u, ulo + eu), uhi - eu), min(max(v, vlo + ev), vhi - ev)
    hu, hv = min(1e-5 * (U1 - U0), 0.25 * (uhi - ulo)), min(1e-5 * (V1 - V0), 0.25 * (vhi - vlo))
    at = lambda a, b: tuple(np.array(x, float) for x in surf.derivatives(float(a), float(b))[1:])
    su, sv = at(u, v)

    def d(t, lo, hi, h, f):
        if t - h >= lo and t + h <= hi:
            (a0, b0), (a1, b1) = f(t - h), f(t + h)
            return (a1 - a0) / (2 * h), (b1 - b0) / (2 * h)
        g = 1.0 if t - h < lo else -1.0                 # step into the box
        (a1, b1), (a2, b2) = f(t + g * h), f(t + 2 * g * h)
        return g * (-3 * su + 4 * a1 - a2) / (2 * h), g * (-3 * sv + 4 * b1 - b2) / (2 * h)
    suu, suv = d(u, ulo, uhi, hu, lambda t: at(t, v))
    svu, svv = d(v, vlo, vhi, hv, lambda t: at(u, t))
    return su, sv, suu, 0.5 * (suv + svu), svv


def _cut_node(surf, uv, N, box, periodic):
    """What a piece of the section needs of the surface at one of its points
    (uv, read as a point of the knot box): (uv in the box, [Su, Sv, Suu,
    Suv, Svv], [their parts along the plane's normal])."""
    uv = list(uv)
    (U0, U1), (V0, V1) = surf.u_domain(), surf.v_domain()
    for ax, (lo, hi), per in ((0, box[0:2], U1 - U0), (1, box[2:4], V1 - V0)):
        if periodic[ax]:                                # (the same place from over the seam)
            if uv[ax] > hi + 1e-9 * per:
                uv[ax] -= per
            elif uv[ax] < lo - 1e-9 * per:
                uv[ax] += per
        uv[ax] = min(max(uv[ax], lo), hi)
    D = _patch_second(surf, uv[0], uv[1], box)
    return uv, D, [float(x @ N) for x in D]


def _cut_piece(a, b, Pa, Pb, N, drop, spans):
    """Candidate Bezier CVs (6, in the sketch's plane) of the section's
    piece between the nodes a and b (_cut_node; Pa, Pb: their points in the
    plane; drop: a world vector's part in the plane): quintics that meet the
    section's place, direction and bend at both ends -- run by the surface
    parameter that changes most between them (exact where the section is a
    polynomial of it: an extruded or ruled face), and run by arc length
    (best on round faces). None of a kind where it can't be made (the
    section runs along that parameter's lines; the plane grazes the face)."""
    out = []
    ax = 0 if abs(b[0][0] - a[0][0]) / spans[0] >= abs(b[0][1] - a[0][1]) / spans[1] else 1
    dl = b[0][ax] - a[0][ax]
    ders = []
    for uv, (su, sv, suu, suv, svv), (hu, hv, huu, huv, hvv) in (a, b):
        if ax == 1:
            if abs(hu) * 1e6 <= abs(hv):
                break
            w = -hv / hu
            ww = -(huu * w * w + 2.0 * huv * w + hvv) / hu
            ders.append((su * w + sv, suu * w * w + 2.0 * suv * w + svv + su * ww))
        else:
            if abs(hv) * 1e6 <= abs(hu):
                break
            w = -hu / hv
            ww = -(hvv * w * w + 2.0 * huv * w + huu) / hv
            ders.append((su + sv * w, suu + 2.0 * suv * w + svv * w * w + sv * ww))
    if len(ders) == 2 and dl != 0.0:
        (g1a, g2a), (g1b, g2b) = [(drop(g1), drop(g2)) for g1, g2 in ders]
        b1, b4 = Pa + dl * g1a / 5.0, Pb - dl * g1b / 5.0
        out.append(np.array([Pa, b1, 2.0 * b1 - Pa + dl * dl * g2a / 20.0, 2.0 * b4 - Pb + dl * dl * g2b / 20.0, b4, Pb]))
    # by arc length: unit tangents and curvature vectors (Meusnier, as sections.py)
    fr = []
    for uv, (su, sv, suu, suv, svv), _ in (a, b):
        ns = np.cross(su, sv)
        ln = float(np.linalg.norm(ns))
        t = np.cross(N, ns / ln) if ln > 1e-14 else np.zeros(3)
        lt = float(np.linalg.norm(t))
        if lt < 1e-6:
            break
        t /= lt
        if float(drop(t) @ (Pb - Pa)) < 0.0:
            t = -t
        bn = np.cross(N, t)
        den = float(bn @ (ns / ln))
        if abs(den) < 1e-3:
            break
        c0, c1 = np.linalg.lstsq(np.array([su, sv]).T, t, rcond=None)[0]
        kn = c0 * c0 * float(suu @ ns) / ln + 2.0 * c0 * c1 * float(suv @ ns) / ln + c1 * c1 * float(svv @ ns) / ln
        fr.append((t, (kn / den) * bn))
    if len(fr) == 2:
        (ta, ka), (tb, kb) = [(drop(t), drop(k)) for t, k in fr]
        ua, ub = float(np.linalg.norm(ta)), float(np.linalg.norm(tb))       # (1 / the sketch's unit)
        ta, tb, ka, kb = ta / ua, tb / ub, ka / (ua * ua), kb / (ub * ub)
        out.append(_quintic(np.array([Pa, Pb]), np.array([ta, tb]), np.array([ka, kb])))
    return out


def _ruled_cut(d, O, N, size):
    """The exact section of an extruded or conical face: (the profile's
    axis, [its Bezier pieces: homogeneous world CVs, one per knot span]) or
    None. d: the surface's CVs (ext.surface_cvs).
    Where every ruling of the control net (its first row to its last, any
    rows between on the way) is the same vector (an extrusion) or they all
    meet in one point (a cone), the surface's rulings cut by
    the plane are a NURBS curve over the profile's own knots: its CVs are
    the control rulings cut by the plane, their weights the profile's times
    N . (ruling)."""
    from . import curvejoin
    nu, nv = int(d["count_u"]), int(d["count_v"])
    P = np.array(d["points"], float).reshape(nu, nv, 3)
    W = np.array(d["weights"], float).reshape(nu, nv) if d.get("weights") else np.ones((nu, nv))
    def ruled(Pm, Wm):
        """The first and last row where every row between is the first plus one share of the way to the
        last (the same share for all its CVs), with the first row's weights: then the surface is the one
        ruled between those two rows, whatever its degree and knots that way."""
        A, B = Pm[0], Pm[-1]
        R = B - A
        den = float((R * R).sum())
        if den <= 1e-24 * size * size:
            return None
        for row, wr in zip(Pm[1:], Wm[1:]):
            if float(np.abs(wr - Wm[0]).max()) > 1e-12 * float(np.abs(Wm[0]).max()):
                return None
            if float(np.abs(row - A - (float(((row - A) * R).sum()) / den) * R).max()) > 1e-11 * size:
                return None
        return A, B, Wm[0]
    got, ax, deg, U = ruled(P, W), 1, int(d["degree_v"]), d["knots_v"]
    if got is None:
        got, ax, deg, U = ruled(P.transpose(1, 0, 2), W.T), 0, int(d["degree_u"]), d["knots_u"]
    if got is None:
        return None
    A, B, wa = got
    # B_j = a A_j + Q for one number a and one vector Q: a = 1 an extrusion along Q, else a cone
    dA, dB = A - A.mean(axis=0), B - B.mean(axis=0)
    den = float((dA * dA).sum())
    if den <= 1e-24 * size * size:
        return None
    a = float((dA * dB).sum()) / den
    Q = B - a * A
    if float(np.abs(Q - Q.mean(axis=0)).max()) > 1e-11 * size:
        return None
    R = B - A
    c = R @ N
    if float(np.abs(c).min()) <= 1e-6 * float(np.linalg.norm(R, axis=1).max()) or float(c.min()) * float(c.max()) <= 0.0:
        return None                                     # (the plane runs along a control ruling: no closed form)
    X = A + (((O - A) @ N) / c)[:, None] * R
    w = wa * c / c[0]
    try:
        spans = curvejoin._clamped_to_spans(deg, X, w, [float(k) for k in U])
    except Exception:
        return None
    return ax, spans


def _iso_spans(d, ax, c):
    """The surface's line (parameter ax = c) as Bezier pieces (homogeneous
    CVs), one per knot span of the other parameter: exact. d: the surface's
    CVs (ext.surface_cvs)."""
    from . import curvejoin
    from .sketchsolve import _ders
    nu, nv = int(d["count_u"]), int(d["count_v"])
    P = np.array(d["points"], float).reshape(nu, nv, 3)
    W = np.array(d["weights"], float).reshape(nu, nv) if d.get("weights") else np.ones((nu, nv))
    H = np.concatenate([P * W[..., None], W[..., None]], axis=2)
    name = ("u", "v")
    p, U, n = int(d["degree_" + name[ax]]), np.array(d["knots_" + name[ax]], float), (nu, nv)[ax]
    c = min(max(float(c), U[p]), U[n])
    k = min(max(int(np.searchsorted(U, c, side="right")) - 1, p), n - 1)
    row = np.zeros(n)
    row[k - p:k + 1] = _ders(U, p, k, c, 0)[0]
    C = np.tensordot(row, H, axes=(0, 0)) if ax == 0 else np.tensordot(H, row, axes=(1, 0))
    return curvejoin._clamped_to_spans(int(d["degree_" + name[1 - ax]]), C[:, :3] / C[:, 3:4], C[:, 3],
                                       [float(x) for x in d["knots_" + name[1 - ax]]])


def _bezier_part(H, a, b):
    """The part a..b (in the piece's own 0..1; b < a turns it round) of a
    homogeneous Bezier piece: its CVs, by blossoming."""
    p = len(H) - 1
    out = []
    for i in range(p + 1):
        ts = [a] * (p - i) + [b] * i
        Q = np.array(H, float)
        for t in ts:
            Q = (1.0 - t) * Q[:-1] + t * Q[1:]
        out.append(Q[0])
    return np.array(out)


def _on_iso(surf, ax, k, o, lo, hi, O, N, scale):
    """Where the knot line (parameter `ax` = k) of the surface goes through
    the plane, near the other parameter o: (that parameter, the point)."""
    for _ in range(30):
        u, v = (k, o) if ax == 0 else (o, k)
        S, su, sv = (np.array(x, float) for x in surf.derivatives(float(u), float(v)))
        h = float((S - O) @ N)
        if abs(h) <= 1e-14 * scale:
            return float(o), S
        dd = float((sv if ax == 0 else su) @ N)
        if dd == 0.0:
            return None
        o2 = min(max(o - h / dd, lo), hi)
        if o2 == o:
            return None
        o = o2
    return None


def _edge_cuts(F, O, N, scale):
    """The points where the face's edges go through the plane."""
    out = []
    for e in F.edges():
        a, b = e.parameter_range()
        ts = np.linspace(a, b, 17)
        P = np.array([e.point_at(float(t)) for t in ts], float)
        h = (P - O) @ N
        for i in range(len(ts) - 1):
            if h[i] == 0.0:
                out.append(P[i])
            elif h[i] * h[i + 1] < 0.0:
                lo, hi, hl = float(ts[i]), float(ts[i + 1]), float(h[i])
                Q = P[i]
                for _ in range(80):
                    m = 0.5 * (lo + hi)
                    Q = np.asarray(e.point_at(m), float)
                    hm = float((Q - O) @ N)
                    if abs(hm) <= 1e-14 * scale or hi - lo <= 1e-15 * max(1.0, abs(m)):
                        break
                    if hm * hl < 0.0:
                        hi = m
                    else:
                        lo, hl = m, hm
                out.append(Q)
        if h[-1] == 0.0:
            out.append(P[-1])
    return out


def _quintic(P, T, K):
    """Bezier CVs (5 n + 1) of the quintic pieces through the points P with
    unit tangents T and curvature vectors K there: each piece meets the
    curve's place, direction and bend at both of its ends."""
    cv = [P[0]]
    for i in range(len(P) - 1):
        chord = float(np.linalg.norm(P[i + 1] - P[i]))
        th = math.acos(min(1.0, max(-1.0, float(T[i] @ T[i + 1]))))
        a = chord * (0.5 * th / math.sin(0.5 * th) if th > 1e-6 else 1.0)       # about the arc's length
        b1, b4 = P[i] + a * T[i] / 5.0, P[i + 1] - a * T[i + 1] / 5.0
        cv += [b1, 2.0 * b1 - P[i] + a * a * K[i] / 20.0, 2.0 * b4 - P[i + 1] + a * a * K[i + 1] / 20.0, b4, P[i + 1]]
    return np.array(cv, float)


def _bezier_at(cv, t):
    q = np.array(cv, float)
    while len(q) > 1:
        q = (1.0 - t) * q[:-1] + t * q[1:]
    return q[0]


def _section_now(obj, ref, outline=False):
    """With `outline`: the face's silhouette as the sketch sees it instead
    (_outline_face). Else:
    The curve in which the curved face of ref cuts the sketch's plane:
    {"cv", "w", "order", "off"}, Bezier pieces end to end ("off": how far
    they are from the true cut) -- or None: the face is gone, or the plane
    misses it or only grazes it. Of several cuts of the face: the one
    nearest the point it was picked at.
    An extruded or conical face has the cut in closed form (_ruled_cut: a
    slanted cylinder's ellipse is the circle's own CVs), and so has a cut
    along a line of the surface (_iso_spans: a revolved face cut through
    its axis). Any other piece: quintic pieces through exact points of the
    cut, with the cut's own first and second derivative there (taken from
    the surface), as many as bring the curve within SECTION_TOL of the cut.
    Every piece stays inside one knot span of the surface, where it is one
    polynomial patch.
    (The kernel's own section curve is a fit, 1e-4 to 1e-3 off the face: it
    only tells where to look.)"""
    from . import measurepin, store
    other = _bpy_obj(ref)
    r = measurepin.resolve(ref)
    if other is None or r is None or r[0].get("what") != "face":
        return None
    el, at = r
    M = matrix(obj)
    key = (obj.name, other.name, el["key"][2], bool(outline))
    stamp = (other.get(store.PROP_REV, 0), other.get("nproto_build_key"), tuple(np.round(matrix(other), 12).ravel()),
             tuple(np.round(M, 12).ravel()), None if at is None else tuple(np.round(at, 9)))
    hit = _SECTIONS.get(key)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    try:
        size = float(el.get("size") or 0.0) or 1.0
        out = _outline_face(obj, el["face"], at, M, size) if outline else _cut_face(obj, other, el["face"], at, M, size)
    except (RuntimeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
        out = None                                      # (the kernel gave up on this face and plane)
    if len(_SECTIONS) >= 64:
        _SECTIONS.clear()
    _SECTIONS[key] = (stamp, out)
    return out


def _cut_face(obj, other, F, at, M, size):
    from . import measurepair, store
    sm, ext = store._k()
    s = unit(obj)
    O, N = M[:3, 3], M[:3, 2] / np.linalg.norm(M[:3, 2])
    cs = sm.intersect_brep_with_plane(measurepair.world_brep(other), tuple(float(x) for x in O), tuple(float(x) for x in N))
    mine = []                                           # the kernel's curves on this face: (how near the pick, curve, a, b, ends)
    for kc in cs or []:
        a, b = (float(x) for x in kc.parameter_range())
        W = np.array([kc.evaluate(float(t)) for t in np.linspace(a, b, 9)], float)
        try:
            if max(F.closest_point(tuple(float(x) for x in W[i]))[1] for i in (2, 4, 6)) > 5e-3 * size:
                continue                                # (another face's cut)
        except Exception:
            continue
        mine.append([0.0 if at is None else float(np.linalg.norm(W - at, axis=1).min()), kc, a, b, W[0], W[-1]])
    if not mine:
        return None
    # the kernel stops a cut at the face's seams: the pieces that go on from one another are one cut
    mine.sort(key=lambda c: c[0])
    chain, rest = [mine[0][1:]], mine[1:]
    near = 2e-3 * size
    shut = lambda: float(np.linalg.norm(chain[0][3] - chain[-1][4])) <= near
    grown = not shut()
    while grown and rest:
        grown = False
        for k, c in enumerate(rest):
            kc, a, b, Wa, Wb = c[1:]
            for at_end, fwd in ((True, True), (True, False), (False, True), (False, False)):
                tip = chain[-1][4] if at_end else chain[0][3]
                if float(np.linalg.norm((Wa if fwd == at_end else Wb) - tip)) <= near:
                    link = [kc, a, b, Wa, Wb] if fwd else [kc, b, a, Wb, Wa]
                    chain.append(link) if at_end else chain.insert(0, link)
                    del rest[k]
                    grown = not shut()
                    break
            else:
                continue
            break
    surf = F.surface()
    dom = (surf.u_domain(), surf.v_domain())
    spans = (dom[0][1] - dom[0][0], dom[1][1] - dom[1][0])
    periodic = (bool(surf.is_periodic_u()), bool(surf.is_periodic_v()))
    onto = lambda W: _onto_cut(sm, surf, W, O, N, size, periodic)
    t0, t1 = 0.0, float(len(chain))                     # (each kernel curve is one unit of the guide's parameter)
    ends = [np.asarray(chain[0][3], float), np.asarray(chain[-1][4], float)]
    if not shut():                                      # an open cut stops on the face's outline: exactly there
        cuts = _edge_cuts(F, O, N, size)
        for k in (0, 1):
            nearest = min(cuts, key=lambda Q: float(np.linalg.norm(Q - ends[k])), default=None)
            if nearest is not None and float(np.linalg.norm(nearest - ends[k])) <= 2e-2 * size:
                ends[k] = nearest

    def guide(t):
        if t <= t0:
            return ends[0]
        if t >= t1:
            return ends[1]
        kc, a, b = chain[min(int(t), len(chain) - 1)][:3]
        return np.asarray(kc.evaluate(float(a + (t - int(t)) * (b - a))), float)

    # the surface's knot lines: across them its derivatives may jump, so every piece stays between two of them
    d = exact = None
    try:
        d = ext.surface_cvs(surf)
        knots = [sorted({float(k) for k in d[name] if lo < k < hi} | {float(lo), float(hi)})
                 for name, (lo, hi) in (("knots_u", dom[0]), ("knots_v", dom[1]))]
        exact = _ruled_cut(d, O, N, size)
    except Exception:
        d, knots = None, [[float(lo), float(hi)] for lo, hi in dom]
    m = 48 * len(chain)
    dense = []                      # [t, [u, v], point, the parameter that is anyone's there (a pole), t it goes on from]
    for t in np.linspace(t0, t1, m + 1):
        hit = onto(guide(t))
        if hit is None:
            return None
        lu, lv = float(np.linalg.norm(hit[3])), float(np.linalg.norm(hit[4]))
        dense.append([float(t), [hit[0], hit[1]], hit[2], 1 if lv <= 1e-6 * lu else 0 if lu <= 1e-6 * lv else None, float(t)])
    if shut():                                          # a closed cut stops where it started
        dense[-1] = [dense[-1][0], list(dense[0][1]), dense[0][2], dense[0][3], dense[-1][0]]
    # a plane that misses a pole by a hair swerves round it (the kernel may give that as a curve of its own):
    # the samples beside one pole are one stop
    slim = []
    for e in dense:
        if e[3] is not None and slim and slim[-1][3] is not None:
            slim[-1][4] = e[0]
            continue
        slim.append(e)
    if slim[-1] is not dense[-1]:
        slim[-1] = [slim[-1][0]] + dense[-1][1:]
    dense, m = slim, len(slim) - 1
    if m < 1:
        return None
    for ax in (0, 1):                                   # a point on the seam is on the side the cut comes from
        if not periodic[ax]:
            continue
        lo, hi = dom[ax]
        seam = [e[3] != ax and min(abs(e[1][ax] - lo), abs(e[1][ax] - hi)) <= 1e-9 * (hi - lo) for e in dense]
        clear = [k for k, e in enumerate(dense) if not seam[k] and e[3] != ax]
        for i, e in enumerate(dense):
            if seam[i]:
                k = max((k for k in clear if k < i), default=min((k for k in clear if k > i), default=None))
                e[1][ax] = lo if k is None or dense[k][1][ax] < 0.5 * (lo + hi) else hi

    def seen(e, nb):
        """A sample's (u, v) as its neighbour sees it: at a pole it comes in along the neighbour's line."""
        uv = list(e[1])
        if e[3] is not None:
            uv[e[3]] = nb[1][e[3]]
        return tuple(uv)

    def crossings(a, b):
        """The knot lines between two neighbouring points (u, v) of the cut: [(share of the way, uv before, uv after, point)]."""
        out = []
        for ax in (0, 1):
            K, (lo, hi) = knots[ax], dom[ax]
            pa, pb, oa, ob = a[ax], b[ax], a[1 - ax], b[1 - ax]
            eps = 1e-9 * (hi - lo)
            if periodic[ax] and abs(pb - pa) > 0.5 * (hi - lo):        # over the seam
                up = pa > pb
                sa, sb = (hi - pa, pb - lo) if up else (pa - lo, hi - pb)
                tot = max(sa + sb, 1e-300)
                cand = [(k, k, ((k - pa) if up else (pa - k)) / tot) for k in K[1:-1] if (pa + eps < k if up else k < pa - eps)]
                cand.append((hi, lo, sa / tot) if up else (lo, hi, sa / tot))
                cand += [(k, k, (sa + ((k - lo) if up else (hi - k))) / tot) for k in K[1:-1] if (k < pb - eps if up else pb + eps < k)]
            else:
                cand = [(k, k, (k - pa) / (pb - pa)) for k in K[1:-1] if min(pa, pb) + eps < k < max(pa, pb) - eps]
            (olo, ohi) = dom[1 - ax]
            for kl, kr, f in cand:
                hit = _on_iso(surf, ax, kl, oa + f * (ob - oa), olo, ohi, O, N, size)
                if hit is None:
                    continue
                o, S = hit
                out.append((f, (kl, o) if ax == 0 else (o, kl), (kr, o) if ax == 0 else (o, kr), S))
        return sorted(out, key=lambda c: c[0])

    def on_knot(uv):
        return {(ax, k) for ax in (0, 1) for k in knots[ax][1:-1] if abs(uv[ax] - k) <= 1e-9 * (dom[ax][1] - dom[ax][0])}

    # the breaks along the cut: its ends, where it goes over a knot line, and the poles it goes through
    # (t it is reached at, uv coming in, uv going on, the point, t it goes on from)
    brk = [(dense[0][0], seen(dense[0], dense[1]), seen(dense[0], dense[1]), dense[0][2], dense[0][4])]
    for i in range(m):
        a, b = dense[i], dense[i + 1]
        ua, ub = seen(a, b), seen(b, a)
        for f, uvl, uvr, S in crossings(ua, ub):
            t = a[4] + f * (b[0] - a[4])
            brk.append((t, uvl, uvr, S, t))
        if i + 1 == m:
            brk.append((b[0], ub, ub, b[2], b[4]))
        elif b[3] is not None or on_knot(ub) - on_knot(ua):     # (a cut that runs along a knot line does not cross it)
            brk.append((b[0], ub, seen(b, dense[i + 2]), b[2], b[4]))
    keep = [brk[0]]
    for c in brk[1:-1]:
        if float(np.linalg.norm(c[3] - keep[-1][3])) > 1e-6 * size and float(np.linalg.norm(c[3] - brk[-1][3])) > 1e-6 * size:
            keep.append(c)
    keep.append(brk[-1])
    Mi = np.linalg.inv(M)
    place = lambda S: (Mi[:3, :3] @ S + Mi[:3, 3])[:2]
    drop = lambda V: (Mi[:3, :3] @ V)[:2]

    def off_cut(q):
        """How far the plane point q (sketch coordinates) is from the cut, across it."""
        Wq = M[:3, :3] @ np.array([q[0], q[1], 0.0]) + M[:3, 3]
        hit = onto(Wq)
        if hit is None:
            return math.inf
        t = np.cross(N, np.cross(hit[3], hit[4]))       # across the cut only: the kernel's closest point is
        dd = Wq - hit[2]                                # a start, and may sit a little along it
        lt = float(t @ t)
        return float(np.linalg.norm(dd - (float(dd @ t) / lt) * t if lt > 0.0 else dd))

    def flat(H):
        """Homogeneous world CVs -> homogeneous CVs in the sketch's plane (x w, y w, w)."""
        w = H[:, 3]
        q = (H[:, :3] / w[:, None]) @ Mi[:3, :3].T + Mi[:3, 3]
        return np.column_stack([q[:, 0] * w, q[:, 1] * w, w])

    at_h = lambda h, x: (lambda q: q[:2] / q[2])(_bezier_part(h, x, x)[0])
    lines = {}                                          # (parameter, value) -> that line of the surface, in pieces
    parts, worst = [], 0.0                              # homogeneous Bezier pieces in the plane, end to end
    for ba, bb in zip(keep[:-1], keep[1:]):
        mid = onto(guide(0.5 * (ba[4] + bb[0])))
        if mid is None:
            return None
        box, span = [], []
        for ax in (0, 1):
            K = knots[ax]
            j = int(np.searchsorted(K, mid[ax], side="right")) - 1
            j = min(max(j, 0), len(K) - 2)
            box += [K[j], K[j + 1]]
            span.append(j)
        ea, eb = (_cut_node(surf, uv, N, box, periodic) for uv in (ba[2], bb[1]))
        Pa, Pb = place(ba[3]), place(bb[3])
        # the closed forms, where the face has one: (the parameter the cut runs along, its pieces)
        forms = [exact] if exact is not None else []
        if d is not None:
            em = _cut_node(surf, (mid[0], mid[1]), N, box, periodic)
            for ax in (0, 1):                           # the cut is a line of the surface (a revolved face cut through its axis)
                c = em[0][ax]                           # (a parameter step as a length: nothing at a pole)
                if max(abs(e[0][ax] - c) * float(np.linalg.norm(e[1][ax])) for e in (ea, eb)) <= CLOSED_TOL * size:
                    key = (ax, round(c / spans[ax], 12))
                    if key not in lines:
                        try:
                            lines[key] = _iso_spans(d, ax, c)
                        except Exception:
                            lines[key] = None
                    if lines[key] is not None:
                        forms.append((1 - ax, lines[key]))
        done = False
        for ax, pieces in forms:
            if len(pieces) != len(knots[ax]) - 1:
                continue
            lo, hi = box[2 * ax], box[2 * ax + 1]
            h = flat(_bezier_part(pieces[span[ax]], (ea[0][ax] - lo) / (hi - lo), (eb[0][ax] - lo) / (hi - lo)))
            off = max(off_cut(at_h(h, x)) for x in (0.25, 0.5, 0.75))
            gap = max(float(np.linalg.norm(at_h(h, 0.0) - Pa)), float(np.linalg.norm(at_h(h, 1.0) - Pb)))
            if max(off, gap * s) <= CLOSED_TOL * size:
                h[0, :2], h[-1, :2] = Pa * h[0, 2], Pb * h[-1, 2]       # (it starts and stops on the cut itself)
                parts.append(h)
                worst = max(worst, off)
                done = True
                break
        if done:
            continue
        count = 1
        while True:
            tt = np.linspace(ba[4], bb[0], count + 1)
            pts = [(ba[2], ba[3])]
            for t in tt[1:-1]:
                hit = onto(guide(t))
                if hit is None:
                    return None
                pts.append(((hit[0], hit[1]), hit[2]))
            pts.append((bb[1], bb[3]))
            nodes = [ea] + [_cut_node(surf, uv, N, box, periodic) for uv, _ in pts[1:-1]] + [eb]
            seg, off = [], 0.0
            for i in range(count):
                Qa, Qb = place(pts[i][1]), place(pts[i + 1][1])
                best = None
                for c in _cut_piece(nodes[i], nodes[i + 1], Qa, Qb, N, drop, spans):
                    e = max(off_cut(_bezier_at(c, x)) for x in (0.25, 0.5, 0.75))
                    if best is None or e < best[0]:
                        best = (e, c)
                if best is None:
                    return None                         # the plane only grazes the face there
                off = max(off, best[0])
                seg.append(best[1])
            if off <= SECTION_TOL * size or count >= 32:
                break
            count *= 2
        worst = max(worst, off)
        parts += [np.column_stack([c, np.ones(len(c))]) for c in seg]
    if not parts or worst > 100.0 * SECTION_TOL * size:  # (the plane grazes the face somewhere: no curve to trust)
        return None
    from . import curvejoin
    deg = max(len(h) - 1 for h in parts)
    cv, w = [], []
    for h in parts:
        h = curvejoin.elevate(h, deg)
        h = h * ((w[-1] if w else 1.0) / h[0, 2])       # (a piece's weights all times one number: the same piece)
        k = 1 if cv else 0
        cv += [(float(q[0] / q[2]), float(q[1] / q[2])) for q in h[k:]]
        w += [float(q[2]) for q in h[k:]]
    top = max(w)
    w = [x / top for x in w]
    return {"cv": cv, "order": deg + 1, "w": None if max(w) - min(w) <= 1e-12 else w, "off": worst}


def _outline_face(obj, F, at, M, size):
    """The outline (silhouette) of the curved face F as the sketch sees it,
    dropped onto the sketch's plane: {"cv", "w", "order", "off"} as
    _cut_face gives a section, or None (the face shows no outline: it does
    not turn away from the sketch's view anywhere, or is seen edge on all
    over). Of several outlines: the one nearest the point `at`.
    The outline is where the face's normal is square to the sketch's
    (g = N . (Su x Sv) = 0). Its points: the sign changes of g on a grid of
    the surface (every knot line a grid line), each found exactly along its
    grid line, walked into chains; chains that go on from one another over
    the surface's seam or through a pole are one. Its pieces: quintics
    through exact points with the dropped outline's own direction and bend
    there (from the surface's derivatives up to the third), halved until
    they are within SECTION_TOL of the outline. A straight outline (a
    cylinder's) is one straight piece. The outline stops at the face's
    edges, and where it is seen end on (a cusp of the outline)."""
    from . import surfeval
    s = unit(obj)
    N = M[:3, 2] / np.linalg.norm(M[:3, 2])
    Mi = np.linalg.inv(M)
    R2, o2 = Mi[:2, :3], Mi[:2, 3]
    try:
        sv = surfeval.Surf(F.surface())
    except Exception:
        return None
    dom = (sv.u_domain, sv.v_domain)
    span = (dom[0][1] - dom[0][0], dom[1][1] - dom[1][0])
    periodic = sv.periodic()
    knots = [sorted({float(k) for k in K if lo < k < hi} | {lo, hi}) for K, (lo, hi) in ((sv.U, dom[0]), (sv.V, dom[1]))]
    cr = np.cross

    def lines(K):
        n = max(1, min(int(math.ceil(48.0 / (len(K) - 1))), 512 // (len(K) - 1)))
        return np.concatenate([np.linspace(a, b, n + 1)[:-1] for a, b in zip(K[:-1], K[1:])] + [[K[-1]]])
    grid = [lines(knots[0]), lines(knots[1])]
    edge = [g.copy() for g in grid]                     # (a pole has no normal: an open rim a little inside)
    for ax in (0, 1):
        if not periodic[ax]:                            # (round a closed surface there is no rim, and an outline
            edge[ax][0] += 1e-7 * span[ax]              # along the seam is found on the seam itself)
            edge[ax][-1] -= 1e-7 * span[ax]

    def ghat(u, v):
        d = sv.at(u, v, 1)
        n = cr(d[(1, 0)], d[(0, 1)])
        ln = np.linalg.norm(n, axis=1)
        return np.divide(n @ N, ln, out=np.zeros(len(ln)), where=ln > 0.0)
    D = sv.grid(edge[0], edge[1], 1)
    n = cr(D[(1, 0)], D[(0, 1)])
    ln = np.linalg.norm(n, axis=2)
    G = np.divide(n @ N, ln, out=np.zeros(ln.shape), where=ln > 0.0)
    G[np.abs(G) <= 1e-11] = 0.0
    if float(np.abs(G).max()) <= 1e-9:
        return None                                     # (seen edge on all over)
    pos = G >= 0.0
    nu, nv = pos.shape

    def roots(fixed_ax, I, J):
        """The zero of g on each grid edge (I, J) -> its next node along the other parameter than fixed_ax."""
        run = 1 - fixed_ax
        a = edge[run][I if run == 0 else J].copy()
        b = edge[run][(I if run == 0 else J) + 1].copy()
        c = edge[fixed_ax][J if run == 0 else I]
        fa, fb = G[I, J].copy(), (G[I + 1, J] if run == 0 else G[I, J + 1]).copy()
        f = (lambda x, k: ghat(x, c[k])) if run == 0 else (lambda x, k: ghat(c[k], x))
        x = np.where(fa == 0.0, a, np.where(fb == 0.0, b, np.nan))
        for _ in range(80):
            k = np.nonzero(np.isnan(x))[0]
            if not len(k):
                break
            m = (a[k] * fb[k] - b[k] * fa[k]) / (fb[k] - fa[k])
            fm = f(m, k)
            done = (fm == 0.0) | (np.abs(b[k] - a[k]) <= 1e-15 * span[run])
            x[k[done]] = m[done]
            flip = fm * fb[k] < 0.0                     # (Illinois: the end that stays counts half)
            a[k], fa[k] = np.where(flip, b[k], a[k]), np.where(flip, fb[k], 0.5 * fa[k])
            b[k], fb[k] = m, fm
        x = np.where(np.isnan(x), 0.5 * (a + b), x)
        return [((float(x[k]), float(c[k])) if run == 0 else (float(c[k]), float(x[k]))) for k in range(len(x))]
    vert = {}                                           # a grid edge with a sign change -> the outline's (u, v) on it
    Ih, Jh = np.nonzero(pos[:-1, :] != pos[1:, :])
    for i, j, uv in zip(Ih.tolist(), Jh.tolist(), roots(1, Ih, Jh)):
        vert[(0, i, j)] = uv
    Iv, Jv = np.nonzero(pos[:, :-1] != pos[:, 1:])
    for i, j, uv in zip(Iv.tolist(), Jv.tolist(), roots(0, Iv, Jv)):
        vert[(1, i, j)] = uv
    if not vert:
        return None
    link = {k: [] for k in vert}
    cells = {}
    for (kind, i, j) in vert:
        for ci, cj in (((i, j), (i, j - 1)) if kind == 0 else ((i, j), (i - 1, j))):
            if 0 <= ci < nu - 1 and 0 <= cj < nv - 1:
                cells.setdefault((ci, cj), []).append((kind, i, j))
    for (ci, cj), es in cells.items():
        if len(es) == 2:
            pairs = [es]
        elif len(es) == 4:                              # a saddle: the middle's sign says which two belong together
            mid = float(ghat(np.array([0.5 * (edge[0][ci] + edge[0][ci + 1])]), np.array([0.5 * (edge[1][cj] + edge[1][cj + 1])]))[0]) >= 0.0
            lo_, le_, hi_, ri_ = (0, ci, cj), (1, ci, cj), (0, ci, cj + 1), (1, ci + 1, cj)
            pairs = [(lo_, le_), (hi_, ri_)] if bool(pos[ci, cj]) != mid else [(lo_, ri_), (hi_, le_)]
        else:
            continue
        for a, b in pairs:
            link[a].append(b)
            link[b].append(a)
    chains, seen = [], set()
    for start in [k for k in sorted(link) if len(link[k]) == 1] + sorted(link):
        if start in seen:
            continue
        ch, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [k for k in link[cur] if k != prev and k not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            ch.append(cur)
        if len(ch) >= 2:
            closed = len(link[start]) == 2 and start in link[cur]
            chains.append([[vert[k] for k in ch] + ([vert[start]] if closed else []), closed])

    def val(u, v, nd):
        d = sv.at(np.array([u]), np.array([v]), nd)
        return {k: a[0] for k, a in d.items()}

    def grad(S):
        su, sv_ = S[(1, 0)], S[(0, 1)]
        return (float(N @ cr(su, sv_)), float(N @ (cr(S[(2, 0)], sv_) + cr(su, S[(1, 1)]))),
                float(N @ (cr(S[(1, 1)], sv_) + cr(su, S[(0, 2)]))))

    def frame(uv, toward=None):
        """(point in the plane, unit direction, curvature vector, how much of the outline's direction the
        sketch sees, world point) at the outline's point uv; on a knot line: as the side `toward` has it."""
        u, v = uv
        if toward is not None:
            for ax in (0, 1):
                x, t = uv[ax], toward[ax]
                if t != x and any(abs(x - k) <= 1e-12 * span[ax] for k in knots[ax]):
                    x += math.copysign(1e-11 * span[ax], t - x)
                    u, v = (x, v) if ax == 0 else (u, x)
        S = val(u, v, 3)
        su, sv_ = S[(1, 0)], S[(0, 1)]
        _, gu, gv = grad(S)
        guu = float(N @ (cr(S[(3, 0)], sv_) + 2.0 * cr(S[(2, 0)], S[(1, 1)]) + cr(su, S[(2, 1)])))
        guv = float(N @ (cr(S[(2, 1)], sv_) + cr(S[(2, 0)], S[(0, 2)]) + cr(su, S[(1, 2)])))
        gvv = float(N @ (cr(S[(1, 2)], sv_) + 2.0 * cr(S[(1, 1)], S[(0, 2)]) + cr(su, S[(0, 3)])))
        du, dv = -gv, gu
        ddu, ddv = -(guv * du + gvv * dv), guu * du + guv * dv
        X1 = su * du + sv_ * dv
        X2 = S[(2, 0)] * du * du + 2.0 * S[(1, 1)] * du * dv + S[(0, 2)] * dv * dv + su * ddu + sv_ * ddv
        q1, q2 = R2 @ X1, R2 @ X2
        l3, l = float(np.linalg.norm(X1)), float(np.linalg.norm(q1))
        if l3 <= 0.0 or l <= 0.0:
            return None
        T = q1 / l
        return [R2 @ S[(0, 0)] + o2, T, (q2 - float(q2 @ T) * T) / (l * l), l * s / l3, S[(0, 0)], (du, dv)]

    def onto(uv, ax):
        """The outline's point beside uv with parameter ax as it is (Newton along the other one)."""
        uv, step = list(uv), math.inf
        for _ in range(20):
            g, gu, gv = grad(val(uv[0], uv[1], 2))
            dd = gv if ax == 0 else gu
            if dd == 0.0:
                return None
            x = min(max(uv[1 - ax] - g / dd, dom[1 - ax][0]), dom[1 - ax][1])
            step, uv[1 - ax] = abs(x - uv[1 - ax]), x
            if step <= 4e-15 * span[1 - ax]:
                break
        return tuple(uv) if step <= 1e-10 * span[1 - ax] else None

    def to_rim(nodes, end):
        """A chain's end on the grid's rim: onto the surface's own rim -- or, at a pole, the pole itself with
        the outline's direction and bend carried there from two points a little before it (nothing is sound
        at a pole itself)."""
        uv = nodes[end]["uv"]
        for ax in (0, 1):
            for side, rim in ((0, dom[ax][0]), (-1, dom[ax][1])):
                if abs(uv[ax] - edge[ax][side]) > 1e-12 * span[ax]:
                    continue
                at_rim = (rim, uv[1]) if ax == 0 else (uv[0], rim)
                S = val(at_rim[0], at_rim[1], 1)
                along, across = (S[(0, 1)], S[(1, 0)]) if ax == 0 else (S[(1, 0)], S[(0, 1)])
                if float(np.linalg.norm(along)) > 1e-6 * float(np.linalg.norm(across)):
                    if uv[ax] != rim:                   # (round a closed surface the end is on the seam already)
                        hit = onto(at_rim, ax)
                        nodes[end]["uv"] = hit if hit is not None else at_rim
                    return nodes
                inward = 1.0 if side == 0 else -1.0
                helpers = [onto((x, uv[1]) if ax == 0 else (uv[0], x), ax)
                           for x in (rim + inward * 2e-3 * span[ax], rim + inward * 1e-3 * span[ax])]
                f2, f1 = (None if h is None else frame(h) for h in helpers)
                if f1 is None or f2 is None:
                    return nodes
                P0 = R2 @ S[(0, 0)] + o2
                if float((P0 - f1[0]) @ f1[1]) < 0.0:   # (both run towards the pole)
                    f1[1] = -f1[1]
                if float(f2[1] @ f1[1]) < 0.0:
                    f2[1] = -f2[1]
                s1, s2 = float(np.linalg.norm(f1[0] - P0)), float(np.linalg.norm(f2[0] - P0))
                h = s2 - s1
                if h <= 0.0:
                    return nodes
                # the direction as a cubic of the way along the outline, through both points with their bends;
                # the pole is at t = s2 / h of the way from the farther one to the nearer
                t = s2 / h
                T0 = (2 * t ** 3 - 3 * t ** 2 + 1) * f2[1] + (t ** 3 - 2 * t ** 2 + t) * h * f2[2] \
                    + (-2 * t ** 3 + 3 * t ** 2) * f1[1] + (t ** 3 - t ** 2) * h * f1[2]
                K0 = ((6 * t ** 2 - 6 * t) * f2[1] + (3 * t ** 2 - 4 * t + 1) * h * f2[2]
                      + (-6 * t ** 2 + 6 * t) * f1[1] + (3 * t ** 2 - 2 * t) * h * f1[2]) / h
                T0 = T0 / float(np.linalg.norm(T0))
                K0 = K0 - float(K0 @ T0) * T0
                keep = [nd for nd in nodes if abs(nd["uv"][ax] - rim) > 2.5e-3 * span[ax]]
                tail = [{"uv": helpers[0]}, {"uv": helpers[1], "pole": 2},
                        {"uv": at_rim, "fr": [P0, T0, K0, 1.0, S[(0, 0)], None], "pole": 1}]
                return keep + tail if end == -1 else tail[::-1] + keep
        return nodes
    runs = []
    for pts, closed in chains:
        nodes = [{"uv": uv} for uv in pts]
        if not closed:
            nodes = to_rim(to_rim(nodes, 0), -1)
        runs.append(nodes)

    # every point's frame; the outline stops where it leaves the face or is seen end on
    def inside(W):
        try:
            return float(F.closest_point(tuple(float(x) for x in W))[1]) <= 1e-6 * size
        except Exception:
            return False
    def last_inside(a, b):
        """The outline's point between a (on the face) and b (off it) where it leaves the face: by halving,
        to within the kernel's own sense of on (1e-7 of the face's size)."""
        ax = 0 if abs(b["uv"][0] - a["uv"][0]) / span[0] >= abs(b["uv"][1] - a["uv"][1]) / span[1] else 1
        if any(periodic[k] and abs(a["uv"][k] - b["uv"][k]) > 0.5 * span[k] for k in (0, 1)) or a.get("pole") or b.get("pole"):
            return None
        lo, hi, best = 0.0, 1.0, None
        for _ in range(30):
            x = 0.5 * (lo + hi)
            uv = onto([a["uv"][k] + x * (b["uv"][k] - a["uv"][k]) for k in (0, 1)], ax)
            fr = None if uv is None else frame(uv)
            if fr is None:
                return best
            try:
                on = float(F.closest_point(tuple(float(v) for v in fr[4]))[1]) <= 1e-7 * size
            except Exception:
                return best
            if on:
                lo, best = x, {"uv": uv, "fr": fr}
            else:
                hi = x
        return best
    parts = []
    for nodes in runs:
        cur, prev = [], None                            # (prev: the point before, when it is off the face)
        for nd in nodes:
            if "fr" not in nd:
                nd["fr"] = frame(nd["uv"])
            seen_ = nd["fr"] is not None and nd["fr"][3] > 2e-2
            if seen_ and inside(nd["fr"][4]):
                if not cur and prev is not None:
                    edge_pt = last_inside(nd, prev)
                    if edge_pt is not None:
                        cur.append(edge_pt)
                cur.append(nd)
                prev = None
            else:
                if cur and seen_:
                    edge_pt = last_inside(cur[-1], nd)
                    if edge_pt is not None:
                        cur.append(edge_pt)
                if cur:
                    parts.append(cur)
                cur, prev = [], nd if seen_ else None
        if cur:
            parts.append(cur)
    parts = [p for p in parts if len(p) >= 2]
    if not parts:
        return None
    # chains that go on from one another (over the seam, through a pole) are one
    near = 1e-7 * size
    tip = lambda p, e: p[e]["fr"][4]
    grown = True
    while grown and len(parts) > 1:
        grown = False
        for i in range(len(parts)):
            for j in range(len(parts)):
                if i == j:
                    continue
                for ei, ej in ((-1, 0), (-1, -1), (0, 0)):
                    if float(np.linalg.norm(tip(parts[i], ei) - tip(parts[j], ej))) <= near:
                        a = parts[i] if ei == -1 else parts[i][::-1]
                        b = parts[j] if ej == 0 else parts[j][::-1]
                        parts = [p for k, p in enumerate(parts) if k not in (i, j)] + [a + b]
                        grown = True
                        break
                if grown:
                    break
            if grown:
                break
    if at is not None:
        at = np.asarray(at, float)
        part = min(parts, key=lambda p: min(float(np.linalg.norm(nd["fr"][4] - at)) for nd in p))
    else:
        part = max(parts, key=len)

    # the direction of each point along the walk (its own: -gv, gu, turned to the next point's side)
    def turned(nd, nxt, sign):
        fr = nd["fr"]
        w = nxt["fr"][0] - fr[0]
        if float(np.linalg.norm(w)) <= 1e-12 * size / s:
            return fr
        if float(w @ fr[1]) * sign < 0.0:
            fr = [fr[0], -fr[1]] + fr[2:]
        return fr
    tol = SECTION_TOL * size

    def off(c, tc, uv):
        """(how far the plane point c is from the outline along the outline's normal, the outline's (u, v) there)."""
        uv, last = list(uv), math.inf
        for _ in range(24):
            S = val(uv[0], uv[1], 2)
            g, gu, gv = grad(S)
            w = R2 @ S[(0, 0)] + o2 - c
            J = np.array([[gu, gv], [float(tc @ (R2 @ S[(1, 0)])), float(tc @ (R2 @ S[(0, 1)]))]])
            try:
                step = np.linalg.solve(J, -np.array([g, float(tc @ w)]))
            except np.linalg.LinAlgError:
                return math.inf, None
            uv = [min(max(uv[k] + step[k], dom[k][0]), dom[k][1]) for k in (0, 1)]
            last = max(abs(step[0]) / span[0], abs(step[1]) / span[1])
            if last <= 1e-14:
                break
        if last > 1e-10:                                # (beside a pole the last digits of a step are noise)
            return math.inf, None
        S = val(uv[0], uv[1], 0)
        return float(np.linalg.norm(R2 @ S[(0, 0)] + o2 - c)) * s, tuple(uv)

    def one_side(a, b):
        """Two neighbours' frames as the piece between them has them (across a knot line they may differ)."""
        out = []
        for nd, ot in ((a, b), (b, a)):
            if nd.get("pole") == 1 or not any(abs(nd["uv"][ax] - k) <= 1e-12 * span[ax] for ax in (0, 1) for k in knots[ax][1:-1]):
                out.append(nd["fr"])
            else:
                out.append(frame(nd["uv"], ot["uv"]) or nd["fr"])
        fa = turned(dict(a, fr=out[0]), dict(b, fr=out[1]), 1.0)
        fb = turned(dict(b, fr=out[1]), dict(a, fr=out[0]), -1.0)
        return fa, fb

    def pieces(a, b, depth):
        fa, fb = one_side(a, b)
        if float(np.linalg.norm(fb[0] - fa[0])) <= 1e-12 * size / s:
            return [], 0.0
        c = _quintic(np.array([fa[0], fb[0]]), np.array([fa[1], fb[1]]), np.array([fa[2], fb[2]]))
        worst, mid = 0.0, None
        if a.get("pole") and b.get("pole"):
            return [c], 0.0
        if any(periodic[k] and abs(a["uv"][k] - b["uv"][k]) > 0.5 * span[k] for k in (0, 1)):
            # (the same place from either side of the seam, but for the last digits)
            return [c], 0.0 if float(np.linalg.norm(fb[0] - fa[0])) * s <= 1e-6 * size else math.inf                             # (the last step to a pole: a thousandth of the surface)
        for x in (0.25, 0.5, 0.75):
            q = _bezier_at(c, x)
            tq = _bezier_at(c, min(x + 1e-4, 1.0)) - _bezier_at(c, max(x - 1e-4, 0.0))
            e, uv = off(q, tq / float(np.linalg.norm(tq)), [a["uv"][k] + x * (b["uv"][k] - a["uv"][k]) for k in (0, 1)])
            worst = max(worst, e)
            if x == 0.5:
                mid = uv
        if worst <= tol or depth >= 8 or mid is None:
            return [c], worst
        m = {"uv": mid, "fr": frame(mid)}
        if m["fr"] is None:
            return [c], worst
        (ca, ea), (cb, eb) = pieces(a, m, depth + 1), pieces(m, b, depth + 1)
        return ca + cb, max(ea, eb)
    # the points pieces start from: the ends, where the walk goes over a knot line, and every few steps between
    def box(a, b):
        m = [0.5 * (a["uv"][k] + b["uv"][k]) for k in (0, 1)]
        return tuple(int(np.searchsorted(knots[k], m[k], side="right")) for k in (0, 1))
    stops = [0]
    for i in range(1, len(part) - 1):
        gap = float(np.linalg.norm(part[i]["fr"][0] - part[stops[-1]]["fr"][0])) * s
        if part[i].get("pole") or any(part[k].get("pole") == 1 for k in (i - 1, i + 1)) or box(part[i - 1], part[i]) != box(part[i], part[i + 1]) \
                or (i - stops[-1] >= 6 and gap > 1e-6 * size):
            stops.append(i)
    stops.append(len(part) - 1)
    P = np.array([part[i]["fr"][0] for i in stops])
    chord = P[-1] - P[0]
    L = float(np.linalg.norm(chord))
    if L > 1e-9 * size / s and len(stops) >= 2:
        d = np.abs(chord[0] * (P[:, 1] - P[0, 1]) - chord[1] * (P[:, 0] - P[0, 0])) / L
        bend = max(float(np.linalg.norm(part[i]["fr"][2])) for i in stops)
        if float(d.max()) * s <= 1e-10 * size and bend * L <= 1e-8:
            return {"cv": [(float(P[0][0]), float(P[0][1])), (float(P[-1][0]), float(P[-1][1]))], "order": 2, "w": None,
                    "off": float(d.max()) * s}
    cvs, worst = [], 0.0
    for i, j in zip(stops[:-1], stops[1:]):
        got, e = pieces(part[i], part[j], 0)
        worst = max(worst, e)
        for c in got:
            cvs += [c[k] for k in range(1 if cvs else 0, 6)]
    if len(cvs) < 6 or worst > 100.0 * tol:
        return None
    if float(np.linalg.norm(cvs[-1] - cvs[0])) * s <= near:
        cvs[-1] = cvs[0]
    return {"cv": [(float(q[0]), float(q[1])) for q in cvs], "order": 6, "w": None, "off": worst}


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
    if kind in ("curve", "pierce", "trace", "section", "silhouette"):
        try:
            return _curve_now(obj, ref) if kind == "curve" else _pierce_now(obj, ref) if kind == "pierce" \
                else _section_now(obj, ref, kind == "silhouette") if kind in ("section", "silhouette") \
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
    if not (same(A, B) or (kind in ("line", "trace", "curve", "section", "silhouette") and same(A, B[::-1]))):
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
                           "trace": "a flat face, a sketch or a flat curve whose plane is not parallel to the sketch",
                           "section": "a curved face that the sketch's plane cuts through (not one it only touches)",
                           "silhouette": "a curved face that turns away from the sketch's view somewhere: one with "
                                         "an outline of its own, beside its edges"}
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
    elif kind in ("curve", "section", "silhouette"):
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


REF_TOL = 1e-6          # of the sketch's size: a reference that moved less is where it was. (Curve points and object
#                         matrices are single precision: what is read back of a sketch solved in double precision
#                         is a few 1e-7 off, and a sketch solved together with another must not find its references
#                         moved by that -- its relations onto them hold only as exactly as they were solved.)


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
        tol = REF_TOL * max(1.0, sk.size())
        if e["t"] in ("curve", "section", "silhouette"):
            changed |= _place_curve(sk, e, now, tol)
            continue
        pts = [(p, q) for p, q in zip(e["p"], now[:len(e["p"])]) if p in sk.points]
        round_ = e["t"] == "circle" and e["c"] in sk.curves
        if any(max(abs(sk.points[p][0] - q[0]), abs(sk.points[p][1] - q[1])) > tol for p, q in pts) \
                or (round_ and abs(sk.curves[e["c"]]["r"] - now[1]) > tol):
            for p, q in pts:                            # (all of it or none: the reference stays one read of its thing)
                sk.points[p] = [float(q[0]), float(q[1])]
            if round_:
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
    if changed or any(max(abs(sk.points[p][0] - q[0]), abs(sk.points[p][1] - q[1])) > tol for p, q in zip(c["p"], now["cv"])):
        for p, q in zip(c["p"], now["cv"]):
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


def _links(objs, sks):
    """The references of each sketch onto another of them, as solve_joint
    wants them: where each referred point is now, and how it moves with the
    other sketch's unknowns -- found by moving each of those a little and
    reading the reference again (exact for what is dropped onto the plane; a
    pierce point's is its slope where the sketches are now)."""
    from . import sketchsolve as ss
    links = []
    for b, (ob, skb) in enumerate(zip(objs, sks)):
        users = [(a, e) for a, ska in enumerate(sks) if a != b for e in ska.refs
                 if e["ref"].get("obj") == ob.name and e["ref"].get("t") != "obj" and not e.get("stale")]
        if not users:
            continue
        cols = ss.columns(skb)
        read = lambda: [_ref_now(objs[a], e["ref"], e["t"], e.get("span")) for a, e in users]
        base = read()
        h = 2e-2 * max(1.0, float(skb.size()))
        slope = {}                                      # (user, point of the reference) -> {column: (du, dv)}

        def tried(col):
            write_splines(ob, skb)
            for k, (now, was) in enumerate(zip(read(), base)):
                if now is None or was is None:
                    continue
                P0, P1 = _now_points(was), _now_points(now)
                if len(P0) != len(P1):
                    continue
                for i, (q0, q1) in enumerate(zip(P0, P1)):
                    d = ((q1[0] - q0[0]) / h, (q1[1] - q0[1]) / h)
                    if max(abs(d[0]), abs(d[1])) > 1e-4:
                        slope.setdefault((k, i), {})[col] = d
        try:
            for rep_pt, col in cols["points"].items():
                group = [q for q, r in cols["of"].items() if r == rep_pt]
                for ax in (0, 1):
                    for q in group:
                        skb.points[q][ax] += h
                    tried(col + ax)
                    for q in group:
                        skb.points[q][ax] -= h
            for cid, col in cols["radii"].items():
                skb.curves[cid]["r"] += h
                tried(col)
                skb.curves[cid]["r"] -= h
        finally:
            write_splines(ob, skb)
        for (k, i), d in slope.items():
            a, e = users[k]
            pts = _now_points(base[k])
            if i < len(e["p"]) and len(e["p"]) >= len(pts) and e["p"][i] in sks[a].points:
                links.append({"a": a, "p": e["p"][i], "b": b, "at": pts[i], "d": d})
    return links


def solve_together(objs, rounds=8):
    """Solve the sketch objects as one system: where one refers to another's
    curves, that reference is no given thing for this solve but follows the
    other sketch, so a relation in the one moves the other as well (a
    profile's length pulls the rail its end sits on). Otherwise -- every
    solve but this one -- a reference is given and only the sketch that
    holds it moves.
    The references are tied to the other sketch's points by their slopes
    where the sketches are (_links), the whole is solved, and where a
    reference is then not where the solve expected it (a pierce point is no
    straight function of the other sketch) that is done again from there.
    Returns {"ok", "solved", "dof", "settled", "rounds", "links", "reports":
    {object name: its report}}."""
    from . import sketchsolve as ss
    objs = [o for k, o in enumerate(objs) if is_sketch(o) and o not in objs[:k]]
    if len(objs) < 2:
        raise SketchError("Solve Together: select two or more sketches")
    for o in objs:
        unit(o)
    sks = [fresh(o) for o in objs]
    out, n_links, settled = None, 0, False
    for k in range(rounds):
        links = _links(objs, sks)
        n_links = max(n_links, len(links))
        if not links and k == 0:
            raise SketchError("Solve Together: none of these sketches refers to another's curves "
                              "(Reference a curve of the other sketch first)")
        out = ss.solve_joint(sks, links)
        for o, sk in zip(objs, sks):
            _finish(o, sk, None)
        # are the references where the solve put them? (place_refs leaves one that is; else: again from there)
        moved = [place_refs(o, sk) for o, sk in zip(objs, sks) if sk.refs]
        if not any(moved) or not out["solved"]:
            settled = not any(moved)
            break
    reports = {}
    for o, sk, r in zip(objs, sks, out["reports"]):    # each on its own again, on the references as they are read
        reports[o.name] = _finish(o, sk, sk.solve()) if settled and out["ok"] else _finish(o, sk, r)
    return {"ok": bool(out["ok"]) and settled and all(r["ok"] for r in reports.values()), "solved": bool(out["solved"]),
            "dof": int(out["dof"]), "settled": settled, "rounds": k + 1, "links": n_links, "reports": reports}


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
        if what == "spline" and k2 is None:             # in the other curve's middle
            uo = sk.nearest_u(other, P0)
            _, T = sk.curve_at(other, uo, 1)
            nT = float(np.linalg.norm(T))
            if nT <= 0.0:
                return None
            u = T / nT
            ko = sk.curvature(other, uo) * (1.0 if float(t @ u) >= 0.0 else -1.0)
        elif what in ("line", "axis", "pair"):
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


def _mid_touch(sk, sp, ot, tol):
    """Does the line, arc or circle `ot` touch the free-form curve sp in its
    middle? {} (at a point the two share), {"u": about where} or None; with
    "kiss": 1 where it is found by the curve's bend (no point on both)."""
    c = sk.curves[ot]
    cr = lambda a, b: float(a[0] * b[1] - a[1] * b[0])
    try:
        p = sk._on_both(sp, ot)
        if p is not None:
            P = sk.pos(p)
            C, T = sk.curve_at(sp, sk.nearest_u(sp, P), 1)
            nT = float(np.linalg.norm(T))
            if nT <= 0.0 or float(np.linalg.norm(C - P)) > tol:
                return None
            if c["t"] == "line":
                A, B = sk._seg(ot)
                return {} if abs(cr(B - A, T)) / nT <= tol else None
            return {} if abs(float((sk.pos(c["c"]) - P) @ T)) / nT <= tol else None
        b = sk.basis(sp)

        def touches(u, along=False):
            if u is None or (not b.cyclic and not b.t0 < u < b.t1):
                return False
            C, T = sk.curve_at(sp, u, 1)
            nT = float(np.linalg.norm(T))
            if c["t"] == "line":
                A, B = sk._seg(ot)
                d = B - A
                L = float(np.linalg.norm(d))
                return L > tol and abs(cr(d, C - A)) / L <= tol and -tol / L <= float((C - A) @ d) / L ** 2 <= 1.0 + tol / L \
                    and (not along or (nT > 0.0 and abs(cr(d, T)) / nT <= tol))
            w = C - sk.pos(c["c"])
            return abs(float(np.linalg.norm(w)) - c["r"]) <= tol and (c["t"] != "arc" or _on_arc(sk, ot, C, tol)) \
                and (not along or (nT > 0.0 and abs(float(w @ T)) / nT <= tol))
        # bent alike there as well (a line through the curve's inflection, the curve's own circle of curvature):
        # looked for by the bend, since such a place is no single place the two run side by side at
        got = sk._bend_u(sp, ot)
        if got is not None and touches(got[0], along=True):
            return {"u": float(got[0]), "kiss": 1}
        u = sk._mid_u(sp, ot)
        return {"u": float(u)} if touches(u) else None
    except SketchError:
        return None


def _mid_bend(sk, sp, ot, more, tol):
    """Is the line, arc or circle `ot`, which touches the free-form curve sp
    in its middle (more: _mid_touch's answer), bent like the curve there as
    well: the curve without curvature where the line touches it, the circle
    the curve's circle of curvature?"""
    try:
        c = sk.curves[ot]
        u = more["u"] if "u" in more else sk.nearest_u(sp, sk.pos(sk._on_both(sp, ot)))
        C, T = sk.curve_at(sp, u, 1)
        reach = float(np.ptp(sk._cvs(sp), axis=0).max())
        if c["t"] == "line":
            A, B = sk._seg(ot)
            want, reach = 0.0, min(reach, float(np.linalg.norm(B - A)))
        else:
            w = sk.pos(c["c"]) - C
            want, reach = math.copysign(1.0 / c["r"], T[0] * w[1] - T[1] * w[0]), min(reach, c["r"])
        return abs(sk.curvature(sp, u) - want) * reach * reach <= tol
    except (SketchError, TypeError):
        return False


def _mid_touch_curves(sk, a, b, tol):
    """Do the free-form curves a and b touch in their middles? {} (at a
    point the two share), {"u": about where on a} or None; with "kiss": 1
    where they also have one curvature there."""
    try:
        Pa, Pb = sk._cvs(a), sk._cvs(b)
        if bool(np.any(Pa.min(axis=0) > Pb.max(axis=0) + tol)) or bool(np.any(Pb.min(axis=0) > Pa.max(axis=0) + tol)):
            return None                                 # (their CVs' boxes are apart)
        p = sk._on_both(a, b)
        if p is not None:
            P = sk.pos(p)
            (Ca, Ta), (Cb, Tb) = (sk.curve_at(c, sk.nearest_u(c, P), 1) for c in (a, b))
            na, nb = float(np.linalg.norm(Ta)), float(np.linalg.norm(Tb))
            if min(na, nb) <= 0.0 or max(float(np.linalg.norm(Ca - P)), float(np.linalg.norm(Cb - P))) > tol:
                return None
            reach = min(float(np.ptp(Pa, axis=0).max()), float(np.ptp(Pb, axis=0).max()))
            if abs(float(Ta[0] * Tb[1] - Ta[1] * Tb[0])) / (na * nb) * reach > tol:
                return None
            sg = 1.0 if float(Ta @ Tb) >= 0.0 else -1.0
            ka, kb = sk.curvature(a, sk.nearest_u(a, P)), sk.curvature(b, sk.nearest_u(b, P))
            return {"kiss": 1} if abs(ka - sg * kb) * reach * reach <= tol else {}
        reach = min(float(np.ptp(Pa, axis=0).max()), float(np.ptp(Pb, axis=0).max()))

        def inside(pairs):
            return all(sk.basis(c).cyclic or sk.basis(c).t0 < t < sk.basis(c).t1 for c, t in pairs)
        # kissing curves first: where two curves kiss, the places they run side by side are no single ones
        got = sk._kiss_u(a, b)
        if got is not None and inside(((a, got[0]), (b, got[1]))):
            (Ca, Ta), (Cb, Tb) = sk.curve_at(a, got[0], 1), sk.curve_at(b, got[1], 1)
            na, nb = float(np.linalg.norm(Ta)), float(np.linalg.norm(Tb))
            if float(np.linalg.norm(Ca - Cb)) <= tol and min(na, nb) > 0.0 \
                    and abs(float(Ta[0] * Tb[1] - Ta[1] * Tb[0])) / (na * nb) * reach <= tol:
                return {"u": float(got[0]), "kiss": 1}
        pair = sk._mid_pair(a, b)
        if pair is None or pair[2] > tol or not inside(((a, pair[0]), (b, pair[1]))):
            return None
        return {"u": float(pair[0])}
    except SketchError:
        return None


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
                # a free-form curve's end on a line, an arc, another curve's end or its middle: G1, G2
                both = ca["t"] == cb["t"]
                hits = False
                for n_, (sp, ot) in enumerate(((a, b), (b, a)) if both else ((a, b),) if ca["t"] == "spline" else ((b, a),)):
                    for k, k2 in (sk._touch(sp, ot) if sk.has_ends(sp) else []):
                        hits = True
                        if n_ and k2 is not None:
                            continue                    # (two ends: that joint was looked at from the other curve)
                        kind = _end_continuity(sk, sp, k, ot, k2, tol)
                        if kind:
                            add(kind, sp, ot, end=[k] + ([k2] if k2 is not None else []))
                if not hits:
                    # a line, an arc, a circle or another free-form curve touching the curve in its middle,
                    # and bent like it there or not
                    more = _mid_touch_curves(sk, a, b, tol) if both else _mid_touch(sk, sp, ot, tol)
                    if more is not None:
                        pair = (a, b) if both else (sp, ot)
                        bent = more.pop("kiss", 0) or (not both and _mid_bend(sk, sp, ot, more, tol))
                        n_made = len(made)
                        if bent:
                            add("curvature", *pair, mid=1, **more)
                        if len(made) == n_made:
                            add("tangent", *pair, mid=1, **more)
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
