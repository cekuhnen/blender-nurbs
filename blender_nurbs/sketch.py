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
make and what Extrude, Revolve and the rest read.

Lengths in the record are sketch units. A uniform object scale multiplies
what a dimension shows (unit()); a non-uniform scale is refused.

No module-level state: nothing to flush when a file is opened."""

import json
import math

import numpy as np

from .sketchsolve import Sketch, SketchError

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
    todo, used, out = sorted(sk.curves), set(), []
    for cid in todo:
        if cid in used:
            continue
        used.add(cid)
        if sk.curves[cid]["t"] == "circle":
            out.append({"kind": "circle", "curves": [[cid, 0]], "cyclic": True})
            continue
        chain = [[cid, 0]]
        head, tail = ends(cid)
        while tail != head:
            nxt = next((k for k in todo if k not in used and sk.curves[k]["t"] != "circle" and tail in ends(k)), None)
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
    "weights", "order", "cyclic", "endpoint", "bezier"}."""
    out = []
    for sp in sk.splines:
        if sp["kind"] == "circle":
            c = sk.curves[sp["curves"][0][0]]
            (x, y), r = sk.pos(c["c"]), c["r"]
            pts = [(x, y - r), (x - r, y - r), (x - r, y), (x - r, y + r), (x, y + r), (x + r, y + r), (x + r, y),
                   (x + r, y - r)]
            out.append({"points": pts, "weights": [1, W45] * 4, "order": 3, "cyclic": True, "endpoint": True,
                        "bezier": True})
            continue
        pts, w = [], []
        for k, (cid, rev) in enumerate(sp["curves"]):
            c = sk.curves[cid]
            if c["t"] == "line":
                a, b = (tuple(sk.pos(p)) for p in (c["p"][::-1] if rev else c["p"]))
                P, W = ([a, b], [1.0, 1.0]) if sp["kind"] == "poly" else \
                    ([a, (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])), b], [1.0, 1.0, 1.0])
            else:
                C, S, E = sk.pos(c["c"]), sk.pos(c["s"]), sk.pos(c["e"])
                a0, sw = math.atan2(S[1] - C[1], S[0] - C[0]), sk.sweep(cid)
                P, W = _arc_cvs(C, c["r"], a0 + sw, -sw) if rev else _arc_cvs(C, c["r"], a0, sw)
                P[0], P[-1] = (tuple(E), tuple(S)) if rev else (tuple(S), tuple(E))     # the joined ends exactly
            pts += P[1:] if k else P
            w += W[1:] if k else W
        if sp["cyclic"]:
            pts, w = pts[:-1], w[:-1]
        poly = sp["kind"] == "poly"
        out.append({"points": pts, "weights": w, "order": 2 if poly else 3, "cyclic": bool(sp["cyclic"]),
                    "endpoint": not (poly and sp["cyclic"]), "bezier": not poly})
    return out


def write_splines(obj, sk):
    """The object's splines from the sketch (points in place while the shape
    of every spline is unchanged, else all rebuilt in the layout's order)."""
    if sk.splines is None:
        sk.splines = layout(sk)
    want = specs(sk)
    cu = obj.data
    same = len(cu.splines) == len(want) and all(
        s.type == 'NURBS' and len(s.points) == len(w["points"]) and s.order_u == w["order"]
        and bool(s.use_cyclic_u) == w["cyclic"] for s, w in zip(cu.splines, want))
    if not same:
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
    sk = load(obj)
    return _finish(obj, sk, sk.solve())


def set_value(obj, rid, value):
    """Give a dimension a new value (a length as the world shows it, an angle
    in degrees) and solve."""
    sk = load(obj)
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
    sk = load(obj)
    local = {p: (Mi[:3, :3] @ np.asarray(w, float) + Mi[:3, 3])[:2] for p, w in (points or {}).items()}
    return _finish(obj, sk, sk.drag(local, {c: r / u for c, r in (radii or {}).items()}))
