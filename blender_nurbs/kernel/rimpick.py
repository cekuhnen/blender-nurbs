"""Whole rims among an edge fillet's picks, found again as rims.

A step finds its edges again by a stored point on each. Round the rim of a cut
through a body of many tangent patches (SubD to BREP) that is not enough: the
rim is split wherever the cut crosses a seam between two patches, so moving the
cut gives it more or fewer edges. The stored points then leave edges out, or
take a seam that happens to pass nearer (Blend Files/FILLET BREAD.blend: 14
edges picked, 16 after the cutting curve moved up). Picks that were one whole
smooth outline of a face are therefore kept as that (`rims_among`) and matched
to a whole outline (`nearest_rim`), however many edges it has by then.

Only smooth outlines, split at seams alone: the four edges round a box's top
meet at corners, are the user's choice one by one, and keep matching one by one.
"""

import numpy as np

JOINT_DEG = 5.0         # edges of a rim meet at less than this: a seam's crossing, no corner
SHARP_DEG = 1.0         # (worker.TANGENT_DEG) faces meeting at less: a seam, nothing to fillet
N_RIM = 96              # points kept along a rim


def _points(e, n):
    t0, t1 = e.parameter_range()
    return np.array([e.point_at(t0 + (t1 - t0) * i / (n - 1)) for i in range(n)], float)


def _unit(v):
    return v / (float(np.linalg.norm(v)) or 1.0)


def _resample(P, n):
    """n points evenly along the closed polyline P (its first point not repeated)."""
    Q = np.vstack([P, P[:1]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, Q[:, k]) for k in range(3)], axis=1)


def _dist(P, Q):
    """Distance of each point of P to the closed polyline Q (both short)."""
    a, ab = Q, np.roll(Q, -1, axis=0) - Q
    den = np.maximum((ab * ab).sum(axis=1), 1e-300)
    out = np.empty(len(P))
    for i in range(0, len(P), 16):                    # (16 points at a time: memory 16 x len(Q), whatever P is)
        p = P[i:i + 16, None, :]
        t = np.clip(((p - a) * ab).sum(axis=2) / den, 0.0, 1.0)
        out[i:i + 16] = np.linalg.norm(a + t[..., None] * ab - p, axis=2).min(axis=1)
    return out


class Outline:
    """One closed outline of a face: ids (edge indices in order), pts (N_RIM
    points evenly round it), turn (degrees at its sharpest joint)."""

    def __init__(self, ids, pts, turn):
        self.ids, self.pts, self.turn = ids, pts, turn


def _outline(edges, ids):
    """The Outline of the edges ids (in order round it), or None when they do not close."""
    n = max(9, 2 * N_RIM // len(ids) + 1)
    run = [_points(edges[i], n) for i in ids]
    size = max(float(np.ptp(np.vstack(run), axis=0).max()), 1e-300)
    if len(run) > 1:                       # each edge the way round the outline
        a, b = run[0], run[1]
        if min(np.linalg.norm(a[0] - b[0]), np.linalg.norm(a[0] - b[-1])) < \
                min(np.linalg.norm(a[-1] - b[0]), np.linalg.norm(a[-1] - b[-1])):
            run[0] = a[::-1]
        for k in range(1, len(run)):
            end = run[k - 1][-1]
            if np.linalg.norm(run[k][-1] - end) < np.linalg.norm(run[k][0] - end):
                run[k] = run[k][::-1]
    turn = 0.0
    for k, P in enumerate(run):
        Q = run[(k + 1) % len(run)]
        if np.linalg.norm(Q[0] - P[-1]) > 1e-3 * size:
            return None
        # the directions at the joint itself: a chord over a step h leans by about h / 2R, so
        # the two nearest steps give the end's own (2nd order)
        u = _unit(1.5 * (P[-1] - P[-2]) - 0.5 * (P[-2] - P[-3]))
        v = _unit(1.5 * (Q[1] - Q[0]) - 0.5 * (Q[2] - Q[1]))
        turn = max(turn, float(np.degrees(np.arccos(np.clip(u @ v, -1.0, 1.0)))))
    return Outline(list(ids), _resample(np.vstack([P[:-1] for P in run]), N_RIM), turn)


def outlines(b, edges=None):
    """Every outline of b's faces that a fillet could run round: each edge of
    it between two faces and in it once."""
    edges = b.edges() if edges is None else edges
    where = {}
    for i, e in enumerate(edges):          # (an edge's bounding box finds it among the body's)
        where.setdefault(_box_key(e), []).append(i)
    out, seen = [], set()
    for f in b.faces():
        for loop in f.boundary_loops():
            ids = []
            for e, _ in loop:
                i = next((i for i in where.get(_box_key(e), ()) if edges[i] == e), None)
                if i is None or len(edges[i].faces()) != 2:
                    ids = None
                    break
                ids.append(i)
            if not ids or len(set(ids)) != len(ids) or frozenset(ids) in seen:
                continue
            seen.add(frozenset(ids))
            o = _outline(edges, ids)
            if o is not None:
                out.append(o)
    return out


def _box_key(e):
    return tuple(tuple(float(x) for x in v) for v in e.bounding_box())


def rims_among(b, edges, picked, found=None):
    """[{"picks": positions in `picked`, "pts": points round it}] for each whole
    smooth outline of a face among the edges picked (indices)."""
    at = {}
    for n, i in enumerate(picked):
        at.setdefault(i, []).append(n)
    out, used = [], set()
    for o in sorted(outlines(b, edges) if found is None else found, key=lambda o: -len(o.ids)):
        if o.turn < JOINT_DEG and all(i in at for i in o.ids) and not used & set(o.ids):
            used |= set(o.ids)
            out.append({"picks": sorted(n for i in o.ids for n in at[i]),
                        "pts": [[float(x) for x in p] for p in o.pts]})
    return out


def _bend(sm, e, n=3):
    """The largest angle (degrees) between e's two faces at n points along it."""
    worst = 0.0
    for p in _points(e, n + 2)[1:-1]:
        N = []
        for f in e.faces()[:2]:
            _, uvs, _ = sm.surface_closest_point(f.surface(), tuple(float(x) for x in p))
            uv = uvs[0]
            N.append(_unit(np.array(f.outward_normal_at_uv(*((uv.x, uv.y) if hasattr(uv, "x") else uv)), float)))
        worst = max(worst, float(np.degrees(np.arccos(np.clip(N[0] @ N[1], -1.0, 1.0)))))
    return worst


def _sharp(sm, edges, o):
    """Is there a corner between the faces along most of o? (A patch's own outline is mostly seams.)"""
    L = [float(np.linalg.norm(np.diff(_points(edges[i], 9), axis=0), axis=1).sum()) for i in o.ids]
    return sum(l for i, l in zip(o.ids, L) if _bend(sm, edges[i]) >= SHARP_DEG) > 0.5 * sum(L)


def nearest_rim(sm, edges, found, pts):
    """(Outline, its distance, the next one's distance) nearest to the rim that
    ran through pts: the mean distance both ways, so a short outline near one
    end of the rim does not win. sm: the kernel. None when there is none."""
    P = np.array(pts, float)
    got = sorted(((0.5 * float(_dist(P, o.pts).mean() + _dist(o.pts, P).mean()), k) for k, o in enumerate(found)))
    hit = []
    for d, k in got:
        if _sharp(sm, edges, found[k]):
            hit.append((d, found[k]))
            if len(hit) == 2:
                break
    if not hit:
        return None
    return hit[0][1], hit[0][0], hit[1][0] if len(hit) > 1 else float("inf")


def follow(sm, b, edges, rims, took, far, size):
    """The edges (indices) for picks that took `took` one by one, the picks of
    each kept rim replaced by the whole outline it has become; far (what each
    pick was off by, [nearest, next] / size) is put right for them."""
    found = outlines(b, edges) if rims else []
    out = list(took)
    for rim in rims or []:
        hit = nearest_rim(sm, edges, found, rim["pts"])
        if hit is None:
            continue
        o, d, nxt = hit
        mine = {n for n in rim["picks"] if n < len(took)}
        if {took[n] for n in mine} != set(o.ids):
            out = [None if n in mine else i for n, i in enumerate(out)] + o.ids
        # a rim that moved far is no doubt by itself (steps.doubtful): only another one about as near is
        off = d / size if nxt < 2.0 * d else 0.0
        for n in mine:
            far[n] = [off, nxt / size]
    return list(dict.fromkeys(i for i in out if i is not None))


def rims_in_result(b, face_points, picks):
    """[{"picks", "pts"}] as rims_among gives, told from a fillet's result b: for
    a step made before its rims were kept. face_points: a point in each fillet
    face. Fillet faces closing a ring round one face rounded a whole rim, and
    the picks nearest to them were its edges. (The points are the rail's, about
    a radius beside the old edge: near enough to tell rims apart.)"""
    faces, edges = b.faces(), b.edges()
    at = lambda q, pool: min(pool, key=lambda k: faces[k].closest_point(tuple(float(x) for x in q))[1])
    mine = sorted({at(q, range(len(faces))) for q in face_points})
    if not mine:
        return []
    of_pick = [at(q, mine) for q in picks]
    out, used = [], set()
    for o in sorted(outlines(b, edges), key=lambda o: -len(o.ids)):
        if o.turn >= JOINT_DEG:
            continue
        ring, beside = set(), []          # the fillet faces along it, the face they ring
        for i in o.ids:
            fs = edges[i].faces()
            on = [next((k for k in mine if faces[k] == f), None) for f in fs]
            if sum(k is not None for k in on) != 1:
                break
            ring.add(next(k for k in on if k is not None))
            beside.append(fs[on.index(None)])
        else:
            n = [j for j, k in enumerate(of_pick) if k in ring]
            # (a ring between two faces has a rail round each: one of them is enough)
            if n and not ring & used and all(f == beside[0] for f in beside):
                used |= ring
                out.append({"picks": n, "pts": [[float(x) for x in p] for p in o.pts]})
    return out
