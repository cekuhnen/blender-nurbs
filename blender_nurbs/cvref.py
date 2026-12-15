"""The picked reference of Nudge CVs (Alias' Transform CV, PROJ / PARA): CVs
move along a hull line, an edge, a curve or an axis, or in a plane, instead of
along their own normal or a world axis.

    PARA    each CV keeps its distance from the reference: it moves parallel to
            it (along a curve's tangent at the point nearest the CV)
    PROJ    each CV goes onto the reference first and then runs along it

A reference is what was there when it was picked (world space); it does not
follow later changes.

    {"kind": "LINE",  "o", "d", "label"}        an endless line
    {"kind": "CURVE", "W" (n, 3), "s", "T", "closed", "label"}
                                                a curve (samples, their arc lengths and
                                                tangents), run on straight past its ends
    {"kind": "PLANE", "o", "d" (normal), "label"}
"""

import numpy as np

HULL_PX = 7.0               # a hull leg this near the mouse is meant before what lies behind it
CURRENT = {}                # the reference in use (kept between runs, dropped with the file)


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def line(o, d, label="Line"):
    d = _unit(d)
    if not np.linalg.norm(d) > 0.5:
        return None
    return {"kind": "LINE", "o": np.asarray(o, float), "d": d, "label": label}


def plane(o, n, label="Plane"):
    r = line(o, n, label)
    return None if r is None else dict(r, kind="PLANE")


def curve(W, label="Curve"):
    """A curve by its samples W; a straight one becomes a line."""
    W = np.asarray(W, float)
    L = np.linalg.norm(np.diff(W, axis=0), axis=1)
    W = W[np.concatenate([[True], L > 1e-12 * max(float(L.sum()), 1e-300)])]
    if len(W) < 2:
        return None
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1))])
    u = _unit(W[-1] - W[0])
    v = W - W[0]
    if np.linalg.norm(W[-1] - W[0]) > 1e-9 * s[-1] \
            and np.linalg.norm(v - np.outer(v @ u, u), axis=1).max() <= 1e-6 * s[-1]:
        return line(W[0], u, label)
    closed = bool(np.linalg.norm(W[0] - W[-1]) <= 1e-9 * s[-1])
    E = np.diff(W, axis=0) / np.diff(s)[:, None]
    h = np.diff(s)
    T = np.empty_like(W)                            # parabola tangents: each side weighed by the other's length
    T[1:-1] = (E[:-1] * h[1:, None] + E[1:] * h[:-1, None]) / (h[:-1] + h[1:])[:, None]
    if closed:
        T[0] = T[-1] = (E[-1] * h[0] + E[0] * h[-1]) / (h[0] + h[-1])
    else:
        T[0], T[-1] = 2 * E[0] - T[1], 2 * E[-1] - T[-2]
    T /= np.linalg.norm(T, axis=1, keepdims=True).clip(1e-300)
    return {"kind": "CURVE", "W": W, "s": s, "T": T, "closed": closed, "label": label}


def from_element(el):
    """The reference a snap element (snapframes.element) stands for, or None."""
    if el is None:
        return None
    where = f"{el['label']} of {el['obj']}" if el.get("obj") else el["label"]
    if el.get("src") is not None and str(el["src"][1]).startswith("S"):     # a curve object: its name will do
        where = el["obj"] or el["src"][0]
    if el["type"] in ("LINE", "AXIS"):
        return line(el["o"], el["d"], where)
    if el["type"] == "PLANE":
        return plane(el["o"], el["d"], where)
    src = el.get("src")
    if src is not None and str(src[1])[:1] in ("E", "S", "U", "V"):     # on an edge or curve, its middle or end: all of it
        import bpy
        from . import features, geom
        try:
            got = curve(geom.sample_curve(features.input_curve(bpy.data.objects[src[0]], src[1]), 2000), where)
            if got is not None:
                return got
        except Exception:
            pass                                    # the snap's own samples then
    W = next((g for g, style in el.get("glyph") or [] if style == "main" and len(g) > 2), None)
    if W is not None and el["label"] in ("Edge", "On Curve"):
        return curve(W, where)
    if el.get("hint") is not None:                  # an edge's middle: the edge
        return line(el["P"], el["hint"], where)
    return None


def hull_leg(view, mouse, X, legs, px=HULL_PX):
    """The hull leg (pair of CV indices) under the mouse, or None."""
    if not len(legs):
        return None
    xy, _, ok = view.project(X)
    I = np.asarray(legs, int)
    a, b = xy[I[:, 0]], xy[I[:, 1]]
    d = b - a
    s = np.clip(((mouse - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-18), 0.0, 1.0)
    dist = np.linalg.norm(a + s[:, None] * d - mouse, axis=1)
    dist[~(ok[I[:, 0]] & ok[I[:, 1]])] = np.inf
    dist[np.linalg.norm(X[I[:, 0]] - X[I[:, 1]], axis=1) <= 1e-12] = np.inf
    j = int(np.argmin(dist))
    return tuple(int(k) for k in I[j]) if dist[j] <= px else None


# --------------------------------------------------------------------------
# Moves
# --------------------------------------------------------------------------

def _at(ref, t):
    """(point, tangent) of a CURVE at arc length t (cubic between the samples):
    round a closed one, straight on past the ends of an open one."""
    W, s, T = ref["W"], ref["s"], ref["T"]
    if ref["closed"]:
        t = t % s[-1]
    elif t <= 0.0 or t >= s[-1]:
        i = 0 if t <= 0.0 else -1
        return W[i] + (t - s[i]) * T[i], T[i]
    i = int(np.clip(np.searchsorted(s, t, side="right") - 1, 0, len(W) - 2))
    h = s[i + 1] - s[i]
    u = (t - s[i]) / h
    p = (1 + 2 * u) * (1 - u) ** 2 * W[i] + u * u * (3 - 2 * u) * W[i + 1] \
        + h * (u * (1 - u) ** 2 * T[i] - u * u * (1 - u) * T[i + 1])
    d = 6 * u * (1 - u) / h * (W[i + 1] - W[i]) + (1 - u) * (1 - 3 * u) * T[i] + u * (3 * u - 2) * T[i + 1]
    return p, _unit(d)


def _arc(ref, x):
    """Arc length of the CURVE's point nearest x (past an end: on its straight run)."""
    W, s, T = ref["W"], ref["s"], ref["T"]
    j = int(np.argmin(np.linalg.norm(W - x, axis=1)))
    if not ref["closed"]:
        for i, side in ((0, -1.0), (-1, 1.0)):
            over = float((x - W[i]) @ T[i])
            if side * over > 0 and np.linalg.norm(x - W[i] - over * T[i]) <= np.linalg.norm(x - W[j]):
                return float(s[i] + over)
    # between the samples on both sides of the nearest one the distance has one minimum
    n = len(W) - 1
    lo = s[j] - (s[j] - s[j - 1] if j else s[n] - s[n - 1])
    hi = s[j] + (s[j + 1] - s[j] if j < n else s[1] - s[0])
    if not ref["closed"]:
        lo, hi = max(lo, 0.0), min(hi, s[-1])

    def ahead(t):
        p, d = _at(ref, t)
        return float((x - p) @ d)
    if ahead(lo) <= 0.0 or ahead(hi) >= 0.0:
        return float(s[j])
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ahead(mid) > 0.0 else (lo, mid)
    return 0.5 * (lo + hi)


def foot(ref, x):
    """(the reference's point nearest x, its direction there: a plane's normal)."""
    x = np.asarray(x, float)
    if ref["kind"] == "CURVE":
        return _at(ref, _arc(ref, x))
    h = float((x - ref["o"]) @ ref["d"])
    if ref["kind"] == "PLANE":
        return x - h * ref["d"], ref["d"]
    return ref["o"] + h * ref["d"], ref["d"]


def slide(ref, x, amount, project):
    """x moved by amount along a LINE or CURVE (a PLANE: not moved along it)."""
    x = np.asarray(x, float)
    if ref["kind"] == "PLANE":
        return foot(ref, x)[0] if project else x
    if ref["kind"] == "CURVE" and project:
        return _at(ref, _arc(ref, x) + amount)[0]
    p, d = foot(ref, x)
    return (p if project else x) + amount * d


def in_plane(ref, x, move, project):
    """x moved by the part of move that lies in the PLANE."""
    x, move = np.asarray(x, float), np.asarray(move, float)
    return (foot(ref, x)[0] if project else x) + move - float(move @ ref["d"]) * ref["d"]


def plane_axes(ref, right, up):
    """Two unit axes in the PLANE, as near the view's right and up as it lets."""
    n = ref["d"]
    r, u = (np.asarray(v, float) - float(np.dot(v, n)) * n for v in (right, up))
    if np.linalg.norm(r) >= np.linalg.norm(u):
        r = _unit(r)
        c = np.cross(n, r)
        u = c if float(c @ u) >= 0 else -c
    else:
        u = _unit(u)
        c = np.cross(u, n)
        r = c if float(c @ r) >= 0 else -c
    return r, u


def drawing(ref, X):
    """World polylines that show the reference beside the CVs X."""
    X = np.asarray(X, float)
    size = float(np.linalg.norm(np.ptp(X, axis=0))) or 1.0
    if ref["kind"] == "CURVE":
        return [ref["W"][::max(1, len(ref["W"]) // 200)]] + [ref["W"][-2:]]
    p, d = foot(ref, X.mean(axis=0))
    if ref["kind"] == "LINE":
        return [np.array([p - size * d, p + size * d])]
    a = _unit(np.cross(d, (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0)))
    b = np.cross(d, a)
    c = [p + 0.6 * size * (u * a + v * b) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
    return [np.array(c), np.array([p, p + 0.15 * size * d])]
