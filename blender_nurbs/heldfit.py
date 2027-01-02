"""Rebuild with held edges: an untrimmed surface refitted to chosen degrees
and evenly spaced spans, its four edges kept as they are (G0), with their
tangent planes (G1) or their curvature too (G2).

The fit is merge.py's: the end CV rows of a held side come from the source's
own cross derivatives there, so the refit keeps whatever continuity the source
had with its neighbours. It runs in the source's own parameters (the
derivatives belong to them); Rebuild Surface with every edge free uses
chord-length parameters instead (sweeps.rebuild_surface_text).

A loft's parameters along its sides are often chord lengths, and an edge
sampled by length is no spline of the edge's own degree: refitted on the very
spans of the edge it missed G1 by 0.2 degrees. So rebuild() takes the sides'
curves as well, and tries the source run by them too (_by_sides).

Used by Rebuild Surface (Edges) and Loft (Rebuild)."""

import numpy as np

from . import geom, merge, store

LEVEL = {"FREE": -1, "G0": 0, "G1": 1, "G2": 2, "G3": 2}       # (no G3 hold: curvature is kept)
NAME = {-1: "Free", 0: "G0", 1: "G1", 2: "G2"}
DEFAULT_TOL_REL = 1e-4


def levels(cont):
    """{side: -1..2} from one name for all sides or {side: name}."""
    if not isinstance(cont, dict):
        cont = {s: cont for s in merge.SIDES}
    return {s: LEVEL[str(cont.get(s, "FREE")).upper()] for s in merge.SIDES}


def source_net(surf):
    """The surface as a clamped homogeneous net on 0..1 (a periodic one opened at its seam)."""
    from . import isodetach as iso
    H, Ku, Kv, pu, pv, _ = iso.net(surf)
    H, Ku = iso.clamp(H, Ku, pu, 1e-9 * (Ku[-1] - Ku[0]))
    T, Kv = iso.clamp(H.transpose(1, 0, 2), Kv, pv, 1e-9 * (Kv[-1] - Kv[0]))
    return {"P": T.transpose(1, 0, 2), "Uu": merge._norm_knots(Ku), "Uv": merge._norm_knots(Kv), "pu": pu, "pv": pv}


def _curve_net(curve):
    """A kernel curve as a net constant in u (its parameters, 0..1, along v)."""
    _, ext = store._k()
    d = ext.curve_cvs(curve)
    P = np.array(d["points"], float)
    w = np.array(d["weights"], float) if d.get("weights") else np.ones(len(P))
    H = np.c_[P * w[:, None], w]
    return {"P": np.stack([H, H]), "Uu": np.array([0.0, 0.0, 1.0, 1.0]), "Uv": merge._norm_knots(d["knots"]),
            "pu": 1, "pv": int(d["degree"])}


SKEW_MAX = 0.15          # the two sides' parameters may part this far (share of the side) across the surface


def _edge_map(src, ref, u, curve, size):
    """v -> (phi, phi', phi''): the source's v at which its edge u = 0 / 1
    passes the side's curve, the curve run evenly in its own parameter over
    the stretch the edge covers. None when the edge does not follow it."""
    cn = _curve_net(curve)
    at = lambda ts, k=0: merge.eval_d(cn, [0.0], np.asarray(ts, float), 0, k)[0]
    row = lambda vs, k=0: ref([u], vs, 0, k)[0]
    dense = np.linspace(0.0, 1.0, 513)
    Cd, Rd = at(dense), row(dense)
    ends = []
    for v in (0.0, 1.0):                        # where on the curve the edge starts and ends
        q = row([v])[0]
        t = dense[int(np.argmin(np.linalg.norm(Cd - q, axis=1)))]
        for _ in range(12):
            d1 = at([t], 1)[0]
            t = float(np.clip(t - (at([t])[0] - q) @ d1 / max(d1 @ d1, 1e-300), 0.0, 1.0))
        ends.append(t)
    a, b = ends
    if abs(b - a) < 1e-3 or np.linalg.norm(at([a])[0] - row([0.0])[0]) > 1e-3 * size \
            or np.linalg.norm(at([b])[0] - row([1.0])[0]) > 1e-3 * size:
        return None

    def phi(vs):
        vs = np.asarray(vs, float)
        ts = a + (b - a) * vs
        Q, Q1, Q2 = at(ts), (b - a) * at(ts, 1), (b - a) ** 2 * at(ts, 2)
        x = dense[np.linalg.norm(Rd[None] - Q[:, None], axis=2).argmin(axis=1)] if len(vs) <= 1024 else vs.copy()
        for _ in range(12):
            R1 = row(x, 1)
            x = np.clip(x - ((row(x) - Q) * R1).sum(1) / (R1 * R1).sum(1).clip(1e-300), 0.0, 1.0)
        x = np.where(vs <= 0.0, 0.0, np.where(vs >= 1.0, 1.0, x))
        R1, R2 = row(x, 1), row(x, 2)
        n = (R1 * R1).sum(1).clip(1e-300)
        d1 = (Q1 * R1).sum(1) / n
        return x, d1, ((Q2 - R2 * (d1 * d1)[:, None]) * R1).sum(1) / n
    x = phi(dense[::8])[0]
    return phi if (np.diff(x) > 0).all() else None


def _by_sides(src, ref, curves, size):
    """The source run along v as its sides u = 0 and u = 1 run in their own
    parameters, easing from one to the other across it (a quintic step: both
    sides' cross derivatives stay the source's). Same surface, other isoparms.
    None when that is what it does already, or the sides part too far."""
    maps = []
    for u, key in ((0.0, "u0"), (1.0, "u1")):
        c = curves.get(key)
        maps.append(_edge_map(src, ref, u, c, size) if c is not None else None)
    if maps == [None, None]:
        return None
    same = lambda vs: (np.asarray(vs, float), np.ones(len(vs)), np.zeros(len(vs)))
    f0, f1 = (m_ or same for m_ in maps)
    t = np.linspace(0.0, 1.0, 65)
    p0, p1 = f0(t)[0], f1(t)[0]
    if np.abs(p0 - p1).max() > SKEW_MAX or max(np.abs(p0 - t).max(), np.abs(p1 - t).max()) < 1e-9:
        return None
    memo = {}

    def both(vs):
        key = vs.tobytes()
        if key not in memo:
            if len(memo) > 64:
                memo.clear()
            memo[key] = (f0(vs), f1(vs))
        return memo[key]

    def run(us, vs, du=0, dv=0):
        # (u derivatives are asked for at u = 0 / 1 or v = 0 / 1 only, where the easing's are zero)
        us, vs = np.asarray(us, float), np.asarray(vs, float)
        A, B = both(vs)
        out = np.empty((len(us), len(vs), 3))
        for i, u in enumerate(us):
            h = u * u * u * (10.0 + u * (6.0 * u - 15.0))
            x, d1, d2 = ((1.0 - h) * a + h * b for a, b in zip(A, B))
            D = lambda k: ref([u], x, du, k)[0]
            out[i] = D(0) if dv == 0 else D(1) * d1[:, None] if dv == 1 else \
                D(2) * (d1 * d1)[:, None] + D(1) * d2[:, None]
        return out
    return run


def _seam_levels(ref, size):
    """How smoothly the source closes on itself along u and v: -1 (open), 0, 1
    or 2 equal derivatives across the seam."""
    t = np.linspace(0.0, 1.0, 17)
    out = []
    for along in (0, 1):
        level = -1
        for r in range(3):
            a, b = ((ref([x], t, r, 0) if along == 0 else ref(t, [x], 0, r)).reshape(-1, 3) for x in (0.0, 1.0))
            scale = size if r == 0 else max(float(np.linalg.norm(a, axis=1).max()), size)
            if np.linalg.norm(a - b, axis=1).max() > (1e-6 if r == 0 else 1e-5) * scale:
                break
            level = r
        out.append(level)
    return out


def _held_levels(net, ref, cont, size, pu, pv, notes):
    """The levels that can be held at these degrees: a closed direction keeps
    its seam as smooth as it is, an edge shrunk to a point only its place."""
    c = dict(cont)
    t = np.linspace(0.0, 1.0, 17)
    for s in merge.SIDES:
        E = (ref([float(s[1])], t) if s[0] == "u" else ref(t, [float(s[1])])).reshape(-1, 3)
        if c[s] > 0 and np.linalg.norm(np.ptp(E, axis=0)) < 1e-7 * size:
            c[s] = 0
    for d, lv in zip("uv", _seam_levels(ref, size)):
        if lv >= 0:
            c[d + "0"] = c[d + "1"] = max(lv, c[d + "0"], c[d + "1"])
    for d, p in (("u", pu), ("v", pv)):
        for s in (d + "0", d + "1"):
            if c[s] > p:
                if cont[s] > p:
                    notes.append(f"degree {p} in {d.upper()} can hold {NAME[p]} at most")
                c[s] = p
    return c


def _need_spans(c, d, p):
    """Fewest spans along d whose CVs can hold both of its sides."""
    return max(1, c[d + "0"] + 1 + c[d + "1"] + 1 - p)


def _smoothed(ref, net, c, m, w):
    """The net's free CVs solved again with thin-plate fairing of weight w
    (as Rebuild's Smoothing), the rows that hold the edges staying put."""
    from . import sweeps
    P = net["P"][..., :3]
    nu, nv = P.shape[:2]
    if nu * nv > sweeps.REBUILD_FAIR_DENSE:
        return net
    fixed = np.zeros((nu, nv), bool)
    fixed[:c["u0"] + 1] = fixed[nu - 1 - c["u1"]:] = True
    fixed[:, :c["v0"] + 1] = fixed[:, nv - 1 - c["v1"]:] = True
    if fixed.all():
        return net
    t = np.linspace(0.0, 1.0, m)
    Au, Av = merge._basis(net["Uu"], net["pu"], t), merge._basis(net["Uv"], net["pv"], t)
    gu, gv = sweeps._fair_greville(net["Uu"], net["pu"], nu), sweeps._fair_greville(net["Uv"], net["pv"], nv)
    sq = lambda D: D.T @ D
    M = np.kron(sq(Au), sq(Av))
    R = np.kron(sq(sweeps._second_diff(gu)), np.eye(nv)) + np.kron(np.eye(nu), sq(sweeps._second_diff(gv))) \
        + 2.0 * np.kron(sq(sweeps._first_diff(gu)), sq(sweeps._first_diff(gv)))
    A = M + w * np.trace(M) / max(np.trace(R), 1e-300) * R
    B = np.einsum("ia,ijk,jb->abk", Au, ref(t, t), Av).reshape(-1, 3)
    X, fx = P.reshape(-1, 3).copy(), fixed.ravel()
    X[~fx] = np.linalg.solve(A[np.ix_(~fx, ~fx)], B[~fx] - A[np.ix_(~fx, fx)] @ X[fx])
    H = np.concatenate([X.reshape(nu, nv, 3), np.ones((nu, nv, 1))], axis=2)
    return dict(net, P=H)


def deviation(new, ref, n):
    """Largest distance from the source to the rebuilt net (Newton feet)."""
    t = np.linspace(0.0, 1.0, n)
    U, V = np.meshgrid(t, t, indexing="ij")
    Q = ref(t, t).reshape(-1, 3)
    return float(np.linalg.norm(merge._project(new, Q, U.ravel().copy(), V.ravel().copy()) - Q, axis=1).max())


def rebuild(surf, degree_u=0, degree_v=0, spans_u=0, spans_v=0, cont="G0", smoothing=0.0, tol=0.0,
            keep_kinks=False, sides=None):
    """(kernel surface, info) of surf refitted on evenly spaced knots.
    degree 0: the source's own; spans 0: the fewest within tol (0: 1e-4 of the
    size); cont: FREE / G0 / G1 / G2 for all four edges or per side (u0, u1,
    v0, v1). Spans too few for the holds are raised (info["notes"] says so).
    keep_kinks: sharp lines of the source stay sharp (full knots there).
    smoothing 0..1: fairing of the inner CVs, when both span counts are set.
    sides: the kernel curves the edges u0 / u1 follow, if known (a loft's
    inputs): the fit is also tried in their own parameters."""
    from . import sweeps
    _, ext = store._k()
    src = source_net(surf)
    ref = lambda a, b, du=0, dv=0: merge.eval_d(src, np.asarray(a, float), np.asarray(b, float), du, dv)
    X = merge._xyz(src["P"]).reshape(-1, 3)
    size = float(np.linalg.norm(np.ptp(X, axis=0))) or 1.0
    tol = float(tol) if tol and tol > 0 else DEFAULT_TOL_REL * size
    notes = []
    pu, pv = int(degree_u) or src["pu"], int(degree_v) or src["pv"]
    c = _held_levels(src, ref, levels(cont), size, pu, pv, notes)
    kinks = ([], [])
    if keep_kinks:
        for r in merge.seam_report(src, 1.0 / size):
            if r["kind"] == "KINK":
                kinks[0 if r["dir"] == "u" else 1].append((r["t"], pu if r["dir"] == "u" else pv))
    su, sv = int(spans_u), int(spans_v)
    for d, p, s, k in (("u", pu, su, kinks[0]), ("v", pv, sv, kinks[1])):
        need = max(_need_spans(c, d, p), len(k) + 1)
        if s and s < need:
            why = "its sharp lines" if need == len(k) + 1 else \
                f"{NAME[c[d + '0']]} and {NAME[c[d + '1']]} at its ends"
            notes.append(f"Spans {d.upper()} raised to {need} for {why}")
            su, sv = (need, sv) if d == "u" else (su, need)
    kmin = 1.0 / size
    m = min(max(41, 6 * (max(pu, pv) + 1), 3 * max(src["P"].shape[:2]), 4 * (max(pu, pv) + max(su, sv))), 321)
    asked = {s_: min(c[s_], levels(cont)[s_]) for s_ in c}

    def fit(ref):
        if su and sv:
            Uu = merge._with_seams(merge._uniform(pu, su), pu, kinks[0])
            Uv = merge._with_seams(merge._uniform(pv, sv), pv, kinks[1])
            out = merge.fit_surface(ref, (pu, pv), Uu, Uv, c, m)[0]
            exact = _max_gap(out, ref, m) < 1e-9 * size
            w = sweeps.rebuild_fair_weight(smoothing)
            if w > 0.0 and not exact:
                out = _smoothed(ref, out, c, m, w)
        else:
            out = merge.refit_net(ref, (pu, pv), su, sv, tol, c, tol, m=m, kmin=kmin, knots="UNIFORM", seams=kinks)[0]
            exact = _max_gap(out, ref, m) < 1e-9 * size
        errs = merge.side_errors(out, ref, asked, kmin=kmin)
        dev = deviation(out, ref, min(m, 81))
        sides_ = [max(e["pos"] / tol, e.get("angle", 0.0) / merge.ANGLE_TOL, e.get("curv", 0.0) / merge.CURV_TOL)
                  for e in errs.values()]
        score = max([dev / tol] + sides_)
        # spans given: the edges first (all of them: one that no CVs are left for must not hide the
        # others), then the shape between; else the lighter net of those that hold
        rank = (sum(max(x, 1.0) for x in sides_), score) if su and sv else (max(score, 1.0), out["P"].shape[0] * out["P"].shape[1], score)
        return out, exact, errs, dev, rank
    got = fit(ref)
    if sides and not got[1]:
        run = _by_sides(src, ref, sides, size) if not any(kinks) else None
        if run is not None:
            got = min(got, fit(run), key=lambda g: g[4])
    out, exact, errs, dev, _ = got
    P = out["P"]
    spans = tuple(len(set(np.round(np.asarray(U, float), 12))) - 1 for U in (out["Uu"], out["Uv"]))
    info = {"deviation": dev, "size": size, "exact": exact, "tolerance": tol,
            "cvs": P.shape[:2], "degree": (int(out["pu"]), int(out["pv"])), "spans": spans, "held": c,
            "edge_worst": merge._worst(errs), "edges_ok": merge.edges_ok(errs, max(tol, 1e-4 * size)), "notes": notes}
    s = ext.surface_from_cvs(int(out["pu"]), int(out["pv"]), [tuple(map(float, x)) for x in P[..., :3].reshape(-1, 3)],
                             [float(k) for k in out["Uu"]], [float(k) for k in out["Uv"]], None)
    return s, info


def _max_gap(net, ref, m):
    t = np.linspace(0.0, 1.0, m)
    return float(np.linalg.norm(merge.eval_net(net, t, t) - ref(t, t), axis=2).max())


def edge_text(info):
    """"edges off ..." when a held edge misses its check, else None."""
    if info.get("edges_ok", True):
        return None
    w = info["edge_worst"]
    return f"Edges off: {w['angle']:.2g}°, curvature {100 * w['curv']:.2g} % (more spans along them)"
