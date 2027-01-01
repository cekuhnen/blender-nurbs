"""Speed round 4: the numpy surface evaluator's faster paths give what the others give:
    python3 tools/run_headless.py tests/test_speed_round4.py
- Surf.at: points spread thinly over many knot cells are gathered, clustered ones grouped by cell; the same values,
- Surf.feet: seeds from a single-precision table about the grid's centre, far from the origin too."""
import os, sys, time
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import store, surfeval as se

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

rng = np.random.default_rng(4)
T = time.perf_counter

def surface(n, p, centre=(0.0, 0.0, 0.0)):
    """A rational wavy sheet of n x n CVs of degree p, in numpy form (no kernel surface behind it)."""
    s = se.Surf.__new__(se.Surf)
    s.p = s.q = p
    s.nu = s.nv = n
    s.U = s.V = np.r_[np.zeros(p), np.linspace(0, 1, n - p + 1), np.ones(p)]
    X, Y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    P = np.stack([X, Y, 0.2 * np.sin(3 * X) * np.cos(2 * Y)], -1) + np.asarray(centre, float)
    w = 1 + 0.2 * rng.random((n, n))
    s.Pw = np.concatenate([P * w[..., None], w[..., None]], -1)
    s.u_domain = s.v_domain = (0.0, 1.0)
    s.rational, s.surf = True, None
    s.periodic = lambda: (False, False)
    return s

# ---- at: gathered and grouped by cell agree, and each is used where it is the faster one
used = []
gather = se.Surf._at_gather
def counted(self, u, v, nd, basis=None):
    used.append(len(np.ravel(u)))
    return gather(self, u, v, nd, basis)
se.Surf._at_gather = counted
S = surface(67, 3)
worst = 0.0
spread = (rng.random(8000), rng.random(8000))                       # ~2 points a cell
packed = (0.3 + 0.02 * rng.random(8000), 0.6 + 0.02 * rng.random(8000))     # a few cells
for name, (u, v), gathered in (("spread", spread, True), ("packed", packed, False)):
    used.clear()
    a = S.at(u, v, 2)
    check(f"at, {name} points: {'gathered' if gathered else 'grouped by cell'}", bool(used) == gathered, used)
    per, grp = se.GATHER_PER_CELL, None
    se.GATHER_PER_CELL = 0 if gathered else 10 ** 9                 # the other path
    b = S.at(u, v, 2)
    se.GATHER_PER_CELL = per
    d = max(float(np.abs(a[k] - b[k]).max() / (1.0 + np.abs(b[k]).max())) for k in a)
    worst = max(worst, d)
check("at: both paths give the same values and derivatives", worst < 1e-12, worst)
G = S.grid(np.sort(spread[0][:40]), np.sort(spread[1][:30]), 1)
uu, vv = np.meshgrid(np.sort(spread[0][:40]), np.sort(spread[1][:30]), indexing="ij")
A = S.at(uu.ravel(), vv.ravel(), 1)
d = max(float(np.abs(A[k] - G[k].reshape(-1, 3)).max()) for k in A)
check("at: as the grid evaluation", d < 1e-11, d)
se.Surf._at_gather = gather

# ---- feet: seeds in single precision about the grid's centre
for centre in ((0.0, 0.0, 0.0), (2500.0, -1800.0, 900.0)):
    S = surface(24, 3, centre)
    uv0 = rng.random((6000, 2))
    D = S.at(uv0[:, 0], uv0[:, 1], 1)
    n = np.cross(D[1, 0], D[0, 1])
    n /= np.linalg.norm(n, axis=1)[:, None]
    Q = D[0, 0] + 0.01 * rng.normal(size=(len(uv0), 1)) * n         # a little off the sheet, along its normal
    t = T(); uv = S.feet(Q); took = T() - t
    P = S.at(uv[:, 0], uv[:, 1], 0)[0, 0]
    back = float(np.abs(uv - uv0).max())
    # the same from double-precision seeds (as it was)
    S.__dict__.pop("_seeds", None)
    g = 33
    gu = np.linspace(0, 1, g)
    k = store.nearest_rows(S.grid(gu, gu, 0)[0, 0].reshape(-1, 3), Q)
    ref = S.feet(Q, seed=np.stack([gu[k // g], gu[k % g]], axis=1))
    check(f"feet about {centre}: the feet the points were lifted from", back < 1e-7, back)
    check(f"feet about {centre}: as from double-precision seeds", float(np.abs(uv - ref).max()) < 1e-10,
          (float(np.abs(uv - ref).max()), f"{1e3 * took:.0f} ms"))
check("feet: the seed grid is kept", 33 in S.__dict__.get("_seeds", {}) or bool(S.feet(Q[:10]) is not None and 33 in S._seeds))

fq = rng.random((500, 3))
ff = rng.random((900, 3))
check("nearest_rows in single precision: the nearest row", np.array_equal(
    store.nearest_rows(ff, fq, dtype=np.float32), np.argmin(np.linalg.norm(fq[:, None] - ff[None], axis=2), axis=1)))

print("ALL OK" if ok else "SOME FAILED")
sys.stdout.flush()
os._exit(0 if ok else 1)
