"""SubD to BREP's solver keeps the KKT factorisation's analysis (KKTFactor.refactor): the same numbers as a new one,
another pattern refused, a failure reported, an older kernel without it still used.

python3 tools/run_headless.py tests/test_kkt_refactor.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import subd_core as sc, subd_g2
from blender_nurbs.kernel import load
ext = load().blender_ext
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print("PASS" if cond else "FAIL", name, extra)


# -- the kernel class, on random systems with repeated triplets
rng = np.random.default_rng(3)
n, m, nnz = 400, 90, 1500
DELTA = 1e-8          # (the solver's 1e-13 leaves 1e-5 of rounding here, in a new factorisation too)
G = np.eye(n) + (lambda a: a @ a.T)(rng.normal(size=(n, 3)) * 0.2)
mr, mc = [a.astype(np.int64) for a in np.nonzero(G)]
mv = G[mr, mc]
cr = np.r_[np.arange(m), rng.integers(0, m, nnz)].astype(np.int64)
cc = np.r_[np.arange(m), rng.integers(0, n, nnz)].astype(np.int64)
cr, cc = np.r_[cr, cr[:50]], np.r_[cc, cc[:50]]                    # (duplicates add up)
rx, ry = rng.normal(size=n), rng.normal(size=m)


def vals():
    return np.r_[np.full(m, 3.0), rng.normal(size=len(cr) - m)]


for eigen in (False, True):
    tag = "Eigen" if eigen else "default"
    K = ext.KKTFactor(mr, mc, mv, n, cr, cc, vals(), m, DELTA, eigen)
    worst = 0.0
    for _ in range(3):
        cv = vals()
        done = K.refactor(cr, cc, cv, m)
        C = np.zeros((m, n))
        np.add.at(C, (cr, cc), cv)
        x = np.linalg.solve(np.block([[G, C.T], [C, np.zeros((m, m))]]), np.r_[rx, ry])[:n]
        new = np.asarray(ext.KKTFactor(mr, mc, mv, n, cr, cc, cv, m, DELTA, eigen).solve(rx, ry))
        got = np.asarray(K.solve(rx, ry))
        worst = max(worst, np.abs(got - x).max(), np.abs(got - new).max()) if done else np.inf
    check(f"{tag}: refactored, the same solution as a new factorisation and a dense solve", worst < 1e-9, f"{worst:.1e}")
    before = np.asarray(K.solve(rx, ry))
    c2 = cc.copy()
    c2[-1] = (c2[-1] + 1) % n
    check(f"{tag}: another pattern, size or count refused, the factorisation untouched",
          not K.refactor(cr, c2, cv, m) and not K.refactor(cr, cc, cv, m + 1) and not K.refactor(cr[1:], cc[1:], cv[1:], m)
          and np.abs(np.asarray(K.solve(rx, ry)) - before).max() < 1e-12)

# a failed factorisation: an error, and no use of what is left (Eigen's reports a zero pivot for certain)
Z = np.array([0, 1], np.int64)
K = ext.KKTFactor(Z, Z, np.ones(2), 2, Z[:1], Z[:1], np.ones(1), 1, 0.0, True)
K2 = None
try:
    K.refactor(Z[:1], Z[:1], np.zeros(1), 1)
    failed = False
except RuntimeError:
    failed = True
try:
    K.solve(np.ones(2), np.ones(1))
    usable = True
except RuntimeError:
    usable = False
check("a failed refactorisation raises; after it solve raises and refactor says False",
      failed and not usable and not K.refactor(Z[:1], Z[:1], np.ones(1), 1))


# -- the solver: a cube refined twice, one vertex dragged
class Spy:
    """The kernel with its factorisations counted; plain: without refactor, as an older kernel."""
    def __init__(self, plain=False):
        self.new = self.again = 0
        spy = self

        class Old:
            def __init__(s, *a):
                spy.new += 1
                s.k = ext.KKTFactor(*a)

            def solve(s, *a):
                return s.k.solve(*a)

        class New(Old):
            def refactor(s, *a):
                r = s.k.refactor(*a)
                spy.again += bool(r)
                return r
        self.KKTFactor = Old if plain else New


V = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
sharp = set()
for _ in range(2):
    V, F, sharp = sc.refine_any(np.asarray(V, float), F, sharp, False)
    F = [tuple(int(x) for x in f) for f in F]
    sharp = sc.with_borders(F, sharp)
V = np.asarray(V, float)


def drag(name, plain):
    spy = Spy(plain)
    old, sc.KERNEL[0] = sc.KERNEL[0], lambda: spy
    out, counts, W = [], [], V.copy()
    try:
        for i in range(4):
            spy.new = spy.again = 0
            _, nets, _, st, conv, _ = sc.solve(name, W.copy(), F, sharp, 0.05, True, 0.02, None, False, False, True,
                                               lambda patches, tol: (None, ""), checks=False)
            assert st["fallback"] is None, st["fallback"]
            out.append(np.concatenate([a.reshape(-1, 3) for a in nets]) / conv.size)
            counts.append((spy.new, spy.again))
            W[5] += (0.01, 0.02, 0.015)
    finally:
        sc.KERNEL[0] = old
    return out, counts


sc._LAST.clear()
a, ca = drag("A", False)
b, cb = drag("B", True)
gap = max(float(np.abs(x - y).max()) for x, y in zip(a, b))
check("a solve and three drag steps: the same nets with refactor as with an older kernel", gap < 1e-7, f"{gap:.1e}")
check("a vertex dragged on: no new analysis from the second step of the drag", all(c[0] == 0 and c[1] for c in ca[2:]), ca)
check("an older kernel: a new factorisation each time, nothing kept", all(c[1] == 0 and c[0] for c in cb)
      and not sc._LAST[("B", True)][1]["factor"], cb)
drag("C", False)
check("only the cage solved last keeps its factorisation", "factor" not in sc._LAST[("A", True)][1]
      and sc._LAST[("C", True)][1]["factor"])
sc._LAST.clear()
print("ALL OK" if ok else "SOME FAILED")
if not ok:
    sys.exit(1)
