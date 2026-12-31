"""The STEP reader's parser, its index of entity types and its spline helpers:
    python3 tools/run_headless.py tests/test_step_reader.py"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import curvejoin
from blender_nurbs.kernel import natext
from blender_nurbs.step_import import Enum, Ref, StepFile, Typed, _parse, bspline_spans, closest_param

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


def plain(e):
    if isinstance(e, Typed):
        return e.name, plain(e.args)
    if isinstance(e, dict):
        return {k: plain(v) for k, v in e.items()}
    return [plain(x) for x in e] if isinstance(e, list) else e


e = _parse("EDGE_CURVE ( 'it''s; (a), #5' , #12,\n #13 , $ , .T., * )")
check("strings with quotes, brackets and refs in them", plain(e) == ("EDGE_CURVE", ["it's; (a), #5", 12, 13, None, "T", None])
      and isinstance(e.args[1], Ref) and isinstance(e.args[4], Enum), plain(e))
check("numbers in every form", _parse("X(1.,-.5,+2.E-3,7,1.5e+2)").args == [1.0, -0.5, 0.002, 7.0, 150.0])
check("lists in lists, empty ones", _parse("X((),((1.,2.),(#3)),'')").args == [[], [[1.0, 2.0], [3]], ""])
check("typed values inside", plain(_parse("X(LENGTH_MEASURE(1.E-03),#8)")) == ("X", [("LENGTH_MEASURE", [0.001]), 8]))
c = _parse("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()\n SI_UNIT($,.RADIAN.))")
check("a complex entity: its parts by name", plain(c) == {"NAMED_UNIT": [None], "PLANE_ANGLE_UNIT": [],
                                                          "SI_UNIT": [None, "RADIAN"]}, plain(c))

def refused(text):
    try:
        _parse(text)
    except ValueError:
        return True
    return False
check("broken entities are refused", all(map(refused, ("X(1.,2.", "X(1.))", "X(\"0F\")", "X(1.2.3)", ""))))

sf = StepFile("ISO-10303-21;\nDATA;\n#5=PLANE('#1=X(;',#7);\n#2 = PLANE_ANGLE_MEASURE(1.);\n#9=(PLANE()B());\n"
              "#1=\nPLANE ('',#7);\n#4=(A('PLANE'));\nENDSEC;")
check("entities with ; and = in strings", sorted(sf.raw) == [1, 2, 4, 5, 9])
check("a type is found whole, also as part of a complex entity, in the file's order", sf.of_type("PLANE") == [5, 9, 1],
      sf.of_type("PLANE"))
check("several types, one named twice", sf.of_type("PLANE_ANGLE_MEASURE", "PLANE", "PLANE") == [5, 2, 9, 1])

rng = np.random.default_rng(3)
worst = near = 0.0
for _ in range(200):
    p = int(rng.integers(1, 6))
    n = int(rng.integers(p, 13))
    P = np.hstack([rng.normal(size=(n + 1, 3)), rng.uniform(0.5, 2.0, (n + 1, 1))])
    U = np.sort(rng.integers(0, 6, n + p + 2)).astype(float).tolist()     # (unclamped, repeated knots)
    ks = [k for k in range(p, n + 1) if U[k + 1] > U[k]]
    got = bspline_spans(P, U, p)
    want = [np.array([natext.deboor(P, U, p, k, [U[k]] * (p - i) + [U[k + 1]] * i) for i in range(p + 1)]) for k in ks]
    ok &= len(got) == len(ks) and all((a, b) == (U[k], U[k + 1]) for (_, a, b), k in zip(got, ks))
    worst = max([worst] + [np.abs(g[0] - w).max() for g, w in zip(got, want)])
check("a spline's Bezier spans are the blossoms, one by one", worst < 1e-12, worst)
circle = np.array([[1, 0, 0, 1], [1, 1, 0, 2 ** -0.5], [0, 1, 0, 1]], float)
circle[1, :3] *= circle[1, 3]
line = np.array([[0, 1, 0, 1], [-3, 1, 0, 1]], float)
q = np.array([np.cos(0.6), np.sin(0.6), 0.0])
t = closest_param([(circle, 0.0, 1.0), (line, 1.0, 2.0)], q)                # spans of two degrees
check("the nearest parameter over spans of different degrees", np.linalg.norm(curvejoin.eval_span(circle, [t])[0] - q) < 1e-12
      and abs(closest_param([(circle, 0.0, 1.0), (line, 1.0, 2.0)], np.array([-1.5, 1.2, 0])) - 1.5) < 1e-12)
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
