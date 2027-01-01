"""Join finds the face it starts from by few areas, and still makes the trim curves a stitched body lacks:
    python3 tools/run_headless.py tests/test_widest_face.py"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "blender_nurbs", "kernel"))
import worker
sm, ext = worker.sm, worker.ext

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


def sheet(x0, w, bulge, n=4):
    """A bicubic strip from x0, w wide and 3 long, its middle raised; its long sides are straight."""
    t = np.linspace(0, 1, n)
    cv = [(x0 + w * u, 3.0 * v, bulge * (0 < i < n - 1) * (1 + j)) for i, u in enumerate(t) for j, v in enumerate(t)]
    return ext.surface_from_cvs(3, 3, cv, [0] * 4 + [1] * 4, [0] * 4 + [1] * 4, None)


def joined():
    """Six strips side by side, stitched."""
    b, x = None, 0.0
    for w, h in ((1.0, 0.1), (1.6, 0.0), (0.7, 0.9), (1.5, 0.2), (1.6, 0.0), (0.3, 0.05)):
        f = ext.brep_from_surface(sheet(x, w, h))
        x += w
        if b is None:
            b = f
        else:
            ext.append_brep(b, f)
    return sm.stitch_advanced(b, 1e-4, squeeze_small_edges=False, making_manifold_solid=False)[0]


b = joined()
area = [f.area() for f in b.faces()]
check("the face of the largest area", [worker._widest(joined()).area()] == [max(area)], [round(a, 3) for a in area])
check("... of some of them only", worker._widest(b, b.faces()[:2]).area() == max(area[:2]))
check("a face's reach is at least its area", all(worker._reach(f) >= a for f, a in zip(b.faces(), area)))

old, new = joined(), joined()
max(old.faces(), key=lambda f: f.area())
lack = ext.count_missing_uv_trims(new)
worker._widest(new)
check("the trim curves that stitching dropped are made", ext.count_missing_uv_trims(new) == 0, lack)
import tempfile
tmp = tempfile.mkdtemp()
text = []
for k, x in enumerate((old, new)):
    path = os.path.join(tmp, f"{k}.sm")
    worker.save(x, path)
    text.append(open(path).read())
check("... the very same as measuring every face made", text[0] == text[1], [len(t) for t in text])

# a boolean's result: only the trims it lacks are made, not its volume
def box(x0, y0, z0, a, b, c):
    """A closed box, its faces over (0, a) x (0, b) and so on."""
    def face(o, u, v):
        o, u, v = (np.array(t, float) for t in (o, u, v))
        cv = [tuple((o + i * u + j * v).tolist()) for i in (0, 1) for j in (0, 1)]
        ku, kv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        return ext.brep_from_surface(ext.surface_from_cvs(1, 1, cv, [7, 7, 7 + ku, 7 + ku], [7, 7, 7 + kv, 7 + kv], None))
    o, X, Y, Z = np.array([x0, y0, z0], float), np.array([a, 0, 0]), np.array([0, b, 0]), np.array([0, 0, c])
    m = None
    for f in (face(o, Y, X), face(o + Z, X, Y), face(o, X, Z), face(o + Y, Z, X), face(o, Z, Y), face(o + X, Y, Z)):
        if m is None:
            m = f
        else:
            ext.append_brep(m, f)
    return sm.stitch_advanced(m, 1e-6, squeeze_small_edges=False, making_manifold_solid=True)[0]


for name, op in (("union", sm.BooleanOp.UNION), ("difference", sm.BooleanOp.DIFFERENCE),
                 ("intersection", sm.BooleanOp.INTERSECTION)):
    def cut():
        return sm.boolean(box(0, 0, 0, 4, 3, 2), box(1, 1, 1, 1, 1, 3), operation=op)
    old, new = cut(), cut()
    lack = ext.count_missing_uv_trims(new)
    old.volume(worker.SIGN_ACC)
    worker._fill_trims(new, new.faces())
    for k, x in enumerate((old, new)):
        worker.save(x, os.path.join(tmp, f"b{k}.sm"))
    same = open(os.path.join(tmp, "b0.sm")).read() == open(os.path.join(tmp, "b1.sm")).read()
    check(f"{name}: no trim is left out, the file as if its volume had been measured",
          ext.count_missing_uv_trims(new) == 0 and same, lack)

print("ALL OK" if ok else "FAILED")
if not ok:
    sys.exit(1)
