"""An import's meshes made in worker processes (importmesh.py): the same as made in Blender, and what happens when
a worker dies:
    python3 tools/run_headless.py tests/test_step_workers.py"""
import os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import importmesh, jobs, step_import as si, store

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


ctx = bpy.context
sm, ext = store._k()


def primitive(**kw):
    bpy.ops.nproto.add_primitive(**kw)
    o = ctx.active_object
    b = store.brep_from_text(o[store.PROP_BREP])
    bpy.data.objects.remove(o)
    return b


def bevelled():
    """A box with one 20 degree chamfer-like face: a shallow crease, which takes a search among the vertices."""
    P = [(0, 0), (3, 0), (3, 1), (2, 1.0 + np.tan(np.radians(20.0))), (0, 1.0 + np.tan(np.radians(20.0)))]
    b = None
    n = len(P)
    walls = [[(*p, 0.0), (*p, 2.0), (*q, 0.0), (*q, 2.0)] for p, q in zip(P, P[1:] + P[:1])]
    for c in walls:
        f = ext.brep_from_surface(ext.surface_from_cvs(1, 1, c, [0, 0, 1, 1], [0, 0, 1, 1], None))
        if b is None:
            b = f
        else:
            ext.append_brep(b, f)
    sm.stitch_advanced(b, 1e-6, True, True, False, False)
    return b


bodies = [primitive(kind='CYLINDER', radius=0.1 * k, height=0.5, caps=True) for k in (1, 2, 3)]
bodies += [primitive(kind='SPHERE', radius=0.4), primitive(kind='TORUS'), primitive(kind='CONE', radius=0.3, height=0.6),
           primitive(kind='BOX'), bevelled()]
moved = np.eye(4)
moved[:3, 3] = 5.0, 1.0, 0.0
items = [(b, np.eye(4)) for b in bodies] + [(bodies[1], moved)]


def place(workers):
    keep = si.read_step, importmesh.workers_for
    si.read_step = lambda *a, **k: ([(f"b{i}", b, M, {"faces": 1, "failed": 0, "solid": True}) for i, (b, M) in enumerate(items)],
                                    {"bodies": len(items), "faces": 0, "failed": 0, "solids": 0, "seconds": 0})
    importmesh.workers_for = lambda *a: workers
    store._meshes.clear()
    try:
        return si.import_into_scene(ctx, "made_up.step")
    finally:
        si.read_step, importmesh.workers_for = keep


def arrays(o):
    me = o.data
    co, n = np.empty(3 * len(me.vertices), np.float32), np.empty(3 * len(me.loops), np.float32)
    vi = np.empty(len(me.loops), np.int32)
    me.vertices.foreach_get("co", co)
    me.loops.foreach_get("vertex_index", vi)
    me.corner_normals.foreach_get("vector", n)
    return co, vi, n


def same(a, b):
    return all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(a, b))


calls = [0]
_mesh = store.kernel_mesh
def counted(*a):
    calls[0] += 1
    return _mesh(*a)
store.kernel_mesh = counted

started = []
_init = jobs._Server.__init__
def init(self):
    _init(self)
    started.append(self)
jobs._Server.__init__ = init

here, rep0 = place(0)
own = calls[0]
want = [arrays(o) for o in here]
check("without workers every shape is meshed in Blender, the repeat not", own == len(bodies) and not started
      and rep0["repeats"] == 1, (own, len(started), rep0["repeats"]))
calls[0] = 0
there, rep = place(2)
check("with workers nothing is", calls[0] == 0 and len(started) == 2 and rep["repeats"] == 1, (calls, len(started)))
got = [arrays(o) for o in there]
check("the meshes are the same to the last bit", len(got) == len(want) and all(map(same, want, got)),
      [i for i, (a, b) in enumerate(zip(want, got)) if not same(a, b)])
check("they have triangles", all(len(a[1]) for a in got), [len(a[1]) // 3 for a in got])
check("the workers end with the import", all(s.proc.poll() is not None for s in started))
check("no files are left", not [d for d in os.listdir(__import__("tempfile").gettempdir()) if d.startswith("nproto_mesh_")
                                and os.listdir(os.path.join(__import__("tempfile").gettempdir(), d))])

import json
D = [json.loads(o[store.PROP_DISP]) for o in here], [json.loads(o[store.PROP_DISP]) for o in there]
check("nor do the overlay's edges and nets", all(
    [len(e) for e in a["edges"]] == [len(e) for e in b["edges"]] and a["shared"] == b["shared"]
    and all(np.allclose(x, y, atol=1e-12) for x, y in zip(a["edges"], b["edges"]))
    and all(np.allclose(x["p"], y["p"], atol=1e-12) for x, y in zip(a["nets"], b["nets"])) for a, b in zip(*D)))
b = bodies[1]
E = [[list(e.point_at(t)) for t in store.edge_params(e)] for q in bodies for e in q.edges()]
S = [p for q in bodies for p in store._display_data(q)["edges"]]
check("edge points as the kernel gives them", all(len(x) == len(y) and np.allclose(x, y, atol=1e-12) for x, y in zip(E, S)))
objs, rep = place(importmesh.MESH_REPEATS)
check("many workers mesh the repeat too", rep["repeats"] == 0 and calls[0] == 0
      and all(same(want[i], arrays(o)) for i, o in enumerate(objs[:-1])) and len(objs[-1].data.polygons), rep["repeats"])

# -- a worker dies ---------------------------------------------------------------------------
_ask = jobs._Server.ask
killed = []
def dies_once(self, path, timeout, meanwhile=None):
    if not killed:
        killed.append(path)
        self.stop()
    return _ask(self, path, timeout, meanwhile)
jobs._Server.ask = dies_once
started.clear()
calls[0] = 0
objs, rep = place(2)
check("a worker that dies once: its body goes to a new one", len(started) == 3 and calls[0] == 0 and rep["unmeshed"] == 0
      and all(map(same, want, map(arrays, objs))), (len(started), calls))

def dies_on_third(self, path, timeout, meanwhile=None):
    if os.path.basename(path) == "4.json":
        self.stop()
    return _ask(self, path, timeout, meanwhile)
jobs._Server.ask = dies_on_third
calls[0] = 0
objs, rep = place(2)
lone = [i for i, o in enumerate(objs) if not len(o.data.polygons)]
check("a body the kernel crashes on twice is left without a mesh, the others are there", lone == [3] and calls[0] == 0
      and rep["unmeshed"] == 1 and all(same(want[i], arrays(o)) for i, o in enumerate(objs) if i != 3), (lone, rep["unmeshed"]))
check("... with its exact surfaces", store.get_brep(objs[3]).face_count() == bodies[3].face_count())
jobs._Server.ask = _ask

_answer = jobs._Server.ask
jobs._Server.ask = lambda self, path, timeout, meanwhile=None: '{"ok": false, "error": "no"}'
calls[0] = 0
objs, rep = place(2)
check("a body a worker can't do is meshed in Blender", calls[0] == len(bodies) and rep["unmeshed"] == 0
      and all(map(same, want, map(arrays, objs))), calls)
jobs._Server.ask = _answer

def refused(self):
    raise OSError("no processes")
jobs._Server.__init__ = refused
calls[0] = 0
objs, rep = place(2)
check("no processes to be had: all meshed in Blender", calls[0] == len(bodies) and all(map(same, want, map(arrays, objs))))
jobs._Server.__init__ = _init

check("a small import starts none", importmesh.workers_for(3, 60) == 0 and importmesh.workers_for(1, 5000) == 0)
n = importmesh.workers_for(500, 5000)
check("a large one at most eight, and leaves the machine two cores", n <= 8 and n <= max((os.cpu_count() or 1) - 2, 0), n)

# -- started before the file is read -----------------------------------------------------------
import tempfile
tmp = tempfile.mkdtemp()
def step_file(name, nb, nf):
    path = os.path.join(tmp, name)
    with open(path, "w") as f:
        f.write("ISO-10303-21;\nDATA;\n" + "".join(f"#{k + 1} = MANIFOLD_SOLID_BREP('',#9);\n" for k in range(nb))
                + "".join(f"#{k + 1000} = ADVANCED_FACE('',(#1),#2,.T.);\n" for k in range(nf)) + "ENDSEC;\n")
    return path
started.clear()
jobs._Server.__init__ = init
check("no workers ahead for a small file, or none", importmesh.ahead(step_file("small.step", 2, 40)) is None
      and importmesh.ahead(os.path.join(tmp, "none.step")) is None and not started)
large = step_file("large.step", 3, 3 * importmesh.FACES_EACH)
pool = importmesh.ahead(large)
n = importmesh.workers_for(3, 3 * importmesh.FACES_EACH)
check("a larger file gets its workers", len(started) == n and (pool is not None) == (n > 0), (len(started), n))
if pool is not None:
    with importmesh.Mesher(ctx, 3, 0, pool) as m:
        check("not needed after all: they end", m.pool is None and all(s.proc.poll() is not None for s in started))
started.clear()
try:
    si.import_into_scene(ctx, large)            # (its faces lead nowhere)
    failed = False
except Exception:
    failed = True
check("they end when the file can't be read", failed and len(started) == n and all(s.proc.poll() is not None for s in started),
      (failed, len(started)))
jobs._Server.__init__ = _init
__import__("shutil").rmtree(tmp)
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
