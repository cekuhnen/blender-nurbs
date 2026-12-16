"""Finished kernel jobs are remembered (a rebuild runs only the steps whose inputs changed), and Trim starts its
job while the regions are previewed:
    blender -b --factory-startup --python tests/test_step_memory.py"""
import glob, json, os, sys, tempfile, types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bpy
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, fileload, jobs, ops_trim, steps, store

ctx = bpy.context
ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)


ran = []                                  # the op of every job really sent to a worker
send0 = jobs._Server.send
def send(self, jpath):
    with open(jpath) as f:
        ran.append(json.load(f)["op"])
    return send0(self, jpath)
jobs._Server.send = send
def count(f):
    del ran[:]
    f()
    return list(ran)
text = lambda o: o[store.PROP_BREP]
xf = jobs.xform

# -- a body with steps ------------------------------------------------------------------------
bpy.ops.nproto.add_primitive(kind="BOX")
box = ctx.active_object
mids = [[0.5 * (x + y) for x, y in zip(e[0], e[-1])] for e in store.display(box)["edges"]]      # (straight edges)
far = max(range(len(mids)), key=lambda i: sum((x - y) ** 2 for x, y in zip(mids[i], mids[0])))
for m, r in ((mids[0], 0.1), (mids[far], 0.2)):
    features.push_step(box, "edge_fillet", [], {"mids_local": [m], "radius": r, "shape": "CIRCULAR"},
                       base_text=None if features.PROP_STACK in box else text(box))
rebuild = lambda: features.rebuild(box, ctx, force=True)
jobs.forget()
first = count(rebuild)
t1 = text(box)
check("a first rebuild runs every step", first == ["edge_fillet"] * 2, first)
again = count(rebuild)
check("the same rebuild again runs none, and gives the same body", again == [] and text(box) == t1, again)

def radius(k, r):
    st = features.stack(box)
    st[k]["params"]["radius"] = r
    features._write_stack(box, st)
    rebuild()
last = count(lambda: radius(1, 0.25))
quick = text(box)
jobs.forget()
rebuild()
check("changing the last step runs that one only; the body is the one a full rebuild gives",
      last == ["edge_fillet"] and quick == text(box) and quick != t1, last)
check("changing the first step runs both", count(lambda: radius(0, 0.15)) == ["edge_fillet"] * 2)
back = count(lambda: (radius(0, 0.1), radius(1, 0.2)))
check("back to the first settings: the first body", text(box) == t1, back)
rims = box.get(steps.PROP_RIMS)
del box[steps.PROP_RIMS]
none = count(rebuild)
check("a remembered fillet still notes its faces on the object", none == [] and box.get(steps.PROP_RIMS) == rims, none)

from blender_nurbs import history
def cost():
    history._build(box, live=False, force=True)
    return history._cost[box.name]
jobs.forget()
fresh = cost()
said = []
n = count(lambda: said.append(cost()))
took = sum(m[3] for m in jobs._memory.values())
check("a rebuild from memory is not taken for a quick one (which results stay live goes by its cost)",
      n == [] and took > 0 and said[0] >= took, (n, round(fresh, 3), round(said[0], 3), round(took, 3)))

# -- what the key covers ----------------------------------------------------------------------
bpy.ops.nproto.add_primitive(kind="PLANE")
sheet = ctx.active_object
flip = lambda o=None, **kw: jobs.run("flip", {"target": o or sheet}, ["result"], **kw)
jobs.forget()
res, out = flip()
res["faces"] = out["result"] = "changed by the caller"
hit = []
n = count(lambda: hit.append(flip()))
check("what a caller does to its result does not reach the remembered one",
      n == [] and hit[0][0]["faces"] == 1 and "caller" not in hit[0][1]["result"], n)
x = dict(xf(sheet), loc=[1.0, 0.0, 0.0])
check("another place, setting or shape is another job",
      count(lambda: flip((text(sheet), x))) == ["flip"] and count(lambda: flip(extra=1)) == ["flip"]
      and count(lambda: flip((text(sheet) + "\n", xf(sheet)))) == ["flip"])
bad = []
def fails():
    try:
        jobs.run("flip", {"target": box}, ["result"])
    except jobs.JobError as exc:
        bad.append(str(exc))
check("a failed job is not remembered", count(lambda: (fails(), fails())) == ["flip"] * 2 and len(bad) == 2, bad)

jobs.forget()
keep, jobs.MEMORY = jobs.MEMORY, 0
size = len(flip()[1]["result"])
check("nothing is kept past the limit", not jobs._memory)
jobs.MEMORY = int(3.5 * size)
for i in range(3):
    flip(extra=i)
flip(extra=0)                             # used again: 1 is now the longest unused
flip(extra=3)
check("past the limit the longest unused goes", count(lambda: flip(extra=0)) == [] and count(lambda: flip(extra=1)) == ["flip"])
jobs.MEMORY = keep
fileload.flush()
check("opening a file empties it", not jobs._memory)

# -- a job started ahead ----------------------------------------------------------------------
left = lambda: glob.glob(os.path.join(tempfile.gettempdir(), "nproto_ahead_*"))
was = set(left())
new = lambda: set(left()) - was
plain = flip()
jobs.forget()
early = []
n = count(lambda: (jobs.ahead("flip", {"target": sheet}, ["result"]), early.append(flip())))
check("a job started ahead is taken, not run again", n == ["flip"] and early[0] == plain and jobs._ahead[0] is None, n)
jobs.forget()
n = count(lambda: (jobs.ahead("flip", {"target": sheet}, ["result"]), jobs.ahead("flip", {"target": sheet}, ["result"])))
p1 = jobs._ahead[0][1].proc
jobs.ahead("flip", {"target": sheet}, ["result"], extra=5)
check("asked twice it runs once; another one takes its place", n == ["flip"] and p1.poll() is not None)
check("other inputs do not take it", count(flip) == ["flip"] and jobs._ahead[0] is not None)
dead = jobs._ahead[0][1]
dead.proc.kill()
dead.proc.wait()
while dead.lines.get(timeout=5) is not None:      # (it may have answered before: that line is thrown away)
    pass
dead.lines.put(None)
check("one that died: the job runs as usual", count(lambda: flip(extra=5)) == ["flip"] and jobs._ahead[0] is None)
jobs.ahead("flip", {"target": box}, ["result"])
del bad[:]
fails()
check("one that failed: the usual error", len(bad) == 1 and "nothing to flip" in bad[0], bad)
jobs.ahead("flip", {"target": sheet}, ["result"], extra=6)
p1 = jobs._ahead[0][1].proc
jobs.drop_ahead()
check("dropped: its process and its files are gone", p1.poll() is not None and not new(), new())

# -- Trim ---------------------------------------------------------------------------------------
sheet.scale = (2, 2, 1)
bpy.ops.curve.primitive_bezier_circle_add(radius=0.4, location=(sheet.location.x, sheet.location.y, 1))
circle = ctx.active_object
ctx.view_layer.update()
start = text(sheet)
import inspect
Trim = ops_trim.NPROTO_OT_trim
for action in ("KEEP", "DELETE", "SPLIT"):
    jobs.forget()
    op = types.SimpleNamespace(_target=sheet, target=sheet.name, _cuts=[(circle, "S0")], action=action,
                               scope="THROUGH", projection="CURVE", extend=True, reach="BOTH", through=False,
                               ref_point=tuple(sheet.location), normal=(0.0, 0.0, 1.0), view_dir=(0.0, 0.0, -1.0),
                               report=lambda kind, msg: print("report", kind, msg))
    for name, f in inspect.getmembers(Trim, inspect.isfunction):
        if name in ("_job_inputs", "_show_regions", "_sync_regions", "_marks_action", "_trim_job", "_trim_ahead"):
            setattr(op, name, types.MethodType(f, op))
    n1 = count(lambda: op._show_regions(ctx))
    op._keep = [not k for k in op._keep]          # (a click on each region)
    n2 = count(op._trim_ahead)
    marks, act = op._marks_action()
    args = dict(target=sheet.name, cutters=json.dumps([[circle.name, "S0"]]), marks=json.dumps(marks), action=act,
                ref_point=op.ref_point, normal=op.normal, view_dir=op.view_dir, projection="CURVE", extend=True)
    made = []
    def trim():
        before = set(bpy.data.objects)
        r = bpy.ops.nproto.trim(**args)
        made[:] = [r, text(sheet)] + [text(o) for o in set(bpy.data.objects) - before]
        for o in set(bpy.data.objects) - before:
            bpy.data.objects.remove(o)
        sheet.select_set(True)
        ctx.view_layer.objects.active = sheet
        bpy.ops.nproto.untrim()
    n3 = count(trim)
    with_preview = list(made)
    jobs.forget()
    n4 = count(trim)
    check(f"Trim, {action}: the job starts with the preview, Enter runs none, the result is the one without a preview",
          n1 == ["split", "trim"] and n2 == ["trim"] and "trim" not in n3 and "trim" in n4
          and with_preview == made and made[0] == {'FINISHED'} and made[1] != start
          and len(made) == (3 if act == "SPLIT" else 2) and text(sheet) == start, (n1, n2, n3, n4, len(made)))

left_procs = [s.proc for s in jobs._spares]
jobs.ahead("flip", {"target": sheet}, ["result"], extra=7)
left_procs.append(jobs._ahead[0][1].proc)
jobs.shutdown()
check("switching off ends every process", all(p.poll() is not None for p in left_procs) and not new() and not jobs._memory)

print("\nALL PASSED" if ok else "\nFAILED")
sys.stdout.flush()
if not ok:
    sys.exit(1)
