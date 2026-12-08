"""BREP to Mesh UV islands (uvislands): faces joined across smooth edges, flattened with little stretch,
unmirrored, laid out without overlaps, seams only where the UVs jump:
    blender -b --factory-startup --python tests/test_brep_mesh_uv.py"""
import json, os, sys, time
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import brep_mesh, store, uvislands

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)

def box_with_fillets(pick=None, r=0.3):
    bpy.ops.nproto.add_primitive(kind="BOX", width=2, depth=2, height=2, degree="0")
    o = ctx.active_object
    br = store.get_brep(o)
    edges = list(br.edges())
    ids = []
    for i in store.shared_edges(o):
        e = edges[i]
        a = np.array(e.start_vertex().point() if callable(e.start_vertex().point) else e.start_vertex().point, float)
        b = np.array(e.end_vertex().point() if callable(e.end_vertex().point) else e.end_vertex().point, float)
        if pick is None or pick(a, b):
            ids.append(i)
    bpy.ops.nproto.edge_fillet(inputs=json.dumps([[o.name, f"E{i}"] for i in ids]), radius=r)
    return ctx.active_object

def study(o, **kw):
    t0 = time.perf_counter()
    me, m = brep_mesh.mesh_from_brep(store.get_brep(o), "T_" + o.name, **kw)
    dt = time.perf_counter() - t0
    d = uvislands.mesh_data(me)
    d["_lp"], d["_nc"] = uvislands._next_corner(d["ls"], d["lt"])
    piece = m.uv_report.get("pieces")
    worst, mirrored, boxes = 0.0, 0, []
    for k in np.unique(piece):
        polys = np.unique(d["_lp"][piece == k])
        st, fl, mir = uvislands.stretch(d, polys, d["UV"])
        if m.uv_report and k >= 0:
            worst = max(worst, st)
            mirrored += bool(mir) or fl > 1e-3
        rows = piece == k
        boxes.append((d["UV"][rows].min(axis=0), d["UV"][rows].max(axis=0)))
    overlap = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            lo = np.maximum(boxes[i][0], boxes[j][0])
            hi = np.minimum(boxes[i][1], boxes[j][1])
            if (hi - lo > 1e-9).all():
                overlap += 1
    seams = int(sum(e.use_seam for e in me.edges))
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me)
    open_edges = sum(1 for e in bm.edges if len(e.link_faces) != 2)
    bm.free()
    P = np.array([v.co for v in me.vertices])
    q = np.round(P / (1e-7 * float(np.linalg.norm(P.max(0) - P.min(0))))).astype(np.int64)
    dups = len(P) - len(np.unique(q, axis=0))
    sharp = int(sum(e.use_edge_sharp for e in me.edges))
    r = dict(m.uv_report)
    r.pop("pieces", None)
    r.update(open=open_edges, dups=dups, worst=round(worst, 4), mirrored=mirrored, overlap=overlap, seams=seams, sharp=sharp,
             time=round(dt, 2), me=me)
    return r

clear()
fb = box_with_fillets()
ch = study(fb)
pf = study(fb, islands="FACES")
print("filleted box chains", {k: v for k, v in ch.items() if k != "me"})
print("filleted box per face", {k: v for k, v in pf.items() if k != "me"})
check("filleted box: far fewer islands than faces, joined islands within the stretch limit",
      ch["islands"] <= ch["faces"] // 3 and ch["worst"] <= 0.08 * 1.5, str(ch["islands"]))
check("filleted box: no mirrored or flipped islands, no overlapping island boxes",
      ch["mirrored"] == 0 and ch["overlap"] == 0)
check("filleted box: fewer seams than per face", ch["seams"] < pf["seams"], f"{ch['seams']} vs {pf['seams']}")
check("per face: one island per face, laid out without overlaps", pf["islands"] == pf["faces"] and pf["overlap"] == 0)

clear()
vb = box_with_fillets(pick=lambda a, b: abs(a[2] - b[2]) > 1.0)       # the four vertical edges
cv = study(vb)
print("box, vertical fillets", {k: v for k, v in cv.items() if k != "me"})
me = cv["me"]
check("vertical fillets: the side ring unrolls into one or two sheets with (almost) no stretch, caps apart",
      cv["islands"] <= 4 and cv["worst"] < 0.01 and cv["mirrored"] == 0 and cv["overlap"] == 0)

clear()
bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=1.0, height=2.0, caps=True)
cy = study(ctx.active_object)
print("cylinder", {k: v for k, v in cy.items() if k != "me"})
check("cylinder: side cut at its seam and flattened to an exact rectangle, caps apart, 3 islands",
      cy["islands"] == 3 and cy["worst"] < 0.01 and cy["overlap"] == 0 and cy["mirrored"] == 0)

clear()
bpy.ops.nproto.add_primitive(kind="SPHERE")
sp = study(ctx.active_object)
print("sphere", {k: v for k, v in sp.items() if k != "me"})
check("sphere: one island, its own (u, v)", sp["islands"] == 1)

# concave flat faces (an L block, its inner corner filleted): Blender's triangles, not fans, so nothing reads as
# flipped, and the inner walls + fillet unroll into one straight sheet
clear()
bpy.ops.nproto.add_primitive(kind="BOX", width=2, depth=2, height=2, degree="0")
la = ctx.active_object
bpy.ops.nproto.add_primitive(kind="BOX", width=2, depth=2, height=4, degree="0")
lc = ctx.active_object
lc.location = (1.0, 1.0, 0.0)
ctx.view_layer.update()
bpy.ops.nproto.boolean(operation="DIFFERENCE", names=json.dumps([la.name, lc.name]))
lb = ctx.active_object
br = store.get_brep(lb)
edges = list(br.edges())
def _pt(v):
    p = v.point
    return np.array(p() if callable(p) else p, float)
inner = [i for i in store.shared_edges(lb)
         if np.linalg.norm(_pt(edges[i].start_vertex())[:2]) < 1e-6 and np.linalg.norm(_pt(edges[i].end_vertex())[:2]) < 1e-6]
bpy.ops.nproto.edge_fillet(inputs=json.dumps([[lb.name, f"E{i}"] for i in inner]), radius=0.3)
lf = ctx.active_object
lr = study(lf)
print("L block, inner fillet", {k: v for k, v in lr.items() if k != "me"}, "inner edges", inner)
check("L block: inner walls + fillet one sheet, L faces unmirrored, no flips, no overlaps",
      len(inner) == 1 and lr["joined"] >= 2 and lr["worst"] < 0.01 and lr["mirrored"] == 0 and lr["overlap"] == 0)

# closed solids mesh closed: every edge between two faces, no doubled vertices (two faces'
# grid lines asking for one edge point a hair apart once left both, unwelded)
for nm, rr in (("filleted box", ch), ("vertical fillets", cv), ("cylinder", cy), ("sphere", sp), ("L block", lr)):
    check(f"{nm}: welded and closed", rr["open"] == 0 and rr["dups"] == 0, f"open {rr['open']} dups {rr['dups']}")

# Quads Along Trims: a hole through a cylinder's side (a trim across its grid) gets a row of quads, the caps'
# circles (trims along its grid lines) meet the grid in quads; the mesh stays closed, the slivers go
import math
def slivers(me, deg=10.0):
    bm = bmesh.new(); bm.from_mesh(me)
    n = sum(1 for f in bm.faces if len(f.verts) <= 4 and min(l.calc_angle() for l in f.loops) < math.radians(deg))
    opn = sum(1 for e in bm.edges if len(e.link_faces) != 2)
    bm.free()
    return n, opn

import bmesh
clear()
bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=1.0, height=2.0, caps=True)
ca = ctx.active_object
bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=0.4, height=4.0, caps=True)
cb = ctx.active_object
cb.rotation_euler = (math.radians(90), 0, 0)
ctx.view_layer.update()
bpy.ops.nproto.boolean(operation="DIFFERENCE", names=json.dumps([ca.name, cb.name]))
ch_ = ctx.active_object
mq = brep_mesh.Mesher(store.get_brep(ch_), *brep_mesh.DETAIL["MEDIUM"]).run()
m0 = brep_mesh.Mesher(store.get_brep(ch_), *brep_mesh.DETAIL["MEDIUM"], trim_quads=False).run()
band = sum(1 for p in mq.polys if p[4] == "band")
meq, _ = brep_mesh.mesh_from_brep(store.get_brep(ch_), "TQ")
me0, _ = brep_mesh.mesh_from_brep(store.get_brep(ch_), "T0", trim_quads=False)
(sq, oq), (s0, o0) = slivers(meq), slivers(me0)
check("trim quads: a row of quads along the holes, far fewer slivers, closed",
      band >= 40 and sq <= s0 // 2 and oq == 0 and o0 == 0, f"band {band} slivers {s0} -> {sq}")
# the side's seam (a trimmed face's own edge on both sides) takes a point where each grid line crosses
# it, as an untrimmed face's does -- with its ends alone the cells along it end in fans
seam_pts = []
for f_ in store.get_brep(ch_).faces():
    for loop in f_.boundary_loops():
        used = [e for e, _ in loop]
        seam_pts += [len(mq._edges[e][0]) for e in set(used) if used.count(e) > 1 and e in mq._edges]
check("trim quads: a trimmed face's seam sampled where its grid lines cross it",
      len(seam_pts) > 0 and min(seam_pts) > 2 and max(seam_pts) >= 5, f"seam points {seam_pts}")
# its side's cells stay far longer than wide after the added lines (at most six per cell): meshed again
# with lines enough for 3:1 cells, the triangles from the rings to the grid lose their thin ones
check("trim quads: long cells by the row meshed again at 3:1 (its seam sampled afresh), slivers at most 2",
      sq <= 2, f"slivers {sq}")
check("trim quads: the re-meshed side's seam has a point per new line", max(seam_pts) >= 12, f"seam points {seam_pts}")
check("trim quads: no loose points (the seam's first sampling dropped)",
      not any(c == 0 for c in np.bincount(np.array([v for p_ in meq.polygons for v in p_.vertices]),
                                          minlength=len(meq.vertices))))
U2_, V2_ = brep_mesh._cap_aspect([0.0, 1.0], 1.0, np.linspace(0, 1, 41), 1.0, most=24)
check("cap aspect: past six lines a cell when asked (3:1)", len(U2_) == 15, f"{len(U2_)} lines")
bm_ = bmesh.new(); bm_.from_mesh(meq)
ang = np.degrees([min(l.calc_angle() for l in f.loops) for f in bm_.faces if len(f.verts) <= 4])
bm_.free()
check("trim quads: graded from the row to the grid (5 % of the faces' smallest angles above 15 degrees)",
      np.percentile(ang, 5) > 15.0, f"{np.percentile(ang, 5):.1f}")

clear()
bpy.ops.nproto.add_primitive(kind="SPHERE")
sa = ctx.active_object
bpy.ops.nproto.add_primitive(kind="BOX", width=2, depth=2, height=2, degree="0")
sb = ctx.active_object
sb.location = (0.6, 0.6, 0.6)
ctx.view_layer.update()
bpy.ops.nproto.boolean(operation="DIFFERENCE", names=json.dumps([sa.name, sb.name]))
mes, _ = brep_mesh.mesh_from_brep(store.get_brep(ctx.active_object), "TS")
check("trim quads: a sphere cut by a box (trims at a pole) stays closed", slivers(mes)[1] == 0)

# the grid cut by a trim sampled where its lines cross it: the lines run on to the hole, the cells it
# cuts are quads (no fans), nodes right at the trim snapped onto it
from mathutils import geometry as mgeom
t_ = np.linspace(0.0, 2.0 * math.pi, 2001)
circ = np.stack([5.0 + 2.6 * np.cos(t_), 5.0 + 2.6 * np.sin(t_)], axis=1)
req = sorted(brep_mesh._index_requests(circ, t_))
hole = np.stack([5.0 + 2.6 * np.cos(req), 5.0 + 2.6 * np.sin(req)], axis=1)[::-1]   # clockwise
outer = np.array([(x, 0.0) for x in range(10)] + [(10.0, y) for y in range(10)] +
                 [(10.0 - x, 10.0) for x in range(10)] + [(0.0, 10.0 - y) for y in range(10)])
loops = [outer, hole]
cut = brep_mesh._grid_cut(loops, loops, lambda I: np.asarray(I, float))
ok_cut = cut is not None
if ok_cut:
    nodes, cedges = cut
    rings, k_ = [], 0
    for L in loops:
        rings.append(list(range(k_, k_ + len(L))))
        k_ += len(L)
    coords = [tuple(c) for c in np.vstack(loops)] + [tuple(c) for c in nodes]
    vs, _, fs, orig, _, _ = mgeom.delaunay_2d_cdt(coords, cedges, rings, 2, 1e-9, True)
    cells = brep_mesh._cell_quads(vs, fs, orig, cedges, rings)
    nq = sum(1 for k, _ in cells if k == "band")
    near = [fc for k, fc in cells if k == "curved"
            and min(np.hypot(vs[j][0] - 5.0, vs[j][1] - 5.0) for j in fc) < 2.7]
    ang = []
    for _, fc in cells:
        X = np.array([vs[j] for j in fc], float)
        a, b = np.roll(X, -1, 0) - X, np.roll(X, 1, 0) - X
        ang.append(np.degrees(np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1)
                                                / np.linalg.norm(b, axis=1), -1, 1))).min())
    check("grid cut: lines run on to the trim, cut cells quads, no slivers",
          nq >= 70 and len(near) <= 12 and min(ang) > 25.0,
          f"quads {nq} triangles at the hole {len(near)} min angle {min(ang):.1f}")
else:
    check("grid cut: lines run on to the trim, cut cells quads, no slivers", False, "no cut")

# one trim edge that runs straight along a grid line and then turns round (a slot's side and its end):
# the grid lines crossing its straight run give it points there, its round gets none; an edge straight
# all the way (a curve to the face across) gets none either
Ug, Vg = np.linspace(0.0, 1.0, 11), np.linspace(0.0, 1.0, 11)
st = np.stack([np.linspace(0.05, 0.55, 201), np.full(201, 0.5)], axis=1)
a_ = np.linspace(0.0, 0.5 * math.pi, 101)[1:]
rd = np.stack([0.55 + 0.3 * np.sin(a_), 0.2 + 0.3 * np.cos(a_)], axis=1)
Qr = np.vstack([st, rd]); tr_ = np.arange(len(Qr), dtype=float)
xr = brep_mesh._run_crossings(tr_, Qr, Ug, Vg, 1.0, 1.0, (False, False), (1.0, 1.0))
xs = brep_mesh._run_crossings(np.arange(201.0), st, Ug, Vg, 1.0, 1.0, (False, False), (1.0, 1.0))
check("trim runs: grid lines crossing a trim's straight run give it points, its round and an all-straight edge none",
      len(xr) == 5 and max(xr) < 200 and xs == [], f"run {np.round(xr, 1).tolist()} straight {xs}")

# the operator: Pack keeps the islands in 0-1
clear()
fb = box_with_fillets()
bpy.ops.object.select_all(action='DESELECT')
fb.select_set(True)
ctx.view_layer.objects.active = fb
r = bpy.ops.nproto.brep_to_mesh(pack=True)
dst = ctx.active_object
UV = np.array([d.uv[:] for d in dst.data.uv_layers["UVMap"].data])
check("operator: packed into 0-1, islands reported", r == {'FINISHED'} and UV.min() >= 0 and UV.max() <= 1
      and brep_mesh.LAST.get("islands", 0) > 0, str(brep_mesh.LAST.get("islands")))

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
