"""Export Drawing (SVG / DXF):  python3 tools/run_headless.py tests/test_drawexport.py

Orthographic views made from matrices (no window): a box seen from a corner
(9 edges seen, the 3 at the far bottom corner hidden), a cylinder from a
little above (its outlines, the back of the bottom rim hidden), a dimension
and a note (lines broken around labels), scale, both writers parsed back,
and the SVG imported into Blender."""
import os, re, sys, tempfile
import xml.etree.ElementTree as ET
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import store
from blender_nurbs import annotate as an, drawexport as dx, measurepin as pn

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
us = ctx.scene.unit_settings
us.system, us.scale_length = 'METRIC', 1.0


def ortho(d, W=1000, H=800, half=5.0, target=(0, 0, 0)):
    """An orthographic View looking along -d (d: toward the eye), Z up, half
    the width `half` units across."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    r = np.cross([0.0, 0, 1], d); r /= np.linalg.norm(r)
    u = np.cross(d, r)
    C = np.eye(4); C[:3, 0], C[:3, 1], C[:3, 2], C[:3, 3] = r, u, d, np.asarray(target, float) + 20 * d
    V = np.linalg.inv(C)
    Pm = np.diag([1.0 / half, 1.0 / (half * H / W), -0.01, 1.0]) @ V
    return dx.View(W, H, Pm, V, False)


def plen(L):
    return float(np.linalg.norm(np.diff(L, axis=0), axis=1).sum())


blf_ok = True
try:
    import blf
    w, h = blf.dimensions(0, "2 m")
    blf_ok = w > 0
except Exception as exc:
    blf_ok = False
check("text can be measured here (blf)", blf_ok)

# --- a box seen from a corner -----------------------------------------------------------------------------------
bpy.ops.nproto.add_primitive(kind="BOX", width=2, depth=1.5, height=1); Bx = ctx.active_object
ctx.view_layer.update()
bb = np.array([list(v) for v in Bx.bound_box]); lo, hi = bb.min(0), bb.max(0)
eyed = np.array([1.0, -2.0, 1.5])
vw = ortho(eyed)
corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
far = corners[np.argmin(corners @ eyed)]
dr = dx.build(ctx, vw, [Bx], annotations=False, hidden="DASHED")
vis = [L for ly, _, L in dr["lines"] if ly == "VISIBLE"]
hid = [L for ly, _, L in dr["lines"] if ly == "HIDDEN"]
check("box from a corner: 9 edges seen, 3 hidden (dashed), each one straight piece",
      len(vis) == 9 and len(hid) == 3 and all(len(L) == 2 for L in vis + hid), (len(vis), len(hid)))
o, k = vw.paper(1000.0, 1.0)
farpx = (vw.project(far)[0][0] - o) * k
check("... the hidden ones meet at the far bottom corner",
      all(min(np.linalg.norm(L - farpx, axis=1)) < 1e-6 for L in hid), farpx)
proj = lambda P: (vw.project(np.atleast_2d(P))[0] - o) * k           # noqa: E731
want = sorted(float(np.linalg.norm(proj(a) - proj(b))) for a in corners for b in corners
              if np.isclose(np.abs(a - b) > 1e-9, [1, 0, 0]).all() or np.isclose(np.abs(a - b) > 1e-9, [0, 1, 0]).all()
              or np.isclose(np.abs(a - b) > 1e-9, [0, 0, 1]).all())[::2]
got = sorted(plen(L) for L in vis + hid)
check("... their lengths: the edges as seen, in mm at 1:1 (1 m = 1000 mm)", np.allclose(got, want, atol=1e-6),
      (got, want))
check("... 1:1 in this view: 100 px a metre -> 10 mm a pixel", np.isclose(k, 10.0), k)
dr = dx.build(ctx, vw, [Bx], annotations=False, hidden="HIDE")
check("Hide: only the 9", len(dr["lines"]) == 9 and {ly for ly, _, _ in dr["lines"]} == {"VISIBLE"})
dr = dx.build(ctx, vw, [Bx], annotations=False, hidden="SHOW")
check("Show: all 12 drawn", len(dr["lines"]) == 12 and {ly for ly, _, _ in dr["lines"]} == {"VISIBLE"})
dr2 = dx.build(ctx, vw, [Bx], annotations=False, hidden="SHOW", scale=2.0)
check("Scale 1:2 halves every length", np.allclose(sorted(plen(L) for _, _, L in dr2["lines"]),
                                                   sorted(0.5 * plen(L) for _, _, L in dr["lines"])))
check("... and the world origin stays at 0", np.allclose(vw.paper(1000.0, 2.0)[0], vw.project([0, 0, 0])[0][0]))

# --- a cylinder from a little above: its outlines ----------------------------------------------------------------
bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=0.5, height=1.0, caps=True); Cy = ctx.active_object
Cy.location = (4.0, 0, 0); ctx.view_layer.update()
cb = np.array([list(v) for v in Cy.bound_box]); clo, chi = cb.min(0) + [4, 0, 0], cb.max(0) + [4, 0, 0]
vc = ortho([0.0, -1.0, 0.35], target=(4, 0, 0))
dr = dx.build(ctx, vc, [Cy], annotations=False, hidden="DASHED", sil=False)
dr_s = dx.build(ctx, vc, [Cy], annotations=False, hidden="DASHED", sil=True)
o, k = vc.paper(1000.0, 1.0)
cx = float(((vc.project([4.0, 0, 0])[0][0] - o) * k)[0])
extra = [L for ly, _, L in dr_s["lines"] if ly == "VISIBLE"][len([1 for ly, _, _ in dr["lines"] if ly == "VISIBLE"]):]
sx = sorted(float(np.mean(L[:, 0])) - cx for L in extra)
check("cylinder: its two outlines, at x = ±0.5 m (±500 mm) from its axis, vertical",
      len(extra) == 2 and np.allclose(sx, [-500, 500], atol=5.0)
      and all(np.ptp(L[:, 0]) < 5.0 for L in extra), (len(extra), sx))
check("... no line down its middle (its seam is no edge on a drawing)",
      not [L for _, _, L in dr_s["lines"] if np.ptp(L[:, 0]) < 5.0 and abs(np.mean(L[:, 0]) - cx) < 5.0],
      [np.round(L[[0, -1]]) for _, _, L in dr_s["lines"] if np.ptp(L[:, 0]) < 5.0])
hl = [L for ly, _, L in dr["lines"] if ly == "HIDDEN"]
zb = (vc.project([4.0, 0, clo[2]])[0][0] - o) * k
check("... the back half of the bottom rim hidden (one dashed piece, above its front)",
      len(hl) >= 1 and all(np.mean(L[:, 1]) > zb[1] for L in hl), [np.mean(L[:, 1]) for L in hl])
check("... the top rim all seen", not [L for L in hl if np.mean(L[:, 1]) > ((vc.project([4.0, 0, chi[2]])[0][0] - o) * k)[1]])

# --- annotations: a dimension and a note; lines broken around labels ----------------------------------------------
c0, c1 = np.array([lo[0], lo[1], hi[2]]), np.array([hi[0], lo[1], hi[2]])
an.ensure_styles(ctx.scene)
pd = an.add(ctx.scene, {"kind": "linear", "a": pn.point_ref(c0, Bx), "b": pn.point_ref(c1, Bx),
                        "frame": {"obj": Bx.name, "x": [1.0, 0, 0], "y": [0, 0, 1.0]}, "mode": "h", "off": 0.4})
mid = 0.5 * (np.array([lo[0], lo[1], lo[2]]) + np.array([hi[0], lo[1], lo[2]]))
pnote = an.add(ctx.scene, {"kind": "note", "a": pn.point_ref(c0, Bx), "lead": list(mid - c0)}, text="cut here")
pr = an.add(ctx.scene, {"kind": "radius", "a": pn.element_ref(("E", Cy.name, 0), at=np.array([4.5, 0, hi[2]])),
                        "lead": [0.4, 0, 0.4], "dia": True})
vf = ortho([0.2, -1.0, 0.25], target=(1.5, 0, 0))
dr = dx.build(ctx, vf, [Bx, Cy], hidden="HIDE")
texts = {t: (x, y, h) for _, _, x, y, h, t in dr["texts"]}
check("the dimension's text and the note's", "2 m" in texts and "cut here" in texts, list(texts))
check("a diameter keeps its Ø", any(t.startswith("Ø") for t in texts), list(texts))
o, k = vf.paper(1000.0, 1.0)
at = an.evaluate_pin(pd)["at"]
check("the text sits where the label is drawn", np.allclose(texts["2 m"][:2], (vf.project(at)[0][0] - o) * k, atol=1e-6),
      (texts["2 m"], (vf.project(at)[0][0] - o) * k))
dims = [L for ly, _, L in dr["lines"] if ly == "DIMENSIONS"]
check("its lines: the dimension line (broken at its text) and two extension lines, arrows as solids",
      len(dims) >= 4 and len(dr["solids"]) >= 2, (len(dims), len(dr["solids"])))
nx, ny, nh = texts["cut here"]
bottom = (vf.project(np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]]]))[0] - o) * k
pieces = [L for ly, _, L in dr["lines"] if ly == "VISIBLE"
          and np.all(np.abs(np.cross(L - bottom[0], bottom[1] - bottom[0]) / np.linalg.norm(bottom[1] - bottom[0])) < 1e-3)]
check("the front bottom edge runs under the note: broken into two pieces around it, the gap at the label",
      len(pieces) == 2 and min(plen(L) for L in pieces) > 0 and
      all(np.linalg.norm(L - [nx, ny], axis=1).min() > 0.5 * nh for L in pieces), [len(L) for L in pieces])
check("text height from the style (12 px, scaled like the model)", np.isclose(texts["2 m"][2], 0.7 * 12 * k), texts["2 m"])

# --- writers -----------------------------------------------------------------------------------------------------------
pdv = an.add(ctx.scene, {"kind": "note", "a": pn.point_ref(c1, Bx), "lead": [0.3, 0, 0.3]}, text="Δ 0.2 m ±")
dr = dx.build(ctx, vf, [Bx, Cy], hidden="DASHED")
svg = dx.to_svg(dr)
root = ET.fromstring(svg)
ns = "{http://www.w3.org/2000/svg}"
n_poly = len(root.findall(f".//{ns}polyline"))
check("SVG: parses, one polyline a line, arrows as polygons, texts", n_poly == len(dr["lines"])
      and len(root.findall(f".//{ns}polygon")) == len(dr["solids"]) and len(root.findall(f".//{ns}text")) == len(dr["texts"]),
      (n_poly, len(dr["lines"])))
check("... in millimetres, a dashed hidden group", root.get("width").endswith("mm")
      and root.find(f".//{ns}g[@id='hidden']").get("stroke-dasharray") is not None)
check("... Δ and Ø as they are (UTF-8)", "Δ 0.2 m ±" in svg and "Ø" in svg)
dxf = dx.to_dxf(dr)
lines = dxf.split("\n")
pairs = list(zip(lines[0::2], lines[1::2]))
check("DXF: group code / value pairs throughout, ASCII", all(c.strip().lstrip("-").isdigit() for c, _ in pairs)
      and all(ord(ch) < 128 for ch in dxf) and pairs[-1] == ("  0", "EOF"), pairs[-1])
ents = [v for c, v in pairs if c.strip() == "0"]
n_ent = ents.count("LINE") + ents.count("POLYLINE") - len(dr["frames"])
check("... one LINE or POLYLINE a line, SOLIDs, TEXTs; R12 with layers", n_ent == len(dr["lines"])
      and ents.count("SOLID") == len(dr["solids"]) and ents.count("TEXT") == len(dr["texts"])
      and ("  1", "AC1009") in pairs and all(("  2", ly) in pairs for ly in ("VISIBLE", "HIDDEN", "DIMENSIONS", "TEXT")),
      (n_ent, len(dr["lines"])))
check("... Ø as %%c, Δ as \\U+0394, ± as %%p", any(v.startswith("%%c") for c, v in pairs if c.strip() == "1")
      and "\\U+0394 0.2 m %%p" in dxf)
check("... the hidden layer dashed", "DASHED" in [v for c, v in pairs[pairs.index(("  2", "HIDDEN")):][:6]])

# --- pinned readings and combs --------------------------------------------------------------------------------------
ftop = max(range(len(list(store.get_brep(Bx).faces()))), key=lambda i: float(np.asarray(list(store.get_brep(Bx).faces())[i].centroid())[2]))
fbot = min(range(len(list(store.get_brep(Bx).faces()))), key=lambda i: float(np.asarray(list(store.get_brep(Bx).faces())[i].centroid())[2]))
pm = pn.add(ctx.scene, pn.element_ref(("F", Bx.name, ftop)), pn.element_ref(("F", Bx.name, fbot)))
pc = pn.add(ctx.scene, pn.element_ref(("E", Cy.name, 0)), comb=True)
pc.comb_samples = 40
dr = dx.build(ctx, vf, [Bx, Cy], hidden="HIDE")
texts = {t: (ly, c, x, y, h) for ly, c, x, y, h, t in dr["texts"]}
tm, tc = f"{pm.label}  {pn.text(ctx, pm)[0]}", f"{pc.label}  {pn.text(ctx, pc)[0]}"
check("a pinned reading and a comb export with their labels, as the view writes them", tm in texts and tc in texts
      and "all along" in tc, (tm, tc, list(texts)))
o, k = vf.paper(1000.0, 1.0)
pr_m = pn.pin_prims(ctx, pm, vf.q2, 1.0)
lb = pr_m["label"]
check("... the reading's text in the middle of its label box",
      np.allclose(texts[tm][2:4], (np.array([0.5 * (lb["x0"] + lb["x1"]), 0.5 * (lb["y0"] + lb["y1"])]) - o) * k, atol=1e-6))
ms = [(c, L) for ly, c, L in dr["lines"] if ly == "MEASURE"]
from blender_nurbs.measure import geometry
gl = sum(plen((vf.project(np.array(pl))[0] - o) * k) for pl in geometry(pn.reading(pm))[0])
check("... its lines on layer MEASURE, in black, Measure's own lines (less only the gap at labels)",
      ms and all(c == (0.0, 0.0, 0.0) for c, _ in ms) and 0.5 * gl <= sum(plen(L) for _, L in ms) <= gl + 1e-6,
      ([plen(L) for _, L in ms], gl))
cb_ = [(c, L) for ly, c, L in dr["lines"] if ly == "COMBS"]
pcp = pn.pin_prims(ctx, pc, vf.q2, 1.0)
nh, ne = len(pcp["segs"][0][2]) // 2, len(pcp["segs"][1][2]) // 2
lbs = [pr["label"] for _, pr in dx.annotation_prims(ctx, vf) + dx.reading_prims(ctx, vf) if pr["label"]]
def in_rect(a, b):
    return any(min(a[0], b[0]) <= r["x1"] + dx.LABEL_PAD and max(a[0], b[0]) >= r["x0"] - dx.LABEL_PAD and
               min(a[1], b[1]) <= r["y1"] + dx.LABEL_PAD and max(a[1], b[1]) >= r["y0"] - dx.LABEL_PAD for r in lbs)
hp = pcp["segs"][0][2]
clear = sum(1 for a, b in zip(hp[0::2], hp[1::2]) if not in_rect(a, b))
from blender_nurbs import diagnostics as dg
hairs = [L for c, L in cb_ if np.allclose(c, dg.COMB_HAIR[:3])]
env = [L for c, L in cb_ if np.allclose(c, dg.COMB_ENVELOPE[:3])]
check("... the comb on layer COMBS in its own colours (black ink or not): every hair clear of the labels, the envelope",
      clear <= len(hairs) <= nh and nh == len(pn.comb(pc)["P"]) and 0 < len(env) <= ne and clear > 10, (clear, len(hairs), nh, len(env), ne))
check("... the tightest point as a square (two solids), like the reading's points",
      sum(1 for ly, _, _ in dr["solids"] if ly == "COMBS") == 2 and sum(1 for ly, _, _ in dr["solids"] if ly == "MEASURE") >= 2)
dr_n = dx.build(ctx, vf, [Bx, Cy], hidden="HIDE", readings=False)
check("Readings and Combs off: none of them", not [1 for ly, _, _ in dr_n["lines"] if ly in ("MEASURE", "COMBS")]
      and tm not in [t for *_, t in dr_n["texts"]] and tc not in [t for *_, t in dr_n["texts"]])
pc.visible = False
check("a hidden pin is not exported", tc not in [t for *_, t in dx.build(ctx, vf, [Bx, Cy])["texts"]])
pc.visible = True
bpy.ops.nproto.add_primitive(kind="BOX", width=0.2, depth=0.2, height=0.2); Sm = ctx.active_object
Sm.location = (-2.0, 0, 0); ctx.view_layer.update()
ps = pn.add(ctx.scene, pn.point_ref(np.array([-2.0, 0, 0.1]), Sm), pn.point_ref(np.array([-2.0, 0, -0.1]), Sm))
pn.reading(ps); pn.text(ctx, ps)
bpy.data.objects.remove(Sm)
pr_s = pn.pin_prims(ctx, ps, vf.q2, 1.0)
check("a stale reading: drawn in the view (red, '(stale)') but not exported", pr_s is not None and pr_s["stale"]
      and "(stale)" in pr_s["label"]["text"] and not [t for *_, t in dx.build(ctx, vf, [Bx, Cy])["texts"] if "stale" in t],
      pr_s and pr_s["label"])
def unpin(label):
    ctx.scene.nproto_pins.remove(next(i for i, q in enumerate(ctx.scene.nproto_pins) if q.label == label))
unpin(ps.label)
svg = dx.to_svg(dr)
root = ET.fromstring(svg)
dxf = dx.to_dxf(dr)
pairs = list(zip(dxf.split("\n")[0::2], dxf.split("\n")[1::2]))
check("SVG groups and DXF layers MEASURE and COMBS", root.find(f".//{ns}g[@id='measure']") is not None
      and root.find(f".//{ns}g[@id='combs']") is not None and ("  2", "MEASURE") in pairs and ("  2", "COMBS") in pairs)
for lab in ("M1", "C1"):
    unpin(lab)

# --- fit to page (SVG) ------------------------------------------------------------------------------------------------
sr = [dx.standard_ratio(x) for x in (0.0473, 0.039, 0.04 * (1 - 1e-12), 0.1, 0.3, 0.45, 1.0, 1.7, 3.0, 7.0, 0.009, 0.0041, 0.00041)]
check("standard ratios: the next smaller of 1, 2, 5 x 10^n and 1:25, 1:250 ... (not 1:2.5 or 2.5:1)",
      np.allclose(sr, [0.04, 0.02, 0.04, 0.1, 0.2, 0.2, 1.0, 1.0, 2.0, 5.0, 0.005, 0.004, 0.0004])
      and [dx.ratio_text(r) for r in (0.02, 0.04, 0.004, 1.0, 5.0)] == ["1:50", "1:25", "1:250", "1:1", "5:1"], sr)
dr1 = dx.build(ctx, vw, [Bx], annotations=False, hidden="DASHED")
lo1, hi1 = dx.bounds(dr1, 0.0)
fd, (W, H), r = dx.fit(dr1, "A4", "AUTO", 10.0, True)
exact = min((297.0 - 20) / (hi1 - lo1)[0], (210.0 - 20 - 2 * dx.NOTE_MM) / (hi1 - lo1)[1])
check("box on A4: landscape, at the standard scale just under the exact fit", (W, H) == (297.0, 210.0)
      and r == dx.standard_ratio(exact) and r <= exact and r > exact / 2.5, (r, exact))
check("... every line exactly that much smaller (a measurable scale)",
      np.allclose(sorted(plen(L) for _, _, L in fd["lines"]), sorted(r * plen(L) for _, _, L in dr1["lines"])))
lo2, hi2 = dx.bounds(fd, 0.0)
check("... it fits inside the margins", np.all(hi2 - lo2 <= [277.0, 190.0 - 2 * dx.NOTE_MM]), hi2 - lo2)
svg = dx.to_svg(fd)
root = ET.fromstring(svg)
ns = "{http://www.w3.org/2000/svg}"
note = root.find(f".//{ns}text[@id='scale']")
check("... the SVG is the A4 page, with its scale noted", root.get("width") == "297.000mm" and root.get("height") == "210.000mm"
      and note is not None and note.text == dx.ratio_text(r), (root.get("width"), note is not None and note.text))
pts = np.array([[float(v) for v in p.split(",")] for pl in root.iter(ns + "polyline") for p in pl.get("points").split()])
check("... all its lines on the page, inside the margins, and centred across",
      pts[:, 0].min() >= 10 - 1e-6 and pts[:, 0].max() <= 287 + 1e-6 and pts[:, 1].min() >= 10 - 1e-6
      and pts[:, 1].max() <= 200 + 1e-6 and abs(0.5 * (pts[:, 0].min() + pts[:, 0].max()) - 148.5) < 1e-6,
      (pts.min(0), pts.max(0)))
fd2, wh2, r2 = dx.fit(dr1, "A4", "AUTO", 10.0, False)
check("Standard Scale off: as large as fits", np.isclose(r2, exact), (r2, exact))
fd3, wh3, r3 = dx.fit(dr1, "A3", "PORTRAIT", 10.0, True)
check("A3 portrait: 297 x 420", wh3 == (297.0, 420.0) and r3 >= r)
tall = dx.scaled(dr1, 1.0)
tall["lines"] = [(ly, c, L[:, ::-1]) for ly, c, L in dr1["lines"]]
check("Auto: a tall drawing goes on a portrait page", dx.fit(tall, "A4")[1] == (210.0, 297.0))
fds, _, rs = dx.fit(dx.build(ctx, vw, [Bx], annotations=False, scale=10.0), "A4", scale=10.0)
check("drawn at 1:10 first: the same ratio to the model", np.isclose(rs, r), (rs, r))
pv = dict(dr1, scaled=False)
fp, _, rp = dx.fit(pv, "A4", standard=True)
check("a perspective picture: fitted as large as it goes, 'Not to scale'", rp is None and fp["note"] == "Not to scale"
      and np.isclose(max((dx.bounds(fp, 0.0)[1] - dx.bounds(fp, 0.0)[0]) / [277.0, 190.0 - 2 * dx.NOTE_MM]), 1.0))
fa, _, ra = dx.fit(dr, "A3")
check("with annotations: texts, arrows and their places scale with the rest", len(fa["texts"]) == len(dr["texts"]) > 0
      and all(np.isclose(a[4], ra * b[4]) and np.isclose(a[2], ra * b[2]) for a, b in zip(fa["texts"], dr["texts"]))
      and np.allclose(np.array(fa["solids"][0][2]), ra * np.array(dr["solids"][0][2])), ra)

tmp = tempfile.mkdtemp()
p_svg = os.path.join(tmp, "view.svg")
open(p_svg, "w", encoding="utf-8").write(svg)
open(os.path.join(tmp, "view.dxf"), "w", encoding="ascii", newline="\n").write(dxf)
print("files in", tmp)
before = set(bpy.data.objects)
try:
    bpy.ops.import_curve.svg(filepath=p_svg)
    got = [o for o in bpy.data.objects if o not in before]
    check("Blender imports the SVG: curves for its lines", len(got) > 0 and all(o.type == 'CURVE' for o in got), len(got))
except AttributeError:
    print("SKIP Blender's SVG importer is not here")

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
