"""Pinned measurements: readings kept in the file that follow the model.

P in Measure (or the pin in the Analyze panel's Selection box) pins what is
measured: one thing's own reading (a circle's radius, a point's X Y Z, a
face's radii at a point) or what two things measure against each other.
A pin stores what it measures, not the numbers:

* a point: its position, in the local space of the object it was snapped to
  (it moves with that object), else in world space;
* a surface edge or a face: the object, its index and a point on it (local
  space), found again after a rebuild renumbers them (subsel's anchors);
* a curve spline: the object and the spline.

So a pin re-measures whenever its objects change or move, and is drawn
in the 3D view with its value (Analyze > Measurements lists them, the
header's ruler shows / hides them all). When what it measured is gone (the
object deleted, the face no longer there) it says *stale* and keeps its last
value. Pins live in the scene (Scene.nproto_pins), are saved with the file
and take part in undo. Nothing in the model changes.

A comb pin (K in Measure, or the comb in the Selection box) keeps a
curvature comb on one curve, surface edge or trim edge, Alias's Curve
Curvature locator: hairs, envelope and knot ticks (diagnostics' comb), its
own Scale and Samples, and the tightest and widest radius along it, the
tightest marked. It follows the edge through rebuilds like the other pins.
"""

import json
import uuid

import numpy as np

import bpy
from bpy.props import BoolProperty, CollectionProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from . import store

COL_PIN = (0.55, 0.85, 1.0, 1.0)
COL_STALE = (1.0, 0.45, 0.4, 1.0)
_cache = {}                 # pin id -> (key, reading or None)
_last = {}                  # pin id -> (reading, label anchor): the last good reading, kept while stale


# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------

class NPROTO_PG_measure_pin(bpy.types.PropertyGroup):
    """A pinned measurement (what it measures, as JSON in data)."""
    label: StringProperty(name="Name", default="")
    visible: BoolProperty(name="Show", default=True, description="Show this measurement in the 3D view",
                          update=lambda s, c: _redraw())
    data: StringProperty(default="{}")
    comb_scale: FloatProperty(name="Scale", default=1.0, min=0.01, soft_max=10.0,
                              description="Comb length: at 1 the longest hair is a fifth of the curve's size",
                              update=lambda s, c: _redraw())
    comb_samples: IntProperty(name="Samples", default=200, min=8, max=2000, description="Hairs along the curve",
                              update=lambda s, c: _redraw())
    tol: FloatProperty(name="Tolerance", default=0.0, min=0.0, subtype='DISTANCE', unit='LENGTH',
                       description="A deviation's tolerance: needles beyond it orange, within it green (0: none)",
                       update=lambda s, c: _redraw())
    text: StringProperty(name="Text", default="<>", update=lambda s, c: _redraw(),
                         description="An annotation's text: <> is its value, {name} its object, {D1} another's value")
    style: StringProperty(name="Style", default="", update=lambda s, c: _redraw(),
                          description="The annotation style it is drawn with")
    collection: PointerProperty(type=bpy.types.Collection, name="Collection", update=lambda s, c: _redraw(),
                                description="The collection it belongs to: it shows and hides with it")
    select: BoolProperty(name="Select", default=False, update=lambda s, c: _redraw(),
                         description="Selected (Select by Type, a click on its label or row)")


def _redraw():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == 'VIEW_3D':
                a.tag_redraw()


def pins(scene):
    return getattr(scene, "nproto_pins", None) or []


def _M(obj):
    from . import geom
    return np.array(geom.world_matrix(obj), float)


def _to_local(obj, P):
    return (np.linalg.inv(_M(obj)) @ np.r_[np.asarray(P, float), 1.0])[:3]


def _to_world(obj, q):
    return (_M(obj) @ np.r_[np.asarray(q, float), 1.0])[:3]


def point_ref(P, obj=None):
    """A point, kept in obj's local space (it follows obj) or in world space."""
    if obj is not None:
        return {"t": "point", "obj": obj.name, "co": [float(x) for x in _to_local(obj, P)]}
    return {"t": "point", "obj": "", "co": [float(x) for x in P]}


def element_ref(key, at=None):
    """A ref for a measurepair element key ("L", object, ref) / ("F", object, face)
    or the readout's ("E", object, edge) / ("S", object, spline); at: the world
    point a one-thing reading was taken at (a face's radii, a curve's curvature)."""
    from . import subsel
    t, name, i = key[0], key[1], key[2]
    obj = bpy.data.objects.get(name)
    if obj is None:
        return None
    if t == "E":
        t, i = "L", f"E{i}"
    elif t == "S":
        t = "L"
    ref = {"t": t, "obj": name}
    if t == "L":
        ref["ref"] = i
        if str(i).startswith("E") and store.is_nurbs(obj):
            ref["anchor"] = subsel._anchor(obj, "EDGE", int(str(i)[1:]))
    else:
        ref["i"] = int(i)
        ref["anchor"] = subsel._anchor(obj, "FACE", int(i))
    if at is not None:
        ref["at"] = [float(x) for x in _to_local(obj, at)]
    return ref


def add(scene, a, b=None, diameter=False, label="", comb=False):
    """Pin a reading of ref a (and b), or a curvature comb on ref a (a curve /
    edge): the new pin."""
    p = scene.nproto_pins.add()
    d = {"id": uuid.uuid4().hex[:12], "a": a, "b": b, "dia": bool(diameter)}
    if comb:
        d["comb"] = True
    p.data = json.dumps(d)
    c = "C" if comb else "M"
    n = 1 + max([int(q.label[1:]) for q in scene.nproto_pins if q.label[:1] == c and q.label[1:].isdigit()] or [0])
    p.label = label or f"{c}{n}"
    from . import annotmanage
    annotmanage.assign(scene, p, _objects(d))
    _redraw()
    return p


def is_comb(p):
    return bool(_data(p).get("comb"))


def _data(p):
    try:
        return json.loads(p.data or "{}")
    except ValueError:
        return {}


# --------------------------------------------------------------------------
# Measuring a pin again
# --------------------------------------------------------------------------

def _okey(obj):
    """What a pin's reading depends on in obj: its geometry and transform."""
    from . import measureinfo
    if obj is None:
        return None
    if store.is_nurbs(obj):
        return ("N", obj.get(store.PROP_REV, 0), tuple(np.round(_M(obj), 12).ravel()))
    if obj.type == 'MESH':                          # a point snapped on a mesh
        from . import annotate
        return annotate.okey(obj)
    if obj.type != 'CURVE':
        return ("O", tuple(np.round(_M(obj), 12).ravel()))
    return measureinfo._key(obj)


def _objects(d):
    return [r.get("obj") for r in (d.get("a"), d.get("b")) if r and r.get("obj")]


def resolve(ref):
    """(the measurepair element ref means now, the world point a one-thing reading
    is at) or None when it is gone."""
    from . import measurepair, subsel
    if ref is None:
        return None
    name = ref.get("obj") or ""
    obj = bpy.data.objects.get(name) if name else None
    if name and obj is None:
        return None
    if ref["t"] == "point":
        P = _to_world(obj, ref["co"]) if obj is not None else np.array(ref["co"], float)
        return measurepair.point_el(P), P
    at = _to_world(obj, ref["at"]) if ref.get("at") is not None else None
    if ref["t"] == "L":
        r = str(ref["ref"])
        if r.startswith("E") and store.is_nurbs(obj):
            i = subsel._locate(obj, "EDGE", int(r[1:]), ref.get("anchor"), subsel._size(obj)) \
                if ref.get("anchor") is not None else int(r[1:])
            if i is None:
                return None
            return measurepair.edge_el(obj, i), at
        if obj.type != 'CURVE' or int(r[1:] or 0) >= len(obj.data.splines):
            return None
        if ref.get("seg") and at is not None:           # one piece of the curve: the one at its point
            pe = measurepair.piece_el(obj, r, at)
            if pe is not None:
                return pe, at
        return measurepair.spline_el(obj, r), at
    if not store.is_nurbs(obj):
        return None
    i = subsel._locate(obj, "FACE", int(ref["i"]), ref.get("anchor"), subsel._size(obj))
    if i is None:
        return None
    return measurepair.face_el(obj, i), at


def resolve_curve(ref):
    """The world kernel curve a curve / edge ref means now, or None when gone."""
    from . import features, subsel
    if ref is None or ref.get("t") != "L":
        return None
    obj = bpy.data.objects.get(ref.get("obj") or "")
    if obj is None:
        return None
    r = str(ref["ref"])
    if r.startswith("E") and store.is_nurbs(obj):
        i = subsel._locate(obj, "EDGE", int(r[1:]), ref.get("anchor"), subsel._size(obj)) \
            if ref.get("anchor") is not None else int(r[1:])
        return None if i is None else features.input_curve(obj, f"E{i}")
    if obj.type != 'CURVE' or int(r[1:] or 0) >= len(obj.data.splines):
        return None
    return features.input_curve(obj, r)


def comb(p):
    """{"P", "Kv", "marks", "rmin", "rmax", "at"} of a comb pin now (world
    space; rmax inf: straight somewhere), or None when its curve is gone."""
    from . import diagnostics
    d = _data(p)
    pid = d.get("id", p.data)
    key = (p.data, int(p.comb_samples)) + tuple(_okey(bpy.data.objects.get(n)) for n in _objects(d))
    hit = _cache.get(pid)
    if hit is not None and hit[0] == key:
        return hit[1]
    c = None
    try:
        kc = resolve_curve(d.get("a"))
        if kc is not None:
            ks = diagnostics.interior_knots(kc)
            P, Kv = diagnostics.curvature_samples(kc, int(p.comb_samples), ks)
            kap = np.linalg.norm(Kv, axis=1)
            size = float(np.linalg.norm(np.ptp(P, axis=0))) or 1.0
            j = int(np.argmax(kap))
            kmax, kmin = float(kap.max()), float(kap.min())
            flat = 1e-9 / size
            c = {"P": P, "Kv": Kv, "marks": diagnostics.knot_marks(kc, ks, kmax), "at": P[j],
                 "rmin": 1.0 / kmax if kmax > flat else float("inf"),
                 "rmax": 1.0 / kmin if kmin > flat else float("inf")}
    except Exception as exc:
        print("NURBS comb pin:", p.label, exc)
        c = None
    _cache[pid] = (key, c)
    if c is not None:
        _last[pid] = (c, c["at"])
    return c


def comb_text(context, c):
    from .measureinfo import fmt
    if c is None:
        return ""
    if c["rmin"] == float("inf"):
        return "straight"
    if c["rmax"] != float("inf") and c["rmax"] - c["rmin"] <= 1e-6 * c["rmax"]:
        return f"R {fmt(context, c['rmin'])} all along"
    lo = f"R min {fmt(context, c['rmin'])}"
    return lo + ("  ·  straight in part" if c["rmax"] == float("inf") else f"  ·  R max {fmt(context, c['rmax'])}")


def _single(el, at, ref):
    """One thing's own reading, as Measure shows it."""
    from . import features, linesolve
    from .measure import curve_radius, surface_radius
    t = el["type"]
    if t == "point":
        return {"kind": "point", "point": el["P"]}
    if el["what"] in ("edge", "curve"):
        obj = bpy.data.objects.get(ref["obj"])
        c = linesolve.kernel_curve(features.input_curve(obj, el["key"][2] if el["key"][0] == "S" else
                                                        f"E{el['key'][2]}"), store._k()[0])
        m = curve_radius(c, at if at is not None else el["P"])
        if m is not None and el.get("length") is not None:
            m["length"] = el["length"]
        elif m is not None and t == "line":
            m["length"] = el["length"]
        return m
    obj = bpy.data.objects.get(ref["obj"])
    return surface_radius(obj, at if at is not None else el["P"])


def reading(p):
    """The pin's reading now: {"kind": ...} as Measure's, or None when stale."""
    from . import measurepair
    d = _data(p)
    pid = d.get("id", p.data)
    key = (p.data,) + tuple(_okey(bpy.data.objects.get(n)) for n in _objects(d))
    hit = _cache.get(pid)
    if hit is not None and hit[0] == key:
        return hit[1]
    m = None
    try:
        A = resolve(d.get("a"))
        B = resolve(d.get("b")) if d.get("b") else None
        if A is not None and (B is not None or not d.get("b")):
            if B is None:
                m = _single(A[0], A[1], d["a"])
            else:
                m = {"kind": "pair", "r": measurepair.relate(A[0], B[0])}
    except Exception as exc:
        print("NURBS pinned measurement:", p.label, exc)
        m = None
    _cache[pid] = (key, m)
    if m is not None:
        from .measure import geometry
        _last[pid] = (m, geometry(m)[2])
    return m


def text(context, p):
    """(the pin's value as text, stale)."""
    from .measure import label
    d = _data(p)
    if d.get("kind"):
        from . import annotate
        return annotate.pin_text(context, p)
    if d.get("comb"):
        c = comb(p)
        if c is not None:
            return comb_text(context, c), False
        old = _last.get(d.get("id", p.data))
        return (comb_text(context, old[0]) if old else ""), True
    m = reading(p)
    if m is not None:
        return label(context, m, d.get("dia", False)), False
    old = _last.get(d.get("id", p.data))
    return (label(context, old[0], d.get("dia", False)) if old else ""), True


# --------------------------------------------------------------------------
# Drawing (every 3D view, Object and Edit Mode)
# --------------------------------------------------------------------------

def _square(q, r):
    x, y = float(q[0]), float(q[1])
    return [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y - r), (x + r, y + r), (x - r, y + r)]


def _label_prims(txt, q, col, s, font=None):
    """A reading's or comb's label beside q (pixels): {x0 y0 x1 y1 x y w h text size fg bg dot}."""
    import blf
    from . import hints
    font = hints.FONT if font is None else font
    blf.size(font, hints.SIZE * s)
    w, h = blf.dimensions(font, txt)
    x, y = float(q[0]) + 10 * s, float(q[1]) + 8 * s
    return {"x0": x - 5 * s, "y0": y - 5 * s, "x1": x + w + 5 * s, "y1": y + h + 5 * s, "x": x, "y": y,
            "w": w, "h": h, "text": txt, "size": hints.SIZE * s, "bg": hints.COL_BG, "dot": False, "fg": col}


def pin_prims(ctx, p, q2, s, font=None, stale_too=True):
    """A pinned reading or comb as 2D pieces in region pixels (q2: world point
    -> pixel array or None), for the view and for a drawing export:
    {"segs": [(colour, width, [(x, y) pairs])], "layers": [MEASURE or COMBS per
    seg], "rim": [dark rim under it, per seg], "tris": [(colour, [(x, y) ...])],
    "label": {...} or None, "stale": bool}; None when there is nothing to
    draw (an annotation, or stale with no last value; with stale_too off, stale)."""
    from . import diagnostics
    from .measure import geometry, label
    d = _data(p)
    pid = d.get("id", p.data)

    def pairs(vs):
        out = []
        for a, b in zip(vs[0::2], vs[1::2]):
            qa, qb = q2(a), q2(b)
            if qa is not None and qb is not None:
                out += [tuple(qa), tuple(qb)]
        return out

    if d.get("comb"):
        c = comb(p)
        stale = c is None
        if stale:
            if pid not in _last or not stale_too:
                return None
            c = _last[pid][0]
        hairs, env, ticks = diagnostics.comb_geometry(c["P"], c["Kv"], c["marks"], p.comb_scale)
        if stale:
            segs = [(COL_STALE, diagnostics.COMB_ENV_W * s, pairs(env))]
        else:
            segs = [(diagnostics.COMB_HAIR, diagnostics.COMB_HAIR_W * s, pairs(hairs)),
                    (diagnostics.COMB_ENVELOPE, diagnostics.COMB_ENV_W * s, pairs(env))]
            segs += [(diagnostics.KNOT_COL[k], (1.5 if k == "smooth" else 2.5) * s, pairs(ticks.get(k, [])))
                     for k in ("smooth", "jump", "corner")]
        out = {"segs": segs, "layers": ["COMBS"] * len(segs), "rim": [False] * len(segs), "tris": [],
               "label": None, "stale": stale}
        q = q2(c["at"])
        if q is not None:
            col = COL_STALE if stale else COL_PIN
            out["tris"] = [(col, _square(q, 3.0 * s))]
            out["label"] = _label_prims(f"{p.label}  {comb_text(ctx, c)}" + ("  (stale)" if stale else ""),
                                        q, col, s, font)
        return out
    if d.get("kind"):
        return None
    m = reading(p)
    stale = m is None
    if not stale:
        lines, pts, at = geometry(m)
    elif pid in _last and stale_too:
        m, at = _last[pid]
        lines, pts, _ = geometry(m)
    else:
        return None
    col = COL_STALE if stale else COL_PIN
    segs = []
    for pl in lines:
        qs = [q2(P) for P in pl]
        for a, b in zip(qs[:-1], qs[1:]):
            if a is not None and b is not None:
                segs += [tuple(a), tuple(b)]
    tris = [(col, sum((_square(q, 2.5 * s) for q in (q2(P) for P in pts) if q is not None), []))]
    out = {"segs": [(col, 1.5 * s, segs)], "layers": ["MEASURE"], "rim": [True],
           "tris": tris if tris[0][1] else [], "label": None, "stale": stale}
    q = q2(at) if at is not None else None
    if q is not None:
        out["label"] = _label_prims(f"{p.label}  {label(ctx, m, d.get('dia', False))}" + ("  (stale)" if stale else ""),
                                    q, col, s, font)
    return out


def draw_px(ctx, region, rv3d, box):
    import blf
    import gpu
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from gpu_extras.batch import batch_for_shader
    from . import hints
    sc = ctx.scene
    if not pins(sc) or not getattr(sc, "nproto_pins_show", True):
        return
    sp = ctx.space_data
    if sp is None or not getattr(sp.overlay, "show_overlays", True):
        return
    s = getattr(ctx.preferences.system, "ui_scale", 1.0) or 1.0
    font = hints.FONT
    blf.size(font, hints.SIZE * s)
    line = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    flat = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')

    def q2(P):
        q = location_3d_to_region_2d(region, rv3d, tuple(float(x) for x in P))
        return None if q is None else np.array([q.x, q.y], float)

    def lines(pts, c, lw):
        bt = batch_for_shader(line, 'LINES', {"pos": pts})
        line.bind()
        line.uniform_float("color", c)
        line.uniform_float("lineWidth", lw)
        line.uniform_float("viewportSize", (region.width, region.height))
        bt.draw(line)

    from . import annotate, annotmanage
    rp = region.as_pointer()
    for k in [k for k, v in annotate.HITS.items() if v[0] == rp]:
        del annotate.HITS[k]                         # drawn again below (hidden ones: gone)
    for k in [k for k, v in annotate.HANDLES.items() if v[0] == rp]:
        del annotate.HANDLES[k]
    vis = annotmanage.collection_vis(ctx.view_layer)
    for p in pins(sc):
        if not annotmanage.shown(p, vis):
            continue
        d = _data(p)
        pid = d.get("id", p.data)
        if d.get("kind") in annotate.KIND_SET:
            try:
                annotate.draw_pin(ctx, region, rv3d, p, d, s)
            except Exception as exc:
                print("NURBS annotation:", p.label, exc)
            continue
        pr = pin_prims(ctx, p, q2, s, font)
        if pr is None:
            continue
        for (c, lw, pts), rim in zip(pr["segs"], pr["rim"]):
            if pts:
                if rim:
                    lines(pts, (0.0, 0.0, 0.0, 0.55), lw + 2.0 * s)
                lines(pts, c, lw)
        for c, pts in pr["tris"]:
            bt = batch_for_shader(flat, 'TRIS', {"pos": pts})
            flat.bind()
            flat.uniform_float("color", c)
            bt.draw(flat)
        lb = pr["label"]
        if lb is not None:
            _label(p, pid, lb, box, font, s, region)
    gpu.state.blend_set('NONE')


def _label(p, pid, lb, box, font, s, region):
    """Draw a reading's or comb's label (_label_prims), outlined when selected;
    its box in annotate.HITS (a click there selects it)."""
    import blf
    from . import annotate, hints
    blf.size(font, lb["size"])                      # an annotation drawn before may have set its own
    x0, y0, x1, y1 = lb["x0"], lb["y0"], lb["x1"], lb["y1"]
    box(x0, y0, x1 - x0, y1 - y0, hints.COL_BG)
    if p.select:
        annotate.outline(region, x0, y0, x1, y1, s)
    blf.color(font, *lb["fg"])
    blf.position(font, lb["x"], lb["y"], 0)
    blf.draw(font, lb["text"])
    annotate.HITS[pid] = (region.as_pointer(), x0, y0, x1, y1)


# --------------------------------------------------------------------------
# Panel and operators
# --------------------------------------------------------------------------

def draw_panel(col, context):
    """Analyze > Measurements: the pins, each with its value, eye and remove."""
    sc = context.scene
    if not hasattr(sc, "nproto_pins"):
        return
    box = col.box()
    head = box.row(align=True)
    n = len(sc.nproto_pins)
    head.label(text=f"Measurements ({n})" if n else "Measurements", icon='PINNED')
    if n:
        head.prop(sc, "nproto_pins_show", text="", emboss=False,
                  icon='HIDE_OFF' if sc.nproto_pins_show else 'HIDE_ON')
        head.operator("nproto.measure_pin_copy", text="", icon='COPYDOWN', emboss=False)
        head.operator("nproto.export_drawing", text="", icon='EXPORT', emboss=False)
        head.operator("nproto.measure_pin_clear", text="", icon='TRASH', emboss=False)
    else:
        box.label(text="P in Measure pins a reading here, K a comb; Annotate adds dimensions and notes")
        return
    from . import annotmanage
    annotmanage.draw_tools(box, context)
    vis = annotmanage.collection_vis(context.view_layer)
    gs = annotmanage.groups(sc)
    heads = len(gs) > 1 or gs[0][0] is not None
    for c, items in gs:
        on = annotmanage.group_header(box, c, len(items), vis) if heads else True
        for k, p in items:
            _row(box, context, k, p, on, heads)


def _row(box, context, k, p, on, indent):
    """One pin's row (its eye, its select arrow: a click selects it, Shift adds; name and value)
    and, while it shows, its text, style and comb / deviation settings."""
    sc = context.scene
    r = box.row(align=True)
    if indent:
        r.separator(factor=1.5)
    r.prop(p, "visible", text="", emboss=False, icon='HIDE_OFF' if p.visible else 'HIDE_ON')
    op = r.operator("nproto.annot_click", text="", icon='RESTRICT_SELECT_OFF' if p.select else 'RESTRICT_SELECT_ON',
                    emboss=p.select, depress=p.select)
    op.index = k
    txt, stale = text(context, p)
    sub = r.row(align=True)
    sub.alert = stale
    sub.active = on and p.visible
    sub.label(text=f"{p.label}  {txt}" + ("  (stale)" if stale else ""))
    op = r.operator("nproto.measure_pin_remove", text="", icon='X', emboss=False)
    op.index = k
    if _data(p).get("kind") and p.visible:
        r = box.row(align=True)
        r.separator(factor=2.0)
        r.prop(p, "text", text="")
        if len(getattr(sc, "nproto_annot_styles", ())) > 1:
            r.prop_search(p, "style", sc, "nproto_annot_styles", text="")
    if (is_comb(p) or _data(p).get("kind") == "deviation") and p.visible:
        r = box.row(align=True)
        r.separator(factor=2.0)
        r.prop(p, "comb_scale")
        r.prop(p, "comb_samples")
        if not is_comb(p):
            r = box.row(align=True)
            r.separator(factor=2.0)
            r.prop(p, "tol")


def header(layout, context):
    """The viewport header's ruler: shows / hides the pins, with their count."""
    sc = context.scene
    n = len(pins(sc))
    if n:
        layout.prop(sc, "nproto_pins_show", text=str(n), icon='DRIVER_DISTANCE', toggle=True)


def copy_lines(context):
    """One line a pin (the selected ones, if any): its name, value, and (stale)."""
    out = []
    ps = pins(context.scene)
    sel = [p for p in ps if p.select]
    for p in sel or ps:
        txt, stale = text(context, p)
        out.append(f"{p.label}: {txt}" + (" (stale)" if stale else ""))
    return out


class NPROTO_OT_measure_pin_remove(bpy.types.Operator):
    """Remove this pinned measurement"""
    bl_idname = "nproto.measure_pin_remove"
    bl_label = "Remove Measurement"
    bl_options = {'REGISTER', 'UNDO', 'INTERNAL'}

    index: IntProperty(default=-1)

    def execute(self, context):
        sc = context.scene
        if not 0 <= self.index < len(sc.nproto_pins):
            return {'CANCELLED'}
        sc.nproto_pins.remove(self.index)
        from . import sketchui
        sketchui.prune(sc)                  # a sketch's driving dimension: its relation goes with it
        _redraw()
        return {'FINISHED'}


class NPROTO_OT_measure_pin_clear(bpy.types.Operator):
    """Remove every pinned measurement of this scene"""
    bl_idname = "nproto.measure_pin_clear"
    bl_label = "Clear Measurements"
    bl_options = {'REGISTER', 'UNDO'}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        context.scene.nproto_pins.clear()
        _redraw()
        return {'FINISHED'}


class NPROTO_OT_measure_pin_copy(bpy.types.Operator):
    """Copy the pinned measurements and annotations to the clipboard, one a line (the selected ones, if any)"""
    bl_idname = "nproto.measure_pin_copy"
    bl_label = "Copy Measurements"
    bl_options = {'REGISTER'}

    def execute(self, context):
        lines = copy_lines(context)
        if not lines:
            return {'CANCELLED'}
        context.window_manager.clipboard = "\n".join(lines)
        self.report({'INFO'}, f"Copied {len(lines)} measurement" + ("s" if len(lines) > 1 else ""))
        return {'FINISHED'}


class NPROTO_OT_measure_pin_selection(bpy.types.Operator):
    """Pin what the two selected things measure against each other (the
    selection readout's distance, angle, centres): it stays in the view and
    follows the model"""
    bl_idname = "nproto.measure_pin_selection"
    bl_label = "Pin Measurement"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import measureinfo
        els = measureinfo.pair_refs(context)
        if not els:
            self.report({'WARNING'}, "Pick two things to pin what they measure")
            return {'CANCELLED'}
        a, b = (element_ref((t, o.name, i)) for t, o, i in els)
        p = add(context.scene, a, b)
        self.report({'INFO'}, f"Pinned {p.label}")
        return {'FINISHED'}


class NPROTO_OT_measure_pin_comb(bpy.types.Operator):
    """Pin a curvature comb on each picked edge and each selected curve: it
    stays in the view with the tightest and widest radius, and follows the
    model"""
    bl_idname = "nproto.measure_pin_comb"
    bl_label = "Pin Curvature Comb"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import measureinfo
        refs = []
        for o in context.selected_objects:
            if not measureinfo.measurable(o):
                continue
            if store.is_nurbs(o):
                refs += [element_ref(("E", o.name, i)) for i in measureinfo._picked(o)[1]]
            else:
                refs += [element_ref(("S", o.name, f"S{k}")) for k in range(len(o.data.splines))]
        refs = [r for r in refs if r is not None]
        if not refs:
            self.report({'WARNING'}, "Pick edges or select curves to pin a comb on")
            return {'CANCELLED'}
        made = [add(context.scene, r, comb=True).label for r in refs]
        self.report({'INFO'}, "Pinned " + ", ".join(made))
        return {'FINISHED'}


classes = (NPROTO_PG_measure_pin, NPROTO_OT_measure_pin_comb, NPROTO_OT_measure_pin_remove, NPROTO_OT_measure_pin_clear,
           NPROTO_OT_measure_pin_copy, NPROTO_OT_measure_pin_selection)


def register():
    bpy.types.Scene.nproto_pins = CollectionProperty(type=NPROTO_PG_measure_pin)
    bpy.types.Scene.nproto_pins_show = BoolProperty(
        name="Show Measurements", default=True, description="Show the pinned measurements in the 3D view",
        update=lambda s, c: _redraw())


def unregister():
    for k in ("nproto_pins", "nproto_pins_show"):
        if hasattr(bpy.types.Scene, k):
            delattr(bpy.types.Scene, k)
