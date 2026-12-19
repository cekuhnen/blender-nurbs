"""Annotations: names, notes and dimensions placed in the 3D view, as
Alias's locators and Rhino's dimensions do it. They follow the model and
never change it.

Kinds (Annotate in Analyze, or its menu):

  Linear      horizontal or vertical distance between two points, on the
              work plane (or the view's grid plane): moving the mouse above
              or below the points makes it horizontal, beside them vertical
              (Rhino's Dim)
  Aligned     the straight distance between two points (Rhino's DimAligned)
  Radius /    a circle's, arc's, curve's or face's radius (diameter), with a
  Diameter    leader to the curve and a mark at the centre
  Angle       between two straight edges or lines (the mouse picks which of
              the four angles), or three points: the corner, then one on
              each side
  Length      a curve's, edge's or trim's whole length
  Area        a NURBS face's area
  Volume      a solid's volume, from its centre of mass
  Note        text with a leader to a point, edge or face
  Name        a label at a point (Rhino's Dot): constant size, facing you

A click on a straight edge (not on one of its points) gives both points of a
Linear / Aligned dimension at once. The last click places the dimension line
or label; a Note or Name then takes its text (typed, Enter).

They are pins (measurepin: Scene.nproto_pins) with a kind: the same refs
(a point local to the object it snapped to; an edge, curve or face found
again after a rebuild), saved in the file, in undo, *stale* when what they
point at is gone, and listed in Analyze > Measurements. Their text is a
template: <> is the measured value, {name} the anchor's object, {D1} (any
pin's name) that pin's value, so "<> TYP." or "Wall {D2}" work. A style
(Scene.nproto_annot_styles) sets text size, colour, arrows and decimals.

While Annotate runs, drag a label to move it (the dimension line, the
leader end, the arc), E over a label edits its text, X / Delete removes it.

Geometry at the top is plain numpy (tested without Blender's UI)."""

import json
import math
import re
import uuid

import numpy as np

KIND_SET = {"linear", "radius", "angle", "length", "area", "volume", "note", "dot"}
DIM_KINDS = {"linear", "radius", "angle", "length", "area", "volume"}
COL = (0.55, 0.85, 1.0, 1.0)
COL_STALE = (1.0, 0.45, 0.4, 1.0)
COL_DRAFT = (1.0, 0.85, 0.2, 1.0)
DEFAULT_STYLE = {"text_size": 12.0, "color": COL, "arrow": "ARROW", "arrow_size": 9.0, "precision": -1,
                 "ext_gap": 4.0, "ext_over": 6.0}
_cache = {}                 # pin id -> (key, evaluation or None)
_last = {}                  # pin id -> the last good evaluation (drawn while stale)
HITS = {}                   # pin id -> (region pointer, x0, y0, x1, y1): its label on screen


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-300 else v * 0.0


# --------------------------------------------------------------------------
# Geometry (pure)
# --------------------------------------------------------------------------

def linear_geom(A, B, n, axis, off):
    """A dimension between points A and B on the plane through A with normal n.
    axis: the measured direction (horizontal / vertical: a unit vector in the
    plane), or None for the straight (aligned) distance. off: where the
    dimension line sits, along w = n x u from A. None when A and B coincide
    in the plane (aligned)."""
    A, B, n = np.asarray(A, float), np.asarray(B, float), _unit(n)
    d = B - A
    d_in = d - float(d @ n) * n
    if axis is None:
        if float(np.linalg.norm(d_in)) <= 1e-12 * max(float(np.linalg.norm(d)), 1e-300):
            return None
        u = _unit(d_in)
    else:
        a = np.asarray(axis, float)
        u = _unit(a - float(a @ n) * n)
    w = np.cross(n, u)
    t = float(d_in @ u)
    A2 = A + off * w
    B2 = A2 + t * u
    return {"value": abs(t), "unit": 1, "lines": [np.array([A2, B2])], "ext": [(A, A2), (B, B2)],
            "arrows": [(A2, B2), (B2, A2)], "marks": [], "at": 0.5 * (A2 + B2), "u": u, "w": w}


def linear_axis(A, B, M, h, v):
    """Rhino's Dim: the axis (h or v) to measure along, from where the mouse
    point M lies against A and B -- above or below them: horizontal, beside
    them: vertical."""
    A, B, M = (np.asarray(x, float) for x in (A, B, M))

    def out(ax):
        a, b, m = float(A @ ax), float(B @ ax), float(M @ ax)
        lo, hi = min(a, b), max(a, b)
        return max(lo - m, m - hi, 0.0)
    return np.asarray(h, float) if out(v) >= out(h) else np.asarray(v, float)


def linear_offset(A, w, M):
    """The offset of a dimension line through the mouse point M."""
    return float((np.asarray(M, float) - np.asarray(A, float)) @ np.asarray(w, float))


def leader_geom(X, L, value=None, unit=None, arrow=True):
    """A label at L with a leader to the anchor X (arrow at X)."""
    X, L = np.asarray(X, float), np.asarray(L, float)
    far = float(np.linalg.norm(L - X)) > 1e-12
    return {"value": value, "unit": unit, "lines": [np.array([L, X])] if far else [], "ext": [],
            "arrows": [(X, L)] if far and arrow else [], "marks": [], "at": L}


def radius_geom(C, Q, L, r, dia=False):
    """A radius (diameter) dimension: the label at L, a leader to the curve
    point Q with an arrow there; a diameter runs on through the centre C to
    the far side, arrows at both ends. A mark at C."""
    C, Q, L = (np.asarray(x, float) for x in (C, Q, L))
    if dia:
        Q2 = 2.0 * C - Q
        lines = [np.array([L, Q]), np.array([Q, Q2])]
        arrows = [(Q, C), (Q2, C)]
    else:
        lines = [np.array([L, Q])]
        inside = float(np.linalg.norm(L - C)) < float(np.linalg.norm(Q - C))
        arrows = [(Q, C if not inside else 2.0 * Q - C)]
        if inside:
            lines = [np.array([C, Q]), np.array([C, L])] if float(np.linalg.norm(L - C)) > 0 else [np.array([C, Q])]
    return {"value": (2.0 if dia else 1.0) * float(r), "unit": 1, "sym": "Ø " if dia else "R ",
            "lines": lines, "ext": [], "arrows": arrows, "marks": [C], "at": L}


def angle_sides(V, d1, d2, M):
    """(s1, s2): the signs that put the mouse point M inside the angle
    between s1 d1 and s2 d2 (one of the four the two lines make)."""
    V, d1, d2, M = (np.asarray(x, float) for x in (V, d1, d2, M))
    m = M - V
    n = np.cross(d1, d2)
    best, s_best = None, (1.0, 1.0)
    for s1 in (1.0, -1.0):
        for s2 in (1.0, -1.0):
            a, b = s1 * d1, s2 * d2
            # m inside the sector a -> b (less than 180 degrees): same side of a as b, and of b as a
            c1 = float(np.cross(a, m) @ np.cross(a, b))
            c2 = float(np.cross(b, m) @ np.cross(b, a))
            score = min(c1, c2)
            if best is None or score > best:
                best, s_best = score, (s1, s2)
    return s_best if float(np.linalg.norm(n)) > 0 else (1.0, 1.0)


def angle_geom(V, d1, d2, r, reach=(0.0, 0.0), k=48):
    """An angle dimension at the corner V between the unit directions d1 and
    d2: an arc of radius r, arrows at its ends, extension lines from the
    sides' ends (reach: how far each side runs from V) out to the arc. None
    when the sides are parallel."""
    V, d1, d2 = np.asarray(V, float), _unit(d1), _unit(d2)
    n = np.cross(d1, d2)
    if float(np.linalg.norm(n)) < 1e-9:
        return None
    ang = math.acos(max(-1.0, min(1.0, float(d1 @ d2))))
    e = _unit(np.cross(_unit(n), d1))
    t = np.linspace(0.0, ang, k + 1)
    arc = V + r * (np.outer(np.cos(t), d1) + np.outer(np.sin(t), e))
    ext = []
    for d, R, end in ((d1, reach[0], arc[0]), (d2, reach[1], arc[-1])):
        if r > R + 1e-12:
            ext.append((V + R * d, end))
    mid = V + r * (math.cos(ang / 2) * d1 + math.sin(ang / 2) * e)
    return {"value": math.degrees(ang), "unit": "deg", "lines": [arc], "ext": ext,
            "arrows": [(arc[0], arc[1]), (arc[-1], arc[-2])], "marks": [], "at": mid, "plane_n": _unit(n)}


def line_corner(A1, d1, A2, d2):
    """Where two lines (point, unit direction) meet: the middle of their
    closest points. None when parallel."""
    A1, d1, A2, d2 = (np.asarray(x, float) for x in (A1, d1, A2, d2))
    w0 = A1 - A2
    a, b, c = float(d1 @ d1), float(d1 @ d2), float(d2 @ d2)
    d, e = float(d1 @ w0), float(d2 @ w0)
    den = a * c - b * b
    if abs(den) < 1e-12 * a * c:
        return None
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    return 0.5 * ((A1 + s * d1) + (A2 + t * d2))


def reach(V, d, A, B):
    """How far a side (a segment A B on the ray V + t d) runs out from V."""
    return max(0.0, float((np.asarray(A, float) - V) @ d), float((np.asarray(B, float) - V) @ d))


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------

SYMS = {"length": "L ", "area": "A ", "volume": "V "}


def fmt_value(context, x, unit, prec=-1):
    """A value as text: a length / area / volume (unit 1 / 2 / 3) in the
    scene's units, an angle ("deg") in degrees; prec < 0: as Measure shows
    it, else with that many decimals."""
    from . import measureinfo, measurepair
    if x is None:
        return ""
    if unit == "deg":
        return measurepair.deg(x) if prec < 0 else f"{x:.{prec}f}°"
    if prec < 0:
        return measureinfo.fmt(context, x, unit)
    us = context.scene.unit_settings
    u = measureinfo.UNITS.get(us.length_unit)
    if us.system == 'NONE' or u is None:
        return f"{x:.{prec}f}"
    sx = x * (us.scale_length or 1.0) ** unit / u[0] ** unit
    return f"{sx:.{prec}f} {u[1]}" + {1: "", 2: "²", 3: "³"}[unit]


def value_text(context, ev, prec=-1, kind=None):
    if ev is None or ev.get("value") is None:
        return ""
    sym = ev.get("sym") or SYMS.get(kind, "")
    return sym + fmt_value(context, ev["value"], ev["unit"], prec)


_FIELD = re.compile(r"\{([^{}]+)\}")


def expand(context, template, own="", name="", lookup=None):
    """The text of a template: <> is the own value, {name} the anchor's object,
    {X} the value of the pin named X (lookup(X) -> text or None)."""
    def field(mt):
        k = mt.group(1).strip()
        if k.lower() == "name":
            return name
        if k.lower() == "value":
            return own
        v = lookup(k) if lookup is not None else None
        return mt.group(0) if v is None else v
    return _FIELD.sub(field, (template or "").replace("<>", own))


# --------------------------------------------------------------------------
# Evaluation (needs Blender)
# --------------------------------------------------------------------------

def _obj(ref):
    import bpy
    name = (ref or {}).get("obj") or ""
    return bpy.data.objects.get(name) if name else None


def _M3(obj):
    from . import measurepin
    return measurepin._M(obj)[:3, :3]


def vec_local(obj, v):
    """A direction kept in obj's space (it turns with obj); world without obj."""
    v = np.asarray(v, float)
    return [float(x) for x in (np.linalg.solve(_M3(obj), v) if obj is not None else v)]


def vec_world(obj, v):
    v = np.asarray(v, float)
    return _M3(obj) @ v if obj is not None else v


def obj_ref(obj):
    return {"t": "obj", "obj": obj.name}


def _centre(obj):
    """A solid's centre of mass, else its bounding box centre (world)."""
    from . import measureinfo, measurepin
    if store().is_nurbs(obj):
        try:
            r = measureinfo.body_reading(obj)
            if r.get("centroid") is not None:
                return np.asarray(r["centroid"], float)
        except Exception:
            pass
    bb = np.array([list(v) for v in obj.bound_box], float)
    return measurepin._to_world(obj, 0.5 * (bb.min(0) + bb.max(0)))


def store():
    from . import store as st
    return st


def anchor(ref):
    """(world point, measurepair element or None) a ref means now, or None when gone."""
    from . import measurepin
    if ref is None:
        return None
    if ref.get("t") == "obj":
        obj = _obj(ref)
        return None if obj is None else (_centre(obj), None)
    r = measurepin.resolve(ref)
    if r is None:
        return None
    el, at = r
    return (np.asarray(at if at is not None else el["P"], float), el)


def _face_index(ref):
    from . import subsel
    obj = _obj(ref)
    if obj is None or not store().is_nurbs(obj):
        return None, None
    return obj, subsel._locate(obj, "FACE", int(ref["i"]), ref.get("anchor"), subsel._size(obj))


def _frame(d):
    """(n, h, v) of a linear dimension's plane, world space."""
    fr = d["frame"]
    obj = _obj(fr)
    h, v = _unit(vec_world(obj, fr["x"])), _unit(vec_world(obj, fr["y"]))
    v = _unit(v - float(v @ h) * h)
    return np.cross(h, v), h, v


def evaluate(d):
    """What an annotation (its data d) shows now: {"value", "unit", "lines",
    "ext", "arrows", "marks", "at", ...} in world space, or None when what it
    points at is gone."""
    from . import measurepin
    kind = d.get("kind")
    if kind == "linear":
        A, B = anchor(d.get("a")), anchor(d.get("b"))
        if A is None or B is None:
            return None
        n, h, v = _frame(d)
        axis = None if d.get("mode") == "aligned" else (h if d.get("mode") == "h" else v)
        return linear_geom(A[0], B[0], n, axis, float(d.get("off", 0.0)))
    if kind == "angle":
        if d.get("c") is not None:                    # three points: the corner, then one on each side
            V, P1, P2 = anchor(d["a"]), anchor(d["b"]), anchor(d["c"])
            if V is None or P1 is None or P2 is None:
                return None
            V = V[0]
            d1, d2 = _unit(P1[0] - V), _unit(P2[0] - V)
            rch = (float(np.linalg.norm(P1[0] - V)), float(np.linalg.norm(P2[0] - V)))
        else:
            A, B = anchor(d.get("a")), anchor(d.get("b"))
            if A is None or B is None or A[1] is None or B[1] is None or "d" not in A[1] or "d" not in B[1]:
                return None
            ea, eb = A[1], B[1]
            V = line_corner(ea["A"], ea["d"], eb["A"], eb["d"])
            if V is None:
                return None
            s1, s2 = d.get("sides", (1.0, 1.0))
            d1, d2 = s1 * ea["d"], s2 * eb["d"]
            rch = (reach(V, d1, ea["A"], ea["B"]), reach(V, d2, eb["A"], eb["B"]))
        r = float(d.get("off", 0.0))
        if r <= 0.0:
            r = 0.5 * min([x for x in rch if x > 0] or [1.0])
        g = angle_geom(V, d1, d2, r, rch)
        if g is not None:
            g["corner"] = V
            g["sides"] = (d1, d2)
        return g
    X = anchor(d.get("a"))
    if X is None:
        return None
    P, el = X
    obj = _obj(d.get("a"))
    L = P + vec_world(obj, d.get("lead", [0.0, 0.0, 0.0]))
    if kind == "radius":
        m = measurepin._single(el, P, d["a"]) if el is not None else None
        if m is None:
            return None
        if m["kind"] == "radius" and m["source"] != "straight":
            C, Q, r = m["centre"], m["point"], m["radius"]
        elif m["kind"] == "surface":
            fin = [(r, C) for r, _, C in m["principal"] if math.isfinite(r) and C is not None]
            if not fin:
                return None
            r, C = min(fin, key=lambda t: t[0])
            Q = m["point"]
        else:
            return None
        g = radius_geom(C, Q, Q + vec_world(obj, d.get("lead", [0.0, 0.0, 0.0])), r, bool(d.get("dia")))
        g["curvature"] = m.get("source") == "curvature"
        return g
    if kind == "length":
        if el is None or el.get("length") is None:
            return None
        return leader_geom(P, L, float(el["length"]), 1)
    if kind == "area":
        from . import measureinfo
        o, i = _face_index(d["a"])
        if i is None:
            return None
        return leader_geom(P, L, float(measureinfo.body_reading(o, faces=[i])["faces"][0]), 2)
    if kind == "volume":
        from . import measureinfo
        o = _obj(d["a"])
        if o is None or not store().is_nurbs(o):
            return None
        r = measureinfo.body_reading(o)
        if not r.get("solid"):
            return None
        return leader_geom(P, L, float(r["volume"]), 3)
    if kind == "dot":
        g = leader_geom(P, P, arrow=False)
        g["dot"] = True
        return g
    return leader_geom(P, L)                          # a note


def _objects(d):
    out = []
    for k in ("a", "b", "c", "frame"):
        r = d.get(k)
        if r and r.get("obj"):
            out.append(r["obj"])
    return out


def evaluate_pin(p):
    """evaluate() of a pin, cached on its data and its objects' state; None when stale."""
    import bpy
    from . import measurepin
    d = measurepin._data(p)
    pid = d.get("id", p.data)
    key = (p.data,) + tuple(measurepin._okey(bpy.data.objects.get(n)) for n in _objects(d))
    hit = _cache.get(pid)
    if hit is not None and hit[0] == key:
        return hit[1]
    try:
        ev = evaluate(d)
    except Exception as exc:
        print("NURBS annotation:", p.label, exc)
        ev = None
    _cache[pid] = (key, ev)
    if ev is not None:
        _last[pid] = ev
    return ev


def style_of(scene, name):
    """The style's settings (a dict): the named style, else the scene's first, else the defaults."""
    sts = getattr(scene, "nproto_annot_styles", None)
    st = None
    if sts:
        st = sts.get(name) if name else None
        if st is None:
            st = sts.get(getattr(scene, "nproto_annot_style", "")) or sts[0]
    if st is None:
        return dict(DEFAULT_STYLE)
    return {"text_size": st.text_size, "color": tuple(st.color), "arrow": st.arrow, "arrow_size": st.arrow_size,
            "precision": st.precision, "ext_gap": st.ext_gap, "ext_over": st.ext_over}


def _lookup(context, own_label):
    from . import measurefield, measurepin

    def f(name):
        if name.lower() == (own_label or "").lower():
            return None
        q = measurefield._by_name(context.scene).get(name.lower())
        if q is None:
            return None
        return pin_text(context, q)[0] if is_annotation(q) else measurepin.text(context, q)[0]
    return f


def is_annotation(p):
    from . import measurepin
    return measurepin._data(p).get("kind") in KIND_SET


def text_of(context, d, template, ev, label="", style=None):
    """The shown text of an annotation (data d, its evaluation ev)."""
    st = style or style_of(context.scene, "")
    own = value_text(context, ev, int(st["precision"]), d.get("kind"))
    obj = _obj(d.get("a"))
    return expand(context, template, own, obj.name if obj is not None else "", _lookup(context, label))


def pin_text(context, p):
    """(the annotation's text, stale)."""
    from . import measurepin
    d = measurepin._data(p)
    ev = evaluate_pin(p)
    stale = ev is None
    if stale:
        ev = _last.get(d.get("id", p.data))
    st = style_of(context.scene, p.style)
    return text_of(context, d, p.text, ev, p.label, st), stale


def pin_value(p, kind="LENGTH"):
    """A dimension's value for a field of this kind (measurefield), or None."""
    ev = evaluate_pin(p)
    if ev is None or ev.get("value") is None:
        return None
    want = {"LENGTH": 1, "NONE": 1, "AREA": 2, "VOLUME": 3, "ANGLE": "deg"}.get(kind)
    return float(ev["value"]) if ev["unit"] == want else None


def add(scene, d, text="<>", style=""):
    """A new annotation pin with data d (a dict with "kind"); its name: D1, D2 ...
    for dimensions, N1 ... for notes and names."""
    from . import measurepin
    p = scene.nproto_pins.add()
    d = dict(d)
    d.setdefault("id", uuid.uuid4().hex[:12])
    p.data = json.dumps(d)
    p.text = text
    p.style = style or getattr(scene, "nproto_annot_style", "")
    c = "D" if d["kind"] in DIM_KINDS else "N"
    n = 1 + max([int(q.label[1:]) for q in scene.nproto_pins if q.label[:1] == c and q.label[1:].isdigit()] or [0])
    p.label = f"{c}{n}"
    measurepin._redraw()
    return p


def set_data(p, d):
    p.data = json.dumps(d)


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

def draw_shape(region, rv3d, ev, txt, col, st, s, hit=None, dot=False):
    """Draw one annotation's evaluation (POST_PIXEL): lines with a dark rim,
    extension lines with their gap and overshoot, arrows, centre marks and
    the text on a dark box (a Name: on a box in its colour). hit: the key
    its label's box is recorded under in HITS."""
    import blf
    import gpu
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from gpu_extras.batch import batch_for_shader
    from . import hints
    line = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    flat = gpu.shader.from_builtin('UNIFORM_COLOR')

    def q2(P):
        q = location_3d_to_region_2d(region, rv3d, tuple(float(x) for x in P))
        return None if q is None else np.array([q.x, q.y], float)

    segs = []
    for pl in ev.get("lines", ()):
        qs = [q2(P) for P in pl]
        for a, b in zip(qs[:-1], qs[1:]):
            if a is not None and b is not None:
                segs += [tuple(a), tuple(b)]
    gap, over = st["ext_gap"] * s, st["ext_over"] * s
    for P0, P1 in ev.get("ext", ()):
        a, b = q2(P0), q2(P1)
        if a is None or b is None:
            continue
        L = float(np.linalg.norm(b - a))
        if L <= gap:
            continue
        u = (b - a) / L
        segs += [tuple(a + gap * u), tuple(b + over * u)]
    tris, extra = [], []
    size = st["arrow_size"] * s
    for tip, back in ev.get("arrows", ()):
        a, b = q2(tip), q2(back)
        if a is None or b is None or float(np.linalg.norm(a - b)) < 1e-6:
            continue
        u = (a - b) / float(np.linalg.norm(a - b))
        nrm = np.array([-u[1], u[0]])
        if st["arrow"] == "ARROW":
            tris += [tuple(a), tuple(a - size * u + 0.32 * size * nrm), tuple(a - size * u - 0.32 * size * nrm)]
        elif st["arrow"] == "TICK":
            k = 0.5 * size * _unit(u + nrm)
            extra += [tuple(a - k), tuple(a + k)]
        elif st["arrow"] == "DOT":
            r = 0.3 * size
            for j in range(12):
                t0, t1 = 2 * math.pi * j / 12, 2 * math.pi * (j + 1) / 12
                tris += [tuple(a), tuple(a + r * np.array([math.cos(t0), math.sin(t0)])),
                         tuple(a + r * np.array([math.cos(t1), math.sin(t1)]))]
    for C in ev.get("marks", ()):
        c = q2(C)
        if c is not None:
            r = 5.0 * s
            extra += [(c[0] - r, c[1]), (c[0] + r, c[1]), (c[0], c[1] - r), (c[0], c[1] + r)]
    gpu.state.blend_set('ALPHA')
    allsegs = segs + extra
    if allsegs:
        for c, lw in (((0.0, 0.0, 0.0, 0.5), 3.0 * s), (col, 1.2 * s)):
            bt = batch_for_shader(line, 'LINES', {"pos": allsegs})
            line.bind()
            line.uniform_float("color", c)
            line.uniform_float("lineWidth", lw)
            line.uniform_float("viewportSize", (region.width, region.height))
            bt.draw(line)
    if tris:
        bt = batch_for_shader(flat, 'TRIS', {"pos": tris})
        flat.bind()
        flat.uniform_float("color", col)
        bt.draw(flat)
    at = q2(ev["at"]) if ev.get("at") is not None else None
    if at is None or not txt:
        return
    font = hints.FONT
    blf.size(font, st["text_size"] * s)
    w, h = blf.dimensions(font, txt)
    x, y = at[0] - 0.5 * w, at[1] - 0.5 * h
    pad = 4.0 * s
    bg = (col[0] * 0.9, col[1] * 0.9, col[2] * 0.9, 0.92) if dot else hints.COL_BG
    x0, y0, x1, y1 = x - pad, y - pad, x + w + pad, y + h + pad
    bt = batch_for_shader(flat, 'TRIS', {"pos": [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)]})
    flat.bind()
    flat.uniform_float("color", bg)
    bt.draw(flat)
    blf.color(font, *((0.05, 0.05, 0.05, 1.0) if dot else col))
    blf.position(font, x, y, 0)
    blf.draw(font, txt)
    if hit is not None:
        HITS[hit] = (region.as_pointer(), x0, y0, x1, y1)


def draw_pin(ctx, region, rv3d, p, d, s):
    """A pinned annotation in the 3D view (measurepin.draw_px calls it)."""
    pid = d.get("id", p.data)
    ev = evaluate_pin(p)
    stale = ev is None
    if stale:
        ev = _last.get(pid)
        if ev is None:
            HITS.pop(pid, None)
            return
    st = style_of(ctx.scene, p.style)
    col = COL_STALE if stale else tuple(st["color"])
    txt = text_of(ctx, d, p.text, ev, p.label, st) + ("  (stale)" if stale else "")
    draw_shape(region, rv3d, ev, txt, col, st, s, hit=pid, dot=bool(ev.get("dot")))


def hit_at(region, x, y):
    """The id of the annotation whose label is under (x, y) in region, or None."""
    rp = region.as_pointer()
    for pid, (r, x0, y0, x1, y1) in reversed(list(HITS.items())):
        if r == rp and x0 <= x <= x1 and y0 <= y <= y1:
            return pid
    return None


def pin_by_id(scene, pid):
    from . import measurepin
    for k, p in enumerate(measurepin.pins(scene)):
        if measurepin._data(p).get("id") == pid:
            return k, p
    return None, None


# --------------------------------------------------------------------------
# Styles
# --------------------------------------------------------------------------

import bpy  # noqa: E402
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,  # noqa: E402
                       FloatVectorProperty, IntProperty, StringProperty)

ARROWS = [("ARROW", "Arrow", "Filled arrowheads"), ("TICK", "Tick", "Architectural ticks"),
          ("DOT", "Dot", "Small dots"), ("NONE", "None", "No arrowheads")]


def _redraw(self=None, context=None):
    from . import measurepin
    measurepin._redraw()


class NPROTO_PG_annot_style(bpy.types.PropertyGroup):
    """How annotations look: text, colour, arrows, decimals."""
    name: StringProperty(name="Name", default="Default", update=_redraw)
    text_size: FloatProperty(name="Text Size", default=12.0, min=6.0, max=72.0, description="Text height in pixels",
                             update=_redraw)
    color: FloatVectorProperty(name="Colour", subtype='COLOR', size=4, min=0.0, max=1.0, default=COL, update=_redraw)
    arrow: EnumProperty(name="Arrows", items=ARROWS, default="ARROW", update=_redraw)
    arrow_size: FloatProperty(name="Arrow Size", default=9.0, min=2.0, max=40.0, description="In pixels",
                              update=_redraw)
    precision: IntProperty(name="Decimals", default=-1, min=-1, max=8,
                           description="Decimals shown; -1: as Measure shows it (up to 6 significant digits)",
                           update=_redraw)
    ext_gap: FloatProperty(name="Gap", default=4.0, min=0.0, max=40.0,
                           description="Space between the point measured and its extension line, in pixels",
                           update=_redraw)
    ext_over: FloatProperty(name="Overshoot", default=6.0, min=0.0, max=40.0,
                            description="How far extension lines run past the dimension line, in pixels",
                            update=_redraw)


def ensure_styles(scene):
    """The scene's styles, with Default made when there are none (not from a draw callback)."""
    sts = scene.nproto_annot_styles
    if not len(sts):
        sts.add().name = "Default"
        st = sts.add()
        st.name = "Engineering"
        st.precision = 2
        st.arrow = "ARROW"
    if not scene.nproto_annot_style or sts.get(scene.nproto_annot_style) is None:
        scene.nproto_annot_style = sts[0].name
    return sts


class NPROTO_OT_annot_style_add(bpy.types.Operator):
    """Add an annotation style (a copy of the current one) and make it current"""
    bl_idname = "nproto.annot_style_add"
    bl_label = "Add Annotation Style"
    bl_options = {'REGISTER', 'UNDO', 'INTERNAL'}

    def execute(self, context):
        sc = context.scene
        sts = ensure_styles(sc)
        cur = sts.get(sc.nproto_annot_style)
        st = sts.add()
        for k in ("text_size", "color", "arrow", "arrow_size", "precision", "ext_gap", "ext_over"):
            if cur is not None:
                setattr(st, k, getattr(cur, k))
        names = {x.name for x in sts if x != st}
        n = 2
        while f"Style {n}" in names:
            n += 1
        st.name = f"Style {n}"
        sc.nproto_annot_style = st.name
        return {'FINISHED'}


# --------------------------------------------------------------------------
# The Annotate tool
# --------------------------------------------------------------------------

from bpy_extras import view3d_utils  # noqa: E402
from mathutils import Vector  # noqa: E402

from . import hints  # noqa: E402
from .drawtools import REFRESH_KEYS, SketchMixin  # noqa: E402
from .measure import TargetMixin  # noqa: E402

def _view_dir(op, context):
    rv3d = op._win(context)[1]
    return np.array(rv3d.view_rotation @ Vector((0.0, 0.0, -1.0)), float)


def linear_frame(op, context, A, B, ra, rb, aligned):
    """The plane a Linear / Aligned dimension between A and B lies on (op: a
    SketchMixin tool): the drawing plane (the work plane, a Top / Front /
    Side view's grid plane, else the floor) through A; an Aligned one whose
    points stand along that plane's normal: the plane through them that
    faces the view. Kept in the points' object's space when both are on one
    object (it turns with it), else in world space."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    O, n, h, v = op._view_plane(context, through=A)
    if aligned:
        d = _unit(B - A)
        if float(np.linalg.norm(np.cross(d, n))) < 0.2:
            vd = _view_dir(op, context)
            n = _unit(vd - float(vd @ d) * d)
            h = d
            v = np.cross(n, h)
    same = ra.get("obj") and ra.get("obj") == rb.get("obj")
    fo = bpy.data.objects.get(ra["obj"]) if same else None
    return {"obj": fo.name if fo is not None else "", "x": vec_local(fo, h), "y": vec_local(fo, v)}


def from_measure(context, op, refs, m, dia):
    """P in Measure: two points pinned as an Aligned dimension, a circle's or
    arc's radius as a Radius (Diameter) dimension; None for any other reading
    (it stays a plain pinned measurement)."""
    a, b = refs
    try:
        if b is not None and a.get("t") == "point" and b.get("t") == "point":
            A, B = anchor(a)[0], anchor(b)[0]
            d = {"kind": "linear", "a": a, "b": b, "frame": linear_frame(op, context, A, B, a, b, True),
                 "mode": "aligned", "off": 0.0}
        elif b is None and m is not None and m.get("kind") == "radius" and m.get("source") == "circle" \
                and a.get("t") == "L":
            C, Q, r = np.asarray(m["centre"], float), np.asarray(m["point"], float), float(m["radius"])
            d = {"kind": "radius", "a": a, "lead": vec_local(_obj(a), 0.5 * r * _unit(Q - C))}
            if dia:
                d["dia"] = True
        else:
            return None
        if evaluate(d) is None:
            return None
    except Exception as exc:
        print("NURBS annotation from Measure:", exc)
        return None
    return add(context.scene, d)



KINDS = [("LINEAR", "Linear", "Horizontal or vertical distance between two points (the mouse picks which)",
          'DRIVER_DISTANCE', 0),
         ("ALIGNED", "Aligned", "The straight distance between two points", 'DRIVER_DISTANCE', 1),
         ("RADIUS", "Radius", "A circle's, arc's, curve's or face's radius", 'MESH_CIRCLE', 2),
         ("DIAMETER", "Diameter", "A circle's, arc's or cylinder's diameter", 'MESH_CIRCLE', 3),
         ("ANGLE", "Angle", "Between two straight edges or lines, or three points (corner first)",
          'DRIVER_ROTATIONAL_DIFFERENCE', 4),
         ("LENGTH", "Length", "A curve's or edge's whole length", 'CURVE_PATH', 5),
         ("AREA", "Area", "A face's area", 'FACESEL', 6),
         ("VOLUME", "Volume", "A solid's volume", 'MESH_CUBE', 7),
         ("NOTE", "Note", "Text with a leader to a point, edge or face", 'FONT_DATA', 8),
         ("DOT", "Name", "A label at a point, facing the view", 'SMALL_CAPS', 9)]
ORDER = [k[0] for k in KINDS]
NEEDS = {"LINEAR": "a point (or a straight edge)", "ALIGNED": "a point (or a straight edge)",
         "RADIUS": "a circle, arc, curve or face", "DIAMETER": "a circle, arc or cylinder face",
         "ANGLE": "a straight edge or line (or the corner point)", "LENGTH": "a curve or edge", "AREA": "a face",
         "VOLUME": "a solid", "NOTE": "what the note points at", "DOT": "where the name goes"}
MOUSE = [("MOUSE_LMB", "Pick / place"), ("MOUSE_RMB", "Done"), ("EVENT_ESC", "Done")]
_tool = {"draft": None, "picks": [], "handle": None}


def _draw_tool():
    """The tool's own drawing: the annotation being placed, the picks so far."""
    import gpu
    from gpu_extras.batch import batch_for_shader
    ctx = bpy.context
    region, rv3d = ctx.region, ctx.region_data
    if region is None or rv3d is None:
        return
    s = getattr(ctx.preferences.system, "ui_scale", 1.0) or 1.0
    dr = _tool.get("draft")
    if dr is not None and dr.get("ev") is not None:
        st = style_of(ctx.scene, "")
        draw_shape(region, rv3d, dr["ev"], dr.get("text", ""), COL_DRAFT, st, s, dot=bool(dr["ev"].get("dot")))
    flat = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    for P in _tool.get("picks") or ():
        q = view3d_utils.location_3d_to_region_2d(region, rv3d, Vector(tuple(float(x) for x in P)))
        if q is None:
            continue
        r = 3.5 * s
        bt = batch_for_shader(flat, 'TRIS', {"pos": [(q.x - r, q.y - r), (q.x + r, q.y - r), (q.x + r, q.y + r),
                                                      (q.x - r, q.y - r), (q.x + r, q.y + r), (q.x - r, q.y + r)]})
        flat.bind()
        flat.uniform_float("color", COL_DRAFT)
        bt.draw(flat)
    gpu.state.blend_set('NONE')


class NPROTO_OT_annotate(SketchMixin, TargetMixin, bpy.types.Operator):
    """Place names, notes and dimensions (linear, aligned, radius, diameter,
    angle, length, area, volume) that follow the model. M: the next kind;
    drag a label to move it, E edits its text, X removes it; Esc ends"""
    bl_idname = "nproto.annotate"
    bl_label = "Annotate"
    bl_options = {'REGISTER'}

    kind: EnumProperty(name="Kind", items=KINDS, default="LINEAR")

    # -- life ---------------------------------------------------------------------
    def invoke(self, context, event):
        if context.area is None or context.area.type != 'VIEW_3D':
            self.report({'WARNING'}, "Annotate: run it in a 3D View")
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        ensure_styles(context.scene)
        self.sketch_start(context)
        self._A = None
        self._curves, self._els = {}, {}
        self._picks = []                # [(ref, world point, measurepair element or None)]
        self._draft = None              # the data being placed
        self._stage = "pick"            # pick / place / text
        self._typed = ""
        self._edit = None               # the pin id whose text is typed (an existing one)
        self._drag = None               # (pin id, its data before the drag)
        self._made = 0
        if _tool["handle"] is None:
            _tool["handle"] = bpy.types.SpaceView3D.draw_handler_add(_draw_tool, (), 'WINDOW', 'POST_PIXEL')
        _tool["draft"], _tool["picks"] = None, []
        context.window_manager.modal_handler_add(self)
        self._update(context, event)
        return {'RUNNING_MODAL'}

    def _end(self, context):
        self.sketch_end(context)
        if _tool["handle"] is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(_tool["handle"], 'WINDOW')
            except Exception:
                pass
            _tool["handle"] = None
        _tool["draft"], _tool["picks"] = None, []
        from . import draw
        draw.sketch_overlay["snap"] = None
        context.area.tag_redraw()

    def _reset(self):
        self._picks, self._draft, self._stage, self._typed, self._edit, self._A = [], None, "pick", "", None, None
        _tool["draft"], _tool["picks"] = None, []

    # -- picking ------------------------------------------------------------------
    def _obj_of(self, tg):
        if tg[0] == "point":
            return getattr(self, "_snap_obj", None)
        return bpy.data.objects.get(tg[1][1])

    def _take(self, context, tg):
        """A click on tg while picking: the picks for this kind, or a warning."""
        from . import measurepin
        k = self.kind
        el = self._element(tg)
        obj = self._obj_of(tg)
        if k in ("LINEAR", "ALIGNED"):
            if tg[0] == "L" and el is not None and el["type"] == "line" and not self._picks:
                self._picks = [(measurepin.point_ref(el["A"], obj), el["A"], None),
                               (measurepin.point_ref(el["B"], obj), el["B"], None)]
            else:
                P = tg[1] if tg[0] == "point" else tg[2]
                self._picks.append((measurepin.point_ref(P, obj), np.asarray(P, float), None))
                if tg[0] == "point":
                    self.fix_plane(context, P)
            return len(self._picks) >= 2
        if k == "ANGLE":
            three = self._picks and self._picks[0][2] is None
            if tg[0] == "point" or three:
                P = tg[1] if tg[0] == "point" else tg[2]
                self._picks.append((measurepin.point_ref(P, obj), np.asarray(P, float), None))
                return len(self._picks) >= 3
            if el is None or el["type"] != "line":
                self.report({'WARNING'}, "Angle: click a straight edge or line, or a corner point")
                return False
            self._picks.append((measurepin.element_ref(tg[1]), el["P"], el))
            return len(self._picks) >= 2
        if k in ("RADIUS", "DIAMETER"):
            if tg[0] == "point" or el is None or el["type"] in ("line",):
                self.report({'WARNING'}, f"{self.kind.title()}: click a circle, arc, curve or face")
                return False
            self._picks = [(measurepin.element_ref(tg[1], at=tg[2]), np.asarray(tg[2], float), el)]
            return True
        if k == "LENGTH":
            if tg[0] != "L" or el is None:
                self.report({'WARNING'}, "Length: click a curve or an edge")
                return False
            self._picks = [(measurepin.element_ref(tg[1], at=tg[2]), np.asarray(tg[2], float), el)]
            return True
        if k == "AREA":
            if tg[0] != "F":
                self.report({'WARNING'}, "Area: click a face")
                return False
            self._picks = [(measurepin.element_ref(tg[1], at=tg[2]), np.asarray(tg[2], float), el)]
            return True
        if k == "VOLUME":
            o = obj or (bpy.data.objects.get(tg[1][1]) if tg[0] != "point" else None)
            if o is None or not store().is_nurbs(o):
                self.report({'WARNING'}, "Volume: click a solid")
                return False
            self._picks = [(obj_ref(o), _centre(o), None)]
            return True
        P = tg[1] if tg[0] == "point" else tg[2]                        # a note or a name
        ref = measurepin.point_ref(P, obj) if tg[0] == "point" else measurepin.element_ref(tg[1], at=tg[2])
        self._picks = [(ref, np.asarray(P, float), el)]
        return True

    # -- placing ------------------------------------------------------------------
    def _view_dir(self, context):
        return _view_dir(self, context)

    def _mouse_on(self, context, event, P0, n):
        return self._ray_point(context, Vector(self._mouse(context, event)), (np.asarray(P0, float), np.asarray(n, float)))

    def _base(self, context):
        """The data of the annotation being placed, before the mouse places it."""
        k = self.kind
        refs = [r for r, _, _ in self._picks]
        if k in ("LINEAR", "ALIGNED"):
            frame = linear_frame(self, context, self._picks[0][1], self._picks[1][1], refs[0], refs[1],
                                 k == "ALIGNED")
            return {"kind": "linear", "a": refs[0], "b": refs[1], "frame": frame,
                    "mode": "aligned" if k == "ALIGNED" else "h", "off": 0.0}
        if k == "ANGLE":
            if len(refs) == 3:
                return {"kind": "angle", "a": refs[0], "b": refs[1], "c": refs[2], "off": 0.0}
            return {"kind": "angle", "a": refs[0], "b": refs[1], "off": 0.0, "sides": [1.0, 1.0]}
        kind = {"RADIUS": "radius", "DIAMETER": "radius", "LENGTH": "length", "AREA": "area", "VOLUME": "volume",
                "NOTE": "note", "DOT": "dot"}[k]
        d = {"kind": kind, "a": refs[0], "lead": [0.0, 0.0, 0.0]}
        if k == "DIAMETER":
            d["dia"] = True
        return d

    def _place(self, context, event, d):
        """d placed where the mouse is (a copy)."""
        d = dict(d)
        kind = d["kind"]
        if kind == "linear":
            A, B = anchor(d["a"]), anchor(d["b"])
            if A is None or B is None:
                return d
            A, B = A[0], B[0]
            n, h, v = _frame(d)
            M = self._mouse_on(context, event, A, n)
            if M is None:
                return d
            if d.get("mode") != "aligned":
                ax = linear_axis(A, B, M, h, v)
                d["mode"] = "h" if float(abs(ax @ h)) > 0.5 else "v"
            g = linear_geom(A, B, n, None if d["mode"] == "aligned" else (h if d["mode"] == "h" else v), 0.0)
            if g is not None:
                d["off"] = linear_offset(A, g["w"], M)
            return d
        if kind == "angle":
            g = evaluate(dict(d, off=1.0, sides=[1.0, 1.0]))
            if g is None:
                return d
            V = g["corner"]
            M = self._mouse_on(context, event, V, g["plane_n"])
            if M is None:
                return d
            if d.get("c") is None:
                ea, eb = anchor(d["a"])[1], anchor(d["b"])[1]
                d["sides"] = list(angle_sides(V, ea["d"], eb["d"], M))
            d["off"] = max(float(np.linalg.norm(M - V)), 1e-9)
            return d
        if kind == "dot":
            return d
        X = anchor(d["a"])
        if X is None:
            return d
        P = X[0]
        if kind == "radius":
            ev = evaluate(d)
            if ev is not None:
                P = ev["lines"][0][1]                   # the leader's point on the curve
        M = self._mouse_on(context, event, P, self._view_dir(context))
        if M is None:
            return d
        d["lead"] = vec_local(_obj(d["a"]), M - P)
        return d

    def _preview(self, context):
        d = self._draft
        if d is None:
            _tool["draft"] = None
            return
        try:
            ev = evaluate(d)
        except Exception as exc:
            print("Annotate:", exc)
            ev = None
        tmpl = self._typed if self._stage == "text" else self._template(d)
        txt = text_of(context, d, tmpl + ("|" if self._stage == "text" else ""), ev) if ev is not None else ""
        _tool["draft"] = {"ev": ev, "text": txt}

    def _template(self, d):
        if d["kind"] == "note":
            return "Note"
        if d["kind"] == "dot":
            return "{name}" if _obj(d.get("a")) is not None else "Name"
        return "<>"

    def _commit(self, context, text=None):
        d = self._draft
        if d is None or evaluate(d) is None:
            self.report({'WARNING'}, "Nothing to place here")
            return
        p = add(context.scene, d, text if text is not None else self._template(d))
        txt, _ = pin_text(context, p)
        bpy.ops.ed.undo_push(message="Annotate")
        self.report({'INFO'}, f"{p.label}: {txt}")
        self._made += 1
        self._reset()

    # -- editing pins in place ------------------------------------------------------
    def _hover_pin(self, context, event):
        region = self._win(context)[0]
        m = self._mouse(context, event)
        return hit_at(region, m[0], m[1])

    def _drag_move(self, context, event):
        pid, d0 = self._drag
        k, p = pin_by_id(context.scene, pid)
        if p is None:
            self._drag = None
            return
        set_data(p, self._place(context, event, d0))

    # -- loop -----------------------------------------------------------------------
    def _status(self, context):
        k = dict((a, b) for a, b, *_ in KINDS)[self.kind]
        if self._stage == "text":
            state = ["type the text, Enter: done, Esc: keep the default"]
        elif self._stage == "place":
            state = ["move to place it, click: done"]
        elif self._picks:
            state = ["click the next one: " + ("a point" if self.kind in ("LINEAR", "ALIGNED") or
                                                self._picks[0][2] is None else "the second edge or line")]
        else:
            state = [f"click {NEEDS[self.kind]}" + "; drag a label to move it"]
        rows = [("Kind", [hints.key("M", f"next kind ({k})")]),
                ("Edit", [hints.key("LMB drag", "move a label"), hints.key("E", "edit its text"),
                          hints.key("X", "remove it"), hints.key("Backspace", "drop the last pick"),
                          hints.key("Esc", "done")]),
                ("Snap", self.snap_hints())]
        hints.show(context, f"Annotate · {k}", state, rows, MOUSE)

    def _update(self, context, event):
        if self._drag is not None:
            self._drag_move(context, event)
        elif self._stage == "place" and self._draft is not None:
            self._draft = self._place(context, event, self._draft)
        elif self._stage == "pick":
            P, snap = self.pick_point(context, event, prev=self._picks[-1][1] if self._picks and
                                      self.kind in ("LINEAR", "ALIGNED") else None)
            self._P = P
            from . import draw
            draw.sketch_overlay["snap"] = Vector(P) if P is not None and snap is not None else None
        _tool["picks"] = [P for _, P, _ in self._picks]
        self._preview(context)
        self._status(context)
        context.area.tag_redraw()

    def _click(self, context, event):
        if self._stage == "place":
            if self._draft is not None and self._draft["kind"] == "note":
                self._stage, self._typed = "text", ""
                return
            self._commit(context)
            return
        if not self._picks:
            pid = self._hover_pin(context, event)
            if pid is not None:
                k, p = pin_by_id(context.scene, pid)
                if p is not None:
                    from . import measurepin
                    self._drag = (pid, measurepin._data(p))
                    return
        tg = self._target(context, event)
        if tg is None:
            return
        if self._take(context, tg):
            self._draft = self._base(context)
            if self._draft["kind"] == "dot":
                self._stage, self._typed = "text", ""
            else:
                self._stage = "place"
                self._draft = self._place(context, event, self._draft)

    def _type(self, context, event):
        """Text entry for a Note / Name (new or edited)."""
        if event.value != 'PRESS':
            return
        if event.type in {'RET', 'NUMPAD_ENTER'}:
            if self._edit is not None:
                k, p = pin_by_id(context.scene, self._edit)
                if p is not None:
                    p.text = self._typed or self._orig
                    bpy.ops.ed.undo_push(message="Edit Annotation")
                self._reset()
            else:
                self._commit(context, self._typed or None)
            return
        if event.type == 'ESC':
            if self._edit is not None:
                k, p = pin_by_id(context.scene, self._edit)
                if p is not None:
                    p.text = self._orig
                self._reset()
            else:
                self._commit(context)
            return
        if event.type == 'BACK_SPACE':
            self._typed = self._typed[:-1]
        elif event.type == 'V' and (event.ctrl or event.oskey):
            self._typed += context.window_manager.clipboard.splitlines()[0] if context.window_manager.clipboard else ""
        elif event.unicode and event.unicode.isprintable():
            self._typed += event.unicode
        if self._edit is not None:
            k, p = pin_by_id(context.scene, self._edit)
            if p is not None:
                p.text = self._typed + "|"

    def modal(self, context, event):
        if self._stage == "text" and event.type not in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'TIMER'}:
            self._type(context, event)
            self._update(context, event)
            return {'RUNNING_MODAL'}
        if self.passthrough(context, event):
            return {'PASS_THROUGH'}
        if self.hints_key(context, event):
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and self._drag is not None:
            self._drag_move(context, event)
            self._drag = None
            bpy.ops.ed.undo_push(message="Move Annotation")
            self._update(context, event)
        elif event.type in REFRESH_KEYS or self.snap_key(context, event):
            self._update(context, event)
        elif event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            self._click(context, event)
            self._update(context, event)
        elif event.value == 'PRESS' and event.type == 'M' and not event.ctrl:
            self.kind = ORDER[(ORDER.index(self.kind) + 1) % len(ORDER)]
            self._reset()
            self._update(context, event)
        elif event.value == 'PRESS' and event.type == 'E' and self._stage == "pick" and not self._picks:
            pid = self._hover_pin(context, event)
            k, p = pin_by_id(context.scene, pid) if pid else (None, None)
            if p is not None:
                self._edit, self._typed, self._orig, self._stage = pid, p.text, p.text, "text"
                p.text = self._typed + "|"
            self._update(context, event)
        elif event.value == 'PRESS' and event.type in {'X', 'DEL'} and self._stage == "pick" and not self._picks:
            pid = self._hover_pin(context, event)
            k, p = pin_by_id(context.scene, pid) if pid else (None, None)
            if p is not None:
                name = p.label
                context.scene.nproto_pins.remove(k)
                HITS.pop(pid, None)
                bpy.ops.ed.undo_push(message="Remove Annotation")
                self.report({'INFO'}, f"Removed {name}")
            self._update(context, event)
        elif event.value == 'PRESS' and event.type == 'BACK_SPACE':
            if self._stage == "place":
                self._stage, self._draft = "pick", None
                self._picks = self._picks[:-1] if self.kind not in ("RADIUS", "DIAMETER", "LENGTH", "AREA", "VOLUME",
                                                                     "NOTE", "DOT") else []
            elif self._picks:
                self._picks.pop()
            self._update(context, event)
        elif event.value == 'PRESS' and event.type in {'ESC', 'RIGHTMOUSE'}:
            if self._picks or self._stage != "pick":
                self._reset()
                self._update(context, event)
                return {'RUNNING_MODAL'}
            self._end(context)
            return {'FINISHED'} if self._made else {'CANCELLED'}
        return {'RUNNING_MODAL'}


class NPROTO_MT_annotate(bpy.types.Menu):
    bl_label = "Annotate"
    bl_idname = "NPROTO_MT_annotate"

    def draw(self, context):
        lay = self.layout
        for key, name, desc, icon, _ in KINDS:
            lay.operator("nproto.annotate", text=name, icon=icon).kind = key


def draw_panel(col, context):
    """Analyze: the Annotate menu and the current style's settings."""
    sc = context.scene
    row = col.row(align=True)
    row.menu("NPROTO_MT_annotate", icon='FONT_DATA')
    if not hasattr(sc, "nproto_annot_styles"):
        return
    row.prop(context.window_manager, "nproto_annot_style_open", text="", icon='PREFERENCES', toggle=True)
    if not context.window_manager.nproto_annot_style_open:
        return
    box = col.box()
    r = box.row(align=True)
    if len(sc.nproto_annot_styles):
        r.prop_search(sc, "nproto_annot_style", sc, "nproto_annot_styles", text="Style")
    else:
        r.label(text="Style: Default")
    r.operator("nproto.annot_style_add", text="", icon='ADD')
    st = sc.nproto_annot_styles.get(sc.nproto_annot_style) if len(sc.nproto_annot_styles) else None
    if st is None:
        return
    box.prop(st, "name")
    box.prop(st, "text_size")
    box.prop(st, "color")
    r = box.row(align=True)
    r.prop(st, "arrow", text="")
    r.prop(st, "arrow_size", text="Size")
    box.prop(st, "precision")
    r = box.row(align=True)
    r.prop(st, "ext_gap")
    r.prop(st, "ext_over")


classes = (NPROTO_PG_annot_style, NPROTO_OT_annot_style_add, NPROTO_OT_annotate, NPROTO_MT_annotate)


def register():
    bpy.types.Scene.nproto_annot_styles = CollectionProperty(type=NPROTO_PG_annot_style)
    bpy.types.Scene.nproto_annot_style = StringProperty(name="Style", default="",
                                                        description="The style new annotations take", update=_redraw)
    bpy.types.WindowManager.nproto_annot_style_open = BoolProperty(name="Annotation Style", default=False,
                                                                   description="Show the annotation style's settings")


def unregister():
    if _tool["handle"] is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_tool["handle"], 'WINDOW')
        except Exception:
            pass
        _tool["handle"] = None
    for k in ("nproto_annot_styles", "nproto_annot_style"):
        if hasattr(bpy.types.Scene, k):
            delattr(bpy.types.Scene, k)
    if hasattr(bpy.types.WindowManager, "nproto_annot_style_open"):
        del bpy.types.WindowManager.nproto_annot_style_open
