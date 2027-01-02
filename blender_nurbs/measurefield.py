"""A measurement as a value: pinned measurements by name in typed values,
and in any number field's right-click menu.

Typed values. Wherever a tool takes a typed length or angle (the value stage
of Extrude, Fillet, Offset ..., the Line and shape tools, Move, Nudge CVs), a
pin's name stands for its value: start with = (as in Blender's own typed
input) and type =M1, =M1/2, =M2+5mm, or 2*M1 once a number has started. In
a length field the name is the pin's length, in an angle field its angle:

* two things: what the pin shows first -- the centres' distance, else the
  parallel distance, else the shortest; the angle between them;
* one thing: a circle's radius (its diameter when pinned as Ø), a straight
  edge's length, a face's tightest radius at the point;
* a comb pin: its tightest radius (R min).

A stale pin has no value (its things are gone). Names are not case sensitive.

A variable's name (variables.py: W = 120mm, n = 4, half = W/2) works the
same way: =W, =W/2 - M1.

Number fields. Right-click any number field (a panel's, an object's, the
Adjust Last Operation panel's): Use Measurement lists the pins that have a
value of the field's kind (length, angle, area, volume, mass), the
variables, and what the selection measures (its length, area, volume, mass), and puts the one you
choose into the field. In the Adjust Last Operation panel the tool runs
again with it, as when the value is typed there.
"""

import math
import re

import bpy
from bpy.props import StringProperty

from . import measurepin

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


# --------------------------------------------------------------------------
# A pin's value
# --------------------------------------------------------------------------

def pin_value(p, kind="LENGTH"):
    """The pin's value for a field of this kind, None when it has none (or
    is stale): LENGTH in Blender units, ANGLE in degrees. NONE (a plain
    number) is its length."""
    if kind == "NONE":
        kind = "LENGTH"
    d = measurepin._data(p)
    if d.get("kind"):
        from . import annotate
        return annotate.pin_value(p, kind)
    if d.get("comb"):
        c = measurepin.comb(p)
        if c is None or kind != "LENGTH" or not math.isfinite(c["rmin"]):
            return None
        return float(c["rmin"])
    m = measurepin.reading(p)
    if m is None:
        return None
    if m["kind"] == "pair":
        r = m["r"]
        if kind == "ANGLE":
            return None if r["angle"] is None else float(r["angle"][0])
        if kind != "LENGTH":
            return None
        if r["delta"] is None and r["centres"] is not None:
            return float(r["centres"][2])
        if r["delta"] is None and r["parallel"] is not None:
            return float(r["parallel"][0])
        return float(r["min"][2])
    if kind != "LENGTH":
        return None
    if m["kind"] == "distance":
        return float(m["length"])
    if m["kind"] == "radius":
        if m["source"] == "straight":
            return None if m.get("length") is None else float(m["length"])
        return float(m["radius"]) * (2.0 if d.get("dia") else 1.0)
    if m["kind"] == "point":
        return None
    rs = [r for r, _, _ in m.get("principal", ()) if math.isfinite(r)]
    return min(rs) * (2.0 if d.get("dia") else 1.0) if rs else None


def _by_name(scene):
    return {p.label.lower(): p for p in measurepin.pins(scene) if p.label}


# metres per unit of drawtools.REF_UNIT's symbols
_REF_M = {"in": 0.0254, "ft": 0.3048, "thou": 2.54e-5, "mi": 1609.344, "mm": 1e-3, "cm": 1e-2, "m": 1.0,
          "km": 1e3, "um": 1e-6}


def single(context, text, kind="LENGTH"):
    """The value (Blender units; an angle in degrees) when text is just a
    pin's name (=M1), else None: exact, without Blender's unit parser."""
    t = text.strip().lstrip("=").strip()
    p = _by_name(context.scene).get(t.lower()) if _NAME.fullmatch(t) else None
    if p is None:
        return None
    v = pin_value(p, kind)
    if v is None:
        raise ValueError(f"{p.label} has no {'angle' if kind == 'ANGLE' else 'length'}")
    return v


def expand(context, text, kind="LENGTH"):
    """text with each pin name replaced by its value, ready for Blender's
    unit parser or eval (an angle in degrees, a plain number). A length goes
    in with the scene's unit letters (0.5mm): Blender reads a plain number
    next to it in the first unit it finds, so =M1+5 is 5 more of the scene's
    unit. A leading = is dropped. Raises ValueError for a pin with no value
    of this kind."""
    from . import variables
    t = text.strip()
    if t.startswith("="):
        t = t[1:].strip()
    t = variables.expand(context.scene, t)              # a variable: its value's text, in brackets
    names = _by_name(context.scene)
    if not names:
        return t
    us = context.scene.unit_settings

    def sub(mo):
        w = mo.group(0)
        p = names.get(w.lower())
        if p is None:
            return w                            # a unit (mm, ft) or e of 1e3
        v = pin_value(p, kind)
        if v is None:
            raise ValueError(f"{p.label} has no {'angle' if kind == 'ANGLE' else 'length'}")
        if kind == "LENGTH" and us.system != 'NONE':
            from .drawtools import REF_UNIT
            sym = REF_UNIT.get(us.length_unit, "in" if us.system == 'IMPERIAL' else "m")
            return f"({v * (us.scale_length or 1.0) / _REF_M[sym]!r}{sym})"
        return f"({v!r})"
    return _NAME.sub(sub, t)


def has_names(context, text):
    """Does the typed text name a pin or a variable?"""
    from . import variables
    names = _by_name(context.scene)
    return any(w.lower() in names for w in _NAME.findall(text)) or variables.has_names(context.scene, text)


# --------------------------------------------------------------------------
# The selection's values
# --------------------------------------------------------------------------

def selection_values(context, kind):
    """[(name, value)] of what the selection measures for a field of this
    kind (Blender units; mass in kg)."""
    from . import measureinfo
    info = measureinfo.current(context)
    if not info:
        return []
    out = []
    if kind in ("LENGTH", "NONE"):
        if info["edges"]:
            out.append(("Selection length", sum(info["edges"])))
        if info["curves"]:
            out.append(("Selection length", sum(info["curves"])))
    if kind in ("AREA", "NONE"):
        if info["faces"]:
            out.append(("Selection area", sum(info["faces"])))
        if info["solids"] or info["sheets"]:
            out.append(("Selection area", sum(a for _, a, _ in info["solids"]) + sum(info["sheets"])))
    if kind in ("VOLUME", "NONE") and info["solids"]:
        out.append(("Selection volume", sum(v for v, _, _ in info["solids"])))
    if kind in ("MASS", "NONE"):
        m = measureinfo.mass(context, info)
        if m is not None:
            out.append(("Selection mass", m["mass"]))
    return out


# --------------------------------------------------------------------------
# The number field's right-click menu
# --------------------------------------------------------------------------

UNIT_KIND = {'LENGTH': "LENGTH", 'ROTATION': "ANGLE", 'AREA': "AREA", 'VOLUME': "VOLUME", 'MASS': "MASS",
             'NONE': "NONE"}


def field_kind(prop):
    """The kind of value a number property takes (None: not a number field)."""
    if prop is None or prop.type not in {'FLOAT', 'INT'}:
        return None
    return UNIT_KIND.get(prop.unit)


def _fmt(context, kind, v):
    from . import measureinfo
    if kind == "ANGLE":
        return f"{v:.4f}".rstrip("0").rstrip(".") + "°"
    if kind == "MASS":
        return measureinfo.fmt_mass(context, v)
    return measureinfo.fmt(context, v, {"AREA": 2, "VOLUME": 3}.get(kind, 1))


def choices(context, kind):
    """[(source, text, value)] the field can take: pins first, then the selection."""
    out = []
    if kind in ("LENGTH", "ANGLE", "NONE"):
        for p in measurepin.pins(context.scene):
            v = pin_value(p, kind)
            if v is not None and (kind == "ANGLE" or abs(v) > 0.0):      # (two faces meeting: no length)
                out.append((p.label, f"{p.label}   {_fmt(context, kind if kind != 'NONE' else 'LENGTH', v)}", v))
        from . import drawtools, variables
        for r in variables.table(context.scene):                         # variables: read as the field reads them
            try:
                v = drawtools.parse_length(context, "=" + r["name"]) if kind == "LENGTH" \
                    else drawtools.parse_number(context, "=" + r["name"], kind)
            except Exception:
                continue
            out.append((r["name"], f"{r['name']}   {_fmt(context, kind if kind != 'NONE' else 'LENGTH', v) if kind != 'NONE' else format(v, '.6g')}", float(v)))
    for name, v in selection_values(context, kind):
        k = kind if kind != "NONE" else {"Selection area": "AREA", "Selection volume": "VOLUME",
                                         "Selection mass": "MASS"}.get(name, "LENGTH")
        out.append((name, f"{name}   {_fmt(context, k, v)}", v))
    return out


def _field(context):
    """(owner, property, index) of the right-clicked number field, or None."""
    ptr = getattr(context, "button_pointer", None)
    prop = getattr(context, "button_prop", None)
    if ptr is None or prop is None:
        return None
    idx = -1
    t = getattr(context, "property", None)
    if t and len(t) >= 3 and isinstance(t[2], int):
        idx = t[2]
    return ptr, prop, idx


def set_field(context, ptr, prop, idx, v, kind):
    """Put v (Blender units; an angle in degrees) into the field."""
    if kind == "ANGLE":
        v = math.radians(v)
    if prop.type == 'INT':
        v = int(round(v))
    lo, hi = prop.hard_min, prop.hard_max
    v = min(max(v, lo), hi)
    ident = prop.identifier
    if getattr(prop, "is_array", False) or prop.array_length > 0:
        arr = list(getattr(ptr, ident))
        if idx < 0:
            arr = [v] * len(arr)
        else:
            arr[idx] = v
        setattr(ptr, ident, arr)
    else:
        setattr(ptr, ident, v)


class NPROTO_OT_measure_to_field(bpy.types.Operator):
    """Put this measurement into the field"""
    bl_idname = "nproto.measure_to_field"
    bl_label = "Use Measurement"
    bl_options = {'INTERNAL'}           # not the last operation: its panel stays the tool's

    source: StringProperty()

    def execute(self, context):
        f = _field(context)
        if f is None:
            self.report({'WARNING'}, "Right-click a number field to use a measurement in it")
            return {'CANCELLED'}
        ptr, prop, idx = f
        kind = field_kind(prop)
        got = next(((s, v) for s, _, v in choices(context, kind) if s == self.source), None)
        if got is None:
            self.report({'WARNING'}, f"{self.source} has no value for this field")
            return {'CANCELLED'}
        try:
            set_field(context, ptr, prop, idx, got[1], kind)
        except Exception as exc:
            self.report({'WARNING'}, f"Can't set {prop.name}: {exc}")
            return {'CANCELLED'}
        if isinstance(ptr, bpy.types.OperatorProperties):
            # the Adjust Last Operation panel: run the tool again with it, as a typed value would
            try:
                bpy.ops.ed.undo_redo()
            except Exception as exc:
                print("NURBS Use Measurement: redo:", exc)
        else:
            bpy.ops.ed.undo_push(message=f"Use Measurement {self.source}")
        for a in context.screen.areas:
            a.tag_redraw()
        return {'FINISHED'}


class NPROTO_MT_measure_to_field(bpy.types.Menu):
    bl_label = "Use Measurement"
    bl_idname = "NPROTO_MT_measure_to_field"

    def draw(self, context):
        f = _field(context)
        kind = field_kind(f[1]) if f else None
        items = choices(context, kind) if kind else []
        if not items:
            self.layout.label(text="No measurement of this kind")
        for src, txt, _ in items:
            self.layout.operator(NPROTO_OT_measure_to_field.bl_idname, text=txt).source = src


def draw_button_menu(self, context):
    """WM_MT_button_context: Use Measurement on a number field, when there is one to use."""
    f = _field(context)
    if f is None:
        return
    kind = field_kind(f[1])
    if kind is None:
        return
    try:
        items = choices(context, kind)
    except Exception as exc:
        print("NURBS Use Measurement:", exc)
        return
    if not items:
        return
    lay = self.layout
    lay.separator()
    lay.context_pointer_set("button_pointer", f[0])
    lay.menu(NPROTO_MT_measure_to_field.bl_idname, icon='DRIVER_DISTANCE')


classes = (NPROTO_OT_measure_to_field, NPROTO_MT_measure_to_field)


class WM_MT_button_context(bpy.types.Menu):
    """Blender draws a menu of this name at the end of every button's
    right-click menu (none is defined until an add-on defines it)."""
    bl_label = ""

    def draw(self, context):
        pass


_own = []                   # the WM_MT_button_context this add-on registered, if it had to


def register():
    if not hasattr(bpy.types, "WM_MT_button_context"):
        bpy.utils.register_class(WM_MT_button_context)
        _own.append(WM_MT_button_context)
    bpy.types.WM_MT_button_context.append(draw_button_menu)


def unregister():
    try:
        bpy.types.WM_MT_button_context.remove(draw_button_menu)
    except Exception:
        pass
    while _own:
        try:
            bpy.utils.unregister_class(_own.pop())
        except Exception:
            pass
