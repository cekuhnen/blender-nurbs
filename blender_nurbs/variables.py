"""Variables: a scene's table of named values (W = 120mm, wall = 2mm,
n = 4, half = W/2).

A variable is a name and the text of its value. Wherever a typed value takes
a pinned measurement's name (=M1: measurefield.py) it takes a variable's
too: the name stands for its text in brackets, so a variable may hold a
length with its unit, a plain number, or an expression of other variables
and pins (=W/2, =M1+wall). The field it is used in decides how the result is
read (a length, an angle, a number), as for anything else typed there.

In a constrained sketch a dimension typed with a name keeps the expression
(sketchui.py): it follows the variable, or the measurement, from then on.

The table is JSON in the scene's ID property nproto_vars: saved with the
file, part of undo, no module state."""

import json
import re

import bpy
from bpy.props import IntProperty, StringProperty

PROP = "nproto_vars"
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# what a name can't be: the unit letters Blender's parser reads, and e (1e3)
RESERVED = {"mm", "cm", "dm", "m", "km", "um", "in", "ft", "yd", "mi", "thou", "mil", "dam", "hm", "e", "pi",
            "deg", "rad", "d", "r"}


def table(scene):
    """[{"name", "expr"}] in the order they were made."""
    try:
        rows = json.loads(scene.get(PROP) or "[]")
    except (TypeError, ValueError):
        return []
    return [r for r in rows if isinstance(r, dict) and r.get("name")]


def _save(scene, rows):
    scene[PROP] = json.dumps([{"name": str(r["name"]), "expr": str(r.get("expr", ""))} for r in rows])


def by_name(scene):
    return {r["name"].lower(): r for r in table(scene)}


def check_name(scene, name, skip=None):
    """The name as it will be kept; raises ValueError with what is wrong."""
    name = name.strip()
    if not _NAME.fullmatch(name):
        raise ValueError("a name is letters, digits and _, starting with a letter")
    if name.lower() in RESERVED:
        raise ValueError(f"{name} is a unit")
    from . import measurepin
    if any(p.label and p.label.lower() == name.lower() for p in measurepin.pins(scene)):
        raise ValueError(f"{name} is a measurement's name")
    if any(r["name"].lower() == name.lower() and i != skip for i, r in enumerate(table(scene))):
        raise ValueError(f"there is a variable {name} already")
    return name


def expand(scene, text, _seen=()):
    """text with every variable's name replaced by its value's text in
    brackets (variables in that are expanded too). Raises ValueError for a
    variable that leads back to itself."""
    rows = by_name(scene)
    if not rows:
        return text

    def sub(mo):
        w = mo.group(0)
        r = rows.get(w.lower())
        if r is None:
            return w
        if w.lower() in _seen:
            raise ValueError(f"{r['name']} is defined by itself")
        inner = r.get("expr", "").strip().lstrip("=").strip()
        if not inner:
            raise ValueError(f"{r['name']} has no value")
        return "(" + expand(scene, inner, _seen + (w.lower(),)) + ")"
    return _NAME.sub(sub, text)


def has_names(scene, text):
    rows = by_name(scene)
    return any(w.lower() in rows for w in _NAME.findall(text))


def set_var(scene, name, expr, index=None):
    """Add a variable, or change the one at index. Returns its index."""
    rows = table(scene)
    name = check_name(scene, name, skip=index)
    expr = expr.strip()
    if not expr:
        raise ValueError("a value: 120mm, 4, =W/2")
    old = None if index is None else dict(rows[index])
    if index is None:
        rows.append({"name": name, "expr": expr})
        index = len(rows) - 1
    else:
        rows[index] = {"name": name, "expr": expr}
    _save(scene, rows)
    try:
        expand(scene, name)                             # no variable may lead back to itself
    except ValueError:
        if old is None:
            rows.pop()
        else:
            rows[index] = old
        _save(scene, rows)
        raise
    return index


def remove_var(scene, index):
    rows = table(scene)
    if 0 <= index < len(rows):
        del rows[index]
        _save(scene, rows)


def shown(context, row):
    """What a variable comes to, for the table: as a length where it reads as
    one, else a number; "" when it can't be read."""
    from . import drawtools
    expr = row.get("expr", "")
    plain = re.fullmatch(r"\s*=?\s*[-+]?[0-9.]+(e[-+]?[0-9]+)?\s*", expr, re.I) is not None
    try:
        if plain:
            return ""
        v = drawtools.parse_length(context, "=" + row["name"])
        from . import annotate
        return annotate.fmt_value(context, float(v), "LENGTH", -1)
    except Exception:
        try:
            return f"{float(drawtools.parse_number(context, '=' + row['name'], 'NONE')):.6g}"
        except Exception:
            return "?"


# --------------------------------------------------------------------------
# Operators and the panel
# --------------------------------------------------------------------------

def _after(context):
    """The sketch dimensions that use a variable follow it."""
    from . import sketchui
    try:
        sketchui.refresh(context)
    except Exception as exc:
        print("NURBS variables:", exc)
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            area.tag_redraw()


class NPROTO_OT_var_set(bpy.types.Operator):
    """Add a variable, or change one: a name and its value (120mm, 4, =W/2, =M1+wall). Use its name in any \
typed value (=W, =W/2); a sketch dimension typed that way follows it"""
    bl_idname = "nproto.var_set"
    bl_label = "Variable"
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty(default=-1, options={'HIDDEN'})
    name: StringProperty(name="Name")
    expr: StringProperty(name="Value")

    def invoke(self, context, event):
        rows = table(context.scene)
        if 0 <= self.index < len(rows):
            self.name, self.expr = rows[self.index]["name"], rows[self.index]["expr"]
        else:
            self.name, self.expr = "", ""
        return context.window_manager.invoke_props_dialog(self, width=260)

    def execute(self, context):
        try:
            set_var(context.scene, self.name, self.expr, self.index if self.index >= 0 else None)
        except ValueError as exc:
            self.report({'WARNING'}, f"Variable: {exc}")
            return {'CANCELLED'}
        _after(context)
        return {'FINISHED'}


class NPROTO_OT_var_remove(bpy.types.Operator):
    """Remove this variable (a dimension that uses it keeps its last value and says so)"""
    bl_idname = "nproto.var_remove"
    bl_label = "Remove Variable"
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty(options={'HIDDEN'})

    def execute(self, context):
        remove_var(context.scene, self.index)
        _after(context)
        return {'FINISHED'}


class VIEW3D_PT_nproto_variables(bpy.types.Panel):
    """Variables: named values for typed fields and sketch dimensions"""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "NURBS Proto"
    bl_label = "Variables"
    bl_order = 9
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        lay = self.layout
        rows = table(context.scene)
        col = lay.column(align=True)
        for i, r in enumerate(rows):
            row = col.row(align=True)
            val = shown(context, r)
            op = row.operator("nproto.var_set", text=f"{r['name']}  =  {r['expr'].lstrip('=')}" + (f"   ({val})" if val else ""))
            op.index = i
            row.operator("nproto.var_remove", text="", icon='X').index = i
        lay.operator("nproto.var_set", text="Add Variable", icon='ADD').index = -1
        if not rows:
            lay.label(text="Use a name in any typed value: =W/2")


classes = (NPROTO_OT_var_set, NPROTO_OT_var_remove, VIEW3D_PT_nproto_variables)
