"""Managing pins and annotations: collections, visibility, selection by type.

Every pin (a measurement, a comb, a dimension, a note or a name) belongs to
a Blender collection, by default the one its object is in (else the active
collection when it was placed); Pin.collection holds it. A pin is drawn
when its own eye is on, the header's ruler is on, and its collection is
shown: not excluded or hidden in the view layer (with its parents), and its
Annotations eye on (Collection.nproto_annot_show), which hides only the
annotations, not the objects. So hiding a collection in the Outliner hides
its objects' dimensions with them, as Rhino's layers do.

Pins can be selected, as Alias picks locators by type: a click on a label
in the Annotate tool (Shift adds), a row in the Measurements list, or
Select by type (dimensions, one kind, notes, names, readings, combs, stale
ones), which skips hidden pins by default. The selection can then be hidden,
moved to another collection, given a style, or deleted (again only the
shown ones unless asked).
"""

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty

COL_SEL = (1.0, 0.63, 0.24, 1.0)       # Blender's selected-object orange

TYPES = [
    ("ALL", "All", "Every pin and annotation", 'SELECT_SET'),
    ("DIMENSIONS", "Dimensions", "Every dimension (linear, radius, angle, length, area, volume, ordinate, "
     "deviation)", 'DRIVER_DISTANCE'),
    ("LINEAR", "Linear", "Linear and aligned dimensions", 'DRIVER_DISTANCE'),
    ("RADIUS", "Radius", "Radius and diameter dimensions", 'MESH_CIRCLE'),
    ("ANGLE", "Angle", "Angle dimensions", 'DRIVER_ROTATIONAL_DIFFERENCE'),
    ("LENGTH", "Length", "Curve length dimensions", 'CURVE_PATH'),
    ("AREA", "Area", "Area dimensions", 'FACESEL'),
    ("VOLUME", "Volume", "Volume dimensions", 'MESH_CUBE'),
    ("ORDINATE", "Ordinate", "Ordinate dimensions", 'ORIENTATION_GLOBAL'),
    ("DEVIATION", "Deviation", "Deviation locators", 'MOD_SHRINKWRAP'),
    ("NOTE", "Notes", "Notes with a leader", 'FONT_DATA'),
    ("DOT", "Names", "Name dots", 'SMALL_CAPS'),
    ("READING", "Measurements", "Pinned readings from Measure", 'PINNED'),
    ("COMB", "Combs", "Pinned curvature combs", 'IPO_EASE_IN_OUT'),
    ("STALE", "Stale", "Pins whose geometry is gone", 'ERROR'),
]
TYPE_NAMES = {k: n for k, n, *_ in TYPES}


# --------------------------------------------------------------------------
# Types and visibility
# --------------------------------------------------------------------------

def pin_type(p):
    """A pin's kind: an annotation's kind ("linear", "note" ...), "comb" or "reading"."""
    from . import measurepin
    d = measurepin._data(p)
    if d.get("kind"):
        return d["kind"]
    return "comb" if d.get("comb") else "reading"


def is_stale(context, p):
    from . import measurepin
    try:
        return bool(measurepin.text(context, p)[1])
    except Exception:
        return True


def matches(context, p, typ):
    """Whether pin p is of select type typ (TYPES)."""
    from . import annotate
    k = pin_type(p)
    if typ == "ALL":
        return True
    if typ == "DIMENSIONS":
        return k in annotate.DIM_KINDS
    if typ == "STALE":
        return is_stale(context, p)
    return k == typ.lower()


def collection_vis(view_layer):
    """Collection name -> whether its annotations show in view_layer (its
    layer collection and parents included, not excluded, not hidden, and
    their Annotations eyes on); collections not in the view layer: absent."""
    out = {}

    def walk(lc, up):
        c = lc.collection
        on = up and not lc.exclude and not lc.hide_viewport and not c.hide_viewport and \
            bool(getattr(c, "nproto_annot_show", True))
        out[c.name] = on
        for ch in lc.children:
            walk(ch, on)

    if view_layer is not None:
        for ch in view_layer.layer_collection.children:
            walk(ch, True)
    return out


def shown(p, vis=None, view_layer=None):
    """Whether pin p is drawn: its eye, and its collection (vis: collection_vis)."""
    if not p.visible:
        return False
    c = p.collection
    if c is None:
        return True
    if vis is None:
        vis = collection_vis(view_layer if view_layer is not None else bpy.context.view_layer)
    return vis.get(c.name, False)


def default_collection(scene, names):
    """The collection a new pin on objects names goes in: the first object's
    first collection in this scene, else the active one; None: the scene's."""
    inscene = {c.name for c in scene.collection.children_recursive}
    for n in names:
        obj = bpy.data.objects.get(n)
        if obj is None:
            continue
        for c in obj.users_collection:
            if c.name in inscene:
                return c
        return None
    c = getattr(bpy.context, "collection", None)
    return c if c is not None and c.name in inscene else None


def assign(scene, p, names):
    try:
        p.collection = default_collection(scene, names)
    except Exception:
        pass


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def selected(scene, skip_hidden=True):
    from . import measurepin
    vis = collection_vis(bpy.context.view_layer) if skip_hidden else None
    return [p for p in measurepin.pins(scene) if p.select and (not skip_hidden or shown(p, vis))]


def select_type(context, typ, extend=False, skip_hidden=True):
    """Select the pins of type typ; extend keeps the others. The count selected."""
    from . import measurepin
    vis = collection_vis(context.view_layer)
    n = 0
    for p in measurepin.pins(context.scene):
        take = matches(context, p, typ) and (not skip_hidden or shown(p, vis))
        if take:
            p.select = True
            n += 1
        elif not extend:
            p.select = False
    return n


def click(scene, pid, extend=False):
    """A click on pin pid's label or row: it alone selected, or (extend) toggled."""
    from . import measurepin
    for p in measurepin.pins(scene):
        if measurepin._data(p).get("id", p.data) == pid:
            p.select = not p.select if extend else True
        elif not extend:
            p.select = False


def deselect_all(scene):
    from . import measurepin
    for p in measurepin.pins(scene):
        p.select = False


def delete(scene, pins_):
    """Remove pins_ from the scene; their names."""
    from . import annotate
    ids = {p.as_pointer() for p in pins_}
    names = []
    for k in reversed(range(len(scene.nproto_pins))):
        p = scene.nproto_pins[k]
        if p.as_pointer() in ids:
            names.append(p.label)
            annotate.HITS.pop(_pid(p), None)
            scene.nproto_pins.remove(k)
    if names:
        from . import sketchui
        sketchui.prune(scene)               # a sketch's driving dimension: its relation goes with it
    return names[::-1]


def _pid(p):
    from . import measurepin
    return measurepin._data(p).get("id", p.data)


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------

class NPROTO_OT_annot_select(bpy.types.Operator):
    """Select the pins and annotations of one type (Alias's Pick Locator)"""
    bl_idname = "nproto.annot_select"
    bl_label = "Select Annotations"
    bl_options = {'REGISTER', 'UNDO'}

    type: EnumProperty(name="Type", items=[t[:4] + (i,) for i, t in enumerate(TYPES)], default="ALL")
    extend: BoolProperty(name="Extend", default=False, description="Keep the ones already selected")
    skip_hidden: BoolProperty(name="Skip Hidden", default=True,
                              description="Leave out pins that are hidden, or whose collection is")

    def execute(self, context):
        from . import measurepin
        n = select_type(context, self.type, self.extend, self.skip_hidden)
        measurepin._redraw()
        self.report({'INFO'}, f"{TYPE_NAMES[self.type]}: {n} selected")
        return {'FINISHED'}


class NPROTO_OT_annot_click(bpy.types.Operator):
    """Select this one (Shift: add it or take it away)"""
    bl_idname = "nproto.annot_click"
    bl_label = "Select Pin"
    bl_options = {'REGISTER', 'UNDO', 'INTERNAL'}

    index: bpy.props.IntProperty(default=-1)
    extend: BoolProperty(default=False, options={'SKIP_SAVE'})

    def invoke(self, context, event):
        self.extend = event.shift or event.ctrl or event.oskey
        return self.execute(context)

    def execute(self, context):
        from . import measurepin
        sc = context.scene
        if not 0 <= self.index < len(sc.nproto_pins):
            return {'CANCELLED'}
        click(sc, _pid(sc.nproto_pins[self.index]), self.extend)
        measurepin._redraw()
        return {'FINISHED'}


ACTIONS = [("HIDE", "Hide", "Hide the selected ones (their eye off)", 'HIDE_ON'),
           ("REVEAL", "Show All", "Show every hidden pin and select them", 'HIDE_OFF'),
           ("DELETE", "Delete", "Delete the selected ones", 'TRASH'),
           ("DESELECT", "Deselect", "Deselect all", 'SELECT_SET')]


class NPROTO_OT_annot_edit(bpy.types.Operator):
    """Hide, show or delete the selected pins and annotations"""
    bl_idname = "nproto.annot_edit"
    bl_label = "Edit Annotations"
    bl_options = {'REGISTER', 'UNDO'}

    action: EnumProperty(name="Action", items=[a[:4] + (i,) for i, a in enumerate(ACTIONS)], default="HIDE")
    skip_hidden: BoolProperty(name="Skip Hidden", default=True,
                              description="Leave the hidden ones alone (those whose collection is hidden too)")

    @classmethod
    def description(cls, context, props):
        return {a[0]: a[2] for a in ACTIONS}.get(props.action, cls.__doc__)

    def execute(self, context):
        from . import measurepin
        sc = context.scene
        if self.action == "REVEAL":
            n = 0
            for p in measurepin.pins(sc):
                p.select = not p.visible
                n += not p.visible
                p.visible = True
            self.report({'INFO'}, f"Showed {n}")
        elif self.action == "DESELECT":
            deselect_all(sc)
        else:
            sel = selected(sc, self.skip_hidden)
            if not sel:
                self.report({'WARNING'}, "Nothing selected")
                return {'CANCELLED'}
            if self.action == "HIDE":
                for p in sel:
                    p.visible = False
                    p.select = False
                self.report({'INFO'}, f"Hid {len(sel)}")
            else:
                names = delete(sc, sel)
                self.report({'INFO'}, "Deleted " + ", ".join(names))
        measurepin._redraw()
        return {'FINISHED'}


class NPROTO_OT_annot_move(bpy.types.Operator):
    """Move the selected pins and annotations to a collection (they show and hide with it)"""
    bl_idname = "nproto.annot_move"
    bl_label = "Move to Collection"
    bl_options = {'REGISTER', 'UNDO'}

    collection: StringProperty(name="Collection", default="",
                               description="The collection they go in (empty: the scene's, always shown)")

    def invoke(self, context, event):
        if not selected(context.scene):
            self.report({'WARNING'}, "Nothing selected")
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        self.layout.prop_search(self, "collection", bpy.data, "collections")

    def execute(self, context):
        from . import measurepin
        c = bpy.data.collections.get(self.collection) if self.collection else None
        if self.collection and c is None:
            self.report({'WARNING'}, f"No collection {self.collection!r}")
            return {'CANCELLED'}
        sel = selected(context.scene)
        for p in sel:
            p.collection = c
        measurepin._redraw()
        self.report({'INFO'}, f"Moved {len(sel)} to {c.name if c else 'Scene Collection'}")
        return {'FINISHED'}


class NPROTO_OT_annot_restyle(bpy.types.Operator):
    """Give the selected annotations the current style"""
    bl_idname = "nproto.annot_restyle"
    bl_label = "Apply Style"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import annotate, measurepin
        sc = context.scene
        sel = [p for p in selected(sc) if measurepin._data(p).get("kind") in annotate.KIND_SET]
        if not sel:
            self.report({'WARNING'}, "No annotation selected")
            return {'CANCELLED'}
        for p in sel:
            p.style = sc.nproto_annot_style
        measurepin._redraw()
        self.report({'INFO'}, f"{len(sel)} in {sc.nproto_annot_style or 'Default'}")
        return {'FINISHED'}


class NPROTO_MT_annot_select(bpy.types.Menu):
    """Select pins and annotations by type"""
    bl_label = "Select by Type"
    bl_idname = "NPROTO_MT_annot_select"

    def draw(self, context):
        lay = self.layout
        for k, name, desc, icon in TYPES:
            lay.operator("nproto.annot_select", text=name, icon=icon).type = k
            if k in ("DIMENSIONS", "DEVIATION", "DOT", "COMB"):
                lay.separator()
        lay.operator("nproto.annot_edit", text="Deselect All", icon='X').action = "DESELECT"


# --------------------------------------------------------------------------
# Panel (inside Analyze > Measurements)
# --------------------------------------------------------------------------

def draw_tools(box, context):
    """The Select by Type menu and, with a selection, what to do with it."""
    sc = context.scene
    r = box.row(align=True)
    r.menu("NPROTO_MT_annot_select", text="Select", icon='RESTRICT_SELECT_OFF')
    if any(not p.visible for p in sc.nproto_pins):
        r.operator("nproto.annot_edit", text="", icon='HIDE_OFF').action = "REVEAL"
    n = len(selected(sc, False))
    if not n:
        return
    r = box.row(align=True)
    r.label(text=f"{n} selected")
    r.operator("nproto.annot_edit", text="", icon='HIDE_ON').action = "HIDE"
    r.operator("nproto.annot_move", text="", icon='OUTLINER_COLLECTION')
    if len(getattr(sc, "nproto_annot_styles", ())):
        r.operator("nproto.annot_restyle", text="", icon='BRUSHES_ALL')
    r.operator("nproto.annot_edit", text="", icon='TRASH').action = "DELETE"
    r.operator("nproto.annot_edit", text="", icon='X').action = "DESELECT"


def groups(scene):
    """[(collection or None, [(index, pin)])] in the order the pins come."""
    from . import measurepin
    out, at = [], {}
    for k, p in enumerate(measurepin.pins(scene)):
        c = p.collection
        key = c.name if c is not None else ""
        if key not in at:
            at[key] = len(out)
            out.append((c, []))
        out[at[key]][1].append((k, p))
    return out


def group_header(box, c, n, vis):
    """A collection's header row: its name, count and Annotations eye."""
    r = box.row(align=True)
    if c is None:
        r.label(text=f"Scene Collection ({n})", icon='OUTLINER_COLLECTION')
        return True
    on = vis.get(c.name, False)
    sub = r.row(align=True)
    sub.active = on
    sub.label(text=f"{c.name} ({n})" + ("" if c.name in vis else "  (not in this view layer)"),
              icon='OUTLINER_COLLECTION')
    r.prop(c, "nproto_annot_show", text="", emboss=False,
           icon='HIDE_OFF' if c.nproto_annot_show else 'HIDE_ON')
    return on


classes = (NPROTO_OT_annot_select, NPROTO_OT_annot_click, NPROTO_OT_annot_edit, NPROTO_OT_annot_move,
           NPROTO_OT_annot_restyle, NPROTO_MT_annot_select)


def register():
    from . import measurepin
    bpy.types.Collection.nproto_annot_show = BoolProperty(
        name="Show Annotations", default=True, update=lambda s, c: measurepin._redraw(),
        description="Show the annotations and pinned measurements in this collection (not its objects)")


def unregister():
    if hasattr(bpy.types.Collection, "nproto_annot_show"):
        del bpy.types.Collection.nproto_annot_show
