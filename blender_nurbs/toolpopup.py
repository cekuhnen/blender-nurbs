"""The tools for the selection, in a menu at the mouse (F in Object Mode).

The menu looks at what is selected, and at the faces / edges picked in Face /
Edge mode, and lists the tools that take it, a few columns side by side; a
last column opens every group (the header menu's submenus). It is a Blender
menu, so typing searches it and its submenus, and it opens with the tool used
last under the mouse: F and a click runs it again.

Which tools a selection gets is the table SUGGEST below; the tools themselves
(text, icon, properties) come from toolgroups.GROUPS, so the panels, the
header menu and this menu always name a tool the same way."""

import bpy

from . import toolgroups as tg

MENU = "VIEW3D_MT_nproto_context"


# --------------------------------------------------------------------------
# what the selection is
# --------------------------------------------------------------------------

def _splines(objs):
    return sum(len(o.data.splines) for o in objs if o.type == 'CURVE')


def _solid(obj):
    from .ops import _is_solid
    return _is_solid(obj)


def situation(context):
    """(keys, summary): the SUGGEST keys that fit the selection, most
    specific first, and a line saying what is selected."""
    from . import store, subsel
    objs = list(getattr(context, "selected_objects", None) or ())
    act = getattr(context, "active_object", None)
    if act is not None and act not in objs and context.mode != 'OBJECT':
        objs.append(act)
    nurbs = [o for o in objs if store.is_nurbs(o)]
    curves = [o for o in objs if o.type == 'CURVE']
    faces = edges = 0
    for o in nurbs:
        a = subsel.get_all(o)
        faces += len(a["FACE"])
        edges += len(a["EDGE"])
    mode = subsel.kinds(context)
    keys, said = [], []

    if faces or (nurbs and "FACE" in mode and not edges):
        keys.append("FACES")
    if edges or (nurbs and "EDGE" in mode and not faces):
        keys.append("EDGES")
    if faces or edges:
        said.append(" and ".join(f"{n} {w}{'s' if n > 1 else ''}"
                                 for n, w in ((faces, "face"), (edges, "edge")) if n) + " picked")

    if nurbs and curves:
        keys.append("ON_SURFACE")
    if curves:
        n = _splines(curves)
        keys.append("CURVES" if n > 1 else "CURVE")
        said.append(f"{n} curve{'s' if n != 1 else ''}")
    if nurbs and not (faces or edges):
        if len(nurbs) > 1:
            keys.append("BODIES")
        keys.append("SOLID" if all(_solid(o) for o in nurbs) else "BODY")
        said.append(f"{len(nurbs)} NURBS bod{'ies' if len(nurbs) > 1 else 'y'}")
    have = set()
    for o in objs:
        have |= tg.kinds(o)
    if tg.SUBD in have:
        keys.append("SUBD")
    if tg.MESH in have:
        keys.append("MESH")
        said.append("mesh")
    if tg.SURFACE in have:
        keys.append("BLENDER_SURFACE")
        said.append("Blender surface")
    if not keys:
        keys.append("NOTHING")
        said.append("nothing selected" if not objs else ", ".join(o.name for o in objs[:2]))
    return keys, ", ".join(said)


# --------------------------------------------------------------------------
# which tools: (key, ((column label, (tool, ...)), ...))
# a tool is an operator id, or (operator id, {property: value}) for one of
# several table entries of an operator (Boolean Union, Twist, ...)
# --------------------------------------------------------------------------

SUGGEST = {
    "NOTHING": (
        ("Draw Curves", ("nproto.draw_curve", "nproto.draw_line", "nproto.draw_arc", "nproto.draw_circle",
                         "nproto.draw_rectangle", "nproto.draw_polygon", "nproto.draw_slot", "nproto.draw_helix")),
        ("Draw Surfaces", ("nproto.draw_plane", "nproto.draw_box", "nproto.draw_cylinder", "PRIMITIVES")),
    ),
    "FACES": (                                       # faces picked (Face mode)
        ("Faces", ("nproto.push_pull", "nproto.move_face", "nproto.rotate_face", "nproto.replace_face",
                   "nproto.extrude", "nproto.shell")),
        ("Edit Faces", ("nproto.remove_faces", "nproto.unjoin", "nproto.duplicate_faces", "nproto.remove_fillets",
                        "nproto.edit_cvs", "nproto.face_material")),
    ),
    "EDGES": (                                       # edges picked (Edge mode)
        ("Edges", ("nproto.edge_fillet", "nproto.extend", "nproto.blend_curve", "nproto.remove_edges",
                   "nproto.dup_edge", "nproto.offset_on_surface", "nproto.continuity")),
        ("Surfaces from Edges", ("nproto.loft", "nproto.planar", "nproto.boundary", "nproto.patch",
                                 "nproto.dome", "nproto.extrude", "nproto.flange", "nproto.pipe")),
    ),
    "ON_SURFACE": (                                  # curves and NURBS bodies together
        ("Curves on Surfaces", ("nproto.trim", "nproto.split", "nproto.project_curve",
                                "nproto.offset_on_surface", "nproto.emboss", "nproto.flow")),
    ),
    "CURVE": (                                       # one curve
        ("Surfaces", ("nproto.extrude", "nproto.revolve", "nproto.pipe", "nproto.planar", "nproto.flange",
                      "nproto.sweep")),
        ("Curve", ("nproto.offset_curve", "nproto.rebuild_curve", "nproto.smooth_curve", "nproto.extend_curve",
                   "nproto.align_curve", ("nproto.pattern", {"auto": True}), "nproto.mirror")),
    ),
    "CURVES": (                                      # two or more curves
        ("Surfaces", ("nproto.loft", "nproto.loft_rails", "nproto.network", "nproto.sweep",
                      "nproto.rail_revolve", "nproto.boundary", "nproto.patch", "nproto.planar",
                      "nproto.extrude")),
        ("Curves", ("nproto.blend_curve", "nproto.fillet_curves", "nproto.trim_curves", "nproto.split_curves",
                    "nproto.join_curves", "nproto.offset_curve", "nproto.rebuild_curve", "nproto.smooth_curve")),
    ),
    "BODIES": (                                      # two or more NURBS bodies
        ("Between Bodies", (("nproto.boolean", {"operation": "UNION"}),
                            ("nproto.boolean", {"operation": "DIFFERENCE"}),
                            ("nproto.boolean", {"operation": "INTERSECTION"}),
                            "nproto.join", "nproto.fillet", "nproto.match_surface", "nproto.surface_align",
                            "nproto.merge_patches", "nproto.intersect", "nproto.tween")),
    ),
    "SOLID": (                                       # a closed body (or several)
        ("Solid", ("nproto.edge_fillet", "nproto.shell", "nproto.push_pull", "nproto.edit_cvs",
                   "nproto.remove_fillets", ("nproto.remove_edges", {"all_edges": True}), "nproto.boundary_fill")),
        ("Copy and Shape", (("nproto.pattern", {"auto": True}), "nproto.mirror", ("nproto.deform", {"kind": "TWIST"}),
                            ("nproto.deform", {"kind": "BEND"}), ("nproto.deform", {"kind": "TAPER"}),
                            "nproto.brep_to_mesh")),
    ),
    "BODY": (                                        # an open surface (or several)
        ("Surface", ("nproto.edit_cvs", "nproto.rebuild_surface", "nproto.smooth_surface", "nproto.extend",
                     "nproto.offset", "nproto.thicken", "nproto.untrim", "nproto.detach_iso", "nproto.split_bezier",
                     "nproto.flip_normal")),
        ("From the Surface", ("nproto.edge_fillet", "nproto.iso_curve", "nproto.dup_edge", "nproto.continuity",
                              "nproto.section_add", ("nproto.pattern", {"auto": True}), "nproto.mirror",
                              "nproto.unroll")),
    ),
    "MESH": (
        ("Mesh", ("nproto.mesh_to_brep", "nproto.scan_tube_cage", "nproto.scan_drape_patch", "nproto.plywood")),
    ),
    "SUBD": (
        ("SubD", ("nproto.subd_to_brep", "nproto.scan_fit_cage")),
    ),
    "BLENDER_SURFACE": (
        ("Blender Surface", ("nproto.from_blender_surface",)),
    ),
}

# tools the groups do not list (the header menu's analysis entries)
EXTRA = {
    "nproto.continuity": tg._t("nproto.continuity", icon='DRIVER_DISTANCE'),
    "nproto.section_add": tg._t("nproto.section_add", icon='MOD_EDGESPLIT'),
}
MAX_COLUMNS = 4


def find(ref):
    """The toolgroups entry a SUGGEST tool names (None when there is none)."""
    if ref == "PRIMITIVES":
        return next((d for d in tg.dropdowns() if d.menu == "VIEW3D_MT_nproto_primitives"), None)
    op, props = (ref, None) if isinstance(ref, str) else ref
    for t in tg.tools():
        if t[0] == op and (t[3] or None) == props:
            return t
    if props is None:
        for t in tg.tools():
            if t[0] == op:
                return t
    return EXTRA.get(op)


def columns(context):
    """(summary, [(label, [tools])]): the menu's columns for this selection,
    each tool listed once (in the first column that has it)."""
    keys, summary = situation(context)
    seen, out = set(), []
    for k in keys:
        for label, refs in SUGGEST[k]:
            got = []
            for r in refs:
                t = find(r)
                key = (t[0], tuple(sorted((t[3] or {}).items()))) if t is not None and not isinstance(
                    t, tg.Dropdown) else r
                if t is not None and key not in seen:
                    seen.add(key)
                    got.append(t)
            if got:
                out.append((label, got))
    return summary, out[:MAX_COLUMNS]


# --------------------------------------------------------------------------
# the menu
# --------------------------------------------------------------------------

class VIEW3D_MT_nproto_context(bpy.types.Menu):
    """The NURBS tools for what is selected (F)"""
    bl_label = "NURBS"
    bl_options = {'SEARCH_ON_KEY_PRESS'}

    def draw(self, context):
        lay = self.layout
        lay.operator_context = 'INVOKE_REGION_WIN'     # the tools run in the 3D view, not in the menu
        summary, cols = columns(context)
        lay.label(text=summary[:1].upper() + summary[1:], icon='RESTRICT_SELECT_OFF')
        lay.separator()
        row = lay.row()
        for label, tools in cols:
            col = row.column()
            col.label(text=label)
            for t in tools:
                tg._button(col, t)
        col = row.column()
        col.label(text="All Tools")
        for menu, icon in (("VIEW3D_MT_nproto_curves", 'CURVE_NCURVE'),
                           ("VIEW3D_MT_nproto_surfaces", 'SURFACE_NSURFACE'),
                           ("VIEW3D_MT_nproto_curve_edit", 'CURVE_DATA'),
                           ("VIEW3D_MT_nproto_surface_edit", 'SURFACE_DATA'),
                           ("VIEW3D_MT_nproto_texture", 'TEXTURE'),
                           ("VIEW3D_MT_nproto_convert", 'MESH_DATA'),
                           ("VIEW3D_MT_nproto_scan", 'MOD_SHRINKWRAP')):
            col.menu(menu, icon=icon)


classes = (VIEW3D_MT_nproto_context,)
_keymaps = []


def register():
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is not None:
        km = kc.keymaps.new(name="Object Mode", space_type='EMPTY')
        kmi = km.keymap_items.new("wm.call_menu", 'F', 'PRESS')
        kmi.properties.name = MENU
        _keymaps.append((km, kmi))


def unregister():
    for km, kmi in _keymaps:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _keymaps.clear()
