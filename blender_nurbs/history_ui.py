"""Construction history made visible and editable.

* Steps: every in-place history step (Trim, Edge Fillet, Rebuild...) can be
  clicked open to edit its settings live, muted (skipped) or removed.
* Tree: the chain of objects the active object is built from (hidden inputs
  included), each clickable to make it active (= query-edit it) and with an
  eye toggle; plus the objects built from the active one ("Used by").
"""

import json

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from . import features, smoothcv, store

_syncing = [False]

# settings each step type exposes (in this order)
STEP_FIELDS = {
    "trim": ["action", "scope", "projection", "reach", "through"],
    "edge_fillet": ["shape", "rail_type", "same_distance", "radius", "distance_b", "flip_distances", "variable",
                    "end_radius", "ends", "ends_setback", "continuity", "thumbweight",
                    "smoothing", "fill_corners", "class_a", "ca_tolerance", "ca_angle", "ca_degree", "ca_continuity"],
    "rebuild_surface": ["degree_u", "degree_v", "spans_u", "spans_v", "rebuild_smoothing",
                        "rebuild_cont_u0", "rebuild_cont_u1", "rebuild_cont_v0", "rebuild_cont_v1"],
    "extend_surface": ["extend_type", "distance"],
    "push_pull": ["distance"],
    "shell": ["thickness", "shell_side"],
    "remove_fillets": ["max_radius", "keep_others"],
    "merge_faces": ["flat_tolerance", "fit_tolerance"],
    "rotate_face": ["angle"],
    "move_face": ["move_x", "move_y", "slide", "turn", "tilt"],
    "refit_trim": ["refit_method", "refit_degree_u", "refit_degree_v", "refit_spans_u", "refit_spans_v",
                   "refit_tolerance", "refit_cont_u0", "refit_cont_u1", "refit_cont_v0", "refit_cont_v1"],
    "merge_patches": ["merge_mode", "merge_tolerance", "merge_degree", "merge_spans_u", "merge_spans_v",
                      "merge_cont_u0", "merge_cont_u1", "merge_cont_v0", "merge_cont_v1", "merge_edge_tolerance",
                      "merge_knots", "merge_seams", "merge_reduce_degree"],
    "deform": ["deform_kind", "deform_angle", "deform_factor", "deform_flat", "deform_axis", "deform_direction",
               "deform_smooth", "deform_infinite"],
    "smooth_cvs": ["smooth_strength", "smooth_passes", "smooth_u", "smooth_v", "smooth_hold_u0", "smooth_hold_u1",
                   "smooth_hold_v0", "smooth_hold_v1"],
}
MOVE_FACE_FIELDS = {"PLANE": ("move_x", "move_y"), "AXIS": ("slide", "turn"), "TURN": ("turn",),
                    "SLIDE": ("slide",), "SPHERE": ("turn", "tilt"), "FREE": ("move_x", "move_y")}
CA_DEFAULTS = {"ca_tolerance": 1e-4, "ca_angle": 0.1, "ca_degree": 7}
ROLE = {"replace_face": "replacing surface", "trim": "trim cutter", "fillet_trim": "fillet partner"}
STEP_NOTE = {"fillet_trim": "Follows its Surface Fillet (edit the fillet object)"}


def _raw_stack(obj):
    return json.loads(obj[features.PROP_STACK]) if features.PROP_STACK in obj else []


def _rebuild(obj, context):
    try:
        features.edit_rebuild(obj, context)   # dependents follow through the history handler
    except Exception as exc:
        print(f"NURBS history step edit ({obj.name}): {exc}")
        return str(exc)
    return None


def _on_step_change(self, context):
    if _syncing[0]:
        return
    obj = self.id_data
    raw = _raw_stack(obj)
    k = self.index
    if not 0 <= k < len(raw):
        return
    p = raw[k]["params"]
    op = raw[k]["op"]
    was = p.get("shape")
    for name in STEP_FIELDS.get(op, []):
        v = getattr(self, name)
        if name == "variable":
            continue
        if name == "rail_type":                 # chord: the size is the distance between the rails
            p["chord"] = self.radius if v == "CHORD" else None
            continue
        if name == "same_distance":             # a chamfer's two distances: Distance B, else none
            p["distance_b"] = None if v else self.distance_b
            continue
        if name == "distance_b":
            continue
        if name == "flip_distances":
            p["flip"] = bool(v)
            continue
        if name in ("ends", "ends_setback"):    # only a fillet of part of a tangent chain has them (kept in m)
            if p.get("ends"):
                p[name] = v if name == "ends" else float(v) * float(self.radius)
            continue
        if name == "end_radius":
            p["end_radius"] = v if self.variable and self.rail_type != "CHORD" else None
        elif name == "rebuild_smoothing":
            p["smoothing"] = float(v)
        elif name in ("imprint_scope", "imprint_extend"):      # Imprint's own scope / extend
            p[name[len("imprint_"):]] = v
        elif name in ("continuity", "ca_continuity", "ca_degree"):
            p[name] = int(v)
        else:
            p[name] = v
    if op == "edge_fillet" and p.get("shape") == "CHAMFER" and was != "CHAMFER":
        # a fillet turned into a chamfer: its size is the distance from the edge,
        # as a new chamfer's (only chamfer steps made before distances keep the ball)
        p["setback"] = True
    obj[features.PROP_STACK] = json.dumps(raw)
    err = _rebuild(obj, context)
    self.error = err or ""


def _S(**kw):
    kw.setdefault("update", _on_step_change)
    return kw


_REBUILD_CONT = [("FREE", "Free", "The edge may move with the fit"), ("G0", "G0", "Keep the edge"),
                 ("G1", "G1", "Keep the edge and its tangent planes"),
                 ("G2", "G2", "Keep the edge, its tangent planes and the curvature across it")]


class NprotoStep(bpy.types.PropertyGroup):
    index: IntProperty(default=-1)          # the step open for editing (-1: none)
    focus: BoolProperty(default=False)      # opened from the Construction Tree: the panel shows only this step
    error: StringProperty()
    action: EnumProperty(name="Action", items=[("KEEP", "Keep", "Keep the picked side"),
                                               ("DELETE", "Discard", "Remove the picked side")], **_S())
    scope: EnumProperty(name="Scope", items=[("THROUGH", "Through", "Every region on the picked side"),
                                             ("PICKED", "Picked Region", "Only the clicked region")], **_S())
    projection: EnumProperty(name="Project", items=[
        ("CURVE", "Sketch Normal", ""), ("VIEW", "View", ""), ("NORMAL", "Surface Normal", ""),
        ("X", "World X", ""), ("Y", "World Y", ""), ("Z", "World Z", "")], **_S())
    reach: EnumProperty(name="Cut", items=[("BOTH", "Both Ways", "A projected curve cuts on both sides of itself"),
                                           ("FRONT", "Along Normal", "Only along the sketch normal (the curve's Z)"),
                                           ("BACK", "Against Normal", "Only on the other side")], **_S())
    through: BoolProperty(name="Surfaces Through", description="A cutting surface is extended until it cuts "
                          "all the way through the part", **_S())
    imprint_scope: EnumProperty(name="Onto", items=[
        ("NEAREST", "Nearest Faces", "The faces the projection meets first, seen from the curve"),
        ("FACES", "Picked Faces", "Only the faces picked when the imprint was made"),
        ("THROUGH", "Through", "Every face the projection crosses")], **_S())
    imprint_extend: BoolProperty(name="Extend to Edges", description="An open curve that stops inside a face "
                                 "is carried on until it reaches the face's edges", **_S())
    shape: EnumProperty(name="Shape", items=[("CIRCULAR", "Circular", ""), ("CHAMFER", "Chamfer", ""),
                                             ("BLEND", "Blend", ""), ("SOFT", "Soft", "")], **_S())
    rail_type: EnumProperty(name="Rail", items=[
        ("RADIUS", "Rolling Ball", "The size is the radius of a ball rolling between the faces"),
        ("CHORD", "Chord", "The size is the distance between the two rails")], **_S())
    radius: FloatProperty(name="Radius", min=1e-4, soft_max=5.0, unit='LENGTH', **_S())
    variable: BoolProperty(name="Variable Radius", **_S())
    end_radius: FloatProperty(name="End Radius", min=1e-4, soft_max=5.0, unit='LENGTH', **_S())
    ends: EnumProperty(name="Ends", items=[
        ("CAP", "Cap", "Full radius to the end of the picked edges, closed by a flat cap"),
        ("RUNOUT", "Run-out", "The radius tapers to nothing over the last picked edge"),
        ("SETBACK", "Set Back", "Full radius up to Set Back short of the end, then a light bridge to the sharp edge")],
        description="Part of a tangent chain: how the fillet ends where the edge carries on sharp", **_S())
    ends_setback: FloatProperty(name="Set Back (radii)", default=3.0, min=0.5, soft_max=20.0, **_S())
    same_distance: BoolProperty(name="Same Distance", default=True, **_S())
    distance_b: FloatProperty(name="Distance B", min=1e-4, soft_max=5.0, unit='LENGTH', **_S())
    flip_distances: BoolProperty(name="Flip A / B", **_S())
    continuity: EnumProperty(name="Continuity", items=[("1", "G1", ""), ("2", "G2", ""), ("3", "G3", "")], **_S())
    thumbweight: FloatProperty(name="Fullness", min=0.1, soft_max=3.0, **_S())
    smoothing: FloatProperty(name="Smoothing", min=0.1, max=1.0, subtype='FACTOR', **_S())
    fill_corners: BoolProperty(name="Fill Corners", **_S())
    class_a: BoolProperty(name="Class-A Patches", **_S())
    ca_tolerance: FloatProperty(name="Tolerance", min=1e-6, soft_max=0.01, precision=5, unit='LENGTH', **_S())
    ca_angle: FloatProperty(name="Angle Tolerance", min=0.001, soft_max=1.0, precision=3, **_S())
    ca_degree: IntProperty(name="Max Degree", min=3, max=9, **_S())
    ca_continuity: EnumProperty(name="Ends", items=[("1", "G1", ""), ("2", "G2", "")], **_S())
    degree_u: IntProperty(name="Degree U", min=1, max=7, **_S())
    degree_v: IntProperty(name="Degree V", min=1, max=7, **_S())
    spans_u: IntProperty(name="Spans U", min=1, max=64, **_S())
    spans_v: IntProperty(name="Spans V", min=1, max=64, **_S())
    rebuild_smoothing: FloatProperty(name="Smoothing", min=0.0, max=1.0, subtype='FACTOR',
                                     description="Fairing of the CV net: calmer CVs, larger deviation", **_S())
    rebuild_cont_u0: EnumProperty(name="U start", items=_REBUILD_CONT, **_S())
    rebuild_cont_u1: EnumProperty(name="U end", items=_REBUILD_CONT, **_S())
    rebuild_cont_v0: EnumProperty(name="V start", items=_REBUILD_CONT, **_S())
    rebuild_cont_v1: EnumProperty(name="V end", items=_REBUILD_CONT, **_S())
    distance: FloatProperty(name="Distance", soft_min=-10.0, soft_max=10.0, unit='LENGTH', **_S())
    extend_type: EnumProperty(name="Type", items=[("NATURAL", "Natural", "Continue the surface's own shape"),
                                                  ("LINEAR", "Linear", "Straight on along its tangents (G1)")], **_S())
    angle: FloatProperty(name="Angle", min=-179.0, max=179.0, **_S())
    thickness: FloatProperty(name="Thickness", min=0.0, soft_max=10.0, unit='LENGTH', **_S())
    shell_side: EnumProperty(name="Side", items=[("INSIDE", "Inside", ""), ("OUTSIDE", "Outside", "")], **_S())
    max_radius: FloatProperty(name="Max Radius (0 any)", min=0.0, soft_max=10.0, unit='LENGTH', **_S())
    keep_others: BoolProperty(name="Keep Others", **_S())
    flat_tolerance: FloatProperty(name="Flat Tolerance", min=0.0, max=0.17453292519943295, subtype='ANGLE',
                                  precision=3, description="Flat faces within this angle of one plane merge too "
                                  "(refitted onto one plane: their corners move a little)", **_S())
    fit_tolerance: FloatProperty(name="Fit Tolerance", min=0.0, soft_max=1.0, unit='LENGTH', precision=4, step=0.1,
                                 description="Tangent faces on different surfaces merge too (refitted onto one "
                                 "NURBS surface within this distance)", **_S())
    move_x: FloatProperty(name="X", unit='LENGTH', **_S())
    move_y: FloatProperty(name="Y", unit='LENGTH', **_S())
    slide: FloatProperty(name="Along", unit='LENGTH', **_S())
    turn: FloatProperty(name="Turn °", min=-360.0, max=360.0, **_S())
    tilt: FloatProperty(name="Tilt °", min=-360.0, max=360.0, **_S())
    refit_method: EnumProperty(name="Method", items=[("AUTO", "Exact if possible", ""), ("FIT", "Fit", "")], **_S())
    refit_degree_u: IntProperty(name="Degree U (0 auto)", min=0, max=7, **_S())
    refit_degree_v: IntProperty(name="Degree V (0 auto)", min=0, max=7, **_S())
    refit_tolerance: FloatProperty(name="Tolerance (0 auto)", min=0.0, soft_max=0.01, precision=5, unit='LENGTH', **_S())
    refit_cont_u0: EnumProperty(name="Edge U start", items=[(k, k.title() if k == "FREE" else k, "") for k in ("FREE", "G0", "G1", "G2")], **_S())
    refit_cont_u1: EnumProperty(name="Edge U end", items=[(k, k.title() if k == "FREE" else k, "") for k in ("FREE", "G0", "G1", "G2")], **_S())
    refit_cont_v0: EnumProperty(name="Edge V start", items=[(k, k.title() if k == "FREE" else k, "") for k in ("FREE", "G0", "G1", "G2")], **_S())
    refit_cont_v1: EnumProperty(name="Edge V end", items=[(k, k.title() if k == "FREE" else k, "") for k in ("FREE", "G0", "G1", "G2")], **_S())
    refit_spans_u: IntProperty(name="Spans U (0 auto)", min=0, max=32, **_S())
    refit_spans_v: IntProperty(name="Spans V (0 auto)", min=0, max=32, **_S())
    merge_mode: EnumProperty(name="Match", items=[("EXACT", "Exact", ""), ("REDUCE", "Reduce", ""), ("REFIT", "Refit", "")], **_S())
    merge_tolerance: FloatProperty(name="Tolerance (0 auto)", min=0.0, soft_max=0.01, precision=5, unit='LENGTH', **_S())
    merge_degree: IntProperty(name="Degree", min=1, max=7, **_S())
    merge_spans_u: IntProperty(name="Spans U (0 auto)", min=0, max=32, **_S())
    merge_spans_v: IntProperty(name="Spans V (0 auto)", min=0, max=32, **_S())
    merge_cont_u0: EnumProperty(name="Edge U start", items=[(k, k.title() if k == "FREE" else k, "") for k in ("FREE", "G0", "G1", "G2")], **_S())
    merge_cont_u1: EnumProperty(name="Edge U end", items=[(k, k.title() if k == "FREE" else k, "") for k in ("FREE", "G0", "G1", "G2")], **_S())
    merge_cont_v0: EnumProperty(name="Edge V start", items=[(k, k.title() if k == "FREE" else k, "") for k in ("FREE", "G0", "G1", "G2")], **_S())
    merge_cont_v1: EnumProperty(name="Edge V end", items=[(k, k.title() if k == "FREE" else k, "") for k in ("FREE", "G0", "G1", "G2")], **_S())
    merge_edge_tolerance: FloatProperty(name="Edge Tolerance (0 auto)", min=0.0, soft_max=0.001, precision=6, unit='LENGTH', **_S())
    merge_knots: EnumProperty(name="Knots", items=[("ADAPTIVE", "Adaptive", ""), ("UNIFORM", "Uniform", "")], **_S())
    merge_seams: EnumProperty(name="Seams", items=[("KEEP", "Keep Kinks", ""), ("SMOOTH", "Smooth", "")], **_S())
    merge_reduce_degree: BoolProperty(name="Reduce Degree", **_S())
    deform_kind: EnumProperty(name="Deform", items=[("TWIST", "Twist", ""), ("BEND", "Bend", ""), ("TAPER", "Taper", "")],
                              **_S())
    deform_angle: FloatProperty(name="Angle", soft_min=-720.0, soft_max=720.0, **_S())
    deform_factor: FloatProperty(name="End Scale", soft_min=0.0, soft_max=4.0, **_S())
    deform_flat: BoolProperty(name="Flat", **_S())
    deform_axis: EnumProperty(name="Axis", items=[("AUTO", "Auto", ""), ("X", "Local X", ""), ("Y", "Local Y", ""),
                                                  ("Z", "Local Z", ""), ("LINE", "Line", "")], **_S())
    deform_direction: FloatProperty(name="Direction", soft_min=-180.0, soft_max=180.0, **_S())
    deform_smooth: BoolProperty(name="Smooth", **_S())
    deform_infinite: BoolProperty(name="Infinite", **_S())
    smooth_strength: smoothcv.strength_prop(**_S())
    smooth_passes: smoothcv.passes_prop(**_S())
    smooth_u: BoolProperty(name="Smooth U", default=True, **_S())
    smooth_v: BoolProperty(name="Smooth V", default=True, **_S())
    smooth_hold_u0: EnumProperty(name="U Start", items=smoothcv.EDGE_ITEMS, default="G0", **_S())
    smooth_hold_u1: EnumProperty(name="U End", items=smoothcv.EDGE_ITEMS, default="G0", **_S())
    smooth_hold_v0: EnumProperty(name="V Start", items=smoothcv.EDGE_ITEMS, default="G0", **_S())
    smooth_hold_v1: EnumProperty(name="V End", items=smoothcv.EDGE_ITEMS, default="G0", **_S())


def sync_step(obj, k):
    """Load stack step k's params into the step editor."""
    pg = obj.nproto_step
    raw = _raw_stack(obj)
    _syncing[0] = True
    try:
        pg.index = k
        pg.error = ""
        if not 0 <= k < len(raw):
            return
        p = raw[k]["params"]
        for name in STEP_FIELDS.get(raw[k]["op"], []):
            try:
                if name == "rail_type":
                    pg.rail_type = "CHORD" if p.get("chord") else "RADIUS"
                elif name == "same_distance":
                    pg.same_distance = p.get("distance_b") is None
                elif name == "distance_b":
                    pg.distance_b = p["distance_b"] if p.get("distance_b") is not None else p.get("radius", 0.1)
                elif name == "flip_distances":
                    pg.flip_distances = bool(p.get("flip"))
                elif name == "variable":
                    pg.variable = p.get("end_radius") is not None
                elif name == "end_radius":
                    pg.end_radius = p["end_radius"] if p.get("end_radius") is not None else 2 * p.get("radius", 0.1)
                elif name == "ends":
                    pg.ends = p.get("ends") or "CAP"
                elif name == "ends_setback":
                    pg.ends_setback = float(p.get("ends_setback") or 3.0 * p.get("radius", 0.1)) / max(p.get("radius", 0.1), 1e-9)
                elif name == "continuity":
                    pg.continuity = str(int(p.get("continuity", 2)))
                elif name == "ca_continuity":
                    pg.ca_continuity = str(int(p.get("ca_continuity", 2)))
                elif name == "smoothing":
                    pg.smoothing = float(p.get("smoothing", 0.6))
                elif name == "rebuild_smoothing":           # older Rebuild steps: none
                    pg.rebuild_smoothing = float(p.get("smoothing", 0.0))
                elif name.startswith("rebuild_cont_"):      # older Rebuild steps: free edges
                    setattr(pg, name, p.get(name, "FREE"))
                elif name == "fill_corners":
                    pg.fill_corners = bool(p.get("fill_corners", True))
                elif name == "reach":
                    pg.reach = p.get("reach", "BOTH")
                elif name == "imprint_scope":
                    pg.imprint_scope = p.get("scope", "NEAREST")
                elif name == "imprint_extend":
                    pg.imprint_extend = bool(p.get("extend", False))
                elif name == "extend_type":                 # older Extend steps: Natural
                    pg.extend_type = p.get("extend_type", "NATURAL")
                elif name == "through":
                    pg.through = bool(p.get("through", False))
                elif name == "class_a":
                    pg.class_a = bool(p.get("class_a", False))
                elif name == "flat_tolerance":
                    pg.flat_tolerance = float(p.get("flat_tolerance", 0.0))
                elif name == "fit_tolerance":
                    pg.fit_tolerance = float(p.get("fit_tolerance", 0.0))
                elif name.startswith("refit_"):         # older steps: one refit_degree, no method / edges
                    from . import refit as _rf
                    a = _rf.params_args(p)
                    v = {"refit_method": a["method"], "refit_degree_u": a["degree_u"], "refit_degree_v": a["degree_v"],
                         "refit_spans_u": a["spans_u"], "refit_spans_v": a["spans_v"],
                         "refit_tolerance": a["tol"]}.get(name)
                    setattr(pg, name, a["cont"][name[-2:]] if v is None else v)
                elif name in CA_DEFAULTS and name not in p:
                    setattr(pg, name, CA_DEFAULTS[name])
                elif name in p:
                    setattr(pg, name, p[name])
            except (TypeError, ValueError):
                pass
    finally:
        _syncing[0] = False


class NPROTO_OT_open_step(bpy.types.Operator):
    """Show / hide this history step's settings (edit them live)"""
    bl_idname = "nproto.open_step"
    bl_label = "Edit History Step"
    bl_options = {'INTERNAL'}

    index: IntProperty()

    def execute(self, context):
        obj = context.view_layer.objects.active
        if obj is None:
            return {'CANCELLED'}
        obj.nproto_step.focus = False
        if obj.nproto_step.index == self.index:
            obj.nproto_step.index = -1
        else:
            sync_step(obj, self.index)
        return {'FINISHED'}


class NPROTO_OT_step_unfocus(bpy.types.Operator):
    """Back to the whole feature: its settings and all its history steps"""
    bl_idname = "nproto.step_unfocus"
    bl_label = "Show Feature"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        obj = context.view_layer.objects.active
        if obj is not None:
            obj.nproto_step.focus = False
        return {'FINISHED'}


class NPROTO_OT_mute_step(bpy.types.Operator):
    """Skip / re-apply this history step (the step is kept)"""
    bl_idname = "nproto.mute_step"
    bl_label = "Mute History Step"
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty()
    name: StringProperty(options={'SKIP_SAVE'})    # the step's object (default: the active one)

    def execute(self, context):
        obj = bpy.data.objects.get(self.name) if self.name else context.view_layer.objects.active
        raw = _raw_stack(obj) if obj else []
        if not 0 <= self.index < len(raw):
            return {'CANCELLED'}
        p = raw[self.index]["params"]
        p["_off"] = not p.get("_off", False)
        obj[features.PROP_STACK] = json.dumps(raw)
        err = _rebuild(obj, context)
        if err:
            self.report({'ERROR'}, f"Rebuild failed: {err}")
        return {'FINISHED'}


class NPROTO_OT_history_focus(bpy.types.Operator):
    """Make this object active to see and edit its own feature and steps
    (a hidden input stays hidden; its edges are highlighted). Shift: also unhide it"""
    bl_idname = "nproto.history_focus"
    bl_label = "Go to Object"
    bl_options = {'UNDO'}

    name: StringProperty()
    root: StringProperty()      # the tree this was clicked in stays shown
    reveal: BoolProperty(default=False)

    def invoke(self, context, event):
        self.reveal = event.shift
        return self.execute(context)

    def execute(self, context):
        obj = bpy.data.objects.get(self.name)
        if obj is None:
            return {'CANCELLED'}
        from . import subsel
        if not self.reveal and subsel.picked_in_tree(context) is obj and not obj.nproto_step.focus:
            subsel.clear_tree_pick()           # clicked again: nothing picked in the list
            _redraw(context)
            return {'FINISHED'}
        if not _focus(context, obj, self.root, self.reveal):
            self.report({'WARNING'}, f"{obj.name} is not in this view layer (its collection is excluded)")
            return {'CANCELLED'}
        obj.nproto_step.focus = False          # the object itself: its feature and all steps
        return {'FINISHED'}


def _focus(context, obj, root, reveal=False):
    """Make obj active (a hidden input stays hidden: its edges are drawn as a
    ghost) and keep root's tree shown. False when obj can't be made active:
    it is in no collection of this view layer."""
    features.include_history(context)          # kept inputs live there; its checkbox may be off
    if obj.name not in context.view_layer.objects:
        return False
    if reveal:
        features.set_shown(context, obj, True)
    for o in context.selected_objects:
        o.select_set(False)
    try:
        obj.select_set(True)
    except RuntimeError:
        pass
    context.view_layer.objects.active = obj
    from . import draw, subsel
    draw.ghost["name"] = obj.name if not features.is_shown(obj) else None
    if subsel.TREE_PICK["name"] != obj.name:
        subsel.clear_tree_pick()               # the row picked before lets go (its open step closes)
    subsel.TREE_PICK["name"] = obj.name        # drawn blue while it stays the active one
    context.scene["nproto_tree_root"] = root or obj.name
    _redraw(context)
    return True


def _redraw(context):
    for area in context.screen.areas if context.screen else []:
        area.tag_redraw()


class NPROTO_OT_tree_step(bpy.types.Operator):
    """Open this history step: its object becomes active with the step's
    settings shown for editing"""
    bl_idname = "nproto.tree_step"
    bl_label = "Edit History Step"
    bl_options = {'UNDO'}

    name: StringProperty()
    root: StringProperty()
    index: IntProperty()

    def execute(self, context):
        obj = bpy.data.objects.get(self.name)
        if obj is None:
            return {'CANCELLED'}
        from . import subsel
        pg = obj.nproto_step
        if subsel.picked_in_tree(context) is obj and pg.focus and pg.index == self.index:
            subsel.clear_tree_pick()           # clicked again: the step closes, nothing picked
            _redraw(context)
            return {'FINISHED'}
        if not _focus(context, obj, self.root):
            self.report({'WARNING'}, f"{obj.name} is not in this view layer (its collection is excluded)")
            return {'CANCELLED'}
        sync_step(obj, self.index)
        obj.nproto_step.focus = True           # the panel shows just this step
        return {'FINISHED'}


class NPROTO_OT_history_toggle_hide(bpy.types.Operator):
    """Show / hide this object in the viewport"""
    bl_idname = "nproto.history_toggle_hide"
    bl_label = "Toggle Visibility"
    bl_options = {'REGISTER', 'UNDO'}

    name: StringProperty()

    def execute(self, context):
        obj = bpy.data.objects.get(self.name)
        if obj is None:
            return {'CANCELLED'}
        features.set_shown(context, obj, not features.is_shown(obj))
        return {'FINISHED'}


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

def step_label(e):
    from . import steps
    return steps.LABEL.get(e["op"], lambda p: e["op"].replace("_", " ").title())(e["params"])


def draw_steps(box, obj, only=None, bare=False):
    """The object's history steps; only=k: just step k, open (step focus);
    bare: only its settings, no row of its own (the step view)."""
    try:
        entries = features.stack(obj)
    except RuntimeError as exc:
        box.label(text=str(exc), icon='ERROR')
        return
    if not entries:
        return
    pg = obj.nproto_step
    from . import repick, steps as _steps
    doubts = _steps.doubtful_steps(obj)
    col = box.column(align=True)
    if only is None:
        col.label(text="History steps (applied in order)", icon='SORTSIZE')
    for k, e in enumerate(entries):
        if only is not None and k != only:
            continue
        off = e["params"].get("_off", False)
        is_open = pg.index == k or only == k
        if not bare:
            row = col.row(align=True)
            row.operator("nproto.mute_step", text="", icon='CHECKBOX_DEHLT' if off else 'CHECKBOX_HLT',
                         emboss=False).index = k
            sub = row.row(align=True)
            sub.active = not off
            sub.alert = k in doubts and not off      # a pick may have jumped (Re-pick in the step)
            ins = ", ".join(o.name for o, _ in e["inputs"])
            sub.operator("nproto.open_step", text=f"{k + 1}. {step_label(e)}" + (f"  ({ins})" if ins else ""),
                         icon='DISCLOSURE_TRI_DOWN' if is_open else 'DISCLOSURE_TRI_RIGHT', emboss=False).index = k
            row.operator("nproto.remove_step", text="", icon='X').index = k
        if is_open:
            inner = col.column(align=True) if bare else col.box().column(align=True)
            fields = STEP_FIELDS.get(e["op"])
            rims = None
            if e["op"] == "edge_fillet":
                from . import steps as _steps
                rims = _steps.rims_of(obj, e["params"].get("mids_local", []))
            if fields:
                soft = pg.shape == 'SOFT'
                for name in fields:
                    if name in ("rail_type", "variable", "end_radius") and soft:
                        continue                  # (a soft fillet's size is its minimum radius)
                    if name == "end_radius" and (not pg.variable or pg.rail_type == "CHORD"):
                        continue
                    if name == "variable" and pg.rail_type == "CHORD":
                        continue
                    # a chamfer's distances (steps made before them size it by the ball's radius)
                    dist = (e["op"] == "edge_fillet" and pg.shape == "CHAMFER" and pg.rail_type == "RADIUS"
                            and bool(e["params"].get("setback")))
                    two = dist and not pg.same_distance
                    if name in ("same_distance", "distance_b", "flip_distances") and not (
                            dist and (name == "same_distance" or two)):
                        continue
                    if name in ("variable", "end_radius") and two:
                        continue
                    if name in ("ends", "ends_setback") and (
                            not e["params"].get("ends") or pg.shape != "CIRCULAR" or pg.rail_type == "CHORD"
                            or pg.variable or pg.class_a or (name == "ends_setback" and pg.ends != "SETBACK")):
                        continue                  # (as the tool offers them)
                    if name == "same_distance":
                        inner.prop(pg, name, text="Two Distances", invert_checkbox=True)
                        continue
                    if name == "flip_distances":
                        inner.prop(pg, name, toggle=True)
                        continue
                    if name == "radius":
                        inner.prop(pg, name, text="Min Radius" if soft else "Chord" if pg.rail_type == "CHORD" else
                                   ("Distance A" if two else "Distance") if dist else
                                   "Ball Radius" if pg.shape == "CHAMFER" else "Radius")
                        continue
                    if name == "thumbweight" and pg.shape != 'BLEND':
                        continue
                    if name in ("smoothing", "fill_corners") and not soft:
                        continue
                    if name == "continuity" and pg.shape not in ('BLEND', 'SOFT'):
                        continue
                    if name.startswith("ca_") and soft:
                        continue                  # (every soft strip is rebuilt anyway)
                    if name == "class_a" and soft:
                        continue
                    if name.startswith("ca_") and not pg.class_a:
                        continue
                    if name.startswith("ca_") and rims and rims.get("only"):
                        continue                  # (see the note below: nothing for them to do)
                    if e["op"] == "move_face" and name not in MOVE_FACE_FIELDS[e["params"].get("mode", "PLANE")]:
                        continue                  # (a flat face's two distances, or a curved one's axis moves)
                    if e["op"] == "deform" and not _deform_shows(pg, name, e["params"]):
                        continue
                    if name.startswith("rebuild_cont_"):
                        er = inner.row(align=True)
                        er.label(text=pg.bl_rna.properties[name].name)
                        er.prop(pg, name, expand=True)
                        continue
                    if name in ("action", "ends", "continuity", "ca_continuity", "rail_type", "deform_kind", "extend_type"):
                        inner.row(align=True).prop(pg, name, expand=True)
                    else:
                        inner.prop(pg, name)
            else:
                inner.label(text=STEP_NOTE.get(e["op"], "No settings"), icon='INFO')
            if repick.can_repick(e):
                pr = inner.row(align=True)
                pr.label(text=f"Picks: {repick.pick_noun(e)}",
                         icon='EDGESEL' if repick.OPS[e["op"]][0] == "EDGE" else 'FACESEL')
                rp = pr.operator("nproto.repick_step", text="Re-pick", icon='RESTRICT_SELECT_OFF')
                rp.name, rp.index = obj.name, k
                if k in doubts and not off:
                    warn = inner.row()
                    warn.alert = True
                    warn.label(text="A pick may be wrong: Re-pick", icon='ERROR')
            if rims and rims.get("rings"):
                from .ops_trim import ring_summary
                note = inner.column(align=True)
                note.label(text=ring_summary(rims["rings"]).replace("rim ", "Rim: ", 1), icon='MESH_CIRCLE')
                if pg.class_a and rims.get("only"):
                    note.label(text="Class-A settings don't apply to it", icon='INFO')
            if e["op"] == "trim":
                inner.label(text="Keep / Discard flips the trimmed side", icon='INFO')
            if e["op"] == "rebuild_surface":
                inner.label(text=f"Result: {pg.degree_u + pg.spans_u} x {pg.degree_v + pg.spans_v} CVs  "
                                 "(viewport: amber = spans, purple = CVs)", icon='MESH_GRID')
                from . import sweeps
                sweeps.draw_rebuild_deviation(inner, bpy.context, [obj])
            if e["op"] == "smooth_cvs":
                smoothcv.draw_info(inner, bpy.context, [obj.name])
            if pg.error:
                inner.label(text=pg.error, icon='ERROR')


def _deform_shows(pg, name, p):
    """Twist / Bend / Taper: only the settings the kind uses."""
    taper = pg.deform_kind == "TAPER"
    if name == "deform_angle":
        return not taper
    if name in ("deform_factor", "deform_flat"):
        return taper
    if name == "deform_direction":
        return pg.deform_kind == "BEND" or (taper and pg.deform_flat)
    if name == "deform_axis":
        return p.get("deform_axis") != "LINE"         # a picked line stays the axis (follow it by moving it)
    if name == "deform_infinite":
        return not pg.deform_smooth
    return True


STEP_ICON = {"deform": 'MOD_SIMPLEDEFORM', "replace_face": 'FACE_MAPS', "push_pull": 'FACESEL', "shell": 'MOD_SOLIDIFY', "remove_fillets": 'SELECT_SUBTRACT', "merge_faces": 'EDGESEL', "remove_faces": 'FACESEL', "rotate_face": 'DRIVER_ROTATIONAL_DIFFERENCE', "move_face": 'ORIENTATION_GLOBAL', "untrim_region": 'SELECT_SUBTRACT', "untrim": 'LOOP_BACK', "edge_fillet": 'MOD_BEVEL', "fillet_trim": 'MOD_BEVEL', "trim": 'MOD_BOOLEAN',
             "flip_normal": 'NORMALS_FACE', "surface_align": 'SNAP_EDGE', "match_surface": 'SNAP_FACE', "extend_surface": 'FULLSCREEN_ENTER',
             "rebuild_surface": 'MOD_REMESH', "refit_trim": 'MOD_LATTICE', "merge_patches": 'MESH_GRID',
             "split_bezier": 'UV_FACESEL', "smooth_cvs": 'MOD_SMOOTH'}


def _summary(obj, steps=True):
    from .feature_ui import PRETTY
    parts = []
    h = features.history(obj)
    if h is not None:
        parts.append(PRETTY.get(h["op"], h["op"].replace("prim_", "").replace("_", " ").title()))
    elif features.PROP_HIST in obj:
        parts.append("broken")
    if not steps:            # the tree lists the steps on their own rows
        if not parts and features.PROP_BASE in obj:
            parts.append("snapshot")
        return parts[0] if parts else ("baked" if store.is_nurbs(obj) else obj.type.title())
    try:
        parts += [step_label(e).split(" ·")[0] + (" (off)" if e["params"].get("_off") else "")
                  for e in features.stack(obj)]
    except RuntimeError:
        parts.append("step lost an input")
    return " → ".join(parts) if parts else ("frozen" if store.is_nurbs(obj) else obj.type.title())


def _children(obj):
    """(object, role) pairs this object is built from, in order, unique."""
    out, seen = [], set()
    h = features.history(obj)
    if h is not None:
        for src, _ in h["inputs"]:
            if src.name not in seen:
                seen.add(src.name)
                out.append((src, "input"))
    try:
        for e in features.stack(obj):
            for src, _ in e["inputs"]:
                if src.name not in seen:
                    seen.add(src.name)
                    out.append((src, ROLE.get(e["op"], step_label(e).split(" ·")[0].lower())))
    except RuntimeError:
        pass
    return out


def build_order(root, limit=400):
    """root and everything it is built from, each once, every object after
    what it is built from (oldest first): the order the model was built in."""
    out, seen = [], set()

    def visit(o, depth):
        if o.name in seen or depth > 60 or len(out) >= limit:
            return
        seen.add(o.name)
        for src, _ in _children(o):
            visit(src, depth + 1)
        out.append(o)
    visit(root, 0)
    return out


def _row_object(col, obj, picked, root):
    """One feature that makes an object: name (click = edit it) | what it is | eye.
    Pressed (blue) while it is the one picked in the list (`picked`)."""
    split = col.split(factor=0.5, align=True)
    icon = 'OUTLINER_OB_SURFACE' if store.is_nurbs(obj) else ('OUTLINER_OB_CURVE' if obj.type == 'CURVE' else 'OBJECT_DATA')
    on = obj == picked and not obj.nproto_step.focus     # the one picked in the list: a pressed (blue) button
    op = split.row(align=True).operator("nproto.history_focus", text=obj.name, icon=icon, emboss=on, depress=on)
    op.name, op.root = obj.name, root.name
    right = split.row(align=True)
    right.label(text=_summary(obj, steps=False))
    right.operator("nproto.history_toggle_hide", text="", icon='HIDE_OFF' if features.is_shown(obj) else 'HIDE_ON',
                   emboss=False).name = obj.name


def _row_step(col, obj, k, e, picked, root):
    """One step applied to that object (a fillet, trim ...): name | settings | eye
    (on / off: the object without it)."""
    sp = col.split(factor=0.5, align=True)
    lft = sp.row(align=True)
    lft.separator(factor=1.2)
    head, _, rest = step_label(e).partition(" · ")
    off = e["params"].get("_off")
    on = obj == picked and obj.nproto_step.focus and obj.nproto_step.index == k
    from .steps import doubtful_steps
    lft.alert = not off and k in doubtful_steps(obj)       # a pick may have jumped (Re-pick in the step)
    op = lft.operator("nproto.tree_step", text=f"{k + 1}. {head}",
                      icon='ERROR' if lft.alert else STEP_ICON.get(e["op"], 'MODIFIER'), emboss=on, depress=on)
    op.name, op.root, op.index = obj.name, root.name, k
    r = sp.row(align=True)
    r.active = not off
    r.label(text=(rest or "step") + (" (off)" if off else ""))
    mo = r.operator("nproto.mute_step", text="", emboss=False, icon='HIDE_ON' if off else 'HIDE_OFF')
    mo.index, mo.name = k, obj.name


def dependents(obj, scene):
    from . import history
    names = history._dependents_map(scene).get(obj.name, set())
    return [bpy.data.objects[n] for n in sorted(names) if n in bpy.data.objects]


def upstream(obj, limit=200):
    """Every object this one is (directly or indirectly) built from."""
    out, todo = set(), [obj]
    while todo and len(out) < limit:
        o = todo.pop()
        for src, _ in _children(o):
            if src.name not in out:
                out.add(src.name)
                todo.append(src)
    return out


def tree_root(context, obj):
    """The object whose tree is shown: the one last navigated from, as long as
    the active object is part of its tree; otherwise the active object."""
    root = bpy.data.objects.get(context.scene.get("nproto_tree_root", ""))
    if root is not None and root != obj and obj.name in upstream(root):
        return root
    return obj


def draw_tree(layout, context, obj):
    """The body's history in the order it was built (oldest first): every
    feature once, each followed by the steps applied to it. The eye shows what
    a feature made: an object (shown / hidden) or a step (on / off)."""
    s = context.scene.nproto_settings
    root = tree_root(context, obj)
    box = layout.box()
    row = box.row()
    row.prop(s, "show_tree", text="History (oldest first)", emboss=False,
             icon='DISCLOSURE_TRI_DOWN' if s.show_tree else 'DISCLOSURE_TRI_RIGHT')
    if root != obj:
        op = row.operator("nproto.history_focus", text=f"Back to {root.name}", icon='BACK')
        op.name, op.root = root.name, root.name
    if not s.show_tree:
        return
    col = box.column(align=True)
    from . import subsel
    picked = subsel.picked_in_tree(context)    # None: nothing picked (a body selected in the viewport)
    for o in build_order(root):
        _row_object(col, o, picked, root)
        try:
            entries = features.stack(o)
        except RuntimeError:
            entries = []
            col.label(text="a history step lost an input", icon='ERROR')
        for k, e in enumerate(entries):
            _row_step(col, o, k, e, picked, root)
    box.label(text="Click a feature to edit it (again: unpick) · Shift+click shows it", icon='INFO')


def from_feeds(obj, scene):
    """'From: a, b · Feeds: c' for a feature's panel ('' when neither)."""
    src = list(dict.fromkeys(o.name for o in features.history_inputs(obj)))
    dst = [d.name for d in dependents(obj, scene)]
    parts = []
    if src:
        parts.append("From: " + ", ".join(src[:4]) + (" ..." if len(src) > 4 else ""))
    if dst:
        parts.append("Feeds: " + ", ".join(dst[:4]) + (" ..." if len(dst) > 4 else ""))
    return "  ·  ".join(parts)


class NPROTO_OT_bake_feature(bpy.types.Operator):
    """Bake: keep the result as it is and drop the history under it (Alias' Delete
    History). A feature stops following its inputs; a step is baked into the body
    together with what comes before it (later steps stay live). Edit CVs bakes too"""
    bl_idname = "nproto.bake_feature"
    bl_label = "Bake"
    bl_options = {'REGISTER', 'UNDO'}

    name: StringProperty()
    step: IntProperty(default=-1)

    def execute(self, context):
        obj = bpy.data.objects.get(self.name)
        if obj is None or not features.has_history(obj):
            return {'CANCELLED'}
        from . import history
        history.finish_now()                    # (a rebuild put off during a live edit: bake what it gives)
        try:
            freed = features.bake(obj, self.step)
        except Exception as exc:
            self.report({'ERROR'}, f"Bake failed: {exc}")
            return {'CANCELLED'}
        obj.nproto_step.focus = False
        obj.nproto_step.index = -1
        gone = features.purge_inputs(context, freed)
        what = obj.name if self.step < 0 else f"{obj.name} up to step {self.step + 1}"
        self.report({'INFO'}, f"Baked {what}" + (f"; deleted {len(gone)} hidden input(s) nothing uses now" if gone else ""))
        return {'FINISHED'}


class NPROTO_OT_delete_feature(bpy.types.Operator):
    """Remove this feature: its object goes and the objects it was built from
    come back (shown, selected) -- one step back, like undoing the command.
    Shift+click: delete the hidden objects it was built from too. When other
    features are built from it, choose: bake them first (they keep their
    shape) or delete them too"""
    bl_idname = "nproto.delete_feature"
    bl_label = "Delete Feature"
    bl_options = {'REGISTER', 'UNDO'}

    name: StringProperty()
    mode: EnumProperty(name="Built from it", default="BAKE",
                       items=[("BAKE", "Bake them (they keep their shape)", ""),
                              ("ALL", "Delete them too", "")])
    keep_inputs: BoolProperty(name="Bring Inputs Back", default=True,
                              description="Show and select the objects the feature was built from (off: delete the "
                                          "hidden ones nothing else uses)")

    def _users(self, context, obj):
        out, todo = [], [obj]
        while todo:
            o = todo.pop()
            for d in features.users_of(o):
                if d not in out and d is not obj:
                    out.append(d)
                    todo.append(d)
        return out

    def invoke(self, context, event):
        obj = bpy.data.objects.get(self.name)
        if obj is None:
            return {'CANCELLED'}
        self.keep_inputs = not event.shift
        if self._users(context, obj):
            return context.window_manager.invoke_props_dialog(self, width=360)
        return self.execute(context)

    def draw(self, context):
        obj = bpy.data.objects.get(self.name)
        users = self._users(context, obj) if obj else []
        self.layout.label(text=f"Built from {self.name}: " + ", ".join(u.name for u in users[:5])
                          + (" ..." if len(users) > 5 else ""))
        self.layout.prop(self, "mode", expand=True)

    def execute(self, context):
        obj = bpy.data.objects.get(self.name)
        if obj is None:
            return {'CANCELLED'}
        users = self._users(context, obj)
        baked = []                                # inputs freed by baking what is built from obj
        doomed = [obj]
        if users and self.mode == "ALL":
            doomed += users
        elif users:
            for d in features.users_of(obj):      # their history stops at this object
                st = features.stack(d)
                uses = [k for k, e in enumerate(st) if any(src is obj for src, _ in e["inputs"])]
                h = features.history(d)
                if uses:
                    baked += features.bake(d, max(uses))
                elif h is not None and any(src is obj for src, _ in h["inputs"]):
                    baked += features.bake(d, -1)
        names = [o.name for o in doomed]
        own = []                                  # what the removed features were built from
        for o in doomed:
            own += features.history_inputs(o)
        from .ops_trim import _remove_object
        for o in doomed:
            _remove_object(o)
        back, shown = [], []
        if self.keep_inputs:
            # one step back: the inputs the removed features kept hidden come back, unless
            # another Join / Thicken / ... still keeps them (a Loft or Boundary built from
            # one leaves it shown, so it doesn't count)
            alive = [o for o in dict.fromkeys(own) if _alive(o)]
            back = [o for o in alive if features.is_kept(context, o) and not features.keepers_of(o)]
            features.release_inputs(context, back)
            shown = [o for o in alive if features.is_shown(o)]
            own = []
        gone = features.purge_inputs(context, [o for o in dict.fromkeys(own + baked) if _alive(o)])
        if shown:
            from .ops import _select_only
            _select_only(context, shown)
        msg = "Deleted " + ", ".join(names)
        if back:
            msg += "; back: " + ", ".join(o.name for o in back[:6]) + (" ..." if len(back) > 6 else "")
        if gone:
            msg += f"; and {len(gone)} hidden input(s) nothing uses now"
        self.report({'INFO'}, msg)
        return {'FINISHED'}


def _alive(o):
    try:
        return o.name in bpy.data.objects
    except ReferenceError:
        return False


classes = (NprotoStep, NPROTO_OT_open_step, NPROTO_OT_mute_step, NPROTO_OT_history_focus,
           NPROTO_OT_history_toggle_hide, NPROTO_OT_tree_step, NPROTO_OT_step_unfocus,
           NPROTO_OT_bake_feature, NPROTO_OT_delete_feature)


def register():
    bpy.types.Object.nproto_step = PointerProperty(type=NprotoStep)


def unregister():
    del bpy.types.Object.nproto_step
