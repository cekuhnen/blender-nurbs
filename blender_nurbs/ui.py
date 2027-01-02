"""Sidebar panels (active object, analyze, settings), scene settings. The tool
panels and menus are in toolgroups.py."""

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty

from . import features, store
from .kernel import load as load_kernel


_applying_preset = [False]      # a preset sets several tolerances: one retessellation, not one per value


def _retess(self, context):
    if _applying_preset[0]:
        return
    scene = self.id_data if isinstance(getattr(self, "id_data", None), bpy.types.Scene) else context.scene
    from . import meshdetail
    meshdetail.changed([o for o in scene.objects if store.own_detail(o) is None], context)


def _rezoom(self, context):
    from . import meshdetail
    if not bpy.app.background:
        meshdetail.changed(None, context)


# Quality presets: Fast / Medium / Fine set several tolerances at once; the
# enum is worked out from the values (Custom when they were set by hand), so
# it never disagrees with them -- also in files made before it existed.
# Medium is the defaults.
QUALITY_NAMES = ("FAST", "MEDIUM", "FINE", "CUSTOM")
DISPLAY_QUALITY = {
    "FAST": {"chord_tolerance": 0.001, "angle_tolerance": 10.0, "edge_angle_tolerance": 3.0, "max_edge_rel": 1.0 / 20.0},
    "MEDIUM": {"chord_tolerance": 0.0005, "angle_tolerance": 5.0, "edge_angle_tolerance": 2.0, "max_edge_rel": 1.0 / 30.0},
    "FINE": {"chord_tolerance": 0.0002, "angle_tolerance": 2.5, "edge_angle_tolerance": 1.0, "max_edge_rel": 1.0 / 50.0},
}
ANALYSIS_QUALITY = {
    "FAST": {"zebra_angle": 2.0, "zebra_chord": 0.001, "curv_angle": 10.0, "curv_chord": 0.004},
    "MEDIUM": {"zebra_angle": 1.0, "zebra_chord": 0.0005, "curv_angle": 5.0, "curv_chord": 0.002},
    "FINE": {"zebra_angle": 0.5, "zebra_chord": 0.0002, "curv_angle": 2.5, "curv_chord": 0.001},
}


def _preset_of(group, presets):
    """Index (into QUALITY_NAMES) of the preset whose values the group has."""
    for i, name in enumerate(QUALITY_NAMES[:3]):
        if all(abs(getattr(group, k) - x) <= 1e-5 * abs(x) + 1e-12 for k, x in presets[name].items()):
            return i
    return 3


def _apply_preset(group, presets, value):
    name = QUALITY_NAMES[value]
    if name not in presets:
        return False                 # Custom: keep the values as they are
    _applying_preset[0] = True
    try:
        for k, x in presets[name].items():
            setattr(group, k, x)
    finally:
        _applying_preset[0] = False
    return True


def _set_display_quality(self, value):
    if _apply_preset(self, DISPLAY_QUALITY, value):
        _retess(self, bpy.context)


def _set_analysis_quality(self, value):
    if _apply_preset(self, ANALYSIS_QUALITY, value):
        _redraw_views(bpy.context)


def _quality_items(what, numbers):
    def fmt(name):
        return ", ".join(numbers(name))
    return [("FAST", "Fast", f"{what}: coarser, quickest to build ({fmt('FAST')})", 0),
            ("MEDIUM", "Medium", f"{what}: the defaults ({fmt('MEDIUM')})", 1),
            ("FINE", "Fine", f"{what}: finer, slower to build ({fmt('FINE')})", 2),
            ("CUSTOM", "Custom", "Tolerances set by hand (below)", 3)]


_DISPLAY_ITEMS = _quality_items(
    "Display mesh", lambda n: (f"angle {DISPLAY_QUALITY[n]['angle_tolerance']:g}°",
                               f"chord {DISPLAY_QUALITY[n]['chord_tolerance']:g}",
                               f"edges {DISPLAY_QUALITY[n]['edge_angle_tolerance']:g}°",
                               f"max edge 1/{round(1 / DISPLAY_QUALITY[n]['max_edge_rel'])}"))
_ANALYSIS_ITEMS = _quality_items(
    "Analysis mesh", lambda n: (f"zebra / draft / matcap {ANALYSIS_QUALITY[n]['zebra_angle']:g}°",
                                f"curvature {ANALYSIS_QUALITY[n]['curv_angle']:g}°"))


def _redraw_views(context):
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _rd(self, context):
    _redraw_views(context)


_env_items = []


def _env_source_items(self, context):
    """Light Tunnel, Horizon, then Blender's bundled HDRIs (the list is kept
    alive here: Blender doesn't copy a dynamic enum's strings)."""
    if not _env_items:
        from . import environments as env
        _env_items.extend(env.PROCEDURAL)
        for n in env.hdri_names():
            _env_items.append((n, n.replace("_", " ").title(), f"Blender's {n} HDRI (1K, CC0, Poly Haven)"))
    return _env_items


def _one_map(settings, which):
    """Zebra, Draft Angle and Curvature Map are exclusive (one surface overlay)."""
    if getattr(settings, which):
        for other in ("show_zebra", "show_draft", "show_curvature", "show_matcap", "show_scan_dev"):
            if other != which and getattr(settings, other):
                setattr(settings, other, False)
    _redraw_views(bpy.context)


def _on_pause(self, context):
    """Pause Rebuild switched off: build everything that waited."""
    if self.pause_rebuild:
        _redraw_views(context)
        return
    from . import history
    n, errors = history.rebuild_waiting(context)
    for e in errors:
        print("NURBS rebuild after pause:", e)
    _redraw_views(context)


class NPROTO_OT_rebuild_waiting(bpy.types.Operator):
    """Build every surface whose settings changed while Pause Rebuild was on (and what is built from it)"""
    bl_idname = "nproto.rebuild_waiting"
    bl_label = "Rebuild"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import history
        n, errors = history.rebuild_waiting(context)
        _redraw_views(context)
        if errors:
            self.report({'ERROR'}, "Rebuild failed: " + "; ".join(errors))
            return {'FINISHED'} if n > len(errors) else {'CANCELLED'}
        self.report({'INFO'}, f"Rebuilt {n} object{'s' if n != 1 else ''}" if n else "Nothing was waiting")
        return {'FINISHED'}


def draw_pause(layout, context):
    """Pause Rebuild toggle and, while it holds anything back, the Rebuild button."""
    from . import history
    s = context.scene.nproto_settings
    row = layout.row(align=True)
    row.prop(s, "pause_rebuild", text="Paused" if s.pause_rebuild else "Pause Rebuild",
             icon='PAUSE', toggle=True)
    if s.pause_rebuild:
        n = len(history.waiting(context.scene))
        sub = row.row(align=True)
        sub.alert = n > 0
        sub.enabled = n > 0
        sub.operator("nproto.rebuild_waiting", text=f"Rebuild ({n})" if n else "Rebuild", icon='FILE_REFRESH')


class NprotoSettings(bpy.types.PropertyGroup):
    pause_rebuild: BoolProperty(
        name="Pause Rebuild", default=False, update=_on_pause,
        description="Hold rebuilds back: change continuity (labels), tension and other feature settings "
                    "without waiting for each solve, then press Rebuild (or switch the pause off)")
    construction_history: BoolProperty(
        name="Construction History", default=True,
        description="Record how surfaces were built so they follow their inputs")
    live_update: BoolProperty(
        name="Live Update", default=True,
        description="Rebuild surfaces while their input curves are edited")
    subd_delay: FloatProperty(
        name="SubD Wait", default=0.3, min=0.0, max=5.0, precision=2, step=10, unit='TIME_ABSOLUTE',
        description="Live SubD to BREP bodies are built again once their cage has been still this long (seconds), "
                    "not while it is being dragged: dragging stays smooth, the body follows when you stop. "
                    "0: right away, as other features")
    subd_background: BoolProperty(
        name="Solve in Background", default=True,
        description="A live SubD to BREP body is solved in the background while you keep editing: Blender does not "
                    "freeze; the body follows when the solve is done (the newest edit wins)")
    subd_live_g1: BoolProperty(
        name="Edit in G1", default=True,
        description="While a live G2 SubD to BREP body's cage is being edited, build it G1 (exactly G1, about ten "
                    "times quicker); it is built G2 when the cage leaves Edit Mode (or has been still a moment, when "
                    "it is not edited in Edit Mode), and before saving")
    scan_object: PointerProperty(
        name="Scan", type=bpy.types.Object, poll=lambda s, o: o.type == 'MESH' and "nproto_brep" not in o,
        update=lambda s, c: _redraw_views(c),
        description="The scan mesh that Scan Deviation measures against and Fit Cage to Scan fits to")
    show_tree: BoolProperty(name="Construction Tree", default=True,
                            description="Show what the active object is built from and what uses it")
    chord_tolerance: FloatProperty(
        name="Chord Tolerance", default=0.0005, min=0.00005, max=0.05, precision=4, update=_retess,
        description="Max chord deviation, relative to the object's size")
    edge_angle_tolerance: FloatProperty(
        name="Edge Angle", default=2.0, min=0.25, max=45.0, update=_retess,
        description="Angle tolerance along edges (degrees). Finer than the surface one so neighbouring "
                    "objects' meshes meet without visible slits along shared curved edges")
    max_edge_rel: FloatProperty(
        name="Max Edge", default=1.0 / 30.0, min=0.0, max=0.5, precision=3, update=_retess,
        description="Longest triangle edge, relative to the object size (0 = no limit). Prevents long "
                    "sliver triangles that shade as dark bands on ruled / revolved surfaces")
    angle_tolerance: FloatProperty(
        name="Angle Tolerance", default=5.0, min=2.0, max=45.0, update=_retess,
        description="Max angle between neighbouring facets (degrees). Lower is smoother highlights on curved "
                    "faces and more triangles there (flat faces stay a few triangles)")
    display_quality: EnumProperty(
        name="Display Quality", items=_DISPLAY_ITEMS,
        get=lambda self: _preset_of(self, DISPLAY_QUALITY), set=_set_display_quality,
        description="How finely surfaces are meshed for display -- sets the four tolerances below at once. "
                    "Fast rebuilds quickest after every edit; the analysis overlays (zebra, curvature) have "
                    "their own mesh and quality")


    zoom_detail: BoolProperty(
        name="Detail by Zoom", default=True, update=_rezoom,
        description="Bodies seen small get a coarser display mesh, one that fills the view a finer one, a moment "
                    "after the view stands still. Saving and rendering use the full mesh. Off: every body always has "
                    "the quality above")


class NprotoView(bpy.types.PropertyGroup):
    """Display toggles. They live on the window manager, which is not part of
    undo: flipping them neither adds an undo step nor closes the last
    operator's Adjust panel (e.g. turning CVs on while tuning a fillet)."""
    # analysis settings (here, not on the scene: changing them adds no undo step)
    zebra_direction: EnumProperty(update=_rd, name="Stripes", items=[("VERTICAL", "Vertical", ""), ("HORIZONTAL", "Horizontal", "")])
    zebra_stripes: FloatProperty(update=_rd, name="Density", default=12.0, min=1.0, soft_max=60.0)
    zebra_opacity: FloatProperty(update=_rd, name="Opacity", default=1.0, min=0.0, max=1.0, subtype='FACTOR',
                                 description="Opacity of the zebra / draft / curvature / matcap overlay over the "
                                             "surface's own shading (0 = only the shading)")
    zebra_angle: FloatProperty(update=_rd, name="Zebra Angle", default=1.0, min=0.25, max=15.0,
                               description="Angle tolerance of the zebra's own fine tessellation (degrees)")
    zebra_chord: FloatProperty(update=_rd, name="Zebra Chord", default=0.0005, min=0.00002, max=0.01, precision=5,
                               description="Chord tolerance of the zebra's tessellation, relative to the object size")
    draft_pull: EnumProperty(update=_rd, name="Pull", items=[("Z", "+Z", ""), ("-Z", "-Z", ""), ("X", "+X", ""), ("-X", "-X", ""),
                                                 ("Y", "+Y", ""), ("-Y", "-Y", ""), ("VIEW", "View", "Towards the viewer")])
    draft_angle: FloatProperty(update=_rd, name="Min Draft °", default=1.0, min=0.0, max=45.0,
                               description="Green: more draft than this; yellow: within +-this; red: undercut")
    curv_kind: EnumProperty(update=_rd, name="Curvature", items=[("GAUSS", "Gaussian", "k1 x k2"), ("MEAN", "Mean", "(k1 + k2) / 2"),
                                                     ("MAX", "Max", "k1"), ("MIN", "Min", "k2")], default="MEAN")
    curv_auto: BoolProperty(update=_rd, name="Auto Range", default=True)
    curv_min: FloatProperty(update=_rd, name="Min", default=-1.0)
    curv_max: FloatProperty(update=_rd, name="Max", default=1.0)
    curv_bands: FloatProperty(update=_rd, name="Contours", default=10.0, min=0.0, max=50.0, description="Contour lines (0 = off)")
    curv_angle: FloatProperty(update=_rd, name="Curvature Quality °", default=5.0, min=0.5, max=15.0,
                              description="Angle tolerance of the curvature map's own mesh (degrees)")
    curv_chord: FloatProperty(update=_rd, name="Curvature Chord", default=0.002, min=0.0001, max=0.02, precision=4,
                              description="Chord tolerance of the curvature map's mesh, relative to the object size")
    analysis_quality: EnumProperty(
        name="Analysis Quality", items=_ANALYSIS_ITEMS,
        get=lambda self: _preset_of(self, ANALYSIS_QUALITY), set=_set_analysis_quality,
        description="How finely the zebra, draft angle, matcap and curvature map overlays mesh the exact surfaces "
                    "(their own mesh, exact normals and curvatures at every vertex) -- sets their Quality and "
                    "Chord at once")
    matcap_style: EnumProperty(update=_rd, name="Matcap", items=[
        # fixed numbers: Blender stores the number, and 1 was the old Red style
        ("HIGHLIGHT", "Highlight", "Dark material with one bright highlight band (fixed to the view)", 0),
        ("LINES", "Gray Lines", "Grey material with thin reflection lines (fixed to the view)", 2),
        ("ENVIRONMENT", "Environment", "Paint with a clear-coat reflection of a light tunnel, a horizon or an HDRI. "
                                       "Fixed to the world: orbiting sweeps the reflections across the part", 3)])
    env_source: EnumProperty(update=_rd, name="Environment", items=_env_source_items,
                             description="What the surfaces reflect")
    env_rotation: FloatProperty(update=_rd, name="Rotation", default=0.0, subtype='ANGLE', soft_min=-3.14159265,
                                soft_max=3.14159265, description="Turn the environment about the world Z axis "
                                                                 "(sweeps the reflections across the part)")
    env_height: FloatProperty(update=_rd, name="Height", default=0.0, min=-0.9, max=0.9,
                              description="Where the horizon sits (-0.9 low .. 0.9 high)")
    env_lights: IntProperty(update=_rd, name="Lights", default=8, min=2, max=32,
                            description="Strip lights around the tunnel")
    env_paint: FloatVectorProperty(update=_rd, name="Paint", subtype='COLOR', size=3, min=0.0, max=1.0,
                                   default=(0.012, 0.012, 0.014), description="Paint colour under the clear coat")
    env_gloss: FloatProperty(update=_rd, name="Gloss", default=1.0, min=0.0, soft_max=3.0, max=10.0,
                             description="Strength of the clear-coat reflection (0 = matte paint)")
    env_roughness: FloatProperty(update=_rd, name="Roughness", default=0.0, min=0.0, max=1.0, subtype='FACTOR',
                                 description="Blurs the reflection: 0 mirror, 0.3 satin, 1 matte")
    env_metallic: FloatProperty(update=_rd, name="Metallic", default=0.0, min=0.0, max=1.0, subtype='FACTOR',
                                description="0 = paint under a clear coat; 1 = bare metal, reflecting in the paint "
                                            "colour (anodised aluminium, chrome with a light grey)")
    env_coat: BoolProperty(update=_rd, name="Clear Coat", default=False,
                           description="Glossy reflection of the environment over Draft Angle, Curvature Map "
                                       "and the Highlight / Gray Lines matcaps (fixed to the world)")
    matcap_pos: FloatProperty(update=_rd, name="Position", default=0.0, min=-1.0, max=1.0,
                              description="Where the highlight band sits (view-space, -1..1)")
    matcap_width: FloatProperty(update=_rd, name="Width", default=0.06, min=0.005, max=0.5)
    matcap_lines: FloatProperty(update=_rd, name="Lines", default=6.0, min=1.0, soft_max=40.0)
    matcap_line_px: FloatProperty(update=_rd, name="Line Px", default=0.6, min=0.0, max=6.0, description="Line thickness in pixels")
    comb_scale: FloatProperty(update=_rd, name="Scale", default=1.0, min=0.01, soft_max=10.0,
                              description="Comb length: at 1 the longest hair is a fifth of the curve's size")
    comb_samples: IntProperty(update=_rd, name="Samples", default=200, min=8, max=2000,
                              description="Points per curve")
    diag_selected_only: BoolProperty(update=_rd, name="Selected Only", default=True,
                                     description="Zebra / comb on the selected objects only (else on all visible)")
    sel_mode: EnumProperty(name="Select", default={"BODY"}, options={'ENUM_FLAG'},
                           update=lambda s, c: _subsel_mode(s, c),
                           items=[("BODY", "Body", "Select whole bodies (Blender's object selection)", 'MESH_CUBE', 1),
                                  ("FACE", "Face", "Pick faces of NURBS bodies: click, Shift+click adds or removes. "
                                                   "Shift+click Edge too to pick both. CVs / Hulls shows only the picked "
                                                   "faces' nets; Unjoin splits them off; X / Delete removes them",
                                   'FACESEL', 2),
                                  ("EDGE", "Edge", "Pick edges of NURBS bodies: click, Shift+click adds or removes. "
                                                   "Shift+click Face too to pick both (an edge near the mouse wins). "
                                                   "Edge Fillet, Continuity Check, Loft, Square, Planar, Patch... "
                                                   "take the picked edges", 'EDGESEL', 4)])
    curve_sel_mode: EnumProperty(
        name="Curve Select", default="CV", update=lambda s, c: _curve_sel_mode(s, c),
        items=[("CV", "CV", "Pick CVs (Blender's own). A click on a hull line away from the CVs picks that "
                            "span, on the curve the whole curve; double-click a CV: its whole curve", 'VERTEXSEL', 0),
               ("HULL", "Hull", "Pick hull spans: a click picks the span's two CVs (a Bezier curve: the piece "
                                "between two points), Shift+click adds or removes", 'EDGESEL', 1),
               ("CURVE", "Curve", "Pick whole curves: a click on a CV, hull line or the curve; box, lasso and "
                                  "circle take every curve they touch", 'OUTLINER_DATA_CURVE', 2)])
    show_edges: BoolProperty(name="Edges", default=True, update=lambda s, c: _redraw_views(c))
    show_cvs: BoolProperty(name="CVs / Hulls", default=False, update=lambda s, c: _redraw_views(c),
                           description="CV nets of the selected surfaces and CV hulls of the selected curves, "
                                       "outside Edit mode too")
    show_spans: BoolProperty(name="Spans", default=False, update=lambda s, c: _redraw_views(c),
                             description="Span lines (isoparms at the knots) on every visible NURBS surface, "
                                         "clipped to its trims: how the surface is split into its polynomial pieces")
    show_fine_grid: BoolProperty(name="Fine Grid", default=True, update=lambda s, c: _redraw_views(c),
                                 description="Finer floor grid lines (mm, cm, 10 cm; inches) in a perspective or turned "
                                             "orthographic view, where Blender's floor grid stops at 1 m (1 ft); "
                                             "Ctrl snaps to the lines you see. Blender's Floor overlay hides them too")
    show_cont_labels: BoolProperty(name="Feature Labels", default=True,
                                   description="The continuity each feature was BUILT with: Free / G0 / G1 / G2 labels on the "
                                               "edges of selected Square, Loft, Loft Rails, Blend Curve, Patch, Surface Align and Match Surface "
                                               "features. Click a label to change the setting (Ctrl+click steps back; the feature "
                                               "rebuilds); a red ring means the result misses it. To MEASURE any edge, use "
                                               "Analyze > Continuity Check", update=lambda s, c: _redraw_views(c))
    cont_show_checks: BoolProperty(name="Show Checks", default=True, update=lambda s, c: _redraw_views(c),
                                   description="Show the labels and combs of the edges picked with Continuity Check")
    cont_show_list: BoolProperty(name="Checked Edges", default=True,
                                 description="Show or hide the list of checked edges (its header counts the ones that fail)")
    cont_level: EnumProperty(name="Show", update=lambda s, c: _redraw_views(c), default='G2',
                             items=[('G0', "G0", "Position: the gap between the two sides (comb = gap, magnified)"),
                                    ('G1', "G1", "Tangency: the angle between the two sides' normals (comb = angle)"),
                                    ('G2', "G2", "Curvature: the difference of the two sides' curvature across the edge "
                                                 "(comb = difference, magnified; Curvature Combs: each side's own too)"),
                                    ('G3', "G3", "Curvature rate: the difference of how fast the two sides' curvature "
                                                 "changes across the edge (comb = difference, magnified)")])
    cont_scale: FloatProperty(name="Scale", default=1.0, min=0.02, soft_max=10.0, max=50.0,
                              update=lambda s, c: _redraw_views(c), description="Comb length: at 1 the longest hair is a fifth of the edge's length (+ / - in the tool)")
    cont_kcombs: BoolProperty(name="Curvature Combs", default=False, update=lambda s, c: _redraw_views(c),
                              description="G2: also draw each side's own curvature across the edge (white / magenta); "
                                          "where the edge is G2 the two lie on each other (K in the tool)")
    cont_samples: IntProperty(name="Samples", default=160, min=16, max=2000, update=lambda s, c: _redraw_views(c),
                              description="Points measured along each checked edge. A dense surface needs about 4 per CV "
                                          "for its true comb (the panel says how many). More: smoother, slower")
    cont_gap_tol: FloatProperty(name="Gap", default=1e-5, min=0.0, precision=6, unit='LENGTH',
                                update=lambda s, c: _redraw_views(c),
                                description="G0 holds while the two sides are no farther apart than this")
    cont_angle_tol: FloatProperty(name="Angle °", default=0.1, min=0.0, soft_max=5.0, precision=3,
                                  update=lambda s, c: _redraw_views(c),
                                  description="G1 holds while the normals of the two sides differ by no more than this "
                                              "(also used by the feature labels' red ring)")
    cont_curv_tol: FloatProperty(name="Curvature %", default=5.0, min=0.0, soft_max=50.0,
                                 update=lambda s, c: _redraw_views(c),
                                 description="G2 holds while the curvature across the edge differs by no more than this, "
                                             "in percent of the largest along the edge (also used by the feature labels)")
    cont_g3_tol: FloatProperty(name="Curvature Rate %", default=5.0, min=0.0, soft_max=50.0,
                               update=lambda s, c: _redraw_views(c),
                               description="G3 holds while the rate of change of the curvature across the edge differs "
                                           "by no more than this, in percent of the largest rate on the two faces "
                                           "(also used by the feature labels)")
    # Nudge CVs (cvnudge.py)
    cv_step: FloatProperty(name="Step", default=0.01, min=1e-7, soft_max=10.0, precision=5, unit='LENGTH',
                           description="How far one arrow key moves the CVs (Shift: a tenth, Ctrl: ten); "
                                       "Ctrl while dragging moves in whole Steps. [ and ] halve / double it")
    cv_sensitivity: FloatProperty(name="Sensitivity", default=1.0, min=1.0, soft_max=100.0, precision=1,
                                  description="Dragging moves the CVs 1 / this of the mouse's distance "
                                              "(Alias Mouse Sensitivity: 2 = half as far). Shift: ten times finer")
    cv_axis: EnumProperty(name="Direction", default="N", items=[
        ("N", "N", "Each CV along its own normal (across its hull lines)"),
        ("U", "U", "Each CV along its U hull line"),
        ("V", "V", "Each CV along its V hull line"),
        ("X", "X", "World X"), ("Y", "Y", "World Y"), ("Z", "Z", "World Z"),
        ("FREE", "View", "In the view plane"),
        ("REF", "Reference", "Along the picked hull line, edge or curve, or in the picked plane (R)")])
    cv_ref_mode: EnumProperty(name="Reference", default="PARA", items=[
        ("PARA", "Parallel", "Each CV moves parallel to the picked reference and keeps its distance from it"),
        ("PROJ", "Project", "Each CV goes onto the picked reference first, then moves along it")],
        description="How CVs move with a picked reference (R picks it in Nudge CVs, M switches this)")
    cv_guides: EnumProperty(name="Guides", default="G2", update=lambda s, c: _redraw_views(c), items=[
        ("OFF", "Off", "No continuity guides"),
        ("G0", "G0", "Where the edge CVs must sit to touch the neighbour"),
        ("G1", "G1", "... and the line the next row must lie on (the neighbour's hull run on straight)"),
        ("G2", "G2", "... and the plane the third row must lie in for the same curvature across the edge")],
        description="Continuity guides at the edges that meet another surface (C in Nudge CVs)")
    cv_lock: BoolProperty(name="Lock to Guides", default=False,
                          description="Guided CVs stay on their guide while they are nudged, and a row 2 CV "
                                      "that was on its G2 plane follows when its row 1 CV moves (L in Nudge CVs)")
    show_zebra: BoolProperty(name="Zebra", default=False, update=lambda s, c: _one_map(s, "show_zebra"),
                             description="Reflection stripes on NURBS surfaces")
    show_draft: BoolProperty(name="Draft Angle", default=False, update=lambda s, c: _one_map(s, "show_draft"),
                             description="Colour surfaces by draft angle against a pull direction")
    show_curvature: BoolProperty(name="Curvature Map", default=False, update=lambda s, c: _one_map(s, "show_curvature"),
                                 description="Colour surfaces by exact curvature")
    show_matcap: BoolProperty(name="Matcap", default=False, update=lambda s, c: _one_map(s, "show_matcap"),
                              description="Highlight, grey-lines or environment shading on NURBS surfaces (exact normals)")
    show_iso_combs: BoolProperty(name="Surface Combs", default=False, update=lambda s, c: _redraw_views(c),
                                 description="Curvature combs on iso-curves of the NURBS surfaces (Alias Curvature U / V)")
    iso_along_u: BoolProperty(name="Along U", default=True, update=lambda s, c: _redraw_views(c),
                              description="Combs on the iso-curves running along U")
    iso_along_v: BoolProperty(name="Along V", default=True, update=lambda s, c: _redraw_views(c),
                              description="Combs on the iso-curves running along V")
    iso_count_u: IntProperty(name="Number U", default=8, min=1, max=100, update=lambda s, c: _redraw_views(c),
                             description="How many iso-curves along U, evenly through the face")
    iso_count_v: IntProperty(name="Number V", default=6, min=1, max=100, update=lambda s, c: _redraw_views(c),
                             description="How many iso-curves along V, evenly through the face")
    iso_samples: IntProperty(name="Samples", default=100, min=8, max=2000, update=lambda s, c: _redraw_views(c),
                             description="Points per iso-curve")
    iso_scale: FloatProperty(name="Scale", default=1.0, min=0.0, soft_max=10.0, update=lambda s, c: _redraw_views(c),
                             description="1: the longest combs are about a fifth of the object's size")
    show_scan_dev: BoolProperty(name="Scan Deviation", default=False, update=lambda s, c: _one_map(s, "show_scan_dev"),
                                description="Colour NURBS surfaces and SubD models by their distance from a scan "
                                            "(red outside, blue inside, grey where there is no scan under them)")
    scan_dev_range: FloatProperty(update=_rd, name="Range", default=0.002, min=1e-6, soft_max=0.05, precision=4,
                                  subtype='DISTANCE', unit='LENGTH',
                                  description="Distance shown as full red (outside the scan) and full blue (inside)")
    scan_dev_center: FloatProperty(update=_rd, name="Centre", default=0.0, soft_min=-0.02, soft_max=0.02, precision=4,
                                   subtype='DISTANCE', unit='LENGTH',
                                   description="Distance shown green: 0 on the scan, or a housing's clearance")
    scan_dev_bands: FloatProperty(update=_rd, name="Contours", default=10.0, min=0.0, max=50.0,
                                  description="Contour lines across the range (0 = off)")
    show_comb: BoolProperty(name="Curvature Comb", default=False, description="Curvature comb on curves", update=lambda s, c: _redraw_views(c))


def view(context=None):
    return getattr((context or bpy.context).window_manager, "nproto_view", None)


def coat_applies(v):
    """The Clear Coat goes over Draft Angle, Curvature Map and the view-fixed matcaps."""
    return v.show_draft or v.show_curvature or (v.show_matcap and v.matcap_style != 'ENVIRONMENT')


def _draw_env(col, v, material):
    """The environment's controls; `material`: also the paint's (Environment
    matcap), not for the Clear Coat over another overlay."""
    col.prop(v, "env_source", text="")
    row = col.row(align=True)
    if v.env_source == 'HORIZON':
        row.prop(v, "env_height")
    else:
        row.prop(v, "env_rotation")
        if v.env_source == 'TUNNEL':
            row.prop(v, "env_lights")
    row = col.row(align=True)
    if material:
        row.prop(v, "env_paint", text="")
    row.prop(v, "env_gloss")
    row = col.row(align=True)
    row.prop(v, "env_roughness", slider=True)
    if material:
        row.prop(v, "env_metallic", slider=True)


def draw_analyze(col, context):
    """Zebra / Draft / Curvature / Comb / Matcap toggles and their settings
    (sidebar and the viewport header's Analyze popover)."""
    v = context.window_manager.nproto_view
    col.operator("nproto.measure", icon='DRIVER_DISTANCE')
    from . import annotate, measureinfo, measurepin
    annotate.draw_panel(col, context)
    measureinfo.draw_panel(col, context)
    measurepin.draw_panel(col, context)
    col.separator(factor=0.5)
    row = col.row(align=True)
    row.prop(v, "show_zebra", toggle=True, icon='MOD_WAVE')
    row.prop(v, "show_draft", toggle=True, icon='MOD_SIMPLEDEFORM')
    row = col.row(align=True)
    row.prop(v, "show_curvature", toggle=True, icon='COLOR')
    row.prop(v, "show_comb", toggle=True, icon='IPO_ELASTIC')
    row = col.row(align=True)
    row.prop(v, "show_iso_combs", toggle=True, icon='MOD_LATTICE')
    row.prop(v, "show_matcap", toggle=True, icon='MATSPHERE')
    col.prop(v, "show_scan_dev", toggle=True, icon='MOD_SHRINKWRAP')
    if v.show_scan_dev:
        from . import scanfit
        scanfit.draw_panel(col, context)
    if v.show_iso_combs:
        row = col.row(align=True)
        row.prop(v, "iso_along_u", toggle=True)
        row.prop(v, "iso_count_u", text="")
        row.prop(v, "iso_along_v", toggle=True)
        row.prop(v, "iso_count_v", text="")
        row = col.row(align=True)
        row.prop(v, "iso_scale")
        row.prop(v, "iso_samples")
    if v.show_matcap:
        col.row(align=True).prop(v, "matcap_style", expand=True)
        if v.matcap_style == 'ENVIRONMENT':
            _draw_env(col, v, material=True)
        else:
            col.row(align=True).prop(v, "zebra_direction", expand=True)
            row = col.row(align=True)
            if v.matcap_style == 'LINES':
                row.prop(v, "matcap_lines")
                row.prop(v, "matcap_line_px")
            else:
                row.prop(v, "matcap_pos")
                row.prop(v, "matcap_width")
    if v.show_draft:
        row = col.row(align=True)
        row.prop(v, "draft_pull", text="Pull")
        row.prop(v, "draft_angle")
        col.label(text="green: draft  ·  yellow: within ±  ·  red: undercut", icon='INFO')
    if v.show_curvature:
        col.row(align=True).prop(v, "curv_kind", expand=True)
        row = col.row(align=True)
        row.prop(v, "curv_auto")
        row.prop(v, "curv_bands")
        if v.curv_auto:
            from . import diagnostics as _dg
            rng = _dg.LAST_RANGE
            if rng:
                col.label(text=f"blue {rng[0]:.4g}  ->  red {rng[1]:.4g}  (1/length)", icon='COLOR')
        else:
            row = col.row(align=True)
            row.prop(v, "curv_min")
            row.prop(v, "curv_max")
        row = col.row(align=True)
        row.prop(v, "curv_angle", text="Quality °")
        row.prop(v, "curv_chord", text="Chord")
    if v.show_zebra:
        row = col.row(align=True)
        row.prop(v, "zebra_direction", expand=True)
        col.prop(v, "zebra_stripes")
        row = col.row(align=True)
        row.prop(v, "zebra_angle", text="Quality °")
        row.prop(v, "zebra_chord", text="Chord")
    if v.show_comb:
        row = col.row(align=True)
        row.prop(v, "comb_scale")
        row.prop(v, "comb_samples")
    if coat_applies(v):
        col.prop(v, "env_coat", toggle=True, icon='SHADING_RENDERED')
        if v.env_coat:
            _draw_env(col, v, material=False)
    if v.show_scan_dev and not (v.show_zebra or v.show_draft or v.show_curvature or v.show_matcap):
        col.prop(v, "zebra_opacity", slider=True)
    if v.show_zebra or v.show_draft or v.show_curvature or v.show_matcap:
        col.row(align=True).prop(v, "analysis_quality", expand=True)
        row = col.row(align=True)
        row.prop(v, "zebra_opacity", slider=True)
        sp = context.space_data
        if sp is not None and sp.type == 'VIEW_3D':
            row.prop(sp.shading, "show_xray", text="See-Through", toggle=True, icon='XRAY')
    if (v.show_zebra or v.show_comb or v.show_iso_combs or v.show_draft or v.show_curvature or v.show_matcap
            or v.show_scan_dev):
        col.prop(v, "diag_selected_only")


class VIEW3D_PT_nproto_analyze(bpy.types.Panel):
    """Analyze overlays, reachable from the viewport header at any time -- also
    while a tool is picking or its Adjust Last Operation panel is open"""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'HEADER'
    bl_label = "NURBS Analyze"
    bl_ui_units_x = 12

    def draw(self, context):
        from . import contcheck, sections
        self.layout.label(text="NURBS Analyze")
        col = self.layout.column(align=True)
        contcheck.draw_panel(col, context)
        col.separator()
        sections.draw_panel(col, context)
        col.separator()
        draw_analyze(col, context)


def _subsel_mode(view, context):
    from . import subsel
    subsel.mode_changed(view, context)


def _curve_sel_mode(view, context):
    from . import curvesel
    curvesel.mode_changed(view, context)


def header_analyze(self, context):
    v = getattr(context.window_manager, "nproto_view", None)
    if v is None:
        return
    from . import curvesel, subsel
    subsel.draw_mode_buttons(self.layout, context)
    curvesel.draw_mode_buttons(self.layout, context)
    if load_kernel() is not None:
        draw_display_toggles(self.layout, v, icons_only=True)
        if clip_check(*_view_of(context)) is not None:      # a tiny Clip Start: one click fixes it
            warn = self.layout.row(align=True)
            warn.alert = True
            warn.operator("nproto.fix_clip_start", text="", icon='ERROR')
    on = [n for n, k in (("Zebra", "show_zebra"), ("Draft", "show_draft"), ("Curvature", "show_curvature"),
                         ("Matcap", "show_matcap"), ("Comb", "show_comb"), ("Surface Combs", "show_iso_combs"),
                         ("Scan", "show_scan_dev"))
          if getattr(v, k)]
    if v.env_coat and coat_applies(v):
        on.append("Coat")
    self.layout.popover("VIEW3D_PT_nproto_analyze", text=" · ".join(on) if on else "", icon='MOD_WAVE')
    from . import measurepin
    measurepin.header(self.layout, context)             # the ruler: pinned measurements on / off
    from . import sketchui
    sketchui.header(self.layout, context)               # a constrained sketch: its freedoms still open


class _SidePanel:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "NURBS Proto"


def _cage(context):
    from . import cvs as _cvs
    act = context.active_object
    if act is None:
        return None
    return act if _cvs.is_cage(act) else _cvs.cage_for(act)


class VIEW3D_PT_nproto_active(_SidePanel, bpy.types.Panel):
    """The active object: CV editing, its feature settings and history.
    Shown only when there is something to show (the tool panels follow)"""
    bl_label = "Active Object"
    bl_order = 0

    @classmethod
    def poll(cls, context):
        if load_kernel() is None or _cage(context) is not None:
            return True
        obj = context.view_layer.objects.active
        if obj is None:
            return False
        from . import feature_ui as _fui
        return (store.is_nurbs(obj) or (obj.type == 'CURVE' and len(obj.data.splines) > 0)
                or _fui.shows_feature(obj, context))

    def draw(self, context):
        lay = self.layout
        if load_kernel() is None:
            from . import kernel
            lay.label(text="Kernel not loaded", icon='ERROR')
            lay.label(text=kernel.error or "")
            return
        from . import cvs as _cvs
        cage = _cage(context)
        if cage is not None:
            # A plain line like the object's own; Tab goes back to Object Mode
            box = lay.box()
            box.label(text=f"{cage[_cvs.CAGE_OF]}: editing CVs", icon='EDITMODE_HLT')
            from . import facecvs as _fcv
            if _fcv.is_face_cage(cage):
                _fcv.draw_panel(box, context, cage)
            if cage.mode == 'EDIT':
                from . import cvnudge
                cvnudge.draw_panel(box, context)

        from . import feature_ui as _fui
        _fui.draw_feature(lay, context)

        obj = context.view_layer.objects.active
        from . import symmetry as _sym
        _sym.draw_panel(lay, context, obj)
        if obj is not None and obj.type == 'CURVE':
            from .curvetools import draw_curve_info
            draw_curve_info(lay, context, obj)
            if obj.mode == 'EDIT':
                from . import cvnudge
                cvnudge.draw_panel(lay.box(), context, curve=True)
        if store.is_nurbs(obj):
            box = lay.box()
            brep = store.get_brep(obj)
            box.label(text=f"{obj.name}: {brep.face_count()} face(s), {brep.edge_count()} edge(s)")
            h = features.history(obj)
            if h:
                from .feature_ui import PRETTY
                op = PRETTY.get(h["op"], h["op"].replace("prim_", "").replace("_", " ").title())
                box.label(text=f"History: {op}" + (" from " + ", ".join(o.name for o, _ in h["inputs"]) if h["inputs"] else ""))
            elif features.PROP_HIST in obj:
                box.label(text="History: broken (input deleted)", icon='ERROR')
            from . import subsel
            picked = subsel.summary(obj)
            if picked:
                box.label(text=picked, icon='FACESEL' if subsel.get(obj)[0] == "FACE" else 'EDGESEL')


class VIEW3D_PT_nproto_analyze_side(_SidePanel, bpy.types.Panel):
    """Continuity check and the analysis overlays (also in the viewport header)"""
    bl_label = "Analyze"
    bl_order = 6
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return load_kernel() is not None

    def draw(self, context):
        from . import contcheck, sections
        col = self.layout.column(align=True)
        contcheck.draw_panel(col, context)
        col.separator()
        sections.draw_panel(col, context)
        col.separator()
        draw_analyze(col, context)


DISPLAY_TOGGLES = (("show_edges", "Edges", 'MOD_WIREFRAME'), ("show_cvs", "CVs / Hulls", 'OUTLINER_DATA_LATTICE'),
                   ("show_spans", "Spans", 'MESH_GRID'),
                   ("show_cont_labels", "Feature Labels", 'FONT_DATA'), ("show_fine_grid", "Fine Grid", 'GRID'))


# --------------------------------------------------------------------------
# Clip Start: a 3D view's depth buffer spreads its precision between Clip
# Start and Clip End; with a tiny Clip Start (1 um) it can only tell depths
# about 8 mm apart at 0.37 m -- surfaces, edges and highlights then flicker
# against each other
# --------------------------------------------------------------------------

DEPTH_STEP = 6e-8           # the depth buffer's resolution near the far end (24-bit / float32)
CLIP_WARN = 5e-4            # warn when depth steps exceed this share of the view distance


def _nice_down(x):
    """x rounded down to 1, 2 or 5 times a power of ten."""
    import math
    e = math.floor(math.log10(x))
    m = x / 10 ** e
    return (5 if m >= 5 else 2 if m >= 2 else 1) * 10 ** e


def clip_check(space, rv3d):
    """None, or {"step": depth step at the view distance (m), "suggest":
    Clip Start of about a thousandth of the view distance} when this
    perspective view's Clip Start is too small to tell surfaces apart."""
    if space is None or rv3d is None or getattr(rv3d, "view_perspective", "PERSP") != 'PERSP':
        return None
    n = float(space.clip_start)
    z = float(rv3d.view_distance)
    if n <= 0.0 or z <= 0.0:
        return None
    step = DEPTH_STEP * z * z / n
    if step <= CLIP_WARN * z:
        return None
    return {"step": step, "suggest": _nice_down(z / 1000.0), "clip": n}


def _fmt_len(context, x):
    us = context.scene.unit_settings
    try:
        return bpy.utils.units.to_string(us.system, 'LENGTH', x * (us.scale_length or 1.0), precision=2)
    except Exception:
        return f"{x:.3g} m"


def _view_of(context):
    """(space, rv3d) of the 3D view in context (its sidebar or header too)."""
    sp = getattr(context, "space_data", None)
    if sp is None or sp.type != 'VIEW_3D':
        return None, None
    return sp, sp.region_3d


class NPROTO_OT_fix_clip_start(bpy.types.Operator):
    """This view's Clip Start is so small that its depth buffer can't tell nearby
    surfaces apart (surfaces, edges and highlights flicker): set it to about a
    thousandth of the view distance (Sidebar > View > Clip Start)"""
    bl_idname = "nproto.fix_clip_start"
    bl_label = "Fix Clip Start"
    bl_options = {'REGISTER'}

    value: FloatProperty(name="Clip Start", default=0.0, min=0.0, unit='LENGTH',
                         description="0: about a thousandth of the view distance")

    @classmethod
    def poll(cls, context):
        return _view_of(context)[0] is not None

    def execute(self, context):
        sp, rv3d = _view_of(context)
        chk = clip_check(sp, rv3d)
        v = self.value or (chk["suggest"] if chk else _nice_down(rv3d.view_distance / 1000.0))
        old = sp.clip_start
        sp.clip_start = v
        self.report({'INFO'}, f"Clip Start {_fmt_len(context, old)} -> {_fmt_len(context, v)}")
        return {'FINISHED'}


def draw_clip_warning(layout, context):
    """A warning with the fix, when the view's Clip Start is too small."""
    chk = clip_check(*_view_of(context))
    if chk is None:
        return False
    box = layout.box()
    box.alert = True
    col = box.column(align=True)
    col.label(text=f"Clip Start {_fmt_len(context, chk['clip'])} is too small", icon='ERROR')
    col.label(text=f"Depth steps of {_fmt_len(context, chk['step'])} here: surfaces,")
    col.label(text="edges and highlights flicker against each other.")
    op = box.operator("nproto.fix_clip_start", text=f"Set Clip Start to {_fmt_len(context, chk['suggest'])}",
                      icon='VIEW_CAMERA')
    op.value = chk["suggest"]
    return True


def draw_display_toggles(layout, v, icons_only=False):
    """Edges / CVs / Hulls / Spans / Feature Labels / Fine Grid: two by two in the
    Display panel (their names fit the sidebar), and as a row of icons in the
    3D view header (always at hand)."""
    if icons_only:
        row = layout.row(align=True)
        for prop, text, icon in DISPLAY_TOGGLES:
            row.prop(v, prop, text="", icon=icon, toggle=True)
        return row
    col = layout.column(align=True)
    for i in range(0, len(DISPLAY_TOGGLES), 2):
        row = col.row(align=True)
        for prop, text, icon in DISPLAY_TOGGLES[i:i + 2]:
            row.prop(v, prop, text=text, icon=icon, toggle=True)
    return col


class VIEW3D_PT_nproto_display(_SidePanel, bpy.types.Panel):
    """What the viewport shows of NURBS objects (also as icons in the 3D view header)"""
    bl_label = "Display"
    bl_order = 8

    @classmethod
    def poll(cls, context):
        return load_kernel() is not None

    def draw(self, context):
        col = draw_display_toggles(self.layout, context.window_manager.nproto_view)
        col.scale_y = 1.3
        # how finely surfaces are meshed for display (not their exact shape), right under the toggles
        s = context.scene.nproto_settings
        col = self.layout.column(align=True)
        col.row(align=True).prop(s, "display_quality", expand=True)
        col.prop(s, "chord_tolerance")
        col.prop(s, "angle_tolerance")
        col.prop(s, "edge_angle_tolerance")
        col.prop(s, "max_edge_rel")
        from . import meshdetail
        meshdetail.draw_panel(self.layout, context)
        draw_clip_warning(self.layout, context)


class VIEW3D_PT_nproto_history(_SidePanel, bpy.types.Panel):
    """Construction history: on / off, live update, pause, clean up"""
    bl_label = "History"
    bl_order = 9
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return load_kernel() is not None

    def draw(self, context):
        lay = self.layout
        s = context.scene.nproto_settings
        col = lay.column(align=True)
        col.prop(s, "construction_history")
        sub = col.row()
        sub.enabled = s.construction_history
        sub.prop(s, "live_update")
        sub = col.row()
        sub.enabled = s.construction_history and s.live_update
        sub.prop(s, "subd_delay")
        sub = col.row()
        sub.enabled = s.construction_history and s.live_update
        sub.prop(s, "subd_live_g1")
        sub = col.row()
        sub.enabled = s.construction_history and s.live_update
        sub.prop(s, "subd_background")
        draw_pause(col, context)
        row = col.row(align=True)
        row.operator("nproto.delete_history", text="Delete History").scope = 'SELECTED'
        row.operator("nproto.delete_history", text="All").scope = 'ALL'
        col.operator("nproto.collect_inputs", icon='OUTLINER_COLLECTION')
        col.operator("nproto.rebuild", icon='FILE_REFRESH')


classes = (NPROTO_OT_rebuild_waiting, NPROTO_OT_fix_clip_start, NprotoSettings, NprotoView, VIEW3D_PT_nproto_active, VIEW3D_PT_nproto_analyze,
           VIEW3D_PT_nproto_analyze_side, VIEW3D_PT_nproto_display,
           VIEW3D_PT_nproto_history)


def _hook_tool_settings():
    """Body | Face | Edge right after Blender's tool settings in the tool header
    (its selection-mode icons), before the spacer and Options: an append lands
    after Options at the far right, a prepend before Blender's own. The
    header draws tool settings, spacer, mode settings, so its tool-settings
    step is wrapped (undone in unregister)."""
    from . import curvesel, subsel
    cls = bpy.types.VIEW3D_HT_tool_header
    if getattr(cls.draw_tool_settings, "_nproto_wrapped", False):
        return
    orig = cls.draw_tool_settings

    def draw_tool_settings(self, context):
        draw_tool_settings._nproto_orig(self, context)
        subsel.draw_tool_header(self, context)
        curvesel.draw_tool_header(self, context)
    draw_tool_settings._nproto_wrapped = True
    draw_tool_settings._nproto_orig = orig
    cls.draw_tool_settings = draw_tool_settings


def _unhook_tool_settings():
    cls = bpy.types.VIEW3D_HT_tool_header
    f = cls.draw_tool_settings
    if getattr(f, "_nproto_wrapped", False):
        cls.draw_tool_settings = f._nproto_orig


def register():
    bpy.types.Scene.nproto_settings = PointerProperty(type=NprotoSettings)
    bpy.types.WindowManager.nproto_view = PointerProperty(type=NprotoView)
    bpy.types.VIEW3D_HT_header.append(header_analyze)
    _hook_tool_settings()


def unregister():
    _unhook_tool_settings()
    bpy.types.VIEW3D_HT_header.remove(header_analyze)
    del bpy.types.Scene.nproto_settings
    del bpy.types.WindowManager.nproto_view
