"""Constrained Sketch in the 3D view (docs/SKETCH_SOLVER.md; the solver is
sketchsolve.py, the sketch on a curve object sketch.py).

Constrain turns the selected planar curves into one sketch -- or starts an
empty one on the active work plane -- and Constrain again switches it off:
the curves stay, the relations go. Free sketching stays the default.

While a sketch is the active, selected object:
  * the drawing tools draw on its plane, and Draw Line draws into it, keeping
    the relations its snaps made (Relations from Snaps on the sketch);
  * it shows its origin and X / Y axes, a glyph next to each relation, and its
    state by colour: free curves blue, fully defined ones dark, what
    conflicts red with the relation to remove marked;
  * the header shows the freedoms still open;
  * the Phase 1 dimensions (annotate.py: Linear, Radius, Angle, Length)
    placed on it drive it. One that would over-define it stays a reference.

The Sketch tool (nproto.sketch_edit) drags points and curves, adds relations
between picked things, removes a relation by a click on its glyph, and takes
a typed value on a click on a driving dimension (Ctrl-click: reference).

Module state: the overlay's reading of each sketch (_state), the glyphs on
screen (GLYPHS) and the running tool's hover / picks (_tool); fileload.py
empties them when a file is opened."""

import json
import math

import bpy
import numpy as np

from . import sketch as sko
from .sketchsolve import DIMENSIONS, MODES, ROUND, SketchError

COL_FREE = (0.30, 0.62, 1.0, 1.0)
COL_FIXED = (0.03, 0.03, 0.03, 1.0)
COL_BAD = (1.0, 0.25, 0.2, 1.0)
COL_WARN = (1.0, 0.6, 0.15, 1.0)
COL_REF = (0.25, 0.85, 0.75, 1.0)      # a reference: another object's geometry held in the sketch
COL_HOT = (1.0, 0.9, 0.3, 1.0)
COL_PICK = (1.0, 0.5, 0.1, 1.0)
COL_DRIVE = (0.96, 0.96, 0.96, 1.0)
COL_EXPR = (0.80, 0.62, 1.0, 1.0)      # a dimension that follows an expression (Solid Edge's purple)
COL_X = (1.0, 0.2, 0.32, 0.85)
COL_Y = (0.55, 0.86, 0.0, 0.85)
GLYPH_BG = (0.10, 0.10, 0.10, 0.88)
GLYPH_FG = (0.92, 0.92, 0.92, 1.0)
POINT_PX, CURVE_PX = 10.0, 7.0
FIND_TOL = 1e-4             # of the sketch's size: a dimension's anchor on a sketch point / curve

LABELS = {"coincident": "\u25cf", "on": "on", "horizontal": "H", "vertical": "V", "parallel": "//",
          "perpendicular": "\u22a5", "tangent": "T", "curvature": "G2", "midpoint": "M", "equal": "=", "fix": "Fix",
          "symmetric": "Sym"}
NAMES = {"coincident": "Coincident", "on": "On Curve", "horizontal": "Horizontal", "vertical": "Vertical",
         "parallel": "Parallel", "perpendicular": "Perpendicular", "tangent": "Tangent", "curvature": "Curvature (G2)",
         "midpoint": "Midpoint",
         "equal": "Equal", "fix": "Fix", "symmetric": "Symmetric", "distance": "Distance", "length": "Length",
         "angle": "Angle", "radius": "Radius"}
KEYS = {"H": "horizontal", "V": "vertical", "C": "coincident", "P": "parallel", "N": "perpendicular",
        "T": "tangent", "K": "curvature", "E": "equal", "M": "midpoint", "F": "fix", "S": "symmetric"}
MODE_NAMES = {"free": "Free", "rigid": "Rigid", "scalable": "Scalable"}

_state = {}                 # object name -> {"raw", "sk", "rep", "lines"}: the overlay's reading of a sketch
GLYPHS = {}                 # region pointer -> [(relation id, x0, y0, x1, y1)]
EXPR_BAD = {}               # (object name, relation id) -> why a dimension's expression has no value now
_expr_seen = {}             # the same -> (expression, variables, pin names) it failed with: not tried again as is
_tool = {"obj": None, "hover": None, "picks": [], "typing": None, "at": {}}       # at: pick -> where it was clicked (u, v)


# --------------------------------------------------------------------------
# Which sketch, and its state
# --------------------------------------------------------------------------

def current(context):
    """The sketch being worked on: the active object, selected, in Object
    Mode, with Constrain on. None otherwise."""
    if getattr(context, "mode", 'OBJECT') != 'OBJECT':
        return None
    try:
        obj = context.view_layer.objects.active
    except AttributeError:
        return None
    if obj is None or not sko.is_sketch(obj):
        return None
    try:
        return obj if obj.select_get() else None
    except RuntimeError:
        return None


def frame(obj):
    """(O, x, y, n) of the sketch's plane in the world, unit axes."""
    M = sko.matrix(obj)
    ax = M[:3, :3] / np.maximum(np.linalg.norm(M[:3, :3], axis=0), 1e-300)
    return M[:3, 3].copy(), ax[:, 0].copy(), ax[:, 1].copy(), ax[:, 2].copy()


def active_frame(context):
    """The current sketch's plane as a work plane frame, or None."""
    obj = current(context)
    return None if obj is None else frame(obj)


def editing(context):
    """The constrained sketch open in Edit Mode (its points move under its
    relations while Solve While Editing is on), or None."""
    if getattr(context, "mode", 'OBJECT') != 'EDIT_CURVE':
        return None
    obj = getattr(context, "edit_object", None)
    return obj if obj is not None and sko.is_sketch(obj) else None


_busy = [False]


@bpy.app.handlers.persistent
def _on_depsgraph(scene, depsgraph):
    """Edit Mode: a sketch whose points were just moved follows them."""
    if _busy[0]:
        return
    names = set()
    for u in depsgraph.updates:
        idb = u.id
        if isinstance(idb, bpy.types.Curve):
            names.add(idb.original.name)
        elif isinstance(idb, bpy.types.Object) and idb.type == 'CURVE' and u.is_updated_geometry:
            names.add(idb.original.data.name)
    moved = {u.id.original.name for u in depsgraph.updates
             if isinstance(u.id, bpy.types.Object) and (u.is_updated_transform or u.is_updated_geometry)}
    if not names and not moved:
        return
    _busy[0] = True
    try:
        for obj in scene.objects:
            if obj.type != 'CURVE' or not sko.is_sketch(obj):
                continue
            try:
                if obj.mode == 'EDIT':
                    if obj.data.name in names and getattr(obj.data, "nproto_sketch_live", True):
                        sko.follow(obj)
                elif moved and referenced(obj) & moved:
                    sko.follow_refs(obj)                # an object it refers to changed: it follows
            except Exception as exc:
                print(f"NURBS sketch ({obj.name}): {exc}")
    finally:
        _busy[0] = False


def referenced(obj):
    """The names of the objects the sketch obj has references on."""
    sk = reading(obj)["sk"]
    return {r["ref"].get("obj") for r in sk.refs if r["ref"].get("obj")} if sk is not None and sk.refs else set()


def reading(obj):
    """{"sk", "rep" (the solver's report, None when it can't be read),
    "lines": curve id -> (k, 2) points, "step": do the splines still fit}."""
    raw = obj.data.get(sko.PROP)
    shape = tuple((len(s.points), s.order_u, bool(s.use_cyclic_u)) for s in obj.data.splines)
    e = _state.get(obj.name)
    if e is None or e["raw"] != raw or e["shape"] != shape:
        e = {"raw": raw, "shape": shape, "sk": None, "rep": None, "lines": {}, "step": True, "error": ""}
        try:
            sk = sko.load(obj)
            e["sk"] = sk
            e["lines"] = {cid: sko.polyline(sk, cid) for cid in sk.curves}
            e["step"] = sko.in_step(obj, sk) or not sk.curves
            e["rep"] = sk.check()
        except Exception as exc:
            e["error"] = str(exc)
        _state[obj.name] = e
    return e


def status(obj):
    """(text, icon, alert) for the header and the panel."""
    e = reading(obj)
    rep = e["rep"]
    if not e["step"]:
        return "Edited", 'ERROR', True
    if rep is None:
        return "Sketch", 'ERROR', True
    if rep["conflicting"] or rep["unsolved"]:
        return "Conflict", 'ERROR', True
    extra = f" · {len(rep['redundant'])} redundant" if rep["redundant"] else ""
    if rep["dof"] == 0:
        return "Fully defined" + extra, 'CHECKMARK', False
    return f"{rep['dof']} DOF" + extra, 'CON_KINEMATIC', False


def _redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


# --------------------------------------------------------------------------
# Constrain on / off
# --------------------------------------------------------------------------

def _plain_curves(objs):
    return [o for o in objs if o.type == 'CURVE' and not sko.is_sketch(o)]


def constrain_on(context, objs, active):
    """Turn curve objects into one sketch on `active`. Returns (object,
    report, kept relations). Raises SketchError with the reason it can't."""
    from . import features, workplanes
    for o in objs:
        if features.history_inputs(o):
            raise SketchError(f"{o.name} is built from other objects (its history): constrain the curves it is built from")
        if o is not active and features.users_of(o):
            raise SketchError(f"{o.name} is used by {features.users_of(o)[0].name}: constrain it on its own")
        if o is not active and o.data.users > 1:
            raise SketchError(f"{o.name} shares its curve with another object")
    if active.data.users > 1:
        raise SketchError(f"{active.name} shares its curve with another object: make it single-user first")
    rep, kept = sko.constrain(objs, active, workplanes.active_frame(context.scene))
    features.clear_history(active)                       # a circle's radius is the sketch's now
    for o in objs:
        if o is not active:
            bpy.data.objects.remove(o, do_unlink=True)
    return active, rep, kept


def new_sketch(context):
    """An empty sketch on the active work plane (the world's XY plane with the World active)."""
    from . import workplanes
    from .sketchsolve import Sketch
    wf = workplanes.active_frame(context.scene)
    F = np.eye(4)
    if wf is not None:
        F[:3, 0], F[:3, 1], F[:3, 2], F[:3, 3] = wf[1], wf[2], wf[3], wf[0]
    obj = sko.new_object(context, "Sketch", Sketch(), F)
    obj.data["nproto_sketch_n"] = [0.0, 0.0, 1.0]
    for o in context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    return obj


class NPROTO_OT_sketch_constrain(bpy.types.Operator):
    """Constrain: turn the selected planar curves (lines, polylines, arcs, circles) into one sketch whose \
relations and dimensions hold -- or, with no curve selected, start an empty sketch on the active work plane. \
With a sketch and more curves selected: bring them into it. On a sketch alone: switch it off again (the \
curves stay, the relations go)"""
    bl_idname = "nproto.sketch_constrain"
    bl_label = "Constrain"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        act = context.view_layer.objects.active
        sel = list(context.selected_objects)
        if act is not None and act.select_get() and sko.is_sketch(act) and len(_plain_curves(sel)) == 0:
            e = reading(act)
            detach(context.scene, act)
            if not e["step"]:                           # edited by hand: read the curves again
                sko.release(act)
                try:
                    _, rep, kept = constrain_on(context, [act], act)
                except SketchError as exc:
                    self.report({'WARNING'}, f"Constrain off ({exc})")
                    return {'FINISHED'}
                self.report({'INFO'}, f"Sketch read again: {kept} relation(s) kept, {status(act)[0]}")
                return {'FINISHED'}
            n = len(e["sk"].relations) if e["sk"] is not None else 0
            sko.release(act)
            _state.pop(act.name, None)
            self.report({'INFO'}, f"Constrain off: the curves stay, {n} relation(s) dropped")
            return {'FINISHED'}
        curves = _plain_curves(sel)
        sketches = [o for o in sel if sko.is_sketch(o)]
        if curves and sketches:                         # more curves into the sketch
            if len(sketches) > 1:
                self.report({'WARNING'}, "Several sketches are selected: select one, and the curves to bring into it")
                return {'CANCELLED'}
            host = sketches[0]
            try:
                from . import features
                for o in curves:
                    if features.history_inputs(o) or features.users_of(o) or o.data.users > 1:
                        raise SketchError(f"{o.name} is used elsewhere (history, or a shared curve): it stays as it is")
                if sko.sync(host) == "edited":
                    raise SketchError(f"{host.name} was edited by hand: Constrain it on its own first, to read it again")
                rep, new, kept = sko.absorb(host, curves)
            except SketchError as exc:
                self.report({'WARNING'}, str(exc))
                return {'CANCELLED'}
            for o in curves:
                bpy.data.objects.remove(o, do_unlink=True)
            for o in context.selected_objects:
                o.select_set(False)
            host.select_set(True)
            context.view_layer.objects.active = host
            self.report({'INFO'}, f"{host.name}: {len(new)} curve(s) brought in, {len(kept)} relation(s) kept, {status(host)[0]}")
            return {'FINISHED'}
        if not curves:
            obj = new_sketch(context)
            self.report({'INFO'}, f"{obj.name}: an empty sketch on the active work plane; draw into it")
            return {'FINISHED'}
        active = act if act in curves else curves[0]
        try:
            obj, rep, kept = constrain_on(context, curves, active)
        except SketchError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        self.report({'INFO'}, f"{obj.name}: constrained, {kept} relation(s) kept, {status(obj)[0]}")
        return {'FINISHED'}


# --------------------------------------------------------------------------
# Relations between picked things
# --------------------------------------------------------------------------

def _split(sk, picks):
    pts = [i for t, i in picks if t == "point"]
    cvs = [i for t, i in picks if t == "curve"]
    lines = [c for c in cvs if c in ("X", "Y") or sk.curves[c]["t"] == "line"]
    free = [c for c in cvs if c not in lines and sk.curves[c]["t"] == "spline"]
    rounds = [c for c in cvs if c not in lines and c not in free]
    return pts, lines, rounds, free


def relations_for(sk, kind, picks):
    """[(kind, on)] the relation `kind` means on the picked things ([("point",
    id | "O") | ("curve", id | "X" | "Y")]); empty when it does not apply."""
    pts, lines, rounds, free = _split(sk, picks)
    real = [p for p in pts if p != "O"]
    if free:
        # a free-form curve: G1 / G2 at the end it shares with the other pick, or a point on it
        if kind in ("tangent", "curvature") and not pts and len(free) + len(lines) + len(rounds) == 2:
            return [(kind, [free[0], (free[1:] + lines + rounds)[0]])]
        if kind == "coincident" and len(real) == 1 and len(picks) == 2 and real[0] not in sk.curves[free[0]]["p"]:
            return [("on", [real[0], free[0]])]
        return []
    own = [c for c in lines if c not in ("X", "Y")]
    n = (len(pts), len(lines), len(rounds))
    if kind in ("horizontal", "vertical"):
        if own and not pts and not rounds and len(own) == len(lines):
            return [(kind, [c]) for c in own]
        if n == (2, 0, 0) and real:
            return [(kind, sorted(pts, key=lambda p: p == "O"))]
    elif kind == "coincident":
        if n == (2, 0, 0) and real:
            return [("coincident", sorted(pts, key=lambda p: p == "O"))]
        if len(real) == 1 and len(pts) == 1 and len(lines) + len(rounds) == 1:
            return [("on", [real[0], (lines + rounds)[0]])]
        if n == (0, 0, 2):
            return [("coincident", [sk.curves[rounds[1]]["c"], sk.curves[rounds[0]]["c"]])]
    elif kind in ("parallel", "perpendicular"):
        if n == (0, 2, 0) and own:
            return [(kind, sorted(lines, key=lambda c: c in ("X", "Y")))]
    elif kind == "tangent":
        if n == (0, 1, 1) and own:
            return [("tangent", [own[0], rounds[0]])]
        if n == (0, 0, 2):
            return [("tangent", list(rounds))]
    elif kind == "equal":
        if n == (0, 2, 0) and len(own) == 2:
            return [("equal", list(own))]
        if n == (0, 0, 2):
            return [("equal", list(rounds))]
    elif kind == "midpoint":
        if n == (1, 1, 0) and real and own:
            return [("midpoint", [real[0], own[0]])]
    elif kind == "fix":
        if real and len(real) == len(pts) and not lines and not rounds:
            return [("fix", [p]) for p in real]
    elif kind == "symmetric":
        if n == (2, 1, 0) and len(real) == 2:
            return [("symmetric", [real[0], real[1], lines[0]])]
    return []


def applicable(sk, picks):
    """The relation kinds that apply to the picks, in KEYS' order."""
    return [k for k in KEYS.values() if relations_for(sk, k, picks)]


def relate(obj, kind, picks, at=None):
    """Add the relation `kind` on the picks and solve. Returns (report, new
    relation ids); raises SketchError when it does not apply. at: {pick:
    (u, v)} where a pick was clicked (a line or circle that is to touch a
    free-form curve in its middle does so near there)."""
    sk = sko.load(obj)
    todo = relations_for(sk, kind, picks)
    if not todo:
        raise SketchError(f"{NAMES.get(kind, kind)} does not apply to what is picked")
    for k, on in todo:
        if k == "curvature":                            # G2 holds G1: a Tangent between the two would only repeat it
            for r in [r for r in sk.relations if r["t"] == "tangent" and ("end" in r or r.get("mid"))
                      and set(map(str, r["on"])) == set(map(str, on))]:
                sk.remove(r["id"])
    near = lambda k, on: {"near": at[("curve", on[0])]} if at and k in ("tangent", "curvature") and ("curve", on[0]) in at \
        and not isinstance(on[0], list) and on[0] in sk.curves and sk.curves[on[0]]["t"] == "spline" else {}
    made = [sk.add(k, *on, **near(k, on)) for k, on in todo]
    return sko._finish(obj, sk, sk.solve()), made


def set_mode(obj, cid, mode):
    """A free-form curve of the sketch free, rigid or scalable; solves. Returns the report."""
    sk = sko.load(obj)
    sk.set_mode(cid, mode)
    return sko._finish(obj, sk, sk.solve())


def remove_relation(obj, rid):
    """Remove a relation (a driving dimension: its pin becomes a reference) and solve."""
    sk = sko.fresh(obj)
    sk.remove(rid)
    return sko._finish(obj, sk, sk.solve())


# --------------------------------------------------------------------------
# Driving dimensions: the Phase 1 pins
# --------------------------------------------------------------------------

def _pins(scene):
    return list(getattr(scene, "nproto_pins", []))


def _pin_data(p):
    from . import measurepin
    return measurepin._data(p)


def _find_point(sk, uv, tol):
    best = None
    for p, q in sk.points.items():
        d = float(np.abs(np.asarray(q, float) - uv).max())
        if d <= tol and (best is None or d < best[0]):
            best = (d, p)
    if best is None and float(np.abs(uv).max()) <= tol:
        return "O"
    return None if best is None else best[1]


def _find_curve(sk, uv, tol, kinds):
    best = None
    for cid, c in sk.curves.items():
        if c["t"] not in kinds:
            continue
        if c["t"] == "line":
            A, B = sk.pos(c["p"][0]), sk.pos(c["p"][1])
            d = B - A
            L2 = float(d @ d)
            t = min(1.0, max(0.0, float((uv - A) @ d) / L2)) if L2 > 0 else 0.0
            dist = float(np.linalg.norm(uv - (A + t * d)))
        elif c["t"] == "spline":
            if c.get("cons") or len(c["p"]) < 2:
                continue
            try:
                dist = float(np.linalg.norm(uv - sk.curve_at(cid, sk.nearest_u(cid, uv))))
            except SketchError:
                continue
        else:
            C = sk.pos(c["c"])
            dist = abs(float(np.linalg.norm(uv - C)) - c["r"])
        if dist <= tol and (best is None or dist < best[0]):
            best = (dist, cid)
    return None if best is None else best[1]


def _pin_sketch(d):
    """The sketch object every anchor of the annotation data d is on, or None."""
    names = {r["obj"] for k in ("a", "b", "c") for r in [d.get(k)] if r and r.get("obj")}
    if len(names) != 1:
        return None
    obj = bpy.data.objects.get(next(iter(names)))
    return obj if sko.is_sketch(obj) else None


def drive_of(d):
    """(sketch object, relation) a dimension pin (its data d) drives, or None."""
    dr = d.get("drive")
    if not dr:
        return None
    obj = bpy.data.objects.get(dr.get("obj", ""))
    if obj is None or not sko.is_sketch(obj):
        return None
    sk = reading(obj)["sk"]
    if sk is None:
        return None
    rel = next((r for r in sk.relations if r["id"] == dr.get("rid") and r.get("pin") == d.get("id")), None)
    return None if rel is None else (obj, rel)


def _nearest_on(sk, cid, q):
    """The point of curve cid nearest the (u, v) point q."""
    c = sk.curves[cid]
    q = np.asarray(q, float)
    if c["t"] == "line":
        A, B = sk.pos(c["p"][0]), sk.pos(c["p"][1])
        d = B - A
        L2 = float(d @ d)
        return A + (min(1.0, max(0.0, float((q - A) @ d) / L2)) if L2 > 0 else 0.0) * d
    if c["t"] == "spline":
        return sk.curve_at(cid, sk.nearest_u(cid, q))
    C = sk.pos(c["c"])
    w = q - C
    n = float(np.linalg.norm(w))
    w = w / n if n > 0 else np.array([1.0, 0.0])
    if c["t"] == "arc":
        S = sk.pos(c["s"]) - C
        t = math.atan2(S[0] * w[1] - S[1] * w[0], float(S @ w)) % (2.0 * math.pi)
        sw = sk.sweep(cid)
        if t > sw:
            return sk.pos(c["e"]) if t - sw < 2.0 * math.pi - t else sk.pos(c["s"])
    return C + c["r"] * w


def live_ref(ref):
    """An annotation anchor tied to a sketch point / curve ("sk": its id),
    with its stored local point brought to where that is now. The ref as it
    is when the sketch or the thing is gone."""
    obj = bpy.data.objects.get(ref.get("obj") or "")
    if obj is None or not sko.is_sketch(obj):
        return ref
    sk = reading(obj)["sk"]
    i = ref["sk"]
    if sk is None:
        return ref
    if ref.get("t") == "point":
        if i != "O" and i not in sk.points:
            return ref
        q = sk.pos(i)
        return dict(ref, co=[float(q[0]), float(q[1]), 0.0])
    if i not in sk.curves or ref.get("at") is None:
        return ref
    try:
        # (a free-form curve's radius is held at one parameter: the anchor stays there)
        q = sk.curve_at(i, ref["u"]) if "u" in ref and sk.curves[i]["t"] == "spline" else _nearest_on(sk, i, ref["at"][:2])
    except SketchError:
        return ref
    return dict(ref, at=[float(q[0]), float(q[1]), 0.0])


def live_el(ref):
    """(world point, measurepair element) of an anchor tied to one line or
    arc of a sketch ("sk": its id; a chain's curves are measured one by
    one), or None: not on a line / arc, or the sketch is gone."""
    from . import measurepair
    obj = bpy.data.objects.get(ref.get("obj") or "")
    if obj is None or not sko.is_sketch(obj) or ref.get("t") != "L":
        return None
    sk = reading(obj)["sk"]
    c = sk.curves.get(ref.get("sk")) if sk is not None else None
    if c is None or c["t"] not in ("line", "arc", "circle"):
        return None
    M = sko.matrix(obj)
    W = _world(M, sko.polyline(sk, ref["sk"]))
    s = float(np.linalg.norm(M[:3, 0]))
    el = {"what": "curve", "key": ("S", obj.name, ref.get("ref")), "W": W, "size": float(np.ptp(W, axis=0).max()),
          "P": W[len(W) // 2], "samples": measurepair._thin(W), "piece": ref["sk"]}
    if c["t"] == "line":
        A, B = W[0].copy(), W[-1].copy()
        el.update(type="line", A=A, B=B, d=measurepair._unit(B - A), closest=measurepair._seg_closest(A, B),
                  length=float(np.linalg.norm(B - A)))
    else:
        sw = 2.0 * math.pi if c["t"] == "circle" else sk.sweep(ref["sk"])
        r = c["r"] * s
        el.update(type="circle", C=_world(M, [sk.pos(c["c"])])[0], n=measurepair._unit(np.cross(M[:3, 0], M[:3, 1])), r=r,
                  arc=(r, math.degrees(sw), c["t"] == "circle", 0.0), length=r * sw,
                  closest=lambda Q: W[int(np.argmin(np.linalg.norm(W - np.asarray(Q, float), axis=1)))])
    at = ref.get("at")
    P = _world(M, [at[:2]])[0] if at is not None else el["P"]
    return P, el


def attach(scene, p, prefer=None):
    """Tie the anchors of the annotation pin p to the sketch points / curves
    they sit on, so it follows the sketch (a point snapped in the world that
    is a sketch's point becomes that sketch's; `prefer`: the sketch tried
    first). Returns the sketch object, or None when p is not on one sketch."""
    from . import annotate
    d = _pin_data(p)
    refs = [(slot, d[slot]) for slot in ("a", "b", "c") if d.get(slot)]
    named = {r["obj"] for _, r in refs if r.get("obj")}
    if prefer is not None and _refer_outside(scene, prefer, p, d, refs):
        # a dimension from the current sketch to a point outside it: that point became a reference
        refs = [(slot, d[slot]) for slot in ("a", "b", "c") if d.get(slot)]
        named = {r["obj"] for _, r in refs if r.get("obj")}
    if len(named) > 1 or not refs:
        return None
    world = {slot: annotate.anchor(r) for slot, r in refs}
    if any(w is None for w in world.values()):
        return None
    if named:
        hosts = [bpy.data.objects.get(next(iter(named)))]
    else:
        hosts = ([prefer] if prefer is not None else []) + [o for o in scene.objects if o is not prefer]
    for obj in hosts:
        if obj is None or not sko.is_sketch(obj):
            continue
        try:
            sk = sko.load(obj)
        except Exception:
            continue
        Mi = np.linalg.inv(sko.matrix(obj))
        tol = FIND_TOL * float(sk.size())
        found = {}
        for slot, ref in refs:
            q = Mi[:3, :3] @ np.asarray(world[slot][0], float) + Mi[:3, 3]
            if abs(q[2]) > tol or ref.get("t") not in ("point", "L"):
                continue
            i = ref.get("sk") if ref.get("sk") is not None else \
                _find_point(sk, q[:2], tol) if ref["t"] == "point" else _find_curve(sk, q[:2], tol, ("line", "arc", "circle", "spline"))
            if i is not None:
                found[slot] = (i, q)
        if not named and len(found) < len(refs):
            continue                                    # world points: all of them on this sketch, or it is not its
        for slot, ref in refs:
            if slot not in found:
                continue
            i, q = found[slot]
            ref["sk"] = i
            if ref["t"] == "point":
                ref["obj"], ref["co"] = obj.name, [float(q[0]), float(q[1]), 0.0]
        fr = d.get("frame")
        if fr and not fr.get("obj") and found:          # measured along the sketch's axes, wherever it is turned
            d["frame"] = dict(fr, obj=obj.name, x=[float(x) for x in annotate.vec_local(obj, fr["x"])],
                              y=[float(x) for x in annotate.vec_local(obj, fr["y"])])
        annotate.set_data(p, d)
        return obj if _pin_sketch(d) is obj else None
    return None


def owner_of(scene, P, skip=None):
    """The curve object with a spline point at the world point P (a snapped
    end or CV of a curve comes without its object), or None."""
    P = np.asarray(P, float)
    tol = 1e-5 * max(1.0, float(np.abs(P).max()))
    for o in scene.objects:
        if o.type != 'CURVE' or o is skip:
            continue
        try:
            if not o.visible_get():
                continue
        except RuntimeError:
            continue
        M = sko.matrix(o)
        for sp in o.data.splines:
            pts, k = (sp.bezier_points, 3) if sp.type == 'BEZIER' else (sp.points, 4)
            if not len(pts):
                continue
            co = np.empty(len(pts) * k, np.float32)
            pts.foreach_get("co", co)
            W = co.reshape(-1, k)[:, :3].astype(float) @ M[:3, :3].T + M[:3, 3]
            if float(np.abs(W - P).max(axis=1).min()) <= tol:
                return o
    return None


def _refer_outside(scene, obj, p, d, refs):
    """A Linear dimension with one end on the sketch obj and the other on a
    point outside it: that point becomes a reference of the sketch and the
    end is tied to it. Returns True when it did."""
    from . import annotate, measurepin
    if d.get("kind") != "linear" or len(refs) != 2 or any(r.get("t") != "point" for _, r in refs) or not sko.is_sketch(obj):
        return False
    try:
        sk = sko.load(obj)
    except Exception:
        return False
    Mi = np.linalg.inv(sko.matrix(obj))
    tol = FIND_TOL * float(sk.size())
    on, off = [], []
    for slot, r in refs:
        w = annotate.anchor(r)
        if w is None:
            return False
        q = Mi[:3, :3] @ np.asarray(w[0], float) + Mi[:3, 3]
        here = r.get("obj") == obj.name or (not r.get("obj") and abs(q[2]) <= tol and _find_point(sk, q[:2], tol) is not None)
        (on if here else off).append((slot, r, np.asarray(w[0], float)))
    if len(on) != 1 or len(off) != 1:
        return False
    slot, r, Wp = off[0]
    other = bpy.data.objects.get(r["obj"]) if r.get("obj") else owner_of(scene, Wp, obj)
    try:
        rid = sko.add_reference(obj, measurepin.point_ref(Wp, other), "point")
    except SketchError:
        return False
    sk = sko.load(obj)
    pid = next(e for e in sk.refs if e["id"] == rid)["p"][0]
    q = sk.pos(pid)
    d[slot] = {"t": "point", "obj": obj.name, "co": [float(q[0]), float(q[1]), 0.0], "sk": pid}
    annotate.set_data(p, d)
    return True


def detach(scene, obj):
    """Constrain goes off: the annotations on obj keep where they are now
    (plain local points again) and none drives."""
    from . import annotate
    for p in _pins(scene):
        d = _pin_data(p)
        hit = False
        for slot in ("a", "b", "c"):
            ref = d.get(slot)
            if ref and ref.get("sk") is not None and ref.get("obj") == obj.name:
                ref = live_ref(ref)
                del ref["sk"]
                d[slot] = ref
                hit = True
        if d.get("drive", {}).get("obj") == obj.name:
            del d["drive"]
            hit = True
        if hit:
            annotate.set_data(p, d)


def _candidate(obj, sk, d):
    """(kind, on, more) of the relation the annotation data d (its anchors
    attached) would be on the sketch, or (None, why not)."""
    from . import annotate
    kind = d.get("kind")
    sid = lambda slot, t: (d.get(slot) or {}).get("sk") if (d.get(slot) or {}).get("t") == t else None
    ctype = lambda cid: sk.curves[cid]["t"] if cid in sk.curves else None
    if kind == "linear":
        pa, pb = sid("a", "point"), sid("b", "point")
        if pa is None or pb is None or pa == pb:
            return None, "its ends are not points of the sketch"
        if pa == "O":
            pa, pb = pb, pa
        if d.get("mode") == "aligned":
            return ("distance", [pa, pb], {}), ""
        n, h, v = annotate._frame(d)
        ax = h if d.get("mode") == "h" else v
        O, X, Y, N = frame(obj)
        if abs(float(ax @ X)) > 1.0 - 1e-6:
            return ("distance", [pa, pb], {"axis": "x"}), ""
        if abs(float(ax @ Y)) > 1.0 - 1e-6:
            return ("distance", [pa, pb], {"axis": "y"}), ""
        return None, "it is not measured along the sketch's X or Y"
    if kind == "radius":
        cid = sid("a", "L")
        if ctype(cid) == "spline":
            at = (d.get("a") or {}).get("at")
            if at is None:
                return None, "it is not on a curve of the sketch"
            return ("radius", [cid], {"u": float(sk.nearest_u(cid, np.asarray(at[:2], float)))}), ""
        if ctype(cid) not in ("arc", "circle"):
            return None, "it is not on an arc, circle or curve of the sketch"
        return ("radius", [cid], {}), ""
    if kind == "length":
        cid = sid("a", "L")
        if ctype(cid) not in ("line", "arc", "spline"):
            return None, "it is not on a line, arc or curve of the sketch"
        if not (d.get("a") or {}).get("seg") and \
                any(len(sp["curves"]) > 1 for sp in (sk.splines or []) if any(c == cid for c, _ in sp["curves"])):
            return None, "it measures the whole chain, not one line (Length with S: one segment)"
        return ("length", [cid], {}), ""
    if kind == "angle":
        if d.get("c") is not None:
            ids = [sid(s, "point") for s in ("a", "b", "c")]
            if None in ids or "O" in ids or len(set(ids)) < 3:
                return None, "its points are not points of the sketch"
            return ("angle", [[ids[0], ids[1]], [ids[0], ids[2]]], {}), ""
        la, lb = sid("a", "L"), sid("b", "L")
        A, B = annotate.anchor(d.get("a")), annotate.anchor(d.get("b"))
        if ctype(la) != "line" or ctype(lb) != "line" or la == lb or A is None or B is None \
                or A[1] is None or B[1] is None or "d" not in A[1] or "d" not in B[1]:
            return None, "its sides are not two lines of the sketch"
        s1, s2 = d.get("sides", (1.0, 1.0))
        M = sko.matrix(obj)
        rev = []
        for cid, dw in ((la, s1 * np.asarray(A[1]["d"], float)), (lb, s2 * np.asarray(B[1]["d"], float))):
            a, b = (sk.pos(q) for q in sk.curves[cid]["p"])
            rev.append(int(float((M[:3, :2] @ (b - a)) @ dw) < 0.0))
        return ("angle", [la, lb], {"rev": rev}), ""
    return None, "this kind of dimension does not drive"


def bind(scene, p):
    """Make the dimension pin p drive its sketch. Returns (relation id, "") or
    (None, why it stays a reference)."""
    from . import annotate
    obj = attach(scene, p)
    if obj is None:
        return None, "not on one sketch"
    d = _pin_data(p)
    try:
        sko.unit(obj)
        sk = sko.load(obj)
        cand, why = _candidate(obj, sk, d)
        if cand is None:
            return None, why
        kind, on, more = cand
        rid = sk.add(kind, *on, value=1.0, **more)
        v = sk.measure(rid)
        if kind != "angle" and not v > 0.0:
            return None, "it measures nothing"
        sk.set_value(rid, v)
        rep = sk.check(loose=True)
    except SketchError as exc:
        return None, str(exc)
    if any(e["relation"] == rid for e in rep["problems"]):
        return None, "it would over-define the sketch"
    sk.relation(rid)["pin"] = d.get("id")
    sko.save(obj, sk)
    if "u" in more:
        d["a"] = dict(d["a"], u=more["u"])              # the anchor stays at the parameter the radius is held at
    d["drive"] = {"obj": obj.name, "rid": rid}
    annotate.set_data(p, d)
    return rid, ""


def unbind(scene, p):
    """A driving dimension back to a reference: its relation is removed."""
    from . import annotate
    d = _pin_data(p)
    dr = drive_of(d)
    if dr is not None:
        remove_relation(dr[0], dr[1]["id"])
    if "drive" in d:
        del d["drive"]
        annotate.set_data(p, d)


def adopt(context, p):
    """A dimension just placed: on a sketch it drives (a message for the
    user, or "" when it is not on a sketch)."""
    if attach(context.scene, p, current(context)) is None \
            or _pin_data(p).get("kind") not in ("linear", "radius", "angle", "length"):
        return ""
    rid, why = bind(context.scene, p)
    return "driving" if rid is not None else f"a reference: {why}"


def prune(scene):
    """Remove the dimension relations whose pin is gone (the pin was deleted)."""
    ids = {_pin_data(p).get("id") for p in _pins(scene)}
    for obj in scene.objects:
        if not sko.is_sketch(obj):
            continue
        try:
            sk = sko.load(obj)
        except Exception:
            continue
        gone = [r["id"] for r in sk.relations if r.get("pin") and r["pin"] not in ids]
        if gone:
            for rid in gone:
                sk.remove(rid)
            sko._finish(obj, sk, sk.solve())


def dim_text(context, p):
    """What a driving dimension's value field starts with."""
    from . import annotate
    d = _pin_data(p)
    ev = annotate.evaluate_pin(p)
    if ev is None or ev.get("value") is None:
        return ""
    return annotate.fmt_value(context, float(ev["value"]), ev["unit"], -1)


def set_dim(context, p, text):
    """Give the driving dimension pin p the typed value (a number in the
    scene's unit, with units, arithmetic, or a pinned measurement: =M1) and
    solve. Returns the solver's report; raises SketchError / ValueError."""
    from . import measurefield
    d = _pin_data(p)
    dr = drive_of(d)
    if dr is None:
        raise SketchError(f"{p.label} is a reference dimension (Ctrl-click makes it drive)")
    obj, rel = dr
    v = _typed(context, rel["t"], bool(d.get("dia")), text)
    old = sko.value(obj, rel["id"])
    rep = sko.set_value(obj, rel["id"], v)
    if not rep["solved"] or rel["id"] in rep["unsolved"] or rel["id"] in rep["conflicting"]:
        sko.set_value(obj, rel["id"], old)
        raise SketchError(f"No solution with {text.strip()}: {p.label} keeps its value")
    # typed with a variable's or a measurement's name: the dimension keeps the expression and follows it
    expr = text.strip().lstrip("=").strip() if measurefield.has_names(context, text) else None
    sk = sko.load(obj)
    r = sk.relation(rel["id"])
    if expr != r.get("expr"):
        if expr is None:
            r.pop("expr", None)
        else:
            r["expr"] = expr
        sko.save(obj, sk)
    EXPR_BAD.pop((obj.name, rel["id"]), None)
    refresh(context)                                    # what follows this dimension, or the sketch it moved
    return rep


def _typed(context, kind, dia, text):
    """A typed dimension value: an angle in degrees, a length in Blender
    units (a diameter halved). Raises ValueError."""
    from . import drawtools, measurefield
    if kind == "angle":
        v = measurefield.single(context, text, "ANGLE")
        if v is None:
            try:
                v = drawtools.parse_number(context, text.strip().rstrip("\u00b0"), "ANGLE")
            except Exception:
                v = None
        if v is None or not math.isfinite(v):
            raise ValueError(f"'{text.strip()}' is no angle")
        return float(v)
    v = measurefield.single(context, text, "LENGTH")            # a pinned measurement alone: exactly its value
    if v is None:
        try:
            v = drawtools.parse_length(context, text)
        except ValueError:
            raise
        except Exception:
            raise ValueError(f"'{text.strip()}' is no length")
        if context.scene.unit_settings.system != 'NONE':
            v = float(str(np.float32(v)))                       # Blender's unit parser is single precision: 250cm is 2.5
    if dia:
        v *= 0.5
    if not v > 0.0:
        raise ValueError("a length above zero")
    return float(v)


def expression_of(d):
    """The expression a driving dimension (its pin data d) follows, or None."""
    dr = drive_of(d)
    return None if dr is None else dr[1].get("expr")


def refresh(context, rounds=8):
    """Bring every sketch dimension that follows an expression (a variable,
    a measurement: =W/2, =M1+2mm) up to its value now, and solve its sketch.
    Repeats while dimensions feed one another. Returns [(object name,
    relation id)] of the ones that changed; EXPR_BAD names those without a
    value (an unknown name, a stale measurement, no solution)."""
    from . import variables
    scene = context.scene
    dia = {}
    for p in _pins(scene):
        d = _pin_data(p)
        if d.get("drive"):
            dia[(d["drive"].get("obj"), d["drive"].get("rid"))] = bool(d.get("dia"))
    names = (scene.get(variables.PROP), tuple(p.label for p in _pins(scene)))
    changed, bad = [], {}
    for k in range(rounds):
        again = False
        for obj in scene.objects:
            if not sko.is_sketch(obj):
                continue
            sk = reading(obj)["sk"]
            if sk is None or not any("expr" in r for r in sk.relations):
                continue
            for rel in [r for r in sk.relations if "expr" in r and "value" in r]:
                key = (obj.name, rel["id"])
                if key in EXPR_BAD and _expr_seen.get(key) == (rel["expr"],) + names:
                    bad[key] = EXPR_BAD[key]            # an unknown name: nothing changed, so not parsed again
                    continue
                try:
                    v = _typed(context, rel["t"], dia.get(key, False), "=" + rel["expr"])
                    old = sko.value(obj, rel["id"])
                    if abs(v - old) <= 1e-9 * max(1.0, abs(v)):
                        bad.pop(key, None)
                        continue
                    if k == rounds - 1:
                        raise ValueError("it follows itself")
                    rep = sko.set_value(obj, rel["id"], v)
                    if not rep["solved"] or rel["id"] in rep["unsolved"] or rel["id"] in rep["conflicting"]:
                        sko.set_value(obj, rel["id"], old)
                        raise ValueError(f"no solution with {rel['expr']}")
                    bad.pop(key, None)
                    changed.append(key)
                    again = True
                except (ValueError, SketchError, SyntaxError, NameError, TypeError, ZeroDivisionError) as exc:
                    bad[key] = str(exc) or "no value"
                    if "evaluated" in bad[key] or isinstance(exc, (SyntaxError, NameError)):
                        _expr_seen[key] = (rel["expr"],) + names
        if not again:
            break
    EXPR_BAD.clear()
    EXPR_BAD.update(bad)
    for key in [k for k in _expr_seen if k not in bad]:
        del _expr_seen[key]
    if changed:
        _redraw()
    return changed


def pin_colour(d):
    """The colour a dimension pin is drawn in when it drives a sketch, else None."""
    dr = drive_of(d)
    if dr is None:
        return None
    rep = reading(dr[0])["rep"]
    if rep is not None and (dr[1]["id"] in rep["conflicting"] or dr[1]["id"] in rep["unsolved"]):
        return COL_BAD
    if "expr" in dr[1]:
        return COL_WARN if (dr[0].name, dr[1]["id"]) in EXPR_BAD else COL_EXPR
    return COL_DRIVE


class NPROTO_OT_sketch_dim_value(bpy.types.Operator):
    """Type a driving dimension's value: a number, with units, arithmetic, or a pinned measurement (=M1)"""
    bl_idname = "nproto.sketch_dim_value"
    bl_label = "Dimension Value"
    bl_options = {'REGISTER', 'UNDO'}

    pin: bpy.props.StringProperty(options={'HIDDEN'})
    value: bpy.props.StringProperty(name="Value")

    def invoke(self, context, event):
        from . import annotate
        k, p = annotate.pin_by_id(context.scene, self.pin)
        if p is None:
            return {'CANCELLED'}
        expr = expression_of(_pin_data(p))
        self.value = "=" + expr if expr else dim_text(context, p)
        return context.window_manager.invoke_props_dialog(self, width=220)

    def execute(self, context):
        from . import annotate
        k, p = annotate.pin_by_id(context.scene, self.pin)
        if p is None:
            return {'CANCELLED'}
        try:
            set_dim(context, p, self.value)
        except (SketchError, ValueError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        _redraw()
        return {'FINISHED'}


class NPROTO_OT_sketch_dim_drive(bpy.types.Operator):
    """Switch a dimension between driving the sketch and a reference that only measures it"""
    bl_idname = "nproto.sketch_dim_drive"
    bl_label = "Driving / Reference"
    bl_options = {'REGISTER', 'UNDO'}

    pin: bpy.props.StringProperty(options={'HIDDEN'})

    def execute(self, context):
        from . import annotate
        k, p = annotate.pin_by_id(context.scene, self.pin)
        if p is None:
            return {'CANCELLED'}
        if drive_of(_pin_data(p)) is not None:
            unbind(context.scene, p)
            self.report({'INFO'}, f"{p.label}: a reference dimension")
        else:
            rid, why = bind(context.scene, p)
            if rid is None:
                self.report({'WARNING'}, f"{p.label} stays a reference: {why}")
                return {'CANCELLED'}
            self.report({'INFO'}, f"{p.label}: driving")
        _redraw()
        return {'FINISHED'}


class NPROTO_OT_sketch_remove_relation(bpy.types.Operator):
    """Remove this relation from the sketch"""
    bl_idname = "nproto.sketch_remove_relation"
    bl_label = "Remove Relation"
    bl_options = {'REGISTER', 'UNDO'}

    rid: bpy.props.IntProperty(options={'HIDDEN'})

    def execute(self, context):
        obj = current(context)
        if obj is None:
            return {'CANCELLED'}
        try:
            remove_relation(obj, self.rid)
        except SketchError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        _redraw()
        return {'FINISHED'}


REF_MODES = (None, "pierce", "trace", "silhouette")
REF_MODE_NAMES = {None: "drop onto the sketch", "pierce": "pierce point", "trace": "trace / section",
                  "silhouette": "silhouette"}
REF_NAMES = {"point": "a point", "line": "a line", "circle": "a circle", "curve": "a curve", "pierce": "a pierce point",
             "trace": "a plane's trace", "section": "a face's section", "silhouette": "a face's silhouette", "face": "a face's outline"}


def reference_of(tg, el, snap_obj, mode=None, sketch=None):
    """(measurepin ref, kind) of a Measure target for a reference of the
    sketch object `sketch`, or (None, why not). mode: None (the thing
    dropped onto the sketch's plane: a point, a line, a circle, a free
    curve, or "face": a face's outline), "pierce" (the point where a curve
    goes through the plane) or "trace" (the line in which a flat face's, a
    sketch's or a flat curve's plane cuts it; a curved face: "section", the
    curve it cuts the plane in) or "silhouette" (a curved face's outline as
    the sketch sees it)."""
    from . import measurepin
    if tg is None:
        return None, "nothing there"
    if mode == "silhouette":
        if tg[0] != "F":
            return None, "Silhouette: a curved face"
        return (measurepin.element_ref(tg[1], at=tg[2]), "silhouette"), ""
    if mode == "pierce":
        if tg[0] != "L":
            return None, "Pierce: a curve or an edge that goes through the sketch's plane"
        return (measurepin.element_ref(tg[1], at=tg[2]), "pierce"), ""
    if mode == "trace":
        if tg[0] == "F":
            ref = measurepin.element_ref(tg[1], at=tg[2])
            try:
                flat = (measurepin.resolve(ref) or [{}])[0].get("type") == "plane"
            except Exception:
                flat = True
            return (ref, "trace" if flat else "section"), ""
        if tg[0] == "L":
            other = bpy.data.objects.get(tg[1][1])
            if sko._own_plane(other):
                return ({"t": "obj", "obj": other.name}, "trace"), ""
            return (measurepin.element_ref(tg[1]), "trace"), ""
        return None, "Trace: a face, a sketch or a flat curve"
    if tg[0] == "point":
        return (measurepin.point_ref(tg[1], snap_obj), "point"), ""
    if tg[0] == "L":
        if el is None:
            return None, "it can't be read"
        kind = sko.curve_kind(sketch, el) if sketch is not None else \
            el["type"] if el["type"] in ("line", "circle") else "curve"
        return (measurepin.element_ref(tg[1]), kind), ""
    if tg[0] == "F":
        return (measurepin.element_ref(tg[1], at=tg[2]), "face"), ""
    return None, "a point, a curve, an edge or a face"


def add_reference(context, obj, ref, kind):
    """A reference in the sketch obj (kind "face": one on each edge of the
    face's outline); returns its id, or the ids for a face. Raises
    SketchError."""
    if kind == "face":
        from . import subsel
        other = bpy.data.objects.get(ref.get("obj") or "")
        i = subsel._locate(other, "FACE", int(ref["i"]), ref.get("anchor"), subsel._size(other)) if other is not None else None
        if i is None:
            raise SketchError("the face is gone")
        rid = sko.add_face(obj, other, i)
    else:
        rid = sko.add_reference(obj, ref, kind)
    _redraw()
    return rid


def _face_outline(name, i):
    """World polylines of the edges around face i of the NURBS object (the Reference tool's hover)."""
    from . import store
    other = bpy.data.objects.get(name)
    if other is None:
        return []
    try:
        M = sko.matrix(other)
        edges = store.display(other)["edges"]
        return [np.asarray(edges[k], float) @ M[:3, :3].T + M[:3, 3] for k in sko.face_edges(other, i) if k < len(edges)]
    except Exception:
        return []


from .drawtools import REFRESH_KEYS, SketchMixin  # noqa: E402
from .measure import TargetMixin  # noqa: E402


class NPROTO_OT_sketch_reference(SketchMixin, TargetMixin, bpy.types.Operator):
    """Reference: click a point, a curve, an edge or a face of another object. It is dropped onto the sketch's plane and held there, so relations and dimensions can use it, and the sketch follows it when that object changes. P: the point where a curve goes through the sketch's plane. T: the line in which another plane cuts it (Tangent to it is G1 in 3D with a curve on that plane). Alt: a point on what is under the mouse"""
    bl_idname = "nproto.sketch_reference"
    bl_label = "Sketch Reference"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return current(context) is not None

    def invoke(self, context, event):
        if context.area is None or context.area.type != 'VIEW_3D':
            self.report({'WARNING'}, "Reference: run it in a 3D View")
            return {'CANCELLED'}
        self._name = current(context).name
        self.sketch_start(context)
        self._A = None
        self._curves, self._els = {}, {}
        self._tg, self._made, self._mode = None, 0, None
        context.window_manager.modal_handler_add(self)
        self._update(context, event)
        return {'RUNNING_MODAL'}

    def _host(self):
        obj = bpy.data.objects.get(self._name)
        return obj if obj is not None and sko.is_sketch(obj) else None

    def _update(self, context, event):
        from mathutils import Vector
        from . import draw, hints
        obj = self._host()
        tg = self._target(context, event)
        if tg is not None and tg[0] in ("L", "F") and tg[1][1] == self._name:
            tg = None                                   # the sketch's own curves are no references
        if tg is not None and tg[0] == "point" and getattr(self, "_snap_obj", None) is obj and obj is not None:
            tg = None
        self._tg = tg
        refs, snap = [], None
        if tg is not None and tg[0] == "point":
            snap = Vector(tg[1])
        elif tg is not None and tg[0] == "L":
            el = self._el(tg[1])
            if el is not None:
                refs.append(([Vector(p) for p in el["W"]], COL_REF, 3.5))
        elif tg is not None and tg[0] == "F":
            for W in _face_outline(tg[1][1], tg[1][2]):
                refs.append(([Vector(p) for p in W], COL_REF, 3.5))
        draw.sketch_overlay["snap"] = snap
        draw.sketch_overlay["refs"] = refs
        ask = {None: "click a point, a curve, an edge or a face of another object",
               "pierce": "click a curve or an edge that goes through the sketch's plane",
               "trace": "click a flat face, a sketch or a flat curve: the line its plane cuts the sketch in "
                        "(a curved face: the curve it cuts it in)",
               "silhouette": "click a curved face: its outline as the sketch sees it"}[self._mode]
        hints.show(context, f"Reference · {self._name}",
                   [status(obj)[0] if obj is not None else "", (f"{self._made} added · " if self._made else "") + ask],
                   [("Pick", [hints.toggle("P", "pierce point", self._mode == "pierce"),
                              hints.toggle("T", "trace / section", self._mode == "trace"),
                              hints.toggle("S", "silhouette", self._mode == "silhouette"),
                              hints.key("Alt", "a point on what is under the mouse"),
                              hints.key("Esc", "done")])],
                   [("MOUSE_LMB", "Add reference"), ("MOUSE_RMB", "Done"), ("EVENT_ESC", "Done")])
        context.area.tag_redraw()

    def _take(self, context):
        obj = self._host()
        tg = self._tg
        if obj is None or tg is None:
            return
        el = self._el(tg[1]) if tg[0] == "L" else None
        src = getattr(self, "_snap_obj", None)
        if tg[0] == "point" and src is None:
            src = owner_of(context.scene, tg[1], obj)   # a curve's end or CV: the curve it is on
        got, why = reference_of(tg, el, src, self._mode, obj)
        if got is None:
            self.report({'WARNING'}, f"Reference: {why}")
            return
        try:
            rid = add_reference(context, obj, *got)
        except SketchError as exc:
            self.report({'WARNING'}, f"Reference: {exc}")
            return
        self._made += 1
        bpy.ops.ed.undo_push(message="Sketch Reference")
        sk = sko.load(obj)
        kind = got[1] if got[1] == "face" else next((e["t"] for e in sk.refs if e["id"] == rid), got[1])
        self.report({'INFO'}, f"{obj.name}: reference on {REF_NAMES.get(kind, kind)}"
                    + (f" ({len(rid)} edges)" if kind == "face" else "")
                    + (f" of {got[0].get('obj')}" if got[0].get("obj") else ""))

    def modal(self, context, event):
        if self._host() is None:
            self.sketch_end(context)
            return {'CANCELLED'}
        if self.passthrough(context, event):
            return {'PASS_THROUGH'}
        if self.hints_key(context, event):
            return {'RUNNING_MODAL'}
        if event.type in REFRESH_KEYS or self.snap_key(context, event):
            self._update(context, event)
        elif event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            self._update(context, event)
            self._take(context)
            self._update(context, event)
        elif event.value == 'PRESS' and event.type in {'P', 'T', 'S'} and not (event.ctrl or event.alt or event.oskey):
            want = {'P': "pierce", 'T': "trace", 'S': "silhouette"}[event.type]
            self._mode = None if self._mode == want else want
            self._update(context, event)
        elif event.value == 'PRESS' and event.type in {'ESC', 'RIGHTMOUSE', 'RET', 'NUMPAD_ENTER'}:
            self.sketch_end(context)
            context.area.tag_redraw()
            return {'FINISHED'} if self._made else {'CANCELLED'}
        return {'RUNNING_MODAL'}


class NPROTO_OT_sketch_solve(bpy.types.Operator):
    """Solve the sketch again: points moved by hand in Edit Mode are followed as far as the relations allow"""
    bl_idname = "nproto.sketch_solve"
    bl_label = "Solve Sketch"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        obj = current(context)
        if obj is None:
            return {'CANCELLED'}
        try:
            how = sko.sync(obj)
            if how == "edited":
                self.report({'WARNING'}, "Curves were added or removed by hand: Constrain reads them again")
                return {'CANCELLED'}
            prune(context.scene)
            rep = sko.solve(obj)
            refresh(context)                            # dimensions that follow a variable or a measurement
        except SketchError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, status(obj)[0] + (" (hand-moved points followed)" if how == "moved" else ""))
        return {'FINISHED'}


class NPROTO_OT_sketch_solve_together(bpy.types.Operator):
    """Solve the selected sketches as one: a relation onto a reference moves the sketch the reference is on as well (otherwise a reference is given, and only the sketch that holds it moves)"""
    bl_idname = "nproto.sketch_solve_together"
    bl_label = "Solve Together"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and sum(1 for o in context.selected_objects if sko.is_sketch(o)) >= 2

    def execute(self, context):
        objs = [o for o in context.selected_objects if sko.is_sketch(o)]
        try:
            for o in objs:
                if sko.sync(o) == "edited":
                    self.report({'WARNING'}, f"{o.name}: curves were added or removed by hand: Constrain reads them again")
                    return {'CANCELLED'}
            prune(context.scene)
            rep = sko.solve_together(objs)
            refresh(context)
        except SketchError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        names = ", ".join(o.name for o in objs)
        if rep["ok"]:
            self.report({'INFO'}, f"Solved together: {names} · {rep['dof']} DOF between them")
        else:
            bad = [n for n, r in rep["reports"].items() if not r["ok"]]
            self.report({'WARNING'}, "Solve Together: " + (f"the relations clash in {', '.join(bad)}" if bad else
                                                           "the references did not settle (solve again, or free something)"))
        _redraw()
        return {'FINISHED'}


# --------------------------------------------------------------------------
# Drawing into the sketch (Draw Line)
# --------------------------------------------------------------------------

def take_lines(context, op, segs, locks=()):
    """Draw Line's segments [(a, b, mid | None)] go into the current sketch
    when they lie on its plane. Returns True when they did."""
    obj = current(context)
    if obj is None or not segs:
        return False
    try:
        how = sko.sync(obj)
        if how == "edited":
            op.report({'WARNING'}, f"{obj.name} was edited by hand: Constrain reads it again. Drawn as a free curve")
            return False
        O, X, Y, N = frame(obj)
        P = np.array([q for a, b, m in segs for q in ((a, b) if m is None else (a, b, m))], float)
        size = max(float(np.ptp(P, axis=0).max()), float(sko.load(obj).size()))
        if float(np.abs((P - O) @ N).max()) > 1e-6 * size:
            op.report({'INFO'}, f"Not on {obj.name}'s plane: drawn as a free curve")
            return False
        auto = bool(getattr(obj.data, "nproto_sketch_auto", True))
        wide = [i for i, lk in enumerate(locks) if lk in ("A", "-A")]
        rep, new, kept = sko.add_segments(obj, segs, auto, wide)
    except SketchError as exc:
        op.report({'WARNING'}, f"{exc}. Drawn as a free curve")
        return False
    sk = sko.load(obj)
    names = sorted({NAMES[sk.relation(r)["t"]] for r in kept})
    op.report({'INFO'}, f"{obj.name}: {len(new)} curve(s)" + (f", kept {', '.join(names)}" if names else "")
              + f" · {status(obj)[0]}")
    _redraw()
    return True


def take_object(context, op, obj):
    """A curve object a shape tool (Circle, Arc, Rectangle, Slot, Polygon)
    just made goes into the current sketch when it lies on its plane and is
    made of lines and arcs. Returns True when it did (obj is gone then)."""
    from . import features
    host = current(context)
    if host is None or obj is None or obj is host or obj.type != 'CURVE':
        return False
    if features.history_inputs(obj):
        return False                                    # a curve that follows other objects stays its own
    try:
        if sko.sync(host) == "edited":
            return False
        rep, new, kept = sko.absorb(host, [obj], auto=bool(getattr(host.data, "nproto_sketch_auto", True)))
    except SketchError as exc:
        op.report({'INFO'}, f"{host.name}: {exc}. Drawn as a free curve")
        return False
    bpy.data.objects.remove(obj, do_unlink=True)
    sk = sko.load(host)
    names = sorted({NAMES[sk.relation(r)["t"]] for r in kept})
    op.report({'INFO'}, f"{host.name}: {len(new)} curve(s)" + (f", kept {', '.join(names)}" if names else "")
              + f" · {status(host)[0]}")
    _redraw()
    return True


# --------------------------------------------------------------------------
# The overlay
# --------------------------------------------------------------------------

def _world(M, uv):
    uv = np.asarray(uv, float).reshape(-1, 2)
    return uv @ M[:3, :2].T + M[:3, 3]


def _axis_len(e):
    sk = e["sk"]
    pts = [np.abs(np.asarray(p, float)).max() for p in sk.points.values()] if sk and sk.points else []
    r = [np.abs(sk.pos(c["c"])).max() + c["r"] for c in sk.curves.values() if c["t"] in ROUND] if sk else []
    return 1.15 * max(pts + r + [0.0]) or 1.0


def _curve_colours(e):
    """curve id -> colour, point id -> colour, by the sketch's state."""
    sk, rep = e["sk"], e["rep"]
    cc, pc = {}, {}
    if rep is None:
        return {c: COL_FREE for c in sk.curves}, {}
    bad = set(rep["conflicting"]) | set(rep["unsolved"])
    red_c, red_p = set(), set()
    for r in sk.relations:
        if r["id"] in bad:
            for o in r["on"]:
                for x in (o if isinstance(o, list) else [o]):
                    (red_c if x in sk.curves else red_p).add(x)
    red_c |= {c for c in bad if c in sk.curves}                     # an arc that can't close
    for cid, c in sk.curves.items():
        cc[cid] = COL_BAD if cid in red_c else COL_REF if c.get("cons") else \
            COL_FREE if rep["state"].get(cid) == "free" else COL_FIXED
        for p in (_shown_cvs(c) if c["t"] == "spline" else ([c["c"]] if c["t"] in ROUND else []) + sko._curve_points(sk, cid)):
            free = any(rep["free"].get(p, (True, True)))
            pc[p] = COL_BAD if p in red_p else COL_FREE if free else COL_FIXED
    inner = {p for c in sk.curves.values() if c["t"] == "spline" and c.get("cons") for p in c["p"][1:-1]}
    for p in sk.held:
        if p in sk.points and p not in inner:
            pc[p] = COL_BAD if p in red_p else COL_REF
    return cc, pc


def _shown_cvs(c):
    """The CVs of a free-form curve shown and picked as points (a reference curve: its two ends only)."""
    return [c["p"][0], c["p"][-1]] if c.get("cons") else c["p"]


def draw_view(ctx):
    """POST_VIEW: the selected sketches in their state colours; the current
    one with its origin and axes, and the Sketch tool's hover and picks."""
    import gpu
    from . import draw
    sp = ctx.space_data
    if sp is None or not getattr(sp.overlay, "show_overlays", True):
        return
    ed = editing(ctx)
    if ed is not None:                                  # Edit Mode: its origin and axes (the curve is Blender's to draw)
        e = reading(ed)
        if e["sk"] is not None:
            M, L = sko.matrix(ed), _axis_len(e)
            draw._draw_lines(_world(M, [(-L, 0), (L, 0)]), COL_X, 1.5)
            draw._draw_lines(_world(M, [(0, -L), (0, L)]), COL_Y, 1.5)
        return
    if getattr(ctx, "mode", 'OBJECT') != 'OBJECT':
        return
    cur = current(ctx)
    objs = [o for o in ctx.selected_objects if sko.is_sketch(o)]
    if not objs:
        return
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('ALPHA')
    try:
        for obj in objs:
            e = reading(obj)
            if e["sk"] is None:
                continue
            M = sko.matrix(obj)
            if obj is cur:
                L = _axis_len(e)
                draw._draw_lines(_world(M, [(-L, 0), (L, 0)]), COL_X, 1.5)
                draw._draw_lines(_world(M, [(0, -L), (0, L)]), COL_Y, 1.5)
            if not e["step"]:
                continue
            cc, pc = _curve_colours(e)
            by = {}
            for cid, uv in e["lines"].items():
                W = _world(M, uv)
                by.setdefault(cc.get(cid, COL_FREE), []).append(np.stack([W[:-1], W[1:]], axis=1).reshape(-1, 3))
            for col, segs in by.items():
                draw._draw_lines(np.vstack(segs), col, 2.5)
            for c in e["sk"].curves.values():           # a free-form curve's hull
                if c["t"] == "spline":
                    H = _world(M, [e["sk"].points[p] for p in c["p"]] + ([e["sk"].points[c["p"][0]]] if c["cyclic"] else []))
                    draw._draw_lines(np.stack([H[:-1], H[1:]], axis=1).reshape(-1, 3), (0.62, 0.62, 0.62, 0.55), 1.0)
            pts = {}
            for p, col in pc.items():
                pts.setdefault(col, []).append(e["sk"].points[p])
            for col, uv in pts.items():
                draw._draw_points(_world(M, uv), col, 7.0)
            if obj is cur:
                draw._draw_points(_world(M, [(0.0, 0.0)]), (1.0, 1.0, 1.0, 1.0), 9.0)
                if _tool["obj"] == obj.name:
                    for what, col, w in [(h, COL_PICK, 4.0) for h in _tool["picks"]] + \
                            ([(_tool["hover"], COL_HOT, 4.0)] if _tool["hover"] else []):
                        _draw_thing(e, M, what, col, w)
    finally:
        gpu.state.depth_test_set('LESS_EQUAL')


def _draw_thing(e, M, what, col, width):
    from . import draw
    sk = e["sk"]
    t, i = what[0], what[1]
    if t == "point" and (i == "O" or i in sk.points):
        draw._draw_points(_world(M, [sk.pos(i)]), col, 11.0)
    elif t == "curve":
        if i in ("X", "Y"):
            L = _axis_len(e)
            uv = [(-L, 0), (L, 0)] if i == "X" else [(0, -L), (0, L)]
        elif i in e["lines"]:
            uv = e["lines"][i]
        else:
            return
        W = _world(M, uv)
        draw._draw_lines(np.stack([W[:-1], W[1:]], axis=1).reshape(-1, 3), col, width)


def glyph_sites(sk, unit=1.0):
    """[(relation id, label, (u, v) anchor)] of the relations' glyphs (a
    relation between two things shows one at each)."""
    out = []
    mid = lambda ref: None if ref in ("X", "Y") else \
        0.5 * (sk.pos(ref[0]) + sk.pos(ref[1])) if isinstance(ref, list) else \
        0.5 * (sk.pos(sk.curves[ref]["p"][0]) + sk.pos(sk.curves[ref]["p"][1])) if sk.curves[ref]["t"] == "line" else \
        sk.pos(sk.curves[ref]["p"][len(sk.curves[ref]["p"]) // 2]) if sk.curves[ref]["t"] == "spline" else \
        sk.pos(sk.curves[ref]["c"]) + sk.curves[ref]["r"] * np.array([math.sqrt(0.5), math.sqrt(0.5)])
    site = lambda ref: mid(ref) if (isinstance(ref, list) or ref in sk.curves or ref in ("X", "Y")) else sk.pos(ref)
    for r in sk.relations:
        t, on, rid = r["t"], r["on"], r["id"]
        if t in DIMENSIONS:
            if r.get("pin"):
                continue                                # its pin is its handle
            v = r["value"] if t == "angle" else r["value"] * unit
            lab = (f"{v:.4g}\u00b0" if t == "angle" else f"R {v:.4g}" if t == "radius" else f"{v:.4g}")
            ats = [a for a in (site(o) for o in on) if a is not None]
            out.append((rid, lab, np.mean(ats, axis=0)))
            continue
        lab = LABELS.get(t, t)
        if t in ("coincident", "on", "midpoint", "fix"):
            out.append((rid, "O" if t == "coincident" and on[1] == "O" else lab, sk.pos(on[0])))
        elif t == "symmetric":
            out += [(rid, lab, sk.pos(on[0])), (rid, lab, sk.pos(on[1]))]
        elif t in ("horizontal", "vertical") and len(on) == 2:
            out.append((rid, lab, 0.5 * (sk.pos(on[0]) + sk.pos(on[1]))))
        elif "end" in r:                                # a free-form curve's end: at the joint
            out.append((rid, "G1" if t == "tangent" else lab, sk.pos(sk.end(on[0], r["end"][0]))))
        elif r.get("mid"):                              # in a free-form curve's middle: where the two touch
            p = sk._on_both(on[0], on[1])
            out.append((rid, lab, sk.pos(p) if p is not None else sk.curve_at(on[0], r.get("u", 0.0))))
        elif t == "tangent":
            a, b = on
            if isinstance(a, list) or a in ("X", "Y") or sk.curves[a]["t"] == "line":
                A, B = sk._seg(a)
                u = (B - A) / (np.linalg.norm(B - A) or 1.0)
                C = sk.pos(sk.curves[b]["c"])
                out.append((rid, lab, A + float((C - A) @ u) * u))
            else:
                C1, C2 = sk.pos(sk.curves[a]["c"]), sk.pos(sk.curves[b]["c"])
                d = C2 - C1
                n = float(np.linalg.norm(d)) or 1.0
                s = r.get("signs", [1, 1])
                out.append((rid, lab, C1 + s[0] * sk.curves[a]["r"] * d / n))
        else:
            for o in on:
                m = mid(o)
                if m is not None:
                    out.append((rid, lab, m))
    for cid, c in sk.curves.items():                    # a rigid / scalable curve says so (a click frees it)
        if c["t"] == "spline" and c.get("mode") in ("rigid", "scalable"):
            out.append((("mode", cid), MODE_NAMES[c["mode"]], mid(cid)))
    for e in sk.refs:                                   # a reference says so (a click removes it)
        at = mid(e["c"]) if e.get("c") in sk.curves else sk.pos(e["p"][0]) if e["p"] and e["p"][0] in sk.points else None
        if at is not None:
            lab = {"pierce": "Pierce", "trace": "Trace", "section": "Section", "silhouette": "Silhouette"}.get(e["t"], "Ref")
            out.append((("ref", e["id"]), lab + " ?" if e.get("stale") else lab, at))
    return out


def draw_px(ctx, region, rv3d, box):
    """POST_PIXEL: the current sketch's relation glyphs (clickable in the
    Sketch tool), and the value being typed."""
    import blf
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from mathutils import Vector
    rp = region.as_pointer()
    GLYPHS.pop(rp, None)
    obj = current(ctx) or editing(ctx)
    sp = ctx.space_data
    if obj is None or sp is None or not getattr(sp.overlay, "show_overlays", True):
        return
    e = reading(obj)
    sk, rep = e["sk"], e["rep"]
    if sk is None or not e["step"]:
        return
    try:
        unit = sko.unit(obj)
    except SketchError:
        unit = 1.0
    s = getattr(ctx.preferences.system, "ui_scale", 1.0) or 1.0
    M = sko.matrix(obj)
    font = 0
    blf.size(font, 11 * s)
    bad = set(rep["conflicting"]) | set(rep["unsolved"]) if rep else set()
    red = set(rep["redundant"]) if rep else set()
    suggest = rep["suggest"] if rep else None
    hover = _tool["hover"] if _tool["obj"] == obj.name else None
    used, hits = {}, []
    for rid, lab, uv in glyph_sites(sk, unit):
        q = location_3d_to_region_2d(region, rv3d, Vector(_world(M, [uv])[0]))
        if q is None:
            continue
        w, h = blf.dimensions(font, lab)
        w, h = max(w, 8 * s) + 6 * s, 15 * s
        cell = (int(q[0] // (10 * s)), int(q[1] // (10 * s)))
        k = used.get(cell, 0)
        used[cell] = k + w + 2 * s
        x0, y0 = q[0] + 9 * s + k, q[1] + 8 * s
        hot = hover == ("glyph", rid)
        bg = COL_BAD if rid in bad else COL_WARN if rid in red or lab == "Ref ?" else GLYPH_BG
        if rid == suggest and (bad or red):
            box(x0 - 2 * s, y0 - 2 * s, w + 4 * s, h + 4 * s, (1.0, 1.0, 1.0, 0.95))     # the one to remove
        elif hot:
            box(x0 - 2 * s, y0 - 2 * s, w + 4 * s, h + 4 * s, COL_HOT)
        box(x0, y0, w, h, bg)
        blf.color(font, *((0.0, 0.0, 0.0, 1.0) if rid in bad or rid in red else GLYPH_FG))
        blf.position(font, x0 + 3 * s, y0 + 4 * s, 0)
        blf.draw(font, lab)
        hits.append((rid, x0, y0, x0 + w, y0 + h))
    GLYPHS[rp] = hits


def glyph_at(region, x, y):
    for rid, x0, y0, x1, y1 in reversed(GLYPHS.get(region.as_pointer(), [])):
        if x0 <= x <= x1 and y0 <= y <= y1:
            return rid
    return None


def header(layout, context):
    """The freedoms still open, in the 3D view's header (a click starts the Sketch tool)."""
    obj = current(context)
    if obj is None:
        obj = editing(context)
        if obj is not None:                             # Edit Mode: the state only
            text, icon, alert = status(obj)
            row = layout.row(align=True)
            row.alert = alert
            row.label(text=text, icon=icon)
        return
    text, icon, alert = status(obj)
    row = layout.row(align=True)
    row.alert = alert
    row.operator("nproto.sketch_edit", text=text, icon=icon)


# --------------------------------------------------------------------------
# The Sketch tool
# --------------------------------------------------------------------------

class NPROTO_OT_sketch_edit(bpy.types.Operator):
    """Sketch: drag points and curves of the constrained sketch, pick things and add relations between them \
(H, V, C, P, N, T, E, M, F, S), click a relation's glyph to remove it, click a driving dimension to type its \
value (Ctrl-click: driving / reference)"""
    bl_idname = "nproto.sketch_edit"
    bl_label = "Sketch Relations"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return current(context) is not None

    # -- the view ------------------------------------------------------------
    def _win(self, context):
        area = context.area
        region = next((r for r in area.regions if r.type == 'WINDOW'), context.region) if area else context.region
        rv3d = getattr(area.spaces.active, "region_3d", None) if area else None
        return region, rv3d or context.region_data

    def _mouse(self, context, event):
        region, _ = self._win(context)
        return np.array([event.mouse_x - region.x, event.mouse_y - region.y], float)

    def _obj(self):
        return bpy.data.objects.get(self._name)

    def _px(self, context, W):
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        from mathutils import Vector
        region, rv3d = self._win(context)
        out = []
        for P in np.asarray(W, float).reshape(-1, 3):
            q = location_3d_to_region_2d(region, rv3d, Vector(P))
            out.append((np.nan, np.nan) if q is None else (q[0], q[1]))
        return np.array(out, float)

    def _on_plane(self, context, mouse):
        """The world point under the mouse on the sketch's plane, or None."""
        from bpy_extras import view3d_utils
        region, rv3d = self._win(context)
        O, X, Y, N = frame(self._obj())
        o = np.array(view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse), float)
        d = np.array(view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse), float)
        den = float(d @ N)
        if abs(den) < 1e-12:
            return None
        return o + d * float((O - o) @ N) / den

    def _ui(self, context):
        return getattr(context.preferences.system, "ui_scale", 1.0) or 1.0

    # -- what is under the mouse ---------------------------------------------
    def _hover_at(self, context, event):
        from . import annotate
        obj = self._obj()
        region, _ = self._win(context)
        m = self._mouse(context, event)
        s = self._ui(context)
        pid = annotate.hit_at(region, m[0], m[1])
        if pid:
            k, p = annotate.pin_by_id(context.scene, pid)
            if p is not None and _pin_sketch(_pin_data(p)) is obj:
                return ("pin", pid)
        rid = glyph_at(region, m[0], m[1])
        if rid is not None:
            return ("glyph", rid)
        e = reading(obj)
        sk = e["sk"]
        if sk is None:
            return None
        M = sko.matrix(obj)
        inner = {p for c in sk.curves.values() if c["t"] == "spline" and c.get("cons") for p in c["p"][1:-1]}
        ids = sorted(({p for cid in sk.curves for p in sko._curve_points(sk, cid)} | {p for p in sk.held if p in sk.points}
                      | {c["c"] for c in sk.curves.values() if c["t"] in ROUND}
                      | {p for c in sk.curves.values() if c["t"] == "spline" for p in c["p"]}) - inner) + ["O"]
        if ids:
            px = self._px(context, _world(M, [sk.pos(p) for p in ids]))
            d = np.linalg.norm(px - m, axis=1)
            d[np.isnan(d)] = np.inf
            k = int(np.argmin(d))
            if d[k] <= POINT_PX * s:
                return ("point", ids[k])
        best = None
        L = _axis_len(e)
        lines = list(e["lines"].items()) + [("X", np.array([(-L, 0.0), (L, 0.0)])), ("Y", np.array([(0.0, -L), (0.0, L)]))]
        for cid, uv in lines:
            px = self._px(context, _world(M, uv))
            if np.isnan(px).any():
                continue
            a, b = px[:-1], px[1:]
            ab = b - a
            t = np.clip(((m - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
            dist = float(np.linalg.norm(a + t[:, None] * ab - m, axis=1).min())
            lim = CURVE_PX * s * (0.8 if cid in ("X", "Y") else 1.0)
            if dist <= lim and (best is None or dist < best[0] - (2.0 if cid in ("X", "Y") else 0.0)):
                best = (dist, cid)
        return ("curve", best[1]) if best else None

    # -- the hints -----------------------------------------------------------
    def _update(self, context, event=None):
        from . import hints
        obj = self._obj()
        if obj is None:
            return
        e = reading(obj)
        sk = e["sk"]
        state = [status(obj)[0]]
        ty = _tool["typing"]
        if ty is not None:
            state.append(f"{ty['label']} = {ty['buf']}|   (Enter: apply, Esc: leave)")
        elif self._drag is not None and self._drag["moved"]:
            state.append("dragging")
        elif _tool["picks"]:
            ok = applicable(sk, _tool["picks"]) if sk else []
            state.append(f"{len(_tool['picks'])} picked" + (": " + ", ".join(NAMES[k] for k in ok) if ok else ""))
        else:
            state.append("drag a point or curve; click to pick")
        ok = set(applicable(sk, _tool["picks"])) if sk and _tool["picks"] else set()
        rows = [("Relation", [hints.key(k, NAMES[v], on=(v in ok) if _tool["picks"] else None) for k, v in KEYS.items()]),
                ("Edit", [hints.key("LMB drag", "move"), hints.key("click", "pick / a glyph: remove it"),
                          hints.key("click", "a driving dimension: type its value"),
                          hints.key("Ctrl click", "dimension: driving / reference"),
                          hints.key("X", "remove the relation under the mouse"),
                          hints.key("R", "a free-form curve: free / rigid / scalable"),
                          hints.toggle("A", "relations from snaps", bool(getattr(obj.data, "nproto_sketch_auto", True))),
                          hints.key("Esc", "drop the picks / done")])]
        hints.show(context, f"Sketch · {obj.name}", state, rows,
                   [("MOUSE_LMB", "Drag / pick"), ("MOUSE_RMB", "Done"), ("EVENT_ESC", "Done")])
        _redraw()

    # -- start and end -------------------------------------------------------
    def invoke(self, context, event):
        if context.area is None or context.area.type != 'VIEW_3D':
            self.report({'WARNING'}, "Sketch: run it in a 3D View")
            return {'CANCELLED'}
        obj = current(context)
        if obj is None:
            self.report({'WARNING'}, "Select a constrained sketch first (Constrain makes one)")
            return {'CANCELLED'}
        try:
            sko.unit(obj)
            how = sko.sync(obj)
            if how == "edited":
                self.report({'WARNING'}, "Curves were added or removed by hand: Constrain reads them again")
                return {'CANCELLED'}
            prune(context.scene)
            sko.solve(obj)
        except SketchError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self._name = obj.name
        self._drag = None
        _tool.update(obj=obj.name, hover=None, picks=[], typing=None)
        context.window_manager.modal_handler_add(self)
        self._update(context, event)
        return {'RUNNING_MODAL'}

    def _end(self, context):
        from . import hints
        _tool.update(obj=None, hover=None, picks=[], typing=None)
        hints.clear(context)
        _redraw()

    # -- actions -------------------------------------------------------------
    def _say(self, obj):
        text, icon, alert = status(obj)
        rep = reading(obj)["rep"]
        if rep and (rep["conflicting"] or rep["unsolved"]) and rep["suggest"]:
            sk = reading(obj)["sk"]
            try:
                text += f": remove the marked {NAMES[sk.relation(rep['suggest'])['t']]}"
            except SketchError:
                pass
        return text

    def _relation(self, context, kind):
        obj = self._obj()
        try:
            rep, made = relate(obj, kind, _tool["picks"], _tool.get("at"))
        except SketchError as exc:
            self.report({'WARNING'}, str(exc))
            return
        _tool["picks"] = []
        bpy.ops.ed.undo_push(message=f"Sketch {NAMES[kind]}")
        self.report({'WARNING'} if not rep["ok"] or rep["redundant"] else {'INFO'}, f"{NAMES[kind]} · {self._say(obj)}")

    def _remove(self, context, rid):
        obj = self._obj()
        sk = reading(obj)["sk"]
        try:
            if isinstance(rid, tuple) and rid[0] == "ref":      # a reference: it goes, with the relations on it
                name = "the reference"
                sko.remove_reference(obj, rid[1])
                prune(context.scene)
            elif isinstance(rid, tuple):                # a curve's Rigid / Scalable mark
                name = MODE_NAMES[sk.curves[rid[1]].get("mode", "free")]
                set_mode(obj, rid[1], "free")
            else:
                name = NAMES[sk.relation(rid)["t"]]
                remove_relation(obj, rid)
        except (SketchError, KeyError) as exc:
            self.report({'WARNING'}, str(exc))
            return
        bpy.ops.ed.undo_push(message="Remove Sketch Relation")
        self.report({'INFO'}, f"Removed {name} · {self._say(obj)}")

    def _cycle_mode(self, context, event):
        """R: the picked (else hovered) free-form curve free -> rigid -> scalable."""
        obj = self._obj()
        sk = reading(obj)["sk"]
        h = _tool["hover"]
        cands = [i for t, i in _tool["picks"] if t == "curve"] or ([h[1]] if h and h[0] == "curve" else [])
        cands = [i for i in cands if i in sk.curves and sk.curves[i]["t"] == "spline"]
        if not cands:
            self.report({'INFO'}, "R: pick (or point at) a free-form curve to make it rigid or scalable")
            return
        try:
            for cid in cands:
                mode = MODES[(MODES.index(sk.curves[cid].get("mode", "free")) + 1) % len(MODES)]
                set_mode(obj, cid, mode)
        except SketchError as exc:
            self.report({'WARNING'}, str(exc))
            return
        _tool["picks"] = []
        bpy.ops.ed.undo_push(message="Sketch Curve Mode")
        self.report({'INFO'}, f"{MODE_NAMES[mode]} · {self._say(obj)}")

    def _press(self, context, event):
        from . import annotate
        h = self._hover_at(context, event)
        _tool["hover"] = h
        if h is None:
            _tool["picks"] = []
            return
        if h[0] == "pin":
            k, p = annotate.pin_by_id(context.scene, h[1])
            if p is None:
                return
            driving = drive_of(_pin_data(p)) is not None
            if event.ctrl:
                if driving:
                    unbind(context.scene, p)
                    self.report({'INFO'}, f"{p.label}: a reference dimension")
                else:
                    rid, why = bind(context.scene, p)
                    self.report({'INFO'} if rid is not None else {'WARNING'},
                                f"{p.label}: driving" if rid is not None else f"{p.label} stays a reference: {why}")
                bpy.ops.ed.undo_push(message="Sketch Dimension")
            elif driving:
                _tool["typing"] = {"pid": h[1], "buf": "", "label": p.label}
            else:
                self.report({'INFO'}, f"{p.label} is a reference dimension: Ctrl-click makes it drive")
            return
        if h[0] == "glyph":
            self._remove(context, h[1])
            return
        obj = self._obj()
        sk = reading(obj)["sk"]
        P = self._on_plane(context, self._mouse(context, event))
        d = {"what": h, "mouse": self._mouse(context, event), "moved": False, "P0": P}
        if h[0] == "curve" and h[1] in sk.curves and sk.curves[h[1]]["t"] in ("line", "spline"):
            M = sko.matrix(obj)
            d["ends"] = {p: _world(M, [sk.pos(p)])[0] for p in sk.curves[h[1]]["p"]}
        self._drag = d

    def _drag_move(self, context, event):
        d = self._drag
        m = self._mouse(context, event)
        if not d["moved"]:
            if float(np.linalg.norm(m - d["mouse"])) < 4.0 * self._ui(context):
                return
            d["moved"] = True
        t, i = d["what"]
        if i in ("O", "X", "Y"):
            return
        P = self._on_plane(context, m)
        if P is None:
            return
        obj = self._obj()
        try:
            if t == "point":
                sko.drag_quiet(obj, {i: P})
            elif "ends" in d and d["P0"] is not None:
                sko.drag_quiet(obj, {p: W + (P - d["P0"]) for p, W in d["ends"].items()})
            elif reading(obj)["sk"].curves[i]["t"] in ROUND:
                sk = reading(obj)["sk"]
                C = _world(sko.matrix(obj), [sk.pos(sk.curves[i]["c"])])[0]
                r = float(np.linalg.norm(P - C))
                if r > 0.0:
                    sko.drag_quiet(obj, None, {i: r})
        except SketchError as exc:
            self.report({'WARNING'}, str(exc))
            self._drag = None

    def _release(self, context, event):
        d, self._drag = self._drag, None
        if d is None:
            return
        if d["moved"]:
            refresh(context)                            # dimensions that follow what the drag changed
            bpy.ops.ed.undo_push(message="Drag Sketch")
            return
        if d["what"] in _tool["picks"]:
            _tool["picks"].remove(d["what"])
        else:
            if not event.shift and len(_tool["picks"]) >= 3:
                _tool["picks"] = []
            _tool["picks"].append(d["what"])
            if d.get("P0") is not None and self._obj() is not None:
                Mi = np.linalg.inv(sko.matrix(self._obj()))
                _tool.setdefault("at", {})[d["what"]] = tuple(float(x) for x in (Mi[:3, :3] @ np.asarray(d["P0"], float) + Mi[:3, 3])[:2])

    def _type(self, context, event):
        from . import annotate
        ty = _tool["typing"]
        if event.value != 'PRESS':
            return
        if event.type in {'RET', 'NUMPAD_ENTER'}:
            _tool["typing"] = None
            k, p = annotate.pin_by_id(context.scene, ty["pid"])
            if p is None or not ty["buf"].strip():
                return
            try:
                set_dim(context, p, ty["buf"])
            except (SketchError, ValueError) as exc:
                self.report({'WARNING'}, str(exc))
                return
            bpy.ops.ed.undo_push(message="Sketch Dimension")
            self.report({'INFO'}, f"{p.label} = {ty['buf'].strip()} · {self._say(self._obj())}")
        elif event.type in {'ESC', 'RIGHTMOUSE'}:
            _tool["typing"] = None
        elif event.type == 'BACK_SPACE':
            ty["buf"] = ty["buf"][:-1]
        elif event.unicode and event.unicode.isprintable():
            ty["buf"] += event.unicode

    def modal(self, context, event):
        from .drawtools import PASS_KEYS
        from .ops import PickMixin
        from . import hints
        obj = self._obj()
        if obj is None or current(context) is not obj:
            self._end(context)
            return {'CANCELLED'}
        if _tool["typing"] is not None:
            if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'TIMER'}:
                return {'PASS_THROUGH'} if event.type == 'INBETWEEN_MOUSEMOVE' else {'RUNNING_MODAL'}
            self._type(context, event)
            self._update(context, event)
            return {'RUNNING_MODAL'}
        if event.type in PASS_KEYS:
            return {'PASS_THROUGH'}
        if self._drag is None and event.type in {'LEFTMOUSE', 'RIGHTMOUSE', 'MOUSEMOVE'} \
                and not PickMixin._in_view(context, event):
            return {'PASS_THROUGH'}
        if hints.handle(event):
            return {'RUNNING_MODAL'}
        if event.type == 'MOUSEMOVE':
            if self._drag is not None:
                self._drag_move(context, event)
            else:
                _tool["hover"] = self._hover_at(context, event)
            self._update(context, event)
        elif event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            self._press(context, event)
            self._update(context, event)
        elif event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if self._drag is not None:
                self._drag_move(context, event)
            self._release(context, event)
            _tool["hover"] = self._hover_at(context, event)
            self._update(context, event)
        elif event.value == 'PRESS' and event.type in {'X', 'DEL'}:
            h = self._hover_at(context, event)
            if h and h[0] == "glyph":
                self._remove(context, h[1])
            self._update(context, event)
        elif event.value == 'PRESS' and event.type == 'A' and not _tool["picks"] and not event.ctrl:
            obj.data.nproto_sketch_auto = not obj.data.nproto_sketch_auto
            self._update(context, event)
        elif event.value == 'PRESS' and event.type == 'R' and not (event.ctrl or event.alt or event.oskey):
            self._cycle_mode(context, event)
            self._update(context, event)
        elif event.value == 'PRESS' and event.type in KEYS and not (event.ctrl or event.alt or event.oskey):
            if _tool["picks"]:
                self._relation(context, KEYS[event.type])
            self._update(context, event)
        elif event.value == 'PRESS' and event.type in {'ESC', 'RIGHTMOUSE', 'RET', 'NUMPAD_ENTER'}:
            if self._drag is not None:
                self._drag = None
            elif _tool["picks"] and event.type == 'ESC':
                _tool["picks"] = []
                self._update(context, event)
                return {'RUNNING_MODAL'}
            self._end(context)
            return {'FINISHED'}
        return {'RUNNING_MODAL'}


# --------------------------------------------------------------------------
# The panel
# --------------------------------------------------------------------------

class VIEW3D_PT_nproto_sketch(bpy.types.Panel):
    """Constrained Sketch: relations and driving dimensions on planar curves"""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "NURBS Proto"
    bl_label = "Constrained Sketch"
    bl_order = 8
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        from . import annotate
        lay = self.layout
        obj = current(context)
        ed = editing(context)
        if ed is not None:
            text, icon, alert = status(ed)
            row = lay.row()
            row.alert = alert
            row.label(text=text, icon=icon)
            lay.prop(ed.data, "nproto_sketch_live")
            if not reading(ed)["step"]:
                col = lay.column(align=True)
                col.label(text="Points were added or removed:")
                col.label(text="Constrain (Object Mode) reads it again")
            return
        lay.operator("nproto.sketch_constrain", text="Constrain", icon='CON_KINEMATIC', depress=obj is not None)
        if obj is None:
            col = lay.column(align=True)
            col.label(text="Select planar curves, or nothing")
            col.label(text="for a sketch on the work plane")
            return
        text, icon, alert = status(obj)
        row = lay.row()
        row.alert = alert
        row.label(text=text, icon=icon)
        e = reading(obj)
        if not e["step"]:
            lay.label(text="Curves were edited: Constrain reads them again")
            return
        lay.prop(obj.data, "nproto_sketch_auto")
        lay.prop(obj.data, "nproto_sketch_live")
        col = lay.column(align=True)
        col.operator("nproto.sketch_edit", text="Relations / Drag", icon='RESTRICT_SELECT_OFF')
        col.operator("nproto.draw_line", text="Draw Line", icon='IPO_LINEAR')
        col.operator("nproto.sketch_reference", text="Reference", icon='LINKED')
        col.operator("nproto.sketch_solve", icon='FILE_REFRESH')
        if sum(1 for o in context.selected_objects if sko.is_sketch(o)) >= 2:
            col.operator("nproto.sketch_solve_together", icon='LINKED')
        row = lay.row(align=True)
        row.operator("nproto.annotate", text="Linear").kind = 'LINEAR'
        row.operator("nproto.annotate", text="Radius").kind = 'RADIUS'
        row.operator("nproto.annotate", text="Angle").kind = 'ANGLE'
        sk, rep = e["sk"], e["rep"]
        dims = [(p, _pin_data(p)) for p in _pins(context.scene)]
        dims = [(p, d) for p, d in dims if _pin_sketch(d) is obj and d.get("kind") in ("linear", "radius", "angle", "length")]
        if dims:
            box = lay.box()
            box.label(text="Dimensions")
            for p, d in dims:
                row = box.row(align=True)
                driving = drive_of(d) is not None
                row.operator("nproto.sketch_dim_drive", text="", depress=driving,
                             icon='DRIVER' if driving else 'DRIVER_DISTANCE').pin = d.get("id", "")
                sub = row.row(align=True)
                sub.enabled = driving
                expr = expression_of(d)
                bad = EXPR_BAD.get((obj.name, (d.get("drive") or {}).get("rid")))
                sub.alert = bool(bad)
                sub.operator("nproto.sketch_dim_value", text=f"{p.label}   {annotate.pin_text(context, p)[0]}"
                             + (f"   = {expr}" if expr else "") + (f"   ({bad})" if bad else "")).pin = d.get("id", "")
        if rep is not None and rep["problems"] and sk is not None:
            box = lay.box()
            box.label(text="To remove", icon='ERROR')
            for pr in rep["problems"][:8]:
                rel = next((r for r in sk.relations if r["id"] == pr["relation"]), None)
                if rel is None:
                    continue
                row = box.row(align=True)
                row.label(text=f"{NAMES.get(rel['t'], rel['t'])} ({pr['kind']})")
                row.operator("nproto.sketch_remove_relation", text="", icon='X').rid = rel["id"]


classes = (NPROTO_OT_sketch_constrain, NPROTO_OT_sketch_edit, NPROTO_OT_sketch_reference, NPROTO_OT_sketch_dim_value, NPROTO_OT_sketch_dim_drive,
           NPROTO_OT_sketch_remove_relation, NPROTO_OT_sketch_solve, NPROTO_OT_sketch_solve_together,
           VIEW3D_PT_nproto_sketch)


def register():
    bpy.types.Curve.nproto_sketch_auto = bpy.props.BoolProperty(
        name="Relations from Snaps", default=True,
        description="Keep the relations the drawing tools' snaps make in this sketch (end on end, on a curve, "
                    "midpoint, horizontal, vertical, perpendicular, tangent, parallel); off: only the ends you "
                    "join stay joined")
    bpy.types.Curve.nproto_sketch_live = bpy.props.BoolProperty(
        name="Solve While Editing", default=True,
        description="In Edit Mode the sketch follows the points you move: its relations and dimensions hold "
                    "while you drag (G, the gizmo, typed values). Off: points move freely, and the sketch "
                    "follows them at the next sketch action")
    if _on_depsgraph not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)


def unregister():
    if _on_depsgraph in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph)
    if hasattr(bpy.types.Curve, "nproto_sketch_live"):
        del bpy.types.Curve.nproto_sketch_live
    if hasattr(bpy.types.Curve, "nproto_sketch_auto"):
        del bpy.types.Curve.nproto_sketch_auto
