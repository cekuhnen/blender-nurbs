"""Re-pick: set again the edges / faces a history step works on.

A step finds what it was picked on by points stored in the object's local
space (an edge fillet: its edges' midpoints; Push / Pull: a point and the
normal of each face). When an earlier step changes the shape a lot, a stored
point can end up nearer to another edge or face, and the step quietly takes
that one -- the rebuild "loses" the pick.

Re-pick in an open step (History panel) shows the body as it is just before
that step -- a stand-in object holding that geometry, the body itself hidden
meanwhile -- in Edge or Face mode with what the step takes now picked. Click
(Shift+click adds or removes) as in Face / Edge mode; Enter or Apply stores the
new picks in the step and rebuilds; Esc or Cancel leaves the step as it was.

Rebuilds note how every stored pick matched (kernel worker _pick_stat): a step
whose pick landed far from what it took, or hardly nearer to it than to
another edge / face, is marked in the History panel (steps.doubtful_steps).
"""

import json

import bpy
import numpy as np
from bpy.props import IntProperty, StringProperty
from mathutils import Matrix, Vector

from . import features, geom, hints, steps, store, subsel

PROP_OF = "nproto_repick_of"     # on the stand-in: the name of the body whose step is re-picked

# op -> (kind, what one pick is called); merge_faces / remove_fillets only when picked (mode PICKED)
OPS = {"edge_fillet": ("EDGE", "edge"), "merge_faces": ("EDGE", "edge"),
       "push_pull": ("FACE", "face"), "rotate_face": ("FACE", "face"), "move_face": ("FACE", "face"),
       "replace_face": ("FACE", "face"), "shell": ("FACE", "face"), "remove_faces": ("FACE", "face"),
       "remove_fillets": ("FACE", "face"), "face_cvs": ("FACE", "face")}

SESSION = {}      # the running re-pick: obj, temp, index, kind, op, hidden, mode, selected, active, found


def _pts_key(op):
    return {"edge_fillet": "mids_local", "merge_faces": "edges_local", "face_cvs": "face_local"}.get(op, "faces_local")


def stored_points(op, p):
    """The step's stored picks (local points)."""
    v = p.get(_pts_key(op)) or []
    return [v] if op == "face_cvs" and v else list(v)


def can_repick(e):
    """Has this step picks that can be set again?"""
    op, p = e["op"], e["params"]
    if op not in OPS:
        return False
    if op in ("merge_faces", "remove_fillets") and p.get("mode") != "PICKED":
        return False
    return bool(stored_points(op, p))


def pick_noun(e):
    n = len(stored_points(e["op"], e["params"]))
    noun = OPS[e["op"]][1]
    return f"{n} {noun}{'s' if n != 1 else ''}"


def active():
    s = SESSION
    return bool(s) and bpy.data.objects.get(s.get("temp", "")) is not None \
        and bpy.data.objects.get(s.get("obj", "")) is not None


# --------------------------------------------------------------------------
# the geometry before a step, and what its picks mean in it
# --------------------------------------------------------------------------

def _plain(v):
    """An ID property as plain Python (groups as dicts, arrays as lists)."""
    return v.to_dict() if hasattr(v, "to_dict") else v.to_list() if hasattr(v, "to_list") else v


def text_before(obj, k):
    """Brep text of obj (local) as it is just before stack step k: its base and
    steps 0 .. k-1 (muted ones skipped). What the steps note on the object
    while they run (fillet faces, Class-A info) is put back afterwards."""
    entries = features.stack(obj)
    text = features.base_text(obj)
    if text is None:
        raise RuntimeError(f"{obj.name} has no B-rep to start from")
    keep = {key: _plain(obj[key]) for key in obj.keys() if key.startswith("nproto_")}
    reps = {key: repr(v) for key, v in keep.items()}
    steps.REBUILD_BASE[0] = text
    try:
        for e in entries[:k]:
            if not e["params"].get("_off"):
                text = steps.APPLY[e["op"]](obj, text, e["inputs"], e["params"])
    finally:
        steps.REBUILD_BASE[0] = None
        for key in [key for key in obj.keys() if key.startswith("nproto_") and key not in keep]:
            del obj[key]
        for key, v in keep.items():
            now = obj.get(key)
            if now is None or repr(_plain(now)) != reps[key]:
                try:
                    obj[key] = v
                except (TypeError, ValueError) as exc:
                    print(f"NURBS re-pick: {obj.name}[{key}] not put back: {exc}")
    return text


def _size(b):
    lo, hi = (np.array(v, float) for v in b.bounding_box())
    return float(np.linalg.norm(hi - lo)) or 1.0


def _dist_poly(P, q):
    return subsel._dist_poly(P, q) if P is not None and len(P) > 1 else np.inf


def resolve(temp, e, rims=()):
    """What step e's stored picks take in temp's geometry (the body before the
    step), as the rebuild finds them: [(index or None, nearest, next) / size].
    rims: an edge fillet's whole rims (steps.picked_rims); their edges may be
    more or fewer than the picks."""
    op, p = e["op"], e["params"]
    pts = stored_points(op, p)
    b = store.get_brep(temp)
    size = _size(b)
    out = []
    if OPS[op][0] == "EDGE":
        polys = subsel._edge_polys(temp)
        pool = store.shared_edges(temp) if op == "edge_fillet" else range(len(polys))
        pool = [i for i in pool if i < len(polys) and polys[i] is not None]
        mids = {i: np.array(_edge_mid_local(temp, i)) for i in pool} if op == "edge_fillet" else {}
        for q in pts:
            q = np.asarray(q, float)
            ds = {i: _dist_poly(polys[i], q) for i in pool}
            if not ds:
                out.append((None, np.inf, np.inf))
                continue
            # the edge the rebuild takes: the nearest edge; equally near ones (where they meet) an
            # edge fillet's worker takes by the nearer middle (worker._EdgeMatch)
            i = min(ds, key=ds.get)
            if mids:
                near = [k for k, v in ds.items() if v <= ds[i] + 1e-5 * size]
                i = min(near, key=lambda k: float(np.linalg.norm(mids[k] - q)))
            rest = [v for k, v in ds.items() if k != i]
            out.append((i, ds[i] / size, (min(rest) if rest else np.inf) / size))
        if rims and out and all(i is not None for i, _, _ in out):
            from .kernel import rimpick
            took, far = [i for i, _, _ in out], [[d1, d2] for _, d1, d2 in out]
            ids = rimpick.follow(store._k()[0], b, b.edges(), rims, took, far, size)
            off = {i: far[n] for n, i in enumerate(took)}
            of_rim = next((far[n] for r in rims for n in r["picks"] if n < len(far)), [0.0, np.inf])
            out = [(i, *off.get(i, of_rim)) for i in ids]
        return out
    faces = b.faces()
    normals = p.get("normals_local") or ([p["normal_local"]] if p.get("normal_local") else None)
    flats = p.get("flat")
    flats = [flats] if isinstance(flats, bool) else (flats or [])
    for n, q in enumerate(pts):
        q = tuple(float(x) for x in q)
        dist = [f.closest_point(q)[1] for f in faces]
        pool = list(range(len(faces)))
        want = normals[n] if normals and n < len(normals) else None
        if want is not None and (flats[n] if n < len(flats) else False):
            same = [k for k in pool if _flat_facing(faces[k], want)]
            pool = same or pool
        ds = sorted((dist[k], k) for k in pool)
        if not ds:
            out.append((None, np.inf, np.inf))
            continue
        out.append((ds[0][1], ds[0][0] / size, (ds[1][0] if len(ds) > 1 else np.inf) / size))
    return out


def _face_normal_local(f):
    from .pushpull import _uvxy
    sm, _ = store._k()
    ip = f.interior_point()
    q = np.array([ip.x, ip.y, ip.z] if hasattr(ip, "x") else ip, float)
    _, uvs, _ = sm.surface_closest_point(f.surface(), tuple(map(float, q)))
    return np.array(f.outward_normal_at_uv(*_uvxy(uvs[0])), float)


def _flat_facing(f, want):
    try:
        if not f.surface().is_planar():
            return False
        n = _face_normal_local(f)
        n /= np.linalg.norm(n) or 1.0
        w = np.asarray(want, float)
        return float(n @ (w / (np.linalg.norm(w) or 1.0))) > 0.9999
    except Exception:
        return False


# --------------------------------------------------------------------------
# new picks -> step parameters
# --------------------------------------------------------------------------

def _edge_mid_local(temp, i):
    e = store.get_brep(temp).edges()[i]
    t0, t1 = e.parameter_range()
    try:
        p = e.point_at(0.5 * (t0 + t1))
    except Exception:
        c = e.curve()
        a, b = c.parameter_range()
        p = c.evaluate(0.5 * (a + b))
    return [float(x) for x in p]


def new_params(temp, e, idx):
    """Step e's parameters with its picks set to temp's edges / faces idx (temp
    holds the body before the step, under the body's own matrix). -> (params,
    [notes]); raises ValueError when the picks can't be used."""
    op = e["op"]
    p = json.loads(json.dumps(e["params"]))
    notes = []
    if not idx:
        raise ValueError(f"pick at least one {OPS[op][1]}")
    if op == "edge_fillet":
        shared = set(store.shared_edges(temp))
        ok = [i for i in idx if i in shared]
        if not ok:
            raise ValueError("none of the picked edges lies between two faces")
        if len(ok) < len(idx):
            notes.append(f"{len(idx) - len(ok)} open edge(s) left out (only edges between two faces round off)")
        p["mids_local"] = [_edge_mid_local(temp, i) for i in ok]
        return p, notes
    if op == "merge_faces":
        from .removeedges import edge_point
        p["edges_local"] = [q for q in (edge_point(temp, i) for i in idx) if q is not None]
        return p, notes
    from .pushpull import face_frame
    if op == "face_cvs":
        if len(idx) != 1:
            raise ValueError("Face CVs works on one face: pick exactly one")
        fp, _, nw, flat = face_frame(temp, idx[0])
        M3 = geom.world_matrix(temp).to_3x3()
        p["face_local"] = [float(x) for x in fp]
        p["normal_local"] = [float(x) for x in (M3.transposed() @ Vector(nw)).normalized()]
        p["flat"] = bool(flat)
        return p, notes
    frames = [face_frame(temp, i) for i in idx]
    p["faces_local"] = [[float(x) for x in f[0]] for f in frames]
    if op in ("push_pull", "rotate_face", "replace_face"):
        M3 = geom.world_matrix(temp).to_3x3()
        p["normals_local"] = [[float(x) for x in (M3.transposed() @ Vector(f[2])).normalized()] for f in frames]
        p["flat"] = [bool(f[3]) for f in frames]
    if op == "rotate_face":
        from .pushpull import hinge_on_face
        M = geom.world_matrix(temp)
        O = np.array(M @ Vector(p["axis_point_local"]), float)
        z = np.array((M.to_3x3() @ Vector(p["axis_dir_local"])).normalized(), float)
        p["hinge_on_face"] = [hinge_on_face(temp, i, O, z) for i in idx]
    return p, notes


# --------------------------------------------------------------------------
# the session
# --------------------------------------------------------------------------

def _view():
    return getattr(bpy.context.window_manager, "nproto_view", None)


def _set_mode(m):
    v = _view()
    if v is not None:
        try:
            v.sel_mode = set(m)
        except Exception as exc:
            print("NURBS re-pick: mode", exc)


def start(context, obj, k):
    """Show obj as it is before step k for picking. -> the stand-in object."""
    if active():
        cancel(context)
    entries = features.stack(obj)
    if not 0 <= k < len(entries):
        raise ValueError("no such step")
    e = entries[k]
    if not can_repick(e):
        raise ValueError(f"step {k + 1} has no edges or faces to pick again")
    kind = OPS[e["op"]][0]
    text = text_before(obj, k)
    me = bpy.data.meshes.new(f"{obj.name} (re-pick)")
    temp = bpy.data.objects.new(me.name, me)
    colls = list(obj.users_collection) or [context.scene.collection]
    colls[0].objects.link(temp)
    temp.matrix_world = obj.matrix_world.copy()
    try:
        store.set_geometry_text(temp, text, context, keep_untrimmed=False)
    except Exception:
        bpy.data.objects.remove(temp, do_unlink=True)
        bpy.data.meshes.remove(me)
        raise
    for m in getattr(obj.data, "materials", []):
        me.materials.append(m)
    temp[PROP_OF] = obj.name
    rims = steps.picked_rims(obj, e["params"]["mids_local"]) if e["op"] == "edge_fillet" else ()
    found = resolve(temp, e, rims)
    v = _view()
    SESSION.clear()
    SESSION.update(obj=obj.name, temp=temp.name, index=k, kind=kind, op=e["op"], hidden=obj.hide_get(),
                   mode=set(v.sel_mode) if v is not None else {"BODY"},
                   selected=[o.name for o in context.selected_objects],
                   active=context.view_layer.objects.active.name if context.view_layer.objects.active else None,
                   found=found, n_stored=len(found))
    try:
        obj.hide_set(True)
    except RuntimeError:              # (not in this view layer: nothing to hide)
        pass
    _set_mode({kind})
    for o in context.selected_objects:
        o.select_set(False)
    temp.select_set(True)
    context.view_layer.objects.active = temp
    subsel.set_picks(temp, kind, [i for i, _, _ in found if i is not None])
    return temp


def picked():
    """The stand-in's edges / faces picked now."""
    temp = bpy.data.objects.get(SESSION.get("temp", ""))
    if temp is None:
        return []
    temp.select_set(True)            # (a click on nothing deselects it: its picks still count here)
    return list(subsel.picks(temp, SESSION["kind"]))


def _end(context):
    """Remove the stand-in, show the body again and put selection and mode back."""
    s = dict(SESSION)
    SESSION.clear()
    temp = bpy.data.objects.get(s.get("temp", ""))
    if temp is not None:
        me = temp.data
        bpy.data.objects.remove(temp, do_unlink=True)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)
    _set_mode(s.get("mode") or {"BODY"})
    obj = bpy.data.objects.get(s.get("obj", ""))
    for o in context.selected_objects:
        o.select_set(False)
    if obj is not None:
        try:
            obj.hide_set(bool(s.get("hidden")))
            obj.select_set(True)
        except RuntimeError:
            pass
        context.view_layer.objects.active = obj
    try:
        hints.clear(context)
    except Exception:
        pass
    _redraw(context)
    return obj, s


def cancel(context):
    _end(context)


def apply(context):
    """Store the picks in the step and rebuild. -> (ok, message)."""
    if not active():
        _end(context)
        return False, "nothing is being re-picked"
    temp = bpy.data.objects[SESSION["temp"]]
    obj = bpy.data.objects[SESSION["obj"]]
    k = SESSION["index"]
    raw = json.loads(obj[features.PROP_STACK])
    e = {"op": raw[k]["op"], "params": raw[k]["params"]}
    try:
        p, notes = new_params(temp, e, picked())
    except ValueError as exc:
        return False, str(exc)
    _end(context)
    raw[k]["params"] = p
    obj[features.PROP_STACK] = json.dumps(raw)
    from .history_ui import _rebuild
    err = _rebuild(obj, context)
    pg = getattr(obj, "nproto_step", None)
    if pg is not None and pg.index == k:
        pg.error = err or ""
    if err:
        return False, f"picks stored; the rebuild failed: {err}"
    n = len(stored_points(e["op"], p))
    msg = f"{obj.name} step {k + 1}: {n} {OPS[e['op']][1]}{'s' if n != 1 else ''} picked"
    return True, msg + ("" if not notes else " · " + "; ".join(notes))


def _redraw(context):
    for w in context.window_manager.windows:
        for a in w.screen.areas:
            if a.type in ('VIEW_3D', 'PROPERTIES'):
                a.tag_redraw()


def status_lines():
    """(picked now, [what the stored picks found]) for the panel / hints."""
    kind, noun = SESSION["kind"], OPS[SESSION["op"]][1]
    n = len(picked())
    found = SESSION.get("found") or []
    lost = sum(1 for i, _, _ in found if i is None)
    doubt = sum(1 for i, d1, d2 in found if i is not None and steps.doubtful([(d1, d2)]))
    head = f"{n} {noun}{'s' if n != 1 else ''} picked"
    notes = []
    if doubt:
        notes.append(f"{doubt} of {len(found)} picks were off: check them")
    if lost:
        notes.append(f"{lost} of {len(found)} picks found nothing")
    return head, notes


def draw_panel(layout, context):
    """The Active Object panel while re-picking."""
    obj = bpy.data.objects.get(SESSION["obj"])
    e = features.stack(obj)[SESSION["index"]]
    from .history_ui import step_label
    box = layout.box()
    box.label(text=f"Re-pick {SESSION['index'] + 1}. {step_label(e).partition(' · ')[0]}",
              icon='RESTRICT_SELECT_OFF')
    head, notes = status_lines()
    col = box.column(align=True)
    col.label(text=head, icon='EDGESEL' if SESSION["kind"] == "EDGE" else 'FACESEL')
    for t in notes:
        r = col.row()
        r.alert = True
        r.label(text=t, icon='ERROR')
    col.label(text="As before this step", icon='INFO')
    col.label(text="Shift+click adds / removes", icon='BLANK1')
    row = box.row(align=True)
    row.operator("nproto.repick_finish", text="Apply", icon='CHECKMARK').apply = True
    row.operator("nproto.repick_finish", text="Cancel", icon='X').apply = False


def _hints(context):
    head, notes = status_lines()
    hints.show(context, "Re-pick", [head] + notes[:1],
               [("Pick", [hints.key("LMB", "pick"), hints.key("Shift+LMB", "add / remove"),
                          hints.key("Enter", "apply"), hints.key("Esc", "cancel")])],
               [("MOUSE_LMB", "Pick"), ("EVENT_RETURN", "Apply"), ("EVENT_ESC", "Cancel")])


def _hints_now():
    """The hint line again with the picks as they are now (from a timer: the 3D view's area)."""
    if not active():
        return
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == 'VIEW_3D':
                with bpy.context.temp_override(window=w, area=a):
                    _hints(bpy.context)
                a.tag_redraw()
                return


class NPROTO_OT_repick_step(bpy.types.Operator):
    """Pick again the edges or faces this step works on: the body is shown as it
    is before the step, with what the step takes now picked. Enter applies, Esc
    cancels"""
    bl_idname = "nproto.repick_step"
    bl_label = "Re-pick"
    bl_options = {'UNDO'}

    name: StringProperty()
    index: IntProperty()

    def _start(self, context):
        obj = bpy.data.objects.get(self.name) or context.view_layer.objects.active
        if obj is None:
            return False
        try:
            start(context, obj, self.index)
        except (ValueError, RuntimeError) as exc:
            self.report({'ERROR'}, f"Re-pick: {exc}")
            return False
        except Exception as exc:
            self.report({'ERROR'}, f"Re-pick: the body before step {self.index + 1} could not be built: {exc}")
            return False
        return True

    def execute(self, context):
        return {'FINISHED'} if self._start(context) else {'CANCELLED'}

    def invoke(self, context, event):
        if not self._start(context):
            return {'CANCELLED'}
        self._temp = SESSION["temp"]
        context.window_manager.modal_handler_add(self)
        _hints(context)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if SESSION.get("temp") != self._temp:          # applied / cancelled from the panel
            return {'CANCELLED', 'PASS_THROUGH'}
        if not active():                                # the stand-in or the body went (undo, delete)
            _end(context)
            return {'CANCELLED', 'PASS_THROUGH'}
        if hints.handle(event):
            return {'RUNNING_MODAL'}
        if event.value == 'PRESS' and event.type in ('RET', 'NUMPAD_ENTER'):
            ok, msg = apply(context)
            self.report({'INFO'} if ok else {'WARNING'}, msg)
            if ok or not active():
                return {'FINISHED'}
            _hints(context)
            return {'RUNNING_MODAL'}
        if event.value == 'PRESS' and event.type == 'ESC':
            cancel(context)
            return {'CANCELLED'}
        if event.value == 'PRESS' and event.type == 'Z' and (event.ctrl or event.oskey):
            self.report({'INFO'}, "Re-pick: Shift+click takes a pick back; Esc cancels")
            return {'RUNNING_MODAL'}
        if event.type == 'MOUSEMOVE' or (event.type == 'LEFTMOUSE' and event.value in ('RELEASE', 'CLICK')):
            # (the picker takes a click after the release, maybe after this: the next move shows it too)
            bpy.app.timers.register(lambda: (_hints_now(), None)[1], first_interval=0.05)
        return {'PASS_THROUGH'}


class NPROTO_OT_repick_finish(bpy.types.Operator):
    """Apply: store the picks in the step and rebuild. Cancel: leave the step as it was"""
    bl_idname = "nproto.repick_finish"
    bl_label = "Finish Re-pick"
    bl_options = {'UNDO'}

    apply: bpy.props.BoolProperty(default=True)

    def execute(self, context):
        if not self.apply:
            cancel(context)
            return {'CANCELLED'}
        ok, msg = apply(context)
        self.report({'INFO'} if ok else {'WARNING'}, msg)
        return {'FINISHED'} if ok or not active() else {'CANCELLED'}


def flush_file():
    """A file was loaded: no session, and a stand-in saved with it goes (its body shown again)."""
    SESSION.clear()
    for o in [o for o in bpy.data.objects if PROP_OF in o]:
        src = bpy.data.objects.get(str(o[PROP_OF]))
        me = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)
        if src is not None:
            try:
                src.hide_set(False)
            except RuntimeError:
                pass


classes = (NPROTO_OT_repick_step, NPROTO_OT_repick_finish)

