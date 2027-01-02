"""How finely each body's display mesh is made: its own Mesh Detail, or by its size on screen (Detail by Zoom).

Mesh Detail is a setting of the object (Object.nproto_mesh): Auto, Coarse / Medium / Fine (the three Display Quality
presets, whatever the scene's is) or Custom. An Auto body seen small gets a coarser mesh, one that fills the view a
finer one: four levels (level_settings) by the pixels its box spans in the nearest 3D view, looked at again once the
view has stood still for STILL. A body out of view keeps what it has.

What a mesh was made with is noted on the mesh datablock (store.note_settings), so undo brings both back together and
a scan only has to compare that with what is wanted. Meshes that take a while are made in worker processes, the largest
on screen first, and swapped in from a timer (the kernel holds Python's lock: a thread would freeze Blender as well);
they are kept (_cache) for the way back. With nothing else to do the full ones a save needs are made too (_spare).
Saving, rendering and Blender's own export dialogs get the full mesh, the one
store.body_settings asks for. In a background Blender nothing here runs by itself: meshes are full.

The B-rep never changes here, only the mesh that shows it."""

import collections
import json
import os
import shutil
import tempfile
import threading
import time

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import EnumProperty, FloatProperty

from . import jobs, store

FAR, COARSE, OWN, CLOSE = range(4)
STEPS = (250.0, 700.0, 1600.0)  # pixels a body's box spans from which the next level is used: then a mesh is off by
                                # about a pixel (measured on nine models; two at worst)
KEEP = 0.7              # a finer level is kept down to this share of its step (no flicker between two)
FAR_MIN = (20.0, 12.0, 0.25)    # angle, edge angle, max edge of FAR. Not the chord height: see store.draft_settings
MANY_TRIS = 4e6         # a body that would get more triangles than this from nearby keeps its own level
STILL = 0.3             # s without a change of the view or the scene before a scan
TICK = 0.05
BUDGET = 0.03           # s a timer call spends on swapping meshes
HERE = 0.03             # a mesh known to take less than this (s) is made right here
MAX_WORKERS = 4
AHEAD = 2               # bodies sent to a worker at once
TIMEOUT = 300.0         # s for one body
RETIRE = 15.0           # s without work after which the workers end
MEMORY = 256 * 1024 * 1024      # bytes of meshes kept

PRESETS = {"COARSE": "FAST", "MEDIUM": "MEDIUM", "FINE": "FINE"}        # ui.DISPLAY_QUALITY
VALUES = ("chord_tolerance", "angle_tolerance", "edge_angle_tolerance", "max_edge_rel")     # as store.scene_settings
_PICKERS = {"NPROTO_OT_subsel_picker", "NPROTO_OT_curve_picker"}        # always running: no tool in use

_level = {}             # session_uid -> the level it was last given
_held = {}              # session_uid -> its level when it got the full mesh for a save: kept until the level changes
_must = set()           # session_uids to bring to what is wanted now, seen or not
_want = {}              # session_uid -> (name, B-rep revision, settings), in the order to do
_ids = {}               # session_uid -> (revision, what its B-rep text is known by)
_cache = collections.OrderedDict()      # (text id, settings) -> mesh entry (store.kernel_mesh), the longest unused first
_failed = set()         # cache keys the kernel crashed on
_views = {}             # region -> its view when last drawn
_run = {"servers": [], "dir": None, "n": 0, "changed": 0.0, "moved": 0.0, "scan": False, "idle": 0.0, "export": None,
        "own": False}
COARSE_START = [False]  # an import is running: new bodies start FAR


# -- what is wanted ------------------------------------------------------------

def zooming(context=None):
    """Is Detail by Zoom at work? (Not in a background Blender.)"""
    if bpy.app.background:
        return False
    s = getattr((context or bpy.context).scene, "nproto_settings", None)
    return s is not None and s.zoom_detail


def _finer(a, b):
    """The finer of two settings, value by value (a max edge of 0 is no limit)."""
    edge = min((x for x in (a[3], b[3]) if x > 0.0), default=0.0)
    return min(a[0], b[0]), min(a[1], b[1]), min(a[2], b[2]), edge


def level_settings(level, full, scene=None):
    """The tolerances of a level for a body whose full mesh has `full`. scene: the scene's own."""
    if level == FAR:
        return full[0], max(full[1], FAR_MIN[0]), max(full[2], FAR_MIN[1]), full[3] and max(full[3], FAR_MIN[2])
    if level == COARSE:
        return store.draft_settings(*full)
    own = _finer(full, scene or store.scene_settings())     # (a small part of a large model, from near: its own size)
    if level == OWN:
        return own
    from .ui import DISPLAY_QUALITY
    return _finer(own, tuple(DISPLAY_QUALITY["FINE"][k] for k in VALUES))


def pick_level(px, before=None):
    level = sum(px >= s for s in STEPS)
    if before is not None and level < before:
        level = max(level, min(before, sum(px >= KEEP * s for s in STEPS)))
    return level


def same(a, b):
    return a is not None and b is not None and all(abs(x - y) <= 1e-5 * max(abs(x), abs(y)) for x, y in zip(a, b))


def coarser(a, b):
    """Is a mesh made with a coarser than one made with b in any way?"""
    big = lambda s: s[:3] + (s[3] or 1e9,)
    return any(x > y * (1.0 + 1e-5) for x, y in zip(big(tuple(a)), big(tuple(b))))


def _custom_data(obj):
    """Does obj's mesh hold something made by hand that a new mesh would lose?"""
    me = obj.data
    return bool(me.uv_layers or me.color_attributes or obj.vertex_groups or me.shape_keys or len(me.materials) > 1) \
        and "nproto_tex" not in obj.keys()


def _auto(obj):
    g = getattr(obj, "nproto_mesh", None)
    return (g is None or g.detail == 'AUTO') and not obj.modifiers and "nproto_tex" not in obj.keys() \
        and not _custom_data(obj)


def _view_settings(obj, full):
    """store.VIEW_SETTINGS: a rebuilt body that is small on screen gets its coarser mesh at once."""
    if not zooming() or not _auto(obj):
        return None
    level = FAR if COARSE_START[0] else _level.get(obj.session_uid)
    return level_settings(level, full) if level in (FAR, COARSE) else None


def import_settings(obj, context=None):
    """What a body being imported is meshed with first."""
    full = store.body_settings(obj, context)
    return level_settings(FAR, full) if zooming(context) and _auto(obj) else full


# -- the views -----------------------------------------------------------------

def _regions(win):
    for area in win.screen.areas:
        if area.type == 'VIEW_3D':
            for region in area.regions:
                r3 = region.data if region.type == 'WINDOW' else None
                if isinstance(r3, bpy.types.RegionView3D):
                    yield region, r3


def spans(lo, hi, window_matrix, view_matrix, height):
    """Pixels the world boxes lo, hi (n, 3) span in a view at their nearest point; 0 for one out of view."""
    W, V = np.array(window_matrix, float), np.array(view_matrix, float)
    size = np.linalg.norm(hi - lo, axis=1)
    C = np.c_[0.5 * (lo + hi), np.ones(len(lo))]
    clip = C @ (W @ V).T
    r = 0.5 * size
    per_unit = abs(W[1, 1]) * 0.5 * height
    if abs(W[3, 2]) > 0.5:                      # perspective
        eye = np.linalg.inv(V)[:3, 3]
        gap = np.linalg.norm(np.maximum(np.maximum(lo - eye, eye - hi), 0.0), axis=1)
        px = size * per_unit / np.maximum(gap, 1e-9 + 1e-6 * size)
        slack = [clip[:, 3] + r * np.hypot(W[k, k], 1.0) for k in (0, 1)]
        seen = clip[:, 3] + r > 0.0
    else:
        px = size * per_unit
        slack = [1.0 + r * abs(W[k, k]) for k in (0, 1)]
        seen = np.ones(len(lo), bool)
    for k in (0, 1):
        seen &= np.abs(clip[:, k]) <= slack[k]
    return np.where(seen, px, 0.0)


def _on_screen():
    """{object: the pixels it spans in the view that shows it largest} of the visible NURBS bodies."""
    out, boxes = {}, {}
    for win in bpy.context.window_manager.windows:
        views = list(_regions(win))
        if not views:
            continue
        objs = [o for o in win.view_layer.objects if o.type == 'MESH' and store.is_nurbs(o)
                and o.visible_get(view_layer=win.view_layer)]
        if not objs:
            continue
        for o in objs:
            if o not in boxes:
                M = np.array(o.matrix_world, float)
                B = np.array(o.bound_box, float) @ M[:3, :3].T + M[:3, 3]
                boxes[o] = B.min(axis=0), B.max(axis=0)
        lo, hi = (np.array([boxes[o][k] for o in objs]) for k in (0, 1))
        for region, r3 in views:
            for o, px in zip(objs, spans(lo, hi, r3.window_matrix, r3.view_matrix, region.height).tolist()):
                out[o] = max(out.get(o, 0.0), px)
    return out


def _instanced():
    """The objects shown elsewhere too, by an instance of their collection or a parent's."""
    out = set()
    for o in bpy.data.objects:
        if o.instance_type == 'COLLECTION' and o.instance_collection is not None:
            out.update(o.instance_collection.all_objects)
        elif o.instance_type != 'NONE':
            out.update(o.children)
    return out


# -- the scan: which bodies want another mesh --------------------------------------

def _scan():
    _want.clear()
    px = _on_screen()
    if _must:                                   # (also those not seen)
        for o in bpy.data.objects:
            if o.session_uid in _must and o not in px and o.type == 'MESH' and store.is_nurbs(o):
                px[o] = 0.0
    zoom, base = zooming(), store.scene_settings()
    shown_elsewhere = _instanced() if zoom else set()
    shared = {}                                 # mesh -> pixels of the largest object that shows it
    for o, p in px.items():
        if o.data.users > 1:
            shared[o.data] = max(shared.get(o.data, 0.0), p)
    done, todo = set(), []
    for o, p in px.items():
        uid, me = o.session_uid, o.data
        must = uid in _must
        w = store.waits(o)
        if me in done or o.mode == 'EDIT' or o.library or me.library or w & (store.W_PREVIEW | store.W_STALE) \
                or w & store.W_DRAFT and not must:      # (history hands that one over: takes)
            continue
        done.add(me)
        p = shared.get(me, p)
        full = store.body_settings(o)
        settings = full
        if zoom and _auto(o) and o not in shown_elsewhere:
            before = _level.get(uid)
            if p > 0.0:
                level = pick_level(p, before)
                if level == CLOSE and before != CLOSE and 3.5 * len(me.polygons) > MANY_TRIS:
                    level = OWN
                _level[uid] = level
            elif must:
                level = OWN if before is None else before
            else:
                continue                        # out of view: as it is
            if _held.get(uid) == level:
                level = None                    # (full since it was saved, and nothing changed)
            else:
                _held.pop(uid, None)
                # (a piece of a body that was taken apart stays as it was in the body)
                settings = level_settings(level, full, full if store.PROP_PIECE in o else base)
        elif _custom_data(o) and not must:
            continue
        have = store.made_with(o) or full
        if same(have, settings):
            _finished(o)
            continue
        todo.append((-p, uid, (o.name, o.get(store.PROP_REV, 0), settings)))
    _want.update((uid, what) for _, uid, what in sorted(todo, key=lambda t: t[0]))
    _must.intersection_update(_want)


# -- making and swapping meshes ------------------------------------------------------

def _text_id(obj):
    rev = obj.get(store.PROP_REV, 0)
    hit = _ids.get(obj.session_uid)
    if hit is None or hit[0] != rev:
        text = obj[store.PROP_BREP]
        hit = _ids[obj.session_uid] = rev, (hash(text), len(text), store.PROP_PIECE not in obj)
    return hit[1]


def _only_here(obj):
    """Is obj's mesh one a worker can't make (or is no quicker at)?"""
    return "nproto_tex" in obj.keys() or store.QUICK.get(obj.session_uid) == obj.get(store.PROP_REV, 0) \
        or store.is_natural(obj)


def _here(obj, settings, full):
    """Is obj's mesh made in Blender itself: a quick one, or _only_here?"""
    uid = obj.session_uid
    if _only_here(obj):
        return True
    scale = lambda s: 1.0 if same(s, full) else 0.45 if coarser(s, full) else 3.0
    n, took = store._exact_cost.get(uid, (0, 0.0))
    if not n:                                   # (from its triangles, and reading its B-rep)
        took = 3e-5 * len(obj.data.polygons) / scale(store.made_with(obj) or full) ** 2 + 5e-8 * _text_id(obj)[1]
    return took * scale(settings) < HERE


def _keep(key, entry):
    _cache.pop(key, None)
    _cache[key] = entry
    size = lambda e: sum(a.nbytes for a in e or () if isinstance(a, np.ndarray))
    total = sum(map(size, _cache.values()))
    while total > MEMORY and len(_cache) > 1:
        total -= size(_cache.popitem(last=False)[1])


def _finished(obj):
    """obj's mesh is the one to stay, for now."""
    from . import history
    _must.discard(obj.session_uid)
    _want.pop(obj.session_uid, None)
    history._drafted.discard(obj.name)
    store.set_waits(obj, store.W_DRAFT, False)


def _swapped(obj):
    from . import history
    _finished(obj)
    history._just_built.add(obj.name)           # (its mesh update must not rebuild what is built from it)
    _run["own"] = True


def _start(n):
    if _run["dir"] is None:
        _run["dir"] = tempfile.mkdtemp(prefix="nproto_detail_")
    while len(_run["servers"]) < n:
        _run["servers"].append([jobs._AsyncServer(), [], time.monotonic()])     # [server, [(key, path)], last heard]


def stop():
    """End the workers."""
    for s, _, _ in _run["servers"]:
        try:
            s.proc.kill()
            s.proc.wait(timeout=2)
        except Exception:
            pass
    _run["servers"] = []
    if _run["dir"] is not None:
        shutil.rmtree(_run["dir"], ignore_errors=True)
        _run["dir"] = None


def _send(slot, key, text, settings):
    _run["n"] += 1
    path = os.path.join(_run["dir"], str(_run["n"]))
    with open(path + ".sm", "w", newline="\n") as f:
        f.write(text)
    with open(path + ".json", "w") as f:
        json.dump({"op": "mesh", "brep": path + ".sm", "settings": settings, "refine": key[0][2],
                   "mesh": path + ".npz"}, f)
    if not slot[1]:
        slot[2] = time.monotonic()
    slot[1].append((key, path))
    try:
        slot[0].proc.stdin.write((path + ".json\n").encode())
        slot[0].proc.stdin.flush()
    except OSError:
        pass                                    # (it died: _collect finds out)


def _collect():
    """Take the workers' answers. One that died, or hangs, is replaced; the body it was at is not tried again."""
    for k, slot in enumerate(_run["servers"]):
        alive = True
        for line in slot[0].lines():
            if line is None:
                alive = False
                break
            if not slot[1]:
                continue
            key, path = slot[1].pop(0)
            slot[2] = time.monotonic()
            res = json.loads(line)
            if res.get("ok"):
                with np.load(path + ".npz") as z:
                    _keep(key, (z["pts"], z["nrm"], z["tris"], z["loop_n"] if "loop_n" in z.files else None,
                                res["result"]["took"]))
            else:
                _cache[key] = None              # (no mesh that way, not all triangles: made here)
            for end in (".sm", ".json", ".npz"):
                if os.path.exists(path + end):
                    os.remove(path + end)
        if alive and slot[1] and time.monotonic() - slot[2] > TIMEOUT:
            alive = False
        if not alive:
            if slot[1]:
                print("NURBS mesh detail: the kernel crashed on a body, its mesh stays as it is")
                _failed.add(slot[1][0][0])
            slot[0].proc.kill()
            _run["servers"][k] = [jobs._AsyncServer(), [], time.monotonic()]


def _spare():
    """Nothing to do: make the full meshes a save will ask for, of the bodies shown coarser, to have them by then."""
    if len(_cache) and sum(a.nbytes for e in _cache.values() for a in e or () if isinstance(a, np.ndarray)) > MEMORY // 2:
        return False
    sent = {key for slot in _run["servers"] for key, _ in slot[1]}
    send = collections.OrderedDict()
    for o in bpy.data.objects:
        if o.type != 'MESH' or not store.is_nurbs(o) or o.mode == 'EDIT' or store.waits(o) or o.library:
            continue
        have, full = store.made_with(o), store.body_settings(o)
        if have is None or not coarser(have, full) or _custom_data(o):
            continue
        key = _text_id(o), full
        if key not in _cache and key not in _failed and key not in sent and not _only_here(o):
            send.setdefault(key, o)
    _hand_out(send, 1)
    return bool(send or sent)


def _hand_out(send, ahead):
    """Bodies {cache key: object} to the workers, each given no more than `ahead`; takes them out of send."""
    if not send:
        return
    _start(min(MAX_WORKERS, max(1, (os.cpu_count() or 1) - 2), 1 + len(send) // 2))
    for _ in range(ahead):
        for slot in _run["servers"]:
            if send and len(slot[1]) < ahead:
                key, o = send.popitem(last=False)
                _send(slot, key, o[store.PROP_BREP], key[1])


def _pump(budget):
    """Swap in what is there, make the quick ones, send the rest. -> is anything left to do?"""
    many = budget == float("inf") and len(_want) > 8        # (Blender waits: quick ones add up too)
    t0 = time.perf_counter()
    sent = {key for slot in _run["servers"] for key, _ in slot[1]}
    send = collections.OrderedDict()
    for uid, (name, rev, settings) in list(_want.items()):
        o = bpy.data.objects.get(name)
        if o is None or o.session_uid != uid or not store.is_nurbs(o) or o.get(store.PROP_REV, 0) != rev \
                or o.mode == 'EDIT':
            _want.pop(uid)
            _must.discard(uid)
            continue
        key = _text_id(o), settings
        if key in _failed:
            _finished(o)
            continue
        if key in sent:
            continue
        ready = key in _cache
        full = store.body_settings(o)
        if not ready and not (_only_here(o) if many else _here(o, settings, full)):
            send.setdefault(key, o)
            continue
        if time.perf_counter() - t0 > budget:
            continue
        try:
            if ready and _cache[key] is not None:
                _cache.move_to_end(key)
                store.swap_mesh(o, _cache[key], settings)
                if same(settings, full):
                    store._exact_cost[uid] = (store._exact_cost.get(uid, (1,))[0] or 1, _cache[key][4])
            else:
                store.write_at(o, store.get_brep(o), settings)
        except Exception as exc:
            print(f"NURBS mesh detail: {name}:", exc)
        _swapped(o)
    _hand_out(send, AHEAD)
    return bool(_want)


def make_full(objs=None):
    """Here and now: the full mesh for every body (of objs) that shows a coarser one, before something reads it."""
    todo = {}
    for o in (bpy.data.objects if objs is None else objs):
        if o.type != 'MESH' or not store.is_nurbs(o) or o.mode == 'EDIT' or o.library or o.data.library:
            continue
        have, full = store.made_with(o), store.body_settings(o)
        if have is None or not coarser(have, full) or store.waits(o, store.W_PREVIEW) or _custom_data(o):
            continue
        todo[o.session_uid] = (o.name, o.get(store.PROP_REV, 0), full)
        if o.session_uid in _level:
            _held[o.session_uid] = _level[o.session_uid]
    if not todo:
        return 0
    rest = {u: w for u, w in _want.items() if u not in todo}
    _want.clear()
    _want.update(todo)
    while _pump(float("inf")):
        time.sleep(0.002)
        _collect()
    _want.update(rest)
    _later(RETIRE)
    return len(todo)


# -- when --------------------------------------------------------------------------

def _blocked():
    """Is a tool at work (it may hold on to the mesh it started with), or an animation playing?"""
    from . import history
    if history._busy or history._dirty or _run["export"] is not None and _export_dialog() is not None:
        return True
    for win in bpy.context.window_manager.windows:
        if win.screen.is_animation_playing:
            return True
        for op in win.modal_operators:
            if op.bl_idname.startswith(("NPROTO_OT_", "TRANSFORM_OT_", "VIEW3D_OT_")) and op.bl_idname not in _PICKERS:
                return True
    return False


def _later(wait=0.0):
    if not bpy.app.background and not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=wait)


def poke(now=False):
    """Something changed: look again once things are still (now: at the next timer call)."""
    if bpy.app.background:
        return
    _run["scan"] = True
    _run["changed"] = 0.0 if now else time.monotonic()
    if now and bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    _later(0.0 if now else STILL)


def _tick():
    try:
        return _step()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print("NURBS mesh detail:", exc)
        _want.clear()
        _must.clear()
        _run["scan"] = False
        stop()
        return None


def _step():
    now = time.monotonic()
    _collect()
    if (_run["scan"] or _want) and _blocked():
        return 0.1
    if _run["scan"]:
        left = STILL - (now - _run["changed"])
        if left > 0.01 and not _want:
            return left
        if left <= 0.01:
            _run["scan"] = False
            _scan()
    if _want:
        _run["idle"] = now
        if now - _run["moved"] < 0.15:          # (the view is moving: no hiccups)
            return TICK
        before = len(_want)
        _pump(BUDGET)
        if len(_want) != before:
            _redraw()
        return TICK if _want else 0.0
    if _run["scan"]:
        return TICK
    if any(not slot[1] for slot in _run["servers"]) or not _run["servers"]:
        if _spare():
            _run["idle"] = now
            return TICK
    if any(slot[1] for slot in _run["servers"]):
        return TICK                             # (no longer wanted, but soon there for the way back)
    if _run["servers"]:
        if now - _run["idle"] < RETIRE:
            return 1.0
        stop()
    return None


def _redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def busy():
    """Bodies still to get the mesh they want."""
    return len(_want)


def settled():
    return not (_want or _must or _run["scan"])


def takes(obj):
    """obj shows its draft mesh and things have settled: make the mesh it is to have here (True), or not (False: a
    background Blender)."""
    if bpy.app.background or not store._timers():
        return False
    if obj.session_uid not in _must:
        _must.add(obj.session_uid)
        poke(now=True)
    return True


def taken(obj):
    return obj.session_uid in _must


def changed(objs=None, context=None):
    """The settings of these bodies (None: the scene's) were changed: mesh them again."""
    for o in (list((context or bpy.context).scene.objects) if objs is None else objs):
        if o.type != 'MESH' or not store.is_nurbs(o):
            continue
        if bpy.app.background:
            try:
                store.retessellate(o, context)
            except Exception as exc:
                print("NURBS retessellate:", o.name, exc)
            continue
        if store.made_with(o) is None:
            store.note_settings(o, (0.0, 0.0, 0.0, 1e-9))        # (made before this was noted: anything else differs)
        _held.pop(o.session_uid, None)
        _must.add(o.session_uid)
    poke(now=True)


def _on_draw():
    """After a 3D view was drawn: has its view changed?"""
    region, r3 = bpy.context.region, bpy.context.region_data
    if region is None or r3 is None:
        return
    view = tuple(x for row in r3.perspective_matrix for x in row), region.height
    key = region.as_pointer()
    if _views.get(key) != view:
        _views[key] = view
        _run["moved"] = time.monotonic()
        if zooming():
            poke()


@persistent
def _on_depsgraph(scene, depsgraph):
    if _run["own"]:                             # (the meshes swapped in here)
        _run["own"] = False
        return
    if any(u.is_updated_geometry or u.is_updated_transform for u in depsgraph.updates) \
            or depsgraph.id_type_updated('COLLECTION') or depsgraph.id_type_updated('SCENE'):
        poke()


@persistent
def _on_undo(*_):
    _held.clear()
    poke()


@persistent
def _on_save_post(*_):
    poke()


# -- what reads the meshes: a render, Blender's exporters -----------------------------

@persistent
def _on_render(scene, *_):
    if threading.current_thread() is threading.main_thread():
        make_full()
        return
    # F12 renders in a thread of its own, while the views go on drawing these meshes: they are written by the main one
    state = []

    def run():
        if not state:
            state.append("on")
            try:
                make_full()
            finally:
                state.append("done")
        return None
    bpy.app.timers.register(run, first_interval=0.0)
    t0 = time.monotonic()
    while "done" not in state:
        time.sleep(0.01)
        if not state and time.monotonic() - t0 > 5.0:
            state.append("late")                # (the main thread does not come round: never wait for good)
            print("NURBS mesh detail: rendering the meshes as they are shown")
            return


def _export_dialog():
    """The operator of an open export dialog (Blender's: ours read the exact surfaces)."""
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'FILE_BROWSER':
                op = getattr(area.spaces.active, "active_operator", None)
                if op is not None and "export" in op.bl_idname.lower() and not op.bl_idname.startswith("NPROTO_OT_"):
                    return op
    return None


def _on_draw_files():
    op = getattr(bpy.context.space_data, "active_operator", None)
    if op is None or "export" not in op.bl_idname.lower() or op.bl_idname.startswith("NPROTO_OT_"):
        return
    key = op.as_pointer()
    if _run["export"] != key:
        _run["export"] = key

        def run():
            make_full()
            return None
        bpy.app.timers.register(run, first_interval=0.0)


# -- the object's own setting -----------------------------------------------------------

_quiet = [False]


def _set_detail(self, context):
    if not _quiet[0]:
        changed([self.id_data], context)


def _set_value(self, context):
    """A custom tolerance: on the active object it goes to the other selected Custom bodies too."""
    if _quiet[0]:
        return
    me = self.id_data
    objs = [me]
    if me == context.view_layer.objects.active:
        objs += [o for o in context.selected_objects if o != me and store.is_nurbs(o)
                 and o.nproto_mesh.detail == 'CUSTOM']
    _quiet[0] = True
    try:
        for o in objs[1:]:
            for k in VALUES:
                setattr(o.nproto_mesh, k, getattr(self, k))
    finally:
        _quiet[0] = False
    if self.detail == 'CUSTOM':
        changed(objs, context)


ITEMS = [
    ('AUTO', "Auto", "As the scene's Display Quality says; with Detail by Zoom coarser from far away, finer from near"),
    ('COARSE', "Coarse", "Always the Fast quality (angle 10°), from near as well: the quickest"),
    ('MEDIUM', "Medium", "Always the Medium quality (angle 5°)"),
    ('FINE', "Fine", "Always the Fine quality (angle 2.5°), from far away as well"),
    ('CUSTOM', "Custom", "Tolerances of its own, set below")]


class NprotoMeshDetail(bpy.types.PropertyGroup):
    """How finely this body is meshed for display (not its exact shape)"""
    detail: EnumProperty(name="Mesh Detail", items=ITEMS, default='AUTO', update=_set_detail)
    chord_tolerance: FloatProperty(name="Chord Tolerance", default=0.0005, min=0.00005, max=0.05, precision=4,
                                   update=_set_value, description="Max chord deviation, relative to the object's size")
    angle_tolerance: FloatProperty(name="Angle Tolerance", default=5.0, min=2.0, max=45.0, update=_set_value,
                                   description="Max angle between neighbouring facets (degrees)")
    edge_angle_tolerance: FloatProperty(name="Edge Angle", default=2.0, min=0.25, max=45.0, update=_set_value,
                                        description="Angle tolerance along edges (degrees)")
    max_edge_rel: FloatProperty(name="Max Edge", default=1.0 / 30.0, min=0.0, max=0.5, precision=3, update=_set_value,
                                description="Longest triangle edge, relative to the object size (0 = no limit)")

    def settings(self):
        if self.detail == 'CUSTOM':
            return tuple(getattr(self, k) for k in VALUES)
        from .ui import DISPLAY_QUALITY
        return tuple(DISPLAY_QUALITY[PRESETS[self.detail]][k] for k in VALUES)


def copy_detail(src, dst):
    """dst is meshed as src is (a copy of it)."""
    a, b = src.nproto_mesh, dst.nproto_mesh
    _quiet[0] = True
    try:
        for k in VALUES + ("detail",):
            if getattr(a, k) != getattr(b, k):
                setattr(b, k, getattr(a, k))
    finally:
        _quiet[0] = False


def _selected(context):
    return [o for o in context.selected_objects if o.type == 'MESH' and store.is_nurbs(o)]


class NPROTO_OT_mesh_detail(bpy.types.Operator):
    """How finely the selected NURBS objects are meshed for display; their exact shape stays the same"""
    bl_idname = "nproto.mesh_detail"
    bl_label = "Mesh Detail"
    bl_options = {'REGISTER', 'UNDO'}

    detail: EnumProperty(name="Mesh Detail", items=ITEMS, default='AUTO')

    @classmethod
    def description(cls, context, properties):
        return next(i[2] for i in ITEMS if i[0] == properties.detail) + " (all selected NURBS objects)"

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and bool(_selected(context))

    def execute(self, context):
        objs = _selected(context)
        _quiet[0] = True
        try:
            for o in objs:
                g = o.nproto_mesh
                if self.detail == 'CUSTOM' and g.detail != 'CUSTOM':        # (from what it has now)
                    for k, x in zip(VALUES, store.body_settings(o, context)):
                        setattr(g, k, x)
                g.detail = self.detail
        finally:
            _quiet[0] = False
        changed(objs, context)
        return {'FINISHED'}


def draw_panel(layout, context):
    """In the Display panel: Detail by Zoom, the selected bodies' own detail."""
    col = layout.column(align=True)
    col.prop(context.scene.nproto_settings, "zoom_detail")
    if busy():
        col.label(text=f"Meshing {busy()} object(s)", icon='SORTTIME')
    objs = _selected(context)
    if not objs:
        return
    act = context.view_layer.objects.active
    act = act if act in objs else objs[0]
    have = {o.nproto_mesh.detail for o in objs}
    col = layout.column(align=True)
    col.label(text=f"Mesh Detail: {act.name}" if len(objs) == 1 else f"Mesh Detail: {len(objs)} objects")
    for row_items in (ITEMS[:1] + ITEMS[4:], ITEMS[1:4]):
        row = col.row(align=True)
        for key, name, _ in row_items:
            row.operator("nproto.mesh_detail", text=name, depress=have == {key}).detail = key
    if act.nproto_mesh.detail == 'CUSTOM':
        for k in VALUES:
            col.prop(act.nproto_mesh, k)


classes = (NprotoMeshDetail, NPROTO_OT_mesh_detail)


def flush():
    """Another file: nothing kept about the old one."""
    for c in (_level, _held, _must, _want, _ids, _cache, _failed, _views):
        c.clear()
    _run["export"] = None
    stop()
    poke()


_HANDLERS = (("depsgraph_update_post", _on_depsgraph), ("undo_post", _on_undo), ("redo_post", _on_undo),
             ("save_post", _on_save_post), ("render_init", _on_render))
_draws = []


def register():
    bpy.types.Object.nproto_mesh = bpy.props.PointerProperty(type=NprotoMeshDetail)
    store.VIEW_SETTINGS[0] = _view_settings
    for name, f in _HANDLERS:
        hs = getattr(bpy.app.handlers, name)
        if f not in hs:
            hs.append(f)
    if not _draws and not bpy.app.background:
        for space, f in ((bpy.types.SpaceView3D, _on_draw), (bpy.types.SpaceFileBrowser, _on_draw_files)):
            _draws.append((space, space.draw_handler_add(f, (), 'WINDOW', 'POST_PIXEL')))


def unregister():
    for space, h in _draws:
        space.draw_handler_remove(h, 'WINDOW')
    _draws.clear()
    for name, f in _HANDLERS:
        hs = getattr(bpy.app.handlers, name)
        if f in hs:
            hs.remove(f)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    store.VIEW_SETTINGS[0] = None
    stop()
    del bpy.types.Object.nproto_mesh


import atexit  # noqa: E402
atexit.register(stop)
