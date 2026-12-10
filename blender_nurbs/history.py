"""Construction history: rebuild results when their inputs change.

Watches depsgraph updates; when an object that some NURBS result was built
from changes (transform or geometry, including CV edits in edit mode), the
result is rebuilt on a short timer so dragging stays responsive. Results that
are themselves inputs propagate downstream in dependency order.

A live rebuild runs every kernel job in the kept worker (jobs.KEEP: no Python
start-up per step), writes the quick draft mesh (store.DRAFT) and solves a G2
SubD body G1 (subd_brep.LIVE_G1); once nothing has changed for SETTLE (and
before a save) such bodies are solved G2 and the meshes written exactly.
"""

import time

import bpy
from bpy.app.handlers import persistent

from . import features, jobs, store

_dirty = set()       # names of result objects to rebuild
_just_built = set()  # rebuilt by us: their own mesh update must not re-trigger
_held = set()       # rebuilds Pause Rebuild holds back (inputs that changed meanwhile)
_busy = False
_DELAY = 0.08
_last_change = [0.0]  # when an input last changed (time.monotonic): slow rebuilds wait for a pause after it
_drafted = set()    # rebuilt live with the draft mesh (half the triangles): written exactly once things settle
_g1 = set()         # live G2 SubD bodies drawn from their G1 preview (solved G2 once things settle)
_built = {}         # live SubD body -> the request key it was last built from (subd_brep.request)
_last_build = [0.0]  # when the last live rebuild ran (time.monotonic)
SETTLE = 0.4        # s with no input change and no live rebuild: the drafted meshes are written exactly


def _wait(obj, scene):
    """How long obj's rebuild waits for its inputs to be still (seconds): a live SubD to BREP body the scene's
    SubD Wait (its solve takes a while: not on every step of a drag), every other feature 0."""
    if '"subd_to_brep"' not in str(obj.get(features.PROP_HIST, "")):
        return 0.0
    s = getattr(scene, "nproto_settings", None)
    return float(getattr(s, "subd_delay", 0.3)) if s is not None else 0.3


def _dependents_map(scene):
    deps = {}
    for obj in scene.objects:
        if not features.has_history(obj):
            continue
        for src in features.history_inputs(obj):
            deps.setdefault(src.name, set()).add(obj.name)
    return deps


@persistent
def _on_depsgraph(scene, depsgraph):
    if _busy:
        return
    s = getattr(scene, "nproto_settings", None)
    if s is None or not s.construction_history or not s.live_update:
        return
    changed = set()
    curves = set()
    for u in depsgraph.updates:
        idb = u.id
        if isinstance(idb, bpy.types.Object) and (u.is_updated_geometry or u.is_updated_transform):
            changed.add(idb.original.name)
        elif isinstance(idb, bpy.types.Curve):
            curves.add(idb.original.as_pointer())
    if curves:
        # the objects of the changed curves, in one pass over the scene (one pass per curve took 18 s after a
        # .3dm import of 17,000 curves)
        for o in scene.objects:
            if o.type == 'CURVE' and o.data is not None and o.data.as_pointer() in curves:
                changed.add(o.name)
    changed -= _just_built
    _just_built.clear()
    if not changed:
        return
    deps = _dependents_map(scene)
    hit = set()
    for name in changed:
        hit |= deps.get(name, set())
    if hit and getattr(s, "pause_rebuild", False):
        _held.update(hit)                # built by Rebuild / when the pause ends
        return
    if hit:
        _dirty.update(hit)
        _last_change[0] = time.monotonic()
        if not bpy.app.timers.is_registered(_process):
            bpy.app.timers.register(_process, first_interval=_DELAY)


def _order(names, scene):
    """Topological order so upstream results rebuild first."""
    objs = {n: scene.objects.get(n) for n in names}
    done, out = set(), []

    def visit(n):
        if n in done or objs.get(n) is None:
            return
        done.add(n)
        for src in features.history_inputs(objs[n]):
            if src.name in objs:
                visit(src.name)
        out.append(objs[n])

    for n in names:
        visit(n)
    return out


def _live_g1(scene):
    s = getattr(scene, "nproto_settings", None)
    return bool(getattr(s, "subd_live_g1", True)) if s is not None else True


def _background(scene):
    s = getattr(scene, "nproto_settings", None)
    return bool(getattr(s, "subd_background", True)) if s is not None else True


def _subd_request(obj):
    """subd_brep.request for a live SubD to BREP body, else None."""
    from . import subd_brep
    if '"subd_to_brep"' not in str(obj.get(features.PROP_HIST, "")):
        return None
    h = features.history(obj)
    if h is None or h["op"] != "subd_to_brep" or not h["inputs"] or h["inputs"][0][0] is None:
        return None
    return subd_brep.request(h["inputs"][0][0], h["params"])


def _poll():
    """Timer while SubD to BREP solves run in the background: a finished one builds its body (and what is
    built from it) with the ready result."""
    from . import subd_brep
    done = subd_brep.take_done()
    for body, _, _ in done:
        if bpy.data.objects.get(body) is not None:
            _dirty.add(body)
    if done and _dirty and not bpy.app.timers.is_registered(_process):
        bpy.app.timers.register(_process, first_interval=0.0)
    return 0.03 if subd_brep.running() else None


def _process(final=False, wait=False):
    """The timer: rebuild what changed. final: the settled pass (settle_now): no wait, no draft, G2 bodies
    that were drawn from a G1 preview built again exactly. A live SubD body's solve runs in the background
    (Solve in Background), the body is built when it is done (_poll); wait: here and now (before a save)."""
    global _busy
    from . import subd_brep
    scene = bpy.context.scene
    if not _dirty:
        return None
    # pull in downstream dependents of everything we rebuild
    deps = _dependents_map(scene)
    # the slow ones (live SubD bodies) wait until their inputs have been still a while, and so does what is
    # built from them; the rest goes now
    still = time.monotonic() - _last_change[0]
    later, stack = set(), []
    for n in _dirty:
        o = scene.objects.get(n)
        if o is not None and not final and still < _wait(o, scene):
            later.add(n)
            stack.append(n)
    while stack:
        for d in deps.get(stack.pop(), ()):
            if d not in later:
                later.add(d)
                stack.append(d)
    if later:
        _dirty.difference_update(later)
    todo = set(_dirty)
    stack = list(todo)
    while stack:
        n = stack.pop()
        for d in deps.get(n, ()):
            if d not in todo:
                todo.add(d)
                stack.append(d)
    todo -= later
    _dirty.clear()
    _busy = True
    # a live rebuild: kernel jobs in the kept worker (no start-up per step), the quick mesh (exact once it
    # settles), a G2 SubD body solved G1 (G2 once it settles)
    jobs.KEEP[0] = True
    store.DRAFT[0] = not final
    subd_brep.LIVE_G1[0] = not final and _live_g1(scene)
    built = False
    bg = not wait and _background(scene)
    skip = set()
    try:
        for obj in _order(todo, scene):
            if obj.name in skip:
                continue
            subd_brep.PREVIEWED[0] = False
            subd_brep.LAST_KEY[0] = None
            try:
                force = final and obj.name in _g1
                req = _subd_request(obj) if bg else None
                if req is not None:
                    args, key, _ = req
                    if key in subd_brep._READY:
                        force = True                 # solved in the background: build it with that
                    elif key not in subd_brep._FAILED and key != _built.get(obj.name):
                        if subd_brep.start(obj.name, key, args) and not bpy.app.timers.is_registered(_poll):
                            bpy.app.timers.register(_poll, first_interval=0.03)
                        stack = [obj.name]           # it and what is built from it: when the solve is done
                        while stack:
                            for d in deps.get(stack.pop(), ()):
                                if d not in skip:
                                    skip.add(d)
                                    stack.append(d)
                        continue
                if features.rebuild(obj, force=force):
                    if subd_brep.LAST_KEY[0] is not None:
                        _built[obj.name] = subd_brep.LAST_KEY[0]
                    if not final:
                        _drafted.add(obj.name)
                    else:
                        _drafted.discard(obj.name)   # (just written exactly)
                    built = True
                    if subd_brep.PREVIEWED[0]:
                        _g1.add(obj.name)
                    else:
                        _g1.discard(obj.name)
                _just_built.add(obj.name)
            except Exception as exc:
                print(f"NURBS history: rebuild of {obj.name} failed: {exc}")
    finally:
        _busy = False
        jobs.KEEP[0] = store.DRAFT[0] = subd_brep.LIVE_G1[0] = subd_brep.PREVIEWED[0] = False
    if built and not final:
        _last_build[0] = time.monotonic()
        if not bpy.app.timers.is_registered(_settle):
            bpy.app.timers.register(_settle, first_interval=SETTLE)
    if later:
        _dirty.update(later)
        left = max(_wait(scene.objects[n], scene) for n in later if scene.objects.get(n) is not None) - \
            (time.monotonic() - _last_change[0])
        return max(left, 0.02)          # (the timer runs again then)
    return None


def _editing(n):
    """Is the object n built from a cage that is in Edit Mode now?"""
    o = bpy.data.objects.get(n)
    return o is not None and any(getattr(i, "mode", "") == 'EDIT' for i in features.history_inputs(o))


def _settle():
    """Timer: once the inputs and the live rebuilds have been still for SETTLE, the drafted meshes exactly, and
    the G1 previews built G2 -- but not while their cage is still in Edit Mode (that G2 pass would freeze
    Blender between edits): those wait for the cage to leave Edit Mode (the timer looks again) or a save."""
    from . import subd_brep
    if _busy or _dirty or subd_brep.running():
        return SETTLE
    wait = SETTLE - (time.monotonic() - max(_last_build[0], _last_change[0]))
    if wait > 0.01:
        return wait
    settle_now(hold_editing=True)
    return SETTLE if _g1 else None


def settle_now(hold_editing=False):
    """Things settled: the SubD bodies drawn from a G1 preview solved G2 (and what is built from them built
    again; hold_editing: not those whose cage is in Edit Mode), then the live-rebuilt objects' meshes written
    with the exact tessellation."""
    alive = {n for n in _g1 if bpy.data.objects.get(n) is not None}
    held = {n for n in alive if hold_editing and _editing(n)}
    names = alive - held
    _g1.clear()
    if names:
        _g1.update(names)
        _dirty.update(names)
        _process(final=True, wait=not hold_editing)   # (a save waits for it; the settle timer lets it run behind)
        _g1.clear()                          # (one that failed stays as it is; the next edit tries again)
    _g1.update(held)
    for n in list(_drafted):
        _drafted.discard(n)
        o = bpy.data.objects.get(n)
        if o is None or not store.is_nurbs(o):
            continue
        if store.QUICK.get(o.session_uid) == o.get(store.PROP_REV):
            continue                         # drawn from its nets: exact already
        try:
            store.write_mesh(o, store.get_brep(o))
            _just_built.add(n)               # (its mesh update must not rebuild what is built from it)
        except Exception as exc:
            print(f"NURBS history: exact mesh of {n} failed: {exc}")


@persistent
def _on_save(*_):
    settle_now()                             # a draft mesh is never saved


def waiting(scene):
    """Names of the objects Pause Rebuild holds back: edited settings, or
    inputs that changed meanwhile."""
    return {o.name for o in scene.objects if o.get(features.PROP_PENDING)} | \
        {n for n in _held if scene.objects.get(n) is not None}


def rebuild_waiting(context):
    """Build everything Pause Rebuild held back, upstream first, and what is
    built from it. -> (number of objects that waited, [error texts])."""
    global _busy
    scene = context.scene
    flagged = {o.name for o in scene.objects if o.get(features.PROP_PENDING)}
    names = waiting(scene)
    _held.clear()
    if not names:
        return 0, []
    deps = _dependents_map(scene)
    todo, stack = set(names), list(names)
    while stack:
        for d in deps.get(stack.pop(), ()):
            if d not in todo:
                todo.add(d)
                stack.append(d)
    errors = []
    _busy = True
    try:
        for obj in _order(todo, scene):
            try:
                features.rebuild(obj, context, force=obj.name in flagged or obj.name in _g1)
                _g1.discard(obj.name)
                _just_built.add(obj.name)
            except Exception as exc:
                obj[features.PROP_PENDING] = 1           # still not built from its settings
                errors.append(f"{obj.name}: {exc}")
    finally:
        _busy = False
    return len(names), errors


def register():
    if _on_depsgraph not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)
    if _on_save not in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.append(_on_save)


def unregister():
    if _on_depsgraph in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph)
    if _on_save in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(_on_save)
    for t in (_process, _settle, _poll):
        if bpy.app.timers.is_registered(t):
            bpy.app.timers.unregister(t)
