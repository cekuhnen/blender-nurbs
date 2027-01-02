"""Construction history: rebuild results when their inputs change.

Watches depsgraph updates; when an object that some NURBS result was built
from changes (transform or geometry, including CV edits in edit mode), the
result is rebuilt on a short timer so dragging stays responsive. Results that
are themselves inputs propagate downstream in dependency order.

A live rebuild runs every kernel job in the kept worker (jobs.KEEP: no Python
start-up per step), writes the quick draft mesh (store.DRAFT) and solves a G2
SubD body G1 (subd_brep.LIVE_G1). It builds what depends directly on the
changed inputs; results built on other results follow at once only while they
are quick (LIVE_BUDGET), and a SubD body with steps is shown without them
(subd_brep.preview: the mesh only, its B-rep stays the last finished one, so
nothing else ever reads the preview). Once nothing has changed for SETTLE, or
the drag was let go, the rest is built, one object per timer call; before a
save or an export all of it at once. What waits is also noted on the objects
(store.PROP_WAITS): undo and autosaved files bring it back, resume() ends it.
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
SETTLE = 0.4        # s with no input change and no live rebuild: what waits is built, drafted meshes written exactly
RELEASED = 0.1      # ... s after the last change when it was a drag (G / R / S) and it was let go
LIVE_BUDGET = 0.04  # s a live pass spends on results built on other results (their last build times); the rest waits
_deferred = set()   # results whose rebuild waits until things settle
_cost = {}          # object name -> s its last rebuild took
_touched = set()    # inputs that changed since things settled
_results = set()    # ... those that changed the last time because their feature was built again
_lived = set()      # results rebuilt here in this session (their build key is of this version: undo checks it)
_dragged = [False]  # the last changes came from a running transform
_settling = [False]  # the settled pass has begun (it goes on without the wait between its objects)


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
    for u in depsgraph.updates:
        idb = u.id
        if isinstance(idb, bpy.types.Object) and (u.is_updated_geometry or u.is_updated_transform):
            changed.add(idb.original.name)
        elif isinstance(idb, bpy.types.Curve):
            for o in scene.objects:
                if o.data == idb.original:
                    changed.add(o.name)
    changed -= _just_built
    _just_built.clear()
    rebuilt = changed & features.REBUILT
    features.REBUILT.clear()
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
        _touched.update(changed)
        _results.difference_update(changed)
        _results.update(rebuilt)
        _last_change[0] = time.monotonic()
        _dragged[0] = _dragged[0] or _dragging()     # (the last change of a drag comes with the release)
        _settling[0] = False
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


def _background_first(obj):
    """A live SubD body solved in the background: start (or wait for) the solve for its cage as it is now.
    -> "wait" (it is built when the solve is done, _poll), "ready" (solved: build it with that) or None
    (nothing to solve: go on)."""
    from . import subd_brep
    req = _subd_request(obj)
    if req is None:
        return None
    args, key, _ = req
    if key == _built.get(obj.name) and _current(obj):
        subd_brep._READY.pop(key, None)      # (solved behind, but built meanwhile: a save did not wait for it)
        return None
    if key in subd_brep._READY:
        return "ready"
    if key in subd_brep._FAILED or key == _built.get(obj.name) or _current(obj):
        return None
    if subd_brep.start(obj.name, key, args) and not bpy.app.timers.is_registered(_poll):
        bpy.app.timers.register(_poll, first_interval=0.03)
    return "wait"


def _current(obj):
    """Does obj hold what a rebuild would give (and show it)? A G1 preview does not."""
    return not store.waits(obj, store.W_PREVIEW | store.W_G1) and obj.get(features.PROP_KEY) == features.build_key(obj)


def _defer(obj):
    """obj's rebuild waits until things settle (_settle): noted on the object too, for undo steps and autosaves."""
    _deferred.add(obj.name)
    store.set_waits(obj, store.W_STALE)


def _mark_g1(obj, on):
    (_g1.add if on else _g1.discard)(obj.name)
    store.set_waits(obj, store.W_G1, on)


def _on_results(obj):
    """Did obj's inputs change only because features were built again (a Loft's settings)? Then that surface is
    what is being edited, and obj is built on a result. (One moved with G, or whose CVs are edited by hand, is an
    input like any other: what is on it follows.)"""
    changed = [s for s in features.history_inputs(obj) if s.name in _touched]
    return bool(changed) and all(s.name in _results and store.is_nurbs(s) for s in changed)


def _cage_edited(obj):
    """Is the cage of the live SubD body obj being edited right now?"""
    return features.history(obj)["inputs"][0][0].name in _touched and \
        (_dragging() or time.monotonic() - _last_change[0] < SETTLE)


def _shows_preview(obj):
    """Is obj a live SubD body with steps on it (Trim, fillets) whose cage is being edited? Then it is shown
    without them, from its nets, until things settle: the steps and the kernel's mesh take most of the time."""
    from . import subd_brep
    req = _subd_request(obj)
    if req is None or not any(not e["params"].get("_off") and e["op"] not in features.KEEP_STEPS
                              for e in features.stack(obj)):
        return False
    # (not when a step's input moved, the cutter of a Trim: the step is what matters then)
    return req[1] != _built.get(obj.name) and _cage_edited(obj)


def _build(obj, live, force):
    """Rebuild obj now. live: the draft mesh, a SubD body without its steps while its cage is edited.
    -> True when it was built in full (False: nothing to do, or a preview)."""
    from . import subd_brep
    subd_brep.PREVIEWED[0] = False
    subd_brep.LAST_KEY[0] = None
    if live and _shows_preview(obj) and subd_brep.preview(obj):
        _mark_g1(obj, subd_brep.PREVIEWED[0])
        _deferred.add(obj.name)
        return False
    t0, saved = time.perf_counter(), jobs.SAVED[0]
    try:
        if not features.rebuild(obj, force=force):
            return False
    except Exception:
        if store.waits(obj, store.W_PREVIEW):     # its last finished shape, not the preview
            store.write_mesh(obj, store.get_brep(obj))
        raise
    finally:
        if store.waits(obj):                      # (a failed one: the next edit of its inputs tries again)
            store.set_waits(obj, store.W_STALE, False)
        _deferred.discard(obj.name)
    subd_brep.LATEST.pop(obj.name, None)
    # (with what its remembered kernel jobs took: the next change has to run them)
    _cost[obj.name] = time.perf_counter() - t0 + jobs.SAVED[0] - saved
    _lived.add(obj.name)
    if subd_brep.LAST_KEY[0] is not None:
        _built[obj.name] = subd_brep.LAST_KEY[0]
        _touched.discard(features.history(obj)["inputs"][0][0].name)
    if live:
        _drafted.add(obj.name)
        store.set_waits(obj, store.W_DRAFT)
    else:
        _drafted.discard(obj.name)                # (just written exactly)
    _mark_g1(obj, subd_brep.PREVIEWED[0])
    return True


def _run(order, scene, live, final, wait):
    """Rebuild the objects of order (upstream first). live: during an edit -- those built on other results only
    while they are known to be quick, the rest put off (_defer)."""
    global _busy
    from . import subd_brep
    _busy = True
    # kernel jobs in the kept worker (no start-up per step); live: the quick mesh; not final: a G2 SubD body
    # whose cage is in Edit Mode solved G1 (G2 once it leaves)
    jobs.KEEP[0] = True
    store.DRAFT[0] = live
    subd_brep.LIVE_G1[0] = not final and _live_g1(scene)
    bg = not wait and _background(scene)
    built, seen, behind, spent = False, set(), set(), 0.0      # behind: not built in this pass
    try:
        for obj in order:
            ups = {s.name for s in features.history_inputs(obj)} & seen
            seen.add(obj.name)
            try:
                if ups & behind or live and (ups or _on_results(obj)):
                    cost = _cost.get(obj.name)
                    if ups & behind or cost is None or spent + cost > LIVE_BUDGET:
                        if ups & behind or not _current(obj):
                            behind.add(obj.name)
                            _defer(obj)
                        continue
                    spent += cost
                first = _background_first(obj) if bg else None
                if first == "wait":
                    behind.add(obj.name)
                    # the cage moved on while the last solve ran (a drag): show that one until the next is done
                    text = subd_brep.LATEST.pop(obj.name, None)
                    if text is not None and live and _cage_edited(obj) and subd_brep.preview(obj, text):
                        _deferred.add(obj.name)
                        _just_built.add(obj.name)
                        built = True
                    continue
                if _build(obj, live, force=first == "ready" or (final and obj.name in _g1)):
                    built = True
                elif store.waits(obj, store.W_PREVIEW):
                    behind.add(obj.name)
                    built = True
                _just_built.add(obj.name)
            except Exception as exc:
                print(f"NURBS history: rebuild of {obj.name} failed: {exc}")
                _just_built.add(obj.name)
    finally:
        _busy = False
        jobs.KEEP[0] = store.DRAFT[0] = subd_brep.LIVE_G1[0] = subd_brep.PREVIEWED[0] = False
    return built


def _downstream(names, deps):
    """names and everything built from them."""
    out, stack = set(names), list(names)
    while stack:
        for d in deps.get(stack.pop(), ()):
            if d not in out:
                out.add(d)
                stack.append(d)
    return out


def _process(final=False, wait=False):
    """The timer: rebuild what changed: the results built directly from it now, those built on these results
    when they are known to be quick (LIVE_BUDGET), the others once things settle (_settle).
    final: everything, exactly (settle_now): no wait, no draft, G2 bodies that were drawn from a G1 preview
    built again. A live SubD body's solve runs in the background (Solve in Background), the body is built when
    it is done (_poll); wait: here and now (before a save)."""
    scene = bpy.context.scene
    if not _dirty:
        return None
    deps = _dependents_map(scene)
    # the slow ones (live SubD bodies) wait until their inputs have been still a while, and so does what is
    # built from them; the rest goes now
    still = time.monotonic() - _last_change[0]
    later = set()
    if not final:
        later = {n for n in _dirty if (o := scene.objects.get(n)) is not None and still < _wait(o, scene)}
        later = _downstream(later, deps)
    todo = _downstream(_dirty - later, deps) - later
    _dirty.clear()
    built = _run(_order(todo, scene), scene, not final, final, wait)
    if not final and (built or _deferred):
        _last_build[0] = time.monotonic()
        _settle_soon()
    if later:
        _dirty.update(later)
        left = max(_wait(scene.objects[n], scene) for n in later if scene.objects.get(n) is not None) - \
            (time.monotonic() - _last_change[0])
        return max(left, 0.02)          # (the timer runs again then)
    return None


def _dragging():
    """Is a Blender transform (G / R / S, a gizmo) running?"""
    wm = bpy.context.window_manager
    return any(op.bl_idname.startswith("TRANSFORM_OT_") for w in (wm.windows if wm else ()) for op in w.modal_operators)


def _settle_soon(first=None):
    if not bpy.app.timers.is_registered(_settle):
        bpy.app.timers.register(_settle, first_interval=SETTLE if first is None else first)


def _editing(n):
    """Is the object n built from a cage that is in Edit Mode now?"""
    o = bpy.data.objects.get(n)
    return o is not None and any(getattr(i, "mode", "") == 'EDIT' for i in features.history_inputs(o))


def _settle():
    """Timer: once the inputs and the live rebuilds have been still for SETTLE (or the drag was let go), what
    the live rebuilds left: the drafted meshes exactly, the G1 previews built G2 -- but not while their cage is
    still in Edit Mode (that G2 pass would freeze Blender between edits): those wait for the cage to leave Edit
    Mode (the timer looks again) or a save -- and the rebuilds put off. One object per call, so an edit made
    meanwhile comes first."""
    from . import subd_brep
    if _busy or _dirty or subd_brep.running():
        return RELEASED
    dragging = _dragging()
    quiet = RELEASED if _dragged[0] and not dragging else SETTLE
    left = quiet - (time.monotonic() - _last_change[0])
    if quiet == SETTLE and not _settling[0]:
        left = max(left, SETTLE - (time.monotonic() - _last_build[0]))
    if left > 0.01:
        return min(left, RELEASED) if dragging else left       # (dragging: look for the release)
    _settling[0] = True
    due = {n for n in _g1 if not _editing(n)}
    rough = _still_drafted(False)
    if due:
        _finish_g1(due, wait=False)
    elif rough:
        _write_exact(rough[0], now=False)
    elif _deferred:
        _finish_next()
    if any(not _editing(n) for n in _g1) or _still_drafted(False) or _deferred:
        return 0.0
    _settling[0] = _dragged[0] = False
    _touched.clear()
    _results.clear()
    return SETTLE if _g1 or _edited_drafts() else None


def _edited_drafts():
    """Are there drafts left, in Edit Mode, that meshdetail has not taken on?"""
    from . import meshdetail
    return any((o := bpy.data.objects.get(n)) is not None and not meshdetail.taken(o) for n in _drafted)


def drafted(obj):
    """obj shows a coarse mesh (store._coarse_first): the exact one is written once things settle."""
    _drafted.add(obj.name)
    store.set_waits(obj, store.W_DRAFT)
    _last_build[0] = time.monotonic()
    _settling[0] = False
    _settle_soon()


def _still_drafted(handed_over=True):
    """The objects whose draft mesh is to be written exactly -- also copies made of one meanwhile, or one renamed
    (the flag on the object says so) -- but not while in Edit Mode: that would be lost when it ends.
    handed_over: also those meshdetail has taken on."""
    from . import meshdetail
    for o in bpy.data.objects:
        # (one showing a preview: its rebuild, put off, writes the mesh)
        if store.waits(o, store.W_DRAFT) and not store.waits(o, store.W_PREVIEW) and store.is_nurbs(o):
            _drafted.add(o.name)
    return [n for n in _drafted if (o := bpy.data.objects.get(n)) is None
            or o.mode != 'EDIT' and (handed_over or not meshdetail.taken(o))]


def _finish_g1(names, wait):
    """SubD bodies drawn from a G1 preview solved G2, and what is built from them built again."""
    for n in names:
        o = bpy.data.objects.get(n)
        if o is None:
            _g1.discard(n)
    _dirty.update(names & _g1)
    _process(final=True, wait=wait)          # (a save waits for it; the settle timer lets it run behind)
    for n in names & _g1:                    # (one that failed stays as it is; the next edit tries again)
        _mark_g1(bpy.data.objects[n], False)


def _finish_next():
    """Rebuild the first (upstream) object whose rebuild was put off, exactly."""
    scene = bpy.context.scene
    _deferred.update(_downstream(_deferred, _dependents_map(scene)))
    order = _order(_deferred, scene)
    _deferred.intersection_update(o.name for o in order)
    for obj in order[:1]:
        _run([obj], scene, False, False, False)
        _finished(obj)


def _finished(obj):
    """obj is not waiting any more, whatever came of its rebuild (its history may be gone: then it shows what
    it holds). One whose solve runs in the background is built when that is done."""
    from . import subd_brep
    _deferred.discard(obj.name)
    if subd_brep.running(obj.name):
        return
    if store.waits(obj, store.W_PREVIEW):
        store.write_mesh(obj, store.get_brep(obj))
        _just_built.add(obj.name)
    store.set_waits(obj, store.W_STALE, False)


def _write_exact(n, now=True):
    """A drafted object's mesh with the exact tessellation. now: here, else handed to meshdetail, which makes it
    in the background and as finely as it is seen."""
    _drafted.discard(n)
    o = bpy.data.objects.get(n)
    if o is None or not store.is_nurbs(o):
        return
    if store.QUICK.get(o.session_uid) == o.get(store.PROP_REV):
        store.set_waits(o, store.W_DRAFT, False)
        return                               # drawn from its nets: exact already
    if store.waits(o, store.W_PREVIEW):
        return                               # (its rebuild, put off, writes it)
    from . import meshdetail
    if not now and meshdetail.takes(o):
        return
    try:
        store.write_mesh(o, store.get_brep(o), exact=True)
        _just_built.add(n)                   # (its mesh update must not rebuild what is built from it)
    except Exception as exc:
        print(f"NURBS history: exact mesh of {n} failed: {exc}")


def settle_now():
    """Everything the live rebuilds left, here and now (before a save, an export): inputs that just changed, the
    rebuilds put off, the SubD bodies drawn from a G1 preview solved G2, the meshes exactly."""
    if _busy:
        return
    scene = bpy.context.scene
    names = {n for n in _g1 | _deferred | _dirty if scene.objects.get(n) is not None}
    g1 = names & _g1
    _g1.intersection_update(names)
    _deferred.clear()
    _dirty.clear()
    if names:
        _dirty.update(names)
        _process(final=True, wait=True)
        for o in filter(None, map(scene.objects.get, names)):
            _finished(o)
        for n in g1 & _g1:
            _mark_g1(scene.objects[n], False)     # (one that failed stays as it is; the next edit tries again)
    for n in _still_drafted():
        _write_exact(n)
    _settling[0] = _dragged[0] = False
    _touched.clear()
    _results.clear()


def finish_now():
    """settle_now when something waits: for operators that read objects as they are (export, Bake)."""
    if _deferred or _dirty or _g1:
        settle_now()


def resume():
    """Undo, redo or a loaded file brought objects back as they were in the middle of a live edit: finish them."""
    for sets in (_deferred, _drafted, _g1):
        sets.clear()
    for o in bpy.data.objects:
        w = store.waits(o)
        if w & (store.W_STALE | store.W_PREVIEW):
            _deferred.add(o.name)
        if w & store.W_DRAFT:
            _drafted.add(o.name)
        if w & store.W_G1:
            _g1.add(o.name)
    if _deferred or _drafted or _g1:
        _settle_soon()


@persistent
def _on_undo(*_):
    """The step may hold an input as it was right after an edit, with the results not rebuilt yet (that runs on
    a timer, after the step was saved): those built in this session whose inputs differ are built again."""
    if _busy:
        return
    scene = bpy.context.scene
    _built.clear()
    resume()
    s = getattr(scene, "nproto_settings", None)
    if s is None or not s.construction_history or not s.live_update or getattr(s, "pause_rebuild", False):
        return
    old = {n for n in _lived if (o := scene.objects.get(n)) is not None and features.has_history(o)
           and _outdated(o)} - _deferred
    if old:
        _dirty.update(old)
        if not bpy.app.timers.is_registered(_process):
            bpy.app.timers.register(_process, first_interval=_DELAY)


def _outdated(obj):
    return obj.get(features.PROP_KEY) != features.build_key(obj)


@persistent
def _on_save(*_):
    settle_now()                             # a draft mesh, a preview or an old result is never saved
    from . import meshdetail
    meshdetail.make_full()                   # ... nor one made coarser because the body was far away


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
    todo = _downstream(names | _deferred, deps)
    errors = []
    _busy = True
    try:
        for obj in _order(todo, scene):
            try:
                features.rebuild(obj, context, force=obj.name in flagged or obj.name in _g1)
                _mark_g1(obj, False)
                _finished(obj)
                _just_built.add(obj.name)
            except Exception as exc:
                _finished(obj)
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
    for hs in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _on_undo not in hs:
            hs.append(_on_undo)


def unregister():
    if _on_depsgraph in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph)
    if _on_save in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(_on_save)
    for hs in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _on_undo in hs:
            hs.remove(_on_undo)
    for t in (_process, _settle, _poll):
        if bpy.app.timers.is_registered(t):
            bpy.app.timers.unregister(t)
