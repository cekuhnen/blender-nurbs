"""Bodies measured in worker processes, for the selection readout (measureinfo).

Exact volumes take the kernel some 30 ms a body: with a whole assembly selected (as it is after an import) the view
stood still for many seconds before its first redraw. want() names the bodies whose measures are missing; a timer
hands them to a few workers and puts what comes back into DONE, never waiting. Only what is still wanted is sent."""

import json
import os
import shutil
import tempfile
import time

import bpy

from . import jobs, store

MAX_WORKERS = 4
BODIES_EACH = 30        # a worker more per so many bodies
AHEAD = 2               # bodies sent to a worker at once (it never stands idle between two)
TIMEOUT = 60.0          # s without an answer: the kernel hangs on that body
TICK = 0.05
SHOW = 0.3              # s between two redraws of the count

DONE = {}               # object session_uid -> (B-rep revision, kernel/massprops.measures of it, or {"error"})
_wanted = {}            # session_uid -> (name, revision), in the order to measure
_run = {"servers": [], "dir": None, "shown": 0.0, "n": 0}


def known(obj):
    """The measures of obj's B-rep if they are there, else None."""
    hit = DONE.get(obj.session_uid)
    return hit[1] if hit is not None and hit[0] == obj.get(store.PROP_REV, 0) else None


def keep(obj, m):
    DONE[obj.session_uid] = (obj.get(store.PROP_REV, 0), m)


def want(objs):
    """Measure these bodies (and no others any more) in the background."""
    _wanted.clear()
    for o in objs:
        _wanted[o.session_uid] = (o.name, o.get(store.PROP_REV, 0))
    if _wanted and not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=0.0)


def busy():
    return bool(_run["servers"])


def _start():
    n = min(MAX_WORKERS, max(1, (os.cpu_count() or 1) - 2), 1 + len(_wanted) // BODIES_EACH)
    _run["dir"] = tempfile.mkdtemp(prefix="nproto_measure_")
    _run["servers"] = [[jobs._AsyncServer(), [], time.monotonic()] for _ in range(n)]      # [server, sent, last heard]


def stop():
    """End the workers (all is measured, another file, the add-on goes)."""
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


def halt():
    """Measure nothing more; what is done stays known."""
    _wanted.clear()
    stop()


def flush():
    halt()
    DONE.clear()


def _send(slot, uid, name, rev):
    """One body to a worker; False when it is gone or has changed."""
    obj = bpy.data.objects.get(name)
    if obj is None or obj.session_uid != uid or not store.is_nurbs(obj) or obj.get(store.PROP_REV, 0) != rev:
        return False
    _run["n"] += 1
    path = os.path.join(_run["dir"], str(_run["n"]))
    with open(path + ".sm", "w", newline="\n") as f:
        f.write(obj[store.PROP_BREP])
    with open(path + ".json", "w") as f:
        json.dump({"op": "measure", "brep": path + ".sm"}, f)
    if not slot[1]:
        slot[2] = time.monotonic()
    slot[1].append((uid, name, rev, path))
    slot[0].proc.stdin.write((path + ".json\n").encode())
    slot[0].proc.stdin.flush()
    return True


def _collect(slot):
    """Take a worker's answers. False: it died or hangs (on the first body it had; the others are sent again)."""
    lines = slot[0].lines()
    alive = True
    for line in lines:
        if line is None:
            alive = False
            break
        if not slot[1]:
            continue
        uid, _, rev, path = slot[1].pop(0)
        slot[2] = time.monotonic()
        res = json.loads(line)
        DONE[uid] = (rev, res["result"] if res.get("ok") else {"error": res.get("error", "kernel error")})
        for end in (".sm", ".json"):
            os.remove(path + end)
    if alive and slot[1] and time.monotonic() - slot[2] > TIMEOUT:
        alive = False
    if not alive and slot[1]:
        uid, _, rev, _ = slot[1].pop(0)
        DONE[uid] = (rev, {"error": "the kernel crashed measuring it"})
    return alive


def _tick():
    try:
        return _step()
    except Exception as exc:
        print("NURBS measuring in the background:", exc)
        for uid, (_, rev) in _wanted.items():          # (no endless tries: these say so in the readout)
            DONE.setdefault(uid, (rev, {"error": "can't be measured"}))
        _wanted.clear()
        stop()
        _redraw()
        return None


def _step():
    if _wanted and not _run["servers"]:
        _start()
    for k, slot in enumerate(_run["servers"]):
        if not _collect(slot):
            slot[0].proc.kill()
            for uid, name, rev, _ in slot[1]:
                _wanted.setdefault(uid, (name, rev))
            _run["servers"][k] = [jobs._AsyncServer(), [], time.monotonic()]
    sent = {b[0] for slot in _run["servers"] for b in slot[1]}
    todo = [u for u, (_, rev) in _wanted.items() if u not in sent and DONE.get(u, (None,))[0] != rev]
    for _ in range(AHEAD):
        for slot in _run["servers"]:
            while todo and len(slot[1]) < AHEAD:
                uid = todo.pop(0)
                if _send(slot, uid, *_wanted[uid]):
                    break
                _wanted.pop(uid)
    if not any(slot[1] for slot in _run["servers"]):
        _wanted.clear()
        stop()
        _redraw()
        return None
    if time.monotonic() - _run["shown"] > SHOW:
        _redraw()
    return TICK


def _redraw():
    _run["shown"] = time.monotonic()
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == 'VIEW_3D':
                a.tag_redraw()


import atexit  # noqa: E402
atexit.register(stop)
