"""SubD to BREP: a Subdivision Surface model (Catmull-Clark on a quad cage)
as a NURBS body with one face per cage face, G1 or G2 across every edge.
(Triangles and n-gons: MacroConverter -- one face per quad, the n-gons split
into the quads of Catmull-Clark's first step, T-junctions where they meet.)

Catmull-Clark's surface is a uniform bicubic B-spline wherever the mesh is
regular. So every face gets even knots (4 spans for G1, 8 for G2) and its CVs
are the cage subdivided that far, borders clamped: the CV rows run on from
face to face as the subdivided mesh does, and the faces ARE the SubD surface
and join with matching curvature (C2) everywhere but in the first span next to
a star point (a vertex where 3, 5 or more edges meet).

There, no bicubic faces can be the surface and also join smoothly, so a few
CVs are solved for instead. One extra knot very close to the star point
(1/512 of the edge, inside the ends Continuity Check leaves out) frees each
face's corner; past it the faces are made to join exactly -- parametrically
C1 (G1) or C2 (G2), linear conditions on the CVs -- while staying as close as
they can to the SubD surface and to the subdivided cage's CVs. The first CVs
of the edges at the point lie in its tangent plane as an affine-regular
n-gon (as Catmull-Clark's tangents do), so the faces meet tangentially at the
point too. One linear solve per star point.

Creases (crease 1.0) are sharp edges: each side follows its own surface. Open
borders are smooth creases; with Keep Corners (the Subdivision modifier's
Boundary Smooth) a border vertex of one face stays put, as a corner.
A border running straight through a vertex (two faces) is no star point: the
faces there are the SubD exactly, so a grid with kept corners is all bicubic."""


import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty
from mathutils import Matrix

from . import features, jobs, store

from . import subd_core as _core
from .subd_core import *  # noqa: F401,F403  (the solver: re-exported, other modules and tests use it from here)
from .subd_core import (_BASIS_CACHE, _CORNER_UV, _basis_cached, _bspline4, _build, _clamping, _masks,  # noqa: F401
                        _scatter, _side_cells, _vertex_points, build)

_core.KERNEL[0] = lambda: store._k()[1]


# -- the cage ----------------------------------------------------------------------
def cage(obj, depsgraph):
    """(V, F, sharp, matrix): the control cage in object space with the
    modifiers before Subdivision applied, its quads, its creased (1.0) and
    open edges, and the object's world matrix."""
    subs = [m for m in obj.modifiers if m.type == 'SUBSURF']
    shown = [m.show_viewport for m in subs]
    for m in subs:
        m.show_viewport = False
    try:
        depsgraph.update()
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
        V = np.array([v.co for v in me.vertices], float)
        F = [tuple(p.vertices) for p in me.polygons]
        cr = me.attributes.get("crease_edge")
        sharp = {tuple(sorted(e.vertices)) for e, d in zip(me.edges, cr.data) if d.value >= 0.999} if cr else set()
        ev.to_mesh_clear()
    finally:
        for m, s in zip(subs, shown):
            m.show_viewport = s
        depsgraph.update()
    F = [tuple(int(x) for x in f) for f in F]
    if all(len(f) == 4 for f in F):                 # (triangles / n-gons: build() splits them, MacroConverter)
        sharp = with_borders(F, sharp)
    return V, F, sharp, obj.matrix_world.copy()


def _plain_cage(obj):
    """Nothing but the Subdivision modifier(s) and what comes after them: the cage is the mesh itself."""
    if obj.data.shape_keys:
        return False
    for m in obj.modifiers:
        if m.type == 'SUBSURF':
            return True
        if m.show_viewport:
            return False
    return True


def live_cage(obj, depsgraph=None):
    """(V, F, sharp) of obj's cage, as cage() gives it, read straight from the mesh (in Edit Mode from the mesh
    being edited) when no modifier comes before Subdivision: nothing re-evaluated, quick enough for a drag."""
    if not _plain_cage(obj):
        return cage(obj, depsgraph or bpy.context.evaluated_depsgraph_get())[:3]
    me = obj.data
    if obj.mode == 'EDIT':
        import bmesh
        bm = bmesh.from_edit_mesh(me)
        bm.verts.ensure_lookup_table()
        V = np.array([v.co for v in bm.verts], float)
        F = [tuple(v.index for v in f.verts) for f in bm.faces]
        lay = bm.edges.layers.float.get("crease_edge")
        sharp = {tuple(sorted(v.index for v in e.verts)) for e in bm.edges if e[lay] >= 0.999} if lay else set()
    else:
        V = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        F = [tuple(p.vertices) for p in me.polygons]
        cr = me.attributes.get("crease_edge")
        sharp = {tuple(sorted(e.vertices)) for e, d in zip(me.edges, cr.data) if d.value >= 0.999} if cr else set()
    F = [tuple(int(x) for x in f) for f in F]
    if all(len(f) == 4 for f in F):
        sharp = with_borders(F, sharp)
    return V, F, sharp


def semi_creases(obj, depsgraph=None):
    """{edge: sharpness} of the cage's semi-sharp edges: a crease below 1 (and above 0) is Blender's sharpness
    10 crease^2, smooth again after that many subdivision steps (crease 1 stays a sharp edge, cage())."""
    def pick(pairs):
        return {e: 10.0 * c * c for e, c in pairs if 1e-6 < c < 0.999}
    if not _plain_cage(obj):
        subs = [m for m in obj.modifiers if m.type == 'SUBSURF']
        shown = [m.show_viewport for m in subs]
        dg = depsgraph or bpy.context.evaluated_depsgraph_get()
        for m in subs:
            m.show_viewport = False
        try:
            dg.update()
            ev = obj.evaluated_get(dg)
            me = ev.to_mesh()
            cr = me.attributes.get("crease_edge")
            out = pick((tuple(sorted(e.vertices)), d.value) for e, d in zip(me.edges, cr.data)) if cr else {}
            ev.to_mesh_clear()
        finally:
            for m, s_ in zip(subs, shown):
                m.show_viewport = s_
            dg.update()
        return out
    me = obj.data
    if obj.mode == 'EDIT':
        import bmesh
        bm = bmesh.from_edit_mesh(me)
        lay = bm.edges.layers.float.get("crease_edge")
        return pick((tuple(sorted(v.index for v in e.verts)), e[lay]) for e in bm.edges) if lay else {}
    cr = me.attributes.get("crease_edge")
    if cr is None:
        return {}
    c = np.empty(len(me.edges))
    cr.data.foreach_get("value", c)
    hit = np.nonzero((c > 1e-6) & (c < 0.999))[0]
    return pick((tuple(sorted(me.edges[i].vertices)), float(c[i])) for i in hit)


def cage_key(obj):
    """Fingerprint of a SubD object's cage and Boundary Smooth: what a live SubD to BREP body is built from."""
    import hashlib
    V, F, sharp = live_cage(obj)
    h = hashlib.sha1(np.round(np.asarray(V, float), 12).tobytes())
    h.update(str(F).encode())
    h.update(str(sorted(sharp)).encode())
    h.update(str(keeps_corners(obj)).encode())
    h.update(str(sorted(semi_creases(obj).items())).encode())
    return h.hexdigest()


def keeps_corners(obj):
    """The object's (last) Subdivision modifier keeps the border corners (Boundary Smooth: Keep Corners)."""
    subs = [m for m in obj.modifiers if m.type == 'SUBSURF']
    return bool(subs) and getattr(subs[-1], "boundary_smooth", "ALL") == 'PRESERVE_CORNERS'


def _length(context, x):
    us = context.scene.unit_settings
    return bpy.utils.units.to_string(us.system, 'LENGTH', x * (us.scale_length or 1.0), precision=3)


_LAST = _core._LAST
LIVE_G1 = [False]      # history's live rebuild: a G2 body whose cage is in Edit Mode is solved G1 (G2 when it leaves)
PREVIEWED = [False]    # set by a live rebuild that built such a G1 preview
LAST_KEY = [None]      # the request key of the last live build (history: what the body now holds)


# -- live rebuilds in the background -----------------------------------------------------
# history asks for the body as the cage is now (request), and if no result for it is ready, starts the solve
# and the B-rep in a second kept worker process (start; subd_core there, without Blender): Blender keeps
# drawing and taking edits meanwhile. (A thread can't do it: Blender lets other Python threads run only now and
# then, one waited 11 s for a 0.5 s solve.) When it is done (take_done, from history's poll timer), history builds
# the body again and the builder takes the ready text. One job per body: an edit made meanwhile is solved
# after it (latest wins).
import threading  # noqa: E402

_SOLVE_LOCK = threading.Lock()
_READY = {}            # request key -> brep text, solved in the background, not built yet
_READY_KEEP = 8
LATEST = {}            # body name -> the last text solved in the background: shown while the next solve runs
_RUNNING = {}          # body name -> request key being solved
_HANDLES = {}          # background job handle -> (body name, key, generation)
_FAILED = set()        # request keys whose background solve failed: built in the foreground (shows the error)
_GEN = [0]             # bumped when a file is loaded: results started before are dropped


def request(src, p):
    """(solve args, key, preview) for a live body built from src with params p, as things are now (main thread).
    preview: a G2 body solved G1 because Edit in G1 is on (LIVE_G1) and the cage is in Edit Mode."""
    import hashlib
    V, F, sharp = live_cage(src)
    g2, degree = p.get("g2", True), p.get("degree")
    preview = bool(g2 and LIVE_G1[0] and src.mode == 'EDIT')
    if preview:
        g2, degree = False, None
    kc = p.get("keep_corners")
    kc = keeps_corners(src) if kc is None else kc
    V = np.asarray(V, float)
    args = (src.name, V, F, sharp, p.get("angle", 0.05), g2, p.get("curvature", 0.02), degree, kc,
            p.get("fast", False), p.get("reuse", True), semi_creases(src), p.get("semi_mode", "LOCAL"))
    h = hashlib.sha1(np.round(V, 12).tobytes())
    h.update(repr((F, sorted(sharp), args[4:11], sorted(args[11].items()), args[12], src.name)).encode())
    return args, h.hexdigest(), preview


def running(name=None):
    return bool(_RUNNING) if name is None else name in _RUNNING


def start(body, key, args):
    """Solve args for body in the background worker (False: one is running for it already; history asks again
    when it ends, so the newest edit is the one solved next)."""
    if body in _RUNNING:
        return False
    name, V, F, sharp, angle, g2, curv, degree, kc, fast, reuse, semi, semi_mode = args
    handle = jobs.submit("subd_solve", ["result"], V=np.asarray(V, float).tolist(), F=[list(f) for f in F],
                         sharp=[list(e) for e in sharp], semi=[[a, b, s_] for (a, b), s_ in semi.items()],
                         args={"name": name, "angle": angle, "g2": g2, "curvature": curv, "degree": degree,
                               "keep_corners": bool(kc), "fast": bool(fast), "reuse": bool(reuse),
                               "semi_mode": semi_mode})
    _RUNNING[body] = key
    _HANDLES[handle] = (body, key, _GEN[0])
    return True


def _keep_ready(key, text):
    _READY.pop(key, None)
    _READY[key] = text
    while len(_READY) > _READY_KEEP:
        _READY.pop(next(iter(_READY)))


def take_done():
    """The finished background solves [(body, key, ok)]: a good text is kept for its key until it is built,
    its nets for the display mesh."""
    out = []
    for handle, res, breps, arrays, err in jobs.poll():
        body, key, gen = _HANDLES.pop(handle, (None, None, None))
        if body is None:
            continue
        if _RUNNING.get(body) == key:
            del _RUNNING[body]
        if gen != _GEN[0]:
            continue
        text = breps.get("result")
        if err is None and text:
            z = arrays.get("nets", {})
            n = len([k for k in z if k.startswith("n")])
            remember_nets(text, [z[f"n{i}"] for i in range(n)], [(z[f"u{i}"], z[f"v{i}"]) for i in range(n)])
            _keep_ready(key, text)
            LATEST[body] = text
        else:
            _FAILED.add(key)
            print(f"NURBS SubD to BREP (background): {err}")
        out.append((body, key, err is None and bool(text)))
    return out


def flush_background():
    """A file was loaded: drop what the old file's bodies left (a thread still running ends unseen)."""
    _GEN[0] += 1
    _READY.clear()
    LATEST.clear()
    _RUNNING.clear()
    _FAILED.clear()
    _HANDLES.clear()


def _solve(obj, V, F, sharp, angle_tol, g2, curv_tol, degree, keep_corners, fast, reuse, checks=True, semi=None,
           semi_mode="LOCAL"):
    """(brep text, nets, knots, stats, conv, worker info) for obj's cage (semi: its semi-sharp edges, None:
    read from obj)."""
    if keep_corners is None:
        keep_corners = keeps_corners(obj)
    if semi is None:
        semi = semi_creases(obj)
    with _SOLVE_LOCK:                     # (one solve at a time: a background one may be running)
        return solve_text(obj.name, V, F, sharp, angle_tol, g2, curv_tol, degree, keep_corners, fast, reuse, checks,
                          semi=semi, semi_mode=semi_mode)


def solve_text(name, V, F, sharp, angle_tol, g2, curv_tol, degree, keep_corners, fast, reuse, checks=True, semi=None,
               semi_mode="LOCAL"):
    """_solve without Blender objects (keep_corners resolved, name: the SubD object's)."""
    def make_brep(patches, tol):
        info, breps = jobs.run("mesh_to_brep", {}, ["result"], xform=None, faces=[], cylinders=[], fillets=[],
                               sweeps=[], patches=patches, tol=tol, persistent=True)
        return info, breps["result"]
    text, nets, knots, st, conv, info = _core.solve(name, V, F, sharp, angle_tol, g2, curv_tol, degree, keep_corners,
                                                    fast, reuse, make_brep, checks, semi=semi, semi_mode=semi_mode)
    remember_nets(text, nets, knots)
    return text, nets, knots, st, conv, info


# -- the body's display mesh -------------------------------------------------------------
# A body as built (no steps on it) is drawn straight from its faces' nets with numpy: ~100x quicker than
# the kernel's tessellation (48k triangles in 6 ms instead of 370), to the same chord, angle and edge
# length tolerances. A body changed by a step (its text no longer the one built here) uses the kernel's.
_NETS = {}             # brep text -> (nets, knots), the last few built
_NETS_KEEP = 6


def remember_nets(text, nets, knots):
    _NETS.pop(text, None)
    _NETS[text] = ([np.asarray(n, float) for n in nets], [(np.asarray(a, float), np.asarray(b, float)) for a, b in knots])
    while len(_NETS) > _NETS_KEEP:
        _NETS.pop(next(iter(_NETS)))


def _grid(Bu, net, Bv):
    """The net on a grid: Bu (i, a) . net (a, b, 3) . Bv (j, b) -> (i, j, 3), as two BLAS products (a
    three-operand einsum ran 5x slower)."""
    X = np.tensordot(Bu, net, axes=(1, 0))                    # (i, b, 3)
    return np.einsum("ibc,jb->ijc", X, Bv, optimize=True)


def _grid_count(net, ku, kv, chord_abs, angle_rad, max_len):
    """Grid lines per direction (nu, nv) meeting the tolerances, from the derivatives on a 9 x 9 grid: the
    edge length from |S'|, the chord (h^2 |S''.n| / 8) and the normal's turn per step (h |S''.n| / |S'|) from
    the bending alone (S''.n: the parametrisation speeding up bends nothing)."""
    pu, pv = int(np.count_nonzero(ku == ku[0])) - 1, int(np.count_nonzero(kv == kv[0])) - 1
    g = np.linspace(0.0, 1.0, 9)
    Bu = {a: _basis_cached(ku, g, a, pu) for a in (0, 1, 2)}
    Bv = {b: _basis_cached(kv, g, b, pv) for b in (0, 1, 2)}
    D = {(a, b): _grid(Bu[a], net, Bv[b]) for a, b in ((1, 0), (0, 1), (2, 0), (0, 2))}
    n = np.cross(D[(1, 0)], D[(0, 1)])
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-300)
    out = []
    for d1, d2 in (((1, 0), (2, 0)), ((0, 1), (0, 2))):
        s1 = np.linalg.norm(D[d1], axis=-1)
        bend = np.abs(np.einsum("ijc,ijc->ij", D[d2], n))
        steps = [float(s1.max()) / max_len if max_len > 0 else 1.0,
                 math.sqrt(float(bend.max()) / (8.0 * chord_abs)),
                 float((bend / np.maximum(s1, 1e-300)).max()) / angle_rad]
        out.append(int(min(max(math.ceil(max(steps)), 2), 96)) + 1)
    return out


def _graded(k):
    """A face's knots halving towards a semi-sharp crease (subd_semi), finer than in halves."""
    br = np.unique(k)
    return len(br) > 2 and float(np.diff(br).min()) < 0.3 and np.count_nonzero(k == k[0]) == 4


SPAN_LINES = 24        # grid lines in one knot span of such a face, at most


def _grid_lines(net, ku, kv, chord_abs, angle_rad, max_len):
    """The grid lines (u, v) a face is drawn on: evenly spaced (_grid_count); on a face by a semi-sharp crease each knot
    span with lines of its own, as its rounding is as narrow as its last spans."""
    if not (_graded(ku) or _graded(kv)):
        nu, nv = _grid_count(net, ku, kv, chord_abs, angle_rad, max_len)
        return np.linspace(0.0, 1.0, nu), np.linspace(0.0, 1.0, nv)
    spans, at = [], []
    for k in (ku, kv):
        br = np.unique(k)
        if len(br) == 2:
            br = np.linspace(0.0, 1.0, 5)
        spans.append(br)
        at.append(np.unique(np.r_[br, 0.5 * (br[:-1] + br[1:])]))
    Bu, Bv = {a: _basis_cached(ku, at[0], a, 3) for a in (0, 1, 2)}, {b: _basis_cached(kv, at[1], b, 3) for b in (0, 1, 2)}
    D = {(a, b): _grid(Bu[a], net, Bv[b]) for a, b in ((1, 0), (0, 1), (2, 0), (0, 2), (1, 1))}
    n = np.cross(D[(1, 0)], D[(0, 1)])
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-300)
    s_ = [np.maximum(np.linalg.norm(D[d], axis=-1), 1e-300) for d in ((1, 0), (0, 1))]
    twist = np.abs(np.einsum("ijc,ijc->ij", D[(1, 1)], n))         # (where creases bend or meet the normal turns by it)
    out = []
    for dr, (d1, d2) in enumerate((((1, 0), (2, 0)), ((0, 1), (0, 2)))):
        s1 = np.linalg.norm(D[d1], axis=-1)
        bend = np.abs(np.einsum("ijc,ijc->ij", D[d2], n))
        need = np.maximum(np.sqrt(bend / (8.0 * chord_abs)), np.hypot(bend / s_[dr], twist / s_[1 - dr]) / angle_rad)
        if max_len > 0:
            need = np.maximum(need, s1 / max_len)
        need = need.max(1 - dr)                                    # lines per unit of this direction's parameter
        br = spans[dr]
        lines = [np.zeros(1)]
        for i, (a, b) in enumerate(zip(br[:-1], br[1:])):
            m = int(min(max(math.ceil((b - a) * float(need[2 * i:2 * i + 3].max())), 1), SPAN_LINES))
            lines.append(np.linspace(a, b, m + 1)[1:])
        out.append(np.concatenate(lines))
    return out


def display_mesh(obj, brep, chord, angle, max_edge):
    """(points, normals, triangles) of a SubD body from its faces' nets, or None (not one built here as it is,
    or its faces can't be told apart): store.write_mesh then tessellates it with the kernel."""
    return _nets_mesh(obj.get(store.PROP_BREP), brep, chord, angle, max_edge)


def preview(obj, text=None, context=None):
    """Show the live body obj as its cage is now, without its steps (Trim, fillets), drawn from its nets; its
    B-rep stays the last finished one. The solved body is kept for the build with the steps. text: show this
    solved body (of the cage a moment ago). -> False when it can't be shown that way (the caller builds it in
    full)."""
    if text is None:
        h = features.history(obj)
        text = features.run(h["op"], h["inputs"], h["params"])[1]
        if text not in _NETS:             # (solved a while ago, its nets dropped since: solve it again)
            text = features.run(h["op"], h["inputs"], h["params"])[1]
        _keep_ready(LAST_KEY[0], text)
    hit = _NETS.get(text)
    if hit is None:
        return False
    nets, knots = hit
    own = features.placed(obj, ("brep_text", text))[1]
    if own is not text:                   # Set Origin / Apply Transform: the feature sits elsewhere in obj
        A = features.placement(obj)
        nets = [n @ A[:3, :3].T + A[:3, 3] for n in nets]
    if sum(e["op"] == "flip_normal" and not e["params"].get("_off") for e in features.stack(obj)) % 2:
        from .steps import flip_text
        own = flip_text(own)
    if own is not text:
        remember_nets(own, nets, knots)
    mesh = _nets_mesh(own, store.brep_from_text(own), *store.tess_settings(context), store.max_edge_setting(context))
    if mesh is None:
        return False
    t = np.linspace(0.0, 1.0, 33)
    edges, cvs = [], []
    for k, (n, (ku, kv)) in enumerate(zip(nets, knots)):
        pu, pv = int(np.count_nonzero(ku == ku[0])) - 1, int(np.count_nonzero(kv == kv[0])) - 1
        tu, tv = (np.union1d(t, k[pk:-pk]) if _graded(k) else t for k, pk in ((ku, pu), (kv, pv)))
        Bu, Bv = _basis_cached(ku, tu, 0, pu), _basis_cached(kv, tv, 0, pv)
        edges += [(Bv @ n[0]).tolist(), (Bv @ n[-1]).tolist(), (Bu @ n[:, 0]).tolist(), (Bu @ n[:, -1]).tolist()]
        cvs.append({"nu": n.shape[0], "nv": n.shape[1], "f": k, "p": n.reshape(-1, 3).tolist()})
    store.write_preview(obj, mesh, {"edges": edges, "nets": cvs, "shared": []})
    return True


def _nets_mesh(text, brep, chord, angle, max_edge):
    hit = _NETS.get(text) if isinstance(text, str) else None
    if hit is None:
        return None
    nets, knots = hit
    faces = brep.faces()
    if len(faces) != len(nets):
        return None
    lo, hi = (np.array(x, float) for x in brep.bounding_box())
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    chord_abs, angle_rad, max_len = chord * diag, math.radians(max(angle, 0.1)), max_edge * diag
    # each face's outward side, from the kernel at its middle; the face it is: the net whose middle that is
    mids = np.array([derivs(n, ku, kv, np.array([0.5]), np.array([0.5]), ((0, 0),))[(0, 0)][0]
                     for n, (ku, kv) in zip(nets, knots)])
    sign = np.zeros(len(nets))
    for f in faces:
        srf = f.surface()
        (u0, u1), (v0, v1) = srf.u_domain(), srf.v_domain()
        um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        p = np.array(srf.evaluate(um, vm), float)
        k = int(np.argmin(np.linalg.norm(mids - p, axis=1)))
        if np.linalg.norm(mids[k] - p) > 1e-6 * diag or sign[k]:
            return None
        net, (ku, kv) = nets[k], knots[k]
        D = derivs(net, ku, kv, np.array([0.5]), np.array([0.5]), ((1, 0), (0, 1)))
        n = np.cross(D[(1, 0)][0], D[(0, 1)][0])
        sign[k] = 1.0 if n @ np.array(f.outward_normal_at_uv(um, vm), float) >= 0 else -1.0
    P, N, T, off = [], [], [], 0
    for net, (ku, kv), sg in zip(nets, knots, sign):
        gu, gv = _grid_lines(net, ku, kv, chord_abs, angle_rad, max_len)
        nu, nv = len(gu), len(gv)
        pu, pv = int(np.count_nonzero(ku == ku[0])) - 1, int(np.count_nonzero(kv == kv[0])) - 1
        Bu = {a: _basis_cached(ku, gu, a, pu) for a in (0, 1)}
        Bv = {b: _basis_cached(kv, gv, b, pv) for b in (0, 1)}
        X0 = np.tensordot(Bu[0], net, axes=(1, 0))
        X = np.einsum("ibc,jb->ijc", X0, Bv[0], optimize=True)
        Su = _grid(Bu[1], net, Bv[0])
        Sv = np.einsum("ibc,jb->ijc", X0, Bv[1], optimize=True)
        nr = sg * np.cross(Su, Sv)
        ln = np.linalg.norm(nr, axis=-1, keepdims=True)
        nr = np.where(ln > 1e-30, nr / np.maximum(ln, 1e-300), 0.0)
        idx = np.arange(nu * nv).reshape(nu, nv) + off
        a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
        tri = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]]) if sg > 0 else np.concatenate([np.c_[a, c, b], np.c_[a, d, c]])
        P.append(X.reshape(-1, 3)); N.append(nr.reshape(-1, 3)); T.append(tri)
        off += nu * nv
    return (np.vstack(P).astype(np.float32), np.vstack(N).astype(np.float32), np.vstack(T).astype(np.int64))


@features.builder("subd_to_brep")
def build_subd_to_brep(inputs, p):
    """Live SubD to BREP: the body again from its SubD object's cage as it is now (only the faces near the
    vertices that moved solved again, see Local Re-solve)."""
    src = inputs[0][0]
    args, key, preview = request(src, p)  # (G1 while its cage is in Edit Mode and Edit in G1 is on)
    if preview:
        PREVIEWED[0] = True
    LAST_KEY[0] = key
    text = _READY.pop(key, None)          # solved in the background already
    if text is None:
        _FAILED.discard(key)
        with _SOLVE_LOCK:
            text = solve_text(*args[:11], checks=False, semi=args[11], semi_mode=args[12])[0]
    return ("brep_text", text)


def convert(context, obj, angle_tol=0.05, g2=True, curv_tol=0.02, degree=None, keep_corners=None, fast=False,
            reuse=True, live=False, semi_mode="LOCAL"):
    """(new NURBS object, summary text, note) for a SubD (or any quad) mesh object. keep_corners: the border
    corners stay put (None: as the object's Subdivision modifier's Boundary Smooth says). reuse: start from the
    object's last conversion and solve again only near the vertices that moved since. live: the body keeps
    its construction history: it follows the SubD's cage (edits, also in Edit Mode) and its creases."""
    M = obj.matrix_world.copy()
    V, F, sharp = live_cage(obj, context.evaluated_depsgraph_get())
    text, nets, knots, st, conv, info = _solve(obj, V, F, sharp, angle_tol, g2, curv_tol, degree, keep_corners,
                                               fast, reuse, semi_mode=semi_mode)
    new = store.new_object_text(context, obj.name + " BREP", text, Matrix(M))
    if live:
        features.record(new, "subd_to_brep", [(obj, "")],
                        {"angle": angle_tol, "g2": g2, "curvature": curv_tol, "degree": degree,
                         "keep_corners": keep_corners, "fast": fast, "reuse": reuse, "semi_mode": semi_mode})
    for coll in obj.users_collection:
        if new.name not in coll.objects:
            coll.objects.link(new)
    if context.collection and new.name in context.collection.objects and context.collection not in obj.users_collection:
        context.collection.objects.unlink(new)
    for mat in obj.data.materials:
        new.data.materials.append(mat)
    if st["star_points"]:
        scale = abs(np.linalg.det(np.asarray(M)[:3, :3])) ** (1 / 3) or 1.0
        pieces = f"of degree {st['degree']}"
        layout = f"{st['split']} {pieces} by the {st['star_points']} star points, the rest bicubic"
        near = (f"within {_length(context, st['deviation'] * scale)} of the SubD surface "
                f"(exactly on it on the bicubic faces)")
        at_points = f" ({st['normal_all']:.3f}° at the star points)" if st["normal_all"] > st["normal"] + 5e-4 else ""
    else:
        layout, near, at_points = ("bicubic" if st.get("semi_edges") else "one bicubic span each"), "exactly the SubD surface", ""
    tj = f" ({st['t_junctions']} T-junctions by the n-gons)" if st["t_junctions"] else ""
    if st.get("semi_refined"):
        tj += (f" · {st['semi_edges']} semi-sharp edges: the cage subdivided {st['semi_refined']} time"
               f"{'s' if st['semi_refined'] > 1 else ''} first (Refine Cage)")
    elif st.get("semi_edges"):
        tj += f" · {st['semi_edges']} semi-sharp edges"
        if st.get("semi_split"):
            tj += f", {st['semi_split']} cage faces split for them by star points"
    loc = (st.get("solver") or {}).get("local")
    if loc and not loc["fallback"]:
        tj += f" · {loc['faces']} of {loc['of']} star faces solved again"
    summary = (f"{len(nets)} faces{tj} · {layout} · {st['cvs']:,} CVs · G1 within {st['normal']:.3f}°{at_points}"
               + (f" · G2 within {100 * st['curvature']:.2f}%" if g2 else "") + f" · {near}")
    notes = [] if info.get("solid") or conv.open else ["the faces did not close into a solid"]
    if st["fallback"]:
        notes.append(f"the exact solve failed ({st['fallback']}): joined by the earlier method")
    if st.get("semi_ignored"):
        notes.append(f"{st['semi_ignored']} semi-sharp edges counted as smooth: they could not be solved "
                     f"({st['semi_failed']})")
    if st.get("semi_limited"):
        notes.append(f"{st['semi_limited']} semi-sharp edges rounded a little more than the SubD: on faces this small "
                     f"their own rounding would be too fine to sew")
    if st.get("semi_refine_limit"):
        notes.append(f"Refine Cage would take {st['semi_refine_limit']} steps for these creases "
                     f"({4 ** st['semi_refine_limit']:,}x the faces): Local Split used")
    if st["layout_fallback"]:
        notes.append(f"the n-gons could not be joined to the quads ({st['layout_fallback']}): every face split by "
                     f"one subdivision step")
    if st["normal"] > angle_tol + 1e-9:
        notes.append(f"G1 {st['normal']:.3f}°, not {angle_tol:.3f}°")
    if g2 and st["curvature"] > curv_tol + 1e-9:
        notes.append(f"G2 {100 * st['curvature']:.1f}%, not {100 * curv_tol:.1f}%")
    note = "; ".join(notes) or None
    return new, summary, note


class NPROTO_OT_subd_to_brep(bpy.types.Operator):
    """Convert the selected SubD models (Subdivision Surface on a cage) to NURBS bodies:
    one face per cage quad, each bicubic (the SubD exactly) but by star points, where faces
    of degree 6 or 5 (G2) or 5 (G1) join exactly; triangles and n-gons split into quads
    (meeting the quads beside them at T-junctions); creases (1.0) as sharp edges. The meshes
    are kept (hidden)"""
    bl_idname = "nproto.subd_to_brep"
    bl_label = "SubD to BREP"
    bl_options = {'REGISTER', 'UNDO'}

    continuity: EnumProperty(
        name="Continuity", default="G2",
        items=[("G1", "G1", "Tangent across every edge, lighter: the faces by star points (degree 5, 10 x 10 CVs) "
                            "are solved so their normals agree exactly; the bending may differ there"),
               ("G2", "G2", "Tangent and bending alike across every edge: the faces by star points (degree 6 "
                            "or 5, see Degree) are solved so normals and curvature agree exactly")])
    degree: EnumProperty(
        name="Degree", default="6",
        items=[("6", "6 · Closer", "G2 faces by star points of degree 6 (12 x 12 CVs): about half as far from the "
                                   "SubD surface as degree 5"),
               ("5", "5 · Lighter", "G2 faces by star points of degree 5 (10 x 10 CVs, as many as G1): about 30 % "
                                    "fewer CVs and a faster solve, still exactly G2, about twice as far from the "
                                    "SubD surface")])
    angle: FloatProperty(name="Angle", default=0.05, min=0.005, max=1.0, precision=3, step=1,
                         description="Report a join whose faces' normals differ more than this along a smooth "
                                     "edge (degrees; Continuity Check's default is 0.1)")
    curvature: FloatProperty(name="Curvature %", default=2.0, min=0.1, max=20.0, precision=1,
                             description="G2: report a join whose curvature differs more than this, in percent of "
                                         "the faces' largest curvature (as Continuity Check measures it)")
    boundary: EnumProperty(
        name="Boundary Smooth", default="MODIFIER",
        items=[("MODIFIER", "Per Object (its Modifier)", "Each object as its own Subdivision modifier's Boundary "
                                                         "Smooth says: All or Keep Corners"),
               ("ALL", "All Objects: Smooth All", "Every selected object: the open borders smoothed, their corners "
                                                  "rounded (whatever its modifier says)"),
               ("PRESERVE_CORNERS", "All Objects: Keep Corners", "Every selected object: the open borders smoothed "
                                                                 "but their corners (a vertex of one face) kept in "
                                                                 "place, whatever its modifier says; a grid then "
                                                                 "converts to bicubic faces only, as a NURBS surface "
                                                                 "would be")])
    live: BoolProperty(name="Live Link", default=True,
                       description="The body keeps following its SubD: move cage vertices (also in Edit Mode) or "
                                   "change creases and it is built again, only near what moved (Local Re-solve); "
                                   "trims and fillets on it are applied again on top. Bake it to cut the link")
    reuse: BoolProperty(name="Local Re-solve", default=True,
                        description="Converting the same SubD again after moving some cage vertices: only the "
                                    "faces near them are solved again, the rest kept from the last conversion "
                                    "(still exact; same faces, creases and settings, else all of it)")
    fast: BoolProperty(name="Fast", default=False,
                       description="G2: shape each star point's first ring of CVs directly (one curvature shared by "
                                   "its faces) and solve only the rest: about a third faster, still exactly G2; "
                                   "on some cages closer to the SubD, on others up to twice as far. Not used on "
                                   "cages with triangles or n-gons")
    semi_mode: EnumProperty(
        name="Semi-Sharp at Star Points", default="LOCAL",
        items=[("LOCAL", "Local Split", "Where a semi-sharp crease (below 1.0) reaches a star point, split only the "
                                        "faces there, towards the star point: about three small faces more per "
                                        "face and subdivision step the crease lasts (crease 0.5: 3 steps)"),
               ("REFINE", "Refine Cage", "Where a semi-sharp crease reaches a star point, subdivide the whole cage "
                                         "until the crease has gone smooth, then convert: the same surface in "
                                         "faces of one size, 4x as many per step. Up to two steps (crease 0.44); "
                                         "Local Split beyond, and on cages with triangles or n-gons")])
    hide_original: BoolProperty(name="Hide Meshes", default=True,
                                description="Hide the SubD objects in the viewport and in renders (they stay)")

    def invoke(self, context, event):
        """Ask first: G1 or G2 (and the rest), then convert."""
        return context.window_manager.invoke_props_dialog(self, width=320, title="SubD to BREP",
                                                          confirm_text="Convert")

    def draw(self, context):
        col = self.layout.column()
        col.use_property_split = True
        col.prop(self, "continuity", expand=True)
        col.prop(self, "angle")
        if self.continuity == "G2":
            col.prop(self, "degree", expand=True)
            col.prop(self, "fast")
            col.prop(self, "curvature")
        col.prop(self, "boundary")
        col.prop(self, "semi_mode")
        col.prop(self, "reuse")
        col.prop(self, "live")
        col.prop(self, "hide_original")

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and any(o.type == 'MESH' and not store.is_nurbs(o)
                                                for o in context.selected_objects)

    def execute(self, context):
        srcs = [o for o in context.selected_objects if o.type == 'MESH' and not store.is_nurbs(o)]
        made, lines, warn = [], [], []
        for src in srcs:
            try:
                g2 = self.continuity == "G2"
                new, summary, note = convert(context, src, self.angle, g2=g2, curv_tol=self.curvature / 100.0,
                                             degree=int(self.degree) if g2 else None,
                                             keep_corners=None if self.boundary == "MODIFIER"
                                             else self.boundary == "PRESERVE_CORNERS",
                                             fast=g2 and self.fast, reuse=self.reuse, live=self.live,
                                             semi_mode=self.semi_mode)
            except (jobs.JobError, RuntimeError, np.linalg.LinAlgError) as exc:
                warn.append(f"{src.name}: not converted ({exc})")
                continue
            made.append((src, new))
            lines.append(f"{new.name}: {summary}")
            if note:
                warn.append(f"{src.name}: {note}")
        if not made:
            self.report({'WARNING'}, "; ".join(warn) or "Nothing converted")
            return {'CANCELLED'}
        for o in context.selected_objects:
            o.select_set(False)
        for src, new in made:
            if self.hide_original:
                src.hide_set(True)
                src.hide_render = True
            new.select_set(True)
        context.view_layer.objects.active = made[-1][1]
        self.report({'WARNING'} if warn else {'INFO'}, "SubD to BREP: " + "; ".join(lines + warn))
        return {'FINISHED'}


def menu_convert(self, context):
    self.layout.operator(NPROTO_OT_subd_to_brep.bl_idname, text="NURBS Body from SubD (NURBS Proto)", icon='MOD_SUBSURF')


classes = (NPROTO_OT_subd_to_brep,)


def register():
    bpy.types.VIEW3D_MT_object_convert.append(menu_convert)
    if display_mesh not in store.MESH_SOURCES:
        store.MESH_SOURCES.append(display_mesh)


def unregister():
    jobs.shutdown()                       # (the worker kept for SubD to BREP)
    bpy.types.VIEW3D_MT_object_convert.remove(menu_convert)
    if display_mesh in store.MESH_SOURCES:
        store.MESH_SOURCES.remove(display_mesh)
