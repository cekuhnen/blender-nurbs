"""History stack steps: in-place operations replayed on top of an object's
base geometry (its own feature, or a snapshot). Each applier takes the
current brep text (object local space) and returns the new text."""

import json
import math

from mathutils import Matrix, Vector

from . import geom, jobs, store


def _world(obj):
    return geom.world_matrix(obj)


_UNIT = {"METERS": (1.0, " m"), "KILOMETERS": (1e3, " km"), "CENTIMETERS": (1e-2, " cm"),
         "MILLIMETERS": (1e-3, " mm"), "MICROMETERS": (1e-6, " µm"), "MILES": (1609.344, " mi"),
         "FEET": (0.3048, "'"), "INCHES": (0.0254, '"'), "THOU": (2.54e-5, " thou")}


def length_text(x, signed=False):
    """A length (metres) in the scene's units, as the feature panel shows it
    (2" not 0.0508): the history rows' labels. The scene's Length unit when
    it is fixed, else Blender's adaptive / separate units. signed: a leading
    '+' on positive lengths."""
    import bpy
    x = float(x)
    try:
        us = bpy.context.scene.unit_settings
        if us.system == 'NONE':
            raise LookupError
        v = x * (us.scale_length or 1.0)
        u = _UNIT.get(us.length_unit)
        if u is not None and not us.use_separate:
            s = f"{v / u[0]:.4g}{u[1]}"
        else:
            s = bpy.utils.units.to_string(us.system, 'LENGTH', v, precision=4, split_unit=us.use_separate)
    except Exception:
        s = f"{x:.4g}"
    return "+" + s if signed and x > 0 else s


def untrimmed_cutters(cutters):
    """Cutting surfaces as their UNTRIMMED surface. Used when cutting with the
    trimmed one fails -- e.g. two surfaces trimmed by each other: the cutter's
    hole lies exactly on the cut, so the trimmed cutter barely touches it."""
    out = {}
    for k, src in cutters.items():
        if isinstance(src, tuple) or store.PROP_UNTRIM not in src:
            out[k] = src
        else:
            out[k] = (src[store.PROP_UNTRIM], jobs.xform(src))
    return out


def cutter_curve_json(kc, projection, view, up=None, sketch=None):
    """Worker data of a cutting curve for Trim / Split. CURVE: a planar curve
    projects along its own normal, a straight line along its sketch normal
    (`sketch`, see sketch_normal), others along the view; a curve lying on
    the surface cuts along itself ("auto"). SURFACE: always along itself.
    up: the curve object's Z axis (world): the sketch normal points its way,
    so a one-sided trim (reach FRONT) goes where the blue axis points. A
    known sketch normal is the up direction itself."""
    cj = jobs.curve_json(kc)
    if projection == "CURVE":
        if sketch is not None:
            up = sketch
        d = geom.cutter_direction(kc, view if sketch is None else sketch)
        if up is not None and Vector(up).length > 1e-9 and abs(d.dot(Vector(up).normalized())) > 0.1:
            d = d if d.dot(Vector(up)) > 0 else -d
        cj["dir"] = list(d)
    cj["pull"] = True if projection == "SURFACE" else ("auto" if projection == "CURVE" else False)
    return cj


def sketch_normal(obj, kc, target=None, view=None):
    """World normal of the plane a cutting curve (kc, world) was sketched on:
    the one the Line / CV Curve tool recorded (while the curve still lies in
    that plane), else the plane of a flat face of `target` the curve lies in
    (of several, the one facing the view most: a line drawn on a face, even
    where it crosses holes and gaps of the part). None when unknown."""
    import numpy as np
    P = np.array(geom.sample_curve(kc, 24), float)
    size = float(np.linalg.norm(P.max(axis=0) - P.min(axis=0))) or 1.0
    if getattr(obj, "type", None) == 'CURVE' and store.PROP_SKETCH_N in obj:
        n = obj.matrix_world.to_3x3().inverted_safe().transposed() @ Vector(tuple(obj[store.PROP_SKETCH_N]))
        if n.length > 1e-12:
            n.normalize()
            if np.abs((P - P[0]) @ np.array(n)).max() <= 1e-5 * size:
                return n
    if target is None or not store.is_nurbs(target):
        return None
    from .snapping import _plane_of
    M = np.array(geom.world_matrix(target), float)
    R, t = M[:3, :3], M[:3, 3]
    try:
        Ri = np.linalg.inv(R)
        b = store.get_brep(target)
        lo, hi = (np.array(v, float) for v in b.bounding_box())
    except Exception:
        return None
    tsize = float(np.linalg.norm(hi - lo)) or 1.0
    Pl = (P - t) @ Ri.T
    v = None if view is None else np.array(view, float)
    best = None
    for f in b.faces():
        pl = _plane_of(f, tsize)
        if pl is None:
            continue
        o, n = pl
        if np.abs((Pl - o) @ n).max() > 1e-4 * tsize:
            continue
        nw = Ri.T @ n
        nw /= np.linalg.norm(nw) or 1.0
        score = abs(float(nw @ v)) if v is not None else 1.0
        if best is None or score > best[0] + 1e-9:
            best = (score, nw)
    return Vector(tuple(best[1])) if best else None


def curve_up(obj):
    """World Z axis of a curve object (its sketch normal); None for surfaces."""
    if getattr(obj, "type", None) != 'CURVE':
        return None
    return (obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()


def extended_notes(extended, curve_inputs, surfaces, target_name):
    """Report lines for what a trim / split job extended. curve_inputs: the
    (object, ref) of each curve in job order; surfaces: {job key: object}."""
    out = []
    for e in extended or []:
        if "curve" in e:
            o, r = curve_inputs[e["curve"]]
            ends = "both ends" if len(e["ends"]) > 1 else "its " + e["ends"][0]
            out.append(f"{o.name}{'' if r == 'S0' else ' ' + r}: extended at {ends} to cut across {target_name}")
        else:
            o = surfaces[e["surface"]]
            name = o.name if hasattr(o, "name") else e["surface"]
            out.append(f"{name}: extended at " + ", ".join(e["edges"]) + f" to cut across {target_name}")
    return out


def run_trim(target, cutters, outs, **kw):
    try:
        return jobs.run("trim", {"target": target, **cutters}, outs, cutter_breps=list(cutters), **kw)
    except jobs.JobError:
        alt = untrimmed_cutters(cutters)
        if not cutters or all(alt[k] is cutters[k] for k in cutters):
            raise
        return jobs.run("trim", {"target": target, **alt}, outs, cutter_breps=list(alt), **kw)


def trim_ahead(target, cutters, outs, **kw):
    """Start run_trim's job now; run_trim with the same arguments then takes its result."""
    jobs.ahead("trim", {"target": target, **cutters}, outs, cutter_breps=list(cutters), **kw)


def trim_regions(target, cutters, **kw):
    """The regions a trim would cut `target` into, for marking before it is
    committed: [{"text": local brep text, "point": world point inside it,
    "side": its side of the cutters}], and the index of the clicked one."""
    try:
        info, breps = jobs.run("split", {"target": target, **cutters}, [], cutter_breps=list(cutters), **kw)
    except jobs.JobError:
        alt = untrimmed_cutters(cutters)
        if not cutters or all(alt[k] is cutters[k] for k in cutters):
            raise
        info, breps = jobs.run("split", {"target": target, **alt}, [], cutter_breps=list(alt), **kw)
    regions = [{"text": breps[f"region{i}"], "point": info["points"][i], "side": info["sides"][i]}
               for i in range(info["regions"])]
    return regions, info["picked"], info


def region_mesh(text, M):
    """World triangles (n, 3, 3) and outline segments (m, 2, 3) of a region,
    coarse: only for the trim preview overlay."""
    import numpy as np
    b = store.brep_from_text(text)
    lo, hi = (np.array(v) for v in b.bounding_box())
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    a, _ = store.mesh_arrays(store._k()[0], b, chord_height_tolerance=0.002 * diag, curve_angle_tolerance_deg=10.0,
                             surface_angle_tolerance_deg=15.0, allow_partial=True, return_failures=True)
    P = np.asarray(a["points"], float)
    f = np.asarray(a["faces"])
    tris, i = [], 0
    while i < len(f):
        c = int(f[i])
        poly = f[i + 1:i + 1 + c]
        tris += [(poly[0], poly[k], poly[k + 1]) for k in range(1, c - 1)]
        i += 1 + c
    T = np.array(tris, int).reshape(-1, 3)
    Mw = np.array(M, float)
    W = P @ Mw[:3, :3].T + Mw[:3, 3]
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(E, axis=0, return_counts=True)
    border = uniq[cnt == 1]
    return W[T].astype(np.float32), W[border].astype(np.float32)


def apply_trim(obj, text, inputs, p):
    from . import features
    M = _world(obj)
    ref = M @ Vector(p["ref_local"])
    nrm = (M.to_3x3() @ Vector(p.get("normal_local", (0, 0, 1)))).normalized()
    view = (M.to_3x3() @ Vector(p.get("view_local", (0, 0, -1)))).normalized()
    curves, cutters = [], {}
    for src, ref_s in inputs:
        if ref_s == "SURF":
            cutter = src
            if features.depends_on(src, obj):
                # two surfaces trimmed by each other: the cutter's trimmed shape is
                # itself cut by this surface, so whichever of the two rebuilds first
                # would cut with the other's OLD shape (and the pair stops following
                # its inputs). Cut with its untrimmed shape as it is now.
                try:
                    bt = features.base_text(src)
                except Exception:
                    bt = None
                if bt:
                    cutter = (bt, jobs.xform(src))
            cutters[f"c{len(cutters)}"] = cutter
        else:
            kc = features.input_curve(src, ref_s)
            sk = sketch_normal(src, kc, obj, view) if p.get("sketch") and p.get("projection", "CURVE") == "CURVE" \
                else None
            curves.append(cutter_curve_json(kc, p.get("projection", "CURVE"), view, curve_up(src), sk))
    proj = p.get("projection", "CURVE")
    if proj in ("NORMAL", "CURVE", "SURFACE"):
        d = nrm
    elif proj == "VIEW":
        d = view
    else:
        d = Vector({"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[proj])
    action = p.get("action", "KEEP")
    _, breps = run_trim((text, jobs.xform(obj)), cutters, [action],
                        curves=curves, direction=list(d.normalized()),
                        ref_point=list(ref), action=action, scope=p.get("scope", "THROUGH"), side=p.get("side"),
                        extend=bool(p.get("extend", False)), reach=p.get("reach", "BOTH"),
                        through=bool(p.get("through", False)),
                        marks=[[list(M @ Vector(mk[0]))] + list(mk[1:]) for mk in p.get("marks_local") or []])
    return breps[action]


PROP_RIMS = "nproto_rims"


def _mids_key(mids_local):
    return json.dumps([[round(float(x), 6) for x in m] for m in mids_local])


def store_rims(obj, mids_local, info, Mi=None, text=None):
    """Keep what an edge fillet step made, keyed by the step's edges, for its
    panel: its faces (a point inside each, local, and the key of the surface
    under it from the step's result `text`: highlighted while the step is
    open), what became of its rims (closed edges), and whether every face of
    the fillet is a rim (then the Class-A settings have nothing to do).
    Also "rims": the whole smooth rims among the picks (kernel/rimpick.py), by
    which a rebuild finds them again; a rebuild that followed them keeps them."""
    try:
        d = json.loads(obj.get(PROP_RIMS, "{}"))
    except ValueError:
        d = {}
    key = _mids_key(mids_local)
    if Mi is None:
        Mi = _world(obj).inverted()
    entry = {}
    if info.get("rims") is not None:
        entry["rims"] = [{"picks": r["picks"], "pts": [[float(x) for x in (Mi @ Vector(q))] for q in r["pts"]]}
                         for r in info["rims"]]
    elif (d.get(key) or {}).get("rims") is not None:
        entry["rims"] = d[key]["rims"]
    if info.get("rings"):
        entry.update(rings=info["rings"], only=bool(info.get("rims_only")))
    if info.get("new_faces"):
        entry["faces"] = [[float(x) for x in (Mi @ Vector(p))] for p in info["new_faces"]]
        if text:
            # the surface under each face too: a later step that trims the face (a
            # chamfer cutting its end off) keeps its surface, not that one point
            try:
                from . import subsel
                entry["keys"] = subsel.face_keys(store.brep_from_text(text), entry["faces"])
            except Exception as exc:
                print("NURBS fillet face keys:", exc)
    if entry:
        d[key] = entry
    else:
        d.pop(key, None)
    if d:
        obj[PROP_RIMS] = json.dumps(d)
    elif PROP_RIMS in obj:
        del obj[PROP_RIMS]


PROP_MADE = "nproto_step_made"


def _made_key(op, p, inputs=()):
    """The id of a step by what it is: its op, settings (mute aside) and the
    names of its input objects (two Imprints with the same settings differ
    by what they imprint)."""
    import hashlib
    s = json.dumps([{k: v for k, v in p.items() if k != "_off"}, list(inputs)], sort_keys=True, default=str)
    return op + ":" + hashlib.md5(s.encode()).hexdigest()[:16]


def step_input_names(obj, k, n):
    """Names of the n input objects of stack step k of obj."""
    names = []
    for i in range(n):
        src = obj.get(f"nproto_sin_{k}_{i}")
        names.append(src.name if src is not None else "")
    return names


def changed_faces(text_in, text_out):
    """(local points, surface keys) of the faces of text_out that are new or
    changed against text_in: a face counts as unchanged when a face of
    text_in has the same surface, as many edges and the same corners (its
    vertices; a hole healed or a rim cut changes the edges, a face grown or
    merged its corners)."""
    import numpy as np
    from . import subsel

    def faces_of(text):
        b = store.brep_from_text(text)
        out = []
        for f in b.faces():
            V = np.array([v.point() for v in f.vertices()], float).reshape(-1, 3)
            out.append((f, (subsel.surface_key(f), len(f.edges()), len(V)), V[np.lexsort(V.T[::-1])]))
        return b, out
    _, before = faces_of(text_in)
    b, after = faces_of(text_out)
    lo, hi = (np.array(v, float) for v in b.bounding_box())
    tol = 1e-6 * (float(np.linalg.norm(hi - lo)) or 1.0)

    def same(V, W):         # the same corners, in any order
        return all(float(np.linalg.norm(W - v, axis=1).min()) < tol for v in V) if len(V) else True
    pts, keys = [], []
    for f, k, V in after:
        if any(k == k0 and same(V, V0) for _, k0, V0 in before):
            continue
        ip = f.interior_point()
        pts.append([float(x) for x in ((ip.x, ip.y, ip.z) if hasattr(ip, "x") else ip)])
        keys.append(k[0])
    return pts, keys


def changed_edges(text_in, text_out):
    """Local middle points of the edges of text_out that are new against
    text_in: not an edge of text_in, nor a piece of one (an edge the new
    ones split counts as old)."""
    import numpy as np
    bi, bo = store.brep_from_text(text_in), store.brep_from_text(text_out)
    lo, hi = (np.array(v, float) for v in bo.bounding_box())
    tol = 1e-6 * (float(np.linalg.norm(hi - lo)) or 1.0)
    old = [(e, *(np.array(v, float) for v in e.bounding_box())) for e in bi.edges()]
    out = []
    for e in bo.edges():
        t0, t1 = e.parameter_range()
        Q = [np.array(e.point_at(t0 + f * (t1 - t0)), float) for f in (0.1, 0.3, 0.5, 0.7, 0.9)]
        if not any(all(np.all(q >= blo - tol) and np.all(q <= bhi + tol) for q in Q)
                   and all(f.closest_point(tuple(map(float, q)))[2] < tol for q in Q)    # (point, t, distance)
                   for f, blo, bhi in old):
            out.append([float(x) for x in Q[2]])
    return out


def store_made(obj, op, p, text_in, text_out, inputs=(), edges=False):
    """Keep what a step made, keyed by the step (_made_key): the faces it
    made or changed (changed_faces), or with edges the new edges
    (changed_edges); highlighted while it is open in the panel. Entries of
    steps no longer in the stack are dropped."""
    try:
        d = json.loads(obj.get(PROP_MADE, "{}"))
    except ValueError:
        d = {}
    if edges:
        entry = {"edges": changed_edges(text_in, text_out)}
    else:
        pts, keys = changed_faces(text_in, text_out)
        entry = {"faces": pts, "keys": keys}
    d[_made_key(op, p, inputs)] = entry
    try:
        live = {_made_key(e["op"], e.get("params") or {}, step_input_names(obj, k, len(e.get("refs") or [])))
                for k, e in enumerate(json.loads(obj.get("nproto_stack", "[]")))}
        d = {k: v for k, v in d.items() if k in live}
    except (ValueError, TypeError, KeyError):
        pass
    obj[PROP_MADE] = json.dumps(d)


def made_of(obj, op, p, inputs=()):
    """What store_made kept for this step ({"faces", "keys"} or {"edges"}), or None."""
    try:
        return json.loads(obj.get(PROP_MADE, "{}")).get(_made_key(op, p, inputs))
    except (ValueError, TypeError):
        return None


def recording(op, apply, edges=False):
    """apply (a step's rebuild function) that also keeps what it made (store_made)."""
    def run(obj, text, inputs, p):
        out = apply(obj, text, inputs, p)
        try:
            store_made(obj, op, p, text, out, [o.name for o, _ in inputs], edges)
        except Exception as exc:
            print(f"NURBS {op} made:", exc)
        return out
    run.__wrapped__ = apply
    return run


# How the steps' stored picks matched in the last rebuild (worker _pick_stat): a pick far from
# what it took, or hardly nearer to it than to another face / edge, may have jumped -- the step
# is marked in the History panel, Re-pick (repick.py) sets it right.
PROP_DOUBT = "nproto_pick_doubt"     # JSON {step index: [[nearest, next] / size, ...]}, doubtful steps only
STEP_AT = [None]                     # the stack step being applied (features._rebuild_inner)
PICK_STATS = {}                      # step index -> its picks' [nearest, next] noted meanwhile


def note_picks(info):
    if STEP_AT[0] is not None and info and info.get("pick_far"):
        PICK_STATS[STEP_AT[0]] = info["pick_far"]


def doubtful(stats):
    """Did any pick land far from what it took (5 % of the body), or off it (0.2 %)
    and hardly nearer to it than to the next one (a third)?"""
    return any(d1 > 0.05 or (d1 > 2e-3 and d2 < 3.0 * d1) for d1, d2 in stats or [])


def doubtful_steps(obj):
    """{step index: stats} of obj's steps whose picks may have jumped."""
    try:
        return {int(k): v for k, v in json.loads(obj.get(PROP_DOUBT, "{}")).items()}
    except (ValueError, TypeError, AttributeError):
        return {}


def keep_doubts(obj):
    """After a rebuild: mark the steps whose picks matched doubtfully (PICK_STATS)."""
    d = {str(k): v for k, v in PICK_STATS.items() if doubtful(v)}
    if d:
        obj[PROP_DOUBT] = json.dumps(d)
    elif PROP_DOUBT in obj:
        del obj[PROP_DOUBT]


def move_rims(obj, old_mids, pt):
    """The kept fillet faces moved with the steps' edges (features.move_step_points):
    re-keyed by the moved edges, their face points moved by pt."""
    try:
        d = json.loads(obj.get(PROP_RIMS, "{}"))
    except ValueError:
        return
    if not d:
        return
    out = {}
    for mids in old_mids:
        entry = d.get(_mids_key(mids))
        if entry is None:
            continue
        if entry.get("faces"):
            entry["faces"] = [pt(q) for q in entry["faces"]]
        for r in entry.get("rims") or []:
            r["pts"] = [pt(q) for q in r["pts"]]
        out[_mids_key([pt(m) for m in mids])] = entry
    if out:
        obj[PROP_RIMS] = json.dumps(out)
    elif PROP_RIMS in obj:
        del obj[PROP_RIMS]


def move_made(obj, keys, pt):
    """What the steps made (PROP_MADE) moved with their stored points
    (features.move_step_points): re-keyed old -> new key, points moved by pt."""
    try:
        d = json.loads(obj.get(PROP_MADE, "{}"))
    except ValueError:
        return
    if not d:
        return
    out = {}
    for k0, k1 in keys:
        entry = d.get(k0)
        if entry is None:
            continue
        for f in ("faces", "edges"):
            if entry.get(f):
                entry[f] = [pt(q) for q in entry[f]]
        out[k1] = entry
    obj[PROP_MADE] = json.dumps(out)


def rims_of(obj, mids_local):
    """{"rings": [...], "only": bool, "faces": [points]} for the fillet step
    on these edges (keys present when they apply), or None."""
    try:
        return json.loads(obj.get(PROP_RIMS, "{}")).get(_mids_key(mids_local))
    except (ValueError, TypeError):
        return None


def _corner_loops(b, new_faces, tol):
    """Edge index lists of the openings a soft fillet left where its strips
    meet: closed loops of 3 or 4 open edges, each on a fillet face."""
    import numpy as np
    edges = b.edges()
    on_new = lambda f: any(f.closest_point(tuple(q))[1] < tol for q in new_faces)
    cand = []
    for i, e in enumerate(edges):
        fs = e.faces()
        if len(fs) == 1 and on_new(fs[0]):
            t0, t1 = e.parameter_range()
            cand.append((i, np.array(e.point_at(t0), float), np.array(e.point_at(t1), float)))
    loops, left = [], list(cand)
    while left:
        g = [left.pop(0)]
        grown = True
        while grown:
            grown = False
            for q in list(left):
                if any(min(np.linalg.norm(q[a] - x[c]) for a in (1, 2) for c in (1, 2)) < tol for x in g):
                    g.append(q)
                    left.remove(q)
                    grown = True
        ends = [x[k] for x in g for k in (1, 2)]
        closed = all(sum(np.linalg.norm(p - q) < tol for q in ends) == 2 for p in ends)
        if closed and len(g) in (3, 4):
            loops.append([x[0] for x in g])
    return loops


def _folded(surf, n=25):
    """True when the patch's normal turns over inside it (away from its
    boundary, where a three-sided patch's collapsed side has none)."""
    import numpy as np
    (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
    N = []
    for u in np.linspace(u0, u1, n)[1:-1]:
        for v in np.linspace(v0, v1, n)[1:-1]:
            _, su, sv = (np.array(x, float) for x in surf.derivatives(u, v))
            nn = np.cross(su, sv)
            ln = float(np.linalg.norm(nn))
            if ln > 0:
                N.append(nn / ln)
    if not N:
        return True
    N = np.array(N)
    avg = N.sum(axis=0)
    avg /= np.linalg.norm(avg) or 1.0
    return bool((N @ avg < 0).any())


def fill_soft_corners(text, info):
    """A soft edge fillet leaves an opening where three or four strips meet
    (a box corner): each is filled with a Square, G2 to the strips around it
    (Match Neighbours), and stitched in. Works in the object's own space
    (info["new_faces_local"]: a point inside each fillet face). Returns
    (text, filled, left open)."""
    import numpy as np
    from . import square
    if not info.get("openings"):
        return text, 0, 0
    b = store.brep_from_text(text)
    lo, hi = (np.array(v, float) for v in b.bounding_box())
    size = float(np.linalg.norm(hi - lo)) or 1.0
    loops = _corner_loops(b, info.get("new_faces_local") or [], 1e-5 * size)
    patches, solved = [], []
    _, ext = store._k()
    for lp in loops:
        try:
            surf = None
            # Match Neighbours first (the strips' own layout: a light patch). Next
            # to degree-7 (G3) strips that one folds near its collapsed side: a
            # degree-7 patch of 2 x 2 spans on its own knots holds them exactly
            # (box corner: gap 3e-15, 0.002 deg, 0.2 %); the Square's own Auto
            # (degree 5) would leave a 2e-5 gap at their edges
            for extra in ({"sq_match": True},
                          {"sq_match": False, "sq_degree_u": 7, "sq_degree_v": 7, "sq_spans_u": 2, "sq_spans_v": 2},
                          {"sq_match": False}):
                raw = [square.sample_side(None, f"E{i}", 48, brep=b, M=Matrix.Identity(4)) for i in lp]
                p = {f"e{k}": "G2" for k in range(4)}
                p.update(extra)
                surf, _ = square.surface_from_sides(raw, p, solved)
                if not _folded(surf):
                    break
            patches.append(store.brep_to_text(ext.brep_from_surface(surf)))
        except Exception as exc:
            print("NURBS soft corner:", exc)
    left_open = int(info["openings"]) - len(patches)
    if not patches:
        return text, 0, left_open
    objs = {"s0": (text, IDENT)}
    objs.update({f"c{k}": (t, IDENT) for k, t in enumerate(patches)})
    for tol in (1e-6 * size, 1e-5 * size, 1e-4 * size):
        try:
            _, breps = jobs.run("join", objs, ["joined"], order=list(objs), into="s0", tolerance=tol)
        except jobs.JobError as exc:
            print("NURBS soft corner stitch:", exc)
            continue
        out = store.brep_from_text(breps["joined"])
        opened = sum(1 for e in out.edges() if len(e.faces()) == 1)
        if opened <= sum(1 for e in b.edges() if len(e.faces()) == 1) - sum(len(lp) for lp in loops):
            return breps["joined"], len(patches), left_open
    return text, 0, int(info["openings"])


def soft_corners(obj, text, info, p):
    """fill_soft_corners when the step asks for it (Fill Corners), with the
    fillet faces' points in the object's own space; updates info."""
    if p.get("shape") != "SOFT" or not p.get("fill_corners", True) or not info.get("openings"):
        return text
    Mi = _world(obj).inverted()
    info["new_faces_local"] = [list(Mi @ Vector(q)) for q in info.get("new_faces", [])]
    text, filled, left = fill_soft_corners(text, info)
    info["corners_filled"], info["openings"] = filled, left
    if filled:
        b = store.brep_from_text(text)
        try:
            info["solid"] = bool(b.is_manifold_solid())
        except Exception:
            pass
    return text


def picked_rims(obj, mids_local):
    """[{"picks", "pts" (local)}]: the whole smooth rims among a fillet step's
    picks, kept by store_rims. A step from before they were kept: told from
    the fillet faces it left on the body, if they close a ring."""
    info = rims_of(obj, mids_local) or {}
    if info.get("rims") is not None:
        return info["rims"]
    if not info.get("faces") or store.PROP_BREP not in obj:
        return []
    try:
        from .kernel import rimpick
        return rimpick.rims_in_result(store.get_brep(obj), info["faces"], mids_local)
    except Exception as exc:
        print("NURBS fillet rims:", exc)
        return []


def apply_edge_fillet(obj, text, inputs, p):
    M = _world(obj)
    rims = [{"picks": r["picks"], "pts": [list(M @ Vector(q)) for q in r["pts"]]}
            for r in picked_rims(obj, p["mids_local"])]
    mids = [list(M @ Vector(m)) for m in p["mids_local"]]
    info, breps = jobs.run("edge_fillet", {"target": (text, jobs.xform(obj))}, ["result"], edge_mids=mids, rims=rims,
                        shape=p.get("shape", "CIRCULAR"), radius=p["radius"], end_radius=p.get("end_radius"),
                        chord=p["radius"] if (p.get("chord") and p.get("shape") != "SOFT") else None,
                        continuity=int(p.get("continuity", 1)), thumbweight=p.get("thumbweight", 1.0), loose=True,
                        smoothing=float(p.get("smoothing", 0.6)), setback=bool(p.get("setback")),
                        distance_b=p.get("distance_b"), flip=bool(p.get("flip")),
                        shrink_planes=bool(p.get("shrink_planes")),
                        ends=p.get("ends"), ends_setback=p.get("ends_setback"), chain_angle=p.get("chain_angle"),
                        **class_a_params(p))
    breps["result"] = soft_corners(obj, breps["result"], info, p)
    if "class_a" in info:
        obj["nproto_class_a"] = json.dumps(info["class_a"])
    elif "nproto_class_a" in obj:
        del obj["nproto_class_a"]
    if rims:                              # (told from an older step's faces: kept from now on)
        info["rims"] = rims
    store_rims(obj, p["mids_local"], info, M.inverted(), breps["result"])
    note_picks(info)
    return breps["result"]


def class_a_params(p):
    """Worker parameters of the Class-A fillet rebuild (history params / operator)."""
    if not p.get("class_a"):
        return {}
    return {"class_a": True, "ca_tolerance": float(p.get("ca_tolerance", 1e-4)),
            "ca_angle": float(p.get("ca_angle", 0.1)), "ca_degree": int(p.get("ca_degree", 7)),
            "ca_continuity": int(p.get("ca_continuity", 2))}


def fillet_radii(p):
    """A Surface Fillet step's variable radius (start, end) as worker job
    parameters ({} for a constant one), scaled with its radius_a: the larger
    of the two is |radius_a| (so a radius edited in the feature panel scales
    the whole run)."""
    r = p.get("radii")
    if not r or p.get("chord") or p.get("soft") is not None:
        return {}
    m = max(float(x) for x in r)
    k = abs(float(p["radius_a"])) / m if m > 0 else 1.0
    return {"radii": [float(x) * k for x in r], "start_point": p.get("start_point")}


def apply_fillet_trim(obj, text, inputs, p):
    """Trim this surface back to the rail of its fillet with the partner surface."""
    from . import features
    partner = inputs[0][0]
    role = p.get("role", "a")   # replay the original fillet (same a / b order) and take our side
    me = (text, jobs.xform(obj))
    # the fillet is computed from the BASE surfaces (trims may have shrunk them);
    # only the trim is applied to the current geometry
    me_base = (features.base_text(obj) or text, jobs.xform(obj))
    pa_base = (features.base_text(partner) or partner[store.PROP_BREP], jobs.xform(partner))
    if role == "a":
        objs = {"a": me, "b": partner, "a_base": me_base, "b_base": pa_base}
    else:
        objs = {"a": partner, "b": me, "a_base": pa_base, "b_base": me_base}
    trim = p.get("trim", True)
    res, breps = jobs.run("fillet", objs, ["fillet", "a", "b"], radius_a=p["radius_a"], radius_b=p["radius_b"],
                          xsect=p["xsect"], chord=abs(p["radius_a"]) if p.get("chord") else None,
                          blend=p.get("blend", 0), soft=p.get("soft"), tolerance=1e-4, trim_bases=trim,
                          ends=p.get("ends", "NOTCH"), setback=bool(p.get("setback")), **fillet_radii(p))
    if role not in breps and not trim:
        return text                 # Extend without trimming: this side was not the one grown
    if role not in breps:
        raise RuntimeError(res.get("trim_errors", {}).get(role, "fillet trim failed"))
    return breps[role]


IDENT = {"loc": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "angle": 0.0, "scale": [1.0, 1.0, 1.0]}


def natural_surface(brep):
    """The surface of a one-face brep whose face is the whole surface (no
    trim), else None."""
    if brep.face_count() != 1:
        return None
    f = brep.faces()[0]
    s = f.surface()
    try:
        (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
        (fu0, fv0), (fu1, fv1) = f.uv_domain()
        if len(f.boundary_loops()) != 1:
            return None
    except Exception:
        return None
    span = max(u1 - u0, v1 - v0) or 1.0
    if max(abs(fu0 - u0), abs(fu1 - u1), abs(fv0 - v0), abs(fv1 - v1)) > 1e-9 * span:
        return None
    return s


def flip_text(text):
    """The brep turned over (every face's normal reversed), as text. An
    untrimmed surface: u reversed here (exact; U0 / U1 swap). Trimmed faces /
    joined sheets: in the worker (the kernel turns them over, trims kept)."""
    b = store.brep_from_text(text)
    s = natural_surface(b)
    if s is not None:
        from .square import reverse_u
        _, ext = store._k()
        return store.brep_to_text(ext.brep_from_surface(reverse_u(s)))
    _, breps = jobs.run("flip", {"target": (text, IDENT)}, ["result"])
    return breps["result"]


def apply_flip(obj, text, inputs, p):
    return flip_text(text)


REBUILD_BASE = [None]     # the geometry before a rebuild's steps (features sets it): Untrim Region's reference


def untrim_region_text(text, untrimmed_text, xf, point=None, points=None):
    """(result text, info): text with trimmed-away areas given back, from the
    untrimmed surface: the one at the cut edge nearest `point`, or the ones
    nearest each of `points` (world points inside removed areas)."""
    kw = {"points": [[float(v) for v in q] for q in points]} if points else {"point": [float(v) for v in point]}
    info, breps = jobs.run("untrim_region", {"target": (text, xf), "untrimmed": (untrimmed_text, xf)}, ["result"],
                           **kw)
    return breps["result"], info


def untrim_preview(text, untrimmed_text, xf):
    """The areas trimmed away from text: [(local brep text, world point inside)]."""
    info, breps = jobs.run("untrim_preview", {"target": (text, xf), "untrimmed": (untrimmed_text, xf)}, [])
    return [(breps[f"region{i}"], info["points"][i]) for i in range(info["regions"])]


def untrim_reference(obj):
    """The surface Untrim Region cuts the trimmed-away areas from: the one a
    split piece was cut out of, else the object's base (before its steps)."""
    from . import features
    whole = features.untrimmed_base(obj)
    if whole is not None:
        return whole[0]
    return REBUILD_BASE[0] or features.base_text(obj)


def apply_untrim_region(obj, text, inputs, p):
    base = untrim_reference(obj)
    M = _world(obj)
    if p.get("points_local"):
        out, _ = untrim_region_text(text, base, jobs.xform(obj), points=[M @ Vector(q) for q in p["points_local"]])
    else:
        out, _ = untrim_region_text(text, base, jobs.xform(obj), M @ Vector(p["point_local"]))
    return out


def apply_untrim(obj, text, inputs, p):
    """A split piece back to the whole surface it was cut out of."""
    from . import features
    whole = features.untrimmed_base(obj)
    return whole[0] if whole is not None else text


def apply_push_pull(obj, text, inputs, p):
    """Push / Pull on rebuild: the faces at the stored points moved again."""
    M = _world(obj)
    pts = [list(M @ Vector(q)) for q in p["faces_local"]]
    N = M.to_3x3().inverted().transposed()
    nrm = [list((N @ Vector(n)).normalized()) for n in p["normals_local"]] if p.get("normals_local") else None
    info, breps = jobs.run("push_pull", {"target": (text, jobs.xform(obj))}, ["result"], face_pts=pts,
                        face_normals=nrm, face_flat=p.get("flat"), distance=float(p["distance"]), into="target")
    note_picks(info)
    return breps["result"]


def apply_rotate_face(obj, text, inputs, p):
    """Rotate Face on rebuild: the faces at the stored points turned again about
    the stored hinge (local space, so it moves with the body)."""
    M = _world(obj)
    pts = [list(M @ Vector(q)) for q in p["faces_local"]]
    N = M.to_3x3().inverted().transposed()
    nrm = [list((N @ Vector(n)).normalized()) for n in p["normals_local"]] if p.get("normals_local") else None
    info, breps = jobs.run("rotate_face", {"target": (text, jobs.xform(obj))}, ["result"], face_pts=pts,
                        face_normals=nrm, face_flat=p.get("flat"),
                        axis_point=list(M @ Vector(p["axis_point_local"])),
                        axis_dir=list((M.to_3x3() @ Vector(p["axis_dir_local"])).normalized()),
                        hinge_on_face=p.get("hinge_on_face"), angle=float(p["angle"]), into="target")
    note_picks(info)
    return breps["result"]


def apply_move_face(obj, text, inputs, p):
    """Move Face on rebuild: the feature holding the faces at the stored points
    moved again as stored (local): on a flat face slid by the two distances
    along the two directions; on a curved one turned about and slid along its
    axis; on a sphere tilted (about the stored tilt axis), then turned; on a
    free-form face carried by frames from the stored anchor (the rim cut
    anew)."""
    M = _world(obj)
    pts = [list(M @ Vector(q)) for q in p["faces_local"]]
    L = M.to_3x3()
    kw = {}
    if p.get("mode", "PLANE") in ("PLANE", "FREE"):
        v = L @ (float(p.get("move_x", 0.0)) * Vector(p["axis_x_local"])
                 + float(p.get("move_y", 0.0)) * Vector(p["axis_y_local"]))
        if p.get("mode") == "FREE":              # carried by the frames over the free-form face
            kw = {"reseat": {"anchor": list(M @ Vector(p["axis_point_local"])), "vector": list(v),
                             "follow": bool(p.get("follow", True))}}
            v = Vector((0.0, 0.0, 0.0))
    else:
        z = (L @ Vector(p["axis_x_local"])).normalized()
        O = list(M @ Vector(p["axis_point_local"]))
        v = float(p.get("slide", 0.0)) * z
        turns = []
        if p.get("mode") == "SPHERE" and abs(float(p.get("tilt", 0.0))) > 0.0:
            turns.append([O, list((L @ Vector(p["axis_y_local"])).normalized()), float(p["tilt"])])
        if abs(float(p.get("turn", 0.0))) > 0.0:
            turns.append([O, list(z), float(p["turn"])])
        if turns:
            kw = {"turns": turns}
    _, breps = jobs.run("move_face", {"target": (text, jobs.xform(obj))}, ["result"], face_pts=pts,
                        vector=list(v), into="target", **kw)
    return breps["result"]


def _move_face_label(p):
    if p.get("mode", "PLANE") in ("PLANE", "FREE"):
        return f"Move Face · {length_text(math.hypot(float(p.get('move_x', 0)), float(p.get('move_y', 0))))}"
    bits = [f"{float(p.get('turn', 0)):.3g}°" if abs(float(p.get("turn", 0))) > 0 else "",
            f"tilt {float(p.get('tilt', 0)):.3g}°" if abs(float(p.get("tilt", 0))) > 0 else "",
            length_text(p.get('slide', 0)) if abs(float(p.get("slide", 0))) > 0 else ""]
    return " · ".join(["Move Face"] + [b for b in bits if b])


def apply_replace_face(obj, text, inputs, p):
    """Replace Face on rebuild: the faces at the stored points replaced by the
    surface (the step's input) as it is now."""
    M = _world(obj)
    pts = [list(M @ Vector(q)) for q in p["faces_local"]]
    N = M.to_3x3().inverted().transposed()
    nrm = [list((N @ Vector(n)).normalized()) for n in p["normals_local"]] if p.get("normals_local") else None
    info, breps = jobs.run("replace_face", {"target": (text, jobs.xform(obj)), "surface": inputs[0][0]}, ["result"],
                        face_pts=pts, face_normals=nrm, face_flat=p.get("flat"), into="target")
    note_picks(info)
    return breps["result"]


APPLY = {"replace_face": apply_replace_face, "push_pull": apply_push_pull, "rotate_face": apply_rotate_face, "move_face": apply_move_face, "trim": apply_trim, "edge_fillet": apply_edge_fillet, "fillet_trim": apply_fillet_trim,
         "flip_normal": apply_flip, "untrim_region": apply_untrim_region, "untrim": apply_untrim}
LABEL = {
    "trim": lambda p: "Trim · " + {"KEEP": "Keep", "DELETE": "Discard"}.get(p.get("action"), p.get("action", "")),
    "edge_fillet": lambda p: f"Edge {p.get('shape', 'CIRCULAR').title()} · "
                             + ("chord" if p.get("chord") else "d" if (p.get("setback") and p.get("shape") == "CHAMFER")
                                else "r") + f" {length_text(p.get('radius', 0))}"
                             + (f" / {length_text(p['distance_b'])}" if p.get("distance_b") is not None
                                and p.get("shape") == "CHAMFER" and p.get("setback") and not p.get("chord") else "")
                             + (" · Class-A" if p.get("class_a") else "")
                             + {"CAP": " · cap", "RUNOUT": " · run-out", "SETBACK": " · set back"}.get(
                                 p.get("ends") if p.get("shape", "CIRCULAR") == "CIRCULAR" and not p.get("chord")
                                 and p.get("end_radius") is None and not p.get("class_a") else None, ""),
    "fillet_trim": lambda p: ("Fillet trim" if p.get("trim", True) else "Fillet extend"),
    "flip_normal": lambda p: "Flip Normal",
    "untrim_region": lambda p: "Untrim Region",
    "untrim": lambda p: "Untrim",
    "replace_face": lambda p: "Replace Face" + (f" · {len(p.get('faces_local', []))} faces"
                                                if len(p.get("faces_local", [])) > 1 else ""),
    "move_face": _move_face_label,
    "rotate_face": lambda p: f"Rotate Face · {float(p.get('angle', 0)):.3g}°"
                             + (f" · {len(p.get('faces_local', []))} faces" if len(p.get("faces_local", [])) > 1 else ""),
    "push_pull": lambda p: ("Pull" if float(p.get("distance", 0)) > 0 else "Push")
                           + f" · {length_text(abs(float(p.get('distance', 0))))}"
                           + (f" · {len(p.get('faces_local', []))} faces" if len(p.get("faces_local", [])) > 1 else ""),
}


# --------------------------------------------------------------------------
# Split: every region of the split body is its own object with a "split
# region" feature (inputs: the body, then what cut it); the body is kept as a
# hidden input, like Join's. The region is found again by its centroid.
# --------------------------------------------------------------------------

_split_cache = {}      # inputs + settings -> region texts (one split serves all its regions)


def _split_job(inputs, p):
    """Worker objects and settings of a split of inputs[0] by inputs[1:]."""
    from . import features
    tgt = inputs[0][0]
    others = {f"c{i}": o for i, (o, r) in enumerate(inputs[1:]) if r == "SURF"}
    view = Vector(p.get("view_dir", (0.0, 0.0, -1.0)))
    if view.length < 1e-9:
        view = Vector((0.0, 0.0, -1.0))
    proj = p.get("projection", "CURVE")
    curves = []
    for o, r in inputs[1:]:
        if r != "SURF":
            kc = features.input_curve(o, r)
            sk = sketch_normal(o, kc, tgt, view) if p.get("sketch") and proj == "CURVE" else None
            curves.append(cutter_curve_json(kc, proj, view, curve_up(o), sk))
    d = view if proj in ("VIEW", "CURVE", "SURFACE") else Vector({"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[proj])
    kw = {"curves": curves, "cutter_breps": list(others), "direction": list(d.normalized()),
          "extend": bool(p.get("extend", True)), "reach": p.get("reach", "BOTH"),
          "through": bool(p.get("through", False)), "solids": bool(p.get("solids", False))}
    return {"target": tgt, **others}, kw, others


def split_info(inputs, p, notes=None):
    """The split of inputs[0] by the other inputs (surfaces "SURF", curves
    "S<i>" and surface edges), in the worker's region order: {"texts": local
    brep texts, "points": a world point inside each, "areas", "sides"}. With
    p["solids"] a closed solid comes apart into closed solids ("solid": True,
    and whether each "closed"). With
    p["extend"] (the default) a cutter whose cut stops inside the body is
    extended until it reaches across; `notes` (a list) receives what was."""
    import hashlib
    objs, kw, others = _split_job(inputs, p)
    tgt = inputs[0][0]
    h = hashlib.sha1()
    for o in [tgt] + list(others.values()):
        h.update(o.get(store.PROP_BREP, "").encode())
        h.update(json.dumps(jobs.xform(o), sort_keys=True).encode())
    h.update(json.dumps([kw["curves"], kw["direction"], kw["extend"], kw["reach"], kw["through"], kw["solids"]],
                        sort_keys=True).encode())
    key = h.hexdigest()
    if key in _split_cache:
        out, said = _split_cache[key]
        if notes is not None:
            notes += said
        return out
    info, breps = jobs.run("split", objs, [], **kw)
    said = extended_notes(info.get("extended"), [(o, r) for o, r in inputs[1:] if r != "SURF"], others, tgt.name)
    if notes is not None:
        notes += said
    n = info["regions"]
    out = {"texts": [breps[f"region{i}"] for i in range(n)], "points": info.get("points", []),
           "areas": info.get("areas", []), "sides": info.get("sides", []), "solid": bool(info.get("solid")),
           "closed": info.get("closed", [])}
    if len(_split_cache) > 16:
        _split_cache.clear()
    _split_cache[key] = (out, said)
    return out


def split_regions(inputs, p, notes=None):
    """Brep texts of the regions of inputs[0] split by the other inputs, largest first."""
    out = split_info(inputs, p, notes)
    areas = out["areas"]
    order = sorted(range(len(out["texts"])), key=lambda i: -(areas[i] if i < len(areas) else 0))
    return [out["texts"][i] for i in order]


def merge_regions(inputs, p, keep):
    """One brep text (local) of the regions of a split marked keep[i] (in
    split_info order), joined where they meet: no seam along the cuts
    between them (the Trim job with marks does the merging)."""
    out = split_info(inputs, p)
    picked = [i for i, k in enumerate(keep) if k]
    if len(picked) == 1:
        return out["texts"][picked[0]]
    objs, kw, _ = _split_job(inputs, p)
    if out.get("solid"):          # pieces of a solid: joined into one closed body by the split job
        _, breps = jobs.run("split", objs, ["KEEP"], keep=[bool(k) for k in keep], **kw)
        return breps["KEEP"]
    marks = [[pt, bool(k), sd] for pt, k, sd in zip(out["points"], keep, out["sides"])]
    _, breps = jobs.run("trim", objs, ["KEEP"], ref_point=out["points"][picked[0]], action="KEEP", scope="PICKED",
                        marks=marks, strict=False, **kw)
    return breps["KEEP"]


def region_point(text):
    """A region's area centroid (local space): what tells it from the other
    regions of its split. (A point inside it is not: when a cutter moves, the
    new cut can run right through that point.)"""
    b = store.brep_from_text(text)
    acc, tot = [0.0, 0.0, 0.0], 0.0
    for f in b.faces():
        a = f.area()
        c = f.centroid()
        c = (c.x, c.y, c.z) if hasattr(c, "x") else tuple(c)
        acc = [acc[i] + a * float(c[i]) for i in range(3)]
        tot += a
    return [x / (tot or 1.0) for x in acc]


def _text_dist(text, at):
    c = region_point(text)
    return sum((c[i] - float(at[i])) ** 2 for i in range(3))


# --------------------------------------------------------------------------
# Features that run in the worker (their result is brep text)
# --------------------------------------------------------------------------

def _register():
    from . import features

    @features.builder("join")
    def build_join(inputs, p):
        objs = {f"s{i}": o for i, (o, _) in enumerate(inputs)}
        _, breps = jobs.run("join", objs, ["joined"], order=list(objs), into="_world_",
                            tolerance=p.get("tolerance", 1e-3))
        return ("brep_text", breps["joined"])

    @features.builder("split_region")
    def build_split_region(inputs, p):
        if p.get("keep_at"):        # several regions joined into one piece (Split's preview)
            out = split_info(inputs, p)
            cs = [region_point(t) for t in out["texts"]]

            def near(c, ats):
                return min(sum((c[i] - float(a[i])) ** 2 for i in range(3)) for a in ats) if ats else float("inf")
            keep = [near(c, p["keep_at"]) <= near(c, p.get("drop_at") or []) for c in cs]
            return ("brep_text", merge_regions(inputs, p, keep))
        regions = split_regions(inputs, p)
        at = p.get("at")
        best = min(regions, key=lambda t: _text_dist(t, at)) if at is not None else regions[0]
        return ("brep_text", best)

    @features.builder("boolean")
    def build_boolean(inputs, p):
        objs = {f"s{i}": o for i, (o, _) in enumerate(inputs)}
        _, breps = jobs.run("boolean", objs, ["result"], order=list(objs), into="_world_",
                            operation=p.get("bool_op", "UNION"), names={k: o.name for k, o in objs.items()},
                            volume=False)
        return ("brep_text", breps["result"])

    @features.builder("boundary_fill")
    def build_boundary_fill(inputs, p):
        objs = {f"s{i}": o for i, (o, _) in enumerate(inputs)}
        _, breps = jobs.run("boundary_fill", objs, ["result"], order=list(objs), into="_world_",
                            names={k: o.name for k, o in objs.items()}, timeout=600.0)
        return ("brep_text", breps["result"])

    @features.builder("surface_fillet")
    def build_surface_fillet(inputs, p):
        (a, _), (b, _) = inputs[0], inputs[1]
        objs = {"a": (features.base_text(a) or a[store.PROP_BREP], jobs.xform(a)),
                "b": (features.base_text(b) or b[store.PROP_BREP], jobs.xform(b))}
        _, breps = jobs.run("fillet", objs, ["fillet"], radius_a=p["radius_a"],
                            radius_b=p["radius_b"], xsect=p["xsect"],
                            chord=abs(p["radius_a"]) if p.get("chord") else None, blend=p.get("blend", 0),
                            soft=p.get("soft"), tolerance=1e-4, trim_bases=False, ends=p.get("ends", "NOTCH"),
                            setback=bool(p.get("setback")), **fillet_radii(p))
        return ("brep_text", breps["fillet"])


_register()
