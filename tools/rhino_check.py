#! python3
"""Check .3dm files in a real Rhino 8, and compare round trips.

    python3 tools/rhino_check.py check a.3dm [b.3dm ...]
    python3 tools/rhino_check.py compare orig.3dm orig.rt.3dm [orig2.3dm orig2.rt.3dm ...]
    python3 tools/rhino_check.py step part.stp part.3dm [part2.stp part2.3dm ...]

Rhino 8 must be open. This file runs twice: from a shell, where it sends the job,
and inside Rhino (through `rhinocode script`), where it does the work. Rhino never
opens the files into the document you have open: .3dm files are read with
File3dm.Read, and STEP files are imported into a hidden document, with their blocks
exploded and their objects named N000, N001, ... so a round trip can match them.

check    for every object: Rhino's own validity check (with its log), the face count,
         whether it is a solid, naked edges, the largest edge tolerance, area, volume,
         and whether every face meshes
compare  checks both files of each pair, matches objects by name and reports breps
         whose validity, solid flag, face count, area, volume or bounding box changed
step     converts STEP files to .3dm, for test parts that only come as STEP

Options:
    --no-mass        skip area and volume (they are the slow part on dense fillets)
    --no-mesh        skip meshing
    --timeout S      seconds to wait for Rhino (default 1800)
    --json PATH      also write Rhino's full results to PATH
    --rhinocode EXE  the rhinocode CLI, if it is not in the default place:
                     macOS /Applications/Rhino 8.app/Contents/Resources/bin/rhinocode
                     Windows C:\\Program Files\\Rhino 8\\System\\RhinoCode.exe
                     (or set RHINOCODE)

The exit code is 1 when a brep is invalid (check) or a pair differs (compare).
Area and volume use a relative tolerance of 1e-6 and skip the moments: with them,
Rhino can take minutes on one dense fillet surface.
"""
import json
import os
import sys
import time

WORK = os.path.join(os.path.expanduser("~"), ".nproto_rhino_check")   # job, result, progress
JOB, RESULT, PROGRESS = (os.path.join(WORK, n) for n in ("job.json", "result.json", "progress.txt"))


# --- inside Rhino --------------------------------------------------------------------------

def rhino_main():
    import traceback
    import Rhino
    import Rhino.Geometry as G
    from Rhino.FileIO import File3dm

    job = json.load(open(JOB))
    out = {"token": job["token"]}

    def progress(msg):
        with open(PROGRESS, "a") as fh:
            fh.write(msg + "\n")

    def bbox(g):
        b = g.GetBoundingBox(True)
        return [b.Min.X, b.Min.Y, b.Min.Z, b.Max.X, b.Max.Y, b.Max.Z]

    def brep_info(b):
        ok, log = b.IsValidWithLog()
        d = {"kind": "brep", "valid": bool(ok), "faces": b.Faces.Count, "solid": bool(b.IsSolid),
             "naked": sum(1 for e in b.Edges if e.Valence == G.EdgeAdjacency.Naked),
             "max_edge_tol": max([e.Tolerance for e in b.Edges] or [0.0]), "bbox": bbox(b)}
        if not ok:
            d["log"] = str(log)[:1500]
        if job["mass"]:
            try:
                a = G.AreaMassProperties.Compute(b, True, False, False, False, 1e-6, 1e-6)
                d["area"] = a.Area if a else None
                if b.IsSolid:
                    v = G.VolumeMassProperties.Compute(b, True, False, False, False, 1e-6, 1e-6)
                    d["volume"] = v.Volume if v else None
            except Exception:
                pass
        if job["mesh"]:
            ms = G.Mesh.CreateFromBrep(b, G.MeshingParameters.Default)
            d["unmeshed_faces"] = sum(1 for m in ms if m.Faces.Count == 0) if ms else b.Faces.Count
        return d

    def geom_info(g):
        if isinstance(g, G.Extrusion):
            return dict(brep_info(g.ToBrep(True)), was="extrusion")
        if isinstance(g, G.Brep):
            return brep_info(g)
        if isinstance(g, G.Surface):
            return dict(brep_info(g.ToBrep()), was="surface")
        if isinstance(g, G.Curve):
            return {"kind": "curve", "valid": bool(g.IsValid), "degree": g.Degree, "closed": bool(g.IsClosed),
                    "length": g.GetLength(), "bbox": bbox(g)}
        if isinstance(g, G.Mesh):
            return {"kind": "mesh", "valid": bool(g.IsValid), "v": g.Vertices.Count, "f": g.Faces.Count}
        if isinstance(g, (G.Point, G.PointCloud)):
            return {"kind": "points", "n": 1 if isinstance(g, G.Point) else g.Count, "bbox": bbox(g)}
        if isinstance(g, G.InstanceReferenceGeometry):
            return {"kind": "instance"}
        return {"kind": type(g).__name__}

    def check_file(path):
        t0 = time.time()
        f = File3dm.Read(path)
        if f is None:
            return {"error": "File3dm.Read failed"}
        r = {"units": str(f.Settings.ModelUnitSystem), "tol": f.Settings.ModelAbsoluteTolerance,
             "blocks": len(list(f.AllInstanceDefinitions)), "objects": []}
        for k, o in enumerate(f.Objects):
            progress("%s #%d %s" % (os.path.basename(path), k, o.Attributes.Name or ""))
            d = geom_info(o.Geometry)
            d["name"] = o.Attributes.Name or ""
            d["block_member"] = bool(o.Attributes.IsInstanceDefinitionObject)
            r["objects"].append(d)
        r["seconds"] = round(time.time() - t0, 1)
        return r

    def step_to_3dm(src, dst):
        doc = Rhino.RhinoDoc.CreateHeadless(None)
        try:
            doc.ModelUnitSystem = Rhino.UnitSystem.Millimeters
            ok = doc.Import(src)
            for _ in range(8):                      # STEP assemblies come in as (nested) blocks
                inst = [o for o in doc.Objects if isinstance(o, Rhino.DocObjects.InstanceObject)]
                if not inst:
                    break
                for o in inst:
                    doc.Objects.AddExplodedInstancePieces(o, True, True)
            for i in range(doc.InstanceDefinitions.Count - 1, -1, -1):
                doc.InstanceDefinitions.Delete(i, True, True)
            objs = list(doc.Objects)
            for i, o in enumerate(objs):
                o.Attributes.Name = "N%03d" % i
                o.CommitChanges()
            return {"import": bool(ok), "objects": len(objs),
                    "write": bool(doc.Write3dmFile(dst, Rhino.FileIO.FileWriteOptions()))}
        finally:
            doc.Dispose()

    try:
        if job["action"] == "step":
            out["files"] = {s: step_to_3dm(s, d) for s, d in job["pairs"]}
        else:
            out["files"] = {p: check_file(p) for p in job["files"]}
    except Exception:
        out["error"] = traceback.format_exc()
    with open(RESULT, "w") as fh:
        json.dump(out, fh, default=str)


# --- from a shell --------------------------------------------------------------------------

def rhinocode_exe(argv):
    if "--rhinocode" in argv:
        return argv[argv.index("--rhinocode") + 1]
    if os.environ.get("RHINOCODE"):
        return os.environ["RHINOCODE"]
    if sys.platform == "win32":
        return r"C:\Program Files\Rhino 8\System\RhinoCode.exe"
    return "/Applications/Rhino 8.app/Contents/Resources/bin/rhinocode"


def run_in_rhino(job, argv):
    import subprocess
    os.makedirs(WORK, exist_ok=True)
    for p in (RESULT, PROGRESS):
        if os.path.exists(p):
            os.remove(p)
    job["token"] = time.time()
    with open(JOB, "w") as fh:
        json.dump(job, fh)
    timeout = float(argv[argv.index("--timeout") + 1]) if "--timeout" in argv else 1800.0
    # rhinocode returns as soon as Rhino has the script; the script writes RESULT when it is done
    subprocess.run([rhinocode_exe(argv), "script", os.path.abspath(__file__)], check=True)
    t0, shown = time.time(), ""
    while time.time() - t0 < timeout:
        try:
            with open(RESULT) as fh:
                r = json.load(fh)
            if r.get("token") == job["token"]:
                if "error" in r:
                    sys.exit("Rhino side failed:\n" + r["error"])
                return r
        except (OSError, ValueError):
            pass
        try:
            with open(PROGRESS) as fh:
                last = (fh.read().splitlines() or [""])[-1]
            if last != shown:
                print("  ...", last, file=sys.stderr)
                shown = last
        except OSError:
            pass
        time.sleep(0.5)
    sys.exit("no result from Rhino after %.0f s (is Rhino 8 open? is it busy?)" % timeout)


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def print_check(path, r):
    print("\n==", os.path.basename(path))
    if "error" in r:
        print("  ", r["error"])
        return 1
    kinds = {}
    for o in r["objects"]:
        kinds[o["kind"]] = kinds.get(o["kind"], 0) + 1
    print("  %s, tolerance %g, %d blocks, %s, read in %.1f s"
          % (r["units"], r["tol"], r["blocks"], ", ".join("%d %s" % (n, k) for k, n in sorted(kinds.items())), r["seconds"]))
    breps = [o for o in r["objects"] if o["kind"] == "brep"]
    bad = [o for o in breps if not o["valid"]]
    if breps:
        print("  breps: %d valid of %d, %d solids, largest edge tolerance %g, %d faces that will not mesh"
              % (len(breps) - len(bad), len(breps), sum(o["solid"] for o in breps),
                 max(o["max_edge_tol"] for o in breps), sum(o.get("unmeshed_faces", 0) for o in breps)))
    for o in bad:
        print("   INVALID %r: %s" % (o["name"], o.get("log", "").strip().replace("\n", " | ")[:400]))
    return 1 if bad else 0


def compare(po, pr, A, B):
    """Issues per brep of the original (po) against its round trip (pr)."""
    print("\n==", os.path.basename(po), "->", os.path.basename(pr))
    if "error" in A or "error" in B:
        print("  ", A.get("error") or B.get("error"))
        return 1
    print("  %s -> %s, tolerance %g -> %g" % (A["units"], B["units"], A["tol"], B["tol"]))
    orig = {o["name"]: o for o in A["objects"] if not o["block_member"]}
    back = {}
    for o in B["objects"]:
        if not o["block_member"]:          # Blender may have renamed a duplicate "N001" to "N001.001"
            back.setdefault(o["name"] if o["name"] in orig else o["name"].split(".")[0], o)
    n = same = 0
    problems = []
    for name, a in orig.items():
        b = back.get(name)
        if b is None:
            problems.append((name, "missing in the round trip (%s)" % a["kind"]))
            continue
        if a["kind"] != "brep":
            continue
        n += 1
        issues = []
        if not b["valid"]:
            issues.append("INVALID: " + b.get("log", "").strip().replace("\n", " | ")[:300])
        if b["solid"] != a["solid"]:
            issues.append("solid %s -> %s (naked edges %d -> %d)" % (a["solid"], b["solid"], a["naked"], b["naked"]))
        if b["faces"] != a["faces"]:
            issues.append("faces %d -> %d" % (a["faces"], b["faces"]))
        if a.get("area") and b.get("area") and rel(a["area"], b["area"]) >= 1e-4:
            issues.append("area %.6g -> %.6g" % (a["area"], b["area"]))
        va, vb = a.get("volume"), b.get("volume")
        if va and vb:
            if rel(abs(va), abs(vb)) >= 1e-4:
                issues.append("volume %.6g -> %.6g" % (va, vb))
            elif (va > 0) != (vb > 0):
                issues.append("volume sign %+.6g -> %+.6g (one of them is inside out)" % (va, vb))
        size = max(a["bbox"][3] - a["bbox"][0], a["bbox"][4] - a["bbox"][1], a["bbox"][5] - a["bbox"][2], 1e-9)
        moved = max(abs(x - y) for x, y in zip(a["bbox"], b["bbox"])) / size
        if moved >= 1e-4:
            issues.append("bounding box moved by %.1e of its size" % moved)
        if b.get("unmeshed_faces"):
            issues.append("%d faces will not mesh" % b["unmeshed_faces"])
        if issues:
            problems.append((name, "; ".join(issues)))
        else:
            same += 1
    print("  breps: %d of %d come back valid with the same solid flag, faces, area, volume and box" % (same, n))
    for name, msg in problems[:40]:
        print("   %r: %s" % (name, msg))
    if len(problems) > 40:
        print("   ... %d more" % (len(problems) - 40))
    return 1 if problems else 0


def main(argv):
    opts = {"--no-mass", "--no-mesh"}
    valued = {"--timeout", "--json", "--rhinocode"}
    files, i = [], 0
    while i < len(argv):
        if argv[i] in valued:
            i += 2
            continue
        if argv[i] not in opts:
            files.append(argv[i])
        i += 1
    if len(files) < 2 or files[0] not in ("check", "compare", "step"):
        sys.exit(__doc__)
    action, paths = files[0], [os.path.abspath(p) for p in files[1:]]
    if action in ("compare", "step") and len(paths) % 2:
        sys.exit("%s takes pairs of files" % action)
    for p in (paths[::2] if action == "step" else paths):
        if not os.path.exists(p):
            sys.exit("no such file: " + p)
    job = {"action": action, "mass": "--no-mass" not in argv, "mesh": "--no-mesh" not in argv}
    if action == "step":
        job["pairs"] = list(zip(paths[::2], paths[1::2]))
    else:
        job["files"] = paths
    r = run_in_rhino(job, argv)
    if "--json" in argv:
        with open(argv[argv.index("--json") + 1], "w") as fh:
            json.dump(r, fh, indent=1)
    fail = 0
    if action == "step":
        for (src, dst), s in zip(job["pairs"], r["files"].values()):
            print("%s -> %s: %d objects%s" % (os.path.basename(src), dst, s["objects"],
                                              "" if s["import"] and s["write"] else "  FAILED"))
            fail |= not (s["import"] and s["write"])
    elif action == "check":
        for p in paths:
            fail |= print_check(p, r["files"][p])
    else:
        for po, pr in zip(paths[::2], paths[1::2]):
            fail |= compare(po, pr, r["files"][po], r["files"][pr])
    return fail


try:
    import Rhino  # noqa: F401  (only there when Rhino runs this file)
except ImportError:
    if __name__ == "__main__":
        sys.exit(main(sys.argv[1:]))
else:
    rhino_main()
