"""Display meshes of an import's bodies, made in several worker processes.

Meshing is most of an import, and the kernel uses one core and holds Python's lock (threads gain nothing). So the
bodies that need a mesh of their own go to a few workers (kernel/worker.py, op "mesh", which runs store's own
meshing: the same mesh to the last bit) while Blender sets up the objects; they find the overlay's edges and nets
too. They start before the file is read and load meanwhile (ahead). With few workers or none, repeated parts get
the mesh of the first one, turned and moved (repeats.py). A small import is meshed right here: starting the workers
would take longer. A part the kernel crashes on takes a worker down, not Blender; it stays without a mesh and is counted."""

import json
import os
import queue
import re
import shutil
import subprocess
import tempfile

import numpy as np

from . import jobs, meshdetail, store
from .repeats import Repeats

MAX_WORKERS = 8
FACES_EACH = 60         # a worker more per so many faces (they load while the file is read, so little is waited for)
MESH_REPEATS = 4        # so many workers: repeated parts are meshed like the others
TIMEOUT = 300.0         # s for one body


class Crashed(RuntimeError):
    """The kernel crashed, or never finished, on a body: twice, in two processes."""


def workers_for(bodies, faces):
    """How many workers to start for an import, 0: mesh it here."""
    n = min(MAX_WORKERS, (os.cpu_count() or 1) - 2, bodies, faces // FACES_EACH)
    return n if n > 1 else 0


_BODY = re.compile(r"=\s*(?:MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS|SHELL_BASED_SURFACE_MODEL)\b")
_FACE = re.compile(r"=\s*ADVANCED_FACE\b")


def ahead(path):
    """The workers the import of a STEP file will want, started (they load while it is read), or None. Instances
    are not counted: a Mesher that wants more than these starts the rest."""
    try:
        with open(path, "r", errors="replace") as f:
            text = f.read()
        n = workers_for(len(_BODY.findall(text)), len(_FACE.findall(text)))
        return _Pool(n) if n else None
    except OSError:                 # (no file: read_step says so; no processes: meshed here)
        return None


class _Pool:
    """n workers, each kept busy by a thread of its own (which mostly waits for its answers)."""

    def __init__(self, n):
        from concurrent.futures import ThreadPoolExecutor
        self.dir = tempfile.mkdtemp(prefix="nproto_mesh_")
        self.free, self.all, self.count, self.closed = queue.Queue(), [], 0, False
        self.threads = ThreadPoolExecutor(MAX_WORKERS)
        try:
            self.grow(n)
        except OSError:
            self.close()
            raise

    def grow(self, n):
        """At least n workers."""
        while len(self.all) < n:
            self.free.put(self._start())

    def _start(self):
        s = jobs._Server()
        self.all.append(s)
        return s

    def submit(self, text, settings):
        self.count += 1
        return self.threads.submit(self._mesh, os.path.join(self.dir, str(self.count)), text, settings)

    def _mesh(self, path, text, settings):
        with open(path + ".sm", "w", newline="\n") as f:
            f.write(text)
        with open(path + ".json", "w") as f:
            json.dump({"op": "mesh", "brep": path + ".sm", "settings": settings, "mesh": path + ".npz",
                       "disp": path + ".disp"}, f)
        line = None
        for _ in range(2):
            if self.closed:
                raise Crashed("the import was stopped")
            s = self.free.get()
            try:
                line = s.ask(path + ".json", TIMEOUT)
            except (OSError, subprocess.TimeoutExpired):
                line = None
            finally:
                if line is None and not self.closed:
                    s.stop()
                    s = self._start()
                self.free.put(s)
            if line is not None:
                break
        if line is None:
            raise Crashed("the kernel crashed while meshing")
        res = json.loads(line)
        if not res.get("ok"):
            raise RuntimeError(res.get("error", "kernel error"))
        with np.load(path + ".npz") as z:
            shape = bytes.fromhex(res["result"]["rest"]), z["nums"]
            entry = z["pts"], z["nrm"], z["tris"], z["loop_n"] if "loop_n" in z.files else None, res["result"]["took"]
        with open(path + ".disp") as f:
            disp = f.read()
        for end in (".sm", ".json", ".npz", ".disp"):
            os.remove(path + end)
        return entry, disp, shape, res["result"]["said"]

    def close(self):
        self.closed = True
        for s in self.all:
            s.stop()
        self.threads.shutdown(wait=True, cancel_futures=True)
        for s in self.all:                  # (one may have been started meanwhile)
            s.stop()
        shutil.rmtree(self.dir, ignore_errors=True)


class Mesher:
    """with Mesher(context, bodies, faces) as m: m.add(...) each body, then m.finish()."""

    def __init__(self, context, bodies, faces, pool=None):
        """pool: workers started ahead(), closed with this (also when they turn out not to be needed)."""
        self.context = context
        self.parts = []             # _Part of each body
        self.sent = {}              # (B-rep text, settings) -> future: the instances of a part share it
        self.repeated = 0           # bodies that took another's mesh
        self.crashed = []           # names of the objects left without a mesh
        self.pool = pool
        n = workers_for(bodies, faces)
        if not n and pool is not None:
            pool.close()
            self.pool = None
        if n:
            try:
                if pool is None:
                    self.pool = _Pool(n)
                else:
                    pool.grow(n)
            except OSError as exc:
                print("NURBS import: no worker processes, meshing here:", exc)
        # many workers mesh a repeated part sooner than it is recognised here, one body after the other
        self.repeats = Repeats() if n < MESH_REPEATS or self.pool is None else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.close()

    def add(self, obj, brep):
        """A body whose geometry is set (store.set_imported)."""
        p = _Part(obj, brep, meshdetail.import_settings(obj, self.context))
        if self.repeats is not None:
            p.disp = store._display_data(brep)
            p.key = store.mesh_key(obj, brep, p.settings)
            if store.remembered_mesh(p.key) is None:
                try:
                    p.like = self.repeats.match(brep, p.disp, len(self.parts))
                except Exception as exc:
                    print("NURBS repeated parts:", exc)
        if self.pool is not None and p.like is None and (p.key is None or store.remembered_mesh(p.key) is None):
            text = obj[store.PROP_BREP]
            same = text, tuple(p.settings)
            p.job = self.sent.get(same)
            if p.job is None:
                p.job = self.sent[same] = self.pool.submit(text, p.settings)
        self.parts.append(p)

    def finish(self, progress=None):
        """Every body's mesh and overlay data, in the order added."""
        made = {}                   # part -> its mesh, for the ones that repeat it
        wanted = {p.like[0] for p in self.parts if p.like is not None}
        for i, p in enumerate(self.parts):
            if progress is not None:
                progress(i, len(self.parts))
            obj, entry, disp, crashed = p.obj, None, None, False
            if p.job is not None:
                try:
                    entry, disp, shape, said = p.job.result()
                    p.key = p.key or store.mesh_key(obj, p.brep, p.settings, shape)
                    if said:
                        print(said, end="")
                except Crashed as exc:
                    print(f"NURBS import: {obj.name}: {exc}")
                    self.crashed.append(obj.name)
                    crashed = True
                except Exception as exc:
                    print(f"NURBS import: {obj.name} is meshed in Blender:", exc)
            obj[store.PROP_DISP] = disp or json.dumps(p.disp or store._display_data(p.brep))
            if crashed:
                continue
            p.key = p.key or store.mesh_key(obj, p.brep, p.settings)
            if entry is None:
                entry = store.remembered_mesh(p.key)
            if entry is None and p.like is not None and p.like[0] in made:
                entry = self.repeats.carried(i, made[p.like[0]], *p.like)
                self.repeated += entry is not None
            if entry is None:
                try:
                    # (a fresh copy, as a worker has it: looking for repeats made the kernel store things in this
                    # one that put its triangles in another order)
                    entry = store.kernel_mesh(store.brep_from_text(obj[store.PROP_BREP]), p.settings)
                except Exception as exc:
                    print(f"NURBS import: {obj.name}:", exc)
            if entry is None:       # (not all triangles, or an error to be told as always)
                store.write_mesh(obj, p.brep, self.context, exact=True)
                continue
            store.put_mesh(obj, p.brep, p.key, entry, p.settings,
                           meshdetail.same(p.settings, store.body_settings(obj, self.context)))
            if i in wanted:
                made[i] = entry


class _Part:
    def __init__(self, obj, brep, settings):
        self.obj, self.brep, self.settings = obj, brep, settings
        self.key = self.disp = self.job = None      # store.mesh_key, store._display_data, the workers' future
        self.like = None                            # (part it repeats, R, t)
