"""Display meshes of an import's bodies, made in several worker processes.

Meshing is most of an import, and the kernel uses one core and holds Python's lock (threads gain nothing). So the
bodies that need a mesh of their own go to a few workers (kernel/worker.py, op "mesh", which runs store's own
meshing: the same mesh to the last bit) while Blender sets up the objects; repeated parts get the mesh of the
first one, turned and moved (repeats.py). A small import is meshed right here: starting the workers would take
longer. A part the kernel crashes on takes a worker down, not Blender; it stays without a mesh and is counted."""

import json
import os
import queue
import shutil
import subprocess
import tempfile

import numpy as np

from . import jobs, store
from .repeats import Repeats

MAX_WORKERS = 8
FACES_EACH = 150        # a worker more per so many faces (about 0.3 s of meshing, what one takes to start)
TIMEOUT = 300.0         # s for one body


class Crashed(RuntimeError):
    """The kernel crashed, or never finished, on a body: twice, in two processes."""


def workers_for(bodies, faces):
    """How many workers to start for an import, 0: mesh it here."""
    n = min(MAX_WORKERS, (os.cpu_count() or 1) - 2, bodies, faces // FACES_EACH)
    return n if n > 1 else 0


class _Pool:
    """n workers, each kept busy by a thread of its own (which mostly waits for its answers)."""

    def __init__(self, n):
        from concurrent.futures import ThreadPoolExecutor
        self.dir = tempfile.mkdtemp(prefix="nproto_mesh_")
        self.free, self.all, self.count, self.closed = queue.Queue(), [], 0, False
        try:
            for _ in range(n):
                self.free.put(self._start())
        except OSError:
            self.close()
            raise
        self.threads = ThreadPoolExecutor(n)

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
            json.dump({"op": "mesh", "brep": path + ".sm", "settings": settings, "mesh": path + ".npz"}, f)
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
            entry = z["pts"], z["nrm"], z["tris"], z["loop_n"] if "loop_n" in z.files else None, res["result"]["took"]
        for end in (".sm", ".json", ".npz"):
            os.remove(path + end)
        return entry, res["result"]["said"]

    def close(self):
        self.closed = True
        for s in self.all:
            s.stop()
        if hasattr(self, "threads"):
            self.threads.shutdown(wait=True, cancel_futures=True)
            for s in self.all:              # (one may have been started meanwhile)
                s.stop()
        shutil.rmtree(self.dir, ignore_errors=True)


class Mesher:
    """with Mesher(context, bodies, faces) as m: m.add(...) each body, then m.finish()."""

    def __init__(self, context, bodies, faces):
        self.context = context
        self.repeats = Repeats()
        self.parts = []             # (object, B-rep, settings, future or None, (part it repeats, R, t) or None)
        self.repeated = 0           # bodies that took another's mesh
        self.crashed = []           # names of the objects left without a mesh
        self.pool = None
        n = workers_for(bodies, faces)
        if n:
            try:
                self.pool = _Pool(n)
            except OSError as exc:
                print("NURBS import: no worker processes, meshing here:", exc)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.close()

    def add(self, obj, brep, disp):
        """A body whose geometry is set (store.set_geometry_text, mesh=False; disp: what that returned)."""
        settings = store.body_settings(obj, self.context)
        job = like = None
        if store.remembered_mesh(obj, brep, settings) is None:
            try:
                like = self.repeats.match(brep, disp, len(self.parts))
            except Exception as exc:
                print("NURBS repeated parts:", exc)
            if like is None and self.pool is not None:
                job = self.pool.submit(obj[store.PROP_BREP], settings)
        self.parts.append((obj, brep, settings, job, like))

    def finish(self, progress=None):
        """Every body's mesh, in the order added."""
        made = {}                   # part -> its mesh, for the ones that repeat it
        wanted = {like[0] for *_, like in self.parts if like is not None}
        for i, (obj, brep, settings, job, like) in enumerate(self.parts):
            if progress is not None:
                progress(i, len(self.parts))
            entry = store.remembered_mesh(obj, brep, settings)
            if entry is None and like is not None and like[0] in made:
                entry = self.repeats.carried(i, made[like[0]], *like)
                self.repeated += entry is not None
            if entry is None and job is not None:
                try:
                    entry, said = job.result()
                    if said:
                        print(said, end="")
                except Crashed as exc:
                    print(f"NURBS import: {obj.name}: {exc}")
                    self.crashed.append(obj.name)
                    continue
                except Exception as exc:
                    print(f"NURBS import: {obj.name} is meshed in Blender:", exc)
            if entry is None:
                try:
                    # (a fresh copy, as a worker has it: looking for repeats made the kernel store things in this
                    # one that put its triangles in another order)
                    entry = store.kernel_mesh(store.brep_from_text(obj[store.PROP_BREP]), settings)
                except Exception as exc:
                    print(f"NURBS import: {obj.name}:", exc)
            if entry is None:       # (not all triangles, or an error to be told as always)
                store.write_mesh(obj, brep, self.context, exact=True)
                continue
            store.put_mesh(obj, brep, settings, entry)
            if i in wanted:
                made[i] = entry
