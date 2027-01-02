"""Tessellate a Brep into numpy arrays and free the kernel's mesh.

Brep.tessellate() returns a PolyBrep the binding never frees (a plain
reference, nodelete): every call leaked its whole mesh, which grew the full
headless suite to ~10 GB. mesh_arrays copies the mesh out (to_numpy_arrays
owns its buffers) and frees the PolyBrep with blender_ext.free_poly_brep.
An older kernel build without it keeps the old (leaking) behaviour.

Shared by the add-on and the worker (which imports it by file name).
"""


def mesh_arrays(sm, brep, corners=False, **kw):
    """(to_numpy_arrays() dict, failures) of brep.tessellate(**kw); failures is
    [] unless return_failures=True is passed. corners: with "corner_normals", a
    row per polygon corner in the order of "faces": the exact normal there of
    the B-rep face the polygon is on ("normals" has one mean per point)."""
    res = brep.tessellate(**kw)
    pb, failures = res if isinstance(res, tuple) else (res, [])
    del res
    a = pb.to_numpy_arrays()
    if corners:
        try:
            a["corner_normals"] = pb.to_numpy_arrays(face_varying_normals=True)["normals"]
        except Exception:                # (a kernel build that cannot)
            pass
    free = getattr(sm.blender_ext, "free_poly_brep", None)
    if free is not None:
        # only after a successful copy: a traceback holding this frame would keep
        # the handle alive, and pybind could hand it out again for a new mesh at
        # the same address (a dangling wrapper)
        free(pb)
    del pb
    return a, failures
