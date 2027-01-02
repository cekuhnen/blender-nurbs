"""What a whole body measures, in its own space: plain numbers, for Blender and for the worker (no bpy here)."""


def measures(brep, acc):
    """{"solid": True, "volume" (signed), "area", "centroid", "moments_of_inertia", "products_of_inertia"} of a closed
    body, {"solid": False, "area"} of an open one, to the relative accuracy acc."""
    if not brep.is_manifold_solid():
        return {"solid": False, "area": float(brep.area(acc))}
    mp = brep.mass_properties(acc)
    out = {k: [float(x) for x in mp[k]] for k in ("centroid", "moments_of_inertia", "products_of_inertia")}
    return {"solid": True, "volume": float(mp["volume"]), "area": float(mp["area"]), **out}
