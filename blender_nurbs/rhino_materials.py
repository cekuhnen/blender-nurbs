"""Rhino materials, textures, lights and named views, for the .3dm import (rhino_import) and export (rhino_export).

Import:
  * every Rhino material becomes one Blender material, a Principled BSDF, shared by all its objects. It is made
    from the simple form Rhino keeps of every material, whatever renders it (V-Ray, Octane, Rhino's own): colour,
    gloss, reflection, transparency, refraction and glow; or from the material's physically based form when it
    has one. Its textures become Image Texture nodes: colour, bump, opacity and the physically based maps;
  * a texture inside the .3dm is packed into the .blend file; one on disk is loaded from its path, or found next
    to the .3dm, or found by the end of its path under one of the folders above the .3dm (a drive letter or
    Dropbox folder that changed). Textures not found are listed in the import report;
  * lights become Blender lights, named views become cameras.

Colours: Rhino keeps sRGB colours, Blender linear ones; both directions convert."""

import json
import math
import os
import re

import bpy
import numpy as np
from mathutils import Matrix, Vector

# ON_Texture::TYPE
T_COLOR, T_BUMP, T_OPACITY = 1, 2, 3
T_EMISSION = 25
PBR_INPUTS = {13: "Metallic", 14: "Specular IOR Level", 16: "Roughness", 19: "Sheen Weight", 21: "Coat Weight",
              22: "Coat Roughness", 25: "Emission Color", 30: "Alpha"}

# ON::light_style
L_CAMERA_DIRECTIONAL, L_CAMERA_POINT, L_CAMERA_SPOT = 4, 5, 6
L_DIRECTIONAL, L_POINT, L_SPOT, L_AMBIENT, L_LINEAR, L_RECTANGULAR = 7, 8, 9, 10, 11, 12

LIGHT_LEVEL = 2.0       # W/m^2 at the model for a Rhino light of intensity 1 (about a bright sun's strength)


def to_linear(c):
    c = max(0.0, float(c))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def to_srgb(c):
    c = max(0.0, float(c))
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055


def linear3(rgb):
    return tuple(to_linear(x) for x in rgb[:3])


def srgb3(rgb):
    return tuple(min(1.0, to_srgb(x)) for x in rgb[:3])


def basename(path):
    return re.split(r"[\\/]", path)[-1] if path else ""


# --------------------------------------------------------------------------
# Finding textures
# --------------------------------------------------------------------------

class TextureFinder:
    """Images for the textures of one import: from inside the .3dm, from their path (full, else relative to the
    .3dm, as Rhino tries them), next to the .3dm, or by the end of their path under a folder above the .3dm. Each
    image is made once (per colour space)."""

    def __init__(self, path_3dm, files):
        self.base = os.path.dirname(os.path.abspath(path_3dm))
        self.stem = os.path.splitext(os.path.basename(path_3dm))[0]
        self.inside = {basename(k).lower(): (k, v) for k, v in (files or {}).items()}
        self._dirs = {}
        self.images = {}
        self.missing = []
        self.where = {"inside": 0, "disk": 0, "moved": 0}

    def _listing(self, d):
        if d not in self._dirs:
            try:
                self._dirs[d] = {n.lower(): n for n in os.listdir(d)}
            except OSError:
                self._dirs[d] = {}
        return self._dirs[d]

    def _ancestors(self):
        out, d = [], self.base
        while True:
            out.append(d)
            up = os.path.dirname(d)
            if up == d:
                return out
            d = up

    def locate(self, path, relative=""):
        """("inside", name, bytes), ("disk", path), ("moved", path) or None. ``relative`` is the path the .3dm saved
        relative to itself (openNURBS' RelativePath, e.g. ``.\\maps\\wood.png``): a full path from another computer
        (``C:\\Users\\...`` on a Mac) is missing there, but the relative one still names the file."""
        name = basename(path)
        if not name:
            return None
        hit = self.inside.get(name.lower())
        if hit is not None:
            return ("inside", hit[0], hit[1])
        if os.path.isfile(path):
            return ("disk", path)
        rel = [p for p in re.split(r"[\\/]", relative or "") if p]
        if rel and not rel[0].endswith(":"):
            cand = os.path.normpath(os.path.join(self.base, *rel))
            if os.path.isfile(cand):
                return ("disk", cand)
        for d in (self.base, os.path.join(self.base, self.stem + "_embedded_files"),
                  os.path.join(self.base, "Textures"), os.path.join(self.base, "maps")):
            real = self._listing(d).get(name.lower())
            if real is not None:
                return ("moved", os.path.join(d, real))
        parts = [p for p in re.split(r"[\\/]", path) if p and not p.endswith(":")]
        for a in self._ancestors():
            names = self._listing(a)
            for i in range(len(parts) - 1):
                first = names.get(parts[i].lower())
                if first is None:
                    continue
                cand = os.path.join(a, first, *parts[i + 1:])
                if os.path.isfile(cand):
                    return ("moved", cand)
        return None

    def image(self, path, non_color=False, relative=""):
        key = (path.lower(), non_color)
        if key in self.images:
            return self.images[key]
        img = None
        loc = self.locate(path, relative)
        try:
            if loc is None:
                pass
            elif loc[0] == "inside":
                name, data = loc[1], loc[2]
                img = bpy.data.images.new(basename(name), 8, 8)
                img.pack(data=data, data_len=len(data))
                img.source = 'FILE'
                img.filepath_raw = basename(name)
            else:
                img = bpy.data.images.load(loc[1], check_existing=not non_color)
        except Exception as exc:          # a format Blender cannot read
            print(f"NURBS .3dm: texture {path}: {exc}")
            img = None
        if img is None:
            if path not in self.missing:
                self.missing.append(path)
        else:
            if non_color:
                img.colorspace_settings.name = 'Non-Color'
            if not any(k[0] == key[0] for k in self.images):
                self.where[loc[0]] += 1
        self.images[key] = img
        return img


# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------

def _socket(sockets, name, kind=None):
    for s in sockets:
        if s.name == name and (kind is None or s.type == kind):
            return s
    return None


def _set(bsdf, name, value):
    s = bsdf.inputs.get(name)
    if s is not None:
        s.default_value = value


def _uvw_node(nt, uvw, x, y):
    """A Mapping node for a texture's UV transform (None when it has none), fed by the UV coordinates."""
    M = Matrix([list(r) for r in uvw])
    if all(abs(M[i][j] - (1.0 if i == j else 0.0)) < 1e-9 for i in range(4) for j in range(4)):
        return None
    loc, rot, sca = M.decompose()
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (x - 400, y)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (x - 200, y)
    mp.inputs["Location"].default_value = loc
    mp.inputs["Rotation"].default_value = rot.to_euler()
    mp.inputs["Scale"].default_value = sca
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    return mp


def _texture(nt, tex, img, x, y):
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = img
    tn.location = (x, y)
    tn.extension = 'EXTEND' if tex.get("clamp") else 'REPEAT'
    tn.label = basename(tex["path"])
    mp = _uvw_node(nt, tex["uvw"], x, y)
    if mp is not None:
        nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
    return tn


def _simple(bsdf, md):
    """Principled values from Rhino's simple material: (base colour, alpha, roughness, metallic)."""
    d = linear3(md["color"])
    refl = float(md.get("reflectivity", 0.0))
    fresnel = bool(md.get("fresnel", False))
    t = float(md.get("transparency", 0.0))
    ior = float(md.get("ior", 1.5))
    if not 1.0 <= ior <= 5.0:
        ior = 1.5
    shine = float(md.get("shine", 0.0))
    base, metallic = d, 0.0
    if refl > 0.0 and not fresnel:          # a metal: its reflection colour, as much as it reflects
        rc = linear3(md.get("reflection", (1.0, 1.0, 1.0)))
        base = tuple(a * (1.0 - refl) + b * refl for a, b in zip(d, rc))
        metallic = refl
        rough = float(md.get("reflection_glossiness", 0.0))
    else:
        rough = 1.0 - 0.8 * shine
        if refl > 0.0:                      # a varnish: a clear coat
            _set(bsdf, "Coat Weight", refl)
            _set(bsdf, "Coat Roughness", float(md.get("reflection_glossiness", 0.0)))
    rough = min(1.0, max(0.0, rough))
    alpha = 1.0
    if t > 0.0:
        if ior > 1.01:                      # glass, clear plastic: light goes through
            _set(bsdf, "Transmission Weight", t)
            rough = min(rough, float(md.get("refraction_glossiness", 0.0))) if t >= 0.5 else rough
        else:
            alpha = 1.0 - t
    _set(bsdf, "IOR", ior)
    e = linear3(md.get("emission", (0.0, 0.0, 0.0)))
    if md.get("unlit"):
        e = base
    if max(e) > 0.004:
        _set(bsdf, "Emission Color", (*e, 1.0))
        _set(bsdf, "Emission Strength", 1.0)
    return base, alpha, rough, metallic


def _pbr(bsdf, p):
    base = linear3(p["base_color"])
    metallic = float(p.get("metallic", 0.0))
    rough = float(p.get("roughness", 0.5))
    opacity = float(p.get("opacity", 1.0))
    if opacity < 1.0:
        _set(bsdf, "Transmission Weight", 1.0 - opacity)
    ior = float(p.get("opacity_ior", 1.5))
    _set(bsdf, "IOR", ior if 1.0 <= ior <= 5.0 else 1.5)
    _set(bsdf, "Specular IOR Level", float(p.get("specular", 0.5)))
    _set(bsdf, "Coat Weight", float(p.get("clearcoat", 0.0)))
    _set(bsdf, "Coat Roughness", float(p.get("clearcoat_roughness", 0.0)))
    _set(bsdf, "Sheen Weight", float(p.get("sheen", 0.0)))
    _set(bsdf, "Subsurface Weight", float(p.get("subsurface", 0.0)))
    _set(bsdf, "Anisotropic", float(p.get("anisotropic", 0.0)))
    e = linear3(p.get("emission", (0.0, 0.0, 0.0)))
    if max(e) > 0.004:
        _set(bsdf, "Emission Color", (*e, 1.0))
        _set(bsdf, "Emission Strength", 1.0)
    return base, float(p.get("alpha", 1.0)), rough, metallic


def make_material(md, finder=None):
    """A Blender material from a material dict of read_3dm."""
    mat = bpy.data.materials.new(md.get("name") or "Rhino Material")
    if mat.node_tree is None:                 # (Blender before 5: materials without nodes by default)
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'), None) or nt.nodes.new(
            "ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    p = md.get("pbr")
    base, alpha, rough, metallic = _pbr(bsdf, p) if p else _simple(bsdf, md)
    _set(bsdf, "Base Color", (*base, 1.0))
    _set(bsdf, "Alpha", alpha)
    _set(bsdf, "Roughness", rough)
    _set(bsdf, "Metallic", metallic)
    mat.diffuse_color = (*base, alpha)
    mat.roughness = rough
    mat.metallic = metallic
    if finder is not None:
        _textures(nt, bsdf, md, finder)
    return mat


def _textures(nt, bsdf, md, finder):
    x, y = bsdf.location.x - 420, bsdf.location.y + 300
    used = set()
    for tex in md.get("textures", ()):
        typ = int(tex["type"])
        if not tex.get("on", True) or not tex.get("path"):
            continue
        if typ == T_COLOR:
            target = "Base Color"
        elif typ == T_BUMP:
            target = "Normal"
        elif typ == T_OPACITY:
            target = "Alpha"
        elif typ in PBR_INPUTS:
            target = PBR_INPUTS[typ]
        else:
            continue
        if target in used or bsdf.inputs.get(target) is None:
            continue
        img = finder.image(tex["path"], non_color=typ not in (T_COLOR, T_EMISSION), relative=tex.get("relative", ""))
        if img is None:
            continue
        used.add(target)
        tn = _texture(nt, tex, img, x, y)
        y -= 300
        amount = float(tex.get("amount", 1.0))
        if typ == T_BUMP:
            bump = nt.nodes.new("ShaderNodeBump")
            bump.location = (bsdf.location.x - 200, tn.location.y)
            lo, hi = tex.get("bump", (0.0, 1.0))
            bump.inputs["Strength"].default_value = min(1.0, max(0.0, amount * abs(hi - lo)))
            nt.links.new(tn.outputs["Color"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        elif typ == T_COLOR and amount < 0.999:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = 'RGBA'
            mix.location = (bsdf.location.x - 200, tn.location.y)
            mix.inputs["Factor"].default_value = max(0.0, amount)
            _socket(mix.inputs, "A", 'RGBA').default_value = bsdf.inputs["Base Color"].default_value
            nt.links.new(tn.outputs["Color"], _socket(mix.inputs, "B", 'RGBA'))
            nt.links.new(_socket(mix.outputs, "Result", 'RGBA'), bsdf.inputs["Base Color"])
        else:
            nt.links.new(tn.outputs["Color"], bsdf.inputs[target])
            if target == "Emission Color":
                _set(bsdf, "Emission Strength", 1.0)


def material_has_textures(md):
    return any(t.get("on", True) and t.get("path") for t in md.get("textures", ()))


# --------------------------------------------------------------------------
# Lights
# --------------------------------------------------------------------------

def _frame(z, x_hint=None):
    """A rotation whose local -Z points along z (a light's or camera's direction), its X along x_hint."""
    z = Vector(z).normalized()
    if x_hint is not None and Vector(x_hint).length > 1e-12:
        x = Vector(x_hint).normalized()
        x = (x - x.dot(-z) * -z).normalized()
        y = (-z).cross(x)
        return Matrix((x, y, -z)).transposed()
    return z.to_track_quat('-Z', 'Y').to_matrix()


def make_light(L, f, center, scale_length=1.0):
    """A Blender light object from a light dict of read_3dm (None for ambient lights). f: Blender units per file
    unit; center: the model's middle (Blender units), where a light's brightness is matched."""
    style = int(L["style"])
    if style == L_AMBIENT:
        return None
    loc = Vector(L["location"]) * f
    direction = Vector(L["direction"])
    length, width = Vector(L["length"]) * f, Vector(L["width"]) * f
    color = linear3(L["color"])
    intensity = max(0.0, float(L["intensity"]))
    name = L.get("name") or "Rhino Light"
    d_m = max((loc - Vector(center)).length * scale_length, 1e-3)        # metres to the model
    if style in (L_DIRECTIONAL, L_CAMERA_DIRECTIONAL):
        data = bpy.data.lights.new(name, 'SUN')
        data.energy = intensity * LIGHT_LEVEL
        R = _frame(direction)
    elif style in (L_SPOT, L_CAMERA_SPOT):
        data = bpy.data.lights.new(name, 'SPOT')
        data.energy = intensity * LIGHT_LEVEL * 4.0 * math.pi * d_m * d_m
        half = float(L.get("spot_angle", math.radians(30.0)))
        data.spot_size = min(math.pi, max(math.radians(1.0), 2.0 * half))
        data.spot_blend = min(1.0, max(0.0, 1.0 - float(L.get("hot_spot", 0.5))))
        R = _frame(direction)
    elif style in (L_RECTANGULAR, L_LINEAR) and length.length > 0.0:
        data = bpy.data.lights.new(name, 'AREA')
        data.shape = 'RECTANGLE'
        data.size = length.length
        if style == L_RECTANGULAR and width.length > 0.0:
            data.size_y = width.length
            loc = loc + 0.5 * length + 0.5 * width
        else:
            data.size_y = max(length.length * 0.02, 1e-4)
            loc = loc + 0.5 * length
        data.energy = intensity * LIGHT_LEVEL * math.pi * d_m * d_m
        R = _frame(direction if direction.length > 1e-12 else (width.cross(length) if width.length else (0, 0, -1)),
                   x_hint=length)
    else:
        data = bpy.data.lights.new(name, 'POINT')
        data.energy = intensity * LIGHT_LEVEL * 4.0 * math.pi * d_m * d_m
        R = Matrix.Identity(3)
    data.color = color
    obj = bpy.data.objects.new(name, data)
    obj.matrix_world = Matrix.Translation(loc) @ R.to_4x4()
    if not L.get("enabled", True):
        obj.hide_viewport = True
        obj.hide_render = True
    # (the export gives Rhino the same intensity back while the energy is unchanged)
    obj["rhino_light"] = json.dumps({"style": style, "intensity": intensity, "energy": data.energy})
    return obj


# --------------------------------------------------------------------------
# Named views
# --------------------------------------------------------------------------

SENSOR = 36.0


def make_camera(V, f, aspect=16.0 / 9.0):
    """A Blender camera object from a named view of read_3dm: the same camera frame and field of view (from
    Rhino's frustum, not its lens number: Rhino's 35 mm lens fits the view's shorter side to 24 mm). aspect: the
    scene's frame (width / height). A view of another shape than the scene's frame is shown as Rhino shows it in
    a viewport of that shape: the scene frame's shorter side gets the angle of the view's shorter side
    (ON_Viewport::SetFrustumAspect), so the lens stays the same."""
    name = V.get("name") or "Named View"
    left, right, bottom, top, near, far = (float(x) for x in V["frustum"])
    cam = bpy.data.cameras.new(name)
    w, h = right - left, top - bottom
    cam.sensor_fit = 'VERTICAL' if aspect >= 1.0 else 'HORIZONTAL'
    cam.sensor_width = SENSOR
    cam.sensor_height = SENSOR
    span = min(w, h)                         # the frame's shorter side, at the near plane
    if V["projection"] == "parallel":
        cam.type = 'ORTHO'
        cam.ortho_scale = span * f
    else:
        cam.type = 'PERSP'
        cam.lens = SENSOR * near / span
    cam.shift_x = 0.5 * (right + left) / span
    cam.shift_y = 0.5 * (top + bottom) / span
    cam.clip_start = max(near * f * 0.01, 1e-4) if V["projection"] != "parallel" else 1e-4
    cam.clip_end = max(far * f * 10.0, cam.clip_start * 10.0)
    loc = Vector(V["location"]) * f
    X, Y, Z = Vector(V["x"]), Vector(V["y"]), Vector(V["z"])
    tgt = Vector(V["target"]) * f
    cam.dof.focus_distance = max((tgt - loc).dot(-Z.normalized()), 0.0) or 10.0
    obj = bpy.data.objects.new(name, cam)
    R = Matrix((X.normalized(), Y.normalized(), Z.normalized())).transposed()
    obj.matrix_world = Matrix.Translation(loc) @ R.to_4x4()
    obj["rhino_view"] = json.dumps({"projection": V["projection"], "aspect": w / max(top - bottom, 1e-12),
                                    "target": list(tgt)})
    return obj


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------

def principled(mat):
    if mat is None or mat.node_tree is None:
        return None
    out = next((n for n in mat.node_tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if out is not None and out.inputs["Surface"].links:
        n = out.inputs["Surface"].links[0].from_node
        if n.type == 'BSDF_PRINCIPLED':
            return n
    return next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)


def _image_into(socket):
    """(Image Texture node, amount, colour under it) feeding a socket: directly, as a Mix's B (amount: its
    factor), or as a Bump's height (amount: its strength); (None, 0, None) when none does."""
    for link in socket.links:
        n = link.from_node
        if n.type == 'TEX_IMAGE':
            return n, 1.0, None
        if n.type == 'MIX' and getattr(n, "data_type", "") == 'RGBA':
            b, a = _socket(n.inputs, "B", 'RGBA'), _socket(n.inputs, "A", 'RGBA')
            for l2 in b.links:
                if l2.from_node.type == 'TEX_IMAGE':
                    return l2.from_node, float(n.inputs["Factor"].default_value), tuple(a.default_value)
        if n.type == 'BUMP':
            for l2 in n.inputs["Height"].links:
                if l2.from_node.type == 'TEX_IMAGE':
                    return l2.from_node, float(n.inputs["Strength"].default_value), None
    return None, 0.0, None


def _uvw_of(tn):
    """A texture's UV transform (4 x 4 rows) from a Mapping node before it (identity without one)."""
    for link in tn.inputs["Vector"].links:
        n = link.from_node
        if n.type == 'MAPPING':
            M = Matrix.LocRotScale(Vector(n.inputs["Location"].default_value),
                                   n.inputs["Rotation"].default_value, Vector(n.inputs["Scale"].default_value))
            return [list(r) for r in M]
    return [list(r) for r in Matrix.Identity(4)]


TEXTURE_INPUTS = (("Base Color", T_COLOR), ("Normal", T_BUMP), ("Alpha", T_OPACITY), ("Metallic", 13),
                  ("Specular IOR Level", 14), ("Roughness", 16), ("Coat Weight", 21), ("Coat Roughness", 22),
                  ("Emission Color", T_EMISSION))


class MaterialWriter:
    """write_3dm's "materials" and "files" from Blender materials, one entry each. A Principled BSDF becomes
    Rhino's physically based material, with its simple form beside it (for older Rhinos and other programs);
    image textures become textures, their images inside the .3dm (packed ones always, others when embed)."""

    def __init__(self, embed=True, folder=""):
        self.embed = embed
        self.folder = folder            # where a packed image is said to be (Rhino finds files inside by full path)
        self.index = {}
        self.list = []
        self.files = {}
        self.channels = {}
        self.missing = []

    def of(self, mat):
        """List index of a material (-1 for none)."""
        if mat is None:
            return -1
        if mat.name not in self.index:
            self.index[mat.name] = len(self.list)
            self.list.append(self._dict(mat))
        return self.index[mat.name]

    def face_channel(self, base, k):
        """The material channel (1, 2...) by which faces of an object of material `base` use material `k` (both
        list indices; 0: the object's own material). Rhino numbers a material's channels in order."""
        if base < 0 or k < 0 or k == base:
            return 0
        chans = self.channels.setdefault(base, [])
        if k not in chans:
            chans.append(k)
        return chans.index(k) + 1

    def result(self):
        for b, ks in self.channels.items():
            self.list[b]["channels"] = list(ks)
        return self.list, self.files

    def _path(self, img):
        """The path a texture names its image by; the image goes inside the .3dm when packed or embedding."""
        if img.packed_file is not None:
            name = basename(img.filepath_raw or img.filepath) or (img.name + ".png")
            path = os.path.normpath(os.path.join(self.folder, name)) if self.folder else name
            self.files[path] = bytes(img.packed_file.data)
            return path
        p = bpy.path.abspath(img.filepath_raw or img.filepath)
        if not p or not os.path.isfile(p):
            self.missing.append(img.name)
            return None
        p = os.path.normpath(p)
        if self.embed:
            with open(p, "rb") as fh:
                self.files[p] = fh.read()
        return p

    def _dict(self, mat):
        d = {"name": mat.name}
        b = principled(mat)
        if b is None:
            c = mat.diffuse_color
            d.update(color=(*srgb3(c), 1.0), transparency=1.0 - float(c[3]), shine=1.0 - float(mat.roughness),
                     reflectivity=float(mat.metallic))
            return d
        I = b.inputs

        def v(name, default=0.0):
            s = I.get(name)
            return float(s.default_value) if s is not None else default

        tn, amount, under = _image_into(I["Base Color"])
        base = tuple(under[:3]) if under is not None else tuple(I["Base Color"].default_value[:3])
        metal, rough, alpha = v("Metallic"), v("Roughness", 0.5), v("Alpha", 1.0)
        trans, ior, coat = v("Transmission Weight"), v("IOR", 1.5), v("Coat Weight")
        coat_r, spec = v("Coat Roughness"), v("Specular IOR Level", 0.5)
        es = v("Emission Strength")
        e = tuple(min(1.0, x * es) for x in I["Emission Color"].default_value[:3]) if I.get("Emission Color") \
            else (0.0, 0.0, 0.0)
        d.update(color=(*srgb3(base), 1.0), transparency=trans if trans > 0.0 else 1.0 - alpha, ior=ior,
                 reflectivity=metal if metal > 0.0 else coat, fresnel=metal <= 0.0 and coat > 0.0,
                 shine=min(1.0, max(0.0, (1.0 - rough) / 0.8)),
                 reflection_glossiness=rough if metal > 0.0 else coat_r,
                 refraction_glossiness=rough if trans > 0.0 else 0.0, emission=(*srgb3(e), 1.0))
        d["pbr"] = {"base_color": (*srgb3(base), 1.0), "metallic": metal, "roughness": rough, "specular": spec,
                    "opacity": 1.0 - trans, "opacity_ior": ior, "emission": (*srgb3(e), 1.0), "clearcoat": coat,
                    "clearcoat_roughness": coat_r, "sheen": v("Sheen Weight"), "subsurface": v("Subsurface Weight"),
                    "anisotropic": v("Anisotropic"), "alpha": alpha}
        tex = []
        for name, typ in TEXTURE_INPUTS:
            s = I.get(name)
            if s is None or not s.links:
                continue
            node, amt, _ = _image_into(s)
            if node is None or node.image is None:
                continue
            path = self._path(node.image)
            if path:
                tex.append({"type": typ, "path": path, "uvw": _uvw_of(node), "amount": amt, "on": True})
        d["textures"] = tex
        return d


def light_dict(obj, G, k, center, scale_length=1.0):
    """write_3dm's "light" geometry of a Blender light (G: its world -> file transform; k: file units per
    Blender unit; center: where the import matched brightness, Blender units). None for a light Rhino has no
    kind for."""
    data = obj.data
    M = obj.matrix_world
    loc_b = M.translation
    R = M.to_3x3().normalized()
    X, Y, Z = R.col[0], R.col[1], R.col[2]
    to_file = lambda p: list(np.asarray(G, float)[:3, :3] @ np.asarray(p, float) + np.asarray(G, float)[:3, 3])
    d_m = max((loc_b - Vector(center)).length * scale_length, 1e-3)
    sphere = LIGHT_LEVEL * 4.0 * math.pi * d_m * d_m
    g = {"location": to_file(loc_b), "direction": list(-Z), "color": (*srgb3(data.color), 1.0),
         "enabled": not obj.hide_render, "name": obj.name}
    if data.type == 'SUN':
        g["style"], intensity = L_DIRECTIONAL, data.energy / LIGHT_LEVEL
    elif data.type == 'SPOT':
        g["style"], intensity = L_SPOT, data.energy / sphere
        g["spot_angle"] = 0.5 * data.spot_size
        g["hot_spot"] = 1.0 - data.spot_blend
    elif data.type == 'AREA':
        sx = data.size
        sy = data.size if data.shape in ('SQUARE', 'DISK') else data.size_y
        length, width = X * sx * k, Y * sy * k
        g["location"] = to_file(loc_b - 0.5 * X * sx - 0.5 * Y * sy)
        g["length"], g["width"] = list(length), list(width)
        g["style"], intensity = L_RECTANGULAR, data.energy / (LIGHT_LEVEL * math.pi * d_m * d_m)
    elif data.type == 'POINT':
        g["style"], intensity = L_POINT, data.energy / sphere
    else:
        return None
    try:
        was = json.loads(obj.get("rhino_light") or "{}")
    except ValueError:
        was = {}
    if was and abs(float(was.get("energy", -1.0)) - data.energy) <= 1e-6 * max(1.0, data.energy):
        intensity = float(was["intensity"])           # unchanged since the import: Rhino's own value
    g["intensity"] = intensity
    return g


def view_dict(obj, scene, G, k):
    """write_3dm's named view of a Blender camera (G: world -> file; k: file units per Blender unit): the same
    camera frame and frame, as the scene's render size shows it."""
    cam = obj.data
    M = obj.matrix_world
    R = M.to_3x3().normalized()
    frame = cam.view_frame(scene=scene)                # 4 corners in camera space, shift and fit included
    xs, ys = [p.x for p in frame], [p.y for p in frame]
    near, far = max(cam.clip_start, 1e-6) * k, cam.clip_end * k
    if cam.type == 'ORTHO':
        lrbt = [min(xs) * k, max(xs) * k, min(ys) * k, max(ys) * k]
        projection = "parallel"
    else:
        z = -frame[0].z
        lrbt = [near * min(xs) / z, near * max(xs) / z, near * min(ys) / z, near * max(ys) / z]
        projection = "perspective"
    loc = np.asarray(G, float)[:3, :3] @ np.asarray(M.translation, float) + np.asarray(G, float)[:3, 3]
    focus = (cam.dof.focus_distance or 10.0) * k
    Z = np.asarray(R.col[2], float)
    return {"name": obj.name, "projection": projection, "location": list(loc), "x": list(R.col[0]),
            "y": list(R.col[1]), "z": list(Z), "frustum": (*lrbt, near, far), "target": list(loc - Z * focus)}
