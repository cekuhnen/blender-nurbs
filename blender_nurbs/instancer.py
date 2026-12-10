"""Block instancers: many instances of one block as ONE object.

A Rhino file can place one block tens or hundreds of thousands of times (a
SpaceMusic particle export). One Blender object per instance makes such a file
slow to open, slow to draw and slow for every tool that looks at all objects.
An instancer holds them all: a mesh with one vertex per instance (at its
position) and each instance's full 4 x 4 transform in the point attribute
`nproto_xform`, and a Geometry Nodes modifier that places the block's
collection at each transform. Its instances draw and render as collection
instances do, the .3dm export writes them as Rhino block instances again, and
Separate Instances turns an instancer into one collection-instance empty per
instance.
"""

import bpy
import numpy as np
from mathutils import Matrix

MARK = "nproto_instancer"            # custom property on the object (its value: the format version)
ATTR = "nproto_xform"                # FLOAT4X4 point attribute: each instance's transform (object space)
GROUP = "NURBS Proto Instances"      # the shared node group
VERSION = 1
IN_BLOCK, IN_POINTS, IN_SIZE = "Block", "Points in Viewport", "Point Size"


def is_instancer(obj):
    return obj is not None and obj.type == 'MESH' and bool(obj.get(MARK))


def node_group():
    """The shared node group (made on first use; one of another version is left alone)."""
    for ng in bpy.data.node_groups:
        if ng.bl_idname == 'GeometryNodeTree' and ng.get(MARK) == VERSION:
            return ng
    ng = bpy.data.node_groups.new(GROUP, 'GeometryNodeTree')
    ng[MARK] = VERSION
    it = ng.interface
    it.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    it.new_socket(IN_BLOCK, in_out='INPUT', socket_type='NodeSocketCollection')
    s = it.new_socket(IN_POINTS, in_out='INPUT', socket_type='NodeSocketBool')
    s.default_value = False
    s.description = "Show each instance as a point in the viewport (renders show the full block)"
    s = it.new_socket(IN_SIZE, in_out='INPUT', socket_type='NodeSocketFloat')
    s.default_value, s.min_value = 0.01, 0.0
    s.subtype = 'DISTANCE'
    s.description = "Radius of the points in the viewport"
    it.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')

    n, L = ng.nodes, ng.links
    gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    ci = n.new("GeometryNodeCollectionInfo")
    ci.transform_space = 'ORIGINAL'
    iop = n.new("GeometryNodeInstanceOnPoints")
    na = n.new("GeometryNodeInputNamedAttribute")
    na.data_type = 'FLOAT4X4'
    na.inputs["Name"].default_value = ATTR
    sit = n.new("GeometryNodeSetInstanceTransform")
    pts = n.new("GeometryNodeMeshToPoints")
    isv = n.new("GeometryNodeIsViewport")
    both = n.new("FunctionNodeBooleanMath")
    both.operation = 'AND'
    sw = n.new("GeometryNodeSwitch")
    sw.input_type = 'GEOMETRY'

    L.new(gi.outputs[IN_BLOCK], ci.inputs["Collection"])
    L.new(gi.outputs["Geometry"], iop.inputs["Points"])
    L.new(ci.outputs[0], iop.inputs["Instance"])
    L.new(iop.outputs[0], sit.inputs["Instances"])
    L.new(na.outputs["Attribute"], sit.inputs["Transform"])
    L.new(gi.outputs["Geometry"], pts.inputs["Mesh"])
    L.new(gi.outputs[IN_SIZE], pts.inputs["Radius"])
    L.new(isv.outputs[0], both.inputs[0])
    L.new(gi.outputs[IN_POINTS], both.inputs[1])
    L.new(both.outputs[0], sw.inputs["Switch"])
    L.new(sit.outputs[0], sw.inputs["False"])
    L.new(pts.outputs[0], sw.inputs["True"])
    L.new(sw.outputs[0], go.inputs["Geometry"])
    for k, nd in enumerate((gi, ci, na, iop, sit, isv, both, pts, sw, go)):
        nd.location = (200 * k, 0)
    return ng


def _socket_id(ng, name):
    for item in ng.interface.items_tree:
        if getattr(item, "in_out", None) == 'INPUT' and item.name == name:
            return item.identifier
    raise KeyError(name)


def modifier(obj):
    for m in obj.modifiers:
        if m.type == 'NODES' and m.node_group is not None and m.node_group.get(MARK):
            return m
    return None


# A Geometry Nodes modifier's inputs: newer Blender keeps them in modifier.properties.inputs (one struct
# per socket, its value in .value); older Blender kept them as custom properties, modifier["Socket_1"].

def _get(m, name):
    ident = _socket_id(m.node_group, name)
    props = getattr(m, "properties", None)
    if props is not None:
        return getattr(props.inputs, ident).value
    return m[ident]


def _set(m, name, value):
    ident = _socket_id(m.node_group, name)
    props = getattr(m, "properties", None)
    if props is not None:
        getattr(props.inputs, ident).value = value
    else:
        m[ident] = value


def get_input(obj, name):
    m = modifier(obj)
    return None if m is None else _get(m, name)


def set_input(obj, name, value):
    m = modifier(obj)
    if m is not None:
        _set(m, name, value)
        obj.update_tag()


def input_path(obj, name):
    """(owner, property) of an input, for layout.prop."""
    m = modifier(obj)
    if m is None:
        return None, None
    ident = _socket_id(m.node_group, name)
    props = getattr(m, "properties", None)
    return (getattr(props.inputs, ident), "value") if props is not None else (m, f'["{ident}"]')


def block_of(obj):
    """The collection an instancer places."""
    return get_input(obj, IN_BLOCK)


def count(obj):
    return len(obj.data.vertices)


def matrices(obj):
    """Each instance's transform in the object's space, (N, 4, 4) float64."""
    n = count(obj)
    att = obj.data.attributes.get(ATTR)
    if att is None or n == 0:
        return np.zeros((0, 4, 4))
    buf = np.empty(n * 16, np.float32)
    att.data.foreach_get("value", buf)
    return buf.reshape(n, 4, 4).transpose(0, 2, 1).astype(float)          # stored column by column


def make(name, block, M, coll, point_size=0.01):
    """An instancer of collection `block` at transforms M (N, 4, 4) in world space, linked to `coll`."""
    M = np.asarray(M, float).reshape(-1, 4, 4)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(M))
    me.vertices.foreach_set("co", M[:, :3, 3].astype(np.float32).ravel())
    att = me.attributes.new(ATTR, 'FLOAT4X4', 'POINT')
    att.data.foreach_set("value", np.ascontiguousarray(M.transpose(0, 2, 1)).astype(np.float32).ravel())
    obj = bpy.data.objects.new(name, me)
    obj[MARK] = VERSION
    coll.objects.link(obj)
    m = obj.modifiers.new("Block Instances", 'NODES')
    m.node_group = node_group()
    _set(m, IN_BLOCK, block)
    _set(m, IN_SIZE, float(point_size))
    return obj


def point_size(block, M):
    """A point radius for the viewport: about half an instance's typical size."""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for o in block.all_objects:
        B = np.array(o.bound_box, float) @ np.array(o.matrix_world, float)[:3, :3].T + np.array(o.matrix_world.translation)
        lo, hi = np.minimum(lo, B.min(axis=0)), np.maximum(hi, B.max(axis=0))
    size = float(np.linalg.norm(hi - lo)) if np.all(np.isfinite(lo)) else 1.0
    s = np.cbrt(np.abs(np.linalg.det(M[:, :3, :3]))) if len(M) else np.ones(1)
    r = 0.5 * float(np.median(s)) * size
    return r if np.isfinite(r) and r > 0 else 0.01


def separate(obj):
    """Replace an instancer with one collection-instance empty per instance; returns the empties."""
    block = block_of(obj)
    W = np.array(obj.matrix_world, float)[None] @ matrices(obj)
    colls = list(obj.users_collection) or [bpy.context.scene.collection]
    name = block.name if block is not None else obj.name
    color = tuple(obj.color)
    out = []
    for X in W:
        e = bpy.data.objects.new(name, None)
        e.instance_type = 'COLLECTION'
        e.instance_collection = block
        e.matrix_world = Matrix(X.tolist())
        e.color = color
        for c in colls:
            c.objects.link(e)
        out.append(e)
    me = obj.data
    bpy.data.objects.remove(obj)
    if me.users == 0:
        bpy.data.meshes.remove(me)
    return out


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

BIG = 20000          # Separate Instances asks first above this many


class NPROTO_OT_separate_instances(bpy.types.Operator):
    """Turn the selected block instancers into one collection-instance object per instance, to move single
    instances by hand (slow for many: a file with 100,000 instances makes 100,000 objects)"""
    bl_idname = "nproto.separate_instances"
    bl_label = "Separate Instances"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return any(is_instancer(o) for o in context.selected_objects)

    def invoke(self, context, event):
        n = sum(count(o) for o in context.selected_objects if is_instancer(o))
        if n > BIG:
            return context.window_manager.invoke_confirm(
                self, event, title="Separate Instances",
                message=f"This makes {n:,} objects, which can make Blender slow. Continue?", confirm_text="Separate")
        return self.execute(context)

    def execute(self, context):
        objs = [o for o in context.selected_objects if is_instancer(o)]
        made = []
        for o in objs:
            made += separate(o)
        for e in made:
            e.select_set(True)
        if made:
            context.view_layer.objects.active = made[-1]
        self.report({'INFO'}, f"Separated {len(objs)} instancer(s) into {len(made):,} objects")
        return {'FINISHED'}


def draw_panel(layout, obj):
    """The block instancer box in the sidebar's Active Object panel."""
    box = layout.box()
    block = block_of(obj)
    box.label(text=f"{count(obj):,} instances of {block.name if block else '(no block)'}", icon='OUTLINER_OB_GROUP_INSTANCE')
    m, path = input_path(obj, IN_POINTS)
    if m is not None:
        box.prop(m, path, text=IN_POINTS)
        row = box.row()
        row.active = bool(get_input(obj, IN_POINTS))
        m2, path2 = input_path(obj, IN_SIZE)
        row.prop(m2, path2, text=IN_SIZE)
    box.operator(NPROTO_OT_separate_instances.bl_idname, icon='MOD_EXPLODE')


def _context_menu(self, context):
    if any(is_instancer(o) for o in context.selected_objects):
        self.layout.operator(NPROTO_OT_separate_instances.bl_idname, icon='MOD_EXPLODE')


classes = (NPROTO_OT_separate_instances,)


def register():
    bpy.types.VIEW3D_MT_object_context_menu.append(_context_menu)


def unregister():
    bpy.types.VIEW3D_MT_object_context_menu.remove(_context_menu)
