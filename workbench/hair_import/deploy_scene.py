"""Keep native artist objects and expose card clipping and curve clearance as modifiers."""

import numpy as np

from ..strand_blender_nodes import attribute
from .asset_scene import (
    load_case,
    members,
    representation,
    scene_settings,
    set_cards,
    strand_optics,
)
from .conform import point_slider


def switch_group(obj, name):
    import bpy

    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    tree.interface.new_socket(
        name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    prop = tree.interface.new_socket(
        name="Enabled", in_out="INPUT", socket_type="NodeSocketBool"
    )
    prop.default_value = True
    tree.interface.new_socket(
        name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )
    i = tree.nodes.new("NodeGroupInput")
    o = tree.nodes.new("NodeGroupOutput")
    sw = tree.nodes.new("GeometryNodeSwitch")
    sw.input_type = "GEOMETRY"
    tree.links.new(i.outputs["Enabled"], sw.inputs["Switch"])
    tree.links.new(i.outputs["Geometry"], sw.inputs["False"])
    tree.links.new(sw.outputs[0], o.inputs[0])
    return tree, i.outputs["Geometry"], sw.inputs["True"]


def named(tree, key, typ):
    n = tree.nodes.new("GeometryNodeInputNamedAttribute")
    n.data_type = typ
    n.inputs["Name"].default_value = key
    return n.outputs["Attribute"]


def clip_cards(obj, record):
    import bpy

    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    mesh.calc_loop_triangles()
    tris = np.empty((len(mesh.loop_triangles), 3), "i4")
    loops = np.empty_like(tris)
    mesh.loop_triangles.foreach_get("vertices", tris.ravel())
    mesh.loop_triangles.foreach_get("loops", loops.ravel())
    vertices = np.empty((len(mesh.vertices), 3), "f4")
    mesh.vertices.foreach_get("co", vertices.ravel())
    face, weight = record["faces"], record["weights"]
    xyz = (weight @ vertices[tris[face]]).reshape(-1, 3)
    template = bpy.data.meshes.new(obj.name + " · exposed surface")
    template.vertices.add(len(xyz))
    template.vertices.foreach_set("co", xyz.ravel())
    template.loops.add(len(xyz))
    template.loops.foreach_set("vertex_index", np.arange(len(xyz), dtype="i4"))
    template.polygons.add(len(face))
    template.polygons.foreach_set("loop_start", np.arange(0, len(xyz), 3, dtype="i4"))
    template.polygons.foreach_set("use_smooth", np.ones(len(face), bool))
    template.update(calc_edges=True)
    for mat in mesh.materials:
        if mat is None:
            raise ValueError(f"Unassigned card material on {obj.name}")
        template.materials.append(mat.original)
    slots = np.empty(len(mesh.loop_triangles), "i4")
    mesh.loop_triangles.foreach_get("material_index", slots)
    template.polygons.foreach_set("material_index", np.ascontiguousarray(slots[face]))
    for layer in mesh.uv_layers:
        src = np.empty((len(mesh.loops), 2), "f4")
        layer.uv.foreach_get("vector", src.ravel())
        uv = template.uv_layers.new(name=layer.name)
        uv.uv.foreach_set("vector", (weight @ src[loops[face]]).ravel())
    cn = np.empty((len(mesh.corner_normals), 3), "f4")
    mesh.corner_normals.foreach_get("vector", cn.ravel())
    normals = (weight @ cn[loops[face]]).reshape(-1, 3)
    template.normals_split_custom_set_from_vertices(
        (
            normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        ).tolist()
    )
    for axis in range(3):
        attribute(
            template,
            "source_index_" + str(axis),
            "POINT",
            "INT",
            np.repeat(tris[face, axis], 3),
        )
        attribute(
            template,
            "source_weight_" + str(axis),
            "POINT",
            "FLOAT",
            weight[:, :, axis].ravel(),
        )
    helper = bpy.data.objects.new(obj.name + " · clearance topology", template)
    bpy.context.scene.collection.objects.link(helper)
    helper.hide_render = True
    helper.hide_viewport = True
    tree, original, result = switch_group(obj, "Five-pose card clearance")
    nodes = tree.nodes
    link = tree.links.new
    source = nodes.new("GeometryNodeObjectInfo")
    source.inputs["Object"].default_value = helper
    pos = nodes.new("GeometryNodeInputPosition").outputs["Position"]
    accumulated = None
    for axis in range(3):
        sampler = nodes.new("GeometryNodeSampleIndex")
        sampler.data_type = "FLOAT_VECTOR"
        sampler.domain = "POINT"
        link(original, sampler.inputs["Geometry"])
        link(pos, sampler.inputs["Value"])
        link(named(tree, "source_index_" + str(axis), "INT"), sampler.inputs["Index"])
        mul = nodes.new("ShaderNodeVectorMath")
        mul.operation = "SCALE"
        link(sampler.outputs["Value"], mul.inputs[0])
        link(named(tree, "source_weight_" + str(axis), "FLOAT"), mul.inputs["Scale"])
        if accumulated is None:
            accumulated = mul.outputs[0]
        else:
            add = nodes.new("ShaderNodeVectorMath")
            add.operation = "ADD"
            link(accumulated, add.inputs[0])
            link(mul.outputs[0], add.inputs[1])
            accumulated = add.outputs[0]
    place = nodes.new("GeometryNodeSetPosition")
    link(source.outputs["Geometry"], place.inputs["Geometry"])
    link(accumulated, place.inputs["Position"])
    link(place.outputs[0], result)
    obj.modifiers.new(tree.name, "NODES").node_group = tree


def qualify_curves(obj, offset, keep):
    if np.any(offset):
        point_slider(obj, "Five-pose shaft clearance", offset)
    mask_curves(obj, keep, "corridor_excluded", "Hide intersecting follicles")


def mask_curves(obj, keep, attribute_name, label):
    if keep.all():
        return
    if obj.type != "CURVES":
        raise ValueError(
            "Convert legacy artist curves to native Hair Curves for editable clearance"
        )
    attr = obj.data.attributes.new(attribute_name, "BOOLEAN", "CURVE")
    attr.data.foreach_set("value", np.ascontiguousarray(~keep))
    tree, original, result = switch_group(obj, label)
    remove = tree.nodes.new("GeometryNodeDeleteGeometry")
    remove.domain = "CURVE"
    tree.links.new(original, remove.inputs["Geometry"])
    tree.links.new(named(tree, attr.name, "BOOLEAN"), remove.inputs["Selection"])
    tree.links.new(remove.outputs["Geometry"], result)
    obj.modifiers.new(tree.name, "NODES").node_group = tree


def apply(path):
    import bpy

    root, cfg = load_case(path)
    # Make every required modifier evaluate before saving the paired representations.
    for obj in members(cfg):
        obj.hide_viewport = False
    # Clip templates inherit the donor's isolated material slots. Calibrate
    # before constructing them so the visible evaluated surface uses the edit.
    set_cards(members(cfg, "cards"), cfg.get("card_optics", {}))
    bpy.context.view_layer.update()
    for layer in cfg["layers"]:
        if layer["role"] != "cards":
            strand_optics(
                [bpy.data.objects[n] for n in layer["objects"]], layer.get("optics", {})
            )
        for name in layer["objects"]:
            obj = bpy.data.objects[name]
            if layer["role"] == "cards":
                with np.load(root / "corridors" / (name + "-clip.npz")) as z:
                    clip_cards(obj, z)
            else:
                qualify_curves(
                    obj,
                    np.load(root / "corridors" / (name + ".npy")),
                    np.load(root / "corridors" / (name + "-keep.npy")),
                )
                if layer.get("photo_masks"):
                    mask_curves(
                        obj,
                        np.load(root / "corridors" / (name + "-photo.npy")),
                        "photo_excluded",
                        "Photographic facial trim",
                    )
    representation(cfg, "cards" if members(cfg, "cards") else "strands")
    scene_settings(cfg, cfg["samples"])
    bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(
        filepath=str(root / "artist-editable.blend"), compress=True
    )
