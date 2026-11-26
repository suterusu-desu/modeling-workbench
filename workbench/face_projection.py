"""Reproject a calibrated scan's true albedo across disconnected source UV charts."""

from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from mathutils import Vector

from .face_fit import activate, points


def projected_albedo(source, target, dest):
    scene = bpy.context.scene
    xyz = points(target)
    center = (xyz.min(0) + xyz.max(0)) / 2
    width = float(np.max(np.ptp(xyz, axis=0)) * 1.25)
    originals = list(source.data.materials)
    visible = [
        o
        for o in scene.objects
        if o.type == "MESH" and o != source and not o.hide_render
    ]
    for o in visible:
        o.hide_render = True
    for slot, original in enumerate(originals):
        mat = original.copy()
        source.data.materials[slot] = mat
        tree = mat.node_tree
        bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
        em = tree.nodes.new("ShaderNodeEmission")
        color = bs.inputs["Base Color"]
        if color.is_linked:
            tree.links.new(color.links[0].from_socket, em.inputs[0])
        else:
            em.inputs[0].default_value = color.default_value
        tree.links.new(
            em.outputs[0],
            next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL").inputs[
                "Surface"
            ],
        )
    cam = bpy.data.cameras.new("Skin projection")
    camera = bpy.data.objects.new("Skin projection", cam)
    scene.collection.objects.link(camera)
    scene.camera = camera
    cam.type = "ORTHO"
    cam.ortho_scale = width
    cam.clip_start = width * 0.005
    cam.clip_end = width * 10
    scene.render.resolution_x = scene.render.resolution_y = max(im.size[0] for im in dest)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.cycles.use_denoising = False
    axes = [(0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, 0, 1)]
    maps = []
    with TemporaryDirectory() as tmp:
        for i, axis in enumerate(axes):
            outward = Vector(axis)
            camera.location = Vector(center) + outward * width * 2
            camera.rotation_euler = (-outward).to_track_quat("-Z", "Y").to_euler()
            rot = camera.rotation_euler.to_matrix()
            right, up = (np.array(rot @ Vector(a)) for a in [(1, 0, 0), (0, 1, 0)])
            path = Path(tmp) / f"albedo-{i}.png"
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            im = bpy.data.images.load(str(path))
            im.pack()
            maps.append((im, right, up))
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    for o in visible:
        o.hide_render = False
    for slot, original in enumerate(originals):
        source.data.materials[slot] = original
    bpy.data.objects.remove(camera, do_unlink=True)
    # Five orthographic samples blend at oblique angles. Alpha rejects missed rays.
    # Source texels are sampled on their own triangles by the renderer.
    mesh = target.data
    dst = mesh.uv_layers.active.name
    indices = np.array([l.vertex_index for l in mesh.loops])
    uvs = []
    for i, (_, right, up) in enumerate(maps):
        uv = mesh.uv_layers.new(name=f"Scan view {i}")
        co = (
            np.column_stack(((xyz - center) @ right, (xyz - center) @ up)) / width + 0.5
        )
        uv.uv.foreach_set("vector", co[indices].astype("f4").ravel())
        uvs.append(uv)
    activate(target)
    for slot, mat in enumerate(target.data.materials):
        tree = mat.node_tree
        # Lids, alar creases and lip folds have side-facing normals even at the
        # centre of a frontal view. Blend by anatomical sector around the head.
        geom = tree.nodes.new("ShaderNodeNewGeometry")
        relative = tree.nodes.new("ShaderNodeVectorMath")
        relative.operation = "SUBTRACT"
        tree.links.new(geom.outputs["Position"], relative.inputs[0])
        dims = np.ptp(xyz, axis=0)
        relative.inputs[1].default_value = center + [0, 0.11 * dims[1], 0.27 * dims[2]]
        sector = tree.nodes.new("ShaderNodeVectorMath")
        sector.operation = "MULTIPLY"
        tree.links.new(relative.outputs[0], sector.inputs[0])
        sector.inputs[1].default_value = (1 / dims[0], 2.8 / dims[1], 0.85 / dims[2])
        normal = sector.outputs[0]

        def math_node(op, a, b):
            node = tree.nodes.new("ShaderNodeMath")
            node.operation = op
            for item, socket in zip((a, b), node.inputs):
                if isinstance(item, (float, int)):
                    socket.default_value = item
                else:
                    tree.links.new(item, socket)
            return node.outputs[0]

        total = None
        mixed = None
        for (im, _, _), axis, uv in zip(maps, axes, uvs, strict=True):
            coords = tree.nodes.new("ShaderNodeUVMap")
            coords.uv_map = uv.name
            tex = tree.nodes.new("ShaderNodeTexImage")
            tex.image = im
            tree.links.new(coords.outputs[0], tex.inputs[0])
            dot = tree.nodes.new("ShaderNodeVectorMath")
            dot.operation = "DOT_PRODUCT"
            tree.links.new(normal, dot.inputs[0])
            dot.inputs[1].default_value = axis
            w = math_node(
                "MULTIPLY",
                math_node("POWER", math_node("MAXIMUM", dot.outputs["Value"], 0), 4),
                tex.outputs["Alpha"],
            )
            total = w if total is None else math_node("ADD", total, w)
            if mixed is None:
                mixed = tex.outputs["Color"]
            else:
                mix = tree.nodes.new("ShaderNodeMixRGB")
                tree.links.new(math_node("DIVIDE", w, total), mix.inputs[0])
                tree.links.new(mixed, mix.inputs[1])
                tree.links.new(tex.outputs[0], mix.inputs[2])
                mixed = mix.outputs[0]
        em = tree.nodes.new("ShaderNodeEmission")
        tree.links.new(mixed, em.inputs[0])
        output = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
        tree.links.new(em.outputs[0], output.inputs["Surface"])
        n = tree.nodes.new("ShaderNodeTexImage")
        n.image = dest[slot]
        tree.nodes.active = n
    bpy.ops.object.bake(type="EMIT", uv_layer=dst, use_selected_to_active=False)
    for im, mat in zip(dest, target.data.materials, strict=True):
        im.pack()
        tree = mat.node_tree
        bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
        output = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
        tree.links.new(bs.outputs[0], output.inputs["Surface"])
        for n in list(tree.nodes):
            if n not in (bs, output):
                tree.nodes.remove(n)
    for uv in reversed(uvs):
        mesh.uv_layers.remove(uv)
    mesh.uv_layers.active = mesh.uv_layers[dst]
