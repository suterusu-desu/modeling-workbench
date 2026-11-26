"""Original asymmetric, UV-mapped skinned surface of revolution with a nose and torso."""

import math
import sys

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
segments = 64
rings = [
    (0, 0.135, 0.08),
    (0.65, 0.15, 0.10),
    (1.1, 0.17, 0.11),
    (1.43, 0.19, 0.095),
    (1.48, 0.09, 0.07),
    (1.50, 0.060, 0.058),
    (1.54, 0.045, 0.049),
]
for i in range(8, 40):
    angle = math.pi * i / 40
    rings.append(
        (
            1.65 - 0.116 * math.cos(angle),
            0.082 * math.sin(angle),
            0.096 * math.sin(angle),
        )
    )
verts = []
for z, w, d in rings:
    for j in range(segments):
        a = math.tau * (j / segments - 0.5)
        x = w * math.sin(a)
        nose = (
            0.026
            * math.exp(-(((z - 1.64) / 0.025) ** 2) - (x / 0.021) ** 2)
            * max(0, math.cos(a)) ** 8
        )
        verts.append((x, -d * math.cos(a) - nose, z))
faces = []
for i in range(len(rings) - 1):
    for j in range(segments):
        a = i * segments + j
        b = i * segments + (j + 1) % segments
        faces.append((a, b, b + segments, a + segments))
faces.append(tuple(range((len(rings) - 1) * segments, len(verts))))
me = bpy.data.meshes.new("Fixture")
me.from_pydata(verts, [], faces)
ob = bpy.data.objects.new("Body", me)
bpy.context.collection.objects.link(ob)
uv = me.uv_layers.new()
for poly in me.polygons:
    poly.use_smooth = True
    seam = poly.index % segments == segments - 1
    for index in poly.loop_indices:
        n = me.loops[index].vertex_index
        u = n % segments / segments
        uv.data[index].uv = (
            1.0 if seam and u == 0 else u,
            (n // segments) / (len(rings) - 1),
        )
mat = bpy.data.materials.new("Skin")
mat.use_nodes = True
bs = mat.node_tree.nodes.get("Principled BSDF")
bs.inputs["Base Color"].default_value = (0.43, 0.24, 0.17, 1)
bs.inputs["Roughness"].default_value = 0.58
# Embedded, nonuniform source maps catch UV transfer errors that a flat swatch hides.
for role, socket in [
    ("Color", "Base Color"),
    ("Rough", "Roughness"),
    ("Detail", "Normal"),
]:
    image = bpy.data.images.new(role, width=32, height=32, alpha=False)
    if role != "Color":
        image.colorspace_settings.name = "Non-Color"
    pixels = []
    for y in range(32):
        for x in range(32):
            wave = math.sin(math.tau * x / 32 + y * 0.2)
            if role == "Color":
                color = (0.42 + 0.10 * wave, 0.24 + 0.055 * wave, 0.17 + 0.045 * wave)
            elif role == "Rough":
                color = (0.52 + 0.19 * wave,) * 3
            else:
                nx, ny = 0.21 * wave, 0.17 * math.cos(y * 0.5 + math.tau * x / 32)
                color = (
                    (1 + nx) / 2,
                    (1 + ny) / 2,
                    (1 + math.sqrt(1 - nx * nx - ny * ny)) / 2,
                )
            pixels.extend((*color, 1))
    image.pixels[:] = pixels
    image.pack()
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    output = tex.outputs["Color"]
    if socket == "Normal":
        node = mat.node_tree.nodes.new("ShaderNodeNormalMap")
        mat.node_tree.links.new(output, node.inputs["Color"])
        output = node.outputs["Normal"]
    mat.node_tree.links.new(output, bs.inputs[socket])
me.materials.append(mat)
arm = bpy.data.armatures.new("Rig")
rig = bpy.data.objects.new("Rig", arm)
bpy.context.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for name, z in [("Root", 1.0), ("Head", 1.54)]:
    b = arm.edit_bones.new(name)
    b.head = (0, 0, z)
    b.tail = (0, 0, z + 0.09)
    if name == "Head":
        b.parent = arm.edit_bones["Root"]
bpy.ops.object.mode_set(mode="OBJECT")
for name, indices in [
    ("Head", [i for i, v in enumerate(verts) if v[2] > 1.52]),
    ("Root", [i for i, v in enumerate(verts) if v[2] <= 1.52]),
]:
    ob.vertex_groups.new(name=name).add(indices, 1, "REPLACE")
mod = ob.modifiers.new("Skin", "ARMATURE")
mod.object = rig
ob.parent = rig
bpy.ops.export_scene.gltf(filepath=sys.argv[-1], export_format="GLB")
