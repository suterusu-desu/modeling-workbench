"""Photograph three physical hair representations on one native face in the same studio."""

import json
from pathlib import Path

import numpy as np


def solid(label, color, roughness):
    from ..metahuman.lookdev import make_material

    mat, shader = make_material(label)
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Specular IOR Level"].default_value = 0.32
    return mat, shader


def mesh_object(name, xyz, faces):
    import bpy

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(xyz.tolist(), [], faces.tolist())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    return obj


def ribbons(root):
    import bpy

    from ..metahuman.scan_portraits import point_attribute

    m, shader = solid("Inset hair volume", (0.012, 0.009, 0.008), 0.50)
    attr = m.node_tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Scalp feather"
    m.node_tree.links.new(attr.outputs["Fac"], shader.inputs["Alpha"])
    for file, name in (
        ("scalp-cap.npz", "Inset hair carrier"),
        ("root-underlay.npz", "Photo-supported root underlay"),
    ):
        with np.load(root / "cards" / file) as cap:
            scalp = mesh_object(name, cap["xyz"], cap["tri"])
            point_attribute(scalp, "Scalp feather", cap["weight"])
            scalp.data.materials.append(m)
    with np.load(root / "cards/ribbons.npz") as f:
        obj = mesh_object("Layered ribbons", f["xyz"], f["quads"])
        uv = obj.data.uv_layers.new(name="Strand")
        uv.data.foreach_set("uv", f["uv"][f["quads"]].astype("f4").ravel())
    m, shader = solid("Anisotropic hair cards", (0.018, 0.011, 0.009), 0.42)
    shader.inputs["Specular IOR Level"].default_value = 0.18
    tree = m.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(root / "cards/strand-atlas.png"))
    tex.image.alpha_mode = "STRAIGHT"
    tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    tree.links.new(tex.outputs["Alpha"], shader.inputs["Alpha"])
    shader.inputs["Anisotropic"].default_value = 0.82
    shader.inputs["Anisotropic Rotation"].default_value = 0.25
    tangent = tree.nodes.new("ShaderNodeTangent")
    tangent.direction_type = "UV_MAP"
    tangent.uv_map = "Strand"
    tree.links.new(tangent.outputs[0], shader.inputs["Tangent"])
    obj.data.materials.append(m)


def artist(root):
    import bpy

    from ..strand_studio import hair_material

    mat = hair_material()
    with np.load(root / "artist/seated.npz") as f:
        for group in ("HairMain", "BabyHairFront", "BabyHairBack"):
            lines = f[group]
            curve = bpy.data.hair_curves.new(group)
            curve.add_curves([lines.shape[1]] * len(lines))
            curve.set_types(type="POLY")
            curve.position_data.foreach_set("vector", lines.ravel())
            curve.attributes.new("radius", "FLOAT", "POINT").data.foreach_set(
                "value", f[group + "_radius"].ravel()
            )
            obj = bpy.data.objects.new(group, curve)
            curve.materials.append(mat)
            bpy.context.scene.collection.objects.link(obj)


def render(root, arm, views=("front", "left", "right", "front-left", "back")):
    import bpy
    from mathutils import Vector

    from ..metahuman.scan_portraits import build, camera_frame, lights

    root = Path(root)
    cfg = json.loads((root / "case.json").read_text())
    floor = Path(cfg["floor"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    apply = build(floor)
    apply("neutral")
    center, width = camera_frame(floor)
    scene = lights(center, width, "raking", 1254, 32)
    scene.view_settings.exposure = -0.55
    # One stationary overhead softbox plus the same native fill and rim in all arms.
    key = next(
        obj
        for obj in scene.objects
        if obj.type == "LIGHT" and obj.name == "Portrait softbox"
    )
    v = Vector((0.7, -0.8, 2.4)) * width
    key.location = Vector(center) + v
    key.rotation_euler = (-v).to_track_quat("-Z", "Y").to_euler()
    key.data.shape = "RECTANGLE"
    key.data.size = width * 1.36
    key.data.size_y = width * 0.62
    scene.cycles.transparent_max_bounces = 48
    scene.cycles_curves.shape = "THICK_LINEAR"
    before = {o.name for o in scene.objects}
    if arm in ("cage", "clay"):
        bpy.ops.import_scene.gltf(filepath=str(root / "cage/carved/hair-volume-v2.glb"))
        obj = next(o for o in bpy.context.selected_objects if o.type == "MESH")
        obj.data.polygons.foreach_set(
            "use_smooth", np.ones(len(obj.data.polygons), bool)
        )
        mat, _shader = solid(
            "Native cage relief",
            (0.43, 0.40, 0.37) if arm == "clay" else (0.017, 0.012, 0.010),
            0.52 if arm == "clay" else 0.29,
        )
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    elif arm == "cards":
        ribbons(root)
    elif arm == "artist":
        artist(root)
    else:
        raise ValueError("Unknown scalp trial")
    cameras = json.loads((root / "cage/carved/cameras.json").read_text())
    hair_objects = {o.name for o in scene.objects} - before
    dest = root / arm / "studio"
    dest.mkdir(parents=True, exist_ok=True)
    for view in views:
        cam = cameras[view]
        matrix = np.array(cam["projection"])
        target = Vector(
            np.linalg.pinv(matrix[:, :3]) @ (np.array(cam["size"]) * 0.5 - matrix[:, 3])
        )
        toward = Vector(cam["toward_camera"])
        scene.camera.location = target + toward * 0.95
        scene.camera.rotation_euler = (-toward).to_track_quat("-Z", "Y").to_euler()
        scene.camera.data.ortho_scale = cam["size"][0] / cam["pixel_scale_per_m"]
        scene.render.resolution_x, scene.render.resolution_y = cam["size"]
        scene.render.filepath = str(dest / (view + ".png"))
        bpy.ops.render.render(write_still=True)
        if arm != "clay":
            from .photography import hair_matte

            hair_matte(scene, dest / (view + "-matte.png"), hair_objects=hair_objects)
