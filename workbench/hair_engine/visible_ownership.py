"""Measure first-visible ownership of sparse authored strands on the native beauty camera."""

from pathlib import Path
import json
import numpy as np
from ..strand_lss import json_file


def capture(scene_root, geometry_root, authored_patch, output, views):
    import bpy
    from ..hair_author.finalist_studio import camera
    from .studio import solid_occluders

    geometry_root, scene_root, output = map(Path, (geometry_root, scene_root, output))
    output.mkdir(exist_ok=True, parents=True)
    cam_path = json.loads((scene_root / "case.json").read_text())["camera_file"]
    cameras = json.loads(Path(cam_path).read_text())
    scene = bpy.context.scene
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.max_bounces = 0
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.filter_width = 0.75
    scene.cycles.seed = 707
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 12
    scene.render.film_transparent = True
    solid_occluders(scene)
    groups = ("Undercoat", "DampRibbons", "Heroes")
    mat = bpy.data.materials.new("First visible groom group")
    mat.use_nodes = True
    tree = mat.node_tree
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "physical_ownership"
    emit = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(attr.outputs["Color"], emit.inputs[0])
    tree.links.new(emit.outputs[0], tree.nodes.get("Material Output").inputs[0])
    with (
        np.load(geometry_root / "coordinates.npz") as geometry,
        np.load(authored_patch) as patch,
    ):
        for obj in scene.objects:
            if obj.name not in groups:
                if obj.type in ("CURVES", "MESH", "CURVE"):
                    obj.is_holdout = True
                continue
            name = obj.name
            data = obj.data
            points = geometry[name]
            data.position_data.foreach_set("vector", points.ravel())
            channel = np.full(len(points), 2 if name == "Undercoat" else 1)
            if name + "_rows" in patch:
                channel[patch[name + "_rows"]] = 0
            rgba = np.zeros((len(points), 4), "f4")
            rgba[:, 3] = 1
            rgba[np.arange(len(points)), channel] = 1
            info = data.attributes.new("physical_ownership", "FLOAT_COLOR", "CURVE")
            info.data.foreach_set("color", rgba.ravel())
            data.materials.clear()
            data.materials.append(mat)
            data.update_tag()
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "32"
    measures = {}
    for view in views:
        camera(scene, cameras[view])
        scene.render.resolution_percentage = 100
        path = output / (view + ".exr")
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(str(path), check_existing=False)
        a = np.empty(im.size[0] * im.size[1] * 4, "f4")
        im.pixels.foreach_get(a)
        pixels = a.reshape(im.size[1], im.size[0], 4)[::-1].copy()
        bpy.data.images.remove(im)
        np.save(output / (view + ".npy"), pixels)
        measures[view] = [float(pixels[:, :, i].sum()) for i in range(3)]
    json_file(
        output / "pixels.json",
        {
            "red": "authored packet",
            "green": "other outer fibres",
            "blue": "undercoat",
            "pixels": measures,
        },
    )
