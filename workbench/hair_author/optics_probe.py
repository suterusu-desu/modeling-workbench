"""Compare constant Chiang versus per-curve attributes in an otherwise identical shot."""

from pathlib import Path

import numpy as np

from .. import strand_studio as studio
from .photography import calibrated_fibers, read, set_camera


def photograph(folder, out):
    import bpy

    folder, out = Path(folder), Path(out)
    scene = bpy.context.scene
    studio.local_cycles_device(scene)
    cams = read(folder / "cameras.json")
    config = read(folder / "appearance-calibration.json")
    with np.load(folder / "bound.npz") as packet:
        objects = calibrated_fibers(packet, config)
    set_camera(scene, "front", cams)
    scene.cycles.seed = 2087
    scene.cycles.samples = 48
    scene.render.film_transparent = False
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = scene.render.resolution_y = 960
    scene.cycles_curves.shape = "THICK_LINEAR"
    mats = objects["HairMain"].data.materials

    def draw(name):
        scene.render.filepath = str(out / (name + ".png"))
        bpy.ops.render.render(write_still=True)

    draw("attribute")
    for mat in mats:
        tree = mat.node_tree
        hair = next(n for n in tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
        for key in ("Color", "Roughness"):
            for link in list(hair.inputs[key].links):
                tree.links.remove(link)
    draw("constant")
    scene.cycles.use_denoising = False
    draw("constant-raw")

    # On the same front camera, compare a native crop at a low noise floor.
    # This isolates filter/noise differences from any change in the bound curves.
    scene.render.use_border = scene.render.use_crop_to_border = True
    scene.render.border_min_x, scene.render.border_max_x = 0.23, 0.62
    scene.render.border_min_y, scene.render.border_max_y = 0.65, 0.94
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.samples = 384
    draw("constant-raw-converged")
    scene.cycles.use_denoising = True
    draw("constant-denoised-converged")


def layers(folder, out):
    """Hold light, seed and camera fixed while removing individual physical layers."""
    import bpy

    folder, out = Path(folder), Path(out)
    scene = bpy.context.scene
    studio.local_cycles_device(scene)
    set_camera(scene, "front", read(folder / "cameras.json"))
    scene.render.resolution_x = scene.render.resolution_y = 960
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.cycles.samples = 64
    scene.cycles.seed = 2087
    scene.cycles_curves.shape = "THICK_LINEAR"
    with np.load(folder / "bound.npz") as packet:
        source = dict(packet)
    for layer, selection in (("main", 1), ("underfill", 0), ("baby", None)):
        # Native build requires a nonempty stream. Hide metadata-only duplicates from rendering.
        data = dict(source)
        if selection is not None:
            ids = source["HairMain_layer"] == selection
            for key in source:
                if key == "HairMain" or key.startswith("HairMain_"):
                    data[key] = source[key][ids]
        objects = calibrated_fibers(data, read(folder / "appearance-calibration.json"))
        for name, ob in objects.items():
            ob.hide_render = (
                (name != "HairMain")
                if selection is not None
                else (name in ("HairMain", "Guides"))
            )
        scene.render.filepath = str(out / (layer + ".png"))
        bpy.ops.render.render(write_still=True)
        for ob in objects.values():
            bpy.data.objects.remove(ob, do_unlink=True)


def narrower_key(scene):
    """Use the calibrated swatch's softbox aspect ratio with the signed stage direction."""
    light = scene.objects["Key softbox"].data
    width = light.size
    light.shape = "RECTANGLE"
    light.size = width
    light.size_y = width * (2.5 / 27)
    light.energy *= 0.82
