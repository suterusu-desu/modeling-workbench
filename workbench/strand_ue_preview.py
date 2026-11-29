"""Render native groom finalists on the common signed studio for donor selection."""

from pathlib import Path


def render(studio, directory, cpu=False, views=("front", "left-profile", "top-part")):
    import bpy
    import numpy as np

    from .strand_studio import add_groom, camera, local_cycles_device

    directory = Path(directory)
    for style in sorted(directory.iterdir()):
        if not (style / "groups.npz").is_file():
            continue
        bpy.ops.wm.open_mainfile(filepath=str(studio))
        scene = bpy.context.scene
        with np.load(style / "groups.npz") as archive:
            add_groom(archive)
        if cpu:
            scene.cycles.device = "CPU"
        else:
            local_cycles_device(scene)
        scene.render.resolution_x = scene.render.resolution_y = 480
        scene.render.resolution_percentage = 100
        scene.cycles.samples = 8
        scene.cycles.seed = 2087
        scene.cycles.use_animated_seed = False
        scene.cycles_curves.shape = "THICK_LINEAR"
        for view in views:
            camera(scene, view)
            scene.render.filepath = str(style / (view + ".png"))
            bpy.ops.render.render(write_still=True)
