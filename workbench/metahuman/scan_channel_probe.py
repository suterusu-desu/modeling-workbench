"""Matched single-channel witness frames for scan material registration defects."""

from pathlib import Path
import numpy as np


def render(root, *, textures=False):
    import bpy
    from .conform import view
    from .scan_portraits import build, lights, camera_frame

    root = Path(root)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    apply = build(root)
    apply("neutral")
    center, width = camera_frame(root)
    scene = lights(center, width, "overcast", 512, 12)
    face = next(o for o in scene.objects if o.get("riglogic_role") == "head")
    mat = face.data.materials[0]
    tree = mat.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    with np.load(root / "scan-landmarks.npz") as f:
        ear = f["crv_ear_inner_helix_l"].mean(0)
    out = root / "channel-probe"
    out.mkdir(exist_ok=True)
    normal_src = shader.inputs["Normal"].links[0].from_socket
    color_src = shader.inputs["Base Color"].links[0].from_socket
    input_image = next(
        n
        for n in tree.nodes
        if n.type == "TEX_IMAGE"
        and n.image
        and Path(n.image.filepath).name == "skin-albedo.png"
    )
    cases = (
        ("albedo", "albedo-observed", "photographic")
        if textures
        else ("production", "color-only", "shape-only", "normal-only")
    )
    for name in cases:

        def source(socket, link):
            for l in list(socket.links):
                tree.links.remove(l)
            if link is not None:
                tree.links.new(link, socket)

        if textures:
            path = (
                root / "photography/albedo.png"
                if name == "photographic"
                else root / "lookdev" / (name + ".png")
            )
            input_image.image = bpy.data.images.load(str(path), check_existing=True)
        source(
            shader.inputs["Normal"],
            normal_src if name in ("production", "normal-only") else None,
        )
        source(
            shader.inputs["Base Color"],
            color_src if textures or name in ("production", "color-only") else None,
        )
        shader.inputs["Base Color"].default_value = (0.38, 0.32, 0.30, 1)
        for area, camera, span, angle in (
            ("ear", ear, 0.096, 90),
            ("nape", [ear[0], ear[1], 0.0], 0.16, 90),
            ("front", center, width, 0),
        ):
            scene.camera.data.ortho_scale = span
            view(scene, camera, span, angle)
            scene.render.filepath = str(out / (area + "-" + name + ".png"))
            bpy.ops.render.render(write_still=True)
