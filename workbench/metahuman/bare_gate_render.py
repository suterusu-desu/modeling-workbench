"""Render the reopened neutral bare head with the scan audit's immutable cameras."""

import json
from pathlib import Path

import numpy as np


def daylight_skin(head, tree, shader, scene, root, *, appearance=None):
    """Keep registered facial relief and use the DCC micropores across the crown and nape."""
    import bpy

    from .groom import smooth
    from .scan_portraits import point_attribute

    with np.load(root / "poses/neutral.npz") as p:
        eyes = np.array([p[name].mean(0) for name in ("eyeLeft", "eyeRight")])
        eye = eyes.mean(0)
        span = np.linalg.norm(eyes[0] - eyes[1])
        x, _, z = p["head"].T
    neck = json.loads((root / "lookdev/scan-pbr.json").read_text())["neck_z_m"]
    facial = (
        smooth((x - eye[0] + 0.75 * span) / (0.6 * span))
        * smooth((eye[2] + 0.95 * span - z) / (0.45 * span))
        * smooth((z - neck - 0.55 * span) / (0.65 * span))
    )
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Registered facial relief"
    point_attribute(head, attr.attribute_name, facial)
    pore = tree.nodes.new("ShaderNodeTexImage")
    pore.image = bpy.data.images.load(
        str((appearance or root / "lookdev") / "native-pores.png"), check_existing=True
    )
    pore.image.colorspace_settings.name = "Non-Color"
    micro = tree.nodes.new("ShaderNodeNormalMap")
    tree.links.new(pore.outputs["Color"], micro.inputs["Color"])
    mix = tree.nodes.new("ShaderNodeMixRGB")
    tree.links.new(attr.outputs["Fac"], mix.inputs[0])
    tree.links.new(micro.outputs["Normal"], mix.inputs[1])
    tree.links.new(shader.inputs["Normal"].links[0].from_socket, mix.inputs[2])
    tree.links.new(mix.outputs[0], shader.inputs["Normal"])
    # Broad fill reduces the measured cheek-to-forehead illumination gradient.
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.85
    for obj in scene.objects:
        if obj.type == "LIGHT":
            obj.data.energy *= 0.48
    rough = tree.nodes.new("ShaderNodeMath")
    rough.operation = "MAXIMUM"
    rough.inputs[1].default_value = 0.54
    tree.links.new(shader.inputs["Roughness"].links[0].from_socket, rough.inputs[0])
    tree.links.new(rough.outputs[0], shader.inputs["Roughness"])


def render(root, *, probe=False, inspect_material=False, overscan=0):
    import bpy

    from ..hair_author.finalist_studio import camera, daylight, shade_head
    from ..strand_studio import local_cycles_device
    from .scan_portraits import build

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    source = Path(cfg["locked_audit"])
    cams = json.loads((source / "studio-cameras.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build(root, apply_gain=not probe, native_fibers=False)("neutral")
    head = next(
        o for o in bpy.context.scene.objects if o.get("riglogic_role") == "head"
    )
    tree, shader = shade_head(head, root)
    scene = daylight(np.array([0.0, 0.0, 0.11]), 0.32)
    if (root / "lookdev/locked-detail.json").is_file() and not inspect_material:
        daylight_skin(head, tree, shader, scene, root)
    local_cycles_device(scene)
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    scene.cycles.seed = 707
    scene.cycles.samples = 24 if probe else 128
    scene.cycles.use_denoising = True
    if inspect_material:
        directory = root / "material-control"
        directory.mkdir(exist_ok=True)
        scene.cycles.samples = 16
        source = shader.inputs["Base Color"].links[0].from_socket
        for layer in ("flat-normal", "pigment"):
            if layer == "flat-normal":
                tree.links.remove(shader.inputs["Normal"].links[0])
            else:
                emit = tree.nodes.new("ShaderNodeEmission")
                tree.links.new(source, emit.inputs["Color"])
                tree.links.new(
                    emit.outputs[0], tree.nodes.get("Material Output").inputs["Surface"]
                )
            for view in ("front", "back"):
                camera(scene, cams[view])
                scene.render.filepath = str(directory / f"{layer}-{view}.png")
                bpy.ops.render.render(write_still=True)
        return
    directory = root / (
        "skin-probe" if probe else "overscan" if overscan else "renders"
    )
    directory.mkdir(exist_ok=True)
    for view in ("front",) if probe else cams.keys():
        cam = cams[view]
        if overscan:
            projection = np.array(cam["projection"])
            projection[:, 3] += overscan
            cam = {
                **cam,
                "projection": projection.tolist(),
                "size": [n + 2 * overscan for n in cam["size"]],
            }
        camera(scene, cam)
        scene.render.filepath = str(directory / (view + ".png"))
        bpy.ops.render.render(write_still=True)


def pigmentation(root, *, probe):
    """Report and calibrate diffuse skin using cheek, forehead and nose samples."""
    from ..likeness_audit.features import Landmarks, rgb
    from ..tripo_workflow import packs

    root = Path(root)
    cfg = packs.read(root / "pass.json")
    photos = Path(packs.read(Path(cfg["locked_audit"]) / "submission.json")["photos"])
    images = [
        rgb(photos / "front.png"),
        rgb(root / ("skin-probe" if probe else "renders") / "front.png"),
    ]
    net = Landmarks()
    try:
        anchors = [net(im) for im in images]
    finally:
        net.close()
    if any(x is None for x in anchors):
        raise ValueError("Skin calibration requires independent visible face landmarks")
    medians = []
    regions = {"left_cheek": 50, "right_cheek": 280, "forehead": 10, "nose_bridge": 6}
    for image, points in zip(images, anchors, strict=True):
        span = np.linalg.norm(points[468] - points[473])
        y, x = np.ogrid[: image.shape[0], : image.shape[1]]
        row = {}
        for name, idx in regions.items():
            center = points[idx]
            if name == "forehead":
                center = 0.55 * center + 0.45 * points[9]
            mask = (x - center[0]) ** 2 + (y - center[1]) ** 2 < (span * 0.06) ** 2
            row[name] = np.median(image[mask], axis=0).tolist()
        medians.append(row)
    report = {"reference": medians[0], "rendered": medians[1]}
    if probe:
        a, b = [np.array(list(row.values())) / 255 for row in medians]
        linear = lambda x: np.where(
            x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4
        )
        gain = np.median(linear(a) / np.maximum(linear(b), 0.001), axis=0)
        packs.write(
            root / "lookdev/overcast-gain.json",
            {"linear_rgb": gain.clip(0.65, 1.5).tolist()},
        )
    packs.write(root / ("skin-probe.json" if probe else "skin-color.json"), report)
