"""Native daylight comparisons of the locked head, its new facial hair and fitted artist strands."""

import json
from pathlib import Path

import numpy as np

from ..strand_binding import GROUPS, transport

VIEWS = ("front", "left", "right", "front-left", "back")


def camera(scene, cam):
    from mathutils import Vector

    m = np.asarray(cam["projection"])
    target = Vector(np.linalg.pinv(m[:, :3]) @ (np.array(cam["size"]) * 0.5 - m[:, 3]))
    axis = Vector(cam["toward_camera"])
    scene.camera.location = target + axis * 0.95
    scene.camera.rotation_euler = (-axis).to_track_quat("-Z", "Y").to_euler()
    scene.camera.data.ortho_scale = cam["size"][0] / cam["pixel_scale_per_m"]
    scene.render.resolution_x, scene.render.resolution_y = cam["size"]


def daylight(center, width):
    from mathutils import Vector

    from ..metahuman.scan_portraits import lights

    scene = lights(center, width, "raking", 1254, 384)
    scene.cycles.adaptive_threshold = 0.008
    scene.cycles.filter_width = 1.0
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.47
    specs = [
        ((2.2, -0.55, 1.75), 2.85, 111),
        ((1.4, 1.8, 0.55), 2.45, 23),
        ((-0.22, -0.45, 2.05), 2.10, 82),
    ]
    for o, (pos, size, power) in zip(
        sorted((o for o in scene.objects if o.type == "LIGHT"), key=lambda o: o.name),
        specs,
        strict=True,
    ):
        offset = Vector(pos) * width
        o.location = Vector(center) + offset
        o.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()
        o.data.shape = "DISK"
        o.data.size = size * width
        o.data.energy = power * width**2
        o.data.color = (0.96, 0.98, 1.0)
    scene.view_settings.exposure = -0.78
    scene.cycles_curves.shape = "THICK_LINEAR"
    scene.cycles.transparent_max_bounces = 32
    return scene


def shade_head(head, dst):
    from ..metahuman.scan_portraits import point_attribute

    m = head.data.materials[0]
    tree = m.node_tree
    s = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    s.inputs["Specular IOR Level"].default_value = 0.22
    if (dst / "facial-hair/root-shadow.npy").is_file():
        point_attribute(
            head, "Follicle density", np.load(dst / "facial-hair/root-shadow.npy")
        )
        prev = s.inputs["Base Color"].links[0].from_socket
        mix = tree.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        attr = tree.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "Follicle density"
        tree.links.new(attr.outputs["Fac"], mix.inputs[0])
        tree.links.new(prev, mix.inputs[1])
        mix.inputs[2].default_value = (0.79, 0.85, 0.92, 1)
        tree.links.new(mix.outputs[0], s.inputs["Base Color"])
    return tree, s


def black_hair(scalp):
    from ..strand_studio import hair_material

    mat = hair_material()
    shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
    for name, value in {
        "Melanin": 0.98,
        "Melanin Redness": 0.0,
        "Random Color": 0.025,
        "Random Roughness": 0.13,
        "Roughness": 0.34 if scalp else 0.35,
        "Radial Roughness": 0.31 if scalp else 0.38,
        "Tint": (0.48, 0.68, 0.94, 1.0),
    }.items():
        shader.inputs[name].default_value = value
    if scalp:
        tree = mat.node_tree
        strand = tree.nodes.new("ShaderNodeHairInfo").outputs["Random"]
        lock = tree.nodes.new("ShaderNodeAttribute")
        lock.attribute_name = "Lock variation"
        for key, base, spread, signal in (
            ("Offset", 0.031, 0.029, lock.outputs["Fac"]),
            ("Melanin", 0.951, 0.044, strand),
            ("Roughness", 0.235, 0.095, lock.outputs["Fac"]),
        ):
            node = tree.nodes.new("ShaderNodeMath")
            node.operation = "MULTIPLY_ADD"
            tree.links.new(signal, node.inputs[0])
            node.inputs[1].default_value = spread
            node.inputs[2].default_value = base
            tree.links.new(node.outputs[0], shader.inputs[key])
    return mat


def draw_curves(disk, groups, posed, rest, tri, mat):
    from ..strand_blender_nodes import curve_object

    result = set()
    for k in groups:
        h, b = disk[k + "_host"], disk[k + "_bind"]
        p = transport(disk[k], h, b, rest, posed, tri)
        obj = curve_object("Final " + k, p, disk[k + "_radius"], mat)
        if k + "_lock" in disk:
            from ..strand_blender_nodes import attribute

            label = disk[k + "_lock"]
            attribute(
                obj.data,
                "Lock variation",
                "CURVE",
                "FLOAT",
                (label * 0.61803398875) % 1,
            )
        obj.data.set_types(type="POLY")
        result.add(obj.name)
    return result


def render(
    root,
    views=VIEWS,
    *,
    stage="artist",
    pose="neutral",
    diagnose=False,
    legacy_camera=False,
    destination=None,
    preview=False,
):
    import bpy

    from ..metahuman.scan_portraits import build, camera_frame
    from .photography import hair_matte

    root = Path(root)
    cfg = json.loads((root / "case.json").read_text())
    floor = Path(cfg["floor"])
    src = Path(cfg["bakeoff"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    appearance = root / "lookdev"
    measured = appearance.is_dir()
    apply = build(
        floor, apply_gain=not measured, appearance=appearance if measured else None
    )
    apply(pose)
    head = next(
        o for o in bpy.context.scene.objects if o.get("riglogic_role") == "head"
    )
    with np.load(floor / "lookdev/surface.npz") as s:
        tri, rest = s["triangles"], s["xyz"]
    posed = np.load(floor / "poses" / (pose + ".npz"))["head"]
    center, width = camera_frame(floor)
    scene = daylight(center, width)
    if measured:
        scene.cycles.samples = 128
    tree, skin = shade_head(head, root)
    patch = root / "facial-hair/forehead-repair.json"
    if patch.exists():
        for key, name in json.loads(patch.read_text()).get("images", {}).items():
            for n in tree.nodes:
                if (
                    n.type == "TEX_IMAGE"
                    and n.image
                    and Path(bpy.path.abspath(n.image.filepath)).name == key
                ):
                    old = n.image
                    n.image = bpy.data.images.load(str(root / "facial-hair" / name))
                    n.image.colorspace_settings.name = old.colorspace_settings.name
    mat = black_hair(False)
    with np.load(root / "facial-hair/attachment.npz") as f:
        groups = [k[:-5] for k in f.files if k.endswith("_host")]
        for k in groups + (
            ["UpperLashes", "LowerLashes"] if "Eyelashes" in groups else []
        ):
            if k in scene.objects:
                scene.objects[k].hide_render = True
        draw_curves(f, groups, posed, rest, tri, mat)
    hair = ()
    if stage != "bare":
        chosen = {
            "artist": root / "artist/qualified.npz",
            "ridge": root / "ridge/qualified.npz",
            "ridge-probe": root / "ridge/evaluated.npz",
            "witness": root / "artist/evaluated.npz",
            "control": src / "artist/seated.npz",
        }[stage]
        scalp = black_hair(True)
        with np.load(chosen) as f:
            hair = draw_curves(f, GROUPS[:-1], posed, rest, tri, scalp)
        # Flag the hair softbox off the cheek and cut neck. The key and fill remain common.
        receivers = bpy.data.collections.new("Hair rim receivers")
        for name in sorted(hair):
            receivers.objects.link(scene.objects[name])
        rim = max((o for o in scene.objects if o.type == "LIGHT"), key=lambda o: o.name)
        rim.light_linking.receiver_collection = receivers
        if measured:
            from mathutils import Vector

            # Long grazing reflections reveal separated locks without a broad
            # overhead stripe or any change to the cheek and neck lighting.
            for pos, energy in [((0.7, -1.95, 1.05), 69), ((-0.95, 1.6, 1.25), 56)]:
                light = bpy.data.lights.new("Grazing hair strip", "AREA")
                light.shape = "RECTANGLE"
                light.size = width * 1.48
                light.size_y = width * 0.31
                light.energy = energy * width**2
                obj = bpy.data.objects.new(light.name, light)
                scene.collection.objects.link(obj)
                direction = Vector(pos) * width
                obj.location = Vector(center) + direction
                obj.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
                obj.light_linking.receiver_collection = receivers
    registration = root / "studio-cameras.json"
    cams = json.loads(
        (
            registration
            if registration.exists() and not legacy_camera
            else src / "cage/carved/cameras.json"
        ).read_text()
    )
    dest = root / (destination or stage) / (pose if pose != "neutral" else "studio")
    dest.mkdir(parents=True, exist_ok=True)
    if isinstance(diagnose, dict):
        from ..metahuman.surface_components import render as isolate

        isolate(scene, head, cams[diagnose["view"]], diagnose["box"], dest)
        return
    from ..trials import fingerprint

    recipe = {
        "dna": cfg["dna_sha256"],
        "pose": pose,
        "facial_attachment": fingerprint(root / "facial-hair/attachment.npz"),
        "skin_albedo": fingerprint(
            appearance / "skin-albedo.png"
            if measured
            else root / "facial-hair/forehead-albedo.png"
        ),
        "shafts": fingerprint(chosen) if hair else None,
        "samples": scene.cycles.samples,
        "filter_width": scene.cycles.filter_width,
        "exposure": scene.view_settings.exposure,
    }
    if measured:
        recipe["maps"] = {
            name: fingerprint(appearance / name)
            for name in (
                "eyeLeft.png",
                "eyeRight.png",
                "native-pores.png",
                "photo-roughness.png",
                "normal-registered.png",
            )
        }
        recipe["lights"] = {
            o.name: {"watts": o.data.energy, "size_m": o.data.size}
            for o in scene.objects
            if o.type == "LIGHT"
        }
    for view in views:
        camera(scene, cams[view])
        if preview:
            scene.render.resolution_percentage = 45
            scene.cycles.samples = 12
        scene.render.filepath = str(dest / (view + ".png"))
        bpy.ops.render.render(write_still=True)
        if hair and pose == "neutral":
            hair_matte(scene, dest / (view + "-matte.png"), hair_objects=hair)
        (dest / (view + ".json")).write_text(
            json.dumps({**recipe, "camera": cams[view]}, indent=2), encoding="utf8"
        )
    if diagnose:
        camera(scene, cams["front"])

        def shot(n):
            scene.render.filepath = str(dest / (n + ".png"))
            bpy.ops.render.render(write_still=True)

        skin.inputs["Normal"].links and tree.links.remove(
            skin.inputs["Normal"].links[0]
        )
        shot("flat-normal")
        out = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
        emit = tree.nodes.new("ShaderNodeEmission")
        tree.links.new(skin.inputs["Base Color"].links[0].from_socket, emit.inputs[0])
        tree.links.new(emit.outputs[0], out.inputs["Surface"])
        shot("pigment")
