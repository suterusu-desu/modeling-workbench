"""Photograph-locked raw Cycles portraits and occlusion-correct isolated strand mattes."""

from pathlib import Path
import json
import numpy as np
from ..trials import fingerprint


def build_scene(root):
    import bpy
    from mathutils import Vector
    from ..hair_author.finalist_studio import black_hair, daylight, shade_head
    from ..strand_blender_nodes import curve_object
    from ..strand_studio import local_cycles_device
    from .bare_gate_render import daylight_skin
    from .scan_portraits import build

    root = Path(root)
    read = lambda p: json.loads(p.read_text())
    cfg = read(root / "case.json")
    base = Path(cfg["head"])
    if fingerprint(base / "veteran_head.dna") != cfg["dna_sha256"]:
        raise ValueError("Locked base hash changed")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build(base, appearance=root / "lookdev", native_fibers=False)("neutral")
    head = next(
        o for o in bpy.context.scene.objects if o.get("riglogic_role") == "head"
    )
    tree, skin = shade_head(head, root)
    scene = daylight(np.array([0.0, 0.0, 0.11]), 0.32)
    daylight_skin(head, tree, skin, scene, base, appearance=root / "lookdev")
    from mathutils.kdtree import KDTree
    from .scan_portraits import point_attribute

    with np.load(base / "scan-landmarks.npz") as marks:
        helix = np.concatenate(
            [
                marks[k].reshape(-1, 3)
                for k in marks
                if ("ear_" in k and "helix" in k) or k.startswith("pt_ear_lobule")
            ]
        )
    guide = KDTree(len(helix))
    for index, p in enumerate(helix):
        guide.insert(p, index)
    guide.balance()
    with np.load(base / "poses/neutral.npz") as pose:
        distance = np.array([guide.find(p)[2] for p in pose["head"]])
    t = np.clip((0.020 - distance) / 0.014, 0, 1)
    pinna = tree.nodes.new("ShaderNodeAttribute")
    pinna.attribute_name = "Registered pinna relief"
    point_attribute(head, pinna.attribute_name, 0.52 * t * t * (3 - 2 * t))
    sampler = tree.nodes.new("ShaderNodeTexImage")
    sampler.image = bpy.data.images.load(
        str(next((base / "ue-dcc-export").rglob("Head_Normal.png"))),
        check_existing=True,
    )
    sampler.image.colorspace_settings.name = "Non-Color"
    ear = tree.nodes.new("ShaderNodeNormalMap")
    tree.links.new(sampler.outputs["Color"], ear.inputs["Color"])
    mix = tree.nodes.new("ShaderNodeMixRGB")
    tree.links.new(pinna.outputs["Fac"], mix.inputs[0])
    tree.links.new(skin.inputs["Normal"].links[0].from_socket, mix.inputs[1])
    tree.links.new(ear.outputs["Normal"], mix.inputs[2])
    tree.links.new(mix.outputs[0], skin.inputs["Normal"])
    receivers = bpy.data.collections.new("Corneal reflection receivers")
    for obj in scene.objects:
        if obj.get("riglogic_role") in ("eyeLeft", "eyeRight", "eyeshell", "eyeEdge"):
            receivers.objects.link(obj)
        if obj.get("riglogic_role") in ("eyeLeft", "eyeRight"):
            substrate = obj.data.materials[0].node_tree.nodes.get("Principled BSDF")
            substrate.inputs["Coat Weight"].default_value = 0.30
            substrate.inputs["Coat IOR"].default_value = 1.336
            substrate.inputs["Coat Roughness"].default_value = 0.055
            substrate.inputs["Specular IOR Level"].default_value = 0
            substrate.inputs["Roughness"].default_value = 0.40
    with np.load(base / "poses/neutral.npz") as pose:
        center = Vector(0.5 * (pose["eyeLeft"].mean(0) + pose["eyeRight"].mean(0)))
    light = bpy.data.lights.new("Eye window", "AREA")
    light.shape = "RECTANGLE"
    light.size, light.size_y, light.energy, light.diffuse_factor = 0.128, 0.080, 3.0, 0
    lamp = bpy.data.objects.new(light.name, light)
    scene.collection.objects.link(lamp)
    lamp.location = center + Vector((0.44, -0.11, 0.095))
    lamp.rotation_euler = (center - lamp.location).to_track_quat("-Z", "Y").to_euler()
    lamp.light_linking.receiver_collection = receivers
    groom = []
    mat = black_hair(False, True)
    with np.load(root / "facial-hair/attachment.npz") as data:
        for name in [k[:-5] for k in data if k.endswith("_host")]:
            obj = curve_object("Photo " + name, data[name], data[name + "_radius"], mat)
            obj.data.set_types(type="POLY")
            groom.append(obj)
    local_cycles_device(scene)
    scene.cycles.samples = 384
    scene.cycles.filter_width = 0.75
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.seed = 707
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    return scene, groom


def render(root, probe=False, passes=("renders", "coverage", "skin-only")):
    import bpy
    from ..hair_author.finalist_studio import camera

    root = Path(root)
    scene, groom = build_scene(root)
    scene.cycles.samples = 48 if probe else 384
    cams = json.loads((root / "studio-cameras.json").read_text())
    for stage in ("skin-only", "renders", "coverage"):
        if (probe and stage != "renders") or (not probe and stage not in passes):
            continue
        dst = root / ("probe" if probe else stage)
        dst.mkdir(exist_ok=True)
        for obj in groom:
            obj.hide_render = stage == "skin-only"
        if stage == "coverage":
            emission = bpy.data.materials.new("Strand matte")
            emission.use_nodes = True
            nt = emission.node_tree
            nt.links.new(
                nt.nodes.new("ShaderNodeEmission").outputs[0],
                nt.nodes["Material Output"].inputs["Surface"],
            )
            for obj in groom:
                obj.data.materials[0] = emission
            for obj in scene.objects:
                if obj.type == "MESH" and obj not in groom:
                    obj.is_holdout = True
        views = (
            ("front",) if probe else ("front", "left") if stage == "skin-only" else cams
        )
        for view in views:
            camera(scene, cams[view])
            scale = 1 if probe else 2
            scene.render.resolution_x *= scale
            scene.render.resolution_y *= scale
            scene.render.filepath = str(dst / (view + ".png"))
            bpy.ops.render.render(write_still=True)
    if not probe:
        (root / "cycles.json").write_text(
            json.dumps(
                dict(
                    samples=scene.cycles.samples,
                    filter_width=scene.cycles.filter_width,
                    denoiser=scene.cycles.use_denoising,
                    adaptive=scene.cycles.use_adaptive_sampling,
                    render_size=[scene.render.resolution_x, scene.render.resolution_y],
                    projection="locked upper-face camera, two pixels per reference pixel",
                    source_dna=json.loads((root/"case.json").read_text())["dna_sha256"],
                    device=scene.cycles.device,
                    version=bpy.app.version_string,
                ),
                indent=2,
            )
        )
