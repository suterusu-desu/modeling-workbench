"""Photograph a collision-qualified groom using the approved scan portrait scene."""

import json
from pathlib import Path

import numpy as np

from .geometry import digest
from .photography import MACROS, MATCHED, calibrated_fibers

SCAN_MACROS = (*MACROS, "macro-forelock")


def reflection_strip(scene, objects, width, strength):
    """A hair-linked studio strip for an explicitly identified lighting comparison."""
    import bpy

    group = bpy.data.collections.new("Reflection strip receivers")
    for name, obj in objects.items():
        if name != "Guides":
            group.objects.link(obj)
    data = bpy.data.lights.new("Groom reflection strip", "AREA")
    data.shape = "RECTANGLE"
    data.size = width * 1.6
    data.size_y = width * 0.20
    data.energy = strength * width**2
    data.diffuse_factor = 0
    light = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(light)
    light.light_linking.receiver_collection = group
    return light


def scalp_shadow(obj, path):
    """Multiply the existing skin input only inside the feathered follicle interior."""
    import bpy

    tree = obj.data.materials[0].node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    base = shader.inputs["Base Color"]
    if not base.links:
        raise ValueError("The scan material has no connected skin color")
    existing = base.links[0].from_socket
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(path), check_existing=True)
    tex.image.colorspace_settings.name = "Non-Color"
    tex.interpolation = "Linear"
    tex.extension = "CLIP"
    gain = tree.nodes.new("ShaderNodeMath")
    gain.operation = "MULTIPLY_ADD"
    gain.inputs[1].default_value = -0.28
    gain.inputs[2].default_value = 1.0
    tree.links.new(tex.outputs["Color"], gain.inputs[0])
    color = tree.nodes.new("ShaderNodeVectorMath")
    color.operation = "SCALE"
    tree.links.new(existing, color.inputs[0])
    tree.links.new(gain.outputs[0], color.inputs["Scale"])
    tree.links.new(color.outputs["Vector"], base)


def camera(scene, name, cameras, locks):
    from mathutils import Vector
    from .. import strand_studio

    if name in ("blink", "speech", "head-turn-35"):
        name = "front"
    if name == "macro-forelock" or name == "macro-nape":
        wisps = [
            np.asarray(lock["points_m"])
            for lock in locks
            if lock["role"] == "hero_wisp"
        ]
        front = name == "macro-forelock"
        paths = [p for p in wisps if (p[-1, 0] > 0) == front]
        if not paths:
            raise ValueError("Macro framing requires a measured forelock and nape")
        stations = np.concatenate([p[len(p) // 3 :] for p in paths])
        bearing = "front-right" if front else "back"
        direction = Vector(cameras[bearing]["toward_camera"])
        target = Vector((stations.min(0) + stations.max(0)) / 2)
        scene.camera.location = target + direction * 0.95
        scene.camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        span = np.ptp(stations, axis=0)
        scene.camera.data.ortho_scale = float(
            (max(span) if front else max(span[2], 0.58 * span[1])) * 1.35
        )
    elif name == "macro-back-clumps":
        strand_studio.camera(scene, "back")
        scene.camera.location.z += 0.036
        scene.camera.data.ortho_scale = 0.14
    elif name in MATCHED:
        c = cameras[MATCHED[name]]
        P = np.array(c["projection"])
        toward = Vector(c["toward_camera"])
        target = Vector(
            np.linalg.pinv(P[:, :3]) @ (np.array(c["size"]) * 0.5 - P[:, 3])
        )
        scene.camera.location = target + toward * 0.95
        scene.camera.rotation_euler = (-toward).to_track_quat("-Z", "Y").to_euler()
        scene.camera.data.ortho_scale = max(c["size"]) / c["pixel_scale_per_m"]
    else:
        strand_studio.camera(scene, name)
    scene.camera.data.clip_end = 100


def render(
    folder,
    light,
    views=None,
    preview=False,
    layer=None,
    optical_trial=None,
    construction=False,
):
    import bpy
    from ..metahuman.scan_portraits import build, camera_frame, lights
    from ..strand_binding import GROUPS, rooted, transport

    folder = Path(folder)
    spec = json.loads((folder / "case.json").read_text())
    manifest = folder / "synthesis.json"
    packet = folder / "bound.npz"
    if construction:
        if not preview:
            raise ValueError("Construction plates cannot be used as final captures")
        packet = folder / "construction" / "bound.npz"
        manifest = packet.with_name("construction.json")
    receipt = json.loads(manifest.read_text())
    if (
        digest(packet) != receipt["bound_sha256"]
        or digest(spec["dna"]) != receipt["dna_sha256"]
    ):
        raise ValueError(
            "Native render inputs differ from the collision-qualified packet"
        )
    floor = Path(spec["floor"])
    dst = folder / ("lighting-probe" if preview else "") / light
    if construction:
        dst = folder / "construction" / light
    if optical_trial:
        if not preview:
            raise ValueError("Unqualified optical trial on final portrait")
        dst = folder / "lighting-probe" / optical_trial["name"] / light
    if layer is not None:
        if not preview or layer not in ("main", "underfill", "baby"):
            raise ValueError("Layer isolation is only available for lighting probes")
        dst /= layer
    dst.mkdir(parents=True, exist_ok=True)
    photo_cameras = folder / "portrait-cameras.json"
    cams = json.loads(photo_cameras.read_text())
    locks = json.loads((folder / "locks.json").read_text())["locks"]
    cal = json.loads((folder / "appearance-calibration.json").read_text())
    if optical_trial:
        rough_offset = optical_trial["roughness"] - cal["cycles"]["roughness"]
        cal["cycles"].update(optical_trial)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    apply = build(floor)
    reduced = preview and not (optical_trial or {}).get("native_plate")
    scene = lights(
        *camera_frame(floor), light, 640 if reduced else 1254, 24 if reduced else 64
    )
    scene.cycles.seed = 2087
    if optical_trial and optical_trial.get("raw"):
        scene.cycles.samples = 160
        scene.cycles.use_denoising = False
        scene.cycles.adaptive_threshold = 0.012
        scene.render.resolution_x = scene.render.resolution_y = 1254
    scene.cycles_curves.shape = "THICK_LINEAR"
    scene.camera.data.type = "ORTHO"
    head = next(obj for obj in scene.objects if obj.get("riglogic_role") == "head")
    scalp_shadow(head, folder / "root-shadow.png")
    full_review = views is None and not preview
    views = views or [
        "front",
        "three-quarter",
        "front-right",
        "left-profile",
        "right-profile",
        "back",
        "top-part",
        *SCAN_MACROS,
    ]
    poses = ("head-turn-35", "speech", "blink")
    if light == "overcast" and not preview:
        views = [*views, *poses]
    proof = {}
    with np.load(packet) as archive, np.load(spec["rest"]) as rest:
        fibers = archive
        if optical_trial:
            fibers = dict(archive)
            for group in GROUPS:
                key = group + "_roughness"
                fibers[key] = np.clip(fibers[key] + rough_offset, 0.02, 1)
                if optical_trial.get("pigment_spread"):
                    # Probe the attainable contrast of cortex absorption alone.
                    pigment = fibers[group + "_pigment"]
                    fibers[group + "_pigment"] = np.clip(
                        pigment ** optical_trial["pigment_spread"], 0.16, 12
                    )
        if layer in ("main", "underfill"):
            fibers = dict(archive)
            rows = fibers["HairMain_layer"] == int(layer == "main")
            for key in fibers:
                if key == "HairMain" or key.startswith("HairMain_"):
                    fibers[key] = fibers[key][rows]
        objects = calibrated_fibers(fibers, cal)
        strip = None
        if optical_trial and optical_trial.get("strip"):
            strip = reflection_strip(
                scene, objects, camera_frame(floor)[1], optical_trial["strip"]
            )
        if layer is not None:
            for group, obj in objects.items():
                obj.hide_render = group == "Guides" or (
                    (group == "HairMain") != (layer != "baby")
                )
        for view in views:
            label = view if view in poses else "neutral"
            apply(label)
            if view in poses:
                with np.load(floor / "poses" / (label + ".npz")) as pose:
                    proof[label] = {}
                    for group in GROUPS:
                        host, bind = archive[group + "_host"], archive[group + "_bind"]
                        p = transport(
                            archive[group],
                            host,
                            bind,
                            rest["xyz"],
                            pose["head"],
                            rest["triangles"],
                        )
                        error = np.linalg.norm(
                            p[:, 0]
                            - rooted(pose["head"], rest["triangles"], host, bind),
                            axis=1,
                        )
                        if error.max() > 0.000001:
                            raise ValueError(f"Detached {group} root in {view}")
                        proof[label][group] = {
                            "roots": len(error),
                            "max_root_error_mm": float(error.max() * 1000),
                        }
                        objects[group].data.position_data.foreach_set(
                            "vector", p.ravel()
                        )
                        objects[group].data.update_tag()
            camera(scene, view, cams, locks)
            if strip is not None:
                from mathutils import Vector

                center, width = camera_frame(floor)
                offset = scene.camera.rotation_euler.to_matrix() @ Vector(
                    (-0.9, 1.45, 1.05)
                )
                strip.location = Vector(center) + offset * width
                strip.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()
            scene.render.filepath = str(dst / (view + ".png"))
            bpy.ops.render.render(write_still=True)
            if label == "neutral":
                from .photography import hair_matte

                hair_matte(scene, dst / (view + "-alpha.png"))
        if proof:
            (dst / "motion-roots.json").write_text(
                json.dumps(
                    {"dna_sha256": digest(spec["dna"]), "poses": proof}, indent=2
                )
            )
    if full_review:
        files = [view + ".png" for view in views]
        files.extend(view + "-alpha.png" for view in views if view not in poses)
        manifest = {
            "bound_sha256": receipt["bound_sha256"],
            "dna_sha256": receipt["dna_sha256"],
            "look_sha256": digest(folder / "appearance-calibration.json"),
            "rig": light,
            "images": {name: digest(dst / name) for name in files},
        }
        (dst / "capture.json").write_text(json.dumps(manifest, indent=2))
