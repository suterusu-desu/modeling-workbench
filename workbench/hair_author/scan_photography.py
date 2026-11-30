"""Photograph a collision-qualified groom using the approved scan portrait scene."""

import json
from pathlib import Path

import numpy as np

from .geometry import digest
from .photography import MACROS, MATCHED, calibrated_fibers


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


def camera(scene, name, cameras):
    from mathutils import Vector
    from .. import strand_studio

    if name == "blink" or name == "speech":
        name = "front"
    if name == "macro-back-clumps":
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


def render(folder, light, views=None, preview=False):
    import bpy
    from ..metahuman.scan_portraits import build, camera_frame, lights
    from ..strand_binding import GROUPS, rooted, transport

    folder = Path(folder)
    spec = json.loads((folder / "case.json").read_text())
    receipt = json.loads((folder / "synthesis.json").read_text())
    if (
        digest(folder / "bound.npz") != receipt["bound_sha256"]
        or digest(spec["dna"]) != receipt["dna_sha256"]
    ):
        raise ValueError(
            "Native render inputs differ from the collision-qualified packet"
        )
    floor = Path(spec["floor"])
    dst = folder / ("lighting-probe" if preview else "") / light
    dst.mkdir(parents=True, exist_ok=True)
    cams = json.loads((folder / "cameras.json").read_text())
    cal = json.loads((folder / "appearance-calibration.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    apply = build(floor)
    scene = lights(
        *camera_frame(floor), light, 640 if preview else 1254, 24 if preview else 64
    )
    scene.cycles.seed = 2087
    scene.cycles_curves.shape = "THICK_LINEAR"
    scene.camera.data.type = "ORTHO"
    head = next(obj for obj in scene.objects if obj.get("riglogic_role") == "head")
    scalp_shadow(head, folder / "root-shadow.png")
    views = views or [
        "front",
        "three-quarter",
        "front-right",
        "left-profile",
        "right-profile",
        "back",
        "top-part",
        *MACROS,
    ]
    poses = ("head-turn-35", "speech", "blink")
    if light == "overcast" and not preview:
        views = [*views, *poses]
    proof = {}
    with np.load(folder / "bound.npz") as archive, np.load(spec["rest"]) as rest:
        objects = calibrated_fibers(archive, cal)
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
            camera(scene, view, cams)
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
