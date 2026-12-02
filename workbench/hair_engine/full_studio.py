"""CPU Cycles witnesses and native skeleton evaluation for the volumetric groom."""

import json
import os
from pathlib import Path

import numpy as np

from ..strand_lss import json_file
from ..trials import fingerprint
from .studio import LAYERS


def tilt(root):
    from mathutils import Quaternion

    from ..metahuman.calibration import NativePerformer

    root = Path(root)
    cfg = json.loads((root / "case.json").read_text())
    base = Path(cfg["floor"])
    performer = NativePerformer(
        json.loads((base / "pass.json").read_text())["bindings"],
        base / "veteran_head.dna",
        base,
    )
    native = performer.rt
    inverse_frame = native.global_joints(native.evaluate({})[0])[
        native.parents[performer.neck["head"]], :3, :3
    ]
    axis = np.linalg.solve(
        inverse_frame, np.array([1.0, 0.0, 0.0]) @ np.linalg.inv(performer.basis)
    )
    degrees = 18.0
    rotation = Quaternion(axis / np.linalg.norm(axis), np.deg2rad(degrees))
    pose, _, _ = performer.evaluate({}, {"head": rotation})
    dest = root / "poses"
    dest.mkdir(exist_ok=True)
    np.save(dest / "tilt.npy", pose["head"])
    json_file(
        dest / "tilt.json",
        {
            "dna_sha256": fingerprint(base / "veteran_head.dna"),
            "runtime": str(native.version),
            "axis_head_local": [1, 0, 0],
            "degrees": degrees,
            "head_sha256": fingerprint(dest / "tilt.npy"),
        },
    )


def preview(root):
    from ..metahuman.paired_studio import build_scene
    from ..strand_blender_nodes import attribute, curve_object
    from .studio import bind_palette, material

    os.environ["WORKBENCH_CYCLES_DEVICE"] = "cpu"
    root = Path(root)
    cfg = json.loads((root / "case.json").read_text())
    build_scene(Path(cfg["face"]))
    rows = json.loads((root / "palette.json").read_text())["classes"]
    mat = material(rows[0])
    bind_palette(mat, rows)
    with np.load(root / "authored.npz") as source:
        for name in LAYERS:
            obj = curve_object(name, source[name], source[name + "_radius"], mat)
            obj.data.set_types(type="POLY")
            attribute(
                obj.data,
                "optical_coordinate",
                "CURVE",
                "FLOAT",
                source[name + "_optical"] / (len(rows) - 1),
            )
    render(root, "probe")


def optical_samples(root):
    import bpy

    from .studio import bind_palette, crop, material

    root = Path(root)
    palette = json.loads((root / "calibration/palettes.json").read_text())
    cfg = json.loads((root / "case.json").read_text())
    cams = json.loads(Path(cfg["camera_file"]).read_text())
    scene = bpy.context.scene
    scene.cycles.device = "CPU"
    scene.cycles.samples = 96
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.seed = 707
    scene.render.resolution_percentage = 100
    boxes = {"front": [142, 152, 245, 292], "left": [295, 179, 475, 309]}
    for name, rows in palette.items():
        m = material(rows[0])
        bind_palette(m, rows)
        for k in LAYERS:
            bpy.data.objects[k].data.materials[0] = m
        for view, box in boxes.items():
            crop(scene, cams[view], box)
            scene.render.filepath = str(
                root / "calibration" / (name + "-" + view + ".png")
            )
            bpy.ops.render.render(write_still=True)
    json_file(
        root / "calibration/capture.json",
        {
            "boxes": boxes,
            "samples": 96,
            "device": scene.cycles.device,
            "blend_sha256": fingerprint(root / "full-head.blend"),
        },
    )


def scalp_matte(scene, layers=LAYERS):
    import bpy

    from .studio import solid_occluders

    solid_occluders(scene, layers=layers)
    emit = bpy.data.materials.new("Opaque scalp fibres")
    emit.use_nodes = True
    nodes = emit.node_tree
    nodes.links.new(
        nodes.nodes.new("ShaderNodeEmission").outputs[0],
        nodes.nodes["Material Output"].inputs[0],
    )
    for obj in scene.objects:
        if obj.name in layers:
            obj.data.materials.clear()
            obj.data.materials.append(emit)
        elif obj.type in ("CURVES", "MESH", "CURVE"):
            obj.is_holdout = True


def render(root, stage, views=None, threads=16, samples=None, *, layers=LAYERS, output=None, preserve_alpha=False):
    import bpy

    from ..hair_author.finalist_studio import camera

    root = Path(root)
    cfg = json.loads((root / "case.json").read_text())
    cams = json.loads(Path(cfg["camera_file"]).read_text())
    scene = bpy.context.scene
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = int(threads)
    scene.render.use_persistent_data = True
    defaults = {"probe": 20, "matte": 64, "renders": 384}
    scene.cycles.samples = defaults[stage] if samples is None else int(samples)
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.filter_width = 0.75
    scene.cycles_curves.shape = "THICK_LINEAR"
    scene.cycles.seed = 707
    scene.render.film_transparent = True
    scene.render.use_border = scene.render.use_crop_to_border = False
    if stage == "matte":
        if preserve_alpha:
            from .studio import solid_occluders
            solid_occluders(scene, layers=layers)
        else:
            scalp_matte(scene, layers)
    dest = (Path(output) if output else root) / stage
    dest.mkdir(exist_ok=True, parents=True)
    scene_hash = fingerprint(bpy.data.filepath) if bpy.data.filepath else None
    for view in views or cams:
        camera(scene, cams[view])
        scene.render.resolution_percentage = 65 if stage == "probe" else 100
        scene.render.filepath = str(dest / (view + ".png"))
        bpy.ops.render.render(write_still=True)
        json_file(
            dest / (view + ".json"),
            {
                "device": scene.cycles.device,
                "version": bpy.app.version_string,
                "samples": scene.cycles.samples,
                "filter_width": scene.cycles.filter_width,
                "denoised": scene.cycles.use_denoising,
                "camera": cams[view],
                "seed": scene.cycles.seed,
                "blend_sha256": scene_hash,
                "image_sha256": fingerprint(scene.render.filepath),
            },
        )
