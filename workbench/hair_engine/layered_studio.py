# SPDX-License-Identifier: MIT
"""Build the four-layer native actor, compare closures and dispatch its locked CPU cameras."""

import argparse
import json
import os
from pathlib import Path

from ..strand_lss import json_file
from ..trials import fingerprint
from .layered_optics import LAYERS, MODELS, Pigment, shader_state

MATERIAL = "Scalp fibres · eumelanin"


def configure(scene, threads, samples=384):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.seed = 707
    scene.cycles.use_animated_seed = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.filter_width = 0.75
    scene.cycles_curves.shape = "THICK_LINEAR"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = threads
    scene.render.use_border = scene.render.use_crop_to_border = False
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"


def save(root):
    import bpy

    bpy.context.preferences.filepaths.save_version = 0
    tmp = root / "full-head.building.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp))
    tmp.replace(root / "full-head.blend")


def build(root, threads):
    import bpy
    import numpy as np

    from ..metahuman.paired_studio import build_scene
    from .layered_curves import install_curves

    os.environ["WORKBENCH_CYCLES_DEVICE"] = "cpu"
    cfg = json.loads((root / "case.json").read_text())
    if cfg.get("actor_scene"):
        bpy.ops.wm.open_mainfile(filepath=str(Path(cfg["actor_scene"]).resolve()))
    else:
        build_scene(Path(cfg["face"]))
    scene = bpy.context.scene
    configure(scene, threads)
    head = next(o for o in scene.objects if o.get("riglogic_role") == "head")
    material = bpy.data.materials.new(MATERIAL)
    Pigment().apply(material, "CHIANG")
    from .ribbon_cards import install

    strips, _cap = install(root, head)
    with (
        np.load(root / "bound.npz") as bound,
        np.load(root / "layer-guides.npz") as guides,
    ):
        install_curves(bound, guides, head, material, strips)
    scene["scalp_guide_workflow"] = (
        "Edit the ribbon mesh in each anatomical layer. Its native Geometry Nodes propagate rail displacement by station and transverse position to each rooted fibre family. Requalify edited geometry before export."
    )
    save(root)
    from .ribbon_cards import save_card_arm

    save_card_arm(root)


def audit(root, threads):
    import bpy

    from .layered_curves import prove_live_edit, verify_native

    scene = bpy.context.scene
    configure(scene, threads)
    shader = shader_state(bpy.data.materials[MATERIAL])
    for name in LAYERS:
        if bpy.data.objects[name].data.materials[0].name != MATERIAL:
            raise ValueError("Scalp layer has a different shader")
    json_file(
        root / "native-parity.json",
        {
            "physical_curves": verify_native(root),
            "native_macro_edit_probe": prove_live_edit(root),
            "blend_sha256": fingerprint(bpy.data.filepath),
            "bound_sha256": fingerprint(root / "bound.npz"),
            "guides_sha256": fingerprint(root / "layer-guides.npz"),
            "shader": shader,
            "coordinates_and_radii_exact": True,
            "native_edit_chain": "macro -> meso -> physical family; anchored follicle",
            "exchange": Pigment().mapping(shader["model"]),
        },
    )


def ab(root, model, threads, *, samples=384, matte=False):
    import bpy

    from .studio import crop

    scene = bpy.context.scene
    configure(scene, threads, samples)
    cfg = json.loads((root / "case.json").read_text())
    cams = json.loads(Path(cfg["camera_file"]).read_text())
    dest = root / "optics"
    dest.mkdir(exist_ok=True)
    recipe = json.loads((root / "review-recipe.json").read_text())
    boxes = {
        key: (view, box)
        for view, group in recipe["regions"].items()
        for key, box in group.items()
    }
    material = bpy.data.materials[MATERIAL]
    source_sha = fingerprint(bpy.data.filepath)
    if matte:
        from .full_studio import scalp_matte

        scalp_matte(scene, LAYERS)
    else:
        Pigment().apply(material, model)
    for key in ("part-and-fringe", "right-temple"):
        view, box = boxes[key]
        crop(scene, cams[view], box)
        label = "matte" if matte else model.lower()
        scene.render.filepath = str(dest / (label + "-" + key + ".png"))
        bpy.ops.render.render(write_still=True)
        json_file(
            Path(scene.render.filepath).with_suffix(".json"),
            {
                "view": view,
                "box": box,
                "camera": cams[view],
                "samples": scene.cycles.samples,
                "seed": scene.cycles.seed,
                "filter_width": scene.cycles.filter_width,
                "denoised": scene.cycles.use_denoising,
                "device": scene.cycles.device,
                "shape": scene.cycles_curves.shape,
                "shader": "first-hit scalp coverage"
                if matte
                else shader_state(material),
                "blend_sha256": source_sha,
                "image_sha256": fingerprint(scene.render.filepath),
            },
        )


def dispatch(stage, root, model, threads, views, pass_name, samples, readback_path):
    import bpy

    root = Path(root)
    threads = int(threads)
    if stage == "build":
        build(root, threads)
    elif stage == "select":
        material = bpy.data.materials[MATERIAL]
        if shader_state(material)["model"] != model:
            Pigment().apply(material, model)
            save(root)
    elif stage == "audit":
        audit(root, threads)
    elif stage in ("ab", "ab-matte"):
        ab(root, model, threads, samples=int(samples), matte=stage == "ab-matte")
    elif stage == "readback":
        from .layered_curves import readback

        readback(root, readback_path)
    elif stage == "render":
        from .full_studio import render

        render(
            root,
            pass_name,
            views.split(",") if views else None,
            threads,
            int(samples),
            layers=LAYERS,
        )


def main():
    from ..trials import run_native

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("build", "audit", "ab", "ab-matte", "select", "render", "readback"),
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", choices=MODELS, default="CHIANG")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--views", default="")
    parser.add_argument(
        "--stage",
        dest="pass_name",
        choices=("renders", "matte", "probe"),
        default="renders",
    )
    parser.add_argument("--edited-scene", type=Path)
    parser.add_argument("--out", dest="readback_path", type=Path)
    args = parser.parse_args()
    if args.stage == "readback" and not args.readback_path:
        parser.error("Guide readback requires --out an edited .npz path")
    root = args.root.resolve()
    source = args.edited_scene or root / "full-head.blend"
    expression = "from workbench.hair_engine.layered_studio import dispatch;dispatch(*sys.argv[sys.argv.index('--')+1:])"

    def run(stage, scene, views=""):
        print("Blender", stage, args.model, views, flush=True)
        out = run_native(
            scene,
            expression,
            [
                stage,
                root,
                args.model,
                args.threads,
                views,
                args.pass_name,
                args.samples,
                args.readback_path.resolve() if args.readback_path else "",
            ],
            threads=args.threads,
            timeout=300,
        )
        print(out[-1200:] if isinstance(out, str) else out, flush=True)

    if args.stage == "render":
        cfg = json.loads((root / "case.json").read_text())
        cameras = json.loads(Path(cfg["camera_file"]).read_text())
        for view in args.views.split(",") if args.views else cameras:
            run("render", source, view)
    else:
        run(args.stage, None if args.stage == "build" else source)
        if args.stage in ("build", "select"):
            run("audit", root / "full-head.blend")


if __name__ == "__main__":
    main()
