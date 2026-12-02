"""CPU coverage passes of an imported hairstyle, with the locked face as a holdout."""

import json
from pathlib import Path


def registered_inputs(root, photos, masks, pattern, *, verify_only=False):
    from shutil import copyfile

    from PIL import Image

    from ..trials import fingerprint
    from .studio import VIEWS

    target = Path(root) / "reference-mattes"
    target.mkdir(exist_ok=True)
    receipt = {}
    for view in VIEWS:
        source = Path(masks) / pattern.format(view=view)
        dest = target / (view + ".png")
        photo = Path(photos) / (view + ".png")
        with Image.open(source) as image, Image.open(photo) as ref:
            if image.mode != "L" or image.size != ref.size:
                raise ValueError(f"Unregistered reference hair mask for {view}")
        digest = fingerprint(source)
        if verify_only:
            if not dest.is_file() or fingerprint(dest) != digest:
                raise ValueError(
                    f"Rendered review and reference mask disagree for {view}"
                )
        elif source.resolve() != dest.resolve():
            copyfile(source, dest)
        receipt[view] = {"photo_sha256": fingerprint(photo), "mask_sha256": digest}
    index = target / "inputs.json"
    if verify_only and index.exists() and json.loads(index.read_text()) != receipt:
        raise ValueError(
            "The review photographs or reference masks changed after fitting"
        )
    index.write_text(json.dumps(receipt, indent=2))


def render(output, cameras, scalp_names):
    import bpy

    from ..hair_author.finalist_studio import camera
    from .studio import VIEWS

    out = Path(output)
    out.mkdir(exist_ok=True, parents=True)
    scene = bpy.context.scene
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = False
    scene.render.film_transparent = True
    for obj in scene.objects:
        if obj.type in {"MESH", "CURVES", "CURVE"}:
            obj.is_holdout = obj.name not in scalp_names
    cams = json.loads(Path(cameras).read_text())
    for name in VIEWS:
        camera(scene, cams[name])
        scene.render.filepath = str(out / (name + ".png"))
        bpy.ops.render.render(write_still=True)
