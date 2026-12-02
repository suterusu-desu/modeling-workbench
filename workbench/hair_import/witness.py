"""Read back the signed facial surfaces and groom in a saved hairstyle scene."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..trials import fingerprint


def locked_objects():
    import bpy

    records = {}

    def add_array(digest, values):
        a = np.ascontiguousarray(values)
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())

    for obj in bpy.context.scene.objects:
        role = obj.get("riglogic_role")
        facial = obj.name.startswith("Photo ") and obj.type == "CURVES"
        if not (role or facial):
            continue
        data = obj.data
        digest = hashlib.sha256()
        add_array(digest, np.asarray(obj.matrix_world, dtype="<f4"))
        if obj.type == "MESH":
            xyz = np.empty((len(data.vertices), 3), "f4")
            data.vertices.foreach_get("co", xyz.ravel())
            add_array(digest, xyz)
            index = np.empty(len(data.loops), "i4")
            data.loops.foreach_get("vertex_index", index)
            add_array(digest, index)
            if data.uv_layers.active:
                uv = np.empty((len(data.loops), 2), "f4")
                data.uv_layers.active.uv.foreach_get("vector", uv.ravel())
                add_array(digest, uv)
        else:
            from .interchange import curve_points

            counts, xyz = curve_points(data)
            add_array(digest, counts)
            add_array(digest, xyz)
            radii = np.empty(len(xyz), "f4")
            data.attributes["radius"].data.foreach_get("value", radii)
            add_array(digest, radii)
        records[str(role or obj.name)] = digest.hexdigest()
    if not {"head", "eyeLeft", "eyeRight"} <= set(records) or not any(
        n.startswith("Photo ") for n in records
    ):
        raise ValueError("Missing signed head, eyes or facial curves")
    return records


def verify_scenes(root, face, styles, edited=None):
    import os

    import bpy

    from ..metahuman.paired_studio import build_scene

    os.environ["WORKBENCH_CYCLES_DEVICE"] = "cpu"
    root, face = Path(root), Path(face)
    build_scene(face)
    base = locked_objects()
    cfg = json.loads((face / "case.json").read_text())
    receipt = {
        "dna_sha256": fingerprint(Path(cfg["head"]) / "veteran_head.dna"),
        "facial_attachment_sha256": fingerprint(face / "facial-hair/attachment.npz"),
        "lookdev_sha256": {
            p.name: fingerprint(p) for p in (face / "lookdev").glob("*.png")
        },
        "locked_objects": base,
        "scenes": {},
    }
    for name in [*styles, *([edited + "/roll-02-edit"] if edited else [])]:
        for kind in ("cards", "strands"):
            filename = "fitted.blend"
            if name.endswith("/roll-02-edit"):
                filename = (
                    "sculpt.blend" if kind == "strands" else "artist-editable.blend"
                )
            path = root / name / kind / filename
            bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
            scene = bpy.context.scene
            if (
                scene.cycles.device != "CPU"
                or scene.cycles.use_denoising
                or locked_objects() != base
            ):
                raise ValueError(
                    f"CPU render or locked facial geometry changed in {path}"
                )
            bad = [
                image.name
                for image in bpy.data.images
                if image.source == "FILE"
                and image.filepath
                and not image.packed_file
                and not Path(bpy.path.abspath(image.filepath)).is_file()
            ]
            if bad:
                raise ValueError(f"Unresolved image references: {bad}")
            receipt["scenes"][f"{name}/{kind}"] = {
                "identical_locked_objects": len(base),
                "device": scene.cycles.device,
                "samples": scene.cycles.samples,
                "filter_width": scene.cycles.filter_width,
                "missing_images": bad,
            }
    (root / "locked-face.json").write_text(json.dumps(receipt, indent=2))
