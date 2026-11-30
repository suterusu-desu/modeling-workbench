"""Publish verified input bundles for direct Studio Agentic Canvas operation."""

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from . import qa
from .packs import CARDINALS, area, pack, read, sha, workfile, write


def recipes(slot, cards):
    tripo = {
        "interface": "Tripo Studio Canvas",
        "model": "H3.5 Preview",
        "geometry_quality": "Ultra",
        "topology": "Triangle",
        "face_target": 5000000,
        "texture_model": "v3.5",
        "texture_resolution": "8K",
        "texture_quality": "Extreme",
        "pbr": True,
        "remove_lighting": True,
        "part_segmentation": "v2" if slot == "head-haired" else "off",
        "download": "Untouched native GLB with PBR",
    }
    hy = {
        "interface": "Hy3D 3.6 Studio or fal",
        "endpoint_id": "hunyuan-3d/v3.6/image-to-3d",
        "local_upload_slots": {
            "image_url": "front.png",
            "view_images": [
                {"view": v, "image_url": v + ".png"} for v in cards if v != "front"
            ],
        },
        "settings": {
            "generate_type": "Normal",
            "face_count": 2000000,
            "face_strict_mode": False,
            "enable_pbr": True,
            "texture_resolution": "8k",
            "texture_format": "png",
            "seamless_texture": False,
            "bake_lighting": False,
            "ao_strength": 0,
        },
    }
    return {
        "tripo-h3.5-" + str(len(cards)) + "view": tripo,
        **({"hy3d-3.6": hy} if len(cards) == 4 else {}),
    }


def publish(root, slot):
    folder = pack(root, slot)
    parent = workfile(area(root), "studio-upload")
    parent.mkdir(exist_ok=True)
    targets = []
    with FileLock(str(folder / ".record.lock"), timeout=30):
        report = qa.run(root, slot)
        if not report["passed"]:
            raise ValueError(
                "Handoff held: "
                + ", ".join(
                    report["metric_errors"] or ["hash-bound visual inspection required"]
                )
            )
        norm = read(folder / "normalization.json")
        variants = [(slot, CARDINALS)]
        if slot == "head-clean":
            variants.append((slot + "-3view", ("front", "right", "back")))
        for name, cards in variants:
            target = workfile(parent, name)
            recipe = {
                "format": "studio-handoff/2",
                "slot": slot,
                "views": list(cards),
                "files": {n + ".png": report["normalized_sha256"][n] for n in cards},
                "qa_sha256": sha(folder / "qa.json"),
                "originals": read(folder / "pack.json")["originals"],
                "native_sha256": {n: norm["views"][n]["raw_sha256"] for n in cards},
                "providers": recipes(slot, cards),
            }
            with TemporaryDirectory(dir=parent) as d:
                staging = Path(d) / "bundle"
                staging.mkdir()
                for n in cards:
                    dest = staging / (n + ".png")
                    shutil.copyfile(workfile(folder, "normalized/" + dest.name), dest)
                    if sha(dest) != recipe["files"][dest.name]:
                        raise ValueError("Image changed during bundle publication")
                write(staging / "recipe.json", recipe)
                if target.exists():
                    old = read(target / "recipe.json")
                    expected = set(old["files"]) | {"recipe.json"}
                    if {i.name for i in target.iterdir()} != expected:
                        raise ValueError("Existing handoff has extra files")
                    if old == recipe and all(
                        sha(target / n) == h for n, h in recipe["files"].items()
                    ):
                        targets.append(str(target))
                        continue
                    backup = Path(d) / "previous"
                    os.replace(target, backup)
                    try:
                        os.replace(staging, target)
                    except OSError:
                        os.replace(backup, target)
                        raise
                else:
                    os.replace(staging, target)
            targets.append(str(target))
    return targets
