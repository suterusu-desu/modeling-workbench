"""Render matched native CPU views, including an independent same-seed control repeat."""

import json

from ..trials import fingerprint
from .pipeline import blender_call
from .studio import VIEWS


def render_comparisons(path, root, cfg, threads):
    roles = {l["role"] for l in cfg["layers"]}
    kinds = (["cards"] if "cards" in roles else []) + (
        ["strands"] if "strands" in roles or "cards" not in roles else []
    )
    pairs = [
        (root / "imported.blend", "approved/"),
        (root / "artist-editable.blend", ""),
    ]
    cameras = fingerprint(cfg["cameras"])
    for scene, prefix in pairs:
        scene_hash = fingerprint(scene)

        def render(kind, views, box, samples, folder):
            target = root / folder
            target.mkdir(exist_ok=True, parents=True)
            receipt = target / "render.json"
            if receipt.is_file():
                rec = json.loads(receipt.read_text())
                expected = {
                    "scene_sha256": scene_hash,
                    "cameras_sha256": cameras,
                    "box": box,
                    "samples": samples,
                    "device": "CPU",
                    "seed": cfg.get("seed", 41),
                    "filter_width": cfg.get("filter_width", 0.75),
                    "denoising": False,
                }
                if (
                    all(rec.get(k) == v for k, v in expected.items())
                    and set(rec["views"]) == set(views)
                    and all(
                        (target / (k + ".png")).is_file()
                        and fingerprint(target / (k + ".png")) == v
                        for k, v in rec["views"].items()
                    )
                ):
                    return
            print("CPU Cycles", folder, flush=True)
            blender_call(
                "asset_scene",
                "render",
                [path, kind, views, box, samples, folder],
                scene=scene,
                threads=threads,
                timeout=max(1500, len(views) * 750),
                progress=target,
            )

        for kind in kinds:
            render(kind, VIEWS, None, cfg["samples"], prefix + kind)
            if not prefix and cfg.get("macro_box"):
                render(
                    kind,
                    ["front"],
                    cfg["macro_box"],
                    cfg.get("macro_samples", 256),
                    "detail/" + kind,
                )
        if "cards" in roles and cfg.get("probe_box"):
            if prefix:
                render(
                    "cards", ["front"], cfg["probe_box"], cfg["samples"], "optics/stock"
                )
                render(
                    "cards",
                    ["front"],
                    cfg["probe_box"],
                    cfg["samples"],
                    "optics/repeat",
                )
                if "strands" in roles:
                    render(
                        "strands",
                        ["front"],
                        cfg["probe_box"],
                        cfg["samples"],
                        "optics/paired",
                    )
            else:
                render(
                    "cards", ["front"], cfg["probe_box"], cfg["samples"], "optics/final"
                )
