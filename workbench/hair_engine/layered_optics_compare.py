# SPDX-License-Identifier: MIT
"""Compare native hair closures on the same visible physical shafts at original pixel scale."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..strand_lss import json_file
from ..trials import fingerprint
from .canopy_review import open_rgb, sample_texture, triptych
from .layered_optics import MODELS
from .registration import photo_mask


def signals(rgb, mask):
    texel = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4")
    slow = cv2.GaussianBlur(texel, (0, 0), 2.4)
    residual = texel - slow
    _, axial, energy = sample_texture(rgb)
    useful = mask & (energy > 0.002)
    contrast = float(
        np.quantile(residual[mask], 0.90) - np.quantile(residual[mask], 0.10)
    )
    return {
        "luma_q10_q50_q90_q99": np.quantile(texel[mask], [0.1, 0.5, 0.9, 0.99])
        .round(2)
        .tolist(),
        "local_contrast_q90_minus_q10": round(contrast, 3),
        "median_directional_coherence": round(
            float(np.median(axial[useful] / np.maximum(energy[useful], 1e-8))), 4
        )
        if useful.any()
        else None,
        "directional_support_pixels": int(useful.sum()),
    }


def compare(root, choice=None, observation=None):
    root = Path(root)
    recipe = json.loads((root / "review-recipe.json").read_text())
    cfg = json.loads((root / "case.json").read_text())
    dest = root / "optics"
    result = {
        "selected": choice,
        "visual_observation": observation,
        "sampling": "384 raw samples, fixed seed 707, CPU, THICK_LINEAR, same geometry. Opaque common scalp interior >= 80%; full target RGB L1 also includes visible shape errors.",
        "regions": {},
    }
    for view, regions in recipe["regions"].items():
        for name, box in regions.items():
            if name not in ("part-and-fringe", "right-temple"):
                continue
            l, t, r, b = box
            photo = Path(cfg["haired"]) / (view + ".png")
            reference = open_rgb(photo)[t:b, l:r]
            _, target = photo_mask(photo)
            target = target[t:b, l:r]
            native = {
                m: open_rgb(dest / (m.lower() + "-" + name + ".png")) for m in MODELS
            }
            actors = {}
            reference_settings = None
            for model in MODELS:
                image = dest / (model.lower() + "-" + name + ".png")
                row = json.loads(image.with_suffix(".json").read_text())
                fixed = {
                    k: row[k]
                    for k in (
                        "view",
                        "box",
                        "camera",
                        "samples",
                        "seed",
                        "filter_width",
                        "denoised",
                        "device",
                        "shape",
                        "blend_sha256",
                    )
                }
                if (
                    row["image_sha256"] != fingerprint(image)
                    or row["samples"] != 384
                    or row["device"] != "CPU"
                    or row["filter_width"] != 0.75
                    or row["denoised"]
                    or row["seed"] != 707
                    or row["shape"] != "THICK_LINEAR"
                    or row["shader"]["model"] != model
                    or row["box"] != box
                    or row["view"] != view
                ):
                    raise ValueError(
                        "A/B native capture contract differs in " + str(image)
                    )
                if reference_settings is not None and fixed != reference_settings:
                    raise ValueError(
                        "A/B native captures differ in more than their closure"
                    )
                reference_settings = fixed
                actors[model] = row["shader"]["parameters"]
            mpath = dest / ("matte-" + name + ".png")
            matte = json.loads(mpath.with_suffix(".json").read_text())
            if (
                matte["blend_sha256"] != reference_settings["blend_sha256"]
                or matte["image_sha256"] != fingerprint(mpath)
                or matte["camera"] != reference_settings["camera"]
                or matte["box"] != box
            ):
                raise ValueError("Hair matte does not belong to the A/B scene")
            with Image.open(mpath) as im:
                alpha = np.array(im.convert("RGBA"))[..., 3]
            if (
                any(im.shape != reference.shape for im in native.values())
                or alpha.shape != target.shape
            ):
                raise ValueError(
                    "Native crop dimensions differ from the original photograph"
                )
            common = cv2.erode(target.astype("u1"), np.ones((5, 5), "u1")).astype(
                bool
            ) & (alpha >= 204)
            if not common.any():
                raise ValueError(
                    "No common opaque hair available for the shader comparison"
                )
            rows = {"target": signals(reference, common)}
            for m, rgb in native.items():
                d = cv2.absdiff(reference, rgb)
                rows[m] = {
                    **signals(rgb, common),
                    "rgb_l1_common": round(float(d[common].mean()), 3),
                    "rgb_l1_all_photo_hair": round(float(d[target].mean()), 3),
                }
            board = triptych(
                [reference, *native.values()],
                ["Original reference", "Native Chiang", "Native Huang"],
            )
            board.save(dest / (name + "-comparison.png"))
            result["regions"][name] = {
                "common_hair_pixels": int(common.sum()),
                "photo_hair_pixels": int(target.sum()),
                "cameras_and_geometry_identical": True,
                "metrics": rows,
                "native_parameters": actors,
                "native_l1_between_models": float(
                    cv2.absdiff(*native.values())[common].mean()
                ),
            }
    json_file(root / "optics-ab.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--choice", choices=MODELS)
    parser.add_argument("--observation")
    args = parser.parse_args()
    compare(args.root, args.choice, args.observation)
