"""Compare two reopened native grooms with exact per-fibre material identity."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from ..strand_lss import json_file
from ..trials import fingerprint
from .registration import photo_mask
from .review import read, rgba_over_gray, strip


def publish(control, candidate, recipe):
    control, candidate = Path(control), Path(candidate)
    cfg, boxes = read(candidate / "proof-plan.json"), read(recipe)["patches"]
    frozen = read(candidate / "frozen-materials.json")
    if frozen["previous_bound_sha256"] != fingerprint(control / "bound.npz"):
        raise ValueError("The geometry change does not name this material control")
    out = candidate / "last-edit"
    out.mkdir(exist_ok=True)
    views = read(cfg["camera_file"])
    result = {
        "stable_optical_classes": frozen["each_physical_class_exact"],
        "views": {},
        "macro_boxes": boxes,
        "physical_shafts": {},
    }
    with np.load(control / "bound.npz") as a, np.load(candidate / "bound.npz") as b:
        for g in ("Undercoat", "DampRibbons", "Heroes"):
            xyz = a[g]
            z = b[g]
            for k in (
                "_radius",
                "_mat",
                "_optical",
                "_pigment",
                "_roughness",
                "_strand_id",
                "_lock",
                "_host",
                "_bind",
            ):
                if not np.array_equal(a[g + k], b[g + k]):
                    raise ValueError(
                        "Non-coordinate physical feature changed: " + g + k
                    )
            mask = (xyz != z).any(axis=(1, 2))
            result["physical_shafts"][g] = {
                "changed_rows": int(mask.sum()),
                "total": len(z),
                "all_roots_exact": np.array_equal(xyz[:, 0], z[:, 0]),
            }
    for view, cam in views.items():
        photos, _ = photo_mask(Path(cfg["haired"]) / (view + ".png"))
        ims = []
        mattes = []
        for item in (control, candidate):
            edition = read(item / "lss-proof.json")["native_sha256"]
            for stage in ("renders", "matte"):
                f = item / stage / (view + ".png")
                r = read(f.with_suffix(".json"))
                if (
                    r["blend_sha256"] != edition
                    or r["image_sha256"] != fingerprint(f)
                    or r["camera"] != cam
                    or r["samples"] != 384
                    or r["filter_width"] != 0.75
                    or r["denoised"]
                    or r["device"] != "CPU"
                ):
                    raise ValueError("Unmatched native camera or proof " + str(f))
                original = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
                if stage == "renders":
                    ims.append(rgba_over_gray(original))
                else:
                    mattes.append(original[..., 3])
        delta = cv2.absdiff(*ims)
        alpha = cv2.absdiff(*mattes)
        result["views"][view] = {
            "beauty_mean_absolute_change": float(delta.mean()),
            "beauty_pixels_any_channel_over_3": int((delta.max(axis=2) > 3).sum()),
            "matte_mean_absolute_change": float(alpha.mean()),
            "matte_pixels_over_3": int((alpha > 3).sum()),
        }
        for name, bounds in boxes.items():
            if bounds["view"] != view:
                continue
            x, y, r, b = bounds["box"]
            frames = [
                (title, img[y:b, x:r])
                for title, img in (
                    ("Roll-02", photos),
                    ("Earlier geometry", ims[0]),
                    ("Revised geometry", ims[1]),
                    ("4x geometric delta", cv2.convertScaleAbs(delta, alpha=4)),
                )
            ]
            strip(out / (name + "-macro.png"), frames)
    json_file(out / "paired.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "recipe"):
        p.add_argument("--" + name, required=True)
    publish(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
