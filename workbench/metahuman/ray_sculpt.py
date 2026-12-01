"""Fit native Character handles to labelled pixels in frozen orthographic cameras."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares

from ..tripo_workflow import packs


def camera(spec, calibrated):
    yaw, pitch = np.radians(spec["angles"])
    forward = np.array(
        [np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)]
    )
    right = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    # UE editable positions are centimetres with +Y anterior; FBX cameras use metres and -Y.
    return (
        np.stack([right, -np.cross(forward, right)])
        * [0.01, -0.01, 0.01]
        * calibrated["px_per_m"]
    ), np.array(calibrated["translation_px"])


def landmarks_plate(root, indices):
    root = Path(root)
    base = packs.read(root / "inspect-ue.json")
    spec = packs.read(root / "sculpt-photography.json")
    calibrated = packs.read(root / "photography-inspect/cameras.json")
    for name, view in spec["views"].items():
        matrix, offset = camera(view, calibrated[name])
        image = Image.open(view["photo"]).convert("RGB")
        draw = ImageDraw.Draw(image)
        for i in indices:
            xyz = base["landmarks"][i]
            if (name == "left" and xyz[0] < -0.5) or (name == "right" and xyz[0] > 0.5):
                continue
            x, y = np.rint(matrix @ xyz + offset).astype(int)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline="aqua")
            draw.text(
                (x + 2, y - 13),
                str(i),
                fill="yellow",
                stroke_width=1,
                stroke_fill="black",
            )
        image.save(root / "photography-inspect" / (name + "-handles.png"))


def solve(root):
    root = Path(root)
    base = packs.read(root / "inspect-ue.json")
    spec = packs.read(root / "sculpt-photography.json")["views"]
    calibrated = packs.read(root / "photography-inspect/cameras.json")
    request = packs.read(root / "ray-observations.json")
    result, rows = [], []
    for handle in request["handles"]:
        i = handle["index"]
        seed = np.asarray(base["landmarks"][i])
        mats, rhs = [], []
        for name, point in handle["pixels"].items():
            matrix, offset = camera(spec[name], calibrated[name])
            mats.append(matrix)
            rhs.append(np.asarray(point) - offset - matrix @ seed)
        if len(mats) < 2:
            raise ValueError(f"Handle {i} lacks independent rays")
        design = np.vstack(mats)
        if np.linalg.matrix_rank(design) < 3:
            raise ValueError(f"Handle {i} lacks independent rays")
        # Solve displacement in mm. Bounds encode the art brief and forbid unrelated axis drift.
        design = design / 10
        delta = least_squares(
            lambda d, matrix, target: matrix @ d - target,
            np.clip(np.zeros(3), *handle["bounds_mm"]),
            args=(design, np.concatenate(rhs)),
            bounds=handle["bounds_mm"],
            loss="soft_l1",
            f_scale=2.0,
        ).x
        solution = seed + delta / 10
        errors = {}
        for (name, point), m, residual in zip(
            handle["pixels"].items(), mats, rhs, strict=True
        ):
            errors[name] = {
                "observed": point,
                "before_px": float(np.linalg.norm(residual)),
                "after_px": float(np.linalg.norm(m @ delta / 10 - residual)),
            }
        rows.append(
            {
                "index": i,
                "delta_mm": delta.tolist(),
                "observations": errors,
                "ray_condition": float(np.linalg.cond(design)),
            }
        )
        result.append(
            {"index": i, "target_cm": solution.tolist(), "region": handle["region"]}
        )
    packs.write(
        root / "sculpt-targets.json", {"asset": base["asset"], "targets": result}
    )
    packs.write(root / "ray-fit.json", {"handles": rows})
