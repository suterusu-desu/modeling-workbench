"""Budget projected shaft opacity against the photographed facial hair."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from ..hair_author.projection import project
from ..tripo_workflow import packs


def budget(root, groups, rng):
    """Estimate optical depth from projected area before qualifying the individual shafts."""
    cfg = packs.read(root / "case.json")
    pack = Path(cfg["pack"])
    cams = packs.read(root / "studio-cameras.json")
    keys = ("Moustache", "Goatee", "JawStubble", "Sideburns")
    score = {k: np.zeros(len(groups[k][0])) for k in keys}
    votes = {k: np.zeros_like(score[k]) for k in keys}
    for v in ("front", "left", "right"):
        cam = cams[v]
        size = np.array(cam["size"])
        raw = np.asarray(
            Image.open(pack / "normalized" / (v + ".png")).convert("L"), "f4"
        )
        clean = np.asarray(
            Image.open(root / "fields" / (v + "-clean.png")).convert("L"), "f4"
        )
        target = -np.log(np.clip((raw - 21) / np.maximum(clean - 21, 1), 0.09, 1))
        target = cv2.GaussianBlur(target, (0, 0), 2.6)
        mass = np.zeros_like(raw)
        loc = {}
        for k in keys:
            line, r, _, _ = groups[k]
            uv = project(cam, line)
            mid = (uv[:, 1:] + uv[:, :-1]) * 0.5
            px = mid.round().astype(int).clip(0, size - 1)
            x, y = px.transpose(2, 0, 1)
            area = (
                np.linalg.norm(np.diff(uv, axis=1), axis=2)
                * (r[:, 1:] + r[:, :-1])
                * cam["pixel_scale_per_m"]
            )
            np.add.at(mass, (y, x), area)
            loc[k] = (x, y)
        mass = cv2.GaussianBlur(mass, (0, 0), 2.6)
        ratio = np.clip(target / np.maximum(0.12, mass), 0.06, 1)
        for k in keys:
            x, y = loc[k]
            p = groups[k][0][:, 0]
            if v == "front":
                w = np.clip((p[:, 0] - 0.025) / 0.055, 0.015, 1)
            else:
                w = (
                    np.clip(
                        (p[:, 1] * (1 if v == "left" else -1) - 0.018) / 0.053, 0, 1
                    )
                    ** 2
                )
            score[k] += np.average(ratio[y, x], axis=1) * w
            votes[k] += w
    report = {}
    for k in keys:
        lines, r, h, b = groups[k]
        frac = np.clip(score[k] / np.maximum(votes[k], 1e-6), 0, 1)
        radius_scale = 0.68 + 0.32 * np.sqrt(frac)
        fraction = np.clip(frac / radius_scale, 0.20, 1)
        if k in ("Moustache", "Goatee"):
            # Preserve dense follicles and vary calibre under the photographed
            # optical budget. Thickening every surviving shaft makes an ink band.
            fraction = 0.82 + 0.18 * frac
            radius_scale = np.clip(frac / fraction, 0.39, 1)
        if cfg.get("polish_profile") == "damp-sweep":
            if k == "Moustache":
                radius_scale = np.maximum(radius_scale, 0.57)
            if k == "Goatee":
                with np.load(Path(cfg["floor"]) / "scan-landmarks.npz") as lm:
                    lip = np.concatenate([lm["crv_lip_lower_outer_" + s] for s in "lr"])
                from .finalist_bristles import contour_height

                y, z = lines[:, 0, 1], lines[:, 0, 2]
                depth = contour_height(lip, y) - z
                soul = np.exp(-((y / 0.010) ** 2) - ((depth - 0.006) / 0.005) ** 2)
                radius_scale = np.maximum(radius_scale, 0.39 + 0.56 * soul)
            if k == "JawStubble":
                fraction = np.maximum(fraction, 0.41)
        take = rng.random(len(h)) < fraction
        groups[k] = (lines[take], (r * radius_scale[:, None])[take], h[take], b[take])
        report[k] = dict(
            input=len(h),
            retained=int(take.sum()),
            median_coverage_ratio=float(np.median(frac)),
        )
    packs.write(root / "facial-hair/optical-support.json", report)
