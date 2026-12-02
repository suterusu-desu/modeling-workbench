"""Measure registered bright-ridge position and axial direction in native optical A/B crops."""

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..strand_lss import json_file
from .review import read, rgba_over_gray, strip


def luminous_ridges(image, mask, prominence=3.0, scale=1.25):
    """Non-maximal bright ridges with bilateral flanks, counted once across their width."""
    l = np.asarray(image, np.float32)
    if l.ndim != 2 or l.shape != mask.shape:
        raise ValueError(
            "The luminance image and shared mask must have equal raster dimensions"
        )
    smooth = ndimage.gaussian_filter(l, 0.65)
    hxx = ndimage.gaussian_filter(l, scale, order=(0, 2))
    hyy = ndimage.gaussian_filter(l, scale, order=(2, 0))
    hxy = ndimage.gaussian_filter(l, scale, order=(1, 1))
    middle = (hxx + hyy) * 0.5
    gap = np.sqrt((hxx - hyy) ** 2 * 0.25 + hxy**2)
    along, across = middle + gap, middle - gap
    angle = 0.5 * np.arctan2(2 * hxy, hxx - hyy)
    nx, ny = -np.sin(angle), np.cos(angle)
    y, x = np.indices(l.shape, dtype=np.float32)

    def sample(a, offset):
        return cv2.remap(
            a,
            (x + offset * nx).astype("f4"),
            (y + offset * ny).astype("f4"),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    response = np.maximum(-across - 0.4 * np.abs(along), 0) * scale**2
    thin = (response >= sample(response, 1.05)) & (response > sample(response, -1.05))
    # An actual bright shoulder has darker neighbouring locks on both sides.
    lift = np.minimum(smooth - sample(smooth, 2.8), smooth - sample(smooth, -2.8))
    yx = np.column_stack(
        np.nonzero(
            mask & (along > across) & (response >= 0.85) & thin & (lift >= prominence)
        )
    )
    if not len(yx):
        return np.empty((0, 2)), np.empty(0), np.empty(0)
    yy, xx = yx.T
    return yx[:, ::-1].astype(float), angle[yy, xx], lift[yy, xx]


def directional_matches(source, other, distance=3.0, angular=25.0):
    """A reference glint matches if a nearby candidate glint has the same unoriented axis."""
    p, a, _ = source
    q, b, _ = other
    mask = np.zeros(len(p), bool)
    errors = np.full(len(p), np.nan)
    if not len(q) or not len(p):
        return mask, errors
    k = min(12, len(q))
    d, idx = cKDTree(q).query(p, k=k, distance_upper_bound=distance)
    if k == 1:
        d, idx = d[:, None], idx[:, None]
    valid = d <= distance
    angle = np.rad2deg(
        np.arccos(
            np.abs(np.cos(a[:, None] - b[np.minimum(idx, len(b) - 1)])).clip(0, 1)
        )
    )
    admissible = valid & (angle <= angular)
    mask = admissible.any(axis=1)
    best = angle + 4 * d
    selected = np.argmin(np.where(admissible, best, np.inf), axis=1)
    errors[mask] = angle[np.flatnonzero(mask), selected[mask]]
    return mask, errors


def evaluate(folder):
    from .registration import photo_mask

    folder = Path(folder)
    plan = read(folder / "proof-plan.json")
    measured = read(folder / "scores.json")
    scores = {}
    for crop, patch in plan["patches"].items():
        v = patch["view"]
        x, y, r, b = patch["box"]
        full, photo_hair = photo_mask(Path(plan["haired"]) / (v + ".png"))
        opacity = cv2.imread(
            str(Path(plan["source"]) / "matte" / (v + ".png")), cv2.IMREAD_UNCHANGED
        )[:, :, 3]
        common = cv2.erode(
            (photo_hair & (opacity >= 128)).astype("u1"),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        ).astype(bool)
        mask = (common & (opacity >= 204))[y:b, x:r].copy()
        mask[:6] = mask[-6:] = False
        mask[:, :6] = mask[:, -6:] = False
        shots = {"reference": full[y:b, x:r]}
        for m in measured:
            path = folder / "optical-crops" / (crop + "-" + m + ".png")
            shots[m] = rgba_over_gray(cv2.imread(str(path), cv2.IMREAD_UNCHANGED))
        gray = {
            m: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype("f4")
            for m, im in shots.items()
        }
        sd = {}
        for threshold in (3.0, 6.0):
            fields = {m: luminous_ridges(im, mask, threshold) for m, im in gray.items()}
            ref = fields["reference"]
            result = {
                "reference_ridge_samples": len(ref[0]),
                "reference_median_prominence": float(np.median(ref[2]))
                if len(ref[2])
                else None,
                "arms": {},
            }
            plates = [("Photo", shots["reference"])]
            for m in measured:
                mine = fields[m]
                true, err = directional_matches(ref, mine)
                found, _ = directional_matches(mine, ref)
                recall = true.mean() if len(true) else 0.0
                precision = found.mean() if len(found) else 0.0
                result["arms"][m] = {
                    "ridge_samples": len(mine[0]),
                    "median_prominence": float(np.median(mine[2]))
                    if len(mine[2])
                    else None,
                    "same_axis_recall": float(recall),
                    "same_axis_precision": float(precision),
                    "same_axis_f1": float(
                        2 * recall * precision / max(recall + precision, 1e-10)
                    ),
                    "median_axis_error_on_hits_deg": float(np.nanmedian(err))
                    if true.any()
                    else None,
                }
                pix = (np.repeat((gray[m] * 0.45)[:, :, None], 3, axis=2)).astype("u1")
                if len(mine[0]):
                    q = mine[0][~found].astype(int)
                    pix[q[:, 1], q[:, 0]] = (187, 55, 207)
                if len(ref[0]):
                    miss = ref[0][~true].astype(int)
                    pix[miss[:, 1], miss[:, 0]] = (62, 72, 232)
                    ok = ref[0][true].astype(int)
                    pix[ok[:, 1], ok[:, 0]] = (82, 192, 82)
                plates.append((m + " ridge match", pix))
            if threshold == 6.0:
                strip(folder / (crop + "-directional.png"), plates)
            sd[str(threshold)] = result
        scores[crop] = sd
    document = {
        "brightness_space": "8-bit native display luminance",
        "gaussian_hessian_scale_px": 1.25,
        "two_bilateral_flanks_offset_px": 2.8,
        "matching_distance_max_px": 3.0,
        "axial_error_max_deg": 25.0,
        "minimum_bilateral_prominence_levels": [3, 6],
        "patches": scores,
    }
    json_file(folder / "directional-glints.json", document)
    return document
