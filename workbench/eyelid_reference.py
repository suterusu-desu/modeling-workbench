"""Register a photographed upper lid to a measured aperture in a neutral plate."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates


def _feather(distance):
    t = np.clip(distance, 0, 1)
    return t * t * (3 - 2 * t)


def transfer(neutral, donor, samples, *, closure, height, corner_feather):
    """Samples hold x, neutral upper/lower y and donor upper y in native pixels.

    All samples use the neutral camera. Positive y points down the portrait.
    Only the upper-lid strip is transferred. The exposed globe and stationary
    features come directly from the neutral exposure.
    """
    neutral, donor = np.asarray(neutral), np.asarray(donor)
    if neutral.shape != donor.shape or neutral.ndim != 3 or neutral.shape[2] != 3:
        raise ValueError("Expected equal-size RGB reference plates")
    marks = np.asarray(samples, dtype=float)
    if marks.ndim != 2 or marks.shape[1] != 4 or len(marks) < 3:
        raise ValueError("Expected at least three ordered lid samples")
    if not np.isfinite(marks).all() or np.any(np.diff(marks[:, 0]) <= 0):
        raise ValueError("Expected finite lid samples in increasing x order")
    if np.any(marks[:, 2] < marks[:, 1]) or not 0 <= closure <= 1:
        raise ValueError("Invalid lid aperture or closure")
    if not height > 1 or not corner_feather > 0:
        raise ValueError("Invalid transfer support")
    h, w = neutral.shape[:2]
    if (
        np.any(marks[:, 1:] < 0)
        or np.any(marks[:, 1:] >= h)
        or marks[0, 0] < 0
        or marks[-1, 0] >= w
    ):
        raise ValueError("Lid samples outside plate")
    xs = np.arange(int(np.ceil(marks[0, 0])), int(np.floor(marks[-1, 0])) + 1)
    upper, lower, donor_edge = PchipInterpolator(marks[:, 0], marks[:, 1:], axis=0)(
        xs
    ).T
    target = upper + closure * np.maximum(lower - upper, 0)
    ys = np.arange(
        max(0, int(np.floor(target.min() - height))),
        min(h, int(np.ceil(target.max() + 2))),
    )
    y, x = np.meshgrid(ys, xs, indexing="ij")
    depth = target - y
    weight = _feather((depth + 0.8) / 1.6) * _feather((height - depth) / (0.5 * height))
    weight *= _feather(np.minimum(x - marks[0, 0], marks[-1, 0] - x) / corner_feather)
    source_y = y + (donor_edge - target) * _feather(1 - depth / height)
    color = np.stack(
        [
            map_coordinates(
                donor[:, :, c].astype(float), [source_y, x], order=1, mode="nearest"
            )
            for c in range(3)
        ],
        axis=-1,
    )
    out = neutral.copy()
    patch = neutral[y, x]
    out[y, x] = np.rint(patch + weight[..., None] * (color - patch)).astype(
        neutral.dtype
    )
    return out
