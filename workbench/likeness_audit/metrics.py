"""Matched-camera measurements on native pixels, using the reference mask as denominator."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from ..hair_author.fields import gabor_field

REGIONS = {
    "eyes_brows": [70, 105, 107, 336, 334, 300, 33, 133, 362, 263, 145, 374],
    "cheeks_nose_under_eye": [116, 123, 50, 101, 2, 330, 280, 352, 345, 111, 340],
    "jaw_mouth_chin": [61, 291, 172, 397, 152, 148, 377],
}


def crop_bounds(points, shape, padding):
    xy = np.asarray(points)
    lo = np.maximum(0, np.floor(xy.min(0) - padding).astype(int))
    hi = np.minimum(
        np.asarray(shape[:2][::-1]), np.ceil(xy.max(0) + padding + 1).astype(int)
    )
    if np.any(hi <= lo):
        raise ValueError("Empty reference region")
    return [*lo.tolist(), *hi.tolist()]


def cut(im, box):
    x, y, r, b = box
    return np.ascontiguousarray(im[y:b, x:r])


def line_distance(a, b):
    """Symmetric native-pixel distances after arclength sampling."""

    def sample(line):
        line = np.asarray(line, float)
        s = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
        t = np.linspace(0, s[-1], max(2, int(s[-1]) + 1))
        return np.column_stack([np.interp(t, s, p) for p in line.T])

    a, b = sample(a), sample(b)
    d = np.r_[cKDTree(a).query(b)[0], cKDTree(b).query(a)[0]]
    return dict(median_px=float(np.median(d)), p95_px=float(np.quantile(d, 0.95)))


def hairline(mask, eyes):
    """First sustained dark-hair boundary above the brow along forehead columns."""
    eyes = np.asarray(eyes)
    l, r = eyes[np.argsort(eyes[:, 0])]
    span = np.linalg.norm(r - l)
    points = []
    for x in np.linspace(l[0], r[0], 72):
        x = int(x)
        y = int(np.interp(x, [l[0], r[0]], [l[1], r[1]]) - 0.22 * span)
        ids = np.flatnonzero(mask[: max(0, y), x])
        if len(ids):
            points.append([x, int(ids[-1])])
    return points


def optical(rgb, mask):
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    high = y - cv2.GaussianBlur(y, (0, 0), 2.2)
    return float(np.diff(np.percentile(high[mask], [10, 90]))[0])


def hair_metrics(reference, render, target, matte, width):
    if (
        target.shape != matte.shape
        or target.shape != reference.shape[:2]
        or reference.shape != render.shape
    ):
        raise ValueError("Images and masks must share one native camera grid")
    dt = distance_transform_edt(target)
    interior = dt > max(3, width * 0.008)
    if not interior.any() or not matte.any():
        raise ValueError("Empty hair or hair interior")

    # Explicit color criterion in display sRGB. Exclude empty background via
    # chroma; retain reddish thin-shaft transmission, visible in real portraits.
    def skin(rgb):
        c = rgb.astype(float)
        r, g, b = c.transpose(2, 0, 1)
        return (r > 65) & (r - g > 13) & (g - b > 5) & (r > b * 1.17)

    common = interior & (distance_transform_edt(matte) > 3)
    if common.sum() < 1024:
        raise ValueError("Insufficient overlapping hair for native texture comparison")
    a, ca = gabor_field(reference, common, width)
    b, cb = gabor_field(render, common, width)
    w = np.sqrt(ca * cb) * common
    flow = float(
        np.rad2deg(
            np.sum(w * abs(np.arctan2(np.sin(2 * (a - b)), np.cos(2 * (a - b)))))
            / max(1e-9, w.sum())
        )
        * 0.5
    )
    # Pick disjoint patches by depth inside reference hair, using no candidate
    # information for placement. This also scores missing locks in the crop.
    choices = dt.copy()
    patches = []
    size = max(48, round(width * 0.125))
    half = size // 2
    yy, xx = np.ogrid[: dt.shape[0], : dt.shape[1]]
    for _ in range(5):
        y, x = np.unravel_index(np.argmax(choices), choices.shape)
        if choices[y, x] < half * 0.6:
            break
        box = crop_bounds(
            [[x - half, y - half], [x + half, y + half]], reference.shape, 0
        )
        sub = cut(interior, box)
        pa = optical(cut(reference, box), sub)
        pb = optical(cut(render, box), sub)
        patches.append(dict(box=box, reference_contrast=pa, render_contrast=pb))
        choices[(xx - x) ** 2 + (yy - y) ** 2 < (size * 1.45) ** 2] = 0
    src = np.array([x["reference_contrast"] for x in patches])
    dst = np.array([x["render_contrast"] for x in patches])
    return dict(
        iou=float((target & matte).sum() / (target | matte).sum()),
        interior_pixels=int(interior.sum()),
        exposed_scalp_fraction=float(skin(render)[interior].mean()),
        source_skin_fraction=float(skin(reference)[interior].mean()),
        gabor_error_deg=flow,
        patches=patches,
        contrast_ratio=float(np.median(dst) / max(0.01, np.median(src))),
        reference_contrast_floor=float(np.quantile(src, 0.25)),
        render_contrast=float(np.median(dst)),
    )
