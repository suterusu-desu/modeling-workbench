"""Native-resolution contour, ghost and coverage overlays in the frozen photograph grid."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d


def _edge(mask, curves):
    edge = np.zeros(mask.shape, np.uint8)
    loops, _ = cv2.findContours(
        mask.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    cv2.drawContours(edge, loops, -1, 255, 1)
    for curve in curves:
        cv2.polylines(edge, [np.rint(curve).astype("i4")], False, 255, 1)
    return edge > 0


def dual(photo, photo_mask, render_mask, photo_curves=(), render_curves=()):
    if photo_mask.shape != render_mask.shape or photo.shape[:2] != photo_mask.shape:
        raise ValueError("Expected the same native pixel grid")
    red = _edge(photo_mask, photo_curves)
    cyan = _edge(render_mask, render_curves)
    out = photo.copy()
    out[red] = [255, 0, 0]
    out[cyan] = [0, 255, 255]
    out[red & cyan] = 255
    return out


def ghost(photo, render):
    if photo.shape != render.shape:
        raise ValueError("Ghost plates cannot resize or refit either image")
    return np.rint(0.5 * photo.astype("f4") + 0.5 * render).astype("u1")


def occupancy(photo, reference, strands, valid):
    """Accept isolated rendered strand coverage in the same pixel grid as the photo delta."""
    if not all(a.shape == photo.shape[:2] for a in (reference, strands, valid)):
        raise ValueError("Coverage grids differ")
    r, s = np.clip(reference, 0, 1), np.clip(strands, 0, 1)
    match = np.minimum(r, s)
    missing = np.maximum(r - s, 0)
    extra = np.maximum(s - r, 0)
    alpha = np.maximum(r, s) * valid
    out = photo.astype(float) * (1 - alpha[..., None])
    out += 255 * np.stack((missing + extra, match, extra), axis=-1) * valid[..., None]
    return out.clip(0, 255).astype("u1")


def jaw_measure(line, outward, resolution_px=2.0):
    """Measure inward concavities on an ordered temple-to-chin trace at two scales.

    Orient the chord's normal toward the exterior. An inward excursion flanked
    by convex bends is a notch. Spatial scale and sagitta are both in native pixels.
    """
    p = np.array(line, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if s[-1] < 24:
        raise ValueError("Jaw trace is too short")
    ticks = np.arange(0, s[-1], 1.0)
    p = np.stack([np.interp(ticks, s, q) for q in p.T], axis=1)
    p = gaussian_filter1d(p, 0.9, axis=0, mode="nearest")
    rows = []
    for w in (6, 18):
        if len(p) <= 2 * w:
            continue
        chord = p[2 * w :] - p[: -2 * w]
        normal = np.stack([-chord[:, 1], chord[:, 0]], axis=1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-9)
        # Pick the exterior side once for this ordered curve. A convex chin
        # can turn past horizontal without switching its inside and outside.
        if np.sum(normal @ outward) < 0:
            normal *= -1
        sag = ((p[w:-w] - (p[2 * w :] + p[: -2 * w]) / 2) * normal).sum(1)
        sign = np.sign(sag[abs(sag) > 0.25])
        rows.append(
            dict(
                half_chord_px=w,
                concave_depth_px=float(max(0, -sag.min())),
                deepest_xy_px=p[w + int(np.argmin(sag))].tolist(),
                curvature_reversals=int(np.count_nonzero(np.diff(sign))),
                pass_gate=bool(sag.min() >= -resolution_px),
            )
        )
    return dict(pass_gate=all(row["pass_gate"] for row in rows), scales=rows)


def publish(
    folder,
    view,
    photo,
    render,
    ref_mask,
    model_mask,
    features,
    boxes,
    *,
    beard=None,
    isolated_strands=None,
    visible_skin=None,
):
    """Publish registered proof plates and lossless, unscaled feature windows."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    contours = dual(
        photo,
        ref_mask,
        model_mask,
        features["photo"].values(),
        features["render"].values(),
    )
    plates = {"contour-overlay": contours, "ghost-overlay": ghost(photo, render)}
    if beard is not None:
        plates["occupancy-overlay"] = occupancy(
            photo, beard, isolated_strands, visible_skin
        )
    for name, data in plates.items():
        im = Image.fromarray(data)
        im.save(folder / f"{view}-{name}.png")
        for region, box in boxes.items():
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= im.width and 0 <= y0 < y1 <= im.height):
                raise ValueError("Native crop outside image")
            im.crop(box).save(folder / f"{view}-{region}-{name}.png")
    return {
        side: jaw_measure(features["render"][side], out)
        for side, out in (
            ("outer-jaw-left", (-1.0, 0.0)),
            ("outer-jaw-right", (1.0, 0.0)),
        )
        if side in features["render"]
    }
