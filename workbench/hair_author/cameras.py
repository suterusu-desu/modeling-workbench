"""Orthographic registration in native photograph coordinates (image y runs down)."""

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage, optimize

FIT = ("face", "left", "right", "back")
AUX = ("front",)
HELD = ("front-left", "front-right", "back-three-quarter")
YAW = {
    "face": 0,
    "front": 0,
    "left": 90,
    "right": -90,
    "back": 180,
    "front-left": 45,
    "front-right": -45,
    "back-three-quarter": 135,
}


def load_photo(path):
    return np.asarray(Image.open(Path(path)).convert("RGB"))


def head_window(rgb):
    """Locate the first silhouette on the common studio backdrop, in source pixels."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    side = max(3, w // 40)
    bg = np.median(np.concatenate([lab[:, :side], lab[:, -side:]], axis=1), axis=1)
    bg = ndimage.median_filter(bg, size=(max(3, h // 30), 1))
    fg = np.linalg.norm(lab - bg[:, None, :], axis=2) > 14
    fg = ndimage.binary_closing(fg, iterations=max(1, w // 800))
    labels, n = ndimage.label(fg)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    if not n or counts.max() < h:
        raise ValueError("No foreground component on the studio backdrop")
    fg = labels == counts.argmax()
    yy = np.flatnonzero(fg.sum(1) > max(8, w // 70))
    top, bottom = yy[[0, -1]]
    rows = np.arange(h)
    left = np.argmax(fg, axis=1)
    right = w - 1 - np.argmax(fg[:, ::-1], axis=1)
    span = np.where(fg.any(1), right - left, 0)
    portrait = span[int(top + 0.065 * (bottom - top))] > 0.22 * w
    end = int(top + (0.56 if portrait else 0.095) * (bottom - top))
    head_width = float(np.quantile(span[top : end + 1], 0.92))
    centers = (right + left) / 2
    ok = (rows >= top) & (rows <= end) & (span > head_width * 0.75)
    center = float(np.median(centers[ok]))
    box = [
        max(0, int(center - head_width * 0.69)),
        max(0, int(top - head_width * 0.07)),
        min(w, int(center + head_width * 0.69) + 1),
        min(h, int(top + head_width * 1.48) + 1),
    ]
    return fg, {
        "top": int(top),
        "center": center,
        "width": head_width,
        "box": box,
        "portrait": bool(portrait),
    }


def hair_mask(rgb, fg, window):
    """Separate neutral-charcoal film from skin and studio using chroma and connected growth."""
    h, w = fg.shape
    top, mid, hw = window["top"], window["center"], window["width"]
    x0, y0, x1, y1 = window["box"]
    crop = rgb[y0:y1, x0:x1].astype(float)
    luma = crop @ np.array([0.2126, 0.7152, 0.0722])
    chroma = crop.max(2) - crop.min(2)
    y, x = np.mgrid[y0:y1, x0:x1]
    core = fg[y0:y1, x0:x1] & (y < top + 0.37 * hw) & (abs(x - mid) < hw * 0.32)
    if not core.any():
        raise ValueError("Missing crown pixels")
    grey_ceil = float(np.clip(np.quantile(luma[core], 0.94) + 25, 76, 148))
    # Dark beard can be neutral; the connected crown and the neck transition limit its support.
    skin = (crop[:, :, 0] - crop[:, :, 2] > np.maximum(11, 0.13 * luma)) & (luma > 30)
    center = np.abs(x - mid) < 0.19 * hw
    skfrac = (skin * center).sum(axis=1) / np.maximum(1, center.sum(axis=1))
    bands = np.flatnonzero((np.arange(y0, y1) > top + 0.66 * hw) & (skfrac > 0.58))
    neckrow = (y0 + bands[-1]) if len(bands) else top + hw * 1.13
    # A solid, dark collar grows from the bottom; stop at the narrow exposed neck.
    q = np.flatnonzero((np.arange(y0, y1) > top + 0.72 * hw) & (skfrac > 0.55))
    is_back = not np.any((np.arange(y0, y1) < top + 0.72 * hw) & (skfrac > 0.65))
    if is_back and len(q):
        neckrow = y0 + q[-1]
    valid = fg[y0:y1, x0:x1] & (y < min(neckrow, top + hw * 1.23))
    seed = valid & (luma < grey_ceil) & (chroma < np.maximum(13, 0.31 * luma)) & ~skin
    # Include neutral highlights connected to dark fibers, with stricter limits below hairline.
    support = (
        valid
        & (luma < min(170, grey_ceil + 22))
        & (chroma < np.maximum(17, 0.33 * luma))
        & ~(skin & (y > top + 0.42 * hw))
    )
    scale = max(1, round(hw * 0.006))
    ancestor = ndimage.binary_closing(seed, iterations=scale)
    labels, n = ndimage.label(ancestor)
    counts = np.bincount(labels[(y < top + 0.37 * hw) & valid], minlength=n + 1)
    counts[0] = 0
    if not counts.max():
        raise ValueError("Crown seed did not connect")
    main = labels == counts.argmax()
    grown = ndimage.binary_propagation(main, mask=support | main)
    # Below the crown, remove horizontal branches (eyebrow and cloth) which have
    # no descending fiber connection from above. Preserve diagonal nape tips.
    trail = max(3, round(hw * 0.062))
    prior = ndimage.maximum_filter1d(
        grown.astype("u1"), size=max(3, round(hw * 0.045)), axis=1
    )
    ancestry = cv2.boxFilter(
        prior.astype("f4"),
        -1,
        (1, trail),
        anchor=(0, trail - 1),
        borderType=cv2.BORDER_CONSTANT,
    )
    grown &= (y < top + 0.45 * hw) | (ancestry > 0.56)
    if not is_back:
        # No hair can reappear across an exposed neck to meet a collar underneath.
        exposed = ndimage.uniform_filter(
            skin.astype("f4"), size=(trail, max(3, round(hw * 0.025)))
        )
        scan = ndimage.maximum_filter1d(exposed, size=max(3, round(hw * 0.07)), axis=0)
        grown &= ~((y > neckrow - 0.06 * hw) & (scan > 0.90))
    # Shared grayscale shirt and hair may touch beside the neck. Do not extrapolate into collar.
    mask = np.zeros((h, w), bool)
    mask[y0:y1, x0:x1] = grown
    return mask


def axes(yaw, pitch=0):
    a, b = np.radians([yaw, pitch])
    toward = np.array(
        [math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)]
    )
    right = np.array([-math.sin(a), math.cos(a), 0])
    return np.stack((right, np.cross(right, toward))), toward


def _outline(points, direction, up=0.003):
    xy = points @ direction.T
    lo, _hi = xy[:, 1].min(), xy[:, 1].max()
    ix = np.floor((xy[:, 1] - lo) / up).astype(int)
    xmin = np.full(ix.max() + 1, np.inf)
    xmax = np.full_like(xmin, -np.inf)
    np.minimum.at(xmin, ix, xy[:, 0])
    np.maximum.at(xmax, ix, xy[:, 0])
    k = np.flatnonzero(np.isfinite(xmin))
    return np.column_stack((xmin[k], xmax[k], lo + up * (k + 0.5)))


def register(rgb, fg, window, head, hair, stem):
    """Fit the stationary head and upper outline. Held-out cameras use the same predeclared objective."""
    hw, top, center = window["width"], window["top"], window["center"]
    h, w = fg.shape
    r = np.arange(h)
    u = np.argmax(fg, 1)
    v = w - 1 - np.argmax(fg[:, ::-1], 1)
    ys = np.linspace(top + 0.055 * hw, min(h - 1, top + 0.99 * hw), 46)
    observed = np.column_stack([np.interp(ys, r, u), np.interp(ys, r, v)])
    fitted_points = np.concatenate(
        [head[head[:, 2] > 0.016], hair[:: max(1, len(hair) // 50000)]]
    )
    # Full-body bearings are known from the plate; fit small deviations alongside camera scale.
    best = None
    for theta in (YAW[stem] - 5, YAW[stem], YAW[stem] + 5):
        orientation, toward = axes(theta)
        outline = _outline(fitted_points, orientation)
        span = outline[:, 1].max() - outline[:, 0].min()
        s0 = hw / span
        offset = np.array(
            [
                center - s0 * 0.5 * (outline[:, 0].min() + outline[:, 1].max()),
                top - s0 * outline[0, 2],
            ]
        )

        def residual(q, outline=outline):
            s, tx, ty = q
            y = (ys - ty) / s
            edges = np.column_stack(
                [np.interp(y, outline[:, 2], outline[:, i]) * s + tx for i in range(2)]
            )
            return np.r_[
                (edges - observed).ravel() / hw, 2 * (ty + s * outline[0, 2] - top) / hw
            ]

        sol = optimize.least_squares(
            residual,
            [s0, *offset],
            bounds=(
                [s0 * 0.72, offset[0] - 0.22 * hw, offset[1] - 0.34 * hw],
                [s0 * 1.50, offset[0] + 0.22 * hw, offset[1] + 0.34 * hw],
            ),
            loss="soft_l1",
            f_scale=0.035,
        )
        score = sol.cost + (0.00005 * abs(theta - YAW[stem]))
        if best is None or score < best[0]:
            best = (score, sol, orientation, toward, theta)
    _, sol, mat, toward, yaw = best
    s, tx, ty = sol.x
    P = np.column_stack([mat * s, [tx, ty]])
    return {
        "projection": P.tolist(),
        "size": [w, h],
        "toward_camera": toward.tolist(),
        "head_window": window,
        "yaw_deg": float(yaw),
        "pixel_scale_per_m": float(s),
        "outline_median_residual_px": float(np.median(abs(sol.fun[:-1])) * hw),
        "registration": "Robust scanline fit to outer combined head and original volume. Lock geometry never enters registration.",
    }


def project(points, camera):
    p = np.asarray(camera["projection"])
    return points @ p[:, :3].T + p[:, 3]


def validation_camera(rgb, fg, window, head, stem, training):
    """Estimate pose from the visible bare face/jaw against the backdrop.

    The magnification prior comes from the four full-body fit plates. Neither
    the generated hair volume, target hair mask, nor fitted locks enter this solve.
    """
    directional = dict(YAW, **{"back-three-quarter": -135})
    yaw = directional[stem]
    h, w = fg.shape
    anchors = [
        c["pixel_scale_per_m"] / c["size"][1]
        for k, c in training.items()
        if k in ("front", "back", "left", "right")
    ]
    s0 = float(np.median(anchors) * h)
    top, hw, center = window["top"], window["width"], window["center"]
    ys = np.arange(max(0, int(top + 0.34 * hw)), min(h, int(top + 1.20 * hw)))
    rows = fg[ys]
    lo = rows.argmax(1)
    hi = w - 1 - rows[:, ::-1].argmax(1)
    rgbf = rgb.astype("f4")
    lum = rgbf @ np.array([0.2126, 0.7152, 0.0722])
    flesh = (rgbf[..., 0] - rgbf[..., 2] > np.maximum(12, 0.15 * lum)) & (lum > 35)
    inset = max(2, round(hw * 0.025))
    xp = np.arange(inset)
    measured = []
    for side, boundary, offs in ((0, lo, xp), (1, hi, -xp)):
        xx = np.clip(boundary[:, None] + offs[None, :], 0, w - 1)
        use = flesh[ys[:, None], xx].mean(1) > 0.50
        measured.extend(zip(ys[use], boundary[use], np.full(use.sum(), side)))
    if len(measured) < 8:
        raise ValueError(
            f"{stem} has too little exposed facial contour to register independently"
        )
    obs = np.array(measured)
    yobs, xobs, which = obs.T
    which = which.astype(int)
    body = np.flatnonzero(fg.sum(1) > 0)
    foot = body[-1]
    body_height = h
    train_top = np.median(
        [
            c["projection"][1][3] / c["size"][1]
            for key, c in training.items()
            if key in ("front", "left", "right", "back")
        ]
    )
    ty0 = float(train_top * body_height)
    # Use the neck/torso midpoint as a weak prior; the projected cheek/chin contour
    # contributes most of the horizontal translation and vertical landmark fit.
    torso_row = min(foot, int(0.205 * h))
    torso = np.flatnonzero(fg[torso_row])
    tx0 = float(0.5 * (torso[0] + torso[-1])) if len(torso) else center
    prior = np.array([s0, tx0, ty0])
    eligible = head[head[:, 2] > -0.012]
    best = None
    for angle in [yaw - 5, yaw, yaw + 5]:
        mat, toward = axes(angle)
        outline = _outline(eligible, mat, 0.0018)

        def residual(q, outline=outline):
            s, tx, ty = q
            yn = (yobs - ty) / s
            pred = (
                np.where(
                    which == 0,
                    np.interp(yn, outline[:, 2], outline[:, 0]),
                    np.interp(yn, outline[:, 2], outline[:, 1]),
                )
                * s
                + tx
            )
            return np.r_[
                pred - xobs, (s - s0) * 0.11, (tx - tx0) * 0.12, (ty - ty0) * 0.22
            ]

        out = optimize.least_squares(
            residual,
            prior,
            bounds=(
                [0.87 * s0, tx0 - 0.45 * hw, ty0 - 0.32 * hw],
                [1.15 * s0, tx0 + 0.45 * hw, ty0 + 0.32 * hw],
            ),
            loss="soft_l1",
            f_scale=1.8,
        )
        cost = np.mean(np.minimum(out.fun[:-3] ** 2, 16)) + 0.015 * abs(angle - yaw)
        if best is None or cost < best[0]:
            best = (cost, mat, toward, angle, out)
    _, mat, toward, angle, sol = best
    s, tx, ty = sol.x
    return {
        "projection": np.column_stack((mat * s, [tx, ty])).tolist(),
        "size": [w, h],
        "toward_camera": toward.tolist(),
        "head_window": window,
        "yaw_deg": float(angle),
        "pixel_scale_per_m": float(s),
        "face_contour_samples": len(obs),
        "outline_median_residual_px": float(np.median(abs(sol.fun[:-3]))),
        "registration": "Independent. Visible skin against backdrop along face/jaw; neutral head silhouette, torso translation prior and magnification from four full-body training plates. Neither held-out hair mask nor registered volume participates.",
        "anatomical_contour_xy": obs[:: max(1, len(obs) // 40), :2][:, ::-1].tolist(),
    }
