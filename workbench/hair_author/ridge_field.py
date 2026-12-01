"""Trace locks on the measured shell and spend each additional guide on uncovered surface."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from ..strand_binding import unit
from .projection import project


def trace(
    skin,
    peaks,
    normal_axis,
    confidence,
    center,
    lm,
    count,
    rng,
    cams,
    src,
    coverage=None,
):
    from PIL import Image
    import cv2

    radial = unit(skin - center)
    radius = np.linalg.norm(skin - center, axis=1)
    support = np.zeros(len(skin))
    votes = np.zeros(len(skin))
    for v, cam in cams.items():
        file = src / "cage/carved/refs" / (v + "_mask.png")
        if not file.is_file():
            continue
        mask = np.array(Image.open(file).convert("L"), "f4") / 255
        xy = project(cam, skin).round().astype(int).clip(0, np.array(cam["size"]) - 1)
        w = np.maximum(0, radial @ cam["toward_camera"]) ** 3
        support += w * mask[xy[:, 1], xy[:, 0]]
        votes += w
    supported = (support / np.maximum(0.00001, votes) > 0.45) | (radial[:, 2] > 0.72)
    for k in ["crv_ear_outer_helix_l", "ear_outer_helix_r"]:
        points = lm[k]
        hull = cv2.convexHull(points[:, [0, 2]].astype("f4"))
        side = np.sign(points[:, 1].mean())
        ids = np.flatnonzero(
            (skin[:, 1] * side > 0.045) & (skin[:, 2] < points[:, 2].max() + 0.006)
        )
        for i in ids:
            if (
                cv2.pointPolygonTest(hull, tuple(skin[i, [0, 2]].astype(float)), True)
                > -0.004
            ):
                supported[i] = False
    skin, radial, radius, axes, conf = [
        v[supported] for v in (skin, radial, radius, normal_axis, confidence)
    ]
    tree = cKDTree(radial)
    crease = cKDTree(peaks)

    def locate(d):
        dist, ix = tree.query(d, k=9)
        w = 1 / np.maximum(0.012, dist) ** 2
        return (
            center + d * ((radius[ix] * w).sum(-1) / w.sum(-1))[..., None],
            ix[..., 0],
            dist[..., 0],
        )

    x, y, z = skin.T
    crown = np.clip((z - 0.173) / 0.065, 0, 1)
    side = np.tanh((y - 0.019) / 0.012)
    tuck = (
        np.exp(-(((x + 0.003) / 0.049) ** 4))
        * np.clip((abs(y) - 0.052) / 0.031, 0, 1)
        * np.clip((z - 0.11) / 0.032, 0, 1)
    )
    baseline = np.c_[
        0.30 * np.cos(np.arctan2(y, x + 0.027)) * crown - 0.98 * tuck,
        side * (0.16 + 1.4 * crown),
        -0.95 + 0.77 * crown + 0.63 * tuck,
    ]
    baseline = unit(baseline - radial * (baseline * radial).sum(1)[:, None])
    axes *= np.where((axes * baseline).sum(1) > 0, 1, -1)[:, None]
    direction = unit(
        baseline * (0.60 - 0.36 * conf[:, None]) + axes * (0.4 + 0.36 * conf[:, None])
    )
    # Integrate from actual shell samples in both directions. A path can end at an ear
    # or hairline boundary but may never jump across it to find another shell surface.
    seeds = rng.choice(len(skin), min(2700, len(skin)), replace=False)

    def shoot(sign, steps):
        d = radial[seeds].copy()
        p = skin[seeds].copy()
        prev = direction[seeds].copy()
        points = [p.copy()]
        active = np.ones(len(p), bool)
        ids = seeds.copy()
        for _ in range(steps):
            step = unit(0.60 * prev + 0.40 * direction[ids])
            candidate = unit(
                d
                + sign
                * 0.004
                * step
                / np.maximum(0.065, np.linalg.norm(p - center, axis=1, keepdims=True))
            )
            q, j, dist = locate(candidate)
            active &= (dist < 0.073) & (np.linalg.norm(q - p, axis=1) < 0.014)
            d = np.where(active[:, None], candidate, d)
            p = np.where(active[:, None], q, p)
            points.append(p.copy())
            prev = step
            ids = j
        return np.stack(points, axis=1)

    a = shoot(-1, 20)
    b = shoot(1, 27)
    candidates = []
    rngpick = []
    for i, (back, forward) in enumerate(zip(a, b, strict=True)):
        pair = np.r_[
            back[rng.integers(10, 20) :: -1], forward[1 : rng.integers(19, 28)]
        ]
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pair, axis=0), axis=1))]
        if dist[-1] < 0.036:
            continue
        q = np.linspace(0, dist[-1], 30)
        curve = np.stack([np.interp(q, dist, v) for v in pair.T], axis=1)
        _, near = crease.query(curve)
        curve += 0.33 * gaussian_filter1d(peaks[near] - curve, 1.5, axis=0)
        candidates.append(gaussian_filter1d(curve, 0.9, axis=0, mode="nearest"))
        rngpick.append(seeds[i])
    curves = np.array(candidates)
    anchors = skin[rngpick]
    priority = np.ones(len(anchors))
    if coverage is not None:
        priority.fill(0)
        for v, cam in cams.items():
            file = coverage / (v + "-matte.png")
            if not file.is_file():
                continue
            observed = np.asarray(Image.open(file).getchannel("A"), "f4") / 255
            ref = (
                np.asarray(
                    Image.open(src / "cage/carved/refs" / (v + "_mask.png")).convert(
                        "L"
                    ),
                    "f4",
                )
                / 255
            )
            error = cv2.GaussianBlur(ref * (1 - observed), (0, 0), 5)
            x, y = (
                project(cam, anchors)
                .round()
                .astype(int)
                .clip(0, np.array(cam["size"]) - 1)
                .T
            )
            priority += (
                error[y, x]
                * np.maximum(0, unit(anchors - center) @ cam["toward_camera"]) ** 3
            )
        priority = 0.025 + priority
    # Farthest uncovered area first. Test every station, not only the start or end.
    remaining = np.full(len(anchors), 1.0)
    selected = []
    index = int(np.argmax(anchors[:, 2] if coverage is None else priority))
    for _ in range(count):
        selected.append(index)
        d, _ = cKDTree(curves[index, ::2]).query(anchors)
        remaining = np.minimum(remaining, d)
        remaining[selected] = -1
        index = int(np.argmax(remaining * priority))
    lines = curves[selected]
    end = lines[:, -1] - center
    phi = np.arctan2(end[:, 1], end[:, 0])
    return lines, phi, np.clip((-np.cos(phi) + 0.6) / 1.6, 0, 1)
