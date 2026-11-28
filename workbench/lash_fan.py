"""Reconstruct continuous upper and lower lid fans from measured donor shaft lengths."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from .skin_transfer import unit


def build(
    chart,
    edge,
    neutral,
    closed,
    side,
    *,
    upper,
    count,
    units,
    seed=0,
    stations=12,
    sides=6,
    profile=None,
):
    if count < 3 or stations < 4 or sides < 3 or units <= 0:
        raise ValueError("Invalid lash fan dimensions")
    rng = np.random.default_rng(seed)
    row = np.asarray(edge)
    arc = np.r_[0, np.linalg.norm(np.diff(neutral[row], axis=0), axis=1).cumsum()]
    if np.any(np.diff(arc) <= 0):
        raise ValueError("Degenerate material edge")
    t = (np.arange(count) + 0.5 + rng.uniform(-0.19, 0.19, count)) / count
    if profile is not None:
        # Shared follicles give neighboring fibers a short cluster with a longer gap between groups.
        gaps = rng.lognormal(0, 0.72, count)
        t = (gaps.cumsum() - gaps * 0.5) / gaps.sum()
    station = (0.008 + 0.984 * t) * arc[-1]
    k = np.searchsorted(arc, station).clip(1, len(row) - 1)
    u = (station - arc[k - 1]) / (arc[k] - arc[k - 1])
    pair = np.column_stack((row[k - 1], row[k]))

    def roots(p):
        return (1 - u[:, None]) * p[pair[:, 0]] + u[:, None] * p[pair[:, 1]]

    traces = np.split(chart["trace"], np.cumsum(chart["lengths"])[:-1])
    lengths = np.asarray(
        [np.linalg.norm(np.diff(tr, axis=0), axis=1).sum() for tr in traces]
    )
    lengths = np.clip(lengths, *np.quantile(lengths, [0.15, 0.85]))
    knots = np.array([tr[0, 0] for tr in traces])
    order = np.argsort(knots)
    measured = np.interp(roots(closed)[:, 0], knots[order], lengths[order])
    lateral = t if side == "L" else 1 - t
    shape = 0.28 + 0.72 * np.sin(np.pi * lateral**1.25) ** 0.55
    length = (
        gaussian_filter1d(measured, 4)
        * shape
        * rng.uniform(0.85, 1.15, count)
        * (1 if upper else 0.36)
    )
    curl_scale = rng.uniform(0.82, 1.18, count)[:, None, None]
    if profile is not None:
        length *= profile["length_scale"] * rng.uniform(0.69, 1.12, count)
    # Adjacent roots belong to a continuous fan. Limit the variation in tip x
    # so adjacent shafts can turn outward without crossing one another.
    direction = 1 if side == "L" else -1
    sideways = direction * length * (0.05 + 0.33 * lateral)
    root_x = roots(closed)[:, 0]
    tip_x = np.maximum.accumulate(
        root_x + sideways - np.arange(count) * np.median(np.diff(root_x)) * 0.36
    )
    sideways = tip_x + np.arange(count) * np.median(np.diff(root_x)) * 0.36 - root_x
    radius = (
        np.minimum(0.048 / units, (arc[-1] / count) * 0.24)
        * rng.uniform(0.75, 1.17, count)
        * (0.85 if not upper else 1.0)
    )
    angle = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    s = np.linspace(0, 1, stations)[None, :, None]
    taper = np.maximum((1 - s) ** 0.72, 0.012)

    def tube(p, shut):
        root = roots(p)
        # Root tangent exits the rim toward the camera. The distal arc turns
        # upward in neutral and only the distal portion points down at closure.
        zbase = (0.34 if upper else -0.28) if not shut else (-0.15 if upper else -0.28)
        curl = (0.92 if upper else -0.17) if not shut else (-0.23 if upper else -0.17)
        if profile is not None and upper:
            zbase, curl = profile["closed"] if shut else profile["open"]
        z = length[:, None, None] * (zbase * s + curl_scale * curl * s**2)
        y = -length[:, None, None] * (1.12 * s - 0.34 * s**2)
        if profile is not None and "forward_mm" in profile:
            # Bound the frontal reach against the side-view silhouette while keeping the curved shaft.
            reach = profile["forward_mm"][int(shut)] / units
            y *= np.minimum(1.0, reach / np.maximum(-y[:, -1:, :], 1e-12))
        if profile is not None and "vertical_mm" in profile:
            reach = profile["vertical_mm"][int(shut)] / units
            z *= np.minimum(
                1.0, reach / np.maximum(np.max(abs(z), axis=1, keepdims=True), 1e-12)
            )
        line = root[:, None, :] + np.concatenate(
            [sideways[:, None, None] * (0.70 * s + 0.30 * s**2), y, z], axis=2
        )
        tang = unit(np.gradient(line, axis=1))
        b = unit(np.cross(tang, [1, 0, 0]))
        a = unit(np.cross(b, tang))
        tubes = line[:, :, None, :] + radius[:, None, None, None] * taper[
            :, :, :, None
        ] * (
            a[:, :, None, :] * np.cos(angle)[None, None, :, None]
            + b[:, :, None, :] * np.sin(angle)[None, None, :, None]
        )
        return tubes.reshape(-1, 3)

    v = np.arange(count * stations * sides).reshape(count, stations, sides)
    a = v[:, :-1]
    b = np.roll(a, -1, axis=2)
    c = b + sides
    d = a + sides
    faces = np.r_[
        np.stack((a, b, c), axis=-1).reshape(-1, 3),
        np.stack((a, c, d), axis=-1).reshape(-1, 3),
    ]
    cap = []
    for r in v:
        for j in range(1, sides - 1):
            cap.extend(
                [(r[0, 0], r[0, j + 1], r[0, j]), (r[-1, 0], r[-1, j], r[-1, j + 1])]
            )
    rgb = chart["color"][chart["mask"]] / 255.0
    rgb = np.median(rgb[rgb.mean(1) <= np.quantile(rgb.mean(1), 0.35)], axis=0)
    col = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    reps = stations * sides
    return dict(
        neutral=tube(neutral, False),
        closed=tube(closed, True),
        faces=np.vstack([faces, cap]),
        hosts=np.repeat(pair, reps, 0),
        fraction=np.repeat(u, reps),
        root0=np.repeat(roots(neutral), reps, 0),
        root1=np.repeat(roots(closed), reps, 0),
        color=col[None, :],
        radius=radius,
    )
