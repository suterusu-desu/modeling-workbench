"""Trace individual dark whiskers on native photographic pixels and lift them onto LOD0."""

import cv2
import numpy as np
from ..likeness_audit.surface import bindings
from ..strand_binding import frame


def trace(mesh, camera, gray, angle, region, mean_direction, rng):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    density = np.maximum(0, cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel) - gray)
    h, w = gray.shape
    yy, xx = np.indices((h, w), dtype="f4")
    nx, ny = -np.sin(angle), np.cos(angle)
    side = [
        cv2.remap(density, xx + sign * 1.3 * nx, yy + sign * 1.3 * ny, cv2.INTER_LINEAR)
        for sign in (-1, 1)
    ]
    ridge = region & (density > 5) & (density >= side[0]) & (density >= side[1])
    y, x = np.nonzero(ridge)
    order = np.argsort(-density[y, x] - rng.uniform(0, 3, len(x)))
    occupied = np.zeros((h, w), "u1")
    paths = []
    widths = []
    step = 0.9
    for i in order:
        iy, ix = y[i], x[i]
        if occupied[iy, ix]:
            continue
        center = np.array([ix, iy], float)
        axis = np.array([np.cos(angle[iy, ix]), np.sin(angle[iy, ix])])
        if axis @ mean_direction[iy, ix] < 0:
            axis = -axis
        halves = []
        for sign in (-1, 1):
            xy = center.copy()
            direction = sign * axis
            pts = []
            for _ in range(9):
                xy = xy + step * direction
                u, v = xy.round().astype(int)
                if (
                    not (1 <= u < w - 1 and 1 <= v < h - 1)
                    or not region[v, u]
                    or occupied[v, u]
                ):
                    break
                if density[v, u] < max(3, 0.16 * density[iy, ix]):
                    break
                local = np.array([np.cos(angle[v, u]), np.sin(angle[v, u])])
                if local @ direction < 0:
                    local = -local
                direction = 0.65 * direction + 0.35 * local
                direction /= max(np.linalg.norm(direction), 1e-6)
                pts.append(xy.copy())
            halves.append(pts)
        xy = np.array(list(reversed(halves[0])) + [center] + halves[1])
        if len(xy) < 5:
            continue
        # The integrated line deficit deconvolves blur for subpixel whiskers.
        # Measure the effective opaque diameter and record it in metric units.
        normal = np.array([-axis[1], axis[0]])
        line = center + np.arange(-4, 4.1, 0.5)[:, None] * normal
        u, v = line.round().astype(int).T
        intensity = gray[v, u]
        skin = np.mean(intensity[[0, 1, -2, -1]])
        diameter = 0.5 * np.clip(1 - (intensity - 12) / max(skin - 12, 1), 0, 1).sum()
        if diameter < 0.22:
            continue
        widths.append(
            np.clip(diameter / 2 / camera["pixel_scale_per_m"], 26e-6, 155e-6)
        )
        t = np.linspace(0, len(xy) - 1, 7)
        paths.append(
            np.column_stack([np.interp(t, np.arange(len(xy)), c) for c in xy.T])
        )
        cv2.polylines(occupied, [xy.round().astype("i4")], False, 255, 2, cv2.LINE_8)
    if not paths:
        raise ValueError("No photographically resolved facial fibers")
    xy = np.stack(paths)
    n, k = xy.shape[:2]
    host, b = bindings(mesh, camera, xy.reshape(-1, 2))
    ok = (host >= 0).reshape(n, k).all(1)
    host = host.reshape(n, k)[ok]
    b = b.reshape(n, k, 3)[ok]
    width = np.array(widths)[ok]
    pts = np.einsum("nsi,nsij->nsj", b, mesh.xyz[mesh.tri[host]])
    # Discard rays that land on the neck or another occluded surface at a rim.
    connected = np.linalg.norm(np.diff(pts, axis=1), axis=2).max(1) < 0.0028
    host, b, pts, width = (v[connected] for v in (host, b, pts, width))
    ns = frame(mesh.xyz[mesh.tri[host.ravel()]])[:, 2].reshape(pts.shape)
    t = np.linspace(0, 1, k)
    shaft = np.linalg.norm(np.diff(pts, axis=1), axis=2).sum(1)
    lift = width[:, None] * (1 - np.exp(-t[None] * 7)) + shaft[:, None] * (
        0.26 * t - 0.14 * t * t
    )
    pts = pts + ns * lift[..., None]
    return pts, width[:, None] * (1 - 0.93 * t[None] ** 0.8), host[:, 0], b[:, 0, 1:]
