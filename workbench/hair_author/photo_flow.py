"""Correct daughter-fiber direction from visible axial fields in the training photographs."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from ..strand_binding import unit
from .edits import arc
from .geometry import fit_views
from .projection import Mesh, project


def make_photo_flow(folder, support, volume):
    """Attach training-only directions and native visible-surface normals to shared support."""
    from pathlib import Path

    folder = Path(folder)
    hair = Mesh(*volume)
    xyz, faces = hair.xyz, hair.tri
    tri = xyz[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    smooth = np.zeros_like(xyz)
    for col in faces.T:
        np.add.at(smooth, col, normal)
    normals = unit(unit(smooth)[faces].mean(1))
    views = []
    for name, view in zip(fit_views(folder), support.views, strict=True):
        camera, matrix, scale, _, _, _, box, head_z = view
        indices, hair_z = hair.raster(camera, box)
        x, y, X, Y = box
        angle = np.load(folder / "refs" / (name + "_orientation.npy"))[y:Y, x:X]
        confidence = np.load(folder / "refs" / (name + "_confidence.npy"))[y:Y, x:X]
        weight = np.where(
            (indices >= 0) & (hair_z >= head_z), np.nan_to_num(confidence), 0
        )
        # The observed resolution is anisotropic across the full-pose photographs.
        # Average an axial vector, so the direction field wraps seamlessly at pi.
        sigma = max(0.6, scale * 0.0007)
        axial = np.stack(
            [
                gaussian_filter(np.nan_to_num(a) * weight, sigma)
                for a in (np.cos(2 * angle), np.sin(2 * angle))
            ],
            axis=-1,
        )
        views.append(
            (camera, unit(matrix), box, head_z, hair_z, normals[indices], axial)
        )
    support.photo_flow = views
    return support


def source_vectors(points, tangent, views):
    delta = np.zeros_like(points)
    confidence = np.zeros(points.shape[:-1])
    for camera, basis, box, head_z, hair_z, normal, axial in views:
        xy = project(camera, points) - box[:2]
        h, w = head_z.shape
        x, y = np.moveaxis(np.rint(xy).astype(int), -1, 0)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        hz = hair_z[y, x]
        depth = points @ camera["toward_camera"]
        valid = inside & np.isfinite(hz) & (depth >= head_z[y, x] - 0.0005)
        if not valid.any():
            continue
        # Restrict the constraint to the surface actually photographed. Inner
        # sub-layers and flyaways retain their authored path.
        visible = (
            np.exp(
                -np.square((depth - hz) / 0.007),
                where=np.isfinite(hz),
                out=np.zeros_like(depth),
            )
            * valid
        )
        pos = xy.reshape(-1, 2).T[::-1]
        vec = np.stack(
            [
                map_coordinates(
                    a, pos, order=1, mode="nearest", prefilter=False
                ).reshape(depth.shape)
                for a in axial.transpose(2, 0, 1)
            ],
            axis=-1,
        )
        wgt = np.linalg.norm(vec, axis=-1) * visible
        theta = 0.5 * np.arctan2(vec[..., 1], vec[..., 0])
        # The photo tangent defines a plane. For a given photographed source
        # surface the correction must also lie in its native tangent plane.
        plane = (
            -np.sin(theta)[..., None] * basis[0] + np.cos(theta)[..., None] * basis[1]
        )
        n = normal[y, x]
        across = plane - n * (n * plane).sum(-1, keepdims=True)
        across -= tangent * (across * tangent).sum(-1, keepdims=True)
        divisor = np.maximum((across * plane).sum(-1), 0.25)
        bend = -np.clip((tangent * plane).sum(-1) / divisor, -1, 1)[..., None] * across
        delta += wgt[..., None] * bend
        confidence += wgt
    return delta / np.maximum(confidence[..., None], 0.20), confidence


def apply_photo_flow(shaft, root, lock, support, radius=None):
    """Deflect low-frequency shaft tangents within the measured section; fix roots and tips."""
    if lock["role"] == "hero_wisp" or not getattr(support, "photo_flow", None):
        return shaft
    p = np.asarray(shaft)
    step = np.diff(p, axis=1)
    length = np.linalg.norm(step, axis=-1)
    mid = 0.5 * (p[:, 1:] + p[:, :-1])
    trend = unit(gaussian_filter1d(step, 1.15, axis=1, mode="nearest"))
    angular, weight = source_vectors(mid, trend, support.photo_flow)
    if weight.max() < 0.06:
        return shaft
    # Refit the derivatives with a positional spring to the exact input strand.
    # A low-pass correction preserves the independent short-scale strand bends.
    change = gaussian_filter1d(
        angular * (0.7 * np.minimum(1, weight / 0.35) * length)[..., None],
        0.70,
        axis=1,
        mode="nearest",
    )
    k = p.shape[1]
    diff = np.diff(np.eye(k), axis=0)[:, 1:-1]
    lap = np.diff(np.eye(k), n=2, axis=0)[:, 1:-1]
    fit = np.linalg.solve(
        diff.T @ diff + 0.18 * np.eye(k - 2) + 0.35 * lap.T @ lap, diff.T
    )
    move = np.zeros_like(p)
    move[:, 1:-1] = np.einsum("ij,njk->nik", fit, change)
    core = np.asarray(lock["points_m"])
    path = arc(core)
    path /= max(path[-1], 1e-8)
    along = np.pad(np.cumsum(length, axis=1), ((0, 0), (1, 0)))
    along /= np.maximum(1e-8, along[:, -1:])
    width = np.interp(along, path, np.asarray(lock["width_mm"]))
    depth = np.interp(along, path, np.asarray(lock["thickness_mm"]))
    limit = 0.001 * np.minimum(
        np.maximum(0.2, 0.12 * width), np.maximum(0.2, 0.45 * depth)
    )
    magnitude = np.linalg.norm(move, axis=-1)
    move *= np.minimum(1, limit / np.maximum(1e-9, magnitude))[..., None]
    result = p + move
    result[:, 0] = root
    result[:, -1] = p[:, -1]
    return result
