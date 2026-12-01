"""Visible hair-minus-bald sampling on the native face and both eyelid margins."""

import numpy as np
from scipy.spatial import cKDTree
from ..hair_author.projection import project
from ..strand_binding import unit
from ..tripo_workflow import packs
from .portrait_materials import VIEWS


def support(root, p, n, mesh):
    cams = packs.read(root / "studio-cameras.json")
    strength = np.zeros(len(p))
    votes = strength.copy()
    best = strength.copy()
    flow = np.zeros_like(p)
    for key in VIEWS:
        cam = cams[key]
        f = np.load(root / "fields" / (key + ".npz"))
        small = dict(cam, projection=(np.array(cam["projection"]) * 0.5).tolist())
        size = np.ceil(np.array(cam["size"]) / 2).astype(int)
        _, depth = mesh.raster(small, (0, 0, *size))
        xy = project(cam, p)
        x, y = xy.round().astype(int).clip(0, np.array(cam["size"]) - 1).T
        i, j = (xy * 0.5).round().astype(int).clip(0, size - 1).T
        axis = cam["toward_camera"]
        weight = np.maximum(0, n @ axis) ** 4 * (np.abs(p @ axis - depth[j, i]) < 0.003)
        strength += weight * f["support"][y, x]
        votes += weight
        theta = f["angle"][y, x]
        conf = np.nan_to_num(f["confidence"][y, x]) * weight
        perpendicular = (
            np.c_[-np.sin(theta), np.cos(theta)] @ np.array(cam["projection"])[:, :3]
        )
        take = conf > best
        flow[take] = unit(np.cross(perpendicular[take], n[take]))
        best[take] = conf[take]
    return strength / np.maximum(votes, 1e-6), flow * np.minimum(
        1, best[:, None] / 0.18
    )


def clumped_direction(p, n, direction, rng):
    count = max(1, len(p) // 65)
    centers = rng.choice(len(p), count, replace=False)
    dist, idx = cKDTree(p[centers]).query(p)
    offset = p[centers[idx]] - p
    tangent = unit(offset - (offset * n).sum(1)[:, None] * n)
    return unit(direction + 0.19 * tangent * np.minimum(1, dist[:, None] / 0.001))
