"""Fit thin pinna folds by transporting the surrounding volume in small smooth steps."""

import itertools
import numpy as np

from .groom import smooth


def register(rest, destination, full_tree, source, eye_centers):
    from mathutils.kdtree import KDTree

    center = np.mean(eye_centers, axis=0)
    span = abs(eye_centers[0][1] - eye_centers[1][1])

    def support(points):
        x, y, z = (points - center).T / span
        return (
            smooth((abs(y) - 0.83) / 0.16)
            * smooth((-x - 0.58) / 0.22)
            * smooth((1.99 + x) / 0.18)
            * smooth((0.65 - abs(z + 0.22)) / 0.16)
        )

    weight = support(rest)
    ids = np.flatnonzero(weight > 0)
    samples = source[support(source) > 0.15]
    if len(ids) < 30 or len(samples) < 30:
        return destination
    q = rest[ids].copy()
    field_weight = weight[ids]
    for spacing in (0.005, 0.003, 0.0018):
        origin = q.min(0) - 0.016
        shape = tuple(np.ceil((q.max(0) - origin + 0.016) / spacing).astype(int))

        def stencil(x):
            coord = (x - origin) / spacing
            cell = np.clip(np.floor(coord).astype(int), 0, np.array(shape) - 2)
            frac = np.clip(coord - cell, 0, 1)
            for corner in itertools.product((0, 1), repeat=3):
                share = np.prod(np.where(corner, frac, 1 - frac), axis=1)
                yield tuple((cell + corner).T), share

        for _ in range(12):
            goal = np.array([full_tree.find_nearest(v)[0] for v in q])
            kd = KDTree(len(q))
            for i, v in enumerate(q):
                kd.insert(v, i)
            kd.balance()
            hits = np.array([kd.find(v)[1] for v in samples])
            # Balance the two surface measures within each control cell.
            count = np.bincount(hits, minlength=len(q))
            reverse = np.zeros_like(q)
            np.add.at(reverse, hits, samples - q[hits])
            reverse /= np.maximum(1, count)[:, None]
            delta = np.where(
                (count > 0)[:, None], 0.44 * (goal - q) + 0.56 * reverse, goal - q
            )
            sums = np.zeros((*shape, 4))
            for index, w in stencil(q):
                np.add.at(sums, index, np.c_[delta, np.ones(len(q))] * w[:, None])
            for axis in range(3):
                sums = (
                    np.roll(sums, 1, axis=axis)
                    + 2 * sums
                    + np.roll(sums, -1, axis=axis)
                ) * 0.25
            grid = sums[:, :, :, :3] / np.maximum(sums[:, :, :, 3:], 0.125)
            # Bound local gradient and translation; the fold and its hidden return
            # receive the same continuous field even where their surface normals oppose.
            gradient = max(
                np.linalg.norm(np.diff(grid, axis=i), axis=3).max() for i in range(3)
            )
            gain = min(0.82, spacing * 0.32 / max(gradient, 1e-12))
            step = sum(w[:, None] * grid[index] for index, w in stencil(q))
            update = q - rest[ids] + gain * field_weight[:, None] * step
            q = (
                rest[ids]
                + update
                * np.minimum(
                    1, 0.012 / np.maximum(np.linalg.norm(update, axis=1), 1e-12)
                )[:, None]
            )
    result = destination.copy()
    result[ids] += (q - result[ids]) * field_weight[:, None]
    return result
