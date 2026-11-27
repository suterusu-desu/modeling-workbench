"""Resolve compressed interior chart edges while preserving the two measured eye apertures."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from .skin_transfer import EmbreeScene, TriangleMesh, cast


def fair_orbits(
    current, rest, quads, raw, faces, landmarks, apertures, lining, lid_strength=1.0, *, direct=False
):
    """Reparameterize the frontal surface around a fixed aperture and lift it onto skin.

    This is a proposed displacement. The caller advances to it with Blender's native
    contact test, including the rolled posterior lid, before writing the fitted cage.
    """
    edges = np.unique(
        np.sort(
            np.stack((quads, np.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2), axis=1
        ),
        axis=0,
    )
    i, j = np.concatenate((edges, edges[:, ::-1])).T
    weight = 1 / np.linalg.norm(rest[i] - rest[j], axis=1).clip(1e-8)
    adjacency = coo_matrix((weight, (i, j)), shape=(len(rest), len(rest))).tocsr()
    lap = diags(np.asarray(adjacency.sum(1)).ravel()) - adjacency
    pinned = np.unique(quads[lining])
    span = np.linalg.norm(landmarks[45] - landmarks[36])
    pitch = span / 450
    xz = current[:, [0, 2]]
    bridge = landmarks[27, [0, 2]].copy()
    bridge[1] += span * 0.012
    charts = [(bridge, np.array([0.15, 0.09]) * span)]
    for upper, lower in apertures.values():
        contour = np.vstack((upper, lower))
        center = (contour.max(0) + contour.min(0)) / 2
        charts.append((center, np.array([0.96, 0.44]) * np.ptp(contour[:, 0])))

    scene = EmbreeScene()
    mesh = TriangleMesh(scene, raw, faces)
    goal = current.copy()
    if not 0 <= lid_strength <= 1:
        raise ValueError("Orbital fairing strength must be between zero and one")
    for chart_index, (center, radius) in enumerate(charts):
        active = (((xz - center) / radius) ** 2).sum(1) < 1
        active &= rest[:, 1] < -0.052
        active[pinned] = False
        ids = np.flatnonzero(active)
        if not len(ids):
            continue
        boundary_rhs = -lap[ids][:, ~active] @ xz[~active]
        chart = spsolve(lap[ids][:, ids].tocsc(), boundary_rhs)
        if direct:
            origins = np.column_stack((chart[:, 0], np.full(len(chart), raw[:, 1].min() - span), chart[:, 1]))
            hits, _, depth = cast(scene, origins, np.broadcast_to([0, 1, 0], origins.shape))
            if np.any(hits < 0):
                raise ValueError("Ordered orbital chart misses the original master")
            y = origins[:, 1] + depth
        else:
            low = chart.min(0) - 5 * pitch
            grid = [
                np.arange(lo, hi + 6 * pitch, pitch) for lo, hi in zip(low, chart.max(0))
            ]
            xx, zz = np.meshgrid(*grid)
            start = raw[:, 1].min() - 0.01
            rays = np.column_stack((xx.ravel(), np.full(xx.size, start), zz.ravel()))
            hits, _, depth = cast(scene, rays, np.broadcast_to([0, 1, 0], rays.shape))
            wall = (start + depth).reshape(xx.shape)
            missing = (hits < 0).reshape(xx.shape)
            if missing.all():
                raise ValueError("Orbital chart misses registered skin")
            if missing.any():
                nearest = distance_transform_edt(
                    missing, return_distances=False, return_indices=True
                )
                wall[missing] = wall[tuple(nearest[:, missing])]
            sample = (chart - low) / pitch
            y = map_coordinates(gaussian_filter(wall, 1.75), sample[:, ::-1].T, order=1)
        proposed = np.column_stack((chart[:, 0], y, chart[:, 1]))
        distance = np.where(active, 4, 0)
        for _ in range(4):
            np.minimum.at(distance, i, distance[j] + 1)
        goal[ids] += (
            (1.0 if chart_index == 0 else lid_strength)
            * np.minimum(1, distance[ids] / 4)[:, None]
            * (proposed - current[ids])
        )
    return goal
