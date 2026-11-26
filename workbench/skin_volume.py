"""Opening of the scanned solid removes thin hair growing in arbitrary directions."""

import numpy as np
from scipy import ndimage as ndi
from .skin_transfer import cast, unit


def opened_surface(points, region, scene, normals, scale):
    ids = np.flatnonzero(region > 0)
    if not len(ids):
        return points.copy()
    # Grid only around the chosen tissue. Rays start in front of the entire
    # original head so occupancy stays correct even when the crop starts inside.
    pitch = 0.0007 * scale
    radius = 0.0032 * scale
    padding = 2 * radius + 2 * pitch
    low = points[ids].min(0) - padding
    high = points[ids].max(0) + padding
    nx, ny, nz = np.ceil((high - low) / pitch).astype(int) + 1
    x, z = np.meshgrid(
        low[0] + pitch * np.arange(nx), low[2] + pitch * np.arange(nz), indexing="ij"
    )
    origins = np.column_stack(
        (x.ravel(), np.full(x.size, points[:, 1].min() - 0.01), z.ravel())
    )
    direction = np.tile([0.0, 1.0, 0.0], (len(origins), 1))
    rays = np.arange(len(origins))
    crossing = np.zeros((nx * nz, ny), np.int16)
    for _ in range(64):
        face, _, t = cast(scene, origins[rays], direction[rays])
        keep = face >= 0
        rays = rays[keep]
        if not len(rays):
            break
        y = origins[rays, 1] + t[keep]
        index = np.ceil((y - low[1]) / pitch).astype(int)
        keep = index < ny
        rays, index, y, face = rays[keep], index[keep], y[keep], face[face >= 0][keep]
        # Enter the scanned solid at a front face and leave at a back face.
        crossing[rays, np.maximum(index, 0)] += np.where(normals[face, 1] < 0, 1, -1)
        origins[rays, 1] = y + pitch * 0.025
        if not len(rays):
            break
    else:
        raise ValueError("Source has unresolved ray layers in skin volume")
    solid = (
        np.cumsum(crossing, axis=1, dtype=np.int16)
        .reshape(nx, nz, ny)
        .transpose(0, 2, 1)
        > 0
    )
    eroded = ndi.distance_transform_edt(solid) > radius / pitch
    if not np.any(eroded):
        raise ValueError("No continuous skin behind the fringe")
    # Distance to the eroded core minus the dilation radius is the signed
    # distance to the opened exterior in the tissue band.
    sd = ndi.distance_transform_edt(~eroded).astype("f4")
    sd = ndi.gaussian_filter(sd, 0.85) * pitch - radius
    coords = ((points[ids] - low) / pitch).T
    dist = ndi.map_coordinates(sd, coords, order=1, mode="nearest")
    gradient = np.column_stack(
        [
            ndi.map_coordinates(
                np.gradient(sd, axis=i), coords, order=1, mode="nearest"
            )
            for i in range(3)
        ]
    )
    clean = points.copy()
    clean[ids] -= unit(gradient) * (np.maximum(dist, 0) * region[ids])[:, None]
    return clean
