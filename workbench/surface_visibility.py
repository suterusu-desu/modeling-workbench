"""Area quadrature and outward visibility on a registered exterior surface."""

import numpy as np


def exposed(points, faces, millimetre):
    from .skin_transfer import EmbreeScene, TriangleMesh, cast, unit

    scene = EmbreeScene()
    _mesh = TriangleMesh(scene, points.astype("f4"), faces.astype("i4"))
    t = points[faces]
    area_n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normal = unit(area_n)
    centers = t.mean(1)
    visible = np.zeros(len(t), bool)
    for elevation in (0, 25, -25, 55, -55, 80, -80):
        for angle in (0, 90, -90, 180, 45, -45, 135, -135):
            yaw, pitch = np.deg2rad([angle, elevation])
            look = np.array(
                [
                    np.sin(yaw) * np.cos(pitch),
                    -np.cos(yaw) * np.cos(pitch),
                    np.sin(pitch),
                ]
            )
            todo = np.flatnonzero(~visible & ((normal * look).sum(1) > 0.35))
            if not len(todo):
                continue
            # Offset along the sampled ray, just outside its own triangle.
            fi, _, _ = cast(
                scene,
                centers[todo] + 0.02 * millimetre * look,
                np.broadcast_to(look, (len(todo), 3)),
            )
            visible[todo[fi < 0]] = True
    return visible


def areas(points, faces):
    tri = points[faces]
    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    lumped = np.bincount(
        faces.ravel(), weights=np.repeat(area / 3, 3), minlength=len(points)
    )
    return area, lumped


def weighted_percentile(values, weights, fraction):
    order = np.argsort(values)
    w = weights[order]
    return float(np.interp(fraction * w.sum(), np.cumsum(w) - 0.5 * w, values[order]))
