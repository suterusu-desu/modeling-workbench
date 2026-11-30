"""Visible pixel-to-triangle correspondence in the calibrated orthographic cameras."""

import numpy as np
from .features import similarity
from ..hair_author.projection import project
from ..skin_transfer import cast


def bindings(mesh, cam, xy):
    xy = np.array(xy, dtype=float)
    mat = np.array(cam["projection"])
    axis = np.array(cam["toward_camera"])
    plane = (xy - mat[:, 3]) @ np.linalg.pinv(mat[:, :3]).T
    far = (mesh.xyz @ axis).max() + 0.2
    start = plane + (far - plane @ axis)[:, None] * axis
    ids, bc, _ = cast(mesh.scene, start, np.broadcast_to(-axis, start.shape))
    return ids, bc


def track_polyline(mesh, current, camera, line, target_camera=None):
    xy = np.array(line, dtype=float)
    center = xy.mean(0)
    for fraction in (0, 0.025, 0.055, 0.09, 0.16):
        query = xy + (center - xy) * fraction
        ids, bc = bindings(mesh, camera, query)
        if (ids >= 0).all():
            break
    if (ids < 0).any():
        raise ValueError("Pinna annotation does not hit the native head")
    old = np.einsum("ni,nij->nj", bc, mesh.xyz[mesh.tri[ids]])
    new = np.einsum("ni,nij->nj", bc, current[mesh.tri[ids]])
    return xy + project(target_camera or camera, new) - project(camera, old)


def aligned_original(original, marks, target_marks, shape):
    import cv2
    from .features import FIVE

    affine = similarity(marks[FIVE], target_marks[FIVE])
    image = cv2.warpAffine(original, affine, shape[::-1], borderValue=(204, 204, 204))
    return image, marks @ affine[:, :2].T + affine[:, 2], affine
