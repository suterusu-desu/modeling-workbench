"""Register and freeze orthographic head cameras using only visible iris and nasal anchors."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..hair_author.projection import project
from ..skin_transfer import cast

# MediaPipe iris centers, midline nasal bridge and the nasal base.
RIGID = {468, 473, 168, 6, 197, 195, 2, 97, 326, 98, 327, 94}


def raw_camera(capture, frame, size):
    matrix = np.asarray(capture["matrix_world"])
    frame = np.asarray(frame)
    scale = size / capture["ortho_span_m"]
    plane = np.stack([matrix[:3, 0], -matrix[:3, 1]]) * scale
    projection = np.column_stack(
        (plane, size / 2 - 0.5 - plane @ matrix[:3, 3])
    ) @ np.linalg.inv(frame)
    direction = frame[:3, :3] @ matrix[:3, 2]
    return {
        "projection": projection.tolist(),
        "size": [size, size],
        "toward_camera": (direction / np.linalg.norm(direction)).tolist(),
        "pixel_scale_per_m": float(np.linalg.norm(projection[0, :3])),
    }


def surface_anchors(mesh, cam, pixels):
    matrix = np.asarray(cam["projection"])
    toward = np.asarray(cam["toward_camera"])
    plane = (np.asarray(pixels) - matrix[:, 3]) @ np.linalg.pinv(matrix[:, :3]).T
    origins = (
        plane + (np.max(mesh.xyz @ toward) + 0.1 - plane @ toward)[:, None] * toward
    )
    ids, _, distance = cast(
        mesh.scene, origins, np.broadcast_to(-toward, origins.shape)
    )
    if np.any(ids < 0):
        raise ValueError("A measured upper-face anchor missed the native skin")
    return origins - distance[:, None] * toward


def fit_camera(seed, landmarks, observations, *, angle_limit_deg=12):
    """Solve camera rotation, uniform scale and origin without using the evaluated features."""
    keys = list(observations)
    if len(keys) < 3 or not set(keys) <= RIGID or not {468, 473}.intersection(keys):
        raise ValueError("Provide visible iris and nasal anchors only")
    xyz = np.array([landmarks[k] for k in keys])
    target = np.array([observations[k] for k in keys])
    centroid = xyz.mean(0)
    p = np.asarray(seed["projection"])[:, :3]
    old_scale = np.linalg.norm(p[0])
    basis = p / old_scale
    limit = np.deg2rad(angle_limit_deg)
    # A profile may supply just the near iris, bridge and subnasale. That
    # three-point triangle cannot independently identify camera roll and yaw.
    frozen = len(keys) < 5

    def geometry(params):
        rot = Rotation.from_rotvec(params[:3]).as_matrix()
        return (old_scale * np.exp(params[3])) * (basis @ rot)

    def residual(params):
        delta = (xyz - centroid) @ geometry(params).T - (target - target.mean(0))
        return delta.ravel()

    if frozen:
        flat = (xyz - centroid) @ p.T
        scale = np.sum(flat * (target - target.mean(0))) / np.sum(flat**2)
        params = np.array([0.0, 0.0, 0.0, np.log(scale)])
    else:
        lo = [-limit] * 3 + [np.log(0.75)]
        hi = [limit] * 3 + [np.log(1.25)]
        params = least_squares(
            residual, np.zeros(4), bounds=(lo, hi), loss="soft_l1", f_scale=2.0
        ).x
    a = geometry(params)
    b = target.mean(0) - a @ centroid
    facing = np.cross(a[1], a[0])
    cam = dict(
        seed,
        projection=np.column_stack((a, b)).tolist(),
        toward_camera=(facing / np.linalg.norm(facing)).tolist(),
        pixel_scale_per_m=float(np.linalg.norm(a[0])),
    )
    error = project(cam, xyz) - target
    return cam, dict(
        anchors=keys,
        observed=target.tolist(),
        source_xyz_m=xyz.tolist(),
        residual_px=error.tolist(),
        seed_rotation_frozen=frozen,
        rotation_delta_deg=np.degrees(params[:3]).tolist(),
        uniform_scale=float(np.exp(params[3])),
    )
