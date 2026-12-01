"""Register a portrait from visible facial features independently of the hair outline."""

from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from ..likeness_audit.surface import bindings
from ..tripo_workflow import packs
from .cameras import axes
from .projection import Mesh, project

# Anatomical bridge, alae, inner/outer canthi and mouth corners. Hold out
# the nose tip, lip midline, chin and brow stations from the camera solve.
FIT = (6, 4, 98, 327, 33, 133, 362, 263, 61, 291)
CHECK = (1, 13, 14, 152, 70, 300, 105, 334)


def calibrated(camera, points, photo):
    x0 = np.array(
        [
            camera["yaw_deg"],
            camera["pitch_deg"],
            camera["pixel_scale_per_m"],
            *np.asarray(camera["projection"])[:, 3],
        ]
    )

    def predicted(x):
        axis, _ = axes(x[0], x[1])
        return points @ axis.T * x[2] + x[3:]

    fit = least_squares(
        lambda x: (predicted(x) - photo).ravel(),
        x0,
        bounds=(
            x0 - [32, 15, x0[2] * 0.22, 350, 280],
            x0 + [32, 15, x0[2] * 0.22, 350, 280],
        ),
        x_scale=[12, 4, 300, 60, 50],
        loss="soft_l1",
        f_scale=4,
    )
    yaw, pitch, scale, tx, ty = fit.x
    axis, toward = axes(yaw, pitch)
    return dict(
        camera,
        projection=np.c_[axis * scale, [tx, ty]].tolist(),
        toward_camera=toward.tolist(),
        pixel_scale_per_m=scale,
        yaw_deg=yaw,
        pitch_deg=pitch,
    )


def observe(root):
    """Run only in the optional, existing photographic landmark environment."""
    from ..likeness_audit.features import Landmarks, rgb

    root = Path(root)
    cfg = packs.read(root / "case.json")
    model = Landmarks()
    try:
        paths = [
            Path(cfg["pack"]) / "normalized/front-left.png",
            root / "witness/studio/front-left.png",
        ]
        observations = [model(rgb(p)) for p in paths]
        if any(m is None for m in observations):
            raise ValueError("Missing three-quarter face detection")
        packs.write(
            root / "witness/face-landmarks.json",
            {
                "front-left": {
                    "photo": observations[0].tolist(),
                    "rendered": observations[1].tolist(),
                }
            },
        )
    finally:
        model.close()


def fit(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    src = Path(cfg["bakeoff"])
    cams = packs.read(src / "cage/carved/cameras.json")
    cam = cams["front-left"]
    obs = packs.read(root / "witness/face-landmarks.json")["front-left"]
    with np.load(Path(cfg["floor"]) / "lookdev/surface.npz") as f:
        mesh = Mesh(f["xyz"], f["triangles"])
    photo = np.asarray(obs["photo"])
    old = np.asarray(obs["rendered"])
    indices = np.array(FIT + CHECK)
    ids, bc = bindings(mesh, cam, old[indices])
    if (ids < 0).any():
        raise ValueError("Facial camera witness misses native head")
    xyz = np.einsum("ij,ijk->ik", bc, mesh.xyz[mesh.tri[ids]])
    new = calibrated(cam, xyz[: len(FIT)], photo[list(FIT)])
    check = xyz[len(FIT) :]
    target = photo[list(CHECK)]
    errors = lambda camera: np.linalg.norm(project(camera, check) - target, axis=1)
    before, after = errors(cam), errors(new)
    if np.median(after) >= np.median(before) * 0.75:
        raise ValueError("Independent facial landmarks do not support re-registration")
    cams["front-left"] = new
    packs.write(root / "studio-cameras.json", cams)
    packs.write(
        root / "camera-audit.json",
        {
            "view": "front-left",
            "fit_landmarks": FIT,
            "held_out_landmarks": CHECK,
            "old_yaw_deg": cam["yaw_deg"],
            "new_yaw_deg": new["yaw_deg"],
            "held_out_before_px": before.tolist(),
            "held_out_after_px": after.tolist(),
            "before_median_px": float(np.median(before)),
            "after_median_px": float(np.median(after)),
        },
    )
