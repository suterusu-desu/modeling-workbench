"""Rigid portrait calibration from eye and nose stations, with independent facial holdouts."""

from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .audit import FRONTAL, read, save
from .surface import bindings
from ..hair_author.projection import Mesh, project


def calibrate(case, audit, destination):
    root = Path(case["neutral"]).parent.parent
    cameras = read(Path(case["baseline_hair"]) / "portrait-cameras.json")
    marks = np.load(Path(audit) / "landmarks.npz")
    with np.load(root / "lookdev/surface.npz") as g:
        mesh = Mesh(g["xyz"], g["triangles"])
    fit = [33, 133, 263, 362, 6, 168, 4, 1, 2, 98, 327, 129, 358]
    test = [70, 105, 336, 334, 234, 454, 172, 397, 152, 61, 291, 17, 50, 280]
    results = {}
    for view in FRONTAL:
        key = "face" if view == "front" else view
        cam = cameras[key]
        start = marks[view + "_render"][fit + test]
        target = marks[view + "_photo"][fit + test]
        host, b = bindings(mesh, cam, start)
        if (host < 0).any():
            raise ValueError("Calibration station misses the native face")
        xyz = np.einsum("ij,ijk->ik", b, mesh.xyz[mesh.tri[host]])
        center = xyz[: len(fit)].mean(0)
        pixel = project(cam, center)
        yaw, pitch = np.deg2rad([cam["yaw_deg"], cam["pitch_deg"]])

        def camera(params):
            ya, pa = np.array([yaw, pitch]) + params[:2]
            axis = np.array(
                [np.cos(ya) * np.cos(pa), np.sin(ya) * np.cos(pa), np.sin(pa)]
            )
            right = np.array([-np.sin(ya), np.cos(ya), 0.0])
            scale = cam["pixel_scale_per_m"] * np.exp(params[2])
            mat = np.stack((right, -np.cross(axis, right))) * scale
            return dict(
                cam,
                projection=np.column_stack(
                    (mat, pixel + params[3:] - mat @ center)
                ).tolist(),
                toward_camera=axis.tolist(),
                yaw_deg=float(np.rad2deg(ya)),
                pitch_deg=float(np.rad2deg(pa)),
                pixel_scale_per_m=float(scale),
            )

        def residual(t):
            return project(camera(t), xyz) - target

        result = least_squares(
            lambda t: residual(t)[: len(fit)].ravel(),
            np.zeros(5),
            bounds=([-0.11, -0.11, -0.05, -30, -30], [0.11, 0.11, 0.05, 30, 30]),
            loss="soft_l1",
            f_scale=2.0,
        )

        def error(t):
            a = np.linalg.norm(residual(t), axis=1)
            return dict(
                fit_median_px=float(np.median(a[: len(fit)])),
                heldout_median_px=float(np.median(a[len(fit) :])),
                heldout_p95_px=float(np.percentile(a[len(fit) :], 95)),
            )

        before, after = error(np.zeros(5)), error(result.x)
        # A camera cannot earn promotion solely by matching its training stations.
        use = (
            after["heldout_median_px"] < before["heldout_median_px"]
            and after["heldout_p95_px"] < before["heldout_p95_px"]
        )
        results[view] = dict(before=before, after=after, used=bool(use))
        if use:
            cameras[key] = camera(result.x)
            if view == "front":
                cameras["front"] = cameras[key]
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "portrait-cameras.json", cameras)
    save(dest / "calibration.json", results)
    return results
