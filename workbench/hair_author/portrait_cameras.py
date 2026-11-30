"""Fit review-camera extrinsics to facial landmarks independently of the hair silhouette."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .cameras import axes
from .fields import save_json


def fit(camera, view, marks, curves):
    def mean(name):
        return np.mean(curves[name].reshape(-1, 3), axis=0)

    nose = (mean("crv_nostril_r") + mean("crv_nostril_l")) / 2
    features = {"lip_seam": mean("pt_lip_upper_inner_m"), "nose_base": nose}
    if view.startswith("front"):
        features.update(pupil_left=mean("crv_iris_r"), pupil_right=mean("crv_iris_l"))
    else:
        features["pupils"] = mean("crv_iris_l" if view == "left" else "crv_iris_r")
    for side, key in (("r", "left"), ("l", "right")):
        ear = curves[
            "crv_ear_outer_helix_l" if side == "l" else "ear_outer_helix_r"
        ].reshape(-1, 3)
        for label, index in (
            ("top", np.argmax(ear[:, 2])),
            ("bottom", np.argmin(ear[:, 2])),
        ):
            name = "ear_" + label
            if view.startswith("front"):
                features[name + "_" + key] = ear[index]
            elif (view == "left") == (side == "l"):
                features[name] = ear[index]
    names = [k for k in features if k in marks]
    xyz = np.array([features[n] for n in names])
    xy = np.array([marks[n] for n in names])
    src = np.array(camera["projection"])
    theta = camera["yaw_deg"]
    initial = np.array(
        [theta, camera["pitch_deg"], camera["pixel_scale_per_m"], *src[:, 3]]
    )
    constraints = 33 if view.startswith("front-") else 3

    def predict(a):
        m, _ = axes(a[0], a[1])
        return (xyz @ m.T) * a[2] + a[3:]

    def residual(a):
        return (predict(a) - xy).ravel()

    lo = [theta - constraints, -15, 0.79 * initial[2], -np.inf, -np.inf]
    hi = [theta + constraints, 15, 1.24 * initial[2], np.inf, np.inf]
    result = least_squares(
        residual, initial, bounds=(lo, hi), loss="soft_l1", f_scale=9, x_scale="jac"
    )
    yaw, pitch, scale, tx, ty = result.x
    m, axis = axes(yaw, pitch)
    updated = dict(
        camera,
        projection=np.c_[m * scale, [tx, ty]].tolist(),
        toward_camera=axis.tolist(),
        yaw_deg=yaw,
        pitch_deg=pitch,
        pixel_scale_per_m=scale,
    )
    evidence = {
        "landmarks": names,
        "before_px": np.linalg.norm(predict(initial) - xy, axis=1).tolist(),
        "after_px": np.linalg.norm(predict(result.x) - xy, axis=1).tolist(),
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "pixels_per_m": scale,
    }
    return updated, evidence


def prepare(folder):
    folder = Path(folder)
    case = json.loads((folder / "case.json").read_text())
    cams = json.loads((folder / "cameras.json").read_text())
    marks = json.loads(
        (Path(case["references"]["face"]).parents[1] / "normalization.json").read_text()
    )["views"]
    review = dict(cams)
    audit = {}
    with np.load(Path(case["floor"]) / "scan-landmarks.npz") as lm:
        for view in ("front", "left", "right", "front-left", "front-right"):
            review[view], audit[view] = fit(cams[view], view, marks[view]["after"], lm)
    review["face"] = review["front"]
    save_json(folder / "portrait-cameras.json", review)
    save_json(folder / "portrait-camera-audit.json", audit)
    return audit
