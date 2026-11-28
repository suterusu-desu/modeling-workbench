"""Balance conjugate excursion and center the limbus without toeing the globes inward."""

import json
from pathlib import Path
import numpy as np


def balance(root):
    root = Path(root)
    path = root / "calibration.json"
    cal = json.loads(path.read_text())
    audit = json.loads((root / "optical-verification.json").read_text())["after"]
    neutral = np.load(root / "poses/neutral.npz")
    gains = {}
    offsets = {}
    for direction in ("Left", "Right"):
        angles = {
            eye: abs(
                measure["yaw_pitch_deg"][0] - audit["neutral"][eye]["yaw_pitch_deg"][0]
            )
            for eye, measure in audit["gaze-" + direction.lower()].items()
        }
        goal = np.mean(list(angles.values()))
        for eye, response in angles.items():
            gains["CTRL_expressions.eyeLook" + direction + eye[3]] = float(
                goal / response
            )
    for eye, measurement in audit["neutral"].items():
        radius = float(np.ptp(neutral[eye][:, 1]) / 2)
        fraction = measurement["pupil_fraction_across_visible_globe"]
        # Correct apparent decentration on the actual aperture, with the owner's
        # 3-degree lateral limbus offset as the allowed translation at the cornea.
        offsets[eye] = float(
            1000
            * np.clip(
                (0.5 - fraction) * 2 * radius,
                -radius * np.tan(np.deg2rad(3)),
                radius * np.tan(np.deg2rad(3)),
            )
        )
    cal.update(gaze_gains=gains, globe_lateral_shift_mm=offsets)
    path.write_text(json.dumps(cal, indent=2))
