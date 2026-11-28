"""Transfer measured neutral margin discrepancies into the Character sculpt handles."""

import json
from pathlib import Path
import numpy as np


def plan(pilot, fit, output):
    pilot, output = Path(pilot), Path(output)
    frame = np.array(json.loads((pilot / "input/export.json").read_text())["frame"])
    reg = json.loads((pilot / "lookdev/registration.json").read_text())
    rot = np.array(reg["rotation"])
    src = json.loads(Path(fit).read_text())["landmarks"]
    source = (
        np.array([src[str(i)] for i in range(36, 48)]) @ frame[:3, :3].T + frame[:3, 3]
    )
    marks = np.array(json.loads((output / "inspect-ue.json").read_text())["landmarks"])
    world = 0.01 * marks[:, [1, 0, 2]] @ rot + reg["translation"]
    trace = (
        np.load(pilot / "poses/upper-margin.npz")["24"] @ frame[:3, :3].T + frame[:3, 3]
    )
    order = trace[:, 1].argsort()
    trace = trace[order]
    pose = np.load(pilot / "poses/neutral.npz")
    edits = []
    for side, upper, corners, crease in (
        ("Left", 20, (19, 18), (36, 35)),
        ("Right", 44, (33, 22), (52, 51)),
    ):
        side_marks = source[6:10] if side == "Left" else source[:4]
        side_marks = side_marks[side_marks[:, 1].argsort()]
        center = pose["eye" + side].mean(0)
        order_y = world[upper, 1]
        # The stored trace is the anatomical left eye; evaluate the opposite margin
        # at its corresponding offset relative to the neutral globe center.
        y = pose["eyeLeft"].mean(0)[1] + (order_y - center[1]) * (
            1 if side == "Left" else -1
        )
        native_z = np.interp(y, trace[:, 1], trace[:, 2])
        target_z = np.interp(order_y, side_marks[:, 1], side_marks[:, 2])
        dz = target_z - native_z

        def add(i, dz):
            delta = np.array([0.0, 0.0, dz]) @ rot.T * 100
            edits.append(
                dict(index=i, delta=delta[[1, 0, 2]].tolist(), capture_dz_mm=1000 * dz)
            )

        add(upper, dz)
        for i in crease:
            add(i, dz * 0.55)
        for i in corners:
            target = side_marks[np.argmin(abs(side_marks[:, 1] - world[i, 1]))]
            add(i, float(target[2] - world[i, 2]))
    (output / "lid-sculpt.json").write_text(json.dumps(edits, indent=2))
    return edits
