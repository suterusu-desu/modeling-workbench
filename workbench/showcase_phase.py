"""Fit one monotone closure progression to the registered half-aperture measurements."""

import json
from pathlib import Path
import numpy as np
from .dna_runtime import controls
from .video_parity import margin_error


def fit(root, refs):
    root, refs = Path(root), Path(refs)
    lines = np.load(root / "poses/upper-margin.npz")
    cameras = json.loads((refs / "cameras.json").read_text())
    costs = {}
    for f in range(32, 41):
        u = controls(f)["CTRL_expressions.eyeBlinkL"]
        if u > 0.75:
            continue
        errors = []
        for track in refs.glob("ref-blink-*/motion.npz"):
            a = np.load(track)
            profile = "left" in track.parent.name
            scale, offset = cameras["profile" if profile else "front"]
            line = lines[str(f)]
            result = margin_error(
                line,
                np.arange(len(line)),
                dict(scale=scale, offset=offset),
                a["x"],
                a["curves"][2, 0],
                profile=profile,
            )
            errors.append(result["mae_px"])
        costs[u] = float(np.mean(errors))
    best = min(costs, key=costs.get)
    file = root / "calibration.json"
    data = json.loads(file.read_text())
    data["half_phase_advance"] = min(0.245, max(0, best - 0.5))
    data["half_phase_fit_cost_px"] = costs
    file.write_text(json.dumps(data, indent=2))
