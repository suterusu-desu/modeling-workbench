"""Evaluate and render both cameras at each exposure of the 7.5 second performance."""

import json
import numpy as np
from .showcase_geometry import Performer
from .showcase_pose import performance, eye_axis

FPS = 50
COUNT = 375


def sequence(bindings, dna, root, apply_pose, render, *, preview=False):
    p = Performer(bindings, dna, root)
    speech = json.loads((root / "speech.json").read_text())
    names = p.rt.names
    rows = []
    strengths = []
    psds = []
    quats = []
    gaze = {}
    for i in [0, 49, 122, 191, 245, 277, 334, 374] if preview else range(COUNT):
        raw, neck = performance(i / FPS, FPS, speech)
        geom, out, used = p.evaluate(raw, neck)
        if i in (0, 15, 50, 125, 200, 275, 340, 374):
            gaze[i] = {
                k: eye_axis(geom[k], p.parts[k]).tolist()
                for k in ("eyeLeft", "eyeRight")
            }
        apply_pose(dict(**geom, weights=out[3]), "B")
        for view in ("front", "three-quarter"):
            render(
                root / ("preview" if preview else "frames") / view / f"{i:04}.png", view
            )
        rows.append([used.get(k, 0.0) for k in names])
        strengths.append(out[3])
        psds.append(out[1])
        quats.append([[q.w, q.x, q.y, q.z] for q in neck.values()])
    if preview:
        return
    np.savez_compressed(
        root / "performance.npz",
        controls=rows,
        names=names,
        wrinkles=strengths,
        psds=psds,
        neck=quats,
    )
    receipt = {
        "fps": FPS,
        "frames": COUNT,
        "duration": COUNT / FPS,
        "eyes_deg": gaze,
        "face_inputs": sum(k.startswith("CTRL_expressions.") for k in names),
        "active_face_inputs": int(
            (np.ptp(np.array(rows)[:, :-12], axis=0) > 0.0001).sum()
        ),
        "active_psds": int((np.ptp(psds, axis=0) > 0.0001).sum()),
        "active_maps": int((np.ptp(strengths, axis=0) > 0.0001).sum()),
        "max_quaternion_norm_error": float(
            np.max(abs(np.linalg.norm(quats, axis=2) - 1))
        ),
        "runtime": p.rt.version,
        "speech_frames": len(speech["frames"]),
    }
    (root / "performance.json").write_text(json.dumps(receipt, indent=2))
