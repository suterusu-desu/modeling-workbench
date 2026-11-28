"""Calibrate optical axes from the native pupil UV and author a continuous FACS performance."""

import json
from pathlib import Path

import numpy as np

from .calibration import Performer
from .runtime import Runtime, Surface, envelope


def eye_axis(points, surface):
    ids = np.concatenate(surface.faces)
    uv_radius = np.linalg.norm(surface.uv - 0.5, axis=1)
    pupil = points[np.unique(ids[uv_radius < uv_radius.min() + 0.02])].mean(0)
    # Fit the posterior sclera, avoiding the non-spherical cornea.
    shell = points[points[:, 0] < np.quantile(points[:, 0], 0.55)]
    center = np.linalg.lstsq(
        np.c_[2 * shell, np.ones(len(shell))], (shell**2).sum(1), rcond=None
    )[0][:3]
    v = pupil - center
    return np.degrees(np.arctan2(v[1:], v[0]))


def calibrate(bindings, dna, root):
    rt = Runtime(bindings, dna)
    root = Path(root)
    rot = np.array(
        json.loads((root / "lookdev/registration.json").read_text())["rotation"]
    )
    rest = rt.global_joints(rt.evaluate({})[0])
    inv = np.linalg.inv(rest)
    lookup = {
        rt.reader.getMeshName(i).split("_")[0]: Surface(rt.reader, i)
        for i in rt.reader.getMeshIndicesForLOD(0)
        if rt.reader.getMeshName(i).startswith(("eyeLeft_", "eyeRight_"))
    }
    neutral = {}
    report = {}
    for side, s in lookup.items():
        suffix = side[3]

        def axis(keys):
            out = rt.evaluate(keys)
            xyz = s.deform(rt.global_joints(out[0]) @ inv, out[2]) @ rt.to_blender @ rot
            return eye_axis(xyz, s)

        before = axis({})
        keys = [
            "CTRL_expressions.eyeLook" + d + suffix
            for d in ("Left", "Right", "Up", "Down")
        ]
        responses = np.array([(axis({k: 0.1}) - before) / 0.1 for k in keys]).T
        # Solve the two unilateral controls whose signs bring both axis components toward zero.
        import itertools

        best = None
        for pair in itertools.product((0, 1), (2, 3)):
            w = np.linalg.solve(responses[:, pair], -before)
            values = {keys[i]: float(np.clip(v, 0, 0.4)) for i, v in zip(pair, w)}
            err = np.linalg.norm(axis(values))
            if best is None or err < best[0]:
                best = (err, values)
        neutral.update(best[1])
        report[side] = {
            "before_deg": before.tolist(),
            "after_deg": axis(best[1]).tolist(),
        }
    joints = [rt.reader.getJointName(i) for i in range(rt.reader.getJointCount())]
    direct = {}
    for name in ("head", "neck_01", "neck_02"):
        q = rt.evaluate(
            {name + ".qx": 0.05, name + ".qw": float(np.sqrt(1 - 0.05**2))}
        )[0].reshape(-1, 10)
        direct[name] = float(np.linalg.norm(q[joints.index(name), 3:6]))
    (root / "calibration.json").write_text(
        json.dumps(
            dict(controls=neutral, axes=report, direct_quaternion_response=direct),
            indent=2,
        )
    )


def ease(t, start, end):
    u = float(np.clip((t - start) / (end - start), 0, 1))
    return u * u * (3 - 2 * u)


def beat(t, a, b, c, d):
    return ease(t, a, b) * (1 - ease(t, c, d))


def performance(t, fps, speech):
    from mathutils import Euler

    raw = {}

    def add(name, v):
        key = "CTRL_expressions." + name
        raw[key] = raw.get(key, 0.0) + float(v)

    suspicion = beat(t, 1.48, 1.91, 2.69, 3.18)
    smirk = beat(t, 2.98, 3.53, 4.11, 4.68)
    wince = beat(t, 6.56, 6.66, 6.77, 7.39)
    gaze = beat(t, -0.2, 0.24, 0.49, 0.66)
    for side in "LR":
        shift = 0 if side == "L" else 1 / fps
        blink = t - 0.91 - shift
        add(
            "eyeBlink" + side, envelope(blink) + (0.78 if side == "L" else 0.65) * wince
        )
        add("eyeLookRight" + side, 0.21 * gaze)
        add("eyeLookDown" + side, 0.035 * gaze)
        add(
            "browDown" + side,
            0.55 * suspicion + 0.05 * envelope(blink - 0.018) + 0.48 * wince,
        )
        add(
            "eyeSquintInner" + side,
            0.25 * suspicion + 0.06 * envelope(blink - 0.015) + 0.35 * wince,
        )
        add(
            "eyeCheekRaise" + side,
            0.07 * envelope(blink - 0.024)
            + (0.38 if side == "L" else 0.1) * smirk
            + 0.35 * wince,
        )
        add("jawClench" + side, 0.30 * suspicion)
        add("mouthCornerPull" + side, (0.55 if side == "L" else 0.13) * smirk)
        add("mouthDimple" + side, (0.32 if side == "L" else 0.05) * smirk)
        add(
            "noseNostrilDilate" + side,
            0.18 * wince + 0.10 * beat(t, 5.30, 5.55, 5.93, 6.20),
        )
        add("noseWrinkle" + side, 0.40 * wince)
    at = (t - 4.50) * speech["fps"]
    if 0 <= at < len(speech["frames"]):
        i = int(at)
        j = min(i + 1, len(speech["frames"]) - 1)
        mix = at - i
        fade = beat(t, 4.47, 4.58, 6.30, 6.46)
        for k, a in speech["frames"][i].items():
            name = k.removeprefix("CTRL_expressions_")
            if name == k:
                continue
            gain = 0.32 if name.startswith(("brow", "eye", "noseWrinkle")) else 0.92
            add(
                name,
                fade * gain * ((1 - mix) * a + mix * speech["frames"][j].get(k, a)),
            )
    # Head, neck_01 and neck_02 are the twelve quaternion inputs in this DNA.
    drift = np.sin(2.35 * t) * 0.65 * beat(t, -0.25, 0.40, 6.5, 7.47)
    angles = np.radians(
        [
            drift + 1.9 * smirk,
            1.25 * suspicion - 6.5 * wince,
            3.6 * gaze - 2.4 * suspicion + 2.2 * smirk,
        ]
    )
    qmap = {}
    for joint, fraction in (("head", 0.53), ("neck_02", 0.30), ("neck_01", 0.17)):
        q = Euler(angles * fraction).to_quaternion()
        qmap[joint] = q
        for axis in "xyzw":
            raw[joint + ".q" + axis] = getattr(q, axis)
    add("jawOpen", 0.22 * wince)
    return {
        k: float(np.clip(v, 0, 1)) if k.startswith("CTRL") else float(v)
        for k, v in raw.items()
    }, qmap


FPS = 50


COUNT = 375


def sequence(bindings, dna, root, apply_pose, render, *, preview=False, native=False):
    from .calibration import NativePerformer

    p = (NativePerformer if native else Performer)(bindings, dna, root)
    speech = json.loads((root / "speech.json").read_text())
    names = p.rt.names
    rows = []
    strengths = []
    psds = []
    quats = []
    import hashlib

    digest = hashlib.sha256()
    gaze = {}
    for i in [0, 49, 122, 191, 245, 277, 334, 374] if preview else range(COUNT):
        raw, neck = performance(i / FPS, FPS, speech)
        geom, out, used = p.evaluate(raw, neck)
        for values in out:
            digest.update(np.asarray(values, dtype="<f4").tobytes())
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
        "output_sha256": digest.hexdigest(),
        "dna_sha256": hashlib.sha256(Path(dna).read_bytes()).hexdigest(),
        "facial_evaluation": "raw DNA" if native else "calibrated authoring",
        "speech_frames": len(speech["frames"]),
    }
    (root / "performance.json").write_text(json.dumps(receipt, indent=2))
