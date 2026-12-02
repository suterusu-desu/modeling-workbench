"""Fit native Character handles to labelled pixels in frozen orthographic cameras."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares

from ..tripo_workflow import packs


def camera(spec, calibrated):
    yaw, pitch = np.radians(spec["angles"])
    forward = np.array(
        [np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)]
    )
    right = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    # UE editable positions are centimetres with +Y anterior; FBX cameras use metres and -Y.
    return (
        np.stack([right, -np.cross(forward, right)])
        * [0.01, -0.01, 0.01]
        * calibrated["px_per_m"]
    ), np.array(calibrated["translation_px"])


def landmarks_plate(root, indices):
    root = Path(root)
    base = packs.read(root / "inspect-ue.json")
    spec = packs.read(root / "sculpt-photography.json")
    calibrated = packs.read(root / "photography-inspect/cameras.json")
    for name, view in spec["views"].items():
        matrix, offset = camera(view, calibrated[name])
        image = Image.open(view["photo"]).convert("RGB")
        draw = ImageDraw.Draw(image)
        for i in indices:
            xyz = base["landmarks"][i]
            if (name == "left" and xyz[0] < -0.5) or (name == "right" and xyz[0] > 0.5):
                continue
            x, y = np.rint(matrix @ xyz + offset).astype(int)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline="aqua")
            draw.text(
                (x + 2, y - 13),
                str(i),
                fill="yellow",
                stroke_width=1,
                stroke_fill="black",
            )
        image.save(root / "photography-inspect" / (name + "-handles.png"))


def solve(root):
    root = Path(root)
    base = packs.read(root / "inspect-ue.json")
    spec = packs.read(root / "sculpt-photography.json")["views"]
    calibrated = packs.read(root / "photography-inspect/cameras.json")
    request = packs.read(root / "ray-observations.json")
    result, rows = [], []
    for handle in request["handles"]:
        i = handle["index"]
        seed = np.asarray(base["landmarks"][i])
        mats, rhs = [], []
        for name, point in handle["pixels"].items():
            matrix, offset = camera(spec[name], calibrated[name])
            mats.append(matrix)
            rhs.append(np.asarray(point) - offset - matrix @ seed)
        if len(mats) < 2:
            raise ValueError(f"Handle {i} lacks independent rays")
        design = np.vstack(mats)
        if np.linalg.matrix_rank(design) < 3:
            raise ValueError(f"Handle {i} lacks independent rays")
        # Solve displacement in mm. Bounds encode the art brief and forbid unrelated axis drift.
        design = design / 10
        delta = least_squares(
            lambda d, matrix, target: matrix @ d - target,
            np.clip(np.zeros(3), *handle["bounds_mm"]),
            args=(design, np.concatenate(rhs)),
            bounds=handle["bounds_mm"],
            loss="soft_l1",
            f_scale=2.0,
        ).x
        solution = seed + delta / 10
        errors = {}
        for (name, point), m, residual in zip(
            handle["pixels"].items(), mats, rhs, strict=True
        ):
            errors[name] = {
                "observed": point,
                "before_px": float(np.linalg.norm(residual)),
                "after_px": float(np.linalg.norm(m @ delta / 10 - residual)),
            }
        rows.append(
            {
                "index": i,
                "delta_mm": delta.tolist(),
                "observations": errors,
                "ray_condition": float(np.linalg.cond(design)),
            }
        )
        result.append(
            {"index": i, "target_cm": solution.tolist(), "region": handle["region"]}
        )
    packs.write(
        root / "sculpt-targets.json", {"asset": base["asset"], "targets": result}
    )
    packs.write(root / "ray-fit.json", {"handles": rows})


def reopen_audit(root):
    """Measure actual persisted vertices and handles in the original photographic frame."""
    from scipy.spatial import cKDTree

    root = Path(root)
    floor = Path(packs.read(root / "pass.json")["floor"])
    before = np.asarray(packs.read(root / "inspect-ue.json")["landmarks"])
    reopened = packs.read(root / "reopen-ue.json")
    final = np.asarray(reopened["landmarks"])
    cameras = packs.read(root / "photography-inspect/cameras.json")
    views = packs.read(root / "sculpt-photography.json")["views"]
    targets = {
        t["index"]: t for t in packs.read(root / "sculpt-targets.json")["targets"]
    }
    summary, residuals = [], {"inspect": {}, "reopen": {}}
    observations = packs.read(root / "ray-observations.json")
    for handle in observations["handles"]:
        i = handle["index"]
        requested = 10 * (np.array(targets[i]["target_cm"]) - before[i])
        achieved = 10 * (final[i] - before[i])
        row = dict(
            index=i,
            region=handle["region"],
            requested_mm=requested.tolist(),
            reopened_mm=achieved.tolist(),
            residual_mm=(requested - achieved).tolist(),
            photo={},
        )
        for view, xy in handle["pixels"].items():
            proj, shift = camera(views[view], cameras[view])
            for stage, points in (("inspect", before), ("reopen", final)):
                error = proj @ points[i] + shift - xy
                residuals[stage].setdefault(view, {})[str(i)] = error.tolist()
                row["photo"].setdefault(view, {})[stage + "_px"] = error.tolist()
        summary.append(row)
    for stage, data in residuals.items():
        packs.write(root / ("photography-" + stage) / "residuals.json", data)
    with (
        np.load(floor / "lookdev/surface.npz") as original,
        np.load(root / "lookdev/surface.npz") as result,
    ):
        a, b = original["xyz"], result["xyz"]
    drift = np.linalg.norm(a - b, axis=1) * 1000
    tree = cKDTree(a)
    protection = {}
    with np.load(floor / "scan-landmarks.npz") as lm:
        for region in ("eyelid", "ear_", "nostril", "brow"):
            sample = np.vstack([lm[k] for k in lm if region in k])
            idx = tree.query(sample)[1]
            protection[region] = {
                "p95_mm": float(np.percentile(drift[idx], 95)),
                "max_mm": float(drift[idx].max()),
            }
    exterior = drift[np.load(root / "lower-face-support.npy") == 0]
    result = dict(
        asset=reopened["asset"],
        regions=summary,
        photographic_method=observations["method"],
        protected_surface=protection,
        stationary_vertices=len(exterior),
        stationary_max_mm=float(exterior.max()),
        source_dna_sha256=packs.sha(floor / "veteran_head.dna"),
        dna_sha256=packs.sha(root / "veteran_head.dna"),
    )
    profile = packs.read(root / "pass.json").get("inner_lip_profile")
    if profile:
        from ..hair_author.projection import Mesh
        from .native_frame import profile_gaps

        with np.load(root / "lookdev/surface.npz") as surface:
            mesh = Mesh(surface["xyz"], surface["triangles"])
        face_ids, _ = mesh.raster(profile["camera"], profile["box"])
        result["profile_lip_seal"] = {
            **packs.read(root / "lip-profile-solve.json"),
            "reopened_background_pixels": profile_gaps(face_ids >= 0),
            "box": profile["box"],
        }
    packs.write(root / "reopened-fit-audit.json", result)
    packs.write(root / "measurements.json", result)
    packs.write(
        root / "registration-audit.json",
        dict(
            cameras=cameras,
            registration_donor=str(floor),
            identical_scan_transform=packs.sha(root / "lookdev/registration.json")
            == packs.sha(floor / "lookdev/registration.json"),
        ),
    )
    return result
