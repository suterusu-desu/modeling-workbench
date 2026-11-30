"""Transfer only observed fine pigment from QA-qualified cardinal scan photography."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import concept_lock
from ..tripo_workflow import bakeoff


def capture_frame(root):
    report = json.loads((Path(root) / "input/export.json").read_text())
    height = report["height_m"]
    width = height / 0.74
    return np.array([0.0, 0.0, height * 0.5 - 0.06 * width]), width


def prepare(project, root):
    project, root = Path(project), Path(root)
    out = root / "photography"
    out.mkdir(exist_ok=True)
    center, width = capture_frame(root)
    angles = {"front": 0, "left-profile": 90, "right-profile": -90, "back": 180}
    geo = root / "lookdev/surface.npz"
    base = root / "lookdev/albedo-observed.png"
    if not base.is_file():
        base = root / "lookdev/albedo.png"
    concept_lock.guides(geo, base, out, center, width, 1024, angles=angles)
    # project_views expects a frozen registered surface alongside its guides.
    import shutil

    shutil.copyfile(geo, out / "surface.npz")
    plates, records = bakeoff.qualified_pack_plates(project, "head-clean", 1384)
    folder = project / "turnaround/tripo-v2/head-clean"
    marks = json.loads((folder / "normalization.json").read_text())["views"]
    curves = np.load(root / "scan-landmarks.npz")
    spec = {
        "size": 4096,
        "albedo": str(base.relative_to(project)),
        "photographic_detail_only": True,
        "views": {},
        "alignment": {},
    }
    for view, angle in angles.items():
        dest = out / view
        image, mask = plates[view]
        image.putalpha(mask)
        image.save(dest / "plate.png")
        spec["views"][view] = str((dest / "plate.png").relative_to(project))
        stem = bakeoff.PHOTO[view]
        measured = marks[stem]["after"]
        crop = records[view]["crop"]
        frame = concept_lock.axes(angle)

        def screen(p):
            return (np.asarray(p) - center) @ frame[:2].T / width + 0.5

        def origin(name):
            return (np.asarray(measured[name]) - crop[:2]) / (crop[2] - crop[0])

        pins = []

        def pin(key, points):
            if key in measured and len(points):
                pins.append(
                    (screen(np.median(points, axis=0)).tolist(), origin(key).tolist())
                )

        if view == "front":
            for side, key in (("l", "pupil_right"), ("r", "pupil_left")):
                pin(key, curves["crv_iris_" + side])
                pin(
                    key.replace("pupil", "brow"),
                    curves["crv_brow_intermediate_" + side],
                )
        elif view != "back":
            side = "l" if angle > 0 else "r"
            pin("pupils", curves["crv_iris_" + side])
            pin("brow", curves["crv_brow_intermediate_" + side])
        if view != "back":
            pin("lip_seam", curves["pt_lip_upper_inner_m"])
            pin(
                "nose_base",
                np.concatenate([curves["crv_nostril_" + s] for s in ("l", "r")]),
            )
        # Silhouette support is added in register_view. Fixed frame controls prevent
        # extrapolation through the unobserved neck or beyond profile extremities.
        for xy in ([0.5, 0.07], [0.5, 0.81], [0.05, 0.45], [0.95, 0.45], [0.5, 0.97]):
            pins.append((xy, xy))
        spec["alignment"][view] = pins
        # Apply feathered eye/lip/nostril exclusions in the target camera plane.
        valid = np.full((1024, 1024), 255, "u1")
        if view != "back":
            for side in (
                ("l", "r") if view == "front" else (("l",) if angle > 0 else ("r",))
            ):
                for kind in (
                    ("crv_eyelid_upper_", "crv_eyelid_lower_"),
                    ("crv_nostril_",),
                    ("crv_lip_upper_outer_", "crv_lip_lower_outer_"),
                ):
                    pts = np.concatenate([curves[prefix + side] for prefix in kind])
                    px = np.rint(screen(pts) * 1024).astype("i4")
                    cv2.fillConvexPoly(valid, cv2.convexHull(px), 0)
        valid = cv2.erode(valid, np.ones((5, 5), "u1"))
        Image.fromarray(cv2.GaussianBlur(valid, (0, 0), 2)).save(
            dest / "detail-mask.png"
        )
    (out / "inputs.json").write_text(json.dumps(records, indent=2))
    concept_lock.project_views(project, spec, out)


def iris(root, project, dcc):
    from .groom import smooth
    from .identity_review import stroma

    root, project, dcc = Path(root), Path(project), Path(dcc)
    pack = project / "turnaround/tripo-v2/head-clean"
    params = json.loads((pack / "normalization.json").read_text())["views"]["front"][
        "after"
    ]
    photo = np.array(Image.open(pack / "normalized/front.png").convert("RGB"))
    original = np.asarray(Image.open(dcc / "Maps/Eyes_Color.png").convert("RGB"))
    h, w = original.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    rad = np.hypot((xx + 0.5) / w - 0.5, (yy + 0.5) / h - 0.5)
    band = (rad > 0.065) & (rad < 0.125)
    mask = smooth((rad - 0.04) / 0.015) * smooth((0.158 - rad) / 0.017)
    interpupillary = np.linalg.norm(
        np.subtract(params["pupil_left"], params["pupil_right"])
    )
    results = {}
    for name, mark in (("eyeLeft", "pupil_right"), ("eyeRight", "pupil_left")):
        xy = params[mark]
        color = np.array(stroma(photo, (*xy, interpupillary * 0.09)))
        gain = color / np.maximum(1, np.median(original[band], axis=0))
        rgb = original * (1 + mask[..., None] * (gain - 1))
        Image.fromarray(np.rint(np.clip(rgb, 0, 255)).astype("u1")).save(
            root / "lookdev" / (name + ".png")
        )
        results[name] = {
            "target_photo_stroma": color.tolist(),
            "native_gain": gain.tolist(),
        }
    (root / "lookdev/iris.json").write_text(json.dumps(results, indent=2))
