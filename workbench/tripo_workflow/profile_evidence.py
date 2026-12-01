"""Inspect profile outlines in source pixels without fitting or deforming any mesh."""

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .landmarks import matte
from .source_overlay import overlay_images, profile_alignment, rgb


def source_consistency(root, views):
    """Compare projected facial proportions. Pitch, camera and ear occlusion remain visible."""
    from .packs import sha

    out = root / "proof/front-authority"
    out.mkdir(parents=True, exist_ok=True)
    pack = root / views["pack_front"]
    if sha(pack) != views["pack_front_sha256"]:
        raise ValueError("Photographic pack front changed")
    actual = rgb(root / "proof/front/source.png")
    for k, im in overlay_images(actual, rgb(pack)).items():
        Image.fromarray(im).save(out / (k + ".png"))
    observations = {}
    for name, marks in views["landmarks"].items():
        eye = marks["pupils"][1]
        span = marks["chin"][1] - eye
        if span <= 0:
            raise ValueError("Chin must be below the eye line")
        observations[name] = {
            "eye_to_chin_px": span,
            "eye_to_nose_fraction": (marks["nose_base"][1] - eye) / span,
            "eye_to_lip_fraction": (marks["lip_seam"][1] - eye) / span,
            "visible_ear_height_fraction": (
                marks["ear_bottom"][1] - marks["ear_top"][1]
            )
            / span
            if "ear_top" in marks and "ear_bottom" in marks
            else None,
        }
    return {
        "observations": observations,
        "units": "Native image-plane projections divided by eye-to-chin height",
    }


def trace_error(image, trace):
    """Nearest dense silhouette for each independently annotated chin station."""
    _, foreground = matte(image)
    solid = (cv2.GaussianBlur(foreground.astype("f4"), (0, 0), 2.5) >= 0.5).astype("u1")
    edge = solid - cv2.erode(solid, np.ones((3, 3), "u1"))
    yy, xx = np.where(edge)
    if not len(xx):
        raise ValueError("Profile silhouette is empty")
    boundary = np.column_stack((xx, yy))
    distance, ids = cKDTree(boundary).query(trace)
    return {
        "projected_distance_px": distance.tolist(),
        "edge_xy": boundary[ids].tolist(),
        "max_px": float(distance.max()),
        "median_px": float(np.median(distance)),
    }


def draw_trace(image, line, color):
    out = image.copy()
    points = np.rint(line).astype("i4")
    cv2.polylines(out, [points], False, color, 1, cv2.LINE_AA)
    return out


def compare_profiles(root, entries, marks, traces):
    left, right = (rgb(root / entries[v]["source"]) for v in ("left", "right"))
    if left.shape != right.shape:
        raise ValueError("Mirroring requires equal native frames")
    h, w = left.shape[:2]
    anchors = ("pupils", "nose_tip", "lip_seam")
    matrix, residuals = profile_alignment(marks["left"], marks["right"], w, anchors)
    reflected = cv2.warpAffine(left[:, ::-1], matrix, (w, h), borderValue=(204,) * 3)
    out = root / "proof" / "profile-symmetry"
    out.mkdir(parents=True, exist_ok=True)
    for name, im in overlay_images(right, reflected).items():
        Image.fromarray(im).save(out / (name + ".png"))
    report = {
        "anchors": anchors,
        "left_to_right": matrix.tolist(),
        "native_source_residual_px": residuals,
        "observations": "Image-plane residuals include pose, hair occlusion and anatomical asymmetry.",
        "views": {},
    }
    for name, source in (("left", left), ("right", right)):
        line = traces[name]
        candidate = rgb(root / "candidate" / (name + ".png"))
        a, b = (trace_error(im, line) for im in (source, candidate))
        report["views"][name] = {
            "source_hair_envelope": a,
            "candidate_skin": b,
            "photo_station_xy": line,
        }
        folder = root / "proof" / name
        Image.fromarray(draw_trace(source, line, (0, 245, 190))).save(
            folder / "source-chin-guide.png"
        )
        proof = draw_trace(candidate, line, (0, 245, 190))
        proof = draw_trace(proof, b["edge_xy"], (242, 75, 39))
        Image.fromarray(proof).save(folder / "chin-contours.png")
    return report
