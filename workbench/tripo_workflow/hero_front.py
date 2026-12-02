"""Register and measure a single bare hero portrait at its native photographic scale."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..likeness_audit.features import Landmarks, rgb, similarity
from .landmarks import extent, matte
from .packs import sha, write
from .source_overlay import locked_edit, overlay_images, polygon_weight


def pupil_centers(image, landmarks):
    """Measure the dark pupil itself inside each detected iris, excluding catchlights."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    centers = []
    for index in (468, 473):
        radius = np.linalg.norm(landmarks[index + 1] - landmarks[index + 3]) / 2
        x, y = np.rint(landmarks[index]).astype(int)
        half = int(np.ceil(radius * 0.5))
        if half < 3 or half > min(x, y, gray.shape[1] - 1 - x, gray.shape[0] - 1 - y):
            raise ValueError("Both pupils must be clearly resolved and in frame")
        patch = gray[y - half : y + half + 1, x - half : x + half + 1]
        dy, dx = np.mgrid[-half : half + 1, -half : half + 1]
        central = dx**2 + dy**2 < (radius * 0.5) ** 2
        threshold = np.percentile(patch[central], 15)
        dark = (central & (patch <= threshold)).astype("uint8")
        _, _, stats, centroids = cv2.connectedComponentsWithStats(dark, 8)
        component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        centers.append(centroids[component] + [x - half, y - half])
    return np.asarray(centers)


def frontal_stations(mask, marks, pupils):
    """Locate the exposed ears at horizontal tangencies of the outer silhouette."""
    mid = pupils.mean(axis=0)
    dx, dy = pupils[1] - pupils[0]
    span = np.hypot(dx, dy)
    crown_y = extent(mask)[1]
    pts = {
        "crown": [np.flatnonzero(mask[crown_y]).mean(), crown_y],
        "pupil_screen_left": pupils[0],
        "pupil_screen_right": pupils[1],
        "pupils": mid,
        "brow": marks[[105, 334]].mean(axis=0),
        "nose_tip": marks[1],
        "nose_base": marks[2],
        "lip_seam": marks[[13, 14]].mean(axis=0),
        "chin": marks[152],
        "jaw_angle_screen_left": marks[172],
        "jaw_angle_screen_right": marks[397],
    }
    bottom = np.flatnonzero(mask[-1])
    if not len(bottom) or np.any(np.diff(bottom) != 1):
        raise ValueError("Neck must reach the bottom row as a continuous span")
    pts["neck_cut"] = [bottom.mean(), mask.shape[0] - 1]
    for side, silhouette in (("screen_left", mask), ("screen_right", mask[:, ::-1])):
        edge = np.argmax(silhouette, axis=1)
        for name, (start, stop), sign in (
            ("ear_top", (-0.55, 0.04), -1),
            ("ear_bottom", (0.36, 1.20), 1),
        ):
            a, b = np.clip(
                np.rint(mid[1] + span * np.array([start, stop])), 0, len(edge) - 1
            ).astype(int)
            delta = sign * np.diff(edge[a : b + 1])
            k = a + int(np.argmax(delta))
            if delta.max() < max(3, span * 0.025):
                raise ValueError(f"Outer {name} tangent unclear on {side}")
            x = (edge[k] + edge[k + 1]) / 2
            if side == "screen_right":
                x = mask.shape[1] - 1 - x
            pts[f"{name}_{side}"] = [x, k + (sign < 0)]
    for name in ("ear_top", "ear_bottom"):
        pts[name] = np.mean(
            [pts[f"{name}_screen_{side}"] for side in ("left", "right")], axis=0
        )
    symmetry = {
        name: abs(float(pts[f"{name}_screen_left"][1] - pts[f"{name}_screen_right"][1]))
        for name in ("pupil", "ear_top", "ear_bottom", "jaw_angle")
    }
    return {
        "landmarks_xy": {
            name: np.asarray(point).astype(float).tolist()
            for name, point in pts.items()
        },
        "screen_left_right_height_delta_px": symmetry,
        "jaw_half_widths_from_pupil_midpoint_px": [
            float(mid[0] - marks[172, 0]),
            float(marks[397, 0] - mid[0]),
        ],
        "pupil_roll_deg": float(np.degrees(np.arctan2(dy, dx))),
        "eye_to_crown_px": float(mid[1] - crown_y),
        "eye_to_chin_px": float(marks[152, 1] - mid[1]),
        "eye_to_crown_over_eye_to_chin": float(
            (mid[1] - crown_y) / (marks[152, 1] - mid[1])
        ),
        "neck_bottom_span_x": bottom[[0, -1]].tolist(),
    }


def skin_retouch(plate, retouch, polygons, feather):
    """Transfer local pigment corrections while retaining fine photographic detail."""
    if retouch.shape != plate.shape:
        raise ValueError("Localized skin retouch requires the original pixel grid")
    weights = polygon_weight(plate.shape, polygons, feather)
    delta = retouch.astype("float32") - plate.astype("float32")
    pigment = cv2.GaussianBlur(delta, (0, 0), 3.0)
    # Limit the contribution of fine retouched detail in the feathered skin regions.
    mixed = plate + weights[..., None] * (0.75 * pigment + 0.25 * delta)
    return np.clip(np.rint(mixed), 0, 255).astype("uint8"), weights


def publish(source, raw, front, review, *, touchup=None, exposed_skin=None):
    source, raw, front, review = map(Path, (source, raw, front, review))
    original = rgb(source)
    clean, mask = matte(rgb(raw))
    h, w = mask.shape
    if h != w or h not in (1254, 2048):
        raise ValueError("Expected a native square of 1254 or 2048 px")
    detector = Landmarks()

    def observe(image):
        points = detector(image)
        if points is None:
            raise ValueError("Unable to resolve a frontal face")
        return points, pupil_centers(image, points)

    try:
        _, eyes = observe(clean)
        dx, dy = eyes[1] - eyes[0]
        cx, cy = eyes.mean(axis=0)
        frame = cv2.getRotationMatrix2D((cx, cy), np.degrees(np.arctan2(dy, dx)), 1.0)
        frame[0, 2] += (w - 1) / 2 - cx
        # Translate the existing neck past the crop; no stretching or new skin pixels.
        frame[1, 2] += h - 1 - extent(mask)[3] + np.ceil(abs(dy / dx) * w / 2) + 4
        bounds = (w, h)
        plate = cv2.warpAffine(
            clean, frame, bounds, flags=cv2.INTER_LANCZOS4, borderValue=(204,) * 3
        )
        mask = cv2.warpAffine(
            mask.astype("uint8"), frame, bounds, flags=cv2.INTER_NEAREST
        ).astype(bool)
        touchup_evidence = None
        if touchup is not None:
            retouch_path = Path(touchup["image"])
            revised, weights = skin_retouch(
                plate, rgb(retouch_path), touchup["polygons"], touchup["feather_px"]
            )
            touchup_evidence = {
                "image_sha256": sha(retouch_path),
                "polygons": touchup["polygons"],
                "feather_px": touchup["feather_px"],
                "footprint_px": int((weights > 0).sum()),
                "outside_changed_px": int(
                    np.any(plate != revised, axis=2)[weights == 0].sum()
                ),
            }
            plate = revised
        marks, pupils = observe(plate)
        source_marks, source_pupils = observe(original)
        alignment = similarity(source_pupils, pupils)
        registered = cv2.warpAffine(
            original,
            alignment,
            bounds,
            flags=cv2.INTER_LANCZOS4,
            borderValue=(204,) * 3,
        )
        if exposed_skin:
            # Protect exposed original skin under the same registration used in the ghost.
            # Omit the brows, eyelids, lips and any hair-covered part of the reference.
            plate = locked_edit(
                registered, plate, exposed_skin["polygons"], exposed_skin["feather_px"]
            )
            marks, _ = observe(plate)
    finally:
        detector.close()
    return save_front_review(
        source,
        plate,
        mask,
        marks,
        pupils,
        registered,
        alignment,
        source_marks,
        front,
        review,
        {
            "localized_skin_touchup": touchup_evidence,
            "retained_original_skin": exposed_skin,
            "raw_sha256": sha(raw),
            "raw_to_front_rigid": frame.tolist(),
        },
    )


def save_front_review(
    source,
    plate,
    mask,
    marks,
    pupils,
    registered,
    alignment,
    source_marks,
    front,
    review,
    provenance,
):
    """Publish evidence in the finished plate's coordinates."""
    h, w = mask.shape
    audit = frontal_stations(mask, marks, pupils)
    review.mkdir(parents=True, exist_ok=True)
    front.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(plate).save(front)
    overlays = overlay_images(registered, plate)
    for key, name in (
        ("side-by-side", "side-by-side"),
        ("overlay", "ghost-50"),
        ("diff-4x", "diff-4x"),
    ):
        Image.fromarray(overlays[key]).save(review / (name + ".png"))
    rulers = plate.copy()
    for name, xy in audit["landmarks_xy"].items():
        x, y = np.rint(xy).astype(int)
        if name in ("ear_top", "ear_bottom", "pupils", "neck_cut"):
            continue
        color = (32, 121, 195) if "screen_right" in name else (175, 75, 31)
        cv2.drawMarker(rulers, (x, y), color, cv2.MARKER_CROSS, 15, 1, cv2.LINE_AA)
    Image.fromarray(rulers).save(review / "landmarks.png")
    exterior = ~cv2.dilate(mask.astype("uint8"), np.ones((19, 19), "uint8")).astype(
        bool
    )
    comparison_indices = {
        "nose_tip": 1,
        "nose_base": 2,
        "upper_lip_center": 13,
        "lower_lip_center": 14,
        "chin": 152,
    }
    projected_source = source_marks @ alignment[:, :2].T + alignment[:, 2]
    audit["generated_minus_registered_original_xy_px"] = {
        key: (marks[i] - projected_source[i]).tolist()
        for key, i in comparison_indices.items()
    }
    audit.update(
        {
            **provenance,
            "status": "pending owner visual approval",
            "canvas_px": [w, h],
            "source": str(source),
            "source_sha256": sha(source),
            "front_sha256": sha(front),
            "source_to_front_pupil_similarity": alignment.tolist(),
            "registration": "Dark pupil centroids in both plates. Original receives a single 2D similarity for comparison.",
            "chin_definition": "Face Landmarker 152 at the inferior chin, checked against the chin-neck transition.",
            "ear_definition": "Outermost pinna silhouette tangent at helix top and lobe bottom, in screen coordinates.",
            "pose_scope": "Pupil roll and bilateral image-plane symmetry. No independent 3D pitch or yaw measurement.",
            "exterior_background_pixels_tested": int(exterior.sum()),
            "exterior_pixels_different_from_CCCCCC": int(
                np.any(plate[exterior] != 204, axis=1).sum()
            ),
        }
    )
    write(review / "front-audit.json", audit)
    return audit
