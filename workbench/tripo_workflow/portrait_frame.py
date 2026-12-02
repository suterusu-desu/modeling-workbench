"""Calibrate a previously approved frontal reference while resampling its skin only once."""

from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from ..likeness_audit.features import Landmarks, rgb, similarity
from .hero_front import frontal_stations, pupil_centers, save_front_review
from .landmarks import matte
from .packs import read, sha


def smooth_ramp(rows, start, end):
    t = np.clip((rows - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def frame_rows(height, stations, lips, *, crown, pupils, chin, chin_drop, lip_drop):
    """A similarity through the face, rigid cap and chin offsets, and two smooth transitions."""
    old = {name: stations[name][1] for name in ("crown", "pupils", "brow", "chin")}
    upper_lip, lower_lip = lips
    nose = stations["nose_base"][1]
    if not (
        crown < pupils < chin < height
        and old["brow"] < old["pupils"] < nose < upper_lip < lower_lip < old["chin"]
    ):
        raise ValueError("Invalid frontal stations")
    scale = (chin - pupils) / (old["chin"] + chin_drop - old["pupils"])
    cap_shift = (crown - pupils) / scale + old["pupils"] - old["crown"]
    rows = np.arange(height, dtype=float)
    cap_end = old["brow"] - 0.12 * (old["brow"] - old["crown"])
    cap_start = old["crown"] + 0.45 * (old["brow"] - old["crown"])
    y = rows + cap_shift * (1 - smooth_ramp(rows, cap_start, cap_end))
    y += lip_drop * smooth_ramp(rows, nose + 4, upper_lip)
    y += (chin_drop - lip_drop) * smooth_ramp(rows, lower_lip, old["chin"])
    destination = (y - old["pupils"]) * scale + pupils
    if np.any(np.diff(destination) <= 0) or destination[-1] < height - 1:
        raise ValueError("Frame folds or extends beyond the available bare neck")
    return destination, scale, cap_shift, cap_end


def neck_matte(mask, guide, marks, cut_native, width_ratio):
    """Intersect the approved silhouette with the union of its mandible and the narrower neck."""
    h, w = mask.shape
    ys = np.arange(h)
    jaw_width = marks[397, 0] - marks[172, 0]
    mouth = marks[[13, 14], 1].mean()
    chin = marks[152, 1]
    if not (0 < width_ratio < 1 and mouth < chin < cut_native <= h - 1):
        raise ValueError(
            "Expected a mid-neck cut below the chin and a taper inside the jaw"
        )
    left = gaussian_filter1d(np.argmax(guide, axis=1).astype(float), 3)
    right = gaussian_filter1d(
        w - 1 - np.argmax(guide[:, ::-1], axis=1).astype(float), 3
    )
    middle = (left + right) / 2
    widths = right - left
    measured = widths[round(chin) : round(cut_native) + 1]
    # Allow a small natural flare within the requested range, using the observed side contours.
    variation = (widths - np.min(measured)) / max(1, np.ptp(measured))
    neck_width = jaw_width * (width_ratio + 0.016 * (np.clip(variation, 0, 1) - 0.5))
    # Near the mandibular angle the lateral neck descends inward from behind the jaw.
    # Retain the observed change in guide width from the upper neck to its waist.
    jaw_y = marks[[172, 397], 1].mean()
    upper_neck = round((jaw_y + marks[[136, 365], 1].mean()) / 2)
    shoulder = max(0, widths[upper_neck] - np.min(measured))
    neck_width += shoulder * (
        1 - smooth_ramp(ys, upper_neck, chin + 0.35 * (cut_native - chin))
    )
    edges = []
    join = int(round(mouth))
    for sign, indices, outer, neck in (
        (
            1,
            [172, 136, 150, 149, 176, 148, 152],
            np.argmax(mask, axis=1),
            middle - neck_width / 2,
        ),
        (
            -1,
            [397, 365, 379, 378, 400, 377, 152],
            w - 1 - np.argmax(mask[:, ::-1], axis=1),
            middle + neck_width / 2,
        ),
    ):
        jaw = marks[indices]
        # Join the visible live cheek contour at the mouth station. The traced
        # face-mesh jaw is slightly inset relative to the photographed skin.
        cheek_indices = [58, 172] if sign == 1 else [288, 397]
        cheek = marks[cheek_indices]
        offset = outer[join] - np.interp(join, cheek[:, 1], cheek[:, 0])
        knots_y = [join - 0.06 * jaw_width, join, *jaw[:, 1]]
        knots_x = [outer[round(knots_y[0])], outer[join], *(jaw[:, 0] + offset)]
        face_edge = PchipInterpolator(knots_y, knots_x)(
            np.clip(ys, knots_y[0], knots_y[-1])
        )
        # A soft union rounds the few pixels where the mandible occludes the neck.
        edge = -sign * 2 * np.logaddexp(-sign * face_edge / 2, -sign * neck / 2)
        edges.append(edge)
    x = np.arange(w)
    coverage = np.clip(
        np.minimum(x - edges[0][:, None], edges[1][:, None] - x) + 0.5, 0, 1
    )
    influence = smooth_ramp(ys, join, min(marks[172, 1], marks[397, 1]))
    return (1 - influence[:, None] * (1 - coverage)).astype("f4")


def reframe(
    approved,
    previous_audit,
    guide_path,
    front,
    review,
    *,
    crown,
    pupils,
    chin,
    chin_drop,
    lip_drop,
    neck_ratio,
):
    approved, guide_path, front, review = map(
        Path, (approved, guide_path, front, review)
    )
    previous = read(previous_audit)
    source = Path(previous["source"])
    if (
        sha(approved) != previous["front_sha256"]
        or sha(source) != previous["source_sha256"]
    ):
        raise ValueError(
            "Portrait or original identity source differs from the approved receipt"
        )
    plate = rgb(approved)
    original = rgb(source)
    donor = rgb(guide_path)
    mask = matte(plate)[1]
    h, w = mask.shape
    bounds = (w, h)
    detect = Landmarks()
    try:
        marks = detect(plate)
        guide_marks = detect(donor)
        src_marks = detect(original)
        if marks is None or guide_marks is None or src_marks is None:
            raise ValueError("All three plates need a visible frontal face")
        guide_alignment = similarity(
            pupil_centers(donor, guide_marks), pupil_centers(plate, marks)
        )
        guide = cv2.warpAffine(
            matte(donor)[1].astype("uint8"),
            guide_alignment,
            bounds,
            flags=cv2.INTER_NEAREST,
        )
        stations = previous["landmarks_xy"]
        lips = (np.floor(marks[0, 1]) - 5, np.ceil(marks[17, 1]) + 5)
        dest, scale, cap_shift, cap_end = frame_rows(
            h,
            stations,
            lips,
            crown=crown,
            pupils=pupils,
            chin=chin,
            chin_drop=chin_drop,
            lip_drop=lip_drop,
        )
        native_y = np.interp(np.arange(h), dest, np.arange(h), left=-100)
        alpha = neck_matte(mask, guide, marks, native_y[-1], neck_ratio)
        tapered = np.rint(
            204 + alpha[..., None] * (plate.astype("float32") - 204)
        ).astype("uint8")
        x = (np.arange(w) - (w - 1) / 2) / scale + stations["pupils"][0]
        mx, my = [g.astype("f4") for g in np.meshgrid(x, native_y)]

        def sample(a, yy):
            return cv2.remap(
                a,
                mx,
                yy,
                cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(204,) * 3,
            )

        final = sample(tapered, my)
        base_y = (np.arange(h) - pupils) / scale + stations["pupils"][1]
        control = sample(plate, np.broadcast_to(base_y[:, None], (h, w)).astype("f4"))
        locked = (base_y >= np.ceil(cap_end) + 4) & (base_y <= stations["nose_base"][1])
        lip_y = base_y - lip_drop
        lip_control = sample(
            plate, np.broadcast_to(lip_y[:, None], (h, w)).astype("f4")
        )
        central = (
            np.abs(x - stations["pupils"][0]) < (marks[397, 0] - marks[172, 0]) * 0.31
        )
        lip_region = ((lip_y >= lips[0] + 4) & (lip_y <= lips[1] - 4))[
            :, None
        ] & central[None, :]
        lip_changes = int(
            np.any(lip_control[lip_region] != final[lip_region], axis=1).sum()
        )
        changed = (
            int(np.any(control[locked] != final[locked], axis=2).sum()) + lip_changes
        )
        if changed:
            raise ValueError("A crop-relative protected face pixel changed")
        fm = detect(final)
        cm = detect(control)
        if fm is None or cm is None:
            raise ValueError("Unable to remeasure framed portrait and crop control")
        fp = pupil_centers(final, fm)
        alignment = similarity(pupil_centers(original, src_marks), fp)
        registered = cv2.warpAffine(
            original,
            alignment,
            bounds,
            flags=cv2.INTER_LANCZOS4,
            borderValue=(204,) * 3,
        )
    finally:
        detect.close()
    fmask = matte(final)[1]
    geometry = frontal_stations(fmask, fm, fp)
    new_chin = geometry["landmarks_xy"]["chin"][1]
    jaw_width = fm[397, 0] - fm[172, 0]
    neck_sections = {}
    for name, y in (
        ("chin", round(new_chin)),
        ("mid_neck", round((h - 1 + new_chin) / 2)),
        ("cut", h - 1),
    ):
        xs = np.flatnonzero(fmask[y])
        width = float(xs[-1] - xs[0])
        neck_sections[name] = {
            "y": y,
            "width_px": width,
            "width_over_jaw": width / jaw_width,
        }
    audit = {
        "previous_front_sha256": sha(approved),
        "previous_front": str(approved),
        "neck_guide_sha256": sha(guide_path),
        "neck_guide_use": "Silhouette only",
        "similarity_scale": scale,
        "guide_to_parent": guide_alignment.tolist(),
        "source_chin_translation_px": chin_drop,
        "source_cap_translation_px": cap_shift,
        "source_lip_translation_px": lip_drop,
        "lip_pixels_tested_after_translation": int(lip_region.sum()),
        "lip_pixels_changed_after_translation": lip_changes,
        "protected_face_pixels_tested": int(locked.sum() * w + lip_region.sum()),
        "protected_face_pixels_changed_vs_prescribed_reframe": changed,
        "old_cut_span_px": float(np.ptp(previous["neck_bottom_span_x"])),
        "old_jaw_width_px": float(
            sum(previous["jaw_half_widths_from_pupil_midpoint_px"])
        ),
        "old_chin_to_neck_cut_px": previous["landmarks_xy"]["neck_cut"][1]
        - previous["landmarks_xy"]["chin"][1],
        "jaw_width_px": float(jaw_width),
        "neck_sections": neck_sections,
        "chin_to_neck_cut_px": h - 1 - new_chin,
        "remeasured_chin_shift_vs_crop_only_px": float(fm[152, 1] - cm[152, 1]),
        "controls": {
            "crown_y": crown,
            "pupils_y": pupils,
            "chin_y": chin,
            "mid_neck_fraction": neck_ratio,
        },
    }
    audit["registered_original_y_residuals_at_parent_scale_px"] = {
        name: {
            "gate_1": previous["generated_minus_registered_original_xy_px"][name][1],
            "gate_1b": float(
                (fm[index, 1] - (alignment @ np.append(src_marks[index], 1))[1]) / scale
            ),
        }
        for name, index in (("upper_lip_center", 13), ("chin", 152))
    }
    return save_front_review(
        source,
        final,
        fmask,
        fm,
        fp,
        registered,
        alignment,
        src_marks,
        front,
        review,
        {"framing": audit},
    )
