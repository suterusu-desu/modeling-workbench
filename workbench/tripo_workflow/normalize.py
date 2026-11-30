"""Normalize native identity pack images with one isotropic camera transform per view."""

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .landmarks import (
    ALL_KEYS,
    CENTER_KEYS,
    FACIAL,
    PAIRS,
    detect,
    extent,
    matte,
)
from .packs import pack, raw_inputs, read, sha, workfile, write

OBJECT_STATIONS = {
    "body": ("chin", "belt", "fingertip", "boot_cuff"),
    "garment-poncho": ("shoulder", "arm_opening", "center_hem"),
}


def _corrections(folder, *, head=True):
    p = workfile(folder, "landmark-corrections.json")
    if not p.exists():
        return {}
    record = read(p)
    schema = "workbench.head-landmarks/1" if head else "workbench.object-landmarks/1"
    if record.get("schema") != schema or not isinstance(record.get("views"), dict):
        raise ValueError("Unrecognized source landmark correction document")
    return record["views"]


def corrected(points, entry, raw_sha, view, shape, mask=None, *, object_stations=None):
    p = dict(points)
    sources = {n: "native image measurement" for n in p}
    if entry is None:
        return p, sources
    if entry.get("raw_sha256") != raw_sha:
        raise ValueError("Landmark corrections do not match native image: " + view)
    if not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
        raise ValueError("Landmark corrections require an inspection reason")
    updates = entry.get("points", {})
    missing = set(entry.get("occluded", []))
    valid_keys = ALL_KEYS if object_stations is None else set(object_stations)
    if (set(updates) | missing) - valid_keys or set(updates) & missing:
        raise ValueError("Invalid landmark names or visibility declaration")
    if view == "back" and FACIAL & set(updates):
        raise ValueError("Facial observations cannot be asserted in a rear photograph")
    for n in missing:
        p.pop(n, None)
        sources.pop(n, None)
    h, w = shape[:2]
    for n, pos in updates.items():
        q = np.asarray(pos, dtype=float)
        if (
            q.shape != (2,)
            or not np.isfinite(q).all()
            or not (0 <= q[0] < w and 0 <= q[1] < h)
        ):
            raise ValueError("Landmark outside native image: " + n)
        if mask is not None:
            x, y = np.rint(q).astype(int)
            radius = max(2, round(min(w, h) * 0.006))
            if not mask[
                max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1
            ].any():
                raise ValueError("Landmark is on the native backdrop: " + n)
        p[n] = q.tolist()
        sources[n] = "hash-bound visual inspection"
    for key, pair in PAIRS.items():
        if set(pair) & (set(updates) | missing):
            p.pop(key, None)
            if any(k in p for k in pair):
                p[key] = np.mean([p[k] for k in pair if k in p], axis=0).tolist()
                sources[key] = "mean of visible labelled features"
            else:
                sources.pop(key, None)
    for n in missing:
        p.pop(n, None)
        sources.pop(n, None)
    if object_stations is None and not {"crown", "neck_cut"} <= set(p):
        raise ValueError("Visible crown and neck cut are required to frame the head")
    return p, sources


def _transform(points, rectangle, width):
    crown, cut = points["crown"][1], points["neck_cut"][1]
    if cut - crown < (rectangle[3] - rectangle[1]) * 0.55:
        raise ValueError("Measured neck crop would discard too much of the head")
    top = round((width - 1) * 0.07)
    bottom = width - 1
    s = (bottom - top) / (cut - crown)
    center = (rectangle[0] + rectangle[2]) / 2
    return np.array([[s, 0, (width - 1) / 2 - s * center], [0, s, top - s * crown]])


def _atomic_image(image, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as f:
        tmp = Path(f.name)
    try:
        image.save(tmp, format="PNG")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _render(rgb, mat, points, side):
    cropped = rgb
    if "neck_cut" in points:
        cropped = rgb.copy()
        cropped[int(np.floor(points["neck_cut"][1])) + 1 :] = 204
    return cv2.warpAffine(
        cropped,
        mat,
        (side, side),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(204, 204, 204),
    )


def _ruler(folder, record, keys=CENTER_KEYS):
    names = [n for n in ("front", "left", "back", "right") if n in record]
    side = 410
    top = 30
    lines = 12
    chart = Image.new(
        "RGB", (side * len(names), side + top + lines * 9 + 15), (38, 40, 43)
    )
    draw = ImageDraw.Draw(chart)
    palette = (
        (253, 213, 80),
        (135, 255, 140),
        (74, 222, 255),
        (247, 132, 82),
        (255, 132, 203),
        (255, 232, 150),
        (175, 150, 255),
        (207, 152, 236),
        (172, 220, 185),
    )
    for i, name in enumerate(names):
        row = record[name]
        size = row["canvas_size"][0]
        im = Image.open(folder / "normalized" / (name + ".png")).convert("RGB")
        im.thumbnail((side, side))
        chart.paste(im, (side * i, top))
        draw.text(
            (side * i + 8, 9),
            name.upper() + "   dotted: front height   dots: visible landmarks",
            fill="white",
        )
        for j, (key, color) in enumerate(zip(keys, palette[: len(keys)], strict=True)):
            pt = row["after"].get(key)
            base = record["front"]["after"].get(key)
            if base:
                y = top + base[1] * (side - 1) / (size - 1)
                for xx in range(side * i, side * (i + 1), 9):
                    draw.line((xx, y, xx + 4, y), fill=color, width=1)
            pair = [row["after"][n] for n in PAIRS.get(key, ()) if n in row["after"]]
            for mark in pair or ([pt] if pt else []):
                x = side * i + mark[0] * (side - 1) / (size - 1)
                y = top + mark[1] * (side - 1) / (size - 1)
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline="black")
            message = f"{key}  {pt[1]:.1f}px" if pt else f"{key}  occluded / unmeasured"
            draw.text((side * i + 9, top + side + 3 + j * lines), message, fill=color)
    _atomic_image(chart, workfile(folder, "landmark-ruler.png"))


def _alignment(rows, side, keys=CENTER_KEYS):
    output = {}
    for name in keys:
        values = {
            view: row["after"][name][1]
            for view, row in rows.items()
            if name in row["after"]
        }
        before = {
            view: row["before"][name][1]
            for view, row in rows.items()
            if name in row["before"]
        }
        if values:
            rng = max(values.values()) - min(values.values())
            output[name] = {
                "views": list(values),
                "raw_y_by_view": before,
                "normalized_y_by_view": values,
                "post_range_px": rng,
                "post_range_fraction_canvas": rng / (side - 1),
            }
    return output


def _object_landmarks(mask):
    x0, y0, x1, y1 = extent(mask)
    return {
        "top": [float(np.nonzero(mask[y0])[0].mean()), y0],
        "bottom": [float(np.nonzero(mask[y1])[0].mean()), y1],
        "left": [x0, float(np.nonzero(mask[:, x0])[0].mean())],
        "right": [x1, float(np.nonzero(mask[:, x1])[0].mean())],
    }


def framing(measured, side, head, *, excluded=None, neck_limits=None):
    """Estimate shared anatomical scale, preserving the observed bare neck that fits in frame."""
    transforms = {}
    fit = {}
    if not head:
        # All orthographic views of a rigid standing subject share its vertical
        # extent. Keep every projection inside the same side margins, even a wide prop.
        ratios = [
            (b[2] - b[0]) / max(1.0, b[3] - b[1]) for _, b, _, _, _ in measured.values()
        ]
        span = 0.86 * (side - 1) / max(1.0, max(ratios))
        for name, (_im, box, marks, _sources, _digest) in measured.items():
            s = span / (marks["bottom"][1] - marks["top"][1])
            center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            transforms[name] = np.c_[np.eye(2) * s, (side - 1) / 2 - s * center]
            fit[name] = {"fit_features": ["top", "bottom"]}
        return transforms, fit
    ratios = {}
    for name, (_im, box, marks, _sources, _digest) in measured.items():
        m = _transform(marks, box, side)
        transforms[name] = m
        ratios[name] = {
            k: (marks[k][1] - marks["crown"][1]) * m[0, 0]
            for k in CENTER_KEYS
            if k not in ("crown", "neck_cut", excluded) and k in marks
        }
    gains = {}
    for name, vals in ratios.items():
        features = (
            ("ear_top", "ear_bottom")
            if name == "back"
            else ("pupils", "nose_base", "lip_seam", "chin")
        )
        shared = [
            k for k in features if k in vals and k in ratios["front"] and vals[k] > 1
        ]
        if shared:
            gains[name] = float(
                np.median([ratios["front"][k] / vals[k] for k in shared])
            )
        else:
            gains[name] = 1.0
        fit[name] = {"fit_features": shared, "unconstrained_gain_vs_front": gains[name]}
    minimum = min(gains.values())
    for name, (_im, box, marks, _sources, _digest) in measured.items():
        # Trimming is limited by a visible native laryngeal boundary or the
        # corresponding posterior plane. A view with no such evidence retains
        # its submitted neck cut; resizing cannot supply additional neck pixels.
        crown = marks["crown"][1]
        cut = marks["neck_cut"][1]
        height = cut - crown
        boundary = (neck_limits or {}).get(
            name,
            {"minimum_native_y": cut, "basis": "Submitted visible neck termination"},
        )
        floor = float(boundary["minimum_native_y"])
        if (
            not np.isfinite(floor)
            or not marks.get("chin", marks["crown"])[1] < floor <= cut
            or not boundary.get("basis")
        ):
            raise ValueError("Invalid inspected anatomical neck cutoff: " + name)
        ceiling = height / (floor - crown)
        gain = min(gains[name] / minimum, ceiling)
        m = transforms[name]
        center = (box[0] + box[2]) / 2
        s = m[0, 0] * gain
        transforms[name] = np.array(
            [
                [s, 0, (side - 1) / 2 - s * center],
                [0, s, round((side - 1) * 0.07) - s * crown],
            ]
        )
        fit[name].update(
            applied_gain=float(gain),
            source_neck_px_trimmed=float(height * (1 - 1 / gain)),
            minimum_crop_y_native=floor,
            applied_crop_y_native=crown + height / gain,
            neck_limit_basis=boundary["basis"],
            neck_limit_active=bool(gains[name] / minimum > ceiling + 1.0e-8),
        )
    return transforms, fit


def normalize_pack(root, slot, *, size=1254):
    """Normalize verified native inputs and record measured silhouette and anatomical drift."""
    inputs = raw_inputs(root, slot)
    head = slot.startswith("head-")
    keys = CENTER_KEYS if head else ("top", "bottom", "left", "right")
    folder = pack(root, slot)
    folder.mkdir(parents=True, exist_ok=True)
    corrections = _corrections(folder, head=head)
    stations = OBJECT_STATIONS.get(slot, ())
    if corrections and not head:
        keys = ("top", *stations, "bottom")
    if set(corrections) - set(inputs):
        raise ValueError("Unrecognized view in landmark corrections")
    if not isinstance(size, int) or size < 1024:
        raise ValueError("Expected at least a 1024 pixel canvas")
    sizes = {}
    for name, path in inputs.items():
        with Image.open(path) as im:
            sizes[name] = im.size
    side = min(size, min(min(v) for v in sizes.values()))
    target = workfile(folder, "normalized")
    target.mkdir(exist_ok=True)
    rows = {}
    measured = {}
    for view, path in inputs.items():
        digest = sha(path)
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"))
        clean, mask = matte(rgb, multiple=not head)
        box = extent(mask)
        if head:
            landmarks, sources = corrected(
                detect(rgb, mask, view),
                corrections.get(view),
                digest,
                view,
                rgb.shape,
                mask,
            )
        else:
            landmarks = _object_landmarks(mask)
            sources = dict.fromkeys(landmarks, "measured foreground silhouette")
            if view in corrections:
                landmarks, observed = corrected(
                    landmarks,
                    corrections[view],
                    digest,
                    view,
                    rgb.shape,
                    mask,
                    object_stations=stations,
                )
                sources.update({k: observed[k] for k in stations if k in observed})
        measured[view] = (clean, box, landmarks, sources, digest)
    limits = {
        name: entry["neck_crop"]
        for name, entry in corrections.items()
        if "neck_crop" in entry
    }
    transforms, scale_fit = framing(measured, side, head, neck_limits=limits)
    for view, (clean, box, landmarks, sources, digest) in measured.items():
        matrix = transforms[view]
        s = matrix[0, 0]
        post = {
            key: (matrix[:, :2] @ val + matrix[:, 2]).tolist()
            for key, val in landmarks.items()
        }
        output = _render(clean, matrix, landmarks, side)
        result = workfile(folder, "normalized/" + view + ".png")
        _atomic_image(Image.fromarray(output), result)
        # Independently segment the finished pixels. No source landmarks are reused
        # to claim that the final artwork actually meets its canvas bounds.
        out_box = extent(matte(output, multiple=not head)[1])
        rows[view] = {
            "raw_sha256": digest,
            "normalized_sha256": sha(result),
            "native_size": list(sizes[view]),
            "canvas_size": [side, side],
            "transform": matrix.tolist(),
            "scale": float(s),
            "before": landmarks,
            "after": post,
            "sources": sources,
            "missing": [n for n in keys if n not in post],
            "scale_fit": scale_fit[view],
            "raw_foreground_box": box,
            "foreground_box": out_box,
            "foreground_height_before_px": box[3] - box[1] + 1,
            "foreground_height_px": out_box[3] - out_box[1] + 1,
            "measured_crown_margin_fraction": out_box[1] / (side - 1),
            "source_pixels_per_output_pixel": float(1 / s),
        }
        if head:
            rows[view]["sampled_native_crown_to_cut_px"] = (
                landmarks["neck_cut"][1] - landmarks["crown"][1]
            )
            # The printed neck-cut mark represents the exposed final crop line.
            rows[view]["transformed_source_neck_cut"] = post["neck_cut"].copy()
            rows[view]["after"]["neck_cut"] = [post["neck_cut"][0], float(side - 1)]
    heights = [r["foreground_height_px"] for r in rows.values()]
    scale_drift = float(np.ptp(heights) / np.mean(heights))
    alignment = _alignment(rows, side, keys)
    comparable = {
        n: r
        for n, r in alignment.items()
        if n not in ("crown", "neck_cut") and len(r["views"]) > 1
    }
    margins = [r["measured_crown_margin_fraction"] for r in rows.values()]
    record = {
        "schema": "workbench.head-normalization/1"
        if head
        else "workbench.object-normalization/1",
        "slot": slot,
        "views": rows,
        "scale_method": "Single isotropic scale with a median fit to mutually visible crown-to-feature lengths, constrained by the observed remaining bare neck."
        if head
        else "Isotropic fit to common height, including the widest silhouette in every view.",
        "frame": "7% crown margin; bare mid-neck crop at lower frame edge"
        if head
        else "Centered subject with at least 7% outer margin.",
        "scale_drift": scale_drift,
        "foreground_height_drift_fraction": scale_drift,
        "crown_margin_range_fraction": float(np.ptp(margins)),
        "alignment": alignment,
        "anatomical_alignment_max_fraction": max(
            (r["post_range_fraction_canvas"] for r in comparable.values()), default=None
        ),
        "anatomy_note": (
            "Cross-view facial height residuals use independently observed visible features."
            if head
            else "The dotted lines mark front heights. Observed stations preserve differences between views."
        ),
        "ruler": "landmark-ruler.png",
    }
    if head:
        independent = {}
        for k in comparable:
            transforms, _ = framing(
                measured, side, True, excluded=k, neck_limits=limits
            )
            heights = {
                n: float(transforms[n][1] @ [*row["before"][k], 1])
                for n, row in rows.items()
                if k in row["before"]
            }
            independent[k] = {
                "y_by_view": heights,
                "spread_px": float(np.ptp(list(heights.values()))),
                "raw_spread_px": float(
                    np.ptp(list(alignment[k]["raw_y_by_view"].values()))
                ),
            }
        record["leave_one_feature_out"] = independent
    _ruler(folder, rows, keys)
    write(workfile(folder, "normalization.json"), record)
    return record
