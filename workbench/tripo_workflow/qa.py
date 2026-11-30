"""Measure native detail, color, silhouette and pose before releasing photos for upload."""

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, median_filter

from .landmarks import detect, matte
from .packs import (
    CARDINALS,
    checked_originals,
    pack,
    raw_inputs,
    read,
    sha,
    workfile,
    write,
)


def luma(rgb):
    return cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(
        np.float32
    )


def detail(rgb):
    """Whiten the radial spectrum; a periodic print produces isolated, strong conjugate peaks."""
    gray = luma(rgb)
    n = min(gray.shape)
    gray = gray[:n, :n]
    residual = gray - gaussian_filter(gray, 2)
    window = np.hanning(n)
    power = (
        np.abs(np.fft.fftshift(np.fft.fft2(residual * window[:, None] * window))) ** 2
    )
    yy, xx = np.ogrid[:n, :n]
    radius = np.rint(np.hypot(yy - n // 2, xx - n // 2)).astype(int)
    annulus = (radius >= max(4, n // 16)) & (radius <= n * 0.46)
    rings = np.bincount(radius.ravel(), power.ravel()) / np.maximum(
        1, np.bincount(radius.ravel())
    )
    whitened = power / np.maximum(rings[radius], 1e-6)
    local = median_filter(power, size=5)
    peaks = annulus & (power > 18 * np.maximum(local, 1e-6)) & (whitened > 12)
    fraction = float(power[peaks].sum() / max(power[annulus].sum(), 1e-6))
    dx, dy = np.diff(gray, axis=1), np.diff(gray, axis=0)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    sharp = float(np.mean(lap**2) / max(0.001, np.mean(dx**2) + np.mean(dy**2)))
    return {
        "periodic_peak_energy": round(fraction, 4),
        "laplacian_gradient_ratio": round(sharp, 4),
        "detail_rms": round(float(residual.std()), 3),
    }


def patches(im, points, name):
    """Return actual pixels; regions follow the measured near eye, nose and jaw."""
    w, h = im.size

    def get(k):
        return np.array(points[k], float) if k in points else None

    eye = get("pupils")
    nose = get("nose_base")
    chin = get("chin")
    top = get("crown")
    center = np.array([w / 2, h / 2])
    top = top if top is not None else center - [0, 0.42 * h]
    coords = {}
    if eye is not None and nose is not None and chin is not None:
        inward = 1 if name in ("left", "front-left") else -1
        if name == "front":
            inward = 1
        forehead = eye * 0.65 + top * 0.35
        if name in ("left", "right"):
            forehead = eye + [inward * 0.035 * w, -0.135 * h]
        side = "right" if inward == 1 else "left"
        outer_eye = get("pupil_" + side)
        ear = get("ear_top_" + side)
        outer_eye = eye if outer_eye is None else outer_eye
        temple = outer_eye + [inward * 0.125 * w, -0.035 * h]
        if ear is not None:
            temple = outer_eye * 0.45 + ear * 0.55 + [0, -0.03 * h]
        coords = {
            "forehead": forehead,
            "nose": nose * 0.84 + eye * 0.16,
            "cheek": eye * 0.46 + nose * 0.54 + [inward * 0.12 * w, 0],
            "temple": temple,
            "jaw": chin * 0.75 + nose * 0.25 + [inward * 0.09 * w, 0],
        }
    coords["scalp"] = top + [0, 0.125 * h]
    neck = get("neck_cut")
    if neck is not None:
        coords["neck"] = neck - [0, 0.03 * h]
    half = max(24, min(56, int(min(w, h) * 0.04)))
    out = {}
    for region, xy in coords.items():
        x, y = np.rint(xy).astype(int)
        x = int(np.clip(x, half, w - half))
        y = int(np.clip(y, half, h - half))
        b = (x - half, y - half, x + half, y + half)
        out[region] = (im.crop(b), b)
    return out


def material_patches(im):
    """Sample real foreground at three observed levels of an isolated non-head subject."""
    rgb = np.asarray(im)
    fg = (abs(rgb.astype(int) - 204).max(2) > 20).astype("uint8")
    distance = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    ys = np.where(fg)[0]
    if not len(ys):
        raise ValueError("Empty subject")
    out = {}
    for name, q in (("upper", 0.2), ("middle", 0.5), ("lower", 0.8)):
        y = int(np.quantile(ys, q))
        x = int(distance[y].argmax())
        h = max(12, min(50, int(distance[y, x] * 0.65)))
        box = (x - h, y - h, x + h, y + h)
        out[name] = (im.crop(box), box)
    return out


def color(patch, minimum_support=0.33):
    a = np.asarray(patch.convert("RGB"))
    # Exclude backdrop/fibers rather than letting a hair-covered cheek brighten or darken skin.
    skin = (a[:, :, 0].astype(float) - a[:, :, 2] > 11) & (a[:, :, 0] > 60)
    if skin.mean() < minimum_support:
        return None
    lab = cv2.cvtColor(a.astype("f4") / 255, cv2.COLOR_RGB2Lab)
    return np.median(lab[skin], axis=0).round(3).tolist()


def mirrored_similarity(left, right):
    """Compare reflected profiles after translation/scale alignment from their subject silhouettes."""

    def face(im):
        rgb = np.asarray(im.convert("RGB"))
        mask = (np.max(abs(rgb.astype(int) - 204), axis=2) > 12).astype("uint8")
        x, y, w, h = cv2.boundingRect(mask)
        if min(w, h) < 3:
            raise ValueError("Empty silhouette")
        return cv2.resize(
            luma(rgb[y : y + h, x : x + w]), (240, 256), interpolation=cv2.INTER_AREA
        )[:200]

    a = face(left)
    b = np.fliplr(face(right)).copy()
    score, mat = 0, np.eye(2, 3, dtype="f4")
    try:
        score, mat = cv2.findTransformECC(
            a,
            b,
            mat,
            cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-5),
            None,
            5,
        )
    except cv2.error:
        pass
    b = cv2.warpAffine(
        b,
        mat,
        a.shape[::-1],
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderValue=204,
    )
    support = (a < 120) & (b < 120)
    ah = a - gaussian_filter(a, 2)
    bh = b - gaussian_filter(b, 2)
    corr = (
        float(np.corrcoef(ah[support], bh[support])[0, 1])
        if np.count_nonzero(support) > 64
        and min(ah[support].std(), bh[support].std()) > 0.01
        else 0
    )
    return {
        "profile_correlation": round(float(score), 5),
        "fiber_correlation": round(corr, 5),
        "duplicate": bool(score > 0.985 and corr > 0.90),
    }


def portrait_comparison(root, slot, target_points):
    """Compare the original and generated face after one pupil-pair similarity registration."""
    folder = pack(root, slot)
    reference = checked_originals(root, slot)["face"]
    front = folder / "normalized/front.png"
    with Image.open(reference) as im:
        source = np.asarray(im.convert("RGB"))
    with Image.open(front) as im:
        target = np.asarray(im.convert("RGB"))
    source_points = detect(source, matte(source)[1], "front")
    keys = ("pupil_left", "pupil_right")
    if not all(k in points for k in keys for points in (source_points, target_points)):
        return {
            "available": False,
            "reason": "Both pupil centers are required in each image",
        }
    a, b = (
        np.array([points[k] for k in keys]) for points in (source_points, target_points)
    )
    if min(np.linalg.norm(p[1] - p[0]) for p in (a, b)) < 2:
        return {
            "available": False,
            "reason": "Pupil separation is too small for registration",
        }

    def basis(pair):
        dx, dy = pair[1] - pair[0]
        return np.array([[dx, -dy], [dy, dx]])

    matrix = basis(b) @ np.linalg.inv(basis(a))
    transform = np.column_stack((matrix, b[0] - matrix @ a[0]))
    registered = cv2.warpAffine(
        source,
        transform,
        target.shape[1::-1],
        flags=cv2.INTER_LANCZOS4,
        borderValue=(204, 204, 204),
    )
    cx, cy = b.mean(axis=0)
    span = np.linalg.norm(b[1] - b[0])
    x0, x1 = np.clip(
        np.rint(cx + span * np.array([-1.12, 1.12])).astype(int), 0, target.shape[1]
    )
    y0, y1 = np.clip(
        np.rint(cy + span * np.array([-0.72, 1.95])).astype(int), 0, target.shape[0]
    )
    old, new = [arr[y0:y1, x0:x1] for arr in (registered, target)]
    delta = abs(old.astype(int) - new).mean(axis=2)
    diff = Image.fromarray(np.clip(2 * delta, 0, 255).astype("uint8")).convert("RGB")
    width, height = diff.size
    sheet = Image.new("RGB", (width * 3, height + 28), "#272828")
    draw = ImageDraw.Draw(sheet)
    for index, (label, pixels) in enumerate(
        zip(
            ("Original face", "Normalized front", "2x mean absolute RGB difference"),
            (Image.fromarray(old), Image.fromarray(new), diff),
            strict=True,
        )
    ):
        sheet.paste(pixels, (index * width, 28))
        draw.text((index * width + 8, 7), label, fill="white")
    sheet.save(folder / "original-face-comparison.png")
    return {
        "available": True,
        "original_sha256": sha(reference),
        "normalized_sha256": sha(front),
        "source_pupils": a.tolist(),
        "target_pupils": b.tolist(),
        "source_to_target": transform.tolist(),
        "box": [int(x0), int(y0), int(x1), int(y1)],
        "rgb_mae": round(float(delta.mean()), 3),
        "scope": "Photographic pixel difference includes lighting, grooming and expression.",
    }


def run(root, slot):
    f = pack(root, slot)
    raw = raw_inputs(root, slot)
    norm = read(workfile(f, "normalization.json"))
    errors = []
    measure = {}
    patches_for_sheet = []
    hashes = {}
    head = slot.startswith("head-")
    for name, original in raw.items():
        info = norm["views"][name]
        file = workfile(f, "normalized/" + name + ".png")
        if (
            sha(original) != info["raw_sha256"]
            or sha(file) != info["normalized_sha256"]
        ):
            raise ValueError("Normalization does not describe current images")
        hashes[name] = sha(file)
        with Image.open(file) as opened:
            im = opened.convert("RGB")
        pts = info["after"]
        mm = measure[name] = {}
        rgb = np.asarray(im)
        edge = np.concatenate(
            (rgb[0], rgb[:, :5].reshape(-1, 3), rgb[:, -5:].reshape(-1, 3))
        )
        mm["outer_background_max_error"] = int(np.max(abs(edge.astype(int) - 204)))
        if mm["outer_background_max_error"] > 2:
            errors.append(name + " background or clipped silhouette")
        _, silhouette = matte(rgb, multiple=not head)
        exterior = ~cv2.dilate(
            silhouette.astype("uint8"), np.ones((11, 11), "uint8")
        ).astype(bool)
        exterior_rgb = rgb[exterior].astype(int)
        if not len(exterior_rgb):
            errors.append(name + " background missing")
        else:
            # A handful of isolated hair tips may lie beyond the connected matte.
            off_gray = np.max(abs(exterior_rgb - 204), axis=1) > 2
            mm["exterior_off_gray_fraction"] = float(off_gray.mean())
            if off_gray.mean() > 0.001:
                errors.append(name + " uneven exterior background")
        if min(info["native_size"]) < (1254 if head else 1024):
            errors.append(name + " native dimensions")
        if head and not 0.06 <= info["measured_crown_margin_fraction"] <= 0.08:
            errors.append(name + " crown margin")
        samples = patches(im, pts, name) if head else material_patches(im)
        mm["patches"] = {}
        mm["skin_lab"] = {}
        for key, (patch, box) in samples.items():
            m = detail(patch)
            mm["patches"][key] = {"box": box, **m}
            if (
                key in ("neck", "cheek", "forehead")
                and (val := color(patch)) is not None
            ):
                mm["skin_lab"][key] = val
            if (
                key in ("cheek", "forehead", "nose")
                and m["periodic_peak_energy"] > 0.115
            ):
                errors.append(name + " periodic " + key)
        if head:
            # The centered frontal neck macro sits in the jaw's shadow. Compare
            # skin across the neck base, including its exposed lateral surfaces.
            mm["neck_macro_lab"] = mm["skin_lab"].pop("neck", None)
            y = int(pts["neck_cut"][1])
            band = im.crop(
                (0, max(0, y - round(im.height * 0.035)), im.width, max(1, y - 5))
            )
            lab = color(band, 0.10)
            if lab is None:
                errors.append(name + " insufficient exposed neck")
            else:
                mm["skin_lab"]["neck"] = lab
        with Image.open(original) as source:
            raw_im = source.convert("RGB")
            native_samples = (
                patches(raw_im, info["before"], name)
                if head
                else material_patches(raw_im)
            )
            mm["native_detail"] = {
                key: {"box": box, **detail(p)}
                for key, (p, box) in native_samples.items()
            }
        measured = [
            m["laplacian_gradient_ratio"]
            for m in mm["native_detail"].values()
            if m["detail_rms"] > 0.7
        ]
        # Flat, quantized Lanczos enlargements can carry nonzero Laplacian energy.
        # Require native-band detail over several material patches, not a single edge.
        mm["native_detail_median"] = float(np.median(measured)) if measured else None
        if not measured or mm["native_detail_median"] < 0.85:
            errors.append(
                name + " insufficient native edge detail / suspected enlargement"
            )
        if head and name == "front":
            if not {"pupil_left", "pupil_right", "nose_base"} <= pts.keys():
                errors.append("front pupil evidence missing")
            else:
                a, b = np.array(pts["pupil_left"]), np.array(pts["pupil_right"])
                mid = (a + b) * 0.5
                span = abs(b[0] - a[0])
                mm["eye_roll_deg"] = round(
                    float(np.degrees(np.arctan2(abs(b[1] - a[1]), max(1, span)))), 2
                )
                mm["nose_center_ipd_fraction"] = round(
                    float(abs(pts["nose_base"][0] - mid[0]) / max(1, span)), 4
                )
                if mm["eye_roll_deg"] > 2 or mm["nose_center_ipd_fraction"] > 0.085:
                    errors.append("front yaw/roll asymmetry")
        if head and name in ("left", "right"):
            if not {"pupils", "nose_tip"} <= pts.keys():
                errors.append(name + " profile evidence missing")
            else:
                eye = np.array(pts["pupils"])
                nose = np.array(pts["nose_tip"])
                sign = -1 if name == "left" else 1
                foreground = np.max(abs(rgb.astype(int) - 204), axis=2) > 16
                y = int(np.clip(eye[1], 0, im.height - 1))
                xs = np.flatnonzero(foreground[y])
                edge_x = (xs.min() if sign == -1 else xs.max()) if len(xs) else eye[0]
                mm["eye_to_profile_edge_fraction"] = round(
                    float(abs(edge_x - eye[0]) / im.width), 4
                )
                if (
                    sign * (nose[0] - eye[0]) <= 0
                    or mm["eye_to_profile_edge_fraction"] > 0.13
                ):
                    errors.append(name + " oblique profile / direction")
        patches_for_sheet.append((name, samples if head else native_samples))
    heights = [norm["views"][n]["foreground_height_px"] for n in CARDINALS]
    spread = (max(heights) - min(heights)) / max(heights)
    if spread >= 0.005 or norm["scale_drift"] >= 0.005:
        errors.append("foreground height drift")
    colors = {}
    for site in ("cheek", "neck"):
        cols = {
            n: a["skin_lab"][site] for n, a in measure.items() if site in a["skin_lab"]
        }
        if head and site == "cheek" and not {"front", "left", "right"} <= cols.keys():
            errors.append("insufficient common cheek samples")
        if len(cols) >= 2:
            diffs = {
                a + "/" + b: round(float(np.linalg.norm(np.subtract(x, y))), 2)
                for a, x in cols.items()
                for b, y in cols.items()
                if a < b
            }
            colors[site] = diffs
            if max(diffs.values()) > (9 if site == "cheek" else 12):
                errors.append(site + " exposure / color drift")
    mirror = None
    if slot == "head-haired":
        with (
            Image.open(f / "normalized/left.png") as a,
            Image.open(f / "normalized/right.png") as b,
        ):
            mirror = mirrored_similarity(a, b)
        if mirror["duplicate"]:
            errors.append("mirrored hair profiles")
    keys = (
        ("forehead", "cheek", "nose", "temple", "jaw", "scalp", "neck")
        if head
        else ("upper", "middle", "lower")
    )
    side = max(p.width for _, row in patches_for_sheet for p, _ in row.values())
    sheet = Image.new(
        "RGB", (116 + side * len(keys), 30 + side * len(patches_for_sheet)), "#272828"
    )
    draw = ImageDraw.Draw(sheet)
    for i, k in enumerate(keys):
        draw.text((116 + i * side, 6), k, fill="white")
    for j, (name, row) in enumerate(patches_for_sheet):
        y = 30 + side * j
        draw.text((4, y + 2), name, fill="white")
        for i, k in enumerate(keys):
            if k in row:
                sheet.paste(row[k][0], (116 + i * side, y))
    sheet.save(f / "patches-1to1.png")
    review_path = f / "visual-inspection.json"
    visual = read(review_path) if review_path.is_file() else {}
    checks = (
        (
            "identity",
            "pose_and_visible_eye_count",
            "surface_texture",
            "neck_cut",
            "material_and_asymmetry",
        )
        if head
        else ("silhouette", "view_direction", "material", "isolated_part")
    )
    reviewed = visual.get("normalized_sha256") == hashes and all(
        visual.get("views", {}).get(n, {}).get(key) is True
        for n in raw
        for key in checks
    )
    if not reviewed:
        template = {
            "normalized_sha256": hashes,
            "views": {name: dict.fromkeys(checks, False) for name in raw},
        }
        write(f / "visual-inspection.template.json", template)
    receipt = {
        "slot": slot,
        "metric_errors": errors,
        "metrics_pass": not errors,
        "visual_pass": reviewed,
        "passed": not errors and reviewed,
        "normalized_sha256": hashes,
        "normalization_sha256": sha(f / "normalization.json"),
        "height_spread": spread,
        "delta_e76": colors,
        "mirror": mirror,
        "views": measure,
        "patch_sheet_pixel_space": "normalized" if head else "native",
    }
    if head:
        receipt["original_face_comparison"] = portrait_comparison(
            root, slot, norm["views"]["front"]["after"]
        )
    write(f / "qa.json", receipt)
    return receipt
