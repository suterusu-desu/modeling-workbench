"""Trace slender dark, descending locks from the original photos and lift them onto the head."""

import colorsys
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, maximum_filter

from ..strand_binding import unit
from .lock_profiles import resample
from .projection import Mesh, crop_box, project


def image_paths(
    rgb,
    dense_hair,
    face_depth,
    span,
    front=True,
    occupied=None,
    *,
    continuous=False,
    anatomy=None,
):
    """Follow narrow dark valleys from visible hair into surrounding exposed skin."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    size = max(5, int(span * 0.018) // 2 * 2 + 1)
    # A shaft must remain narrower than a brow or sideburn and continue over
    # locally lighter skin. Dark broad masses cannot earn a distal extension.
    if not np.any(face_depth) or not np.any(dense_hair):
        return []
    vals = rgb.astype(float)
    warmth = vals[:, :, 0] - vals[:, :, 2]
    context = cv2.GaussianBlur(warmth, (0, 0), max(1, span * 0.016))
    background = cv2.GaussianBlur(gray.astype(float), (0, 0), max(1, span * 0.011))
    bright_skin = (
        (context >= max(8, 0.55 * np.quantile(warmth[face_depth], 0.38)))
        & (background > 70)
        & face_depth
    )
    h, w = gray.shape
    # Profiles below portrait scale cannot independently resolve individual loose
    # shafts. They still participate in depth selection for the frontal traces.
    if not front and span < 320:
        return []
    yy, xx = np.indices((h, w))
    ry, rx = np.nonzero(face_depth)
    if not len(ry):
        return []
    mid = (np.quantile(rx, 0.02) + np.quantile(rx, 0.98)) / 2
    half = (np.quantile(rx, 0.98) - np.quantile(rx, 0.02)) / 2
    # Keep only the peripheral facial skin where a hanging lock can pass
    # in front of a temple. Centerline eye, nostril and lip ridges are rejected.
    peripheral = np.abs(xx - mid) > half * 0.39 if front else np.ones_like(bright_skin)
    ys, xs = np.nonzero(dense_hair)
    if not len(xs):
        return []
    h0, h1 = np.quantile(ys, [0.01, 0.99])
    top = (yy > h0 + (h1 - h0) * 0.18) & (yy < h0 + (h1 - h0) * 0.56)
    distal = (yy > h0 + (h1 - h0) * 0.39) & (yy < h0 + span * 0.72)
    support = bright_skin & peripheral
    # A true dark line is brighter on BOTH sides. A single hairline/ear edge
    # fails this test. Integrate each response over a short oriented line so
    # freckles, eyelid creases and isolated dark pores cannot win a long path.
    g = gray.astype(float)
    widths = np.unique(
        np.maximum(1, np.rint(np.array([0.0025, 0.0045, 0.007]) * span).astype(int))
    )
    ridge = np.maximum.reduce(
        [np.minimum(np.roll(g, r, axis=1), np.roll(g, -r, axis=1)) - g for r in widths]
    )
    ridge = np.maximum(0, ridge) * np.clip((background + 24 - g) / 45, 0, 1)
    responses = []
    slopes = np.arange(-1.5, 1.51, 0.5)
    half = max(3, int(span * 0.010))
    for slope in slopes:
        offsets = np.arange(-half, half + 1)
        kernel = np.zeros((2 * half + 1, 2 * int(np.ceil(1.5 * half)) + 1), np.float32)
        kernel[
            offsets + half, np.rint(offsets * slope).astype(int) + kernel.shape[1] // 2
        ] = 1 / len(offsets)
        responses.append(cv2.filter2D(ridge.astype("f4"), -1, kernel))
    bank = np.stack(responses)
    best_angle = slopes[np.argmax(bank, axis=0)]
    shadow = np.max(bank, axis=0)
    signal = np.minimum(shadow / 15.0, 1.9) - 0.60
    signal = np.where(support, signal, -0.80)
    near = cv2.dilate(dense_hair.astype("u1"), np.ones((size, size), "u1")).astype(bool)
    source = top & near & (gray <= np.quantile(gray[dense_hair], 0.91))
    if front:
        # A frontal hero lock must originate at the forehead/temple before it
        # crosses the face. The helix and lower ear rim also look like dark
        # curved bilateral lines, but they begin below this cranial region.
        source &= yy < h0 + span * 0.43
    if occupied is not None:
        excluded = np.zeros((h, w), np.uint8)
        for trajectory in occupied:
            cv2.polylines(
                excluded,
                [np.rint(trajectory).astype(np.int32)],
                False,
                1,
                max(5, int(span * 0.013)),
            )
        forbidden = excluded.astype(bool)
        signal[forbidden] = -2.0
        source[forbidden] = False
    if continuous:
        from .fringe import _ridge

        # Cumulative scores can coast across bare skin and resume on a brow
        # or ear edge. Require local, bilateral strand evidence along the route.
        bilateral = _ridge(gray)
        ridge_pixels = (bilateral > 0.48) & (shadow > 4)
        distance = cv2.distanceTransform((~ridge_pixels).astype("u1"), cv2.DIST_L2, 5)
        allowed = (distance <= max(2, span * 0.0028)) & face_depth
        if anatomy is not None:
            # Frontal traces end on cheek skin. In profile the separate
            # reference target is a behind-ear/nape wisp, not the sideburn.
            if front:
                distal &= yy < (
                    anatomy["pupils"][1]
                    + 0.70 * (anatomy["lip_seam"][1] - anatomy["pupils"][1])
                )
            else:
                ear = np.asarray(anatomy["ear_bottom"])
                posterior = np.sign(ear[0] - anatomy["nose_tip"][0])
                corridor = (xx - ear[0]) * posterior > 0
                allowed &= corridor
                source = (
                    near
                    & corridor
                    & (yy >= anatomy["ear_top"][1])
                    & (yy < ear[1] + 0.12 * span)
                )
                distal = corridor & (yy >= ear[1]) & (yy < anatomy["neck_cut"][1])
        source &= allowed
        signal += 0.35 * np.minimum(bilateral, 2.0)
    score = np.zeros((h, w), dtype="f4")
    slopes = np.arange(-2, 3)
    previous = np.zeros((5, w), np.float32)
    direction = np.zeros((h, w), np.int8)
    predecessor = np.full((h, 5, w), -1, np.int8)
    cols = np.arange(w)
    for y in range(1, h):
        padded = np.pad(previous, ((0, 0), (2, 2)), constant_values=-1e4)
        current = np.zeros_like(previous)
        for step, dx in enumerate(slopes):
            prev = padded[:, 2 + dx : 2 + dx + w]
            # A strand has continuous tangent, including where it traverses a
            # brow. Penalize switching to a competing crossing dark feature.
            choices = prev - 0.62 * np.abs(slopes - dx)[:, None]
            best = np.argmax(choices, axis=0)
            value = choices[best, cols] + signal[y] - 0.21 * np.abs(dx + best_angle[y])
            restart = source[y] & (value <= 1.0)
            live = prev[best, cols] > 0
            current[step] = np.where(
                restart, 1.0, np.where(live, np.maximum(0, value), 0)
            )
            if continuous:
                current[step, ~allowed[y]] = 0
            predecessor[y, step] = np.where(restart | ~live, -1, best)
        direction[y] = np.argmax(current, axis=0)
        score[y] = current[direction[y], cols]
        previous = current
    prominence = max(4, span * 0.012)
    # Restrict endpoint extrema to actual ridge evidence and the facial mask.
    # A higher downstream score in dark beard cannot suppress a real cheek tip.
    kernel = max(3, int(span * 0.025) // 2 * 2 + 1)
    exposed_skin = cv2.boxFilter(bright_skin.astype("f4"), -1, (kernel, kernel)) > 0.88
    no_mass = cv2.boxFilter(dense_hair.astype("f4"), -1, (kernel, kernel)) < 0.05
    quality = np.where(
        distal & support & exposed_skin & no_mass & (shadow > 9), score, 0
    )
    tip = (quality > prominence) & (
        quality >= maximum_filter(quality, size=max(3, int(span * 0.018)))
    )
    yids, xids = np.nonzero(tip)
    ranks = np.argsort(-score[yids, xids], kind="stable")
    found = []
    for idx in ranks[:200]:
        y, x = int(yids[idx]), int(xids[idx])
        line = []
        step = int(direction[y, x])
        while y > 0 and 0 <= x < w and step >= 0:
            line.append([x, y])
            last = int(predecessor[y, step, x])
            if last < 0:
                break
            x += int(slopes[step])
            step = last
            y -= 1
        if not line or not (0 <= x < w and source[y, x]):
            continue
        path = np.array(line[::-1], float)
        # Distinct tips can share a trunk, but parallel detections of a single
        # shadow or brow boundary must not produce duplicate guides.
        if len(path) < span * 0.13:
            continue
        if any(
            np.linalg.norm(path[0] - p[0]) < span * 0.015
            or np.linalg.norm(path[-1] - p[-1]) < span * 0.032
            or abs(
                np.median(path[len(path) // 2 :, 0]) - np.median(p[len(p) // 2 :, 0])
            )
            < span * 0.015
            for p in found
        ):
            continue
        yx = path.astype(int)[:, ::-1]
        region = support[yx[:, 0], yx[:, 1]] & ~dense_hair[yx[:, 0], yx[:, 1]]
        if region.sum() < max(4, span * 0.04):
            continue
        found.append(path)
        if len(found) >= (2 if front else 1):
            break
    if front and occupied is None and found:
        more = image_paths(
            rgb,
            dense_hair,
            face_depth,
            span,
            front,
            occupied=[found[0]],
            continuous=continuous,
            anatomy=anatomy,
        )
        for extra in more:
            # At native resolution a genuinely separate wisp must spend much
            # of its length away from the first observed centerline.
            if np.linalg.norm(extra[-1] - found[0][-1]) > span * 0.022:
                return [found[0], extra]
    return found


def lift(path, box, field, depth, side_fields):
    cam = field[0]
    y, x = np.rint(path).astype(int).T[::-1]
    local_depth = depth[y, x]
    valid = np.isfinite(local_depth)
    if not valid.all():
        rows = np.flatnonzero(valid)
        runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
        keep = max(runs, key=len)
        valid[:] = False
        valid[keep] = True
    if valid.sum() < 4:
        return None
    path = path[valid] + np.asarray(box[:2])
    model_depth = local_depth[valid]
    M = np.asarray(cam["projection"])
    view = unit(np.asarray(cam["toward_camera"]))
    flat = (path - M[:, 3]) @ np.linalg.pinv(M[:, :3]).T
    # A single frontal photo does not supply strand depth. Select outward
    # candidates by cross-view flow/silhouette evidence with a surface prior.
    spacing = np.linspace(0.001, 0.012, 8)
    base = flat + (model_depth - flat @ view)[:, None] * view
    candidates = base[:, None] + spacing[None, :, None] * view
    costs = np.broadcast_to(spacing[None, :] / 0.030, (len(path), len(spacing))).copy()
    for sc, angle, confidence, mask in side_fields:
        m = np.asarray(sc["projection"])
        uv = np.rint(project(sc, candidates)).astype(int)
        h, w = mask.shape
        u, v = uv[:, :, 0].clip(0, w - 1), uv[:, :, 1].clip(0, h - 1)
        tangent = np.gradient(base, axis=0) @ m[:, :3].T
        theta = np.arctan2(tangent[:, 1], tangent[:, 0])[:, None]
        costs += 0.5 * ~mask[v, u] + confidence[v, u] * (
            1 - np.abs(np.cos(theta - angle[v, u]))
        )
    spacing = gaussian_filter1d(
        spacing[np.argmin(costs, axis=1)], max(1, len(path) * 0.035)
    )
    pts = base + spacing[:, None] * view
    pts = gaussian_filter1d(pts, max(1, len(path) * 0.012), axis=0, mode="nearest")
    return pts, path, float(np.median(spacing) * 1000)


def trace_wisps(folder, geometry, fields, locks):
    head = Mesh(geometry["xyz"], geometry["triangles"])
    v = geometry["hair_xyz"]
    spec = json.loads((folder / "case.json").read_text(encoding="utf8"))
    refs = spec["references"]
    output = []
    for index, name in enumerate(("face", "left", "right")):
        camera = fields[index][0]
        box = crop_box(camera, v, 0.06)
        image = Image.open(refs[name]).convert("RGB")
        rgb = np.asarray(image.crop(box))
        x0, y0, x1, y1 = box
        mask = fields[index][3][y0:y1, x0:x1]
        _, depth = head.raster(camera, box)
        valid = np.isfinite(depth)
        if not np.any(valid):
            continue
        anatomy = None
        if spec.get("scan_carve"):
            from pathlib import Path

            metadata = json.loads(
                (Path(refs[name]).parent.parent / "normalization.json").read_text()
            )
            landmarks = metadata["views"]["front" if name == "face" else name]["after"]
            anatomy = {key: np.asarray(xy) - box[:2] for key, xy in landmarks.items()}
        paths = image_paths(
            rgb,
            mask,
            valid,
            max(x1 - x0, y1 - y0),
            index == 0,
            continuous=anatomy is not None,
            anatomy=anatomy,
        )
        draw = ImageDraw.Draw(image)
        for path in paths:
            lifted = lift(
                path,
                box,
                fields[index],
                depth,
                [field for j, field in enumerate(fields) if j != index],
            )
            if lifted is None:
                continue
            pts, pixels, offset = lifted
            # Connect to the closest compatible measured parent trajectory. Its
            # already bound proximal arc supplies the physically observed root.
            candidates = []
            for lock in locks:
                p = np.asarray(lock["points_m"])
                dif = np.linalg.norm(p - pts[0], axis=1)
                dot = np.sum(
                    unit(np.gradient(p, axis=0))
                    * unit(pts[min(5, len(pts) - 1)] - pts[0]),
                    axis=1,
                )
                score = dif + 0.010 * (1 - dot)
                pick = int(np.argmin(score))
                candidates.append((float(score[pick]), pick, lock))
            _, at, parent = min(candidates, key=lambda x: x[0])
            prefix = np.asarray(parent["points_m"])[: at + 1]
            positions, _, _ = resample(np.vstack((prefix, pts)), 20)
            # Estimate transverse breadth by sampling the dark cross-image
            # depression against nearby skin; depth aspect is a prior for these
            # photo-only wisps and is explicitly distinguished in the manifest.
            gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY).astype(float)
            theta = unit(np.gradient(pixels, axis=0))
            normal = np.column_stack((-theta[:, 1], theta[:, 0]))
            offsets = np.arange(-7, 8)
            uv = np.rint(
                pixels[:, None] + normal[:, None] * offsets[None, :, None]
            ).astype(int)
            xs = uv[:, :, 0].clip(0, gray.shape[1] - 1)
            ys = uv[:, :, 1].clip(0, gray.shape[0] - 1)
            samples = gray[ys, xs]
            base = np.median(samples[:, [0, 1, -2, -1]], axis=1)
            width_px = np.sum(
                samples < (0.5 * (base + samples[:, 7]))[:, None], axis=1
            ).clip(1, 10)
            pixel_scale = np.mean(
                np.linalg.norm(np.asarray(camera["projection"])[:, :3], axis=1)
            )
            widths = (
                np.interp(
                    np.linspace(0, 1, 20), np.linspace(0, 1, len(pixels)), width_px
                )
                / pixel_scale
                * 1000
            )
            widths = gaussian_filter1d(widths, 1)
            k = len(locks) + len(output)
            color = list(
                colorsys.hsv_to_rgb((k * 0.6180339887498949 + 0.07) % 1, 0.68, 0.94)
            ) + [1.0]
            trace = {
                "view": name,
                "pixels": pixels[:: max(1, len(pixels) // 28)].round(1).tolist(),
                "distal_pixel": pixels[-1].round(1).tolist(),
                "parent_lock": parent["lock_id"],
                "secondary_fit_views": [
                    v for v in ("face", "left", "right") if v != name
                ],
                "median_depth_over_head_mm": offset,
                "source": "continuous dark ridge into exposed facial skin",
            }
            output.append(
                {
                    "lock_id": k,
                    "role": "hero_wisp",
                    "rgba": color,
                    "points_m": positions.tolist(),
                    "width_mm": widths.round(4).tolist(),
                    "thickness_mm": (widths * 0.55).round(4).tolist(),
                    "twist_rad": [0.0] * 20,
                    "_HOST": parent["_HOST"],
                    "_BIND": parent["_BIND"],
                    "face_count": 0,
                    "trace": trace,
                    "profile_source": "photo transverse dark-ridge breadth; 0.55 thickness/width prior",
                }
            )
            draw.line([tuple(x) for x in pixels], fill=(0, 245, 235), width=2)
        image.crop(box).save(folder / f"wisp-traces-{name}.png")
    return output


def trace_error(pixels, wire_pixels, observed_tip):
    """Distance from each observed photo sample to its nearest projected finite guide segment."""
    trace = np.asarray(pixels, float)
    wire = np.asarray(wire_pixels, float)
    if (
        trace.ndim != 2
        or trace.shape[1] != 2
        or not len(trace)
        or wire.ndim != 2
        or wire.shape[1] != 2
        or len(wire) < 2
        or not np.isfinite(trace).all()
        or not np.isfinite(wire).all()
    ):
        raise ValueError("Trace and wire require finite native-pixel 2D positions")
    direction = np.diff(wire, axis=0)
    relative = trace[:, None] - wire[:-1]
    fraction = np.sum(relative * direction, axis=2) / np.maximum(
        np.sum(direction**2, axis=1), 1.0e-12
    )
    residual = relative - fraction.clip(0, 1)[:, :, None] * direction
    error = np.linalg.norm(residual, axis=2).min(axis=1)
    worst = int(np.argmax(error))
    return {
        "samples": len(trace),
        "median_px": float(np.median(error)),
        "p95_px": float(np.quantile(error, 0.95)),
        "max_px": float(error[worst]),
        "worst_observation_px": trace[worst].tolist(),
        "tip_error_px": float(np.linalg.norm(wire[-1] - observed_tip)),
        "observed_tip_px": np.asarray(observed_tip).tolist(),
        "projected_tip_px": wire[-1].tolist(),
    }


def verify_wisps(folder):
    """Qualify fitted photo-only guides against their original, immutable native-pixel traces."""
    from pathlib import Path

    from .edits import atomic
    from .geometry import digest

    folder = Path(folder)
    document = json.loads((folder / "locks.json").read_text(encoding="utf8"))
    cameras = json.loads((folder / "cameras.json").read_text(encoding="utf8"))
    references = json.loads((folder / "case.json").read_text(encoding="utf8"))[
        "references"
    ]
    results = []
    for lock in document["locks"]:
        trace = lock.get("trace")
        if not trace or not trace.get("pixels"):
            continue
        name = trace["view"]
        wire = project(cameras[name], np.asarray(lock["points_m"]))
        result = trace_error(trace["pixels"], wire, trace["distal_pixel"])
        results.append(
            {
                **result,
                "lock_id": lock["lock_id"],
                "view": name,
                "source_photo_sha256": digest(references[name]),
                "native_size": cameras[name]["size"],
                "secondary_depth_views": trace.get("secondary_fit_views", []),
            }
        )
    receipt = {
        "fitted_manifest_sha256": digest(folder / "locks.json"),
        "lock_count": len(results),
        "locks": results,
        "measurement": "Observed native-image ridge samples to nearest finite projected centerline segment. Tip is scored separately in original photo pixels.",
        "interpretation": "Crossing dark features such as eyebrows can shift the detected ridge locally. Inspect the recorded worst sample on the source overlay; a second profile that supports depth does not supply a second trace.",
    }
    atomic(
        folder / "wisp-verification.json",
        (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode(),
    )
    return receipt
