"""Recover additional editable face-framing locks from registered training photographs."""

import copy
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, map_coordinates, maximum_filter
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial import cKDTree

from .edits import bind_root, color, read_state, spline_samples
from .envelopes import loft
from .geometry import digest
from .lock_profiles import resample
from .projection import Mesh, crop_box, project, read_json
from .wisps import lift, trace_error


def _fields(folder, cameras):
    result = {}
    for name in ("face", "left", "right"):
        prefix = folder / "refs"
        result[name] = (
            cameras[name],
            np.load(prefix / f"{name}_orientation.npy"),
            np.load(prefix / f"{name}_confidence.npy"),
            np.array(Image.open(prefix / f"{name}_mask.png").convert("L")) > 127,
        )
    return result


def _ridge(gray):
    """Bilateral dark valleys normalized by local contrast, including dark hair-on-hair."""
    gray = cv2.GaussianBlur(gray.astype("f4"), (0, 0), 0.7)
    background = cv2.GaussianBlur(gray, (0, 0), 6)
    contrast = cv2.GaussianBlur(abs(gray - background), (0, 0), 4)
    strengths = []
    for radius in (2, 4, 7):
        flanks = np.minimum(
            np.roll(gray, radius, axis=1), np.roll(gray, -radius, axis=1)
        )
        strengths.append(np.maximum(flanks - gray, 0))
    return np.clip(np.max(strengths, axis=0) / (4.5 + contrast * 0.5), 0, 3)


def _best_trace(strength, valid, dense, old_paths, anchor, mirror):
    """Second-order shortest path with exclusion around previously identified centerlines."""
    height, width = strength.shape
    span = np.ptp(anchor[:, 1])
    yy, xx = np.mgrid[:height, :width]
    near = np.zeros_like(valid, np.uint8)
    for path in old_paths:
        cv2.polylines(
            near, [np.rint(path).astype("i4")], False, 1, max(5, round(span * 0.027))
        )
    away = cv2.distanceTransform(1 - near, cv2.DIST_L2, 3)
    xline = np.interp(yy[:, 0], anchor[:, 1], anchor[:, 0])
    lateral = (xline[:, None] - xx) * mirror / span
    allowed = valid & (lateral > -0.09) & (lateral < 0.42)
    top, bottom = np.clip(
        np.rint([anchor[0, 1] - span * 0.09, anchor[-1, 1] + span * 0.045]),
        0,
        height - 1,
    ).astype(int)
    sx = np.nonzero(allowed[top:bottom].any(0))[0]
    if not len(sx):
        return None
    lo, hi = max(0, sx.min() - 4), min(width, sx.max() + 5)
    dense = dense[:, lo:hi]
    allowed = allowed[:, lo:hi]
    response = np.minimum(strength[:, lo:hi], 2.4)
    margin = away[:, lo:hi]
    score = response - 0.58 - 2.8 * np.exp(-margin / 2.0)
    directions = np.arange(-2, 3)
    n = hi - lo
    previous = np.full((5, n), -1e5, dtype="f4")
    back = np.full((bottom - top + 1, 5, n), -1, dtype="i1")
    cols = np.arange(n)
    choices = []
    for y in range(top, bottom + 1):
        current = np.full_like(previous, -1e5)
        padded = np.pad(previous, ((0, 0), (2, 2)), constant_values=-1e5)
        for di, dx in enumerate(directions):
            pred = (
                padded[:, 2 - dx : 2 - dx + n]
                - (0.55 * np.abs(directions - dx))[:, None]
            )
            idx = np.argmax(pred, axis=0)
            value = pred[idx, cols] + score[y] - 0.085 * abs(dx)
            restart = (
                dense[y] & (y <= top + span * 0.25) & (margin[y] > 0) & (value <= 0)
            )
            current[di] = np.where(allowed[y], np.where(restart, 0, value), -1e5)
            back[y - top, di] = np.where(restart, -1, idx)
        if y > anchor[0, 1] + span * 0.57:
            # Distal centerlines must have direct dark-line support away from the old guide.
            possible = (response[y] > 0.8) & (margin[y] > 0) & allowed[y]
            quality = np.where(possible, current.max(0), -1e5)
            x = int(quality.argmax())
            if quality[x] > span * 0.12:
                choices.append((quality[x], y, x, current[:, x].argmax()))
        previous = current
    if not choices:
        return None
    _, y, x, di = max(choices)
    line = []
    while y >= top and 0 <= x < n:
        line.append((x + lo, y))
        prev = int(back[y - top, di, x])
        if prev < 0:
            break
        x -= int(directions[di])
        di, y = prev, y - 1
    pixels = np.asarray(line[::-1], dtype=float)
    return pixels if np.ptp(pixels[:, 1]) > span * 0.48 else None


def _clear_visible_surface(lock, cam, depth, box):
    """Fit only depth to the continuous photographed shaft, leaving its screen trace fixed."""
    view = np.asarray(cam["toward_camera"])
    pos = np.asarray(lock["points_m"])
    original = pos @ view * 1000
    n = len(pos)
    second = np.diff(np.eye(n), n=2, axis=0)
    # Include the near side of each three-pixel footprint. An exact integer pixel
    # on an oblique temple can lie several millimetres behind the neighboring pixel.
    near = maximum_filter(depth, size=3)
    near = np.where(np.isfinite(near), near, -10.0)
    idx = np.arange(n)
    samples = np.linspace(0, n - 1, (n - 1) * 12 + 1)
    weights = np.maximum(1 - abs(samples[:, None] - idx), 0)
    # The follicle stays on its measured triangle. The clearance grows continuously
    # with distance from the attached root and provides room for measured sections.
    floor = 2.3 * (1 - np.exp(-samples / 1.2))
    for _ in range(3):
        line = weights @ pos
        cubic = spline_samples(lock, steps=12)
        deficit = []
        for points in (line, cubic):
            uv = project(cam, points) - box[:2]
            required = map_coordinates(near, uv.T[::-1], order=1, mode="nearest") * 1000
            deficit.append(required - points @ view * 1000 + floor)
        need = np.max(deficit, axis=0)
        # The near-side footprint necessarily contains neighboring triangles above
        # the root. Ramp its conservative bound over the first half-segment.
        need[:7] *= np.linspace(0, 1, 7)
        if need[1:].max() <= 0.01:
            break
        z = pos @ view * 1000

        def loss(delta, z=z):
            moved = z + np.r_[0.0, delta]
            return np.sum((moved - original) ** 2) + 7 * np.sum((second @ moved) ** 2)

        def gradient(delta, z=z):
            moved = z + np.r_[0.0, delta]
            return (2 * (moved - original) + 14 * second.T @ (second @ moved))[1:]

        result = minimize(
            loss,
            np.maximum(0.0, need[12::12]),
            jac=gradient,
            constraints=LinearConstraint(weights[1:, 1:], need[1:], np.inf),
            method="SLSQP",
            options={"ftol": 1e-7, "maxiter": 90},
        )
        if not result.success and np.min(weights[1:, 1:] @ result.x - need[1:]) < -0.02:
            raise ValueError("No feasible depth curve in the photographed fringe")
        pos[1:] += result.x[:, None] * view[None, :] / 1000
        lock["points_m"] = pos.tolist()


def _trace_lock(item_id, pixels, fields, geometry, depth, box, gray):
    cam = fields["face"][0]
    local = pixels - box[:2]
    lifted = lift(local, box, fields["face"], depth, [fields["left"], fields["right"]])
    if lifted is None:
        return None
    pts, photo, offset = lifted
    # A narrow hair crossing the helix cannot reproduce the abrupt depth step
    # between the ear and the cheek. Interpolate across that depth discontinuity.
    view = np.asarray(cam["toward_camera"])
    depth_m = pts @ view
    clearance = gaussian_filter1d(depth_m, max(2, len(pts) * 0.045), mode="nearest")
    pts += (clearance - depth_m)[:, None] * view
    smooth = gaussian_filter1d(pts, max(2, len(pts) * 0.021), axis=0, mode="nearest")
    t = np.linspace(0, 1, len(pts))[:, None]
    smooth += (pts[0] - smooth[0]) * (1 - t) + (pts[-1] - smooth[-1]) * t
    points = resample(smooth, 20)[0]
    lock = {
        "lock_id": item_id,
        "role": "hero_wisp",
        "rgba": color(item_id),
        "face_count": 0,
        "twist_rad": [0.0] * len(points),
    }
    bind_root(lock, points, geometry)
    _clear_visible_surface(lock, cam, depth, box)
    # Sample width independently down the observed trace. Use a weighted
    # local median to avoid interpreting neighboring hairs as one broad shaft.
    y, x = np.rint(photo).astype(int).T[::-1]
    widths = []
    n = 6
    for dx, dy in zip(x, y, strict=True):
        row = gray[
            dy, np.clip(np.arange(dx - n, dx + n + 1), 0, gray.shape[1] - 1)
        ].astype(float)
        level = (min(np.max(row[:n]), np.max(row[n + 1 :])) + row[n]) / 2
        left = next((j for j in range(1, n + 1) if row[n - j] >= level), n)
        right = next((j for j in range(1, n + 1) if row[n + j] >= level), n)
        widths.append(left + right - 1)
    scale = np.linalg.norm(np.asarray(cam["projection"])[:, :3], axis=1).mean()
    width = (
        1000
        / scale
        * np.interp(
            np.linspace(0, 1, len(points)),
            np.linspace(0, 1, len(widths)),
            gaussian_filter1d(np.asarray(widths, float), 6),
        )
    )
    lock["width_mm"] = width.tolist()
    lock["thickness_mm"] = (width * 0.5).tolist()
    lock["profile_source"] = (
        "Observed bilateral shaft half-contrast width; 0.50 depth/width prior."
    )
    lock["trace"] = {
        "view": "face",
        "pixels": photo[:: max(1, len(photo) // 36)].tolist(),
        "distal_pixel": photo[-1].tolist(),
        "secondary_fit_views": ["left", "right"],
        "median_depth_over_head_mm": offset,
        "source": "Independent continuous bilateral dark ridge in original face photo.",
    }
    return lock


def _trace_separation(trace, neighbor):
    """Median side separation in shared native image rows, including crossing strands."""
    trace, neighbor = np.asarray(trace), np.asarray(neighbor)
    first = max(trace[0, 1], neighbor[0, 1])
    last = min(trace[-1, 1], neighbor[-1, 1])
    if last < first:
        return None
    rows = np.arange(first, last + 1)
    a = np.interp(rows, trace[:, 1], trace[:, 0])
    b = np.interp(rows, neighbor[:, 1], neighbor[:, 0])
    return float(np.median(abs(a - b)))


def _photo_panel(image, box, baseline, output, camera, evidence):
    a = image.crop(box)
    b = a.copy()
    tint = ((46, 225, 224), (255, 162, 36), (69, 255, 121), (255, 105, 216))
    for sheet, locks in ((a, baseline), (b, output)):
        draw = ImageDraw.Draw(sheet)
        for index, lock in enumerate(
            item for item in locks if item.get("trace", {}).get("view") == "face"
        ):
            pts = project(camera, lock["points_m"]) - box[:2]
            draw.line([tuple(v) for v in pts], fill=tint[index % len(tint)], width=2)
            draw.text(
                tuple(pts[-1] + [3, -7]),
                str(lock["lock_id"]),
                fill=tint[index % len(tint)],
            )
    result = Image.new("RGB", (a.width * 3, a.height))
    for i, item in enumerate((image.crop(box), a, b)):
        result.paste(item, (i * a.width, 0))
    result.save(evidence / "photo-wisps-before-after.png")


def _coverage(locks, geom, fields, folder):
    center = np.percentile(geom["hair_xyz"], [2, 98], axis=0).mean(0)
    head = Mesh(geom["xyz"], geom["triangles"])
    views = []
    votes = [np.zeros(len(lock["points_m"])) for lock in locks]
    for name in ("face", "left", "right"):
        cam, _, _, mask = fields[name]
        box = crop_box(cam, geom["hair_xyz"], 0.07)
        x, y, xe, ye = box
        target = mask[y:ye, x:xe]
        _, depths = head.raster(cam, box)
        hit = np.isfinite(depths)
        yy, xx = np.indices(target.shape)
        ry, rx = np.nonzero(target)
        yl, yh = np.quantile(ry, [0.02, 0.98])
        skin = ~target & hit
        distance = cv2.distanceTransform((~skin).astype("u1"), cv2.DIST_L2, 3)
        # Only hair next to a skin-facing boundary contributes to filling.
        zone = hit & (yy > yl + (yh - yl) * 0.22) & (yy < yl + (yh - yl) * 0.78)
        zone &= distance < (yh - yl) * 0.13
        if name == "face":
            xmid = np.median(rx)
            zone &= abs(xx - xmid) < np.ptp(rx) * 0.44
        views.append((cam, box, target, depths, zone))

    def observe(current):
        mesh, _ = loft(current, center)
        rendered = []
        for cam, box, target, depth, zone in views:
            _, d = mesh.raster(cam, box)
            on = np.isfinite(d) & (d >= depth - 0.0002)
            miss = target & ~on & zone
            spill = on & ~target & zone
            rendered.append((on, miss, spill))
        return rendered

    orig = observe(locks)
    for (cam, box, target, depth, zone), (_on, miss, spill) in zip(
        views, orig, strict=True
    ):
        pts = np.concatenate([lock["points_m"] for lock in locks])
        loc = np.repeat(np.arange(len(locks)), [len(v) for v in votes])
        station = np.concatenate([np.arange(len(v)) for v in votes])
        uv = project(cam, pts) - box[:2]
        ix, iy = np.rint(uv).astype(int).T
        within = (ix >= 0) & (ix < zone.shape[1]) & (iy >= 0) & (iy < zone.shape[0])
        ix = ix.clip(0, zone.shape[1] - 1)
        iy = iy.clip(0, zone.shape[0] - 1)
        visible = pts @ np.asarray(cam["toward_camera"]) >= depth[iy, ix] - 0.003
        eligible = (
            within
            & visible
            & (station > 1)
            & np.array([locks[i]["role"] != "hero_wisp" for i in loc])
        )
        ids = np.where(eligible)[0]
        if not len(ids):
            continue
        tree = cKDTree(uv[ids])
        ty, tx = np.nonzero(miss)
        if not len(ty):
            continue
        dist, closest = tree.query(np.column_stack((tx, ty)))
        span = max(zone.shape)
        count = np.bincount(closest[dist < span * 0.042], minlength=len(ids))
        for j, n in zip(ids, count, strict=True):
            if n:
                votes[loc[j]][station[j]] += min(1, n / (span * 0.022) ** 2)

    def report(data):
        return [
            {
                "missed": int(miss.sum()),
                "spill": int(spill.sum()),
                "target_px": int((v[2] & v[4]).sum()),
            }
            for v, (_, miss, spill) in zip(views, data, strict=True)
        ]

    def score(metrics):
        return sum(
            (r["missed"] + r["spill"] * 1.4) / max(1, r["target_px"]) for r in metrics
        )

    best = locks
    best_metrics = report(orig)
    best_data = orig
    runs = []
    gain = 0.0
    for step in (0.22, 0.45, 0.70):
        current = copy.deepcopy(locks)
        for lock, v in zip(current, votes, strict=True):
            w = np.asarray(lock["width_mm"])
            local = gaussian_filter1d(v.clip(0, 1), 1) if np.any(v) else v
            lock["width_mm"] = (w * (1 + step * local)).tolist()
        data = observe(current)
        metrics = report(data)
        runs.append({"gain": step, "views": metrics})
        if score(metrics) < score(best_metrics):
            best, best_metrics, best_data, gain = current, metrics, data, step
    if folder:
        tgt = views[0][2]
        zone = views[0][4]
        out = []
        for on, miss, spill in (orig[0], best_data[0]):
            painted = np.repeat((tgt.astype("u1") * 72)[..., None], 3, axis=2)
            painted[zone & on & tgt] = [74, 147, 92]
            painted[miss] = [227, 116, 57]
            painted[spill] = [144, 105, 220]
            out.append(painted)
        Image.fromarray(np.concatenate(out, axis=1)).save(
            folder / "frontal-coverage-before-after.png"
        )
    return best, {
        "views": ["face", "left", "right"],
        "before": report(orig),
        "after": best_metrics,
        "candidates": runs,
        "gain": gain,
    }


def add_front_support(locks, labels, geometry, source_folder, *, evidence=None):
    """Add training-photo-supported facial wisps and widen supported scalp-lock sections."""
    folder = Path(source_folder)
    if evidence:
        evidence = Path(evidence)
        evidence.mkdir(parents=True, exist_ok=True)
    cameras = read_json(folder / "cameras.json")
    fields = _fields(folder, cameras)
    cam, _, _, mask = fields["face"]
    source = read_json(folder / "case.json")["references"]["face"]
    photo = Image.open(source).convert("RGB")
    gray = np.asarray(photo.convert("L"))
    seed = [v for v in locks if v.get("trace", {}).get("view") == "face"]
    if not seed:
        raise ValueError(
            "No independently registered frontal wisp to locate this fringe"
        )
    old = [np.asarray(v["trace"]["pixels"], float) for v in seed]
    anchor = max(old, key=len)
    box = crop_box(cam, geometry["hair_xyz"], 0.08)
    head = Mesh(geometry["xyz"], geometry["triangles"])
    _, depth = head.raster(cam, box)
    x, y, xe, ye = box
    local = gray[y:ye, x:xe]
    signal = _ridge(local)
    base = anchor - box[:2]
    occupied = [p - box[:2] for p in old]
    mirror = 1 if base[:, 0].mean() < local.shape[1] / 2 else -1
    new = copy.deepcopy(locks)
    added = []
    for _ in range(7):
        if len(new) - len(locks) + len(seed) >= 4:
            break
        path = _best_trace(
            signal, np.isfinite(depth), mask[y:ye, x:xe], occupied, base, mirror
        )
        if path is None:
            break
        occupied.append(path)
        item = _trace_lock(
            max(k["lock_id"] for k in new) + 1,
            path + box[:2],
            fields,
            geometry,
            depth,
            box,
            gray,
        )
        if item is None:
            continue
        pts = np.asarray(item["points_m"])
        deltas = np.diff(pts, axis=0)
        tangents = deltas / np.maximum(
            1e-10, np.linalg.norm(deltas, axis=1, keepdims=True)
        )
        angle = np.degrees(
            np.arccos(np.sum(tangents[:-1] * tangents[1:], axis=1).clip(-1, 1))
        )
        wire = project(cam, pts)
        trace = item["trace"]
        err = trace_error(trace["pixels"], wire, trace["distal_pixel"])
        gaps = [_trace_separation(trace["pixels"], neighbor) for neighbor in old]
        gaps = [g for g in gaps if g is not None]
        if gaps and min(gaps) < max(4, np.ptp(base[:, 1]) * 0.02):
            continue
        if angle.max() > 65 or err["p95_px"] > 9 or err["tip_error_px"] > 6:
            continue
        added.append(
            {
                "id": item["lock_id"],
                "tip_px": trace["distal_pixel"],
                "max_bend_deg": float(angle.max()),
                "projection": err,
                "median_px_from_nearest_prior_trace": min(gaps) if gaps else None,
                "host": item["_HOST"],
            }
        )
        new.append(item)
        old.append(np.asarray(trace["pixels"]))
    best, coverage = _coverage(new, geometry, fields, evidence)
    result = {
        "training_views": ["face", "left", "right"],
        "source_photo_sha256": digest(source),
        "existing": len(seed),
        "added": added,
        "coverage": coverage,
    }
    if evidence:
        _photo_panel(photo, box, locks, best, cam, evidence)
        (evidence / "fringe-study.json").write_text(
            json.dumps(result, indent=2), encoding="utf8"
        )
    return best, labels, result


def study(source_folder, evidence):
    """Certify the additional guides independently on the complete indexed head surface."""
    from .refinement import prove_geometry

    folder = Path(source_folder)
    doc, labels, _ = read_state(folder)
    with np.load(folder / "geometry.npz") as geom:
        locks, _, result = add_front_support(
            doc["locks"], labels, geom, folder, evidence=evidence
        )
        added = {r["id"] for r in result["added"]}
        if added:
            doc["locks"] = [lock for lock in locks if lock["lock_id"] in added]
            result["clearance"] = prove_geometry(doc, geom)
            (Path(evidence) / "fringe-study.json").write_text(
                json.dumps(result, indent=2), encoding="utf8"
            )
    return result
