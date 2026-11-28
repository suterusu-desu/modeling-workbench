"""Measure stabilized local expression flow and material margins in native video pixels."""

from pathlib import Path
import json

import av
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates, median_filter
from scipy.interpolate import PchipInterpolator


def decode(path):
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def stationary_transform(rest, current, rectangles):
    """Estimate a similarity transform from current to rest on stationary support only."""
    mask = np.zeros(rest.shape, np.uint8)
    for left, top, right, bottom in rectangles:
        mask[top:bottom, left:right] = 255
    corners = cv2.goodFeaturesToTrack(rest, 320, 0.008, 5, mask=mask)
    if corners is None or len(corners) < 8:
        raise ValueError("Stationary support has too few trackable landmarks")
    levels = max(0, min(3, int(np.log2(min(rest.shape) / 80))))
    opts = dict(winSize=(21, 21), maxLevel=levels)
    forward, valid, _ = cv2.calcOpticalFlowPyrLK(rest, current, corners, None, **opts)
    back, ok, _ = cv2.calcOpticalFlowPyrLK(current, rest, forward, None, **opts)
    keep = (
        valid.ravel().astype(bool)
        & ok.ravel().astype(bool)
        & (np.linalg.norm((back - corners)[:, 0], axis=1) < 1)
    )
    if keep.sum() < 8:
        raise ValueError("Insufficient returning stationary landmarks")
    transform, inlier = cv2.estimateAffinePartial2D(
        forward[keep], corners[keep], method=cv2.RANSAC, ransacReprojThreshold=1.3
    )
    if transform is None or inlier.sum() < 8:
        raise ValueError("Rigid head registration failed")
    a = forward[keep, 0][inlier.ravel() > 0]
    b = corners[keep, 0][inlier.ravel() > 0]
    return transform, float(
        np.median(np.linalg.norm(a @ transform[:, :2].T + transform[:, 2] - b, axis=1))
    )


def dense_flow(start, end):
    """Subpixel pyramidal Farnebäck flow from start pixel coordinates into end."""
    return cv2.calcOpticalFlowFarneback(
        start, end, None, 0.5, 5, 19, 5, 7, 1.5, cv2.OPTFLOW_FARNEBACK_GAUSSIAN
    )


def sample_flow(flow, xy):
    xy = np.asarray(xy)
    return np.stack(
        [
            map_coordinates(
                flow[:, :, j], [xy[..., 1], xy[..., 0]], order=1, mode="nearest"
            )
            for j in range(2)
        ],
        axis=-1,
    )


def phase_frames(aperture, sharpness, phases, closed_index):
    """Choose chronological closing exposures by normalized aperture, then sharpness."""
    aperture = np.asarray(aperture, float)
    phases = np.asarray(phases, float)
    sharpness = np.asarray(sharpness, float)
    if (
        aperture.ndim != 1
        or sharpness.shape != aperture.shape
        or not np.isfinite(aperture).all()
        or not np.isfinite(sharpness).all()
        or phases.ndim != 1
        or len(phases) < 2
        or not np.isfinite(phases).all()
        or phases[0] != 0
        or phases[-1] != 1
        or np.any(np.diff(phases) <= 0)
        or not len(phases) - 1 <= closed_index < len(aperture)
    ):
        raise ValueError(
            "Need distinct increasing stations and enough finite exposures through peak"
        )
    span = aperture[0] - aperture[closed_index]
    if span <= 0:
        raise ValueError("Closed reference has no measured reduction in aperture")
    closure = np.clip((aperture[0] - aperture) / span, 0, 1)
    closure[: closed_index + 1] = np.maximum.accumulate(
        median_filter(closure[: closed_index + 1], size=3, mode="nearest")
    )
    closure[0] = 0
    closure[closed_index] = 1
    ids = [0]
    for k, goal in enumerate(phases[1:-1], 1):
        avail = np.arange(ids[-1] + 1, closed_index - (len(phases) - 2 - k))
        if not len(avail):
            raise ValueError("Too few distinct closing frames")
        err = abs(closure[avail] - goal)
        tied = avail[err <= err.min() + 0.018]
        ids.append(int(tied[np.argmax(sharpness[tied])]))
    return closure, np.array(ids + [closed_index])


def _curve(gray, x, prior, width, *, upper):
    """Follow a continuous lid boundary near the material prediction using oriented contrast."""
    dy = np.arange(-width, width + 1)
    y = prior[:, None] + dy
    xx = np.broadcast_to(x[:, None], y.shape)
    sample = lambda offset: map_coordinates(
        gray.astype(np.float32), [y + offset, xx], order=1, mode="nearest"
    )
    # Upper edge enters the darker iris/lash; lower edge exits it onto skin.
    polarity = 1 if upper else -1
    score = polarity * (sample(-2) - sample(2)) + 0.4 * (
        sample(-4) + sample(4) - 2 * sample(0)
    )
    cost = -score + 1.3 * dy**2 / max(1, width)
    prev = cost[0]
    trace = []
    penalty = 2 * (dy[:, None] - dy[None, :]) ** 2
    for row in cost[1:]:
        choices = prev[:, None] + penalty
        best = choices.argmin(0)
        trace.append(best)
        prev = row + choices[best, np.arange(len(dy))]
    path = [int(prev.argmin())]
    for best in reversed(trace):
        path.append(best[path[-1]])
    return prior + gaussian_filter1d(dy[path[::-1]].astype(float), 1.5)


def analyze(path, config, output, phases=(0, 0.25, 0.5, 0.75, 1)):
    """Track an expression ROI. Configuration anchors are in pixels on a declared reference width."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    errors = []
    transforms = []
    sharpness = []
    crops = []
    cv2.setNumThreads(2)
    for i, rgb in enumerate(decode(path)):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if i == 0:
            rest = gray
            scale = gray.shape[1] / config["width"]
            boxes = np.rint(np.asarray(config["stationary"]) * scale).astype(int)
            left, top, right, bottom = np.rint(np.array(config["roi"]) * scale).astype(
                int
            )
        matrix, error = (
            stationary_transform(rest, gray, boxes) if i else (np.eye(2, 3), 0.0)
        )
        local = matrix.copy()
        local[:, 2] -= [left, top]
        crop = cv2.warpAffine(gray, local, (right - left, bottom - top))
        crops.append(crop)
        errors.append(error)
        transforms.append(matrix)
        sharpness.append(float(cv2.Laplacian(crop, cv2.CV_32F).var()))
    stop = config.get("peak_frame", config.get("closed_frame"))
    if not isinstance(stop, int) or not 0 < stop < len(crops):
        raise ValueError("The peak exposure must occur after rest and within the clip")
    if "margin" in config:
        ap, features = _margin_track(crops, config["margin"], scale, left, top, stop)
    else:
        landmarks = np.asarray(config["material_points"], float) * scale - [left, top]
        ap, tracks = material_progress(crops, landmarks, stop)
        features = {"material_tracks": tracks + [left, top]}
    closure, indices = phase_frames(ap, sharpness, phases, stop)
    # Compose consecutive small flows at their advected material coordinates.
    ygrid, xgrid = np.indices(crops[0].shape, dtype=np.float32)
    grid = np.stack([xgrid, ygrid], axis=-1)
    adv = grid.copy()
    fields = [np.zeros_like(grid)]
    phase_flows = [np.zeros_like(grid)]
    station = 1
    for i in range(1, indices[-1] + 1):
        previous = adv.copy()
        flow = dense_flow(crops[i - 1], crops[i])
        adv += cv2.remap(
            flow,
            adv[:, :, 0],
            adv[:, :, 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        while station < len(phases) - 1 and closure[i] >= phases[station]:
            fraction = (phases[station] - closure[i - 1]) / max(
                closure[i] - closure[i - 1], 1.0e-9
            )
            phase_flows.append(
                previous - grid + np.clip(fraction, 0, 1) * (adv - previous)
            )
            station += 1
        if i in indices:
            fields.append(adv - grid)
    phase_flows.append(adv - grid)
    for i, rgb in enumerate(decode(path)):
        if i in indices:
            aligned = cv2.warpAffine(
                rgb,
                transforms[i],
                (rgb.shape[1], rgb.shape[0]),
                borderMode=cv2.BORDER_REPLICATE,
            )
            Image.fromarray(aligned).save(out / f"frame-{list(indices).index(i)}.png")
    if "all_curves" in features:
        features["curves"] = features["all_curves"][indices]
    np.savez_compressed(
        out / "motion.npz",
        flow=phase_flows,
        exposure_flow=fields,
        **features,
        closure=closure,
        indices=indices,
        phases=phases,
        roi=[left, top, right, bottom],
        transforms=transforms,
    )
    report = dict(
        source=str(path),
        dimensions=list(rest.shape[::-1]),
        selected=indices.tolist(),
        measured_phase=closure[indices].tolist(),
        closure_px=ap[indices].tolist(),
        stationary_residual_max_px=max(errors),
        selected_sharpness=np.array(sharpness)[indices].tolist(),
    )
    (out / "measurement.json").write_text(json.dumps(report, indent=2))
    return report


def _margin_track(crops, anchors, scale, left, top, stop):
    shapes = []
    anchors = np.asarray(anchors) * scale
    x = np.linspace(anchors[0, 0], anchors[-1, 0], 64) - left
    op, lo, seam = PchipInterpolator(
        anchors[:, 0] - left, anchors[:, 1:] - top, axis=0
    )(x).T
    # The phase cue uses the exposed globe and immediately adjoining skin only.
    yy, xx = np.indices(crops[0].shape)
    xmin = x[4]
    xmax = x[-5]
    mask = (
        (xx >= xmin)
        & (xx <= xmax)
        & (yy >= np.interp(xx, x, op) - 3)
        & (yy <= np.interp(xx, x, np.maximum(lo, seam)) + 3)
    )
    first = crops[0][mask].astype(float)
    change = crops[stop][mask].astype(float) - first
    if change @ change < 1:
        raise ValueError("Reference endpoints are indistinguishable")
    for i, crop in enumerate(crops):
        # Compare the change of occlusion at each column; a skin-color projection provides a seed,
        # while the subpixel image boundary supplies the measured aperture used for phase selection.
        t = np.clip(((crop[mask] - first) @ change) / (change @ change), 0, 1)
        u = _curve(
            crop, x, op * (1 - t) + seam * t, max(3, round(12 * scale)), upper=True
        )
        l = _curve(
            crop, x, lo * (1 - t) + seam * t, max(3, round(7 * scale)), upper=False
        )
        if i == stop:
            u = l = _curve(crop, x, seam, max(2, round(5 * scale)), upper=True)
        shapes.append([u, np.maximum(l, u)])
    curves = np.array(shapes)
    ap = np.median((curves[:, 1] - curves[:, 0])[:, 12:-12], axis=1)
    return ap, {"x": x + left, "all_curves": curves + top}


def material_progress(crops, landmarks, peak):
    """Project tracked material trajectories onto their neutral-to-peak displacement.

    Works for opening, translation and asymmetric expressions without assuming an eyelid axis.
    """
    positions = np.array(landmarks, float)
    tracks = [positions.copy()]
    for a, b in zip(crops, crops[1:]):
        positions = positions + sample_flow(dense_flow(a, b), positions)
        tracks.append(positions.copy())
    tracks = np.stack(tracks)
    delta = tracks[peak] - tracks[0]
    length = np.linalg.norm(delta, axis=1)
    valid = length > 0.5
    if not valid.any():
        raise ValueError("No feature has resolvable material travel")
    remaining = (
        np.einsum("tij,ij->ti", tracks[peak, valid] - tracks[:, valid], delta[valid])
        / length[valid]
    )
    return np.median(remaining, axis=1), tracks
