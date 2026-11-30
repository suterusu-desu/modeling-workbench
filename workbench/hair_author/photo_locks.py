"""Recover surface locks by tracing photographic axial ridges on six calibrated depth maps."""

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
)
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ..likeness_audit.audit import VIEWS
from ..strand_binding import unit


def trace(cam, mask, angle, confidence, depth, prior, rng):
    p = np.asarray(cam["projection"])
    axis = np.array(cam["toward_camera"])
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("u1"))
    active = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] > mask.sum() * 0.01) + 1
    mask = np.isin(labels, active)
    valid = np.isfinite(depth) & mask
    dist, index = distance_transform_edt(~valid, return_indices=True)
    depth = gaussian_filter(depth[tuple(index)], 2.0)
    pre = prior @ p[:, :3].T + p[:, 3]
    tangent = unit(np.diff(pre, axis=1))
    points = (pre[:, 1:] + pre[:, :-1]) * 0.5
    eligible = (np.asarray(prior[:, 1:]) @ axis) > np.quantile(prior @ axis, 0.37)
    tree = cKDTree(points[eligible])
    ref = tangent[eligible]
    weight = np.nan_to_num(confidence) * mask
    axial = np.stack(
        [
            gaussian_filter(np.nan_to_num(f) * weight, 2.5)
            for f in (np.cos(2 * angle), np.sin(2 * angle))
        ]
    )
    # Short exposed layers need endpoints across the interior as well as along
    # the silhouette. Every endpoint comes from an observed hair pixel.
    yy, xx = np.mgrid[8 : mask.shape[0] : 28, 8 : mask.shape[1] : 28]
    xx += rng.integers(-7, 8, xx.shape)
    yy += rng.integers(-7, 8, yy.shape)
    xx = xx.clip(0, mask.shape[1] - 1)
    yy = yy.clip(0, mask.shape[0] - 1)
    sites = np.column_stack((xx[mask[yy, xx]], yy[mask[yy, xx]]))
    contours = cv2.findContours(
        mask.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]
    edges = np.concatenate([v[::18, 0] for v in contours])
    sites = np.vstack((edges, sites)).astype(float)
    h, w = mask.shape
    # Initial sign follows local transported guide flow; from there propagate
    # the oriented tangent continuously along the measured (unoriented) field.
    prev = -unit(ref[tree.query(sites, k=5)[1]].mean(1))
    prev[prev[:, 1] > 0.5] *= -1
    curves = [sites.copy()]
    live = np.ones(len(sites), bool)
    length = np.zeros(len(sites), int)
    for i in range(60):
        coords = sites.T[::-1]
        ax = np.array(
            [map_coordinates(im, coords, order=1, mode="nearest") for im in axial]
        ).T
        theta = np.arctan2(ax[:, 1], ax[:, 0]) * 0.5
        direction = np.column_stack((np.cos(theta), np.sin(theta)))
        direction *= np.where((direction * prev).sum(1) < 0, -1, 1)[:, None]
        direction = unit(0.63 * direction + 0.37 * prev)
        nextpt = sites + direction * 5.5
        x, y = nextpt.round().astype(int).T
        use = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        x = x.clip(0, w - 1)
        y = y.clip(0, h - 1)
        live &= use & mask[y, x] & (dist[y, x] < 19)
        sites = np.where(live[:, None], nextpt, sites)
        prev = direction
        length += live
        curves.append(sites.copy())
    curves = np.stack(curves, axis=1)
    inv = np.linalg.pinv(p[:, :3])
    result = []
    for i in np.flatnonzero(length >= 13):
        pix = curves[i, : length[i] + 1][::-1]
        z = map_coordinates(depth, pix.T[::-1], order=1, mode="nearest")
        # Break depth discontinuities at the ear and at projected hair overlaps.
        jumps = np.flatnonzero(abs(np.diff(z)) > 0.010)
        if len(jumps):
            pix = pix[jumps[-1] + 1 :]
            z = z[jumps[-1] + 1 :]
        if len(z) < 14:
            continue
        spatial = (pix - p[:, 3]) @ inv.T + gaussian_filter1d(z, 1.4)[:, None] * axis
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(spatial, axis=0), axis=1))]
        if arc[-1] < 0.022 or arc[-1] > 0.21:
            continue
        qs = np.linspace(0, arc[-1], 20)
        result.append(np.column_stack([np.interp(qs, arc, a) for a in spatial.T]))
    return np.asarray(result)


def outer_paths(base, cams, volume, prior, stock, layer, seed=1192):
    rng = np.random.default_rng(seed)
    obs = []
    sources = []
    for i, name in enumerate(VIEWS):
        key = "face" if name == "front" else name
        folder = base / "refs"
        observed = trace(
            cams[key],
            np.asarray(Image.open(folder / (key + "_mask.png")).convert("L")) > 127,
            np.load(folder / (key + "_orientation.npy")),
            np.load(folder / (key + "_confidence.npy")),
            volume[name],
            prior,
            rng,
        )
        # Preserve all six orientations. Neighbouring camera depths often
        # describe the same exterior locks, so thin in metric endpoint space.
        rng.shuffle(observed)
        obs.extend(observed)
        sources.extend([i] * len(observed))
    obs = np.stack(obs)
    sources = np.array(sources)
    order = rng.permutation(len(obs))
    desc = np.column_stack((obs[:, -1], 0.5 * obs[:, 0])) / 0.0036
    _, uniq = np.unique(np.floor(desc[order]).astype(int), axis=0, return_index=True)
    order = order[np.sort(uniq)]
    obs = obs[order]
    sources = sources[order]
    avail = np.flatnonzero(layer == 1)
    # Associate actual registered follicles with reachable photographic locks.
    # A distant lock must never route through the cranium to reach its follicle.
    from scipy.spatial.distance import cdist

    cost = cdist(prior[avail, 0], obs[:, 0]) + 0.25 * cdist(
        prior[avail, -1], obs[:, -1]
    )
    a, b = linear_sum_assignment(cost)
    ids = avail[a]
    keep = np.linalg.norm(prior[ids, 0] - obs[b, 0], axis=1) < 0.048
    ids = ids[keep]
    b = b[keep]
    fit = prior.copy()
    label = np.full(len(fit), -1, "i4")
    for g, j in zip(ids, b):
        rt = stock[g, 0]
        curve = obs[j]
        v = curve[0] - rt
        # Ease off the root, then follow the surface trace at physical arc length.
        # A short transition preserves source detail through most of the shaft.
        a = unit(stock[g, 1] - rt)
        d = np.linalg.norm(v)
        start = np.array(
            [rt, rt + 0.22 * v + 0.2 * d * a, rt + 0.62 * v + 0.15 * d * a]
        )
        path = np.vstack((start, curve))
        ds = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        sample = np.linspace(0, ds[-1], stock.shape[1])
        fit[g] = np.stack([np.interp(sample, ds, k) for k in path.T], axis=1)
        label[g] = sources[j]
    return fit, label
