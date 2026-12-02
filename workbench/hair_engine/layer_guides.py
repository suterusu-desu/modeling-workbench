"""Editable, anatomically layered scalp guides in head-local metres (+X face, +Z up).

Each guide starts on a native scalp triangle. Four independent families of
space curves are combed across the head, then drape alongside the real ears.
Only native scalp geometry, part and hairline enter construction.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..strand_binding import unit
from .heat import smooth

LAYER_NAMES = ("BaseNape", "MidParietal", "CrownCanopy", "OuterWisps")
_LAYER_FRACTIONS = np.array([0.18, 0.30, 0.45, 0.07])
_LENGTHS = np.array([[0.060, 0.130], [0.120, 0.170], [0.150, 0.220], [0.145, 0.219]])


@dataclass(frozen=True)
class EarCapsules:
    """Two extruded ellipsoids enclosing the actual projecting pinnae."""

    centers: np.ndarray
    radii: np.ndarray
    half_spines: np.ndarray

    def distance(self, points):
        """Conservative signed clearance in metres, negative inside either ear."""
        d = np.asarray(points)[..., None, :] - self.centers
        d[..., 2] -= np.clip(d[..., 2], -self.half_spines, self.half_spines)
        return ((np.linalg.norm(d / self.radii, axis=-1) - 1) * self.radii.min(1)).min(
            -1
        )


@dataclass(frozen=True)
class _HeadFrame:
    center: np.ndarray
    breadth: float
    depth: float
    top: float
    bottom: float
    heavy_side: int
    ears: EarCapsules


def _anatomy(scalp, ear_landmarks=None):
    head = scalp.head.xyz
    caps = scalp.centroids[scalp.eligible]
    top = float(caps[:, 2].max())
    bottom = float(np.quantile(caps[:, 2], 0.004))
    vault = caps[caps[:, 2] > bottom + 0.48 * (top - bottom)]
    lo, hi = np.quantile(vault, (0.005, 0.995), axis=0)
    center = (lo + hi) * 0.5
    breadth = 0.5 * (hi[1] - lo[1])
    depth = 0.5 * (hi[0] - lo[0])
    # The helix protrudes laterally beyond the temporal vault. Search the
    # anatomical ear band, excluding the wider shoulders of a neck-length mesh.
    band = head[
        (head[:, 2] < top - 1.04 * breadth)
        & (head[:, 2] > top - 2.32 * breadth)
        & (abs(head[:, 0] - center[0]) < 0.82 * depth)
    ]
    bounds, radii, spines = [], [], []
    for side in (-1, 1):
        width = side * (band[:, 1] - center[1])
        rim = band[width > max(breadth * 1.015, np.quantile(width, 0.91))]
        if len(rim) < 8:
            raise ValueError(
                "Native head has insufficient bilateral projecting ear support"
            )
        low, high = np.quantile(rim, (0.015, 0.985), axis=0)
        if ear_landmarks is not None:
            marked = np.asarray(ear_landmarks)
            in_rim = (
                (side * (marked[:, 1] - center[1]) > 0.85 * breadth)
                & (marked[:, 0] > low[0] - 0.016)
                & (marked[:, 0] < high[0] + 0.020)
                & (marked[:, 2] > low[2] - 0.012)
                & (marked[:, 2] < high[2] + 0.012)
            )
            if np.count_nonzero(in_rim) >= 3:
                marked_low, marked_high = np.quantile(
                    marked[in_rim], (0.02, 0.98), axis=0
                )
                low = np.minimum(low, marked_low)
                high = np.maximum(high, marked_high)
        extension = 0.075 * breadth
        low[1] -= extension if side > 0 else 0
        high[1] += extension if side < 0 else 0
        mid = (low + high) / 2
        radii0 = (high - low) / 2 + 0.035 * breadth
        spine = radii0[2] * 0.42
        radii0[2] -= spine
        bounds.append(mid)
        radii.append(radii0)
        spines.append(spine)
    part_side = np.sign(np.median(scalp.part[:, 1]) - center[1])
    return _HeadFrame(
        center,
        breadth,
        depth,
        top,
        bottom,
        int(-part_side or -1),
        EarCapsules(np.asarray(bounds), np.asarray(radii), np.asarray(spines)),
    )


def _vertex_normals(head):
    vertices = head.xyz[head.tri]
    face = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    normals = np.zeros_like(head.xyz)
    for i in range(3):
        np.add.at(normals, head.tri[:, i], face)
    return unit(normals)


def classify_follicles(scalp, roots, normals=None, *, frame=None):
    """Unnormalized overlapping layer weights at arbitrary native scalp roots."""
    f = frame if frame is not None else _anatomy(scalp)
    roots = np.asarray(roots)
    h = (roots[:, 2] - f.bottom) / (f.top - f.bottom)
    side = abs(roots[:, 1] - f.center[1]) / f.breadth
    back = np.clip((f.center[0] - roots[:, 0]) / f.depth, -1, 1)
    base = smooth((0.70 - h) / 0.39) * (0.65 + 0.35 * smooth((back + 0.40) / 0.8))
    mid = smooth((h - 0.14) / 0.25) * smooth((1.02 - h) / 0.26) * (0.24 + 0.76 * side)
    canopy = smooth((h - 0.40) / 0.34) * (0.87 - 0.13 * back)
    wisps = 0.36 * base + 0.47 * mid + 0.72 * canopy
    weights = np.stack((base, mid, canopy, wisps), axis=1)
    return weights * (f.ears.distance(roots) > 0.0015)[:, None]


def _apportion(total, weights, minimum=1):
    if total < minimum * len(weights):
        raise ValueError("Insufficient family budget for both part banks in each layer")
    w = np.asarray(weights, float)
    rest = total - minimum * len(w)
    exact = rest * w / w.sum()
    counts = np.floor(exact).astype(int)
    counts[np.argsort(counts - exact, kind="stable")[: rest - counts.sum()]] += 1
    return counts + minimum


def _spaced(points, count):
    """Select a metric Voronoi representative from each native rooted patch."""
    if len(points) < count:
        raise ValueError("Too few native follicle sites in this anatomical region")
    ids = np.empty(count, int)
    ids[0] = np.argmin(np.linalg.norm(points - np.mean(points, axis=0), axis=1))
    dist = np.full(len(points), np.inf)
    for i in range(1, count):
        dist = np.minimum(dist, np.sum((points - points[ids[i - 1]]) ** 2, axis=1))
        ids[i] = np.argmax(dist)
    if count > 1:
        labels = cKDTree(points[ids]).query(points)[1]
        centers = np.stack([points[labels == i].mean(0) for i in range(count)])
        ids = cKDTree(points).query(centers)[1]
    return ids


def _families(scalp, f, rng, macro_count, family_count):
    host, bary, _distance, roots = scalp.sample(rng, max(10000, 32 * family_count))
    weights = classify_follicles(scalp, roots, frame=f)
    # Assign a bank from the actual part at the follicle's anteroposterior position.
    order = np.argsort(scalp.part[:, 0])
    at_part = np.interp(roots[:, 0], scalp.part[order, 0], scalp.part[order, 1])
    side = np.where(roots[:, 1] < at_part, -1, 1)
    macro_quota = _apportion(macro_count, _LAYER_FRACTIONS, 2)
    family_quota = macro_quota + _apportion(
        family_count - macro_count, _LAYER_FRACTIONS, 0
    )
    selections, owners, layers, macro_family = [], [], [], []
    available = np.ones(len(roots), bool)
    for layer, (macros, families) in enumerate(
        zip(macro_quota, family_quota, strict=True)
    ):
        w = weights[:, layer]
        pool = available & (rng.random(len(roots)) < w / w.max())
        side_counts = np.array([np.sum(pool & (side == sign)) for sign in (-1, 1)])
        groups = _apportion(macros, side_counts)
        children = groups + _apportion(families - macros, side_counts, 0)
        for sign, count, total in zip((-1, 1), groups, children, strict=True):
            subset = np.flatnonzero(pool & (side == sign))
            points = roots[subset]
            seed = _spaced(points, count)
            partition = cKDTree(points[seed]).query(points)[1]
            quotas = _apportion(total, np.sqrt(np.bincount(partition, minlength=count)))
            for i, quota in enumerate(quotas):
                here = subset[partition == i]
                if len(here) < quota:
                    raise ValueError(
                        "A scalp macro patch has insufficient distinct roots"
                    )
                members = here[_spaced(roots[here], quota)]
                center = roots[subset[seed[i]]]
                macro_family.append(
                    len(selections)
                    + np.argmin(np.linalg.norm(roots[members] - center, axis=1))
                )
                owners.extend([len(macro_family) - 1] * len(members))
                layers.extend([layer] * len(members))
                selections.extend(members)
                available[members] = False
    ids = np.asarray(selections)
    return (
        host[ids],
        bary[ids],
        roots[ids],
        side[ids],
        np.asarray(owners),
        np.asarray(layers),
        np.asarray(macro_family),
    )


def _resample(paths, lengths, knots):
    arc = np.column_stack(
        (
            np.zeros(len(paths)),
            np.cumsum(np.linalg.norm(np.diff(paths, axis=1), axis=2), axis=1),
        )
    )
    result = np.empty((len(paths), knots, 3), dtype="f4")
    for i, curve in enumerate(paths):
        if arc[i, -1] + 1e-7 < lengths[i]:
            raise ValueError("Continuous guide terminated before its prescribed length")
        target = np.linspace(0, lengths[i], knots)
        result[i] = np.stack([np.interp(target, arc[i], col) for col in curve.T], 1)
    return result
