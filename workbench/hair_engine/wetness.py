"""Conserve each lock's material inventory while grouping wet fibres on its shoulder."""

import numpy as np


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def _spread(values):
    spread = np.quantile(values, 0.9) - np.quantile(values, 0.1)
    return (values - np.median(values)) / max(float(spread), 1e-9)


def shoulder_order(positions, families, head_center, stable_ids=None):
    """Return per-fibre shoulder ranks in the head frame; no projection or shader values."""
    positions = np.asarray(positions, dtype=np.float32)
    families = np.asarray(families)
    if (
        positions.ndim != 3
        or positions.shape[2] != 3
        or len(families) != len(positions)
    ):
        raise ValueError("Expected one family index per three-dimensional strand")
    if not np.isfinite(positions).all():
        raise ValueError("Non-finite strand positions")
    if len(positions) == 0:
        return np.empty(0, dtype=np.float32)
    ids = np.arange(len(families)) if stable_ids is None else np.asarray(stable_ids)
    if len(ids) != len(families) or np.unique(ids).size != len(ids):
        raise ValueError("Stable strand IDs must be unique in their layer")
    # Use section samples proportional to the authored knot count. Existing
    # source curves are sampled in growth order, with normalized knot phase.
    n = positions.shape[1]
    start = min(max(round(0.30 * (n - 1)), 0), n - 2)
    stop = min(max(round(0.73 * (n - 1)) + 1, start + 2), n)
    if n < 2:
        raise ValueError("A strand needs at least two knots")
    rank = np.empty(len(families), dtype=np.float32)
    center = np.asarray(head_center, dtype=np.float32)
    for family in np.unique(families):
        members = np.flatnonzero(families == family)
        points = positions[members, start:stop]
        mid = np.median(points, axis=0)
        along = _unit(np.gradient(mid, axis=0))
        toward = _unit(mid - center)
        outward = _unit(toward - (along * toward).sum(axis=1, keepdims=True) * along)
        across = _unit(np.cross(along, outward))
        delta = points - mid
        elevation = np.median((delta * outward).sum(axis=-1), axis=1)
        side = np.median((delta * across).sum(axis=-1), axis=1)
        sign = 1 if int(family) * 37 % 13 < 6 else -1
        rank[members] = _spread(elevation) + 0.1 * sign * _spread(side)
    return rank


def assign(classes, families, rank, protected=None, stable_ids=None):
    """Order the same class multiset among each unprotected family's existing rows."""
    classes = np.asarray(classes)
    families, rank = np.asarray(families), np.asarray(rank)
    ids = np.arange(len(classes)) if stable_ids is None else np.asarray(stable_ids)
    protected = (
        np.zeros(len(classes), bool)
        if protected is None
        else np.asarray(protected, bool)
    )
    if not all(x.shape == classes.shape for x in (families, rank, protected, ids)):
        raise ValueError("Class, family, rank, ID and protection arrays must align")
    members = np.flatnonzero(~protected)
    out = classes.copy()
    # Equal ranks resolve by stable ID rather than input or worker order.
    target = members[np.lexsort((ids[members], rank[members], families[members]))]
    source = members[np.lexsort((ids[members], classes[members], families[members]))]
    out[target] = classes[source]
    return out


def projected_protection(positions, radii, camera, box, margin):
    """Conservatively protect shafts with any segment box crossing a guarded portrait crop."""
    m = np.asarray(camera["projection"], dtype=np.float32)
    min_corner = np.asarray(box[:2], dtype=np.float32) - margin
    max_corner = np.asarray(box[2:], dtype=np.float32) + margin
    out = np.empty(len(positions), bool)
    scale = float(camera["pixel_scale_per_m"])
    for start in range(0, len(positions), 2048):
        points = positions[start : start + 2048]
        xy = points @ m[:, :3].T + m[:, 3]
        pixel_r = (
            np.maximum(
                radii[start : start + len(points), :-1],
                radii[start : start + len(points), 1:],
            )
            * scale
        )
        lo = np.minimum(xy[:, :-1], xy[:, 1:]) - pixel_r[..., None]
        hi = np.maximum(xy[:, :-1], xy[:, 1:]) + pixel_r[..., None]
        out[start : start + len(points)] = np.any(
            np.all((hi >= min_corner) & (lo <= max_corner), axis=2), axis=1
        )
    return out


def rail_assignment(classes, families, shoulder, on_rail, ids):
    """Allocate available wet classes first to a lock's observed physical rail owners."""
    mask = np.asarray(on_rail, dtype=bool)
    shoulder = np.asarray(shoulder, dtype=np.float64)
    if mask.shape != shoulder.shape or not np.isfinite(shoulder).all():
        raise ValueError("Rail ownership and finite 3D shoulder order must align")
    separated = shoulder + mask * (1.0 + float(np.ptp(shoulder)))
    return assign(classes, families, separated, stable_ids=ids)
