"""Measured transverse sections with a collision-qualified follicle taper."""

import numpy as np

from ..strand_binding import triangle_feet, unit
from .projection import Mesh


def directions(points, center):
    tangent = unit(np.gradient(points, axis=0))
    radial = points - center
    lateral = np.cross(tangent, radial)
    degenerate = np.linalg.norm(lateral, axis=1) < 1e-8
    if degenerate.any():
        sub = tangent[degenerate]
        lateral[degenerate] = np.cross(sub, np.eye(3)[np.abs(sub).argmin(1)])
    lateral = unit(lateral)
    return lateral, unit(np.cross(tangent, lateral))


def loft(locks, center, sides=12):
    xyz = []
    triangles = []
    labels = []
    for lock in locks:
        p = np.asarray(lock["points_m"])
        lateral, depth = directions(p, center)
        twist = np.asarray(lock["twist_rad"])[:, None]
        a = np.cos(twist) * lateral + np.sin(twist) * depth
        b = -np.sin(twist) * lateral + np.cos(twist) * depth
        theta = np.arange(sides) * 2 * np.pi / sides
        w = np.asarray(lock["width_mm"])[:, None] / 2000
        h = np.asarray(lock["thickness_mm"])[:, None] / 2000
        ring = (
            p[:, None, :]
            + (w * np.cos(theta))[..., None] * a[:, None, :]
            + (h * np.sin(theta))[..., None] * b[:, None, :]
        )
        scale = np.asarray(lock.get("profile_clearance_scale", np.ones(len(p))))
        ring = p[:, None, :] + (ring - p[:, None, :]) * scale[:, None, None]
        first = sum(len(batch) for batch in xyz)
        xyz.append(ring.reshape(-1, 3))
        idx = np.arange(len(p) * sides).reshape(len(p), sides) + first
        right = np.roll(idx, -1, axis=1)
        faces = np.concatenate(
            [
                np.stack((idx[:-1], idx[1:], right[1:]), -1).reshape(-1, 3),
                np.stack((idx[:-1], right[1:], right[:-1]), -1).reshape(-1, 3),
                np.column_stack(
                    (idx[0, 0].repeat(sides - 2), idx[0, 2:], idx[0, 1:-1])
                ),
                np.column_stack(
                    (idx[-1, 0].repeat(sides - 2), idx[-1, 1:-1], idx[-1, 2:])
                ),
            ]
        )
        triangles.extend(faces)
        labels.extend([lock["lock_id"]] * len(faces))
    return Mesh(np.concatenate(xyz), np.asarray(triangles)), np.array(labels)


def edges(tri):
    return np.unique(
        np.sort(
            np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
        ),
        axis=0,
    )


def intersections(surface, xyz, index):
    from ..skin_transfer import cast

    ends = xyz[index]
    delta = ends[:, 1] - ends[:, 0]
    length = np.linalg.norm(delta, axis=-1)
    direction = unit(delta)
    ids, _, dist = cast(surface.scene, ends[:, 0] + direction * 1e-6, direction)
    return np.where((ids >= 0) & (dist < length - 2e-6), ids, -1)


def signed_stations(probe, p, v, t):
    ids = probe.query(v, t, p)
    surf = v[t[ids]]
    feet, _ = triangle_feet(p.reshape(-1, 3), surf.reshape(-1, 3, 3))
    n = unit(np.cross(surf[:, :, 1] - surf[:, :, 0], surf[:, :, 2] - surf[:, :, 0]))
    return np.sum((p - feet.reshape(p.shape)) * n, axis=-1)


def constrain(locks, center, head, probe, sides=12):
    """Retain measured profiles; fit separate per-ring envelopes against actual LOD0 triangles."""

    counts = np.array([len(lock["points_m"]) for lock in locks])
    offsets = np.r_[0, np.cumsum(counts)]
    scales = np.ones(offsets[-1])
    scalp_edges = edges(head.tri)
    for iteration in range(22):
        for i, lock in enumerate(locks):
            lock["profile_clearance_scale"] = scales[
                offsets[i] : offsets[i + 1]
            ].tolist()
        tube, _ = loft(locks, center, sides=sides)
        te = edges(tube.tri)
        inward = (
            signed_stations(
                probe, tube.xyz[:, None].astype(float), head.xyz.astype(float), head.tri
            ).ravel()
            < -0.00005
        )
        hits = intersections(head, tube.xyz, te) >= 0
        reverse = intersections(tube, head.xyz, scalp_edges)
        entered = reverse[reverse >= 0]
        crossing = int(hits.sum() + len(entered))
        rings = np.unique(
            np.concatenate(
                (np.flatnonzero(inward), te[hits].ravel(), tube.tri[entered].ravel())
            )
            // sides
        )
        if iteration == 0:
            initial = crossing
        if not len(rings) or iteration == 21:
            break
        scales[rings] *= 0.7
        if iteration >= 15:
            scales[rings] = 0
        scales[offsets[:-1]] = 0
    return {
        "crossings_raw": initial,
        "crossings_after": crossing,
        "interior_vertices": int(inward.sum()),
        "adjusted_rings": int((scales < 1).sum()),
        "full_width_rings": int((scales == 1).sum()),
        "total_rings": len(scales),
        "iterations": iteration,
        "median_width_retained": float(np.median(scales)),
        "method": "signed vertices and finite edges tested in both directions; full measured widths retained separately from the fitted section scale",
    }
