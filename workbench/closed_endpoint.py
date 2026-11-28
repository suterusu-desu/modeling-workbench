"""Measure closed orbital guides from registered cage material and the extracted ICT study."""

import numpy as np
from .skin_transfer import cast, lookup, EmbreeScene, TriangleMesh
from .cage_fit import aperture_rings, boundary_loops


def trace_seam(chart, curves):
    """Find a continuous upper lash root in the measured closed-cage albedo."""
    xx, zz, colors = chart
    light = colors @ [0.2126, 0.7152, 0.0722]
    up, lo = map(np.asarray, curves)
    top = np.interp(xx, up[:, 0], up[:, 1])
    bottom = np.interp(xx, lo[:, 0], lo[:, 1])
    height = np.max(top - bottom)
    # Look below the open upper margin and above the infraorbital fold.
    valid = (zz[:, None] >= bottom - height) & (zz[:, None] <= top)
    # A lash root is much darker than the immediately superior skin.
    scale = max(1, int(round(height / np.median(np.diff(zz)) / 12)))
    contrast = np.roll(light, -scale, axis=0) - light
    score = light - contrast
    score[~valid] = 1e8
    n, m = score.shape
    cost = score[:, 0].copy()
    route = np.zeros((n, m), int)
    step = max(1, int(np.ceil(np.diff(xx).mean() / np.diff(zz).mean())))
    shifts = np.arange(-step, step + 1)
    for i in range(1, m):
        previous = np.column_stack([np.roll(cost, k) for k in shifts])
        for j, k in enumerate(shifts):
            if k > 0:
                previous[:k, j] = 1e8
            if k < 0:
                previous[k:, j] = 1e8
        move = previous.argmin(1)
        route[:, i] = shifts[move]
        cost = score[:, i] + previous[np.arange(n), move]
    idx = np.zeros(m, int)
    idx[-1] = np.argmin(cost)
    for i in range(m - 1, 0, -1):
        idx[i - 1] = idx[i] - route[idx[i], i]
    return zz[idx]


def measure(
    neutral,
    rest,
    quads,
    canonical_lm,
    apertures,
    closed_scan,
    closed_uv,
    albedo,
    study_positions,
    study_groups,
    study_deltas,
):
    """Recover ordered native lid rows, a registered lash line and fixed anatomical support."""
    from scipy.spatial import cKDTree
    from .skin_gate import regions

    points, faces = closed_scan
    scene = EmbreeScene()
    geometry = TriangleMesh(scene, points.astype("f4"), faces)
    edges, counts = np.unique(
        np.sort(np.c_[quads.ravel(), np.roll(quads, -1, axis=1).ravel()], axis=1),
        axis=0,
        return_counts=True,
    )
    ref = cKDTree(study_positions).query(neutral)[1]
    area = regions(rest, canonical_lm)
    bridge = area["nose bridge/alae"] & (
        abs(rest[:, 0]) < abs(canonical_lm[39, 0] - canonical_lm[42, 0]) / 4
    )
    fixed = bridge | area["ears"] | area["forehead"] | (rest[:, 1] > 0)
    margins, seams = {}, {}
    for loop in boundary_loops(edges[counts == 1]):
        if rest[loop, 2].mean() <= 0:
            continue
        rim = aperture_rings(loop, quads, 4)[-1]
        ordered = np.roll(rim, -np.argmin(rest[rim, 0]))
        split = np.argmax(rest[ordered, 0])
        arcs = (ordered[: split + 1], np.r_[ordered[0], ordered[: split - 1 : -1]])
        side = "L" if rest[rim, 0].mean() > 0 else "R"
        # The studied blink identifies which material row sweeps the larger distance.
        travel = np.linalg.norm(study_deltas[side][ref], axis=1)
        upper, lower = sorted(arcs, key=lambda arc: travel[arc].mean(), reverse=True)
        if rest[upper, 2].mean() <= rest[lower, 2].mean() or not np.any(
            study_groups[side] > 0
        ):
            raise ValueError("Reference motion and anatomical lid sides disagree")
        margins[side] = dict(
            upper=upper.tolist(),
            lower=lower.tolist(),
            upper_study_travel=float(travel[upper].mean()),
            lower_study_travel=float(travel[lower].mean()),
        )
        up, lo = map(np.asarray, apertures[side])
        x = np.linspace(up[0, 0], up[-1, 0], 256)
        height = np.ptp(np.r_[up[:, 1], lo[:, 1]])
        z = np.linspace(lo[:, 1].min() - height, up[:, 1].max(), 180)
        xx, zz = np.meshgrid(x, z)
        origin = np.c_[
            xx.ravel(),
            np.full(xx.size, points[:, 1].min() - np.ptp(points[:, 1])),
            zz.ravel(),
        ]
        hit, bary, _ = cast(scene, origin, np.broadcast_to([0, 1, 0], origin.shape))
        if (hit < 0).any():
            raise ValueError("Closed orbital chart misses the measured source")
        rgb = lookup(
            albedo, np.einsum("ij,ijk->ik", bary, closed_uv[faces[hit]])
        ).reshape(*xx.shape, 3)
        seams[side] = np.c_[x, trace_seam((x, z, rgb), apertures[side])]
    if set(margins) != {"L", "R"}:
        raise ValueError("Bilateral orbital study required")
    return seams, margins, fixed
