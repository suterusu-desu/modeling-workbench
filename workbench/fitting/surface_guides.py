"""Actor-space expression correspondence, example fitting, and material strain."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized


def incidence(neutral, triangles):
    tri = np.asarray(triangles, dtype=int)
    if tri.ndim != 2 or tri.shape[1] != 3 or tri.min() < 0 or tri.max() >= len(neutral):
        raise ValueError("Expected triangles on the accepted neutral")
    edges = np.unique(
        np.sort(
            np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
        ),
        axis=0,
    )
    lengths = np.linalg.norm(neutral[edges[:, 1]] - neutral[edges[:, 0]], axis=1)
    if np.min(lengths) <= 1e-12:
        raise ValueError("Weld or repair zero-length edges before fitting strain")
    row = np.repeat(np.arange(len(edges)), 2)
    D = coo_matrix(
        (np.tile([-1.0, 1.0], len(edges)), (row, edges.ravel())),
        shape=(len(edges), len(neutral)),
    ).tocsr()
    return edges, lengths, D


def displacement(
    neutral,
    triangles,
    ids,
    registered_rest,
    registered_pose,
    stationary,
    mask,
    accuracy,
):
    """Recover all three displacement components from homologous material samples.

    Independent rest and pose samples are in the same, rigidly registered frame.
    Graph edges follow the material surface, including around a closed mouth.
    """
    neutral = np.asarray(neutral, float)
    ids = np.asarray(ids, int)
    measured = np.asarray(registered_pose, float) - np.asarray(registered_rest, float)
    still = np.asarray(stationary, bool)
    mask = np.asarray(mask, float)
    if (
        ids.ndim != 1
        or len(np.unique(ids)) != len(ids)
        or ids.min() < 0
        or ids.max() >= len(neutral)
        or still.shape != ids.shape
        or still.sum() < 6
        or np.all(still)
        or measured.shape != (len(ids), 3)
        or not np.isfinite(measured).all()
        or mask.shape != (len(neutral),)
        or not ((mask >= 0) & (mask <= 1)).all()
        or not np.isfinite(accuracy)
        or accuracy <= 0
    ):
        raise ValueError(
            "Need homologous expressive and stationary measurements and a bounded anatomical mask"
        )
    anchored = measured[still]
    median = np.median(anchored, axis=0)
    distance = np.linalg.norm(anchored - median, axis=1)
    trimmed = anchored[distance <= np.quantile(distance, 0.85)]
    drift = trimmed.mean(axis=0)
    noise = np.quantile(np.linalg.norm(trimmed - drift, axis=1), 0.95)
    observed = measured - drift
    magnitude = np.linalg.norm(observed, axis=1)
    observed *= np.maximum(0, magnitude - max(accuracy, noise))[:, None] / np.maximum(
        magnitude[:, None], 1e-15
    )
    observed[still] = 0
    edges, lengths, D = incidence(neutral, triangles)
    w = (np.median(lengths) / lengths) ** 2
    lap = D.T @ diags(w) @ D
    precision = np.full(len(neutral), 1e-6)
    precision[mask == 0] = 1e3
    precision[ids] += 50
    rhs = np.zeros_like(neutral)
    rhs[ids] = 50 * observed
    delta = factorized((lap + diags(precision)).tocsc())(rhs) * mask[:, None]
    return delta, {
        "stationary_drift": drift.tolist(),
        "stationary_noise_p95": float(noise),
        "correspondences": len(ids),
        "surface_edges": len(edges),
    }


def fit_examples(neutral, triangles, template_deltas, controls, observations, ridge):
    """Ridge update of posed edge gradients, followed by anchored integration.

    Columns of controls are the explicitly selected related ARKit channels.
    Unobserved directions retain their ICT prior. Combo residuals are measured
    after evaluating the learned single-action basis and the actual jaw hinge.
    """
    neutral, basis, coefficients, poses = map(
        lambda v: np.asarray(v, float),
        (neutral, template_deltas, controls, observations),
    )
    if (
        basis.ndim != 3
        or basis.shape[1:] != neutral.shape
        or poses.shape != (len(coefficients), *neutral.shape)
        or coefficients.shape != (len(poses), len(basis))
        or ridge <= 0
        or not np.isfinite(ridge)
        or not all(np.isfinite(x).all() for x in (basis, poses, coefficients))
    ):
        raise ValueError(
            "Example shapes and control weights must correspond to the neutral"
        )
    _, lengths, D = incidence(neutral, triangles)
    residual = poses - neutral - np.einsum("ec,cvd->evd", coefficients, basis)
    operator = np.linalg.solve(
        coefficients.T @ coefficients + ridge * np.eye(len(basis)), coefficients.T
    )
    correction = np.einsum("ce,evd->cvd", operator, residual)
    adj = D.T @ diags((np.median(lengths) / lengths) ** 2)
    lap = adj @ D
    # One weak positional anchor per vertex keeps islands and their translations defined.
    anchor = 0.001 * np.maximum(lap.diagonal(), 1)
    solve = factorized((lap + diags(anchor)).tocsc())
    from scipy.sparse.csgraph import connected_components

    count, islands = connected_components(lap, directed=False)
    mass = np.bincount(islands, weights=anchor, minlength=count)
    integrated = []
    for change in correction:
        centroid = np.column_stack(
            [
                np.bincount(islands, weights=anchor * c, minlength=count) / mass
                for c in change.T
            ]
        )
        integrated.append(
            solve(adj @ (D @ change) + anchor[:, None] * centroid[islands])
        )
    return basis + np.asarray(integrated)


def tension(neutral, deformed, triangles):
    """Rest edge lengths, edge stretch and rest-frame triangle Green strain."""
    neutral, deformed = np.asarray(neutral, float), np.asarray(deformed, float)
    edges, lengths, D = incidence(neutral, triangles)
    if deformed.shape != neutral.shape or not np.isfinite(deformed).all():
        raise ValueError("Deformation must correspond to the neutral mesh")
    tri = np.asarray(triangles, int)

    def chart(x):
        t = x[tri]
        return np.stack((t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=-1)

    A, B = chart(neutral), chart(deformed)
    R = np.linalg.cholesky(A.transpose(0, 2, 1) @ A)
    F = B @ np.linalg.inv(R.transpose(0, 2, 1))
    C = F.transpose(0, 2, 1) @ F
    principal = np.sqrt(np.maximum(0, np.linalg.eigvalsh(C)))
    areas = np.linalg.det(R)
    area_at = np.zeros(len(neutral))
    response = np.zeros((len(neutral), 2))
    amplitude = np.column_stack(
        (np.maximum(0, 1 - principal[:, 0]), np.maximum(0, principal[:, 1] - 1))
    )
    for corner in tri.T:
        np.add.at(area_at, corner, areas)
        np.add.at(response, corner, areas[:, None] * amplitude)
    return dict(
        edges=edges,
        rest_lengths=lengths,
        edge_ratio=np.linalg.norm(D @ deformed, axis=1) / lengths,
        green_strain=(C - np.eye(2)) / 2,
        compression_stretch=response / np.maximum(area_at[:, None], 1e-15),
    )


def bake_tension_atlas(
    folder,
    neutral,
    posed,
    triangles,
    corner_uv,
    aligned_normals,
    aligned_colors,
    *,
    size=4096,
):
    """Bake registered tangent-normal and color changes plus HLSL rest-edge metadata.

    Input normal images are linear XYZ unit vectors in the neutral tangent frame.
    Both albedos are de-lit linear RGB in the same atlas. Positive wrinkle
    amplitude follows material compression, independently of expression names.
    """
    import json
    from pathlib import Path
    from PIL import Image
    from ..skin_transfer import EmbreeScene, TriangleMesh, cast
    from ..facs_guides import wrinkle_delta
    from scipy.ndimage import distance_transform_edt

    folder = Path(folder)
    tri = np.asarray(triangles, int)
    uv = np.asarray(corner_uv, float)
    if uv.shape != (len(tri), 3, 2) or size < 2 or size > 4096:
        raise ValueError("Supply the accepted per-corner UV atlas and output size")
    if any(
        np.shape(img) != (size, size, 3) for img in (*aligned_normals, *aligned_colors)
    ):
        raise ValueError(
            "Registered peak and neutral atlases must have matching native resolution"
        )
    data = tension(neutral, posed, tri)
    points = np.column_stack((uv.reshape(-1, 2), np.zeros(uv.size // 2))).astype("f4")
    scene = EmbreeScene()
    _mesh = TriangleMesh(
        scene, points, np.arange(len(points), dtype="i4").reshape(-1, 3)
    )
    coords = (np.arange(size) + 0.5) / size
    maps = np.zeros((size, size, 9), "u1")
    covered = np.zeros((size, size), bool)
    for row in range(0, size, 32):
        sl = slice(row, min(size, row + 32))
        x, y = np.meshgrid(coords, 1 - coords[sl])
        origin = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
        ids, bary, _ = cast(scene, origin, np.broadcast_to([0, 0, -1], origin.shape))
        valid = ids >= 0
        if not np.any(valid):
            continue
        comp = np.zeros((len(ids), 2), "f4")
        comp[valid] = np.einsum(
            "ij,ijk->ik", bary[valid], data["compression_stretch"][tri[ids[valid]]]
        )
        # Isolate detail at the measured peak. The engine scales it by the
        # live/rest strain ratio when evaluating any later expression.
        comp = comp.reshape(*x.shape, 2)
        weight = np.clip(comp / 0.08, 0, 1)
        N = wrinkle_delta(
            aligned_normals[0][sl], aligned_normals[1][sl], weight[..., 0]
        )
        C = np.clip(aligned_colors[1][sl] - aligned_colors[0][sl], -0.08, 0.08) / 0.08
        maps[sl, :, :3] = np.rint((N + 1) * 127.5).astype("u1")
        for channel, start in enumerate((3, 6)):
            maps[sl, :, start : start + 3] = np.rint(
                (1 + C * weight[..., channel, None]) * 127.5
            ).astype("u1")
        covered[sl] = valid.reshape(x.shape)
    if not covered.any():
        raise ValueError("No registered surface lies inside the accepted atlas")
    pad = distance_transform_edt(~covered, return_distances=False, return_indices=True)
    maps[~covered] = maps[pad[0, ~covered], pad[1, ~covered]]
    folder.mkdir(parents=True, exist_ok=True)
    for start, name in (
        (0, "compression-normal"),
        (3, "compression-color"),
        (6, "stretch-color"),
    ):
        Image.fromarray(maps[:, :, start : start + 3]).save(folder / (name + ".png"))
    np.savez_compressed(folder / "rest-edges.npz", triangles=tri, **data)
    metadata = {
        "schema": "workbench.surface-tension.v1",
        "size": size,
        "surface_vertices": len(neutral),
        "edge_ratio": "length(posed[b]-posed[a])/rest_length",
        "color_delta_linear_range": 0.08,
        "normal_encoding": "linear RGB tangent-space xyz * 0.5 + 0.5",
        "peak_response": "compression_stretch stores the per-vertex peak; scale the sampled detail by live strain divided by its nonzero peak",
        "wrinkle_activation": "shorter principal stretch below 1; area weighted across adjacent triangles",
    }
    (folder / "tension.json").write_text(json.dumps(metadata, indent=2))
    return metadata
