"""Surface-gradient transfer between corresponding triangulations, with screened Poisson integration."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized


def frames(points, triangles):
    p = points[triangles]
    u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    normal = np.cross(u, v)
    area = np.linalg.norm(normal, axis=1)
    n = normal / np.maximum(area[:, None], 1e-14)
    x = u / np.maximum(np.linalg.norm(u, axis=1)[:, None], 1e-14)
    return (
        np.stack((u, v, n * np.sqrt(area)[:, None]), axis=2),
        np.stack((x, np.cross(n, x), n), axis=2),
        area,
    )


def transfer(reference, fitted, triangles, expressions):
    """Integrate posed triangle gradients; one factorization for all expressions.

    Small positional anchors carry rigid translation on disconnected components.
    Area and edge-length weights keep tiny or collapsed source triangles from
    imposing an unbounded gradient on a tightly fitted target crease.
    """
    source, target = map(lambda p: np.asarray(p, dtype=float), (reference, fitted))
    triangles = np.asarray(triangles, dtype=int)
    a, axes, area = frames(source, triangles)
    b, new_axes, target_area = frames(target, triangles)
    good = (area > 1e-12) & (target_area > 1e-12)
    if not good.any():
        raise ValueError("No nondegenerate corresponding triangle")
    a, b, axes, new_axes, area, tri = (
        x[good] for x in (a, b, axes, new_axes, area, triangles)
    )
    rotation = new_axes @ axes.transpose(0, 2, 1)
    edges = np.stack((tri[:, [0, 1]], tri[:, [0, 2]]), axis=1).reshape(-1, 2)
    row = np.repeat(np.arange(len(edges)), 2)
    D = coo_matrix(
        (np.tile([-1.0, 1.0], len(edges)), (row, edges.ravel())),
        shape=(len(edges), len(source)),
    ).tocsr()
    e = (target[edges[:, 1]] - target[edges[:, 0]]).reshape(-1, 2, 3).transpose(0, 2, 1)
    w = np.clip(
        np.repeat(area, 2)
        / np.maximum(
            np.linalg.norm(source[edges[:, 1]] - source[edges[:, 0]], axis=1) ** 2,
            1e-14,
        ),
        0.02,
        20.0,
    )
    adj = D.T @ diags(w)
    lap = adj @ D
    anchor = 0.07 * np.maximum(lap.diagonal(), 1)
    solve = factorized((lap + diags(anchor)).tocsc())
    inverse = np.linalg.inv(a)
    scale = np.median(np.sqrt(target_area[good] / area))
    # Material rotations transform strain; translational muscle travel uses
    # one anatomical frame. Rotating a constant smile displacement independently
    # at each cracked scan normal turns the commissures into a fan.
    centroid = source.mean(0)
    u, _, vt = np.linalg.svd((source - centroid).T @ (target - target.mean(0)))
    u[:, -1] *= np.linalg.det(u @ vt)
    alignment = u @ vt
    for delta in expressions:
        posed, _, _ = frames(source + delta, tri)
        change = rotation @ (posed @ inverse - np.eye(3)) @ rotation.transpose(0, 2, 1)
        gradients = (change @ e).transpose(0, 2, 1).reshape(-1, 3)
        prior = delta @ alignment * scale
        yield solve(adj @ gradients + anchor[:, None] * prior)


def refresh_cage(cage, native_triangles, output):
    """Migrate a saved native trial whose old keys were already transformed."""
    from pathlib import Path
    from ..face_rig import ICT, SHAPES
    from ..head_subdivision import QuadSubdivision
    from scipy.spatial import cKDTree

    cage = Path(cage)
    with np.load(ICT / "light.npz") as archive:
        corners = archive["corners"][: 11144 * 4]
        neutral, reps, inverse = np.unique(
            archive["basis"][corners], axis=0, return_index=True, return_inverse=True
        )
        stencil = QuadSubdivision(inverse.reshape(-1, 4), len(neutral))
        canonical = stencil.apply(neutral)
        with np.load(cage / "seed.npz") as seed:
            rest = seed["rest"]
        error, index = cKDTree(canonical).query(rest)
        if max(error) > 1e-7 or len(np.unique(index)) != len(rest):
            raise ValueError("Native neutral differs from the subdivided ICT reference")

        def expressions():
            for name in SHAPES:
                raw = np.zeros_like(archive["basis"])
                raw[archive[name + "_idx"]] = archive[name]
                yield stencil.apply(raw[corners[reps]])[index]

        values = transfer(
            rest, np.load(cage / "fitted.npy"), np.load(native_triangles), expressions()
        )
        np.save(output, np.asarray(list(values), "f4"))


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "--cage":
        refresh_cage(*sys.argv[2:])
        sys.exit(0)
    with np.load(sys.argv[1]) as a:
        result = list(
            transfer(a["reference"], a["fitted"], a["triangles"], a["expressions"])
        )
    np.save(sys.argv[2], np.asarray(result, dtype="f4"))
