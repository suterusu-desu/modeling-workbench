"""Register pinnae intrinsically, including the hidden returns of the helix."""

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .skin_transfer import EmbreeScene, TriangleMesh, cast


def area(chart, faces):
    a, b, c = chart[faces].transpose(1, 0, 2)
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )


def chart(vertices, faces, stations, side, boundary_loops):
    center = (stations.max(0) + stations.min(0)) / 2
    half = np.ptp(stations, axis=0) / 2
    profile = (vertices[:, 1:] - center) / half
    radius = np.linalg.norm(profile, axis=1)
    keep = (radius < 1.42) & (side * vertices[:, 0] > 0.015)
    subset = faces[keep[faces].all(1)]
    xyz, ids = np.unique(vertices[subset].reshape(-1, 3), axis=0, return_inverse=True)
    xyz = xyz.astype(float)
    tri = ids.reshape(-1, 3)
    edges = np.vstack((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
    edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if count.max() != 2 or len(xyz) - len(edges) + len(tri) != 1:
        raise ValueError(
            "Ear registration requires a manifold ear and adjacent scalp disk"
        )
    rings = list(boundary_loops(edges[count == 1]))
    if len(rings) != 1:
        raise ValueError("Ear section has multiple boundary rings")
    ring = rings[0]
    yz = (xyz[ring, 1:] - center) / half
    angle = np.arctan2(yz[:, 1], yz[:, 0])
    ring = np.roll(ring, -np.argmin(abs(angle)))
    yz = (xyz[ring, 1:] - center) / half
    if np.sum(yz[:, 0] * np.roll(yz[:, 1], -1) - yz[:, 1] * np.roll(yz[:, 0], -1)) < 0:
        ring = np.r_[ring[0], ring[:0:-1]]
        yz = (xyz[ring, 1:] - center) / half
    length = np.linalg.norm(np.roll(yz, -1, axis=0) - yz, axis=1)
    theta = (
        np.arctan2(yz[0, 1], yz[0, 0])
        + 2 * np.pi * np.r_[0, np.cumsum(length[:-1])] / length.sum()
    )
    uv = np.zeros((len(xyz), 2))
    uv[ring] = np.column_stack((np.cos(theta), np.sin(theta)))

    # Positive mean-value coordinates preserve a convex boundary even where
    # triangles on the curved pinna have obtuse angles.
    row, col, val = [], [], []
    for i in range(3):
        a, b, c = tri[:, i], tri[:, (i + 1) % 3], tri[:, (i + 2) % 3]
        ab, ac = xyz[b] - xyz[a], xyz[c] - xyz[a]
        l, m = np.linalg.norm(ab, axis=1), np.linalg.norm(ac, axis=1)
        cross = np.linalg.norm(np.cross(ab, ac), axis=1)
        tangent = cross / np.maximum(l * m + np.einsum("ij,ij->i", ab, ac), 1e-20)
        row.extend((a, a))
        col.extend((b, c))
        val.extend((tangent / l, tangent / m))
    adj = coo_matrix(
        (np.concatenate(val), (np.concatenate(row), np.concatenate(col))),
        shape=(len(xyz), len(xyz)),
    ).tocsr()
    lap = diags(np.asarray(adj.sum(1)).ravel()) - adj
    free = np.setdiff1d(np.arange(len(xyz)), ring)
    uv[free] = spsolve(lap[free][:, free], -lap[free][:, ring] @ uv[ring])
    signed = area(uv, tri)
    if np.min(signed * np.sign(np.median(signed))) <= 0:
        raise ValueError("Intrinsic ear parameterization folded")
    return xyz, tri, uv, ring


def sample_stations(xyz, tri, uv, stations, side):
    scene = EmbreeScene()
    _registered_mesh = TriangleMesh(scene, xyz.astype("f4"), tri.astype("i4"))
    origins = np.column_stack((np.full(len(stations), side), stations))
    faces, weights, _ = cast(
        scene, origins, np.broadcast_to([-side, 0.0, 0.0], origins.shape)
    )
    if (faces < 0).any():
        raise ValueError("Profile feature misses the ear disk")
    return np.einsum("ij,ijk->ik", weights, uv[tri[faces]])


def transfer(rest, quads, master, master_faces, side, pairs, boundary_loops):
    from .fitting.ordered_fitting import _safe_fraction

    pairs = np.asarray(pairs)
    skin, tri, uv, ring = chart(rest, quads, pairs[:, 0], side, boundary_loops)
    raw, raw_faces, raw_uv, _ = chart(
        master, master_faces, pairs[:, 1], side, boundary_loops
    )
    src = sample_stations(skin, tri, uv, pairs[:, 0], side)
    dst = sample_stations(raw, raw_faces, raw_uv, pairs[:, 1], side)
    fixed = uv[ring]
    points = np.vstack((src, fixed))
    motion = np.vstack((dst - src, np.zeros_like(fixed)))
    move = RBFInterpolator(points, motion, kernel="thin_plate_spline", smoothing=1e-6)(
        uv
    )
    move[ring] = 0
    before = area(uv, tri)
    delta = area(uv + move, tri) / before - 1
    half = area(uv + 0.5 * move, tri) / before - 1
    quadratic = 2 * (delta - 2 * half)
    scale = _safe_fraction(quadratic, delta - quadratic, np.full(len(tri), 0.98))
    uv += scale * move
    scene = EmbreeScene()
    _registered_mesh = TriangleMesh(
        scene,
        np.column_stack((raw_uv, np.zeros(len(raw_uv)))).astype("f4"),
        raw_faces.astype("i4"),
    )
    # Both harmonic disks share the unit circle. Their discrete polygons
    # differ only in the thin annulus; sample just inside both polygons.
    origins = np.column_stack((uv * 0.999, np.ones(len(uv))))
    fi, weights, _ = cast(
        scene, origins, np.broadcast_to([0.0, 0.0, -1.0], origins.shape)
    )
    if (fi < 0).any():
        raise ValueError("Ear chart misses its master material disk")
    target = np.einsum("ij,ijk->ik", weights, raw[raw_faces[fi]])
    ids = cKDTree(rest).query(skin)[1]
    return ids, target, ring, scale
