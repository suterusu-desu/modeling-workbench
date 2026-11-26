"""Fair cage chart joins against the conditioned source without crossing nearby skin."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from .skin_transfer import unit, nearest_triangle


def fair_chart_joins(current, rest, quads, source, faces, lining, scale):
    """Regularize material edges before contact continuation.

    Project displacement along the local skin normal and reject opposite-facing
    crease walls. Keep the openings' posterior strips in their traced XZ frame.
    """
    t = source[faces]
    face_n = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
    tree = cKDTree(t.mean(1))
    tri = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    edges = np.unique(
        np.sort(
            np.stack((quads, np.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2), axis=1
        ),
        axis=0,
    )
    i, j = np.vstack((edges, edges[:, ::-1])).T
    weights = 1 / np.linalg.norm(rest[i] - rest[j], axis=1).clip(1e-7)
    adj = coo_matrix((weights, (i, j)), shape=(len(rest), len(rest))).tocsr()
    degree = np.asarray(adj.sum(1))
    x, y, z = rest.T
    face = (y < -0.043) & (abs(x) < 0.070) & (z > -0.100) & (z < 0.073)
    ear = (abs(x) > 0.064) & (y > -0.042) & (z > -0.046) & (z < 0.055)
    active = face | ear
    fixed = np.unique(quads[lining])
    core = current.copy()
    for iteration in range(18):
        neighbors = (adj @ core) / degree
        # Alternate curvature smoothing and a smaller reverse step to retain
        # cartilage volume. Reattach the low-frequency surface every two steps.
        rate = 0.65 if iteration % 2 == 0 else -0.32
        candidate = core + rate * (neighbors - core)
        candidate[~active] = core[~active]
        candidate[fixed] = current[fixed]
        if iteration % 2 == 1:
            t = candidate[tri]
            cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            n = np.zeros_like(candidate)
            for ids in tri.T:
                np.add.at(n, ids, cross)
            n = unit(n)
            ids = np.setdiff1d(np.flatnonzero(active), fixed)
            fi, b = nearest_triangle(candidate[ids], source, faces, tree)
            delta = np.einsum("ij,ijk->ik", b, source[faces[fi]]) - candidate[ids]
            same = (n[ids] * face_n[fi]).sum(1) > 0.35
            step = np.clip((delta * n[ids]).sum(1), -0.0009 * scale, 0.0009 * scale)
            candidate[ids[same]] += 0.54 * step[same, None] * n[ids[same]]
        core = candidate
    return core
