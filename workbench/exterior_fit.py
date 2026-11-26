"""Balance outer-skin distances in both directions while retaining aperture registration."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .skin_transfer import nearest_triangle


def relax(
    points, rest, quads, master, raw_faces, valid_raw, outer, rims, scale, iterations=25
):
    tri = np.vstack((quads[outer][:, [0, 1, 2]], quads[outer][:, [0, 2, 3]]))
    ids = np.unique(tri)
    local = np.full(len(points), -1)
    local[ids] = np.arange(len(ids))
    corners = local[tri]
    edges = np.unique(
        np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
    )
    a, b = local[np.vstack((edges, edges[:, ::-1])).T]
    lengths = np.linalg.norm(rest[ids[a]] - rest[ids[b]], axis=1)
    smooth = np.median(lengths) / lengths.clip(1e-8)
    graph = coo_matrix((smooth, (a, b)), shape=(len(ids), len(ids))).tocsr()
    lap = diags(np.asarray(graph.sum(1)).ravel()) - graph
    raw_tree = cKDTree(master[raw_faces].mean(1))
    raw = master[valid_raw]

    fixed = np.isin(ids, rims)
    for step in range(iterations):
        v = points[ids]
        nearest, bc = nearest_triangle(v, master, raw_faces, raw_tree)
        direct = np.einsum("ij,ijk->ik", bc, master[raw_faces[nearest]]) - v
        # Stratify the originals across iterations and retain barycentric
        # support instead of assigning several raw folds to one vertex.
        sample = raw[step % 5 :: 5]
        hi, bc = nearest_triangle(sample, v, corners, cKDTree(v[corners].mean(1)))
        owner = corners[hi]
        delta = sample - np.einsum("ij,ijk->ik", bc, v[owner])
        dist = np.linalg.norm(delta, axis=1)
        good = dist < 0.011 * scale
        owner, bc, delta, dist = owner[good], bc[good], delta[good], dist[good]
        P = coo_matrix(
            (bc.ravel(), (np.repeat(np.arange(len(bc)), 3), owner.ravel())),
            shape=(len(bc), len(v)),
        ).tocsr()
        weight = np.clip(dist / (scale * 0.00045), 0.5, 6)
        W = P.T @ diags(weight)
        stiffness = W @ P + diags(np.full(len(v), 2.5)) + lap * 1.5
        rhs = W @ delta + 2.5 * direct
        move = spsolve(stiffness.tocsc(), rhs)
        move[fixed] = 0.0
        move *= np.minimum(
            1, scale * 0.0008 / np.maximum(np.linalg.norm(move, axis=1), 1e-12)
        )[:, None]
        points[ids] = v + 0.80 * move
    return points


def fit_directory(folder):
    from pathlib import Path
    import json
    from .skin_transfer import scanned_surface, lookup
    from .skin_gate import interior_quads, master_support

    folder = Path(folder)
    seed = np.load(folder / "seed.npz")
    q, rest, lm = seed["quads"], seed["rest"], seed["landmarks"]
    master = json.loads((folder / "master.json").read_text())
    raw, _, faces, uv, images = scanned_surface(master["guide"])
    collar, eyes, below = master_support(
        raw, faces, lookup(images[0], uv), lm, master["apertures"]
    )
    valid = ~collar
    for eye in eyes.values():
        valid &= ~eye
    raw_faces = faces[valid[faces].all(1)]
    current = np.load(folder / "contact-start.npy")
    lining = interior_quads(rest, q, int(seed["subdivision_level"]))
    outside = ~lining & ~below(current[q].mean(1))
    scale = np.linalg.norm(lm[45] - lm[36]) / np.linalg.norm(
        seed["landmark_rest"][45] - seed["landmark_rest"][36]
    )
    np.save(
        folder / "exterior-target.npy",
        relax(
            current,
            rest,
            q,
            raw,
            raw_faces,
            valid,
            outside,
            np.unique(q[lining]),
            scale,
        ),
    )


if __name__ == "__main__":
    import sys

    fit_directory(sys.argv[1])
