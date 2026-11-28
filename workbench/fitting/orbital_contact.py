"""Depth-only clearance for a registered frontal skin chart, using native contact witnesses."""

import numpy as np


def native_pairs(points, faces, obstacles):
    from mathutils.bvhtree import BVHTree
    from ..layer_review import contact_pairs

    shell = BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True)
    result = {"skin": contact_pairs(points, faces)}
    for name, (p, t) in obstacles.items():
        tree = BVHTree.FromPolygons(p.tolist(), t.tolist(), all_triangles=True)
        result[name] = np.asarray(shell.overlap(tree), int).reshape(-1, 2)
    return result


def solve(reference, start, faces, obstacles, contacts, ordering, fixed, margin):
    from .triangle_contact import _overlap
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, eye, hstack, vstack

    rows = []
    cols = []
    values = []
    bounds = []
    for name, pairs in contacts.items():
        p2, t2 = (reference, faces) if name == "skin" else obstacles[name]
        for ia, ib in pairs:
            a, b = faces[ia], t2[ib]
            p, q = reference[a], p2[b]
            _, aw, bw = _overlap(p[:, [0, 2]], q[:, [0, 2]], 1e-12)
            if not len(aw):
                continue
            gap = aw @ p[:, 1] - bw @ q[:, 1]
            if name == "skin":
                k = (int(ia), int(ib))
                if k not in ordering:
                    baseline = aw @ start[a, 1] - bw @ start[b, 1]
                    ordering[k] = 1 if np.median(baseline) > 0 else -1
                sign = ordering[k]
            else:
                sign = -1
            for i in range(len(aw)):
                row = len(bounds)
                cols.extend(a)
                rows.extend([row] * 3)
                values.extend(-sign * aw[i])
                if name == "skin":
                    cols.extend(b)
                    rows.extend([row] * 3)
                    values.extend(sign * bw[i])
                bounds.append(sign * gap[i] - margin)
    if not rows:
        return reference.copy()
    ids = np.setdiff1d(np.unique(cols), np.flatnonzero(fixed))
    A = coo_matrix((values, (rows, cols)), shape=(len(bounds), len(start))).tocsr()[
        :, ids
    ]
    # Minimize total excursion from the fitted tissue depth.
    n = len(ids)
    I = eye(n)
    D = vstack((I, -I), format="csr")
    B = vstack(
        (hstack((A, coo_matrix(A.shape))), hstack((D, vstack((-I, -I))))), format="csr"
    )
    ans = linprog(
        np.r_[np.zeros(n), np.ones(n)],
        A_ub=B,
        b_ub=np.r_[bounds, np.zeros(n * 2)],
        bounds=[(None, None)] * n + [(0, None)] * n,
        method="highs",
        options={"time_limit": 30, "primal_feasibility_tolerance": 1e-10},
    )
    if not ans.success:
        raise ValueError(ans.message)
    out = reference.copy()
    out[ids, 1] += ans.x[:n]
    return out
