"""A conforming local subdivision of the evaluated ICT jaw; the rigged control cage is retained."""

import numpy as np


def subdivide(points, triangles, selected):
    """Split all edges of selected triangles, including conforming transitions to untouched triangles."""
    t = np.asarray(triangles)
    edge = np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edges, inv = np.unique(edge, axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    chosen = np.unique(inv[selected])
    midpoint = np.full(len(edges), -1)
    midpoint[chosen] = len(points) + np.arange(len(chosen))
    mid = midpoint[inv]
    faces = []
    owners = []
    for idx, (verts, splits) in enumerate(zip(t, mid, strict=True)):
        count = np.count_nonzero(splits >= 0)
        if count == 0:
            children = [verts]
        elif count == 3:
            a, b, c = verts
            ab, bc, ca = splits
            children = [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        elif count == 1:
            k = np.flatnonzero(splits >= 0)[0]
            a, b, c = np.roll(verts, -k)
            m = splits[k]
            children = [[a, m, c], [m, b, c]]
        else:
            k = np.flatnonzero(splits < 0)[0]
            a, b, c = np.roll(verts, -k)
            _, bc, ca = np.roll(splits, -k)
            children = [[c, ca, bc], [ca, a, b], [ca, b, bc]]
        faces.extend(children)
        owners.extend([idx] * len(children))
    return (
        np.vstack((points, points[edges[chosen]].mean(1))),
        np.asarray(faces, "i4"),
        np.asarray(owners, "i4"),
        edges[chosen],
    )
