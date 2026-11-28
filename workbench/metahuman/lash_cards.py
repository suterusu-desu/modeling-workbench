"""Seat overlapping central lash strips on separate depth planes at the closed endpoint."""

import numpy as np


def separate(points, surface, triangles, head, head_tri, globe):
    from mathutils.bvhtree import BVHTree

    center = globe.mean(0)
    radius = np.ptp(globe[:, 1]) / 2
    owner = np.arange(len(points))

    def find(i):
        while owner[i] != i:
            owner[i] = owner[owner[i]]
            i = owner[i]
        return i

    for face in surface.faces:
        for v in face[1:]:
            owner[find(v)] = find(face[0])
    labels = np.array([find(row[0]) for row in triangles])
    skin = BVHTree.FromPolygons(head.tolist(), head_tri.tolist(), all_triangles=True)
    near = abs(points[triangles].mean(1)[:, 1] - center[1]) < radius * 0.82
    central = np.flatnonzero(near)
    roots = np.array(
        [skin.find_nearest(p)[3] < 0.00165 for p in points[triangles[central]].mean(1)]
    )
    selected = central[roots]
    base = {}
    for label in np.unique(labels[selected]):
        t = triangles[selected[labels[selected] == label]]
        vs, ix = np.unique(t, return_inverse=True)
        base[label] = (points[vs], ix.reshape(-1, 3))

    def tree(label, off):
        p, t = base[label]
        return BVHTree.FromPolygons((p + off).tolist(), t.tolist(), all_triangles=True)

    trees = {k: tree(k, 0) for k in base}
    shifts = {k: np.zeros(3) for k in base}
    steps = [
        np.array((x, y, z)) * 0.00013
        for x, y, z in [
            (0, 0, 0),
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
            (2, 0, 0),
            (-2, 0, 0),
            (1, 1, 0),
            (1, -1, 0),
            (-1, 1, 0),
            (-1, -1, 0),
            (0, 2, 0),
            (0, -2, 0),
            (3, 0, 0),
            (-3, 0, 0),
            (0, 0, 2),
            (0, 0, -2),
        ]
    ]

    def cost(k, t):
        return sum(len(t.overlap(other)) for j, other in trees.items() if j != k)

    for _ in range(4):
        changed = False
        for k in sorted(base, key=lambda k: -cost(k, trees[k])):
            best = cost(k, trees[k])
            if best == 0:
                continue
            for offset in steps:
                candidate = tree(k, offset)
                score = cost(k, candidate)
                if score < best:
                    trees[k], shifts[k], best = candidate, offset, score
                    changed = True
                    if not best:
                        break
        if not changed:
            break
    output = points.copy()
    groups = np.array([find(i) for i in range(len(points))])
    for k, offset in shifts.items():
        output[groups == k] += offset
    return output
