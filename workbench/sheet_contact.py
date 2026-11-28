"""Contact repair with native triangle witnesses and minimum separating-axis displacements."""

import numpy as np


def separate(first, second, tolerance):
    """Return the smallest rigid separation of two intersecting triangles."""
    p, q = np.asarray(first, float), np.asarray(second, float)
    e = np.roll(p, -1, axis=0) - p
    f = np.roll(q, -1, axis=0) - q
    na, nb = np.cross(e[0], e[1]), np.cross(f[0], f[1])
    axes = np.vstack(
        (
            na,
            nb,
            np.cross(e[:, None, :], f).reshape(-1, 3),
            np.cross(na, e),
            np.cross(nb, f),
        )
    )
    axes = axes[np.linalg.norm(axes, axis=1) > np.finfo(float).eps ** 2]
    if not len(axes):
        raise ValueError("Degenerate contact pair")
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    pa = (p - p[0]) @ axes.T
    pb = (q - p[0]) @ axes.T
    if np.any(
        (pa.min(0) > pb.max(0) + tolerance) | (pb.min(0) > pa.max(0) + tolerance)
    ):
        return np.zeros(3)
    dis = np.r_[pb.max(0) - pa.min(0) + tolerance, pb.min(0) - pa.max(0) - tolerance]
    k = np.argmin(abs(dis))
    return axes[k % len(axes)] * dis[k]


def resolve(points, quads, *, rounds=100):
    from .layer_review import tessellate, contact_pairs

    p = points.astype(float).copy()
    tolerance = np.finfo("f4").eps * max(1, np.max(abs(p)))
    history = []
    best = p.copy()
    count = None
    for _ in range(rounds + 1):
        tri, _ = tessellate(p, quads)
        pairs = contact_pairs(p, tri)
        history.append(len(pairs))
        if count is None or len(pairs) < count:
            count, best = len(pairs), p.copy()
        if not len(pairs):
            break
        for i, j in pairs:
            a, b = tri[i], tri[j]
            delta = separate(p[a], p[b], tolerance)
            p[a] += delta / 2
            p[b] -= delta / 2
    return best, dict(
        contact_pairs=history,
        best_pairs=count,
        maximum_travel=float(np.max(np.linalg.norm(best - points, axis=1))),
    )


def resolve_triangles(points, triangles, *, clearance, rounds=40):
    """Separate nonadjacent evaluated triangles with a margin for native float rounding."""
    from .layer_review import contact_pairs

    if clearance <= 0 or not np.isfinite(clearance):
        raise ValueError("Expected positive finite clearance")
    repaired = np.asarray(points, dtype=float).copy()
    history = []
    for _ in range(rounds):
        pairs = contact_pairs(repaired, triangles)
        history.append(len(pairs))
        if not len(pairs):
            return repaired, history
        for left, right in pairs:
            a, b = triangles[left], triangles[right]
            delta = separate(repaired[a], repaired[b], clearance)
            repaired[a] += delta / 2
            repaired[b] -= delta / 2
    raise ValueError(f"Residual triangle contacts after repair: {history[-1]}")
