"""Exact tapered-segment clearance with a conservative midpoint broad phase."""

import numpy as np
from scipy.spatial import cKDTree


def segment_distance(a, b, c, d):
    u = b - a
    v = d - c
    w = a - c
    aa = np.sum(u * u, axis=-1)
    bb = np.sum(u * v, axis=-1)
    cc = np.sum(v * v, axis=-1)
    dd = np.sum(u * w, axis=-1)
    ee = np.sum(v * w, axis=-1)

    def shortest(p, q, k):
        v = q - p
        t = np.clip(
            np.sum((k - p) * v, axis=-1) / np.maximum(np.sum(v * v, axis=-1), 1e-24),
            0,
            1,
        )
        return np.linalg.norm(p + t[..., None] * v - k, axis=-1)

    den = aa * cc - bb * bb
    safe = np.maximum(den, 1e-26)
    s = (bb * ee - cc * dd) / safe
    t = (aa * ee - bb * dd) / safe
    interior = np.linalg.norm(w + s[..., None] * u - t[..., None] * v, axis=-1)
    interior = np.where(
        (den > 1e-26) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1), interior, np.inf
    )
    return np.minimum.reduce(
        [
            interior,
            shortest(a, b, c),
            shortest(a, b, d),
            shortest(c, d, a),
            shortest(c, d, b),
        ]
    )


def hero_contacts(p, r):
    n, k = p.shape[:2]
    p = np.asarray(p, dtype=float)
    h = k - 1
    a = p[:, :-1].reshape(-1, 3)
    b = p[:, 1:].reshape(-1, 3)
    rad = np.maximum(r[:, :-1], r[:, 1:]).ravel()
    span = np.linalg.norm(b - a, axis=1) * 0.5 + rad
    mid = (a + b) * 0.5
    pairs = cKDTree(mid).query_pairs(2 * span.max(), output_type="ndarray")
    i, j = pairs.T
    mask = ((i // h != j // h) | (abs(i - j) > 1)) & (
        np.linalg.norm(mid[i] - mid[j], axis=1) <= span[i] + span[j]
    )
    i, j = i[mask], j[mask]
    hits = segment_distance(a[i], b[i], a[j], b[j]) <= rad[i] + rad[j]
    return np.unique(np.column_stack((i[hits] // h, j[hits] // h)), axis=0)


def interlayer_contacts(heroes, hero_radius, followers, shaft_radius):
    """Pairs of hero and follower curves whose finite-radius segments intersect."""
    k = followers.shape[1] - 1
    h = heroes.shape[1] - 1
    a = followers[:, :-1].reshape(-1, 3)
    b = followers[:, 1:].reshape(-1, 3)
    radii = np.maximum(shaft_radius[:, :-1], shaft_radius[:, 1:]).ravel()
    mid = (a + b) * 0.5
    span = np.linalg.norm(b - a, axis=1) * 0.5 + radii
    tree = cKDTree(mid)
    pairs = []
    for i, p in enumerate(heroes):
        c, d = p[:-1], p[1:]
        r = np.maximum(hero_radius[i, :-1], hero_radius[i, 1:])
        center = (c + d) * 0.5
        width = np.linalg.norm(d - c, axis=1) * 0.5 + r
        near = tree.query_ball_point(center, width + span.max())
        counts = [len(x) for x in near]
        if not sum(counts):
            continue
        u = np.repeat(np.arange(h), counts)
        j = np.concatenate(near).astype(int)
        selected = np.linalg.norm(mid[j] - center[u], axis=1) <= width[u] + span[j]
        j, u = j[selected], u[selected]
        hit = (
            segment_distance(
                a[j].astype(float),
                b[j].astype(float),
                c[u].astype(float),
                d[u].astype(float),
            )
            <= radii[j] + r[u]
        )
        pairs.extend((i, int(f)) for f in np.unique(j[hit] // k))
    return np.asarray(pairs, int).reshape(-1, 2)
