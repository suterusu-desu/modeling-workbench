"""Complete projected triangle-overlap bounds for qualified saved surfaces.

This measures piecewise-linear contact for supplied poses and directions. It
does not infer anatomy, visibility, guide authority, thickness or swept motion.
"""

from fractions import Fraction

import numpy as np

def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

def _barycentric(points, triangle):
    u, v = triangle[1] - triangle[0], triangle[2] - triangle[0]
    q = np.asarray(points) - triangle[0]
    x, y = _cross(q, v) / _cross(u, v), _cross(u, q) / _cross(u, v)
    return np.stack([1 - x - y, x, y], axis=-1)

def _clip_weights(weights):
    polygon = list(weights)
    for component in range(3, 6):
        if not polygon:
            return np.empty((0, 6))
        result = []
        previous = polygon[-1]
        d_previous = previous[component]
        for current in polygon:
            d_current = current[component]
            if (d_current >= 0) != (d_previous >= 0):
                fraction = d_previous / (d_previous - d_current)
                crossing = (1 - fraction) * previous + fraction * current
                crossing[component] = 0
                result.append(crossing)
            if d_current >= 0:
                result.append(current)
            previous, d_previous = current, d_current
        polygon = result
    return np.asarray(polygon).reshape(-1, 6)

def _exact_overlap_weights(subject, triangle):
    # Fraction.from_float preserves the actual binary input coordinates. This
    # fallback is confined to ill-conditioned pairs, not an alternate geometry.
    source = np.array([[Fraction(float(v)) for v in row] for row in subject], dtype=object)
    obstacle = np.array([[Fraction(float(v)) for v in row] for row in triangle], dtype=object)
    identity = np.array([[Fraction(int(i == j)) for j in range(3)] for i in range(3)], dtype=object)
    weights = _clip_weights(np.column_stack([identity, _barycentric(source, obstacle)]))
    if len(weights):
        weights[:, :3] /= weights[:, :3].sum(axis=1)[:, None]
        weights[:, 3:] /= weights[:, 3:].sum(axis=1)[:, None]
    return np.asarray(weights, float)

def _overlap(subject, triangle, tolerance):
    """Strict paired barycentric clipping, with exact arithmetic for thin pairs.

    A cross product has area units; a projection tolerance cannot classify it
    as zero. Carry weights through intersections rather than invert rounded
    points again. Every retained witness stays inside both supplied triangles.
    """
    subject, triangle = np.asarray(subject, float), np.asarray(triangle, float)
    u, v = triangle[1] - triangle[0], triangle[2] - triangle[0]
    area = abs(_cross(u, v))
    if not area:
        raise ValueError('Contact overlap needs a nondegenerate projected triangle')
    roundoff = 32 * np.finfo(float).eps * max(1., float(np.abs(subject).max()), float(np.abs(triangle).max()))
    span = max(float(np.abs(subject - triangle[0]).max()), float(np.abs(triangle - triangle[0]).max()))
    condition = max(float(u @ u), float(v @ v)) / area
    # User projection slack never relaxes interpolation correspondence. Use only
    # arithmetic roundoff here; projection_tolerance remains a broad-phase and
    # fixed-projection comparison tolerance at the public operation boundary.
    precise = np.finfo(float).eps * condition * span > roundoff
    weights = (_exact_overlap_weights(subject, triangle) if precise else
               _clip_weights(np.column_stack([np.eye(3), _barycentric(subject, triangle)])))
    if not len(weights):
        return np.empty((0, 2)), np.empty((0, 3)), np.empty((0, 3))
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError('Contact overlap has unresolved barycentric containment')
    sb, ob = weights[:, :3], weights[:, 3:]
    if np.any(sb.sum(axis=1) <= 0) or np.any(ob.sum(axis=1) <= 0):
        raise ValueError('Contact overlap has unresolved barycentric normalization')
    sb = sb / sb.sum(axis=1)[:, None]
    ob = ob / ob.sum(axis=1)[:, None]
    points, other_points = sb @ subject, ob @ triangle
    if np.max(np.abs(points - other_points)) > roundoff:
        if precise:
            raise ValueError('Contact overlap has unresolved projected correspondence')
        weights = _exact_overlap_weights(subject, triangle)
        sb, ob = weights[:, :3], weights[:, 3:]
        points = sb @ subject
        if len(weights) and np.max(np.abs(points - ob @ triangle)) > roundoff:
            raise ValueError('Contact overlap has unresolved projected correspondence')
    return points, sb, ob
