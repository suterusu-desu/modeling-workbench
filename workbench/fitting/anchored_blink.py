"""Retarget registered orbital sections to a stationary lower rim and paired canthi."""

import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter, median_filter, distance_transform_edt
from ..skin_transfer import EmbreeScene, TriangleMesh, cast


def fade(distance, width):
    t = np.clip(1 - np.maximum(distance, 0) / width, 0, 1)
    return t * t * (3 - 2 * t)


def curve(x, y, sample, noise):
    """A smooth material row with interpolating corners and bounded end extrapolation."""
    i = np.argsort(x)
    x, y = x[i], y[i]
    spline = UnivariateSpline(x, y, s=len(x) * noise**2, ext=3)
    a = np.clip((sample - x[0]) / (x[-1] - x[0]), 0, 1)
    return (
        spline(sample) + (1 - a) * (y[0] - spline(x[0])) + a * (y[-1] - spline(x[-1]))
    )


def retarget(points, neutral, current, rows, phase, mm, *, protected=None):
    """Common spatial warp for the donor dome, its lining and the fitted skin.

    The registered lower edge returns to its neutral station, with a small central
    rise. A smooth vertical aperture map carries the upper lid over that line.
    Shape and appearance on either side of the seam keep the same correspondence.
    """
    out = np.array(points, dtype=float)
    for side, r in rows.items():
        lo, up = (np.asarray(r[k]) for k in ("lower", "upper"))
        l0, l, u = neutral[lo], current[lo], current[up]
        span = np.ptp(l[:, 0])
        x = points[:, 0]
        horizontal = np.maximum(l[0, 0] - x, x - l[-1, 0])
        strip = fade(horizontal, span * 0.48) * fade(
            abs(points[:, 1] - l[:, 1].mean()) - span * 0.76, span * 0.55
        )
        if protected is not None:
            strip[protected] = 0
        ii = np.flatnonzero(strip > 0)
        xx = x[ii]
        z = points[ii, 2]
        low = np.interp(xx, l[:, 0], l[:, 2])
        high = np.interp(xx, u[:, 0], u[:, 2])
        t = np.clip((l0[:, 0] - l0[0, 0]) / np.ptp(l0[:, 0]), 0, 1)
        target = l0.copy()
        target[:, 2] += phase * (0.60 / mm) * np.sin(np.pi * t) ** 2
        target[:, 1] -= phase * (0.30 / mm) * np.sin(np.pi * t) ** 2
        dv = np.column_stack(
            [curve(l[:, 0], target[:, j] - l[:, j], xx, 0.045 / mm) for j in range(3)]
        )
        vert = fade(np.maximum(low - z, z - high), span * 0.90)
        w = strip[ii] * vert
        out[ii] += dv * w[:, None]
        # The single arch follows the open marginal profile at small weights and
        # the registered lower line at closure. Both canthi are shared endpoints.
        station = np.clip((xx - l[0, 0]) / span, 0, 1)
        nx = xx + dv[:, 0]
        uz = curve(neutral[up, 0], neutral[up, 2], nx, 0.22 / mm)
        lz = curve(target[:, 0], target[:, 2], nx, 0.12 / mm)
        gap = np.maximum(uz - lz, 0)
        arch = (1 - phase) * uz + phase * lz + 0.58 * phase * (1 - phase) * gap
        # Retain the measured closed separation and relax the arch fit at the
        # two endpoints, where the seated source relief already controls the rim.
        shift = arch - (high + dv[:, 2])
        gain = np.sin(np.pi * phase) ** 0.7
        ratio = np.clip((z - low) / np.maximum(high - low, 0.01 / mm), 0, 1)
        out[ii, 2] += (
            gain * ratio * shift * w * np.maximum(0, np.sin(np.pi * station)) ** 0.45
        )
    return out


def depth_chart(vertices, faces, box, pitch, *, smoothing, reject_protrusions=True):
    """Sample a frontal tissue sheet and retain its low-frequency dermal relief."""
    from scipy.interpolate import RegularGridInterpolator

    xmin, xmax, zmin, zmax = box
    x = np.arange(xmin, xmax + pitch, pitch)
    z = np.arange(zmin, zmax + pitch, pitch)
    X, Z = np.meshgrid(x, z)
    scene = EmbreeScene()
    _mesh = TriangleMesh(
        scene, np.ascontiguousarray(vertices, "f4"), np.ascontiguousarray(faces, "i4")
    )
    o = np.c_[X.ravel(), np.full(X.size, vertices[:, 1].min() - 0.01), Z.ravel()]
    h, _, d = cast(scene, o, np.broadcast_to([0, 1, 0], o.shape))
    depth = (o[:, 1] + d).reshape(X.shape)
    valid = h.reshape(X.shape) >= 0
    if not valid.any():
        raise ValueError("Empty dermal support")
    nearest = distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    depth = depth[tuple(nearest)]
    if reject_protrusions:
        n = 2 * round(smoothing / pitch) + 1
        baseline = median_filter(depth, size=n)
        depth = np.clip(depth, baseline - smoothing * 0.5, baseline + smoothing * 0.5)
    smoothed = gaussian_filter(depth, smoothing / pitch)
    return RegularGridInterpolator(
        (z, x), smoothed, bounds_error=False, fill_value=np.nan
    )


def fair_relief(points, rows, charts, exterior, mm):
    """Reconstruct dermal depth outside the aperture while retaining the material rim."""
    result = points.copy()
    for s, r in rows.items():
        lo = points[r["lower"]]
        up = points[r["upper"]]
        span = np.ptp(lo[:, 0])
        x, z = points[:, 0], points[:, 2]
        lateral = np.maximum(lo[0, 0] - x, x - lo[-1, 0])
        dz = np.maximum(
            np.interp(x, lo[:, 0], lo[:, 2]) - z, z - np.interp(x, up[:, 0], up[:, 2])
        )
        distance = np.hypot(np.maximum(lateral, 0), np.maximum(dz, 0))
        w = (1 - fade(distance, span * 0.17)) * fade(
            distance - span * 0.32, span * 0.30
        )
        use = np.flatnonzero(
            exterior & (w > 0) & (points[:, 1] < lo[:, 1].max() + span * 0.4)
        )
        y = charts[s](points[use][:, [2, 0]])
        ok = np.isfinite(y) & (abs(y - points[use, 1]) < span * 0.22)
        result[use[ok], 1] += (y[ok] - points[use[ok], 1]) * w[use[ok]]
    return result


def cage_midpoint(points, rows, charts, sections):
    """Transport sampled cage sections into the receiver's stationary marginal frame.

    Section triples are x, upper and lower row in the frontal cage photograph.
    Each section uses the measured lower edge as its origin in height and depth.
    """
    from scipy.interpolate import PchipInterpolator, RegularGridInterpolator

    out = points.copy()
    for side, row in rows.items():
        lower, upper = (points[np.asarray(row[name])] for name in ("lower", "upper"))
        chart = charts[side]
        x, z = chart["x"], chart["z"]
        marks = np.asarray(sections[side], float)
        zpix = np.arange(len(z))
        source_x = np.interp(marks[:, 0], np.arange(len(x)), x)
        source_z = np.interp(marks[:, 1:], zpix, z[::-1])
        span = np.ptp(lower[:, 0])
        station = (points[:, 0] - lower[0, 0]) / span
        sx = source_x[0] + np.clip(station, 0, 1) * np.ptp(source_x)
        top, bottom = PchipInterpolator(source_x, source_z, axis=0)(sx).T
        low = np.interp(points[:, 0], lower[:, 0], lower[:, 2])
        high = np.interp(points[:, 0], upper[:, 0], upper[:, 2])
        lower_y = np.interp(points[:, 0], lower[:, 0], lower[:, 1])
        h = points[:, 2] - low
        rim = np.maximum(high - low, 1.0e-5)
        ratio = np.clip(h / rim, 0, 1)
        inside = np.sqrt(np.maximum(0, np.sin(np.pi * np.clip(station, 0, 1))))
        band = fade(np.maximum(h - rim, -h), 0.55 * span)
        band *= fade(np.abs(points[:, 1] - lower_y), 0.46 * span) * inside
        # Carry the complete rim to the source aperture, including its lining.
        shift = top - bottom - rim
        out[:, 2] += band * ratio * shift
        sample = RegularGridInterpolator(
            (z, x), chart["xyz"][:, :, 1], bounds_error=False, fill_value=np.nan
        )
        target_height = bottom + h + ratio * shift
        observed = sample(np.c_[target_height, sx]) - sample(np.c_[bottom, sx])
        # Use the displacement of the visible donor dome on both sides of the
        # rim thickness. This preserves the receiver's existing internal lining.
        rim_y = np.interp(points[:, 0], upper[:, 0], upper[:, 1])
        material_depth = lower_y + ratio * (rim_y - lower_y)
        near = fade(np.abs(points[:, 1] - material_depth), span * 0.17)
        valid = np.isfinite(observed)
        out[valid, 1] += (band * near * ratio * (lower_y + observed - material_depth))[
            valid
        ]
        out[np.asarray(row["lower"])] = points[np.asarray(row["lower"])]
    return out
def video_path(
    baseline, phases, rows, front, profile, tissue, cameras, mm, *, frontal_flow=None
):
    """Fit a phase-registered multi-view trial on a previously cleared orbital path."""
    from .video_sections import fit_path

    return fit_path(
        baseline,
        phases,
        rows,
        front,
        profile,
        tissue,
        cameras,
        mm,
        frontal_flow=frontal_flow,
    )


def bridge_support(neutral, rows, ridge):
    """Keep the central nasal bridge stationary and taper continuously toward the medial canthi."""
    tips = []
    for row in rows.values():
        corners = neutral[np.asarray(row["lower"])[[0, -1]], 0]
        tips.append(corners[np.argmin(abs(corners))])
    if len(tips) != 2 or min(tips) >= 0 or max(tips) <= 0:
        raise ValueError("Expected a medial canthus on either side of the bridge")
    half = 0.5 * np.ptp(tips)
    # Complete the transition on the nasal side of the medial rim. Extending it
    # onto the folded inner lining can force opposite surfaces through one another.
    distance = np.full(len(neutral), np.inf)
    for a, b in zip(ridge, ridge[1:]):
        axis = b - a
        t = np.clip((neutral - a) @ axis / (axis @ axis), 0, 1)
        distance = np.minimum(
            distance, np.linalg.norm(neutral - a - t[:, None] * axis, axis=1)
        )
    return fade(distance - 0.35 * half, 0.29 * half)


def anchor_bridge(baseline, proposal, rows, ridge):
    neutral = baseline[0]
    weight = bridge_support(neutral, rows, ridge)
    result = (proposal + weight[None, :, None] * (neutral - proposal)).astype(
        baseline.dtype
    )
    result[:, weight == 1] = neutral[weight == 1]
    return result
