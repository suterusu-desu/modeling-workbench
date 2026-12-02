"""Fit wet lock envelopes and carry sub-locks through rotation-minimizing sections."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from ..strand_binding import unit


def arc_fraction(points):
    s = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if s[-1] < 1.0e-8:
        raise ValueError("Collapsed lock centerline")
    return s / s[-1]


def fair_samples(x, stiffness):
    """Penalize integrated discrete bending while keeping both end stations fixed."""
    n = len(x)
    d = np.diff(np.eye(n), n=2, axis=0)
    system = np.eye(n) + stiffness * d.T @ d
    y = np.array(x, dtype=float)
    fixed = system[1:-1, :1] * x[0] + system[1:-1, -1:] * x[-1]
    y[1:-1] = np.linalg.solve(system[1:-1, 1:-1], x[1:-1] - fixed)
    return y


def frames(points, measured_up):
    """Parallel transport the frame, with a slow roll toward the observed surface."""
    s = arc_fraction(points)
    tangent = unit(CubicSpline(s, points, bc_type="natural")(s, 1))
    up = np.empty_like(tangent)
    lateral = np.empty_like(tangent)
    for i, t in enumerate(tangent):
        observed = measured_up[i] - t * np.dot(measured_up[i], t)
        if i == 0:
            n = observed
        else:
            prev = tangent[i - 1]
            axis = np.cross(prev, t)
            n = (
                up[i - 1]
                + np.cross(axis, up[i - 1])
                + np.cross(axis, np.cross(axis, up[i - 1]))
                / max(1 + np.dot(prev, t), 1.0e-6)
            )
            if np.linalg.norm(observed) > 1.0e-5:
                angle = np.arctan2(
                    np.dot(t, np.cross(n, observed)), np.dot(n, observed)
                )
                roll = np.clip(angle * 0.17, -0.048, 0.048)
                n = n * np.cos(roll) + np.cross(t, n) * np.sin(roll)
        if np.linalg.norm(n) < 1.0e-6:
            n = np.cross(t, np.eye(3)[np.argmin(abs(t))])
        lateral[i] = unit(np.cross(n, t))
        up[i] = unit(np.cross(t, lateral[i]))
    return lateral, up


def tapered_axis(s, raw, start=0.60):
    """A C1 shoulder and a pointed capillary tip in physical arc length."""
    axis = gaussian_filter1d(raw, 3.0, mode="nearest")
    shoulder = np.interp(start, s, axis)
    # Ease measured width to the shoulder with zero incoming slope.
    blend = np.clip((s - start + 0.12) / 0.12, 0, 1)
    axis += (shoulder - axis) * blend**2 * (3 - 2 * blend)
    u = np.clip((s - start) / (1 - start), 0, 1)
    root = np.clip(s / 0.19, 0, 1)
    return (
        axis
        * (0.035 + 0.965 * root * root * (3 - 2 * root))
        * (1 - 0.996 * u * u * (3 - 2 * u))
    )


def fit(cuts, prefix, trace, head, cam, *, hairline=False, tail_pitch_px=None):
    """Bind the traced crest to observed clay depth, supporting the hairline on skin."""
    key = lambda suffix: prefix + "_" + suffix
    axis = np.asarray(cam["toward_camera"])
    matrix = np.asarray(cam["projection"])
    plane = (trace - matrix[:, 3]) @ np.linalg.pinv(matrix[:, :3]).T
    raw = cuts[key("c")]
    h, _, skin = head.image_points(cam, trace)
    depth = gaussian_filter1d(raw @ axis, 2.6, mode="nearest")
    # Near a silhouette, neck or rising forehead the nearest individual
    # triangle may switch shells. Never fit a visible section inside skin.
    depth = np.where(h >= 0, np.maximum(depth, skin @ axis + 0.00065), depth)
    if hairline:
        s = arc_fraction(plane)
        lift = np.clip(s / 0.34, 0, 1)
        lift = lift * lift * (3 - 2 * lift)
        seated = skin @ axis + 0.00020
        depth = np.where(h >= 0, seated + lift * (depth - seated), depth)
    if tail_pitch_px:
        # Overlapping short locks emerge in front of the recessed opacity bed.
        # Their final tip returns to the supported photographed neck silhouette.
        s = arc_fraction(plane)
        emerge = np.clip(s / 0.43, 0, 1)
        depth += 0.00165 * np.sin(np.pi * s) ** 0.8 - 0.0055 * (
            1 - emerge**2 * (3 - 2 * emerge)
        )
    depth = fair_samples(depth[:, None], 20)[:, 0]
    observed = plane + (depth - plane @ axis)[:, None] * axis
    center = fair_samples(observed, 12)
    src = arc_fraction(center)
    s = np.linspace(0, 1, len(src))
    center = CubicSpline(src, center, bc_type="natural")(s)
    # Depth changes where a photographed crest passes in front of another
    # clay lock. Fair in 3D arc length as well as in the tracing plane.
    for _ in range(2):
        center = fair_samples(
            CubicSpline(arc_fraction(center), center, bc_type="natural")(s), 12
        )
    up = np.stack([np.interp(s, src, v) for v in cuts[key("e2")].T], axis=1)
    cuts[key("c")] = center
    cuts[key("e1")], cuts[key("e2")] = frames(center, up)
    for name in ("a", "b"):
        measured = np.interp(s, src, cuts[key(name)])
        if name == "a" and tail_pitch_px:
            xy = center @ matrix[:, :3].T
            tang = unit(np.gradient(xy, axis=0))
            transverse = np.column_stack((-tang[:, 1], tang[:, 0]))
            pixels_per_m = abs(
                np.sum((cuts[key("e1")] @ matrix[:, :3].T) * transverse, axis=1)
            )
            # Compensate for the camera foreshortening of a transported cut.
            # Bound widening to the nearest adjacent photographed tip corridor.
            needed = (
                0.92
                * tail_pitch_px
                / np.maximum(pixels_per_m, 0.46 * cam["pixel_scale_per_m"])
            )
            measured = np.maximum(measured, np.minimum(needed, 1.55 * measured))
        cuts[key(name)] = tapered_axis(arc_fraction(center), measured)


def flock(u, v, f, rng):
    """Condense staggered neighbours about drifting sub-lock axes inside the ellipse."""
    sub = np.minimum(2, ((u + 1) * 1.5).astype(int))
    positions = np.array([-0.61, -0.06, 0.57])
    phases = rng.uniform(-np.pi, np.pi, 3)[sub, None]
    gather = np.clip((f - rng.uniform(0.16, 0.42, 3)[sub, None]) / 0.54, 0, 1)
    gather = gather * gather * (3 - 2 * gather)
    branch = positions[sub, None] + 0.17 * np.sin(f * 4.6 + phases)
    packet = np.clip(((u + 1) * 6).astype(int), 0, 11)
    phase = rng.uniform(-np.pi, np.pi, 12)[packet, None]
    swing = np.sin(np.pi * f)
    u = u[:, None] + (branch - u[:, None]) * (0.58 * gather)
    u += 0.115 * swing * np.sin(5 * f + phase)
    v = v[:, None] * (1 - 0.47 * gather) + 0.12 * swing * np.cos(4.1 * f + phase)
    scale = np.maximum(1.0, np.hypot(u, v))
    u, v = u / scale, v / scale
    theta = 0.22 * np.sin(3.3 * f + phases) + 0.11 * swing * np.sin(phase + 4 * f)
    return (
        sub,
        u * np.cos(theta) - v * np.sin(theta),
        u * np.sin(theta) + v * np.cos(theta),
    )
