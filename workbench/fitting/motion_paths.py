"""One-pace lid paths and attachment transport from legacy-v1."""

import numpy as np


def _pair(reference, end):
    rest, final = np.asarray(reference, float), np.asarray(end, float)
    if (
        rest.ndim != 2
        or rest.shape[1:] != (3,)
        or rest.shape != final.shape
        or not len(rest)
        or not np.isfinite(rest).all()
        or not np.isfinite(final).all()
    ):
        raise ValueError("Corresponding finite reference and end positions required")
    return rest, final


def _pace(pace, n):
    a = np.asarray(pace, float)
    if (
        a.ndim not in (1, 2)
        or a.shape[-1] != n
        or not np.isfinite(a).all()
        or (a < 0).any()
        or (a > 1).any()
    ):
        raise ValueError(
            "Pace must be finite values in [0, 1], one per point (optionally per phase)"
        )
    return a


def path_positions(reference, end, pace, *, pivot=None, axis=None, roll_weight=None):
    """Positions at the given pace on clean paths between two established poses.

    `pace` is one value in [0, 1] per point, or one row per phase. Without a pivot every point lies on its chord,
    (1 - a) reference + a end. With a pivot and an `axis` the path rolls about that hinge line: the angle about the axis
    and the distance from it are interpolated linearly and the position along it moves straight, so a band turning over
    a round obstacle keeps its distance from the hinge between the two end values instead of cutting the chord through
    the obstacle, and gains no sideways drift. With a pivot alone the direction from the pivot is interpolated on the
    sphere (slerp); a great-circle route swings points off the central meridian sideways, so give the hinge axis when
    the motion has one. `roll_weight` (one value in [0, 1] per point, default 1) blends the rolled path with the chord:
    keep chords (0) for material beside the obstacle, where a roll about its centre swings it the wrong way. Pace 0 and
    1 reproduce the two poses exactly.
    """
    rest, final = _pair(reference, end)
    a = _pace(pace, len(rest))
    single = a.ndim == 1
    a = np.atleast_2d(a)
    chord = (1 - a)[..., None] * rest + a[..., None] * final
    if pivot is None:
        if roll_weight is not None or axis is not None:
            raise ValueError("A roll weight or axis needs a pivot")
        out = chord
        deviation = np.zeros(len(a))
        inside = 0
    else:
        centre = np.asarray(pivot, float)
        if centre.shape != (3,) or not np.isfinite(centre).all():
            raise ValueError("A finite 3D pivot is required")
        blend = (
            np.ones(len(rest))
            if roll_weight is None
            else np.asarray(roll_weight, float)
        )
        if (
            blend.shape != (len(rest),)
            or not np.isfinite(blend).all()
            or (blend < 0).any()
            or (blend > 1).any()
        ):
            raise ValueError("Roll weights must be one value in [0, 1] per point")
        v0, v1 = rest - centre, final - centre
        if axis is not None:
            k = np.asarray(axis, float)
            if k.shape != (3,) or not np.isfinite(k).all() or np.linalg.norm(k) < 1e-12:
                raise ValueError("A finite nonzero hinge axis is required")
            k = k / np.linalg.norm(k)
            h0, h1 = v0 @ k, v1 @ k
            p0, p1 = v0 - h0[:, None] * k, v1 - h1[:, None] * k
            r0, r1 = np.linalg.norm(p0, axis=1), np.linalg.norm(p1, axis=1)
            degenerate = (r0 < 1e-12) | (r1 < 1e-12)
            e = p0 / np.where(degenerate, 1, r0)[:, None]
            f = np.cross(k, e)
            turn = np.arctan2(np.sum(p1 * f, 1), np.sum(p1 * e, 1))
            if np.any(~degenerate & (np.abs(turn) > np.pi - 1e-6)):
                raise ValueError(
                    "A half turn about the axis has no unique roll; move the pivot"
                )
            phi = a * turn
            radius = (1 - a) * r0 + a * r1
            height = (1 - a) * h0 + a * h1
            rolled = (
                centre
                + height[..., None] * k
                + radius[..., None]
                * (np.cos(phi)[..., None] * e + np.sin(phi)[..., None] * f)
            )
        else:
            r0, r1 = np.linalg.norm(v0, axis=1), np.linalg.norm(v1, axis=1)
            degenerate = (r0 < 1e-12) | (r1 < 1e-12)
            u0 = v0 / np.where(degenerate, 1, r0)[:, None]
            u1 = v1 / np.where(degenerate, 1, r1)[:, None]
            omega = np.arccos(np.clip((u0 * u1).sum(1), -1, 1))
            if np.any(~degenerate & (omega > np.pi - 1e-6)):
                raise ValueError(
                    "Opposite directions about the pivot have no unique roll; move the pivot"
                )
            so = np.sin(omega)
            straight = degenerate | (so < 1e-9)
            s = np.where(straight, 1, so)
            c0 = np.where(straight, 1 - a, np.sin((1 - a) * omega) / s)
            c1 = np.where(straight, a, np.sin(a * omega) / s)
            d = c0[..., None] * u0 + c1[..., None] * u1
            d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-300)
            rolled = centre + ((1 - a) * r0 + a * r1)[..., None] * d
        rolled = np.where(degenerate[None, :, None], chord, rolled)
        out = blend[None, :, None] * rolled + (1 - blend)[None, :, None] * chord
        deviation = np.linalg.norm(out - chord, axis=-1).max(axis=1)
        # chord points that come closer to the pivot (or hinge line) than both end poses: what the roll prevents
        rel = chord - centre
        near = (
            np.linalg.norm(rel - (rel @ k)[..., None] * k, axis=-1)
            if axis is not None
            else np.linalg.norm(rel, axis=-1)
        )
        inside = int(np.count_nonzero(near < np.minimum(r0, r1)[None, :] - 1e-12))
    metrics = {
        "phases": int(len(a)),
        "points": int(len(rest)),
        "max_deviation_from_chord_per_phase": deviation.tolist(),
        "chord_points_closer_to_pivot_than_both_ends": inside,
    }
    return {
        "positions": out[0] if single else out,
        "public_metrics": metrics,
        "objective": "Chord interpolation, or a roll about a hinge axis (angle, distance and axial position "
        "interpolated) or about a pivot (slerp), blended per point",
        "limits": "Rolling keeps each distance from the hinge between its two end values; it does not know the "
        "obstacle's actual surface, so check clearance against the real obstacle mesh. No guide, contact "
        "or appearance qualification.",
    }


def _envelope(directions, obstacle, centre, angular_radius_degrees, envelope):
    """Obstacle envelope distance per unit direction (NaN where uncovered) and a coverage fade in [0, 1]."""
    from scipy.spatial import cKDTree

    if envelope not in ("smooth", "max"):
        raise ValueError("Envelope must be 'smooth' or 'max'")
    vo = obstacle - centre
    ro = np.linalg.norm(vo, axis=1)
    keep = ro > 1e-12
    uo = vo[keep] / ro[keep, None]
    ro = ro[keep]
    tree = cKDTree(uo)
    chord = 2 * np.sin(np.radians(angular_radius_degrees) / 2)
    env = np.full(len(directions), np.nan)
    fade = np.zeros(len(directions))
    if envelope == "max":
        for k, hits in enumerate(tree.query_ball_point(directions, chord)):
            if hits:
                env[k] = ro[hits].max()
                fade[k] = 1.0
        return env, fade
    top = ro.max()

    def sums(u, skip_self=False):
        m = cKDTree(u).sparse_distance_matrix(tree, chord, output_type="coo_matrix")
        w = (1 - (m.data / chord) ** 2) ** 3  # compact C2 kernel over the cone
        if skip_self:
            w = np.where(m.row == m.col, 0.0, w)
        return np.bincount(m.row, w, len(u)), np.bincount(
            m.row, w * (ro[m.col] / top) ** 16, len(u)
        )

    reference = float(
        np.median(sums(uo, skip_self=True)[0])
    )  # the obstacle's own interior coverage
    S, M = sums(directions)
    ok = S > 1e-12
    env[ok] = top * (M[ok] / S[ok]) ** (
        1 / 16
    )  # weighted power mean: a smooth near-maximum
    t = np.clip(S / max(0.25 * reference, 1e-300), 0, 1)
    fade = t * t * (3 - 2 * t)
    return env, fade


def keep_clearance(
    positions,
    obstacle,
    centre,
    clearance,
    *,
    angular_radius_degrees=2.0,
    soft=0.0,
    envelope="smooth",
):
    """Keep moving points outside a star-shaped obstacle seen from `centre` (an eye from its middle).

    The obstacle's outer envelope in a direction is measured from the obstacle points within `angular_radius_degrees`
    of that direction (isotropic; choose it at least twice the obstacle's vertex spacing as seen from the centre). With
    `envelope='smooth'` (default) it is a weighted power mean (p = 16, a smooth near-maximum) of their distances under a
    compact C2 kernel, so it varies smoothly with direction, and pushes fade out smoothly where the obstacle's coverage
    (kernel sum) falls below a quarter of its interior value, at its edge. `envelope='max'` takes the largest distance,
    which steps whenever an obstacle point enters or leaves the cone: pushes then step across the surface too, which in
    real use rippled lid skin pressed toward an eye. A point closer to the centre than the envelope plus its
    `clearance` (one value per point or a scalar; a negative value leaves the point alone) moves outward along its own
    direction from the centre. With `soft` > 0 the push ramps in smoothly over that width (none `soft` outside the
    limit, full `soft` inside it), so pushed and unpushed neighbours join without a crease. Directions with no obstacle
    point nearby are left alone. `envelope` in the result is the measured envelope distance per point (NaN where
    uncovered); `end_clearance` turns it into the clearance to keep between two established poses.
    """
    pts = np.asarray(positions, float)
    obs = np.asarray(obstacle, float)
    c = np.asarray(centre, float)
    single = pts.ndim == 2
    P = pts[None] if single else pts
    if P.ndim != 3 or P.shape[-1] != 3 or not np.isfinite(P).all():
        raise ValueError("Finite point positions (optionally per phase) are required")
    if (
        obs.ndim != 2
        or obs.shape[1:] != (3,)
        or len(obs) < 4
        or not np.isfinite(obs).all()
    ):
        raise ValueError("At least four finite obstacle points are required")
    if c.shape != (3,) or not np.isfinite(c).all():
        raise ValueError("A finite 3D centre is required")
    if not (
        np.isfinite(angular_radius_degrees)
        and 0 < angular_radius_degrees <= 30
        and np.isfinite(soft)
        and soft >= 0
    ):
        raise ValueError("Require 0 < angular_radius_degrees <= 30 and soft >= 0")
    need = np.broadcast_to(np.asarray(clearance, float), P.shape[1:2]).copy()
    if not np.isfinite(need).all():
        raise ValueError("Clearance must be finite")
    v = P - c
    r = np.linalg.norm(v, axis=-1)
    u = v / np.maximum(r, 1e-300)[..., None]
    env = np.full(r.shape, np.nan)
    fade = np.zeros(r.shape)
    for g in range(len(P)):
        env[g], fade[g] = _envelope(u[g], obs, c, angular_radius_degrees, envelope)
    covered = np.isfinite(env) & (need[None] >= 0)
    depth = np.where(
        covered, np.nan_to_num(env) + need[None] - r, -np.inf
    )  # > 0: inside the required distance
    if soft > 0:
        push = np.where(
            depth > soft,
            depth,
            np.where(depth > -soft, (depth + soft) ** 2 / (4 * soft), 0.0),
        )
    else:
        push = np.maximum(depth, 0.0)
    push = push * fade
    out = P + (push / np.maximum(r, 1e-300))[..., None] * v
    metrics = {
        "phases": int(len(P)),
        "points": int(P.shape[1]),
        "envelope": envelope,
        "pushed_per_phase": [int(k) for k in (push > 0).sum(axis=1)],
        "max_push_per_phase": [float(m) for m in push.max(axis=1)],
        "uncovered_points": int((~np.isfinite(env)).sum()),
    }
    return {
        "positions": out[0] if single else out,
        "push": push[0] if single else push,
        "envelope": env[0] if single else env,
        "public_metrics": metrics,
        "objective": "Radial distance from the centre kept at least the obstacle envelope plus clearance, with an "
        "optional C1 ramp",
        "limits": "Star-shaped obstacle seen from the centre; the angular radius is an owner choice; pushes are radial "
        "and per point, so check the result with section and stretch diagnostics and renders. No guide, "
        "contact certification or appearance qualification.",
    }


def smooth_step(values, start, end):
    """0 at or below `start`, 1 at or above `end`, and the C1 smoothstep 3t^2 - 2t^3 between (arrays broadcast).

    Use it for temporal schedules (phases from start to end) and spatial fades (1 - smooth_step(distance, full, zero)).
    A fade narrower than the spacing of the material it crosses acts as a hard edge.
    """
    v, a, b = (np.asarray(x, float) for x in (values, start, end))
    if not (
        np.isfinite(v).all() and np.isfinite(a).all() and np.isfinite(b).all()
    ) or np.any(b <= a):
        raise ValueError("Finite values with start < end are required")
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _wrap(angle):
    return (np.asarray(angle, float) + np.pi) % (2 * np.pi) - np.pi


def _hinge_frame(pivot, axis, toward):
    """Hinge line through `pivot` along unit `axis`, with a reference direction perpendicular to it pointing toward the
    given material (so the angle's branch cut lies behind the hinge, away from the moving material)."""
    centre, k = np.asarray(pivot, float), np.asarray(axis, float)
    if centre.shape != (3,) or not np.isfinite(centre).all():
        raise ValueError("A finite 3D pivot is required")
    if k.shape != (3,) or not np.isfinite(k).all() or np.linalg.norm(k) < 1e-12:
        raise ValueError("A finite nonzero hinge axis is required")
    k = k / np.linalg.norm(k)
    d = np.asarray(toward, float).reshape(-1, 3).mean(axis=0) - centre
    d = d - (d @ k) * k
    if np.linalg.norm(d) < 1e-12:
        d = np.cross(k, [1.0, 0.0, 0.0] if abs(k[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 = d / np.linalg.norm(d)
    return centre, k, e1, np.cross(k, e1)


def _hinge_coordinates(points, frame):
    centre, k, e1, e2 = frame
    v = np.asarray(points, float) - centre
    s = v @ k
    rad = v - s[..., None] * k
    return s, np.linalg.norm(rad, axis=-1), np.arctan2(rad @ e2, rad @ e1)


def _hinge_place(s, radius, angle, frame):
    centre, k, e1, e2 = frame
    return (
        centre
        + np.asarray(s)[..., None] * k
        + (radius * np.cos(angle))[..., None] * e1
        + (radius * np.sin(angle))[..., None] * e2
    )


def _off_axis(radius, what):
    if np.any(np.asarray(radius) < 1e-12):
        raise ValueError(
            f"{what} on the hinge axis has no turn; move the pivot or leave the point out"
        )


def hinge_change(reference, end, pivot, axis):
    """Each point's change between two poses in hinge coordinates about the line through `pivot` along `axis`.

    `turn` is the angle about the axis (radians, right-handed about `axis`, the shorter way round), `radial` the change
    of the point's distance from the axis and `axial` its slide along it. Moving a point by a fraction f of all three is
    a roll about the hinge (as `path_positions` with a pivot and axis) and reproduces both poses at f = 0 and 1. These
    per-point values are what a native rig needs to carry the same motion (`hinge_carry`).
    """
    rest, final = _pair(reference, end)
    frame = _hinge_frame(pivot, axis, rest)
    s0, r0, t0 = _hinge_coordinates(rest, frame)
    s1, r1, t1 = _hinge_coordinates(final, frame)
    _off_axis(np.minimum(r0, r1), "A point")
    turn = _wrap(t1 - t0)
    if np.any(np.abs(turn) > np.pi - 1e-6):
        raise ValueError(
            "A half turn about the axis has no unique direction; move the pivot"
        )
    metrics = {
        "points": int(len(rest)),
        "turn_degrees_min": float(np.degrees(turn.min())),
        "turn_degrees_max": float(np.degrees(turn.max())),
        "radial_min": float((r1 - r0).min()),
        "radial_max": float((r1 - r0).max()),
        "axial_abs_max": float(np.abs(s1 - s0).max()),
    }
    return {
        "turn": turn,
        "radial": r1 - r0,
        "axial": s1 - s0,
        "public_metrics": metrics,
        "objective": "Hinge coordinates (axial position, distance from the axis, right-handed angle about it) of both "
        "poses and their differences",
        "limits": "Describes the change about the chosen hinge; material that does not turn about it has large "
        "radial or axial parts. No guide, contact or appearance qualification.",
    }


def _polyline_distance(points, line):
    """Distance from each point to a polyline through `line` in its given order."""
    a, b = line[:-1], line[1:]
    ab = b - a
    length2 = np.maximum((ab * ab).sum(1), 1e-300)
    t = np.clip(
        np.einsum("msk,sk->ms", points[:, None, :] - a[None], ab) / length2[None], 0, 1
    )
    closest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(points[:, None, :] - closest, axis=-1).min(axis=1)


def _smooth_band(s, edge_s, edge_turn, edge_radial, turn, radial, spec):
    """The band's turn and radial profiles Gaussian-smoothed along the axis near the chosen ends (see hinge_landing)."""
    try:
        sigma, within, fade = (float(spec[k]) for k in ("sigma", "within", "fade"))
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            "band_smooth needs 'sigma', 'within' and 'fade' (axial distances)"
        ) from None
    ends = spec.get("ends", "both")
    if not (sigma > 0 and within >= 0 and fade >= 0) or ends not in (
        "low",
        "high",
        "both",
    ):
        raise ValueError(
            "band_smooth needs sigma > 0, within and fade >= 0 and ends 'low', 'high' or 'both'"
        )
    step = sigma / 8
    low, high = float(edge_s[0]), float(edge_s[-1])
    grid = np.arange(low - 4 * sigma, high + 4 * sigma + step, step)
    kernel = np.exp(
        -0.5 * (np.arange(-4 * sigma, 4 * sigma + step / 2, step) / sigma) ** 2
    )
    kernel /= kernel.sum()
    smooth = lambda values: np.interp(
        s, grid, np.convolve(np.interp(grid, edge_s, values), kernel, "same")
    )
    ramp = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    near = lambda distance: (
        1
        - (
            ramp((distance - within) / fade)
            if fade
            else (distance > within).astype(float)
        )
    )
    mask = np.zeros(len(s))
    if ends in ("low", "both"):
        mask = np.maximum(mask, near(s - low))
    if ends in ("high", "both"):
        mask = np.maximum(mask, near(high - s))
    new_turn, new_radial = (
        turn + mask * (smooth(edge_turn) - turn),
        radial + mask * (smooth(edge_radial) - radial),
    )
    return (
        new_turn,
        new_radial,
        {
            "sigma": sigma,
            "within": within,
            "fade": fade,
            "ends": ends,
            "points_smoothed": int(np.count_nonzero(mask > 0)),
            "largest_turn_change_degrees": float(
                np.degrees(np.abs(new_turn - turn).max())
            ),
        },
    )


def hinge_landing(
    positions,
    edge,
    landing,
    pivot,
    axis,
    *,
    weights=None,
    outside=0.0,
    rest=None,
    corner_blend=0.0,
    band_smooth=None,
):
    """Close an edge onto a landing curve by turning it about a hinge, carrying a band of material with it.

    `edge` indexes the points of `positions` that must land (a lid's margin); `landing` holds points of the curve they
    close onto (the facing margin where it rests), densely enough to interpolate along the axis. An edge point at axial
    position s turns about the hinge line to the landing curve's angle at the same s and moves to the landing curve's
    distance from the axis there plus `outside`, so it lies just outside the landing curve instead of cutting behind it
    or standing off it. Edge points beyond the landing curve's axial range take its end values (counted in the metrics).
    Every point then turns by its weight times the edge's turn at its own axial position and moves out by its weight
    times the edge's radial change there. `weights` (one per point in [0, 1]; default 1 on the edge, 0 elsewhere) are
    the band that closes with the edge: 1 on the edge and the material behind it (a lid's inner surface), falling off
    with distance from the edge, 0 on what stays (the facing side, the corners). Points keep their axial positions, so
    nothing slides sideways. Points past the edge's axial ends take the end point's turn; to bring the turn down to 0 at a
    pinned corner, include the corner in `edge` with weight 0.

    `rest` with `corner_blend`: when `positions` is a retained pose whose corners the landing cannot use (its rims apart
    at the seam's end, so landing there needs a large extra turn beside a pinned corner), the moving points near each end
    of the edge take the landing of `rest` instead, blended C1 into the landing of `positions` over `corner_blend` (an
    axial distance, or one per end: lower axial end first; 0 keeps that end on `positions`). Past an end the result is the
    landing of `rest`. Found in real use: a C1 fade of the turn toward the corner instead opened a gap at the seam's end.

    `band_smooth` ({'sigma', 'within', 'fade', 'ends': 'low' | 'high' | 'both'}, axial distances): at a blunt corner the
    margin rises almost across the axis, so its first points need very different turns within a tiny axial distance and
    the band, which takes the edge's turn at its own axial position, steps there (a column of compressed triangles up
    from the corner). The band's turn and radial change along the axis are then Gaussian-smoothed (`sigma`) within
    `within` of the chosen end(s), fading back to the exact profile over `fade`; pinned edge points (weight 0) count as
    not turning, and the edge itself keeps its exact landing. Real use: sigma .003 within .015, fade .015 (eye width
    .11) cut the band's turn step beside the canthus from about 13 to 4 degrees per .001 of axis; sigma .006 folded more.

    Returns the closed `positions`, each point's full `turn` (radians, right-handed about the axis) and `radial` change,
    and the edge's own values: build the in-betweens as one roll to this pose (`path_positions` with the same pivot and
    axis and one pace for every point) and carry attachments with `hinge_carry`.
    """
    P = np.asarray(positions, float)
    if P.ndim != 2 or P.shape[1:] != (3,) or not len(P) or not np.isfinite(P).all():
        raise ValueError("Finite positions are required")
    idx = np.asarray(edge)
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or len(idx) < 2
        or len(np.unique(idx)) != len(idx)
        or idx.min() < 0
        or idx.max() >= len(P)
    ):
        raise ValueError(
            "At least two distinct edge indices of the supplied points are required"
        )
    L = np.asarray(landing, float)
    if L.ndim != 2 or L.shape[1:] != (3,) or len(L) < 2 or not np.isfinite(L).all():
        raise ValueError("At least two finite landing points are required")
    if not np.isfinite(outside):
        raise ValueError("The outside margin must be finite")
    w = np.zeros(len(P)) if weights is None else np.asarray(weights, float)
    if weights is None:
        w[idx] = 1.0
    if (
        w.shape != (len(P),)
        or not np.isfinite(w).all()
        or (w < 0).any()
        or (w > 1).any()
    ):
        raise ValueError("Weights must be one value in [0, 1] per point")
    frame = _hinge_frame(pivot, axis, np.r_[P[idx], L])
    s, rho, th = _hinge_coordinates(P, frame)
    sl, rl, tl = _hinge_coordinates(L, frame)
    _off_axis(rl, "A landing point")
    _off_axis(rho[idx], "An edge point")
    o = np.argsort(sl, kind="stable")
    sl, rl, tl = sl[o], rl[o], np.unwrap(tl[o])
    se, re, te = s[idx], rho[idx], th[idx]
    edge_turn = _wrap(np.interp(se, sl, tl) - te)
    edge_radial = np.interp(se, sl, rl) + float(outside) - re
    if np.any(np.abs(edge_turn) > np.pi - 1e-6):
        raise ValueError("An edge point would turn half way round; move the pivot")
    beyond = int(np.count_nonzero((se < sl[0] - 1e-12) | (se > sl[-1] + 1e-12)))
    oe = np.argsort(se, kind="stable")
    band_turn, band_radial = (
        np.interp(s, se[oe], edge_turn[oe]),
        np.interp(s, se[oe], edge_radial[oe]),
    )
    smoothing = None
    if band_smooth:
        band_turn, band_radial, smoothing = _smooth_band(
            s,
            se[oe],
            edge_turn[oe] * (w[idx][oe] > 0),
            edge_radial[oe] * (w[idx][oe] > 0),
            band_turn,
            band_radial,
            band_smooth,
        )
    turn = w * band_turn
    radial = w * band_radial
    turn[idx] = w[idx] * edge_turn
    radial[idx] = w[idx] * edge_radial
    moved = w > 0
    out = P.copy()
    out[moved] = _hinge_place(
        s[moved], rho[moved] + radial[moved], th[moved] + turn[moved], frame
    )
    widths = np.broadcast_to(np.asarray(corner_blend, float), (2,)).copy()
    if not np.isfinite(widths).all() or (widths < 0).any():
        raise ValueError("Corner blend widths must be finite and nonnegative")
    blended = None
    if rest is not None and widths.any():
        R = np.asarray(rest, float)
        if R.shape != P.shape or not np.isfinite(R).all():
            raise ValueError("The rest needs one finite position per point")
        from_rest = hinge_landing(
            R, idx, L, pivot, axis, weights=w, outside=outside, band_smooth=band_smooth
        )["positions"]
        ramp = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
        low, high = float(se.min()), float(se.max())
        keep = np.ones(len(P))
        if widths[0]:
            keep = keep * ramp((s - low) / widths[0])
        if widths[1]:
            keep = keep * ramp((high - s) / widths[1])
        plain = out.copy()
        out[moved] = from_rest[moved] + keep[moved, None] * (
            plain[moved] - from_rest[moved]
        )
        _, r1, t1 = _hinge_coordinates(out, frame)
        turn, radial = (
            np.where(moved, _wrap(t1 - th), 0.0),
            np.where(moved, r1 - rho, 0.0),
        )
        blended = {
            "widths": widths.tolist(),
            "largest_change": float(np.linalg.norm(out - plain, axis=1).max()),
        }
    landed = idx[w[idx] >= 1]
    gap = _polyline_distance(out[landed], L[o]) if len(landed) else np.zeros(0)
    metrics = {
        "points": int(len(P)),
        "edge_points": int(len(idx)),
        "moved_points": int(moved.sum()),
        "edge_points_beyond_landing_range": beyond,
        "edge_turn_degrees_min": float(np.degrees(edge_turn.min())),
        "edge_turn_degrees_max": float(np.degrees(edge_turn.max())),
        "edge_radial_min": float(edge_radial.min()),
        "edge_radial_max": float(edge_radial.max()),
        "landed_gap_to_landing_line_max": float(gap.max()) if len(gap) else None,
        "landed_gap_to_landing_line_median": float(np.median(gap))
        if len(gap)
        else None,
    }
    if blended:
        metrics["corner_blend"] = blended
    if smoothing:
        metrics["band_smooth"] = smoothing
    return {
        "positions": out,
        "turn": turn,
        "radial": radial,
        "edge_turn": edge_turn,
        "edge_radial": edge_radial,
        "public_metrics": metrics,
        "objective": "Each edge point turned about the hinge onto the landing curve's angle and distance (plus the "
        "outside margin) at its own axial position; every point takes its weight times the edge values "
        "at its axial position",
        "limits": "The landing curve, hinge, outside margin and band weights are construction choices; the landed "
        "gap is measured to the landing polyline, not against a surface. Build the in-betweens as one roll "
        "and check clearance against the real obstacle. No guide or appearance qualification.",
    }


def hinge_carry(
    attached, host_reference, host_end, pivot, axis, *, fraction=1.0, host_index=None
):
    """Carry attached material rigidly with the hinge motion of the host points it sits on.

    Lashes on a lid margin, a marking or a seam on a moving part: each attached point takes the turn, radial and axial
    change (`hinge_change`) of its host point (`host_index`, default its nearest host point in the reference pose) and
    applies them to its own hinge coordinates. At fraction f it turns by f times the turn about the axis, moves out by f
    times the radial change and along the axis by f times the axial change, so it keeps its seat on the host through the
    motion instead of following separately stored shapes. `fraction` is one number or one value per phase: the same
    fraction the host's in-betweens use (for a one-rate hinge, the geometric phase).

    The per-point `turn`, `radial` and `axial` are what a native rig needs: with s and r the point's axial and radial
    parts about the axis, P(f) = pivot + (s + f axial) axis + R(axis, f turn) r (|r| + f radial) / |r|, R a right-handed
    rotation (Blender's Vector Rotate node, axis-angle type, turns right-handed).
    """
    A = np.asarray(attached, float)
    if A.ndim != 2 or A.shape[1:] != (3,) or not len(A) or not np.isfinite(A).all():
        raise ValueError("Finite attached positions are required")
    host_rest, host_final = _pair(host_reference, host_end)
    if host_index is None:
        from scipy.spatial import cKDTree

        _, j = cKDTree(host_rest).query(A)
    else:
        j = np.asarray(host_index)
        if (
            j.shape != (len(A),)
            or j.dtype.kind not in "iu"
            or j.min() < 0
            or j.max() >= len(host_rest)
        ):
            raise ValueError("One host index per attached point is required")
    f = np.asarray(fraction, float)
    single = f.ndim == 0
    f = np.atleast_1d(f)
    if f.ndim != 1 or not np.isfinite(f).all():
        raise ValueError("The fraction must be one finite number or one per phase")
    change = hinge_change(host_rest, host_final, pivot, axis)
    frame = _hinge_frame(pivot, axis, host_rest)
    turn, radial, axial = change["turn"][j], change["radial"][j], change["axial"][j]
    s, rho, th = _hinge_coordinates(A, frame)
    _off_axis(rho, "An attached point")
    out = _hinge_place(
        s[None] + f[:, None] * axial[None],
        rho[None] + f[:, None] * radial[None],
        th[None] + f[:, None] * turn[None],
        frame,
    )
    seat0 = np.linalg.norm(A - host_rest[j], axis=1)
    carried = _hinge_place(s + axial, rho + radial, th + turn, frame)
    seat1 = np.linalg.norm(carried - host_final[j], axis=1)
    metrics = {
        "attached_points": int(len(A)),
        "host_points_used": int(len(np.unique(j))),
        "seat_distance_max": float(seat0.max()),
        "seat_distance_change_max": float(np.abs(seat1 - seat0).max()),
        "turn_degrees_min": float(np.degrees(turn.min())),
        "turn_degrees_max": float(np.degrees(turn.max())),
    }
    return {
        "positions": out[0] if single else out,
        "turn": turn,
        "radial": radial,
        "axial": axial,
        "host_index": j,
        "public_metrics": metrics,
        "objective": "Each attached point moved by the fraction of its host point's turn about the hinge, change of "
        "distance from it and slide along it",
        "limits": "Rigid only as far as neighbouring host points turn alike; the seat change measures how far an "
        "attached point leaves its host by the end pose. The host motion must itself be a roll about the "
        "same hinge at the same fraction. No contact or appearance qualification.",
    }
def lift_orthographic(front_xz, profile_yz, *, vertical_weight=(1.0, 1.0)):
    """Least-squares world displacement from two calibrated orthogonal measurements."""
    import numpy as np

    front, side = np.asarray(front_xz), np.asarray(profile_yz)
    weights = np.asarray(vertical_weight, float)
    if (
        front.shape != side.shape
        or front.shape[-1] != 2
        or weights.shape != (2,)
        or np.any(weights < 0)
        or weights.sum() <= 0
    ):
        raise ValueError(
            "Expected paired orthographic samples and nonnegative vertical weights"
        )
    return np.stack(
        (
            front[..., 0],
            side[..., 0],
            (weights[0] * front[..., 1] + weights[1] * side[..., 1]) / weights.sum(),
        ),
        axis=-1,
    )


def roll_on_globe(points, target, center, radius, depth_slack):
    """Transport the front lid surface in X/Z at its current radial clearance.

    A profile measurement can add anterior clearance. Near the cornea it may
    withdraw by at most the declared depth slack.
    """
    current = np.asarray(points) - center
    moved = np.asarray(target) - center
    radial2 = np.sum(current**2, axis=-1)
    depth2 = radial2 - moved[..., 0] ** 2 - moved[..., 2] ** 2
    depth = -np.sqrt(np.maximum(depth2, 0))
    weight = np.clip((-current[..., 1] / radius - 0.12) / 0.48, 0, 1)
    extent = np.sqrt(current[..., 0] ** 2 + current[..., 2] ** 2)
    weight *= np.clip((1.35 - extent / radius) / 0.42, 0, 1)
    weight = weight * weight * (3 - 2 * weight)
    out = np.array(target, copy=True)
    out[..., 1] += weight * (
        np.minimum(moved[..., 1], depth + depth_slack) - moved[..., 1]
    )
    return out
