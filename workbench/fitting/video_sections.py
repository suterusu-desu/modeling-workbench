"""Fit a smooth orbital displacement from video sections in two orthographic views."""

import numpy as np
from scipy.interpolate import RBFInterpolator, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from .motion_paths import lift_orthographic
from ..video_motion import sample_flow


def fit_path(
    baseline, phases, rows, front, side, tissue, cameras, mm, *, frontal_flow=None
):
    """Use the two videos' material motion on the rim and surrounding brow tissue.

    The front margin's progress is measured independently along its width. Its
    endpoints come from the native cage. The profile determines departure in
    depth from the endpoint chord. A common smooth spatial map carries both
    sheets of lid tissue and fades into stationary skin.
    """
    phases = np.asarray(phases)
    knots = front["phases"]
    if not all(np.array_equal(x["phases"], knots) for x in (side, tissue)):
        raise ValueError("Views must share measured closure stations")
    if len(baseline) != len(phases) or not np.all(np.diff(phases) > 0):
        raise ValueError("Invalid baseline path")
    neutral, closed = baseline[[0, -1]]
    result = baseline.copy()
    for name, row in rows.items():
        upper = np.asarray(row["upper"])
        lower = np.asarray(row["lower"])
        mirror = 1 if name == "L" else -1

        def ordered(edge):
            return edge if mirror > 0 else edge[::-1]

        up = ordered(upper)
        low = ordered(lower)
        width = np.ptp(neutral[low, 0])
        center = neutral[up].mean(0)
        rest = neutral - center
        proj = rest[:, [0, 2]] / width
        region = (
            (abs(proj[:, 0]) < 1.8)
            & (abs(proj[:, 1]) < 1.65)
            & (abs(rest[:, 1]) < 1.4 * width)
        )
        ids = np.flatnonzero(region)

        def warp_weight(u):
            t = np.clip(u, 0, 1)
            return t * t * (3 - 2 * t)

        outer = (
            warp_weight((1.8 - abs(proj[ids, 0])) / 0.55)
            * warp_weight((1.65 - abs(proj[ids, 1])) / 0.55)
            * warp_weight((1.4 - abs(rest[ids, 1]) / width) / 0.50)
        )
        stations = np.linspace(0.09, 0.91, 11)
        margin = up[np.rint(stations * (len(up) - 1)).astype(int)]
        lower_samples = low[np.rint(stations * (len(low) - 1)).astype(int)]
        t = (neutral[margin, 0] - neutral[up[0], 0]) / (
            neutral[up[-1], 0] - neutral[up[0], 0]
        )
        curve = front["curves"][:, 0]
        profile_scale, profile_offset = cameras["profile"]
        profile_pixels = (
            neutral[margin][:, [1, 2]] * [profile_scale, -profile_scale]
            + profile_offset
        )
        # The profile sees the nearer eye. Reflect that depth observation for the far eye.
        path = (
            np.stack(
                [
                    sample_flow(field, profile_pixels - side["roi"][:2])
                    for field in side["flow"]
                ]
            )
            / profile_scale
        )
        residual_profile = path - knots[:, None, None] * path[-1]
        fscale, foff = cameras["front"]
        frontal_flow = tissue if frontal_flow is None else frontal_flow
        front_pixels = neutral[margin][:, [0, 2]] * [fscale, -fscale] + foff
        lateral = (
            np.stack(
                [
                    sample_flow(flow, front_pixels - frontal_flow["roi"][:2])[:, 0]
                    for flow in frontal_flow["flow"]
                ]
            )
            / fscale
        )
        lateral = PchipInterpolator(
            knots, lateral - knots[:, None] * lateral[-1], axis=0
        )(phases)
        # Low-frequency coupling is sampled from the natural take separately from the crisp margin.
        brow = np.array(
            [[x, z] for z in [-0.52, 0.52, 0.82] for x in np.linspace(-0.82, 0.82, 7)]
            + [[-0.82, 0], [0.82, 0]]
        )
        brow_world = brow * width + center[[0, 2]]
        mirrored = brow_world.copy()
        if mirror < 0:
            mirrored[:, 0] = neutral[rows["L"]["upper"], 0].mean() - (
                brow_world[:, 0] - center[0]
            )
        pixels = mirrored * [fscale, -fscale] + foff
        dense = np.stack(
            [sample_flow(field, pixels - tissue["roi"][:2]) for field in tissue["flow"]]
        )
        dense *= np.array([mirror, -1]) / fscale
        # Limit periorbital tissue travel using the physical scale of the registered head.
        dense *= np.minimum(
            1, (1 / mm) / np.maximum(np.linalg.norm(dense, axis=2), 1e-12)
        )[:, :, None]
        section = np.stack(
            [np.interp(t, np.linspace(0, 1, curve.shape[1]), q) for q in curve]
        )
        progress = np.clip(
            (section - section[0]) / np.maximum(section[-1] - section[0], 1), 0, 1
        )
        progress = gaussian_filter1d(progress, 1, axis=1)
        progress[0] = 0
        progress[-1] = 1
        upper_table = PchipInterpolator(knots, progress, axis=0)(phases)
        profile_table = PchipInterpolator(knots, residual_profile, axis=0)(phases)
        brow_table = PchipInterpolator(knots, dense, axis=0)(phases)
        # Canthi are stationary point constraints within a C2 field.
        sites = np.vstack([proj[margin], proj[lower_samples], proj[low[[0, -1]]], brow])
        for i, h in enumerate(phases):
            if i == 0:
                continue
            base = baseline[i]
            target = neutral[margin] + upper_table[i, :, None] * (
                closed[margin] - neutral[margin]
            )
            front_delta = target[:, [0, 2]] - base[margin][:, [0, 2]]
            front_delta[:, 0] += lateral[i]
            depth = (
                (1 - h) * neutral[margin, 1]
                + h * closed[margin, 1]
                + profile_table[i, :, 0]
            )
            profile_z = (
                (1 - h) * neutral[margin, 2]
                + h * closed[margin, 2]
                - profile_table[i, :, 1]
            )
            profile_delta = np.column_stack(
                [depth - base[margin, 1], profile_z - base[margin, 2]]
            )
            upper_delta = lift_orthographic(
                front_delta, profile_delta, vertical_weight=(4.0, 1.0)
            )
            # Excess motion in a poorly resolved profile projection cannot drive the eye through the globe.
            upper_delta *= np.minimum(
                1, (1.5 / mm) / np.maximum(1e-12, np.linalg.norm(upper_delta, axis=1))
            )[:, None]
            brow_delta = np.zeros((len(brow), 3))
            brow_delta[:, [0, 2]] = brow_table[i]
            lower_delta = np.zeros((len(lower_samples), 3))
            lower_delta[:, 0] = (
                np.interp(stations, np.linspace(0, 1, 7), brow_table[i, :7, 0]) * 0.45
            )
            values = np.vstack([upper_delta, lower_delta, np.zeros((2, 3)), brow_delta])
            field = RBFInterpolator(
                sites, values, kernel="thin_plate_spline", smoothing=0.002
            )
            result[i, ids] += field(proj[ids]) * outer[:, None]
            result[i, low[[0, -1]]] = neutral[low[[0, -1]]]
    return result
