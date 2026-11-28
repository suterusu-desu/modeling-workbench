"""Transport the measured open aperture and its posterior lining in one orbital chart."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, distance_transform_edt
from .skin_transfer import cast, EmbreeScene, TriangleMesh
from .fitting.guide_synthesis import pose_change


def _depth(points, triangles, x, z):
    """Sample a registered frontal depth chart, retaining the aperture as missing data."""
    scene = EmbreeScene()
    mesh = TriangleMesh(scene, points.astype("f4"), triangles.astype("i4"))
    xx, zz = np.meshgrid(x, z)
    origin = np.c_[
        xx.ravel(),
        np.full(xx.size, points[:, 1].min() - np.ptp(points[:, 1])),
        zz.ravel(),
    ]
    face, _, depth = cast(scene, origin, np.broadcast_to([0, 1, 0], origin.shape))
    result = origin[:, 1] + depth
    result[face < 0] = np.nan
    return result.reshape(xx.shape)


def _filled(field):
    missing = ~np.isfinite(field)
    if missing.all():
        raise ValueError("Missing orbital surface")
    return field[
        tuple(
            distance_transform_edt(missing, return_distances=False, return_indices=True)
        )
    ]


def _smoothstep(value):
    t = np.clip(value, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def transport(
    points,
    outer_triangles,
    closed,
    closed_triangles,
    seams,
    margins,
    protected,
    *,
    grid=160,
):
    """A columnwise, ordered warp of the visible shell and lining using the registered lash root.

    Transfer measured change of depth in stationary-support coordinates outside the core and
    actual closed-source depth at the lash. Preserve each layer's neutral depth offset.
    """
    out = points.copy()
    weights = np.zeros(len(points))
    receipts = {}
    for side, edges in margins.items():
        upper, lower = (points[np.asarray(edges[k])] for k in ("upper", "lower"))
        x0, x1 = seams[side][[0, -1], 0]
        width = x1 - x0
        cell = 2 * width / grid
        mid = (np.median(upper[:, 2]) + np.median(lower[:, 2])) / 2
        window = (x0 - width / 2, x1 + width / 2, mid - width, mid + width)
        xs = window[0] + (np.arange(grid) + 0.5) * cell
        zs = window[2] + (np.arange(grid) + 0.5) * cell
        xx, zz = np.meshgrid(xs, zs)
        # Interior rays through the open eye otherwise see the back of the skull.
        # Restrict the depth donor to anterior tissue connected to this orbital depth range.
        cutoff = max(upper[:, 1].max(), lower[:, 1].max()) + width / 2
        local = points[outer_triangles][:, :, 1].max(1) < cutoff
        old = _depth(points, outer_triangles[local], xs, zs)
        new = _depth(closed, closed_triangles, xs, zs)
        stable = (
            (xx < x0 - width / 4)
            | (xx > x1 + width / 4)
            | (abs(zz - mid) > width * 0.55)
        ) & np.isfinite(old + new)
        signal = pose_change(old[None], new[None], stable, window=window, cell=cell)

        def sample(field, x, z):
            return RegularGridInterpolator(
                (zs, xs), field, bounds_error=False, fill_value=None
            )(np.c_[z, x])

        def curve(row, x):
            order = np.argsort(row[:, 0])
            return np.interp(x, row[order, 0], row[order, 2])

        x, y, z = points.T
        top, bottom = curve(upper, x), curve(lower, x)
        seam = np.interp(x, seams[side][:, 0], gaussian_filter1d(seams[side][:, 1], 2))
        middle = (top + bottom) / 2
        half = np.maximum((top - bottom) / 2, cell / 5)
        top, bottom = middle + half, middle - half
        # A subpixel wet margin leaves distinct surface coordinates for the two rows.
        half_closed = np.minimum(half, cell / 10)
        high = np.maximum(top, seam + half_closed) + width * 0.38
        low = np.minimum(bottom, seam - half_closed) - width * 0.38
        upper_zone = np.clip((high - z) / (high - top), 0, 1)
        lower_zone = np.clip((z - low) / (bottom - low), 0, 1)
        inside = np.clip((z - bottom) / (top - bottom), 0, 1)
        interior = seam + (2 * inside - 1) * half_closed
        dz = np.where(
            z >= top,
            upper_zone * (seam + half_closed - top),
            np.where(
                z <= bottom, lower_zone * (seam - half_closed - bottom), interior - z
            ),
        )
        lateral = 1 - _smoothstep(np.maximum(x0 - x, x - x1) / (width * 0.34))
        anterior = 1 - _smoothstep(
            (y - max(upper[:, 1].max(), lower[:, 1].max())) / (width * 0.55)
        )
        support = anterior * lateral
        support[protected] = 0
        znew = z + dz * support
        blend = np.minimum(upper_zone, lower_zone) * support
        ids = np.flatnonzero(blend > 0)
        # Only query the bounded orbital chart, where the receiver is on the anterior side.
        past = gaussian_filter(_filled(old), 1.5)
        target = gaussian_filter(_filled(new), 0.9)
        aligned = gaussian_filter(_filled(signal["pose_consensus"]), 0.9)
        at_core = _smoothstep(blend[ids])
        ty = at_core * sample(target, x[ids], znew[ids]) + (1 - at_core) * sample(
            aligned, x[ids], znew[ids]
        )
        old_front = sample(past, x[ids], z[ids])
        thickness = np.clip(y[ids] - old_front, 0, width * 0.12)
        offset = ty + thickness - y[ids]
        out[ids, 1] = y[ids] + blend[ids] * offset
        out[ids, 2] = znew[ids]
        weights = np.maximum(weights, blend)
        receipts[side] = dict(
            synthesis=signal["public_metrics"],
            cell=float(cell),
            active=len(ids),
            upper=edges["upper"],
            lower=edges["lower"],
        )
    return out, weights, receipts


def seat_margin(points, neutral, rest, quads, exterior, seams, margins, support):
    """Seat the four inner lid rows behind a continuous, ordered material margin."""
    from .cage_fit import aperture_rings, boundary_loops, rim_coordinates
    from .aperture_chart import unfold

    x = points.copy()
    edges, count = np.unique(
        np.sort(np.c_[quads.ravel(), np.roll(quads, -1, axis=1).ravel()], axis=1),
        axis=0,
        return_counts=True,
    )
    rings = []
    pins = []
    for loop in boundary_loops(edges[count == 1]):
        if rest[loop, 2].mean() <= 0:
            continue
        layers = np.asarray(aperture_rings(loop, quads, 4))[::-1]
        rim = layers[0]
        side = "L" if rest[rim, 0].mean() > 0 else "R"
        measured = seams[side]
        sx, sz = measured.T
        sz = gaussian_filter1d(sz, 3)
        span = np.ptp(sx)
        gap = span / 640 * np.sin(np.linspace(0, np.pi, len(sx)))
        ids, coords = rim_coordinates(
            rim, rest, (np.c_[sx, sz + gap], np.c_[sx, sz - gap])
        )
        x[ids[:, None], [0, 2]] = coords
        pins.extend(ids)
        rings.append(layers)
    locked = np.unique(np.r_[np.asarray(pins), np.flatnonzero(support == 0)])
    patch = exterior & (support[quads].max(1) > 0)
    x, audit = unfold(
        x,
        quads,
        np.flatnonzero(patch),
        pins=(locked, x[locked][:, [0, 2]]),
        iterations=140,
    )
    x[support == 0] = neutral[support == 0]
    for layers in rings:
        rim = layers[0]
        # Continue each material column in depth. The posterior offset follows the
        # original unfolded lining instead of tracing back over the closed surface.
        distance = np.linalg.norm(np.diff(neutral[layers], axis=0), axis=2).cumsum(0)
        for k, inner in enumerate(layers[1:]):
            x[inner] = x[rim]
            x[inner, 1] += distance[k]
    return x, audit


def registered_depth_residual(
    points, triangles, exterior, source, source_triangles, region, protected
):
    """Test the residual on a measured orbital core using the same depth change for all its material layers."""
    from scipy.spatial import cKDTree

    rough = np.unique(
        np.sort(
            triangles[region[triangles].all(1)][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2),
            axis=1,
        ),
        axis=0,
    )
    edge = np.median(np.linalg.norm(points[rough[:, 0]] - points[rough[:, 1]], axis=1))
    distance = cKDTree(points[region]).query(points)[0]
    strength = 1 - _smoothstep(distance / (6 * edge))
    strength[protected] = 0
    ids = np.flatnonzero(strength > 0)
    origin = points[ids].copy()
    origin[:, 1] = min(source[:, 1].min(), points[:, 1].min()) - np.ptp(points[:, 1])
    direction = np.broadcast_to([0, 1, 0], origin.shape)

    def depth(v, t):
        scene = EmbreeScene()
        mesh = TriangleMesh(scene, v.astype("f4"), t.astype("i4"))
        return cast(scene, origin, direction)

    h, _, d0 = depth(points, triangles[exterior])
    k, _, d1 = depth(source, source_triangles)
    # An open material slit can expose a remote second surface through the core.
    local = (
        (h >= 0)
        & (k >= 0)
        & (abs(origin[:, 1] + d0 - points[ids, 1]) < np.ptp(points[region, 1]))
    )
    idx = ids[local]
    out = points.copy()
    out[idx, 1] += strength[idx] * (d1[local] - d0[local])
    return out
