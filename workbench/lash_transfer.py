"""Measured skin and shaft ownership in a registered frontal eyelash strip."""

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    label,
    gaussian_filter1d,
    maximum_filter1d,
)
from scipy.signal import find_peaks
from .skin_transfer import EmbreeScene, TriangleMesh, cast
from .facial_hair import split_luminance
from .fitting.orbital_support import frontal_chart


def measure(points, faces, uv, albedo, seam, *, cell):
    """Recover a conservative fused-fringe footprint and individual tip/root samples."""
    sx, sz = np.asarray(seam).T
    width = np.ptp(sx)
    x = np.arange(sx[0] - width * 0.24, sx[-1] + width * 0.24, cell)
    z = np.arange(sz.min() - width * 0.38, sz.max() + width * 0.20, cell)
    xyz, rgb = frontal_chart(points, faces, uv, albedo, x, z)
    if not np.isfinite(xyz).all():
        raise ValueError("Incomplete orbital donor chart")
    gray = rgb @ [0.2126, 0.7152, 0.0722]
    root = np.interp(x, sx, sz)
    dz = z[:, None] - root
    near = (abs(dz) < width * 0.14) & (x[None, :] > sx[0]) & (x[None, :] < sx[-1])
    cutoff = split_luminance(gray[near])
    dark = (gray < cutoff) & (dz < width * 0.05) & (dz > -width * 0.26)

    # Use the actual tissue above/below the shafts to estimate local anterior relief.
    def sample(field, at):
        return np.array(
            [np.interp(v, z, col) for v, col in zip(at, field.T, strict=True)]
        )

    dep = xyz[:, :, 1]
    low, high = root - width * 0.24, root + width * 0.09
    a, b = sample(dep, low), sample(dep, high)
    envelope = a + (b - a) * np.clip((z[:, None] - low) / (high - low), 0, 1)
    relief = envelope - dep
    grad = np.abs(np.gradient(dep, cell, axis=0))
    # A true overhang gives a front, an exit, and an underlying skin hit.
    # Retrace to that physical donor when available, including bright shaft tips.
    scene = EmbreeScene()
    _geom = TriangleMesh(scene, points.astype("f4"), faces.astype("i4"))
    rays = xyz.reshape(-1, 3).copy()
    front = rays[:, 1].copy()
    deeper = np.full(len(front), np.nan)
    active = np.arange(len(rays))
    normal = np.cross(
        points[faces[:, 1]] - points[faces[:, 0]],
        points[faces[:, 2]] - points[faces[:, 0]],
    )
    for _ in range(12):
        if not len(active):
            break
        rays[active, 1] += cell * 0.075
        h, bc, d = cast(
            scene, rays[active], np.broadcast_to([0, 1, 0], (len(active), 3))
        )
        rays[active, 1] += d
        inside = (h >= 0) & (rays[active, 1] - front[active] < width * 0.32)
        entering = inside & (normal[h.clip(0), 1] < 0)
        deeper[active[entering]] = rays[active[entering], 1]
        active = active[inside]
    deeper = deeper.reshape(dep.shape)
    overhang = np.isfinite(deeper) & (dz < width * 0.05) & (dz > -width * 0.3)
    flank = (relief > cell) & (grad > 1) & (dz < width * 0.03) & (dz > -width * 0.25)
    side = (x >= sx.min() - width * 0.07) & (x <= sx.max() + width * 0.07)
    borrowed = binary_dilation(dark, iterations=max(1, round(width * 0.014 / cell)))
    strands = (side & (dark | (borrowed & flank))) | overhang
    lab, n = label(binary_closing(strands, iterations=1))
    roots = np.unique(lab[(abs(dz) < width * 0.04) & strands])
    owned = (lab != 0) & np.isin(lab, roots)
    if not owned.any():
        raise ValueError("No measured fringe attached to the closed seam")
    # Preserve shaft texture only for the independent geometry. Include a full
    # donor triangle/texture footprint at the boundary of a fused strand.
    footprint = binary_dilation(owned, iterations=max(1, round(width * 0.013 / cell)))
    shafts = overhang & (dz < 0)
    depth_index = (
        np.where(shafts, np.arange(len(z))[:, None], len(z)).min(0).clip(0, len(z) - 1)
    )
    length = root - z[depth_index]
    length[~shafts.any(0)] = 0
    ids, _ = find_peaks(
        gaussian_filter1d(length, 1),
        prominence=cell * 2,
        distance=max(2, width * 0.018 / cell),
    )
    ids = ids[length[ids] > width * 0.045]
    traces = []
    for ix in ids:
        iz = depth_index[ix]
        walk = float(ix)
        slope = 0.0
        track = []
        for row in range(iz, len(z)):
            predicted = np.clip(walk + slope, 0, len(x) - 1)
            changes = np.diff(np.r_[False, shafts[row], False].astype(int))
            left, right = (
                np.flatnonzero(changes == 1),
                np.flatnonzero(changes == -1) - 1,
            )
            spans = (right - left + 1) * cell
            # Continue along the individual shaft. At fused root sections,
            # extrapolate the last distinct centreline instead of switching fibers.
            choose = (
                (left <= predicted + 2)
                & (right >= predicted - 2)
                & (spans < width * 0.06)
            )
            if choose.any():
                mids = (left[choose] + right[choose]) / 2
                center = mids[np.argmin(abs(mids - predicted))]
                step = np.clip(center - walk, -2, 2)
                slope = 0.75 * slope + 0.25 * step
                walk = walk + step
            else:
                walk = predicted
            col = int(np.clip(round(walk), 0, len(x) - 1))
            track.append(xyz[row, col])
            if z[row] >= root[col]:
                break
        if len(track) > 3 and sx[0] <= track[-1][0] <= sx[-1]:
            traces.append(np.array(track[::-1]))
    if len(traces) < 3:
        raise ValueError("Insufficient resolved shaft tips")
    return dict(
        x=x,
        z=z,
        root=root,
        mask=footprint,
        xyz=xyz,
        color=rgb,
        deeper=deeper,
        traces=traces,
        cutoff=cutoff,
    )


def clean_coordinates(chart, coords):
    """Return undistorted neighboring donor patches for occluded skin samples only."""
    x, z, mask = chart["x"], chart["z"], chart["mask"]
    ij = (coords[:, [0, 2]] - [x[0], z[0]]) / [x[1] - x[0], z[1] - z[0]]
    inside = (ij >= 0).all(1) & (ij < np.array([len(x), len(z)]) - 1).all(1)
    col, row = np.rint(ij).astype(int).T
    replace = inside.copy()
    replace[inside] = mask[row[inside], col[inside]]
    result = coords.copy()
    if replace.any():
        # Reflect about the measured lower boundary, preserving native pixel spacing
        # as well as the skin's variations in all PBR channels.
        lower = np.where(mask, np.arange(len(z))[:, None], len(z)).min(0)
        boundary = maximum_filter1d(-lower.astype(float), size=3) * -1
        dy = ij[replace, 1] - boundary[col[replace]]
        rz = np.clip(boundary[col[replace]] - dy - 2, 0, len(z) - 1)
        result[replace, 2] = z[0] + rz * (z[1] - z[0])
        if mask[np.rint(rz).astype(int), col[replace]].any():
            raise ValueError("Replacement donor intersects lash footprint")
    return result, replace


def skin_hits(
    scene, origins, directions, hits, bary, charts, points, faces, uv, albedo
):
    """Resolve all PBR channels through the same skin hit, including occluded fused roots."""
    from .skin_transfer import lookup

    src, bc = hits.copy(), bary.copy()
    counts = dict(masked=0, underlying=0, adjacent=0)
    for ch in charts:
        substitute, mask = clean_coordinates(ch, origins)
        ids = np.flatnonzero(mask)
        if not len(ids):
            continue
        counts["masked"] += len(ids)
        h, b = src[ids], bc[ids]
        at = np.einsum("ij,ijk->ik", b, points[faces[h]])
        width = np.ptp(ch["x"]) / 1.48
        first = at[:, 1].copy()
        remaining = np.arange(len(ids))
        accepted = np.zeros(len(ids), bool)
        for _ in range(12):
            if not len(remaining):
                break
            at[remaining, 1] += (ch["x"][1] - ch["x"][0]) * 0.075
            nxt, w, dd = cast(scene, at[remaining], directions[ids[remaining]])
            at[remaining, 1] += dd
            close = (nxt >= 0) & (at[remaining, 1] - first[remaining] < width * 0.32)
            local = remaining[close]
            face = nxt[close]
            if not len(local):
                break
            tri = points[faces[face]]
            front = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1] < 0
            rgb = lookup(albedo, np.einsum("ij,ijk->ik", w[close], uv[faces[face]]))
            usable = front & (rgb @ [0.2126, 0.7152, 0.0722] > ch["cutoff"])
            ii = ids[local[usable]]
            src[ii], bc[ii] = face[usable], w[close][usable]
            accepted[local[usable]] = True
            remaining = local
        counts["underlying"] += int(accepted.sum())
        missing = ids[~accepted]
        counts["adjacent"] += len(missing)
        if len(missing):
            new, w, _ = cast(scene, substitute[missing], directions[missing])
            if (new < 0).any():
                raise ValueError("Adjacent skin donor is absent")
            src[missing], bc[missing] = new, w
    return src, bc, counts


def lash_faces(points, triangles, charts):
    """Identify measured fused fringe faces; retain skin returns behind each resolved overhang."""
    from scipy.interpolate import RegularGridInterpolator

    center = points[triangles].mean(1)
    selected = np.zeros(len(triangles), bool)
    for ch in charts:
        x, z = ch["x"], ch["z"]
        local = (
            (center[:, 0] >= x[0])
            & (center[:, 0] <= x[-1])
            & (center[:, 2] >= z[0])
            & (center[:, 2] <= z[-1])
        )
        ids = np.flatnonzero(local)
        rc = center[ids][:, [2, 0]]
        mask = (
            RegularGridInterpolator((z, x), ch["mask"].astype(float), method="nearest")(
                rc
            )
            > 0
        )
        front = RegularGridInterpolator((z, x), ch["xyz"][:, :, 1])(rc)
        back = RegularGridInterpolator((z, x), ch["deeper"], method="nearest")(rc)
        # On true multilayer rays the next forward-oriented surface is observed skin.
        # At fused roots only the visible shell has measured hair ownership.
        cell = x[1] - x[0]
        hair = np.where(
            np.isfinite(back),
            center[ids, 1] < back - cell,
            abs(center[ids, 1] - front) < 2 * cell,
        )
        selected[ids[mask & hair]] = True
    return selected


def tissue_return_mesh(chart, source, faces):
    """Recover occluded source triangles and bounded estimates at fused roots, with separate ownership."""
    from scipy.interpolate import LinearNDInterpolator

    x = chart["x"]
    mask = chart["mask"]
    xyz = chart["xyz"]
    rr, cc = np.nonzero(mask & np.isfinite(chart["deeper"]))
    scene = EmbreeScene()
    _mesh = TriangleMesh(scene, source.astype("f4"), faces.astype("i4"))
    origin = xyz[rr, cc].copy()
    cell = x[1] - x[0]
    origin[:, 1] = chart["deeper"][rr, cc] - cell * 0.1
    hit, _, distance = cast(scene, origin, np.broadcast_to([0, 1, 0], origin.shape))
    actual = (hit >= 0) & (distance < cell * 0.3)
    ids = np.unique(hit[actual])
    field = xyz.copy()
    underlying = np.zeros(mask.shape, bool)
    underlying[rr[actual], cc[actual]] = True
    field[:, :, 1][underlying] = chart["deeper"][underlying]
    valid = (~mask) | underlying
    missing = ~valid
    field[:, :, 1][missing] = LinearNDInterpolator(
        field[valid][:, [0, 2]], field[valid, 1]
    )(field[missing][:, [0, 2]])
    index = np.arange(mask.size).reshape(mask.shape)
    a = index[:-1, :-1]
    b = index[:-1, 1:]
    c = index[1:, 1:]
    d = index[1:, :-1]
    tri = np.concatenate(
        (
            np.stack([a, b, c], axis=-1).reshape(-1, 3),
            np.stack([a, c, d], axis=-1).reshape(-1, 3),
        )
    )
    inferred = tri[
        missing.ravel()[tri].any(1) & np.isfinite(field[:, :, 1]).ravel()[tri].all(1)
    ]
    return faces[ids], field.reshape(-1, 3), inferred


def upper_skin_chart(chart, receiver_margin, crease=None):
    """Measure a smooth skin-side upper boundary above fused shafts and register it to the live margin."""
    from scipy.ndimage import maximum_filter1d, gaussian_filter1d

    x, z = chart["x"], chart["z"]
    mask = chart["mask"]
    cell = x[1] - x[0]
    # Bridge short gaps between adjacent shafts at their common root, rather than
    # copying an individual shaft silhouette into the donor lookup.
    span = np.ptp(receiver_margin[:, 0])
    root = chart["root"]
    top = np.max(np.where(mask, z[:, None], -np.inf), axis=0)
    top = np.maximum(root, top)
    top = maximum_filter1d(top, size=max(3, round(span * 0.035 / cell)))
    top = (
        np.maximum(top, gaussian_filter1d(top, max(1, span * 0.025 / cell))) + 2 * cell
    )
    bottom = np.min(np.where(mask, z[:, None], np.inf), axis=0)
    bottom = np.minimum(root, bottom)
    # The inferior source strip is sampled beyond the furthest resolved tip.
    # Its smooth envelope avoids stamping the individual tips onto the skin.
    bottom = -maximum_filter1d(-bottom, size=max(3, round(span * 0.14 / cell)))
    bottom = (
        np.minimum(bottom, gaussian_filter1d(bottom, max(1, span * 0.065 / cell)))
        - 2 * cell
    )
    margin = np.interp(x, receiver_margin[:, 0], receiver_margin[:, 2])
    crease_depth = root if crease is None else np.interp(x, crease[:, 0], crease[:, 2])
    measured = gaussian_filter1d(crease_depth, max(1, span * 0.012 / cell))
    # Extend the seam displacement to zero outside the actual material edge.
    # The medial source crease then continues into its original canthal tissue.
    edge_distance = np.maximum(receiver_margin[0, 0] - x, x - receiver_margin[-1, 0])
    a = np.clip(1 - edge_distance / (0.28 * span), 0, 1)
    lateral = a * a * (3 - 2 * a)
    fibers = np.isfinite(chart["deeper"]) & (
        (root[None, :] - z[:, None]) > span * 0.045
    )
    column = maximum_filter1d(
        fibers.any(0).astype(float), size=max(3, round(span * 0.05 / cell))
    )
    fringe = gaussian_filter1d(column, max(1, span * 0.02 / cell))
    return dict(
        x=x,
        upper=top,
        lower=bottom,
        margin=margin,
        crease=measured,
        lateral=lateral,
        fringe=fringe,
        span=span,
    )


def upper_skin_origins(xyz, charts, upper=None):
    """Align only the exposed upper tissue on each side with the registered source skin boundary."""
    out = xyz.copy()
    for ch in charts:
        x, z = xyz[:, 0], xyz[:, 2]
        active = (x >= ch["x"][0]) & (x <= ch["x"][-1])
        margin = np.interp(x, ch["x"], ch["margin"])
        top = np.interp(x, ch["x"], ch["upper"])
        dz = z - margin
        span = ch["span"]
        fall = np.clip(1 - np.maximum(dz, 0) / (span * 0.48), 0, 1)
        lower = np.maximum(z, margin)
        mapped = lower + (top - margin) * fall * fall * (3 - 2 * fall)
        upper_z = np.maximum(mapped, top)
        if upper is None:
            out[active, 2] = upper_z[active]
            continue
        bottom = np.interp(x, ch["x"], ch["lower"])
        relative = z - margin
        lower_z = bottom - np.abs(z - bottom)
        lower_z = np.where(relative > 0, bottom - np.abs(margin - bottom), lower_z)
        blend = np.clip((np.asarray(upper, dtype=float) - .32) / .36, 0, 1)
        blend = blend * blend * (3 - 2 * blend)
        sampled = lower_z + blend * (upper_z - lower_z)
        shift = np.interp(x, ch["x"], ch["crease"]) - margin
        local = np.clip(1 - abs(relative) / (span * 0.5), 0, 1)
        direct = z + shift * local * local * (3 - 2 * local)
        fringe = np.interp(x, ch["x"], ch["fringe"])
        lateral = np.interp(x, ch["x"], ch["lateral"])
        boundary = np.clip(np.minimum(x-ch["x"][0], ch["x"][-1]-x) / (.12 * span), 0, 1)
        lateral *= boundary * boundary * (3 - 2 * boundary)
        out[active, 2] = (z + lateral * (direct + fringe * (sampled - direct) - z))[
            active
        ]
    return out


def upper_material(neutral, margins):
    """Upper eyelid ownership in the neutral material chart, with a continuous lateral transition."""
    out = np.zeros(len(neutral))
    for rows in margins.values():
        up, lo = [np.asarray(rows[k]) for k in ("upper", "lower")]
        x = neutral[:, 0]
        z = neutral[:, 2]
        a = np.interp(x, neutral[up, 0], neutral[up, 2])
        b = np.interp(x, neutral[lo, 0], neutral[lo, 2])
        height = np.max(a - b)
        mid = (a + b) / 2
        fraction = np.clip(0.5 + (z - mid) / np.maximum(a - b, height * 0.22), 0, 1)
        same = x * neutral[up, 0].mean() > 0
        out[same] = fraction[same] ** 2 * (3 - 2 * fraction[same])
        out[lo[1:-1]] = 0
        out[up[1:-1]] = 1
    return out
