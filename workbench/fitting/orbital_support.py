"""Measure local scan registration from repeatable skin texture on stationary orbital support."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import correlate, convolve
from .registration import _rigid
from ..skin_transfer import cast, lookup, EmbreeScene, TriangleMesh


def frontal_chart(points, faces, uv, albedo, x, z):
    """Sample the first visible donor surface in a shared orthographic frame."""
    xx, zz = np.meshgrid(x, z)
    origins = np.c_[
        xx.ravel(),
        np.full(xx.size, points[:, 1].min() - np.ptp(points[:, 1])),
        zz.ravel(),
    ]
    scene = EmbreeScene()
    _mesh = TriangleMesh(scene, points.astype("f4"), faces.astype("i4"))
    hit, bary, distance = cast(
        scene, origins, np.broadcast_to([0, 1, 0], origins.shape)
    )
    xyz = origins.copy()
    xyz[:, 1] += distance
    rgb = lookup(albedo, np.einsum("ij,ijk->ik", bary, uv[faces[hit.clip(0)]]))
    xyz[hit < 0] = np.nan
    rgb[hit < 0] = 0
    return xyz.reshape(*xx.shape, 3), rgb.reshape(*xx.shape, 3)


def _peak(template, image, point, search):
    """Normalized cross-correlation with a flat-patch rejection."""
    r = len(template) // 2
    y, x = point
    lo = np.maximum([y - search - r, x - search - r], 0)
    hi = np.minimum([y + search + r + 1, x + search + r + 1], image.shape)
    block = image[lo[0] : hi[0], lo[1] : hi[1]]
    template = template - template.mean()
    power = (template**2).sum()
    if power <= 1.0e-9 or min(block.shape) < len(template):
        return point, -1.0
    box = np.ones(template.shape)
    sums = convolve(block, box, mode="valid", method="fft")
    var = convolve(block**2, box, mode="valid", method="fft") - sums**2 / box.size
    corr = correlate(block, template, mode="valid", method="fft") / np.sqrt(
        np.maximum(var * power, 1.0e-12)
    )
    index = np.unravel_index(corr.argmax(), corr.shape)
    return lo + r + index, float(corr[index])


def stationary_matches(
    neutral, closed, support, *, radius, search, stride, min_score=0.65
):
    """Mutual high-pass texture matches with complete patches on stationary tissue."""
    from scipy.ndimage import minimum_filter

    n, c = [v @ [0.2126, 0.7152, 0.0722] for v in (neutral, closed)]
    n, c = [v - gaussian_filter(v, radius / 2) for v in (n, c)]
    safe = minimum_filter(
        np.asarray(support, np.uint8), 2 * radius + 1, mode="constant"
    ).astype(bool)
    pairs = []

    def patch(img, y, x):
        return img[y - radius : y + radius + 1, x - radius : x + radius + 1]

    for y in range(radius, len(n) - radius, stride):
        for x in range(radius, n.shape[1] - radius, stride):
            if not safe[y, x]:
                continue
            target, score = _peak(patch(n, y, x), c, [y, x], search)
            if score < min_score or not safe[tuple(target)]:
                continue
            back, reverse = _peak(patch(c, *target), n, target, search)
            if (
                min(reverse, score) >= min_score
                and np.linalg.norm(back - [y, x]) <= 1.5
            ):
                pairs.append((y, x, *target, min(score, reverse)))
    return np.asarray(pairs, float).reshape(-1, 5)


def stationary_rigid(neutral, closed, *, tolerance, holdout):
    """Rigid, fixed-scale RANSAC on measured correspondences with untouched validation points."""
    n, c = np.asarray(neutral), np.asarray(closed)
    holdout = np.asarray(holdout, bool)
    if (
        n.shape != c.shape
        or n.ndim != 2
        or n.shape[1] != 3
        or not np.isfinite([n, c]).all()
    ):
        raise ValueError("Expected finite paired XYZ")
    train = np.flatnonzero(~holdout)
    if len(train) < 6 or holdout.sum() < 3:
        raise ValueError("Insufficient independent stationary support")
    best = np.zeros(len(n), bool)
    rng = np.random.default_rng(0)
    for _ in range(384):
        sample = rng.choice(train, 3, replace=False)
        if np.linalg.matrix_rank(c[sample] - c[sample].mean(0)) < 2:
            continue
        R, t = _rigid(c[sample], n[sample])
        good = (~holdout) & (np.linalg.norm(c @ R.T + t - n, axis=1) <= tolerance)
        if good.sum() > best.sum():
            best = good
    if best.sum() < 6 or np.linalg.matrix_rank(c[best] - c[best].mean(0)) < 2:
        raise ValueError(
            "Stationary correspondences do not constrain a rigid transform"
        )
    R, t = _rigid(c[best], n[best])
    return R, t, best, np.linalg.norm(c @ R.T + t - n, axis=1)


def aligned_endpoint(closed, neutral, weight, margins, transforms):
    """Carry the measured closure into each stable orbit and pin its material canthi.

    The corner correction is a compact smooth field shared by the surface and lining.
    Its radius is the measured neutral aperture height. Outside both orbits it is zero.
    """
    out = np.asarray(closed, float).copy()
    for side, rows in margins.items():
        up, lo = [np.asarray(rows[k]) for k in ("upper", "lower")]
        tip = up[[0, -1]]
        R, t = transforms[side]
        side_mask = neutral[:, 0] * neutral[tip, 0].mean() > 0
        w = weight * side_mask
        loc = closed @ R.T + t
        gap = neutral[up, 2] - np.interp(neutral[up, 0], neutral[lo, 0], neutral[lo, 2])
        radius = max(gap) * 2

        def kernel(p):
            d = (
                np.linalg.norm(p[:, None, [0, 2]] - loc[tip][None, :, [0, 2]], axis=-1)
                / radius
            )
            return np.maximum(1 - d, 0) ** 4 * (1 + 4 * d)

        K = kernel(loc)
        correction = np.linalg.solve(K[tip], neutral[tip] - loc[tip])
        out += w[:, None] * (loc - closed + K @ correction)
    return out


def hinge_chart(neutral, weight, margins, landing, centers, clearance):
    """Map the open aperture and its lining monotonically in globe-centered polar coordinates.

    The angular interval between the observed margins contracts to a positive slit.
    Surface points above and below it approach the same seam with a smooth cubic falloff.
    """
    out = neutral.copy()
    for side, row in margins.items():
        pivot = centers[side]
        u, l = [np.asarray(row[k]) for k in ("upper", "lower")]

        def polar(p):
            dy = pivot[1] - p[:, 1]
            dz = p[:, 2] - pivot[2]
            return np.arctan2(dz, dy), np.hypot(dz, dy)

        theta, r = polar(neutral)
        ta, ra = polar(neutral[u])
        tb, rb = polar(neutral[l])
        tr, rr = polar(landing[side])
        x = neutral[:, 0]

        def at(ids, arr):
            return np.interp(x, neutral[ids, 0], arr)

        high, low = at(u, ta), at(l, tb)
        open_angle = np.maximum(high - low, 0)
        mid = (high + low) / 2
        z0 = np.interp(x, landing[side][:, 0], tr)
        radius = np.interp(x, landing[side][:, 0], rr)
        # The anatomical corners shared by both curves keep their original coordinates.
        # A vanishing aperture progressively eliminates uncertainty in endpoint placement.
        fraction = np.clip(open_angle / max(np.max(open_angle), 1e-12), 0, 1)
        ramp = np.minimum(1, 2 * fraction)
        ramp = ramp * ramp * (3 - 2 * ramp)
        z0 = mid + ramp * (z0 - mid)
        thick = np.minimum(open_angle * 0.5, clearance / np.maximum(radius, clearance))
        target_low, target_high = z0 - thick, z0 + thick
        scale = np.maximum(np.max(open_angle), np.finfo(float).eps)

        def shoulder(d):
            a = np.clip(1 - d / (scale * 2), 0, 1)
            return a * a * (3 - 2 * a)

        blend = np.clip((theta - low) / np.maximum(open_angle, 1e-8), 0, 1)
        shift = (1 - blend) * (target_low - low) + blend * (target_high - high)
        strength = shoulder(
            np.maximum.reduce([theta - high, low - theta, np.zeros(len(x))])
        )
        strength *= weight * (neutral[:, 0] * neutral[u, 0].mean() > 0)
        angle = theta + strength * shift
        dr = radius - (at(l, rb) * (1 - blend) + at(u, ra) * blend)
        rad = r + dr * strength * ramp
        out[:, 1] += (pivot[1] - rad * np.cos(angle) - neutral[:, 1]) * (strength > 0)
        out[:, 2] += (pivot[2] + rad * np.sin(angle) - neutral[:, 2]) * (strength > 0)
    return out


def align_donor(points, normals, margins, transforms):
    """Rigid transforms in each orbital core with a smooth transition to global registration."""
    p = np.asarray(points, float)
    out = p.copy()
    normal = np.asarray(normals, float).copy()
    for side, rim in margins.items():
        width = np.ptp(rim[:, 0])
        center = (rim.max(0) + rim.min(0)) / 2
        # Preserve a rigid ocular core. Overlapping far-field transitions are
        # restricted at the midline so no tissue receives both transformations.
        dist = np.max(
            np.abs(p - center) / (width * np.array([0.83, 0.70, 0.64])), axis=1
        )
        a = np.clip((1.6 - dist) / 0.6, 0, 1)
        w = (a * a * (3 - 2 * a)) * (p[:, 0] * center[0] > 0)
        R, t = transforms[side]
        out += w[:, None] * (p @ R.T + t - p)
        normal += w[:, None] * (normals @ R.T - normals)
    norm = np.linalg.norm(normal, axis=1)
    return out, normal / np.maximum(norm, 1.0e-12)[:, None]


def detail_endpoint(
    previous,
    triangles,
    exterior,
    support,
    neutral,
    closed,
    margins,
    donor,
    donor_faces,
    charts,
    *,
    orbital_faces=None,
    pitch=None,
    rings=(),
    corners=None,
):
    """Refit a closed detail shell to locally aligned tissue, preserving its posterior lining."""
    from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
    from ..skin_transfer import EmbreeScene, TriangleMesh, cast

    p = np.asarray(previous, float)
    out = p.copy()
    for side, row in margins.items():
        rim = np.asarray(row["lower"])
        width = np.ptp(p[rim, 0])
        x, _, z = p.T
        old = np.interp(x, p[rim, 0], p[rim, 2])
        new = np.interp(x, p[rim, 0], closed[rim, 2])
        s = support * (neutral[:, 0] * neutral[rim, 0].mean() > 0)
        distance = np.abs(z - old) / width
        fade = np.clip(1 - distance, 0, 1)
        out[:, 2] += s * fade * fade * (3 - 2 * fade) * (new - old)
    fix = support == 0
    chart_faces = triangles[exterior & (~fix[triangles]).any(1)]
    if corners is not None:
        xgoal = carry_corners(p, neutral, support, margins, corners)
        # Heights are solved below. First carry the material columns laterally.
        swap = [2, 1, 0]
        moved = ordered_height(p[:, swap], xgoal[:, swap], chart_faces, ~fix, {})
        p = p.copy()
        p[:, 0] = moved[:, 2]
        out[:, 0] = p[:, 0]
    target = out.copy()
    pairs = []
    from ..construction_diagnostics import front_fold_rays

    for _ in range(8):
        out = ordered_height(p, target, chart_faces, ~fix, margins, pairs=pairs)
        if orbital_faces is None:
            break
        result = front_fold_rays(out, orbital_faces, pitch, witnesses=True)
        if not result["double_hits"]:
            break
        found = np.unique(result["triangle_pairs"], axis=0)
        pairs.extend(orbital_faces[found])

    domain = EmbreeScene()
    _old_geo = TriangleMesh(domain, p.astype("f4"), triangles[exterior].astype("i4"))
    scan = EmbreeScene()
    _donor_geo = TriangleMesh(scan, donor.astype("f4"), donor_faces.astype("i4"))
    ids = np.flatnonzero(~fix)

    def depth(points, scene):
        o = points[ids].copy()
        o[:, 1] = min(p[:, 1].min(), donor[:, 1].min()) - 0.1
        h, b, d = cast(scene, o, np.broadcast_to([0, 1, 0], o.shape))
        y = o[:, 1] + d
        if (h < 0).any():
            y[h < 0] = points[ids[h < 0], 1]
        return y

    start = depth(p, domain)
    # At the exit of the slit a frontal ray can see the occiput. Use a local
    # interpolation of the immediately adjacent observed shell at those columns.
    span = np.mean([np.ptp(p[np.asarray(row["lower"]), 0]) for row in margins.values()])
    bad = abs(start - p[ids, 1]) > span * 0.4
    if bad.any():
        from scipy.spatial import cKDTree

        near = cKDTree(p[ids[~bad]][:, [0, 2]]).query(p[ids[bad]][:, [0, 2]], k=3)[1]
        start[bad] = np.median(start[~bad][near], axis=1)
    goal = depth(out, scan)
    for chart in charts:
        x, z, mask = chart["x"], chart["z"], chart["mask"]
        xyz = chart["xyz"]
        y = xyz[:, :, 1].copy()
        underlying = np.isfinite(chart["deeper"]) & mask
        y[underlying] = chart["deeper"][underlying]
        observed = (~mask) | underlying
        y[~observed] = LinearNDInterpolator(xyz[observed][:, [0, 2]], y[observed])(
            xyz[~observed][:, [0, 2]]
        )
        coords = out[ids][:, [2, 0]]
        hit = (
            RegularGridInterpolator(
                (z, x), mask.astype(float), bounds_error=False, fill_value=0
            )(coords)
            > 0
        )
        val = RegularGridInterpolator((z, x), y, bounds_error=False, fill_value=np.nan)(
            coords[hit]
        )
        accept = np.flatnonzero(hit)[np.isfinite(val)]
        goal[accept] = val[np.isfinite(val)]
    # Use the measured signed depth layer for the full thickness of the lining.
    use = np.minimum(support[ids] * 4, 1)
    if orbital_faces is not None:
        use[np.isin(ids, np.unique(orbital_faces))] = 1
    out[ids, 1] += use * (goal - start)
    # The measured depth of a different generation at a stationary canthus can
    # differ even after registration. Carry the neutral corner skin into closure.
    for side, row in margins.items():
        upper, lower = [np.asarray(row[k]) for k in ("upper", "lower")]
        tips = upper[[0, -1]]
        opening = neutral[upper, 2] - np.interp(
            neutral[upper, 0], neutral[lower, 0], neutral[lower, 2]
        )
        width = max(opening)
        coords = out[:, [0, 2]]
        dist = (
            np.linalg.norm(coords[:, None, :] - coords[tips][None, :, :], axis=2)
            / width
        )
        kernel = np.maximum(1 - dist, 0) ** 4 * (1 + 4 * dist)
        desired = neutral[tips, 1] if corners is None else corners[side][:, 1]
        offset = np.linalg.solve(kernel[tips], desired - out[tips, 1])
        out[ids, 1] += (kernel @ offset)[ids]
    for ring in rings:
        out[ring[1:]] = p[ring[1:]] + (out[ring[0]] - p[ring[0]])

    return out


def ordered_height(reference, target, triangles, free, margins, *, pairs=()):
    """Fit frontal height at fixed x with signed triangle areas and two-sided seam constraints."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, eye, hstack, vstack

    ids = np.flatnonzero(free)
    tri = triangles[free[triangles].any(1)]
    x, z = reference[:, 0], reference[:, 2]
    widths = [np.ptp(x[np.asarray(r["lower"])]) for r in margins.values()]
    unit = np.mean(widths) if widths else np.ptp(x[ids])
    t = tri
    coeff = (
        np.stack(
            (x[t[:, 2]] - x[t[:, 1]], x[t[:, 0]] - x[t[:, 2]], x[t[:, 1]] - x[t[:, 0]]),
            axis=1,
        )
        / unit
    )
    area = np.einsum("ij,ij->i", coeff, (z[t] - z[t[:, 0, None]]) / unit)
    sign = np.sign(area)
    min_area = abs(area) * 0.03
    coeff *= sign[:, None]
    matrix = coo_matrix(
        (coeff.ravel(), (np.repeat(np.arange(len(t)), 3), t.ravel())),
        shape=(len(t), len(x)),
    ).tocsr()
    blocks = [matrix[:, ids]]
    floor = [min_area - area * sign]
    rim_weight = np.ones(len(x))
    for row in margins.values():
        up, lo = [np.asarray(row[k]) for k in ("upper", "lower")]
        grid = np.union1d(x[up], x[lo])
        gap = np.interp(grid, x[up], z[up]) - np.interp(grid, x[lo], z[lo])
        parts = []
        for sign, r in ((1, up), (-1, lo)):
            j = np.searchsorted(x[r], grid).clip(1, len(r) - 1)
            a, b = r[j - 1], r[j]
            beta = (grid - x[a]) / (x[b] - x[a])
            parts.append(
                coo_matrix(
                    (
                        sign * np.r_[1 - beta, beta],
                        (np.tile(np.arange(len(grid)), 2), np.r_[a, b]),
                    ),
                    shape=(len(grid), len(x)),
                ).tocsr()
            )
        blocks.append((parts[0] + parts[1])[:, ids])
        floor.append(-np.maximum(gap, 0) * 0.25 / unit)
        rim_weight[np.r_[up, lo]] = len(grid)
    if len(pairs):
        extra, bounds = _separation_rows(reference, pairs)
        blocks.append(extra[:, ids])
        floor.append(bounds / unit)
    B = vstack(blocks, format="csr")
    N = len(ids)
    I = eye(N, format="csr")
    rhs = (target[ids, 2] - reference[ids, 2]) / unit
    M = vstack(
        (hstack((-B, coo_matrix(B.shape))), hstack((I, -I)), hstack((-I, -I))),
        format="csr",
    )
    ans = linprog(
        np.r_[np.zeros(N), rim_weight[ids]],
        A_ub=M,
        b_ub=np.r_[-np.concatenate(floor), rhs, -rhs],
        bounds=[(None, None)] * N + [(0, None)] * N,
        method="highs",
        options={"time_limit": 60, "primal_feasibility_tolerance": 1e-9},
    )
    if not ans.success:
        raise ValueError(
            "Cannot fit the registered opening while preserving its projected chart"
        )
    out = target.copy()
    out[:, 2] = reference[:, 2]
    out[ids, 2] += unit * ans.x[:N]
    return out


def _separation_rows(points, pairs):
    """Linear height inequalities for disjoint triangle sections at common x knots."""
    from scipy.sparse import coo_matrix

    rows = []
    for a, b in pairs:
        x = points[:, 0]
        lo = max(x[a].min(), x[b].min())
        hi = min(x[a].max(), x[b].max())
        if hi <= lo:
            continue
        for station in np.unique(np.clip(x[np.r_[a, b]], lo, hi)):

            def section(t):
                cross = []
                for i, j in zip(t, np.roll(t, 1), strict=True):
                    if x[i] == x[j] or not min(x[i], x[j]) <= station <= max(
                        x[i], x[j]
                    ):
                        continue
                    w = (station - x[i]) / (x[j] - x[i])
                    cross.append(
                        ({i: 1 - w, j: w}, (1 - w) * points[i, 2] + w * points[j, 2])
                    )
                return cross

            aa, bb = section(a), section(b)
            if not aa or not bb:
                continue
            sign = (
                1 if np.mean([s for _, s in aa]) >= np.mean([s for _, s in bb]) else -1
            )
            for ia, za in aa:
                for ib, zb in bb:
                    # Original overlapping sections have no disjoint height ordering.
                    # Keep their initial signed gap and avoid increasing their overlap.
                    coeff = {}
                    for k, w in ia.items():
                        coeff[k] = sign * w
                    for k, w in ib.items():
                        coeff[k] = coeff.get(k, 0) - sign * w
                    rows.append((coeff, max((za - zb) * sign, 0)))
    ii = []
    jj = []
    vals = []
    lim = []
    for row, (co, minimum) in enumerate(rows):
        for k, w in co.items():
            ii.append(row)
            jj.append(k)
            vals.append(w)
        lim.append(-minimum * 0.8)
    return coo_matrix(
        (vals, (ii, jj)), shape=(len(rows), len(points))
    ).tocsr(), np.array(lim)


def near_corner_targets(neutral, margins, source, faces):
    """Nearest measured tissue points to the neutral material canthi, in the local rigid frame."""
    from scipy.spatial import cKDTree
    from ..skin_transfer import nearest_triangle

    tree = cKDTree(source[faces].mean(1))
    result = {}
    for side, row in margins.items():
        tips = np.asarray(row["lower"])[[0, -1]]
        f, b = nearest_triangle(neutral[tips], source, faces, tree)
        result[side] = np.einsum("ij,ijk->ik", b, source[faces[f]])
    return result


def carry_corners(points, neutral, support, margins, targets):
    """Carry the neighborhoods of both canthi to observed tissue with a compact material-space field."""
    out = points.copy()
    for side, row in margins.items():
        up, lo = [np.asarray(row[k]) for k in ("upper", "lower")]
        tips = lo[[0, -1]]
        height = np.max(
            neutral[up, 2] - np.interp(neutral[up, 0], neutral[lo, 0], neutral[lo, 2])
        )
        sep = np.linalg.norm(
            neutral[:, None, [0, 2]] - neutral[tips][None, :, [0, 2]], axis=2
        )
        d = sep / (2 * height)
        K = np.maximum(1 - d, 0) ** 4 * (1 + 4 * d)
        delta = np.linalg.solve(K[tips], targets[side] - points[tips])
        out += support[:, None] * (K @ delta)
    return out


def fit_tissue_witness(
    points, faces, witness, free, *, units, tolerance, observed_weight=1.0
):
    """Fit native bidirectional closest-distance witnesses without changing the frontal chart."""
    from scipy.sparse import coo_matrix, vstack, eye
    from scipy.sparse.linalg import lsqr

    p = np.asarray(points, float)
    vars = np.flatnonzero(free)
    blocks = []
    rhs = []
    for side in ("observed", "receiver"):
        x = witness[side + "_points"]
        close = witness[side + "_closest"]
        mass = witness[side + "_weight"]
        if side == "observed":
            idx = witness["observed_nearest_face"]
            a, b, c = p[idx].transpose(1, 0, 2)
            u, v = b - a, c - a
            normals = np.cross(u, v)
            det = (normals**2).sum(1)
            cof1 = np.cross(v, normals) / np.maximum(det, 1e-32)[:, None]
            cof2 = np.cross(normals, u) / np.maximum(det, 1e-32)[:, None]
            l1 = ((close - a) * cof1).sum(1)
            l2 = ((close - a) * cof2).sum(1)
            bary = np.stack((1 - l1 - l2, l1, l2), axis=1).clip(0, 1)
            bary /= np.maximum(bary.sum(1), 1.0e-12)[:, None]
            delta = (x - close) * units
        else:
            idx = witness["receiver_indices"]
            bary = np.full(idx.shape, 1 / 3.0)
            delta = (close - x) * units
        distance = np.linalg.norm(delta, axis=1)
        ny = delta[:, 1] / np.maximum(distance, 1e-10)
        # Normalize each direction by observed area. Focus on the shoulder of
        # the tolerance bound while leaving poor, tangential matches low leverage.
        priority = (
            np.exp(-0.5 * ((distance - tolerance) / (0.65 * tolerance)) ** 2) + 0.15
        )
        weight = (
            np.sqrt(
                mass
                / mass.sum()
                * len(vars)
                * (observed_weight if side == "observed" else 1)
            )
            * priority
        )
        M = coo_matrix(
            (
                (weight[:, None] * ny[:, None] * bary).ravel(),
                (np.repeat(np.arange(len(x)), 3), idx.ravel()),
            ),
            shape=(len(x), len(p)),
        ).tocsr()[:, vars]
        blocks.append(M)
        rhs.append(weight * np.maximum(distance - tolerance * 0.55, 0))
    edges = np.unique(
        np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
    )
    edges = edges[free[edges].any(1)]
    a = coo_matrix(
        (
            np.tile([1.0, -1.0], len(edges)),
            (np.repeat(np.arange(len(edges)), 2), edges.ravel()),
        ),
        shape=(len(edges), len(p)),
    ).tocsr()[:, vars]
    blocks.extend((a * 0.15, eye(len(vars)) * 0.24))
    rhs.extend((np.zeros(len(edges)), np.zeros(len(vars))))
    step = lsqr(
        vstack(blocks, format="csr"),
        np.concatenate(rhs),
        atol=1e-7,
        btol=1e-7,
        iter_lim=180,
    )[0]
    out = p.copy()
    out[vars, 1] += np.clip(step, -tolerance, tolerance) * 0.55 / units
    return out


def fit_corner_tissue(
    points,
    neutral,
    exterior_faces,
    source,
    observed_faces,
    margins,
    rings,
    support,
    *,
    units,
    tolerance,
    medial_only=False,
):
    """Reconstruct rounded canthus tissue directly from the locally registered scan.

    A pinned robust cubic depth field spans the native lid opening around each corner.
    The anterior sheet supplies the target. The lining retains its positive thickness.
    """
    from .guide_synthesis import fit_depth_field
    from ..skin_transfer import EmbreeScene, TriangleMesh, cast

    p = np.asarray(points, float)
    out = p.copy()
    sc = EmbreeScene()
    _mesh = TriangleMesh(sc, source.astype("f4"), observed_faces.astype("i4"))
    allowed = np.zeros(len(p), bool)
    allowed[np.unique(exterior_faces)] = True
    allowed &= support > 0
    reports = []
    for side, row in margins.items():
        up, lo = [np.asarray(row[k]) for k in ("upper", "lower")]
        aperture = (
            neutral[up, 2] - np.interp(neutral[up, 0], neutral[lo, 0], neutral[lo, 2])
        ).max()
        tips = lo[[0, -1]]
        if medial_only:
            tips = tips[[np.argmin(abs(neutral[tips, 0]))]]
        for tip in tips:
            centre = p[tip, [0, 2]]
            radius = aperture * 1.6
            distance = np.linalg.norm(p[:, [0, 2]] - centre, axis=1)
            active = (distance < radius) & allowed
            # Sample the source regularly, independently of the receiver's very
            # anisotropic and compressed corner triangles.
            cell = tolerance / units / 2
            x, z = np.meshgrid(
                np.arange(-radius, radius + cell, cell) + centre[0],
                np.arange(-radius, radius + cell, cell) + centre[1],
            )
            xy = np.c_[x.ravel(), z.ravel()]
            o = np.c_[xy[:, 0], np.full(len(xy), source[:, 1].min() - 0.1), xy[:, 1]]
            h, bc, d = cast(sc, o, np.broadcast_to([0, 1, 0], o.shape))
            y = o[:, 1] + d
            valid = (h >= 0) & (abs(y - p[tip, 1]) < radius * 2)
            local = exterior_faces[active[exterior_faces].all(1)]
            spacing = np.median(
                np.linalg.norm(neutral[local[:, 1]] - neutral[local[:, 0]], axis=1)
            )
            field = fit_depth_field(
                (xy[valid] - centre) * units,
                (y[valid] - p[tip, 1]) * units,
                knots=max(spacing * units, 2 * tolerance),
                bending=0.12,
                robust=tolerance,
                pins=[[0, 0]],
                pin_values=[0.0],
                pin_weight=2500,
                evaluate_at=(p[active][:, [0, 2]] - centre) * units,
            )
            a = np.clip(2 * (1 - distance[active] / radius), 0, 1)
            w = a * a * (3 - 2 * a)
            out[active, 1] += w * (
                field["evaluated"] / units + p[tip, 1] - out[active, 1]
            )
            out[tip, 1] = p[tip, 1]
            reports.append(field["public_metrics"])
    for r in rings:
        out[r[1:]] = p[r[1:]] + (out[r[0]] - p[r[0]])
    return out, reports
def guard_projected_motion(reference, target, triangles, fixed, pitch):
    """Retain material winding, then separate measured frontal double-hit witnesses."""
    from .lid_orientation import retain_front_chart
    from ..construction_diagnostics import front_fold_rays

    if np.array_equal(reference, target):
        return target.copy()
    free = (np.linalg.norm(target - reference, axis=1) > 1e-10) & ~fixed
    if not free.any():
        return reference.copy()
    out = retain_front_chart(reference, target, triangles, ~free)
    stable = reference.copy()
    stable[:, 0] = out[:, 0]
    pairs = []
    best = out.copy()
    count = float("inf")
    for _ in range(6):
        audit = front_fold_rays(out, triangles, pitch, witnesses=True)
        if audit["double_hits"] < count:
            best = out.copy()
            count = audit["double_hits"]
        if not count:
            break
        pairs.extend(triangles[np.unique(audit["triangle_pairs"], axis=0)])
        out = ordered_height(stable, out, triangles, free, {}, pairs=pairs)
    return best
