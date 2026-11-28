"""Remove projected inversions in a measured lid chart using trust-region area constraints."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, eye, hstack, vstack
from scipy.interpolate import UnivariateSpline
from scipy.sparse import diags
from scipy.interpolate import LinearNDInterpolator
from ..cage_fit import aperture_rings, boundary_loops
from ..skin_transfer import EmbreeScene, TriangleMesh, cast, lookup
from ..facial_hair import split_luminance
from scipy.sparse.csgraph import dijkstra


def topology(quads, points):
    e, count = np.unique(
        np.sort(np.c_[quads.ravel(), np.roll(quads, -1, axis=1).ravel()], axis=1),
        axis=0,
        return_counts=True,
    )
    i, j = np.vstack((e, e[:, ::-1])).T
    a = coo_matrix(
        (1 / np.maximum(np.linalg.norm(points[i] - points[j], axis=1), 1e-12), (i, j)),
        shape=(len(points),) * 2,
    ).tocsr()
    return diags(a.sum(1).A.ravel()) - a, [
        np.asarray(aperture_rings(loop, quads, 4))[::-1]
        for loop in boundary_loops(e[count == 1])
        if points[loop, 2].mean() > 0
    ]


def registered_tissue(points, source, faces, uv, albedo, xgrid, seam, width, pitch):
    """Ray-measure closed tissue, filling projected lash fibers from adjacent observed skin."""
    from scipy.spatial import cKDTree

    sc = EmbreeScene()
    owned = TriangleMesh(sc, source.astype("f4"), faces.astype("i4"))
    lo, hi = points[:, [0, 2]].min(0) - pitch * 3, points[:, [0, 2]].max(0) + pitch * 3
    xx, zz = np.meshgrid(
        np.arange(lo[0], hi[0] + pitch, pitch), np.arange(lo[1], hi[1] + pitch, pitch)
    )

    def hit(xz):
        o = np.c_[xz[:, 0], np.full(len(xz), source[:, 1].min() - 0.02), xz[:, 1]]
        h, b, d = cast(sc, o, np.broadcast_to([0, 1, 0], o.shape))
        return h, b, d + o[:, 1]

    xz = np.c_[xx.ravel(), zz.ravel()]
    h, b, y = hit(xz)
    good = h >= 0
    color = lookup(albedo, np.einsum("ij,ijk->ik", b, uv[faces[h.clip(0)]]))
    dark = color @ [0.2126, 0.7152, 0.0722]
    band = abs(xz[:, 1] - np.interp(xz[:, 0], xgrid, seam)) < width * 0.11
    cutoff = split_luminance(dark[band & good])
    observed = good & ~(band & (dark <= cutoff))
    field = LinearNDInterpolator(xz[observed], y[observed])
    samples = points[:, [0, 2]]
    depths = np.asarray(field(samples))
    miss = ~np.isfinite(depths)
    if miss.any():
        depths[miss] = y[observed][cKDTree(xz[observed]).query(samples[miss])[1]]
    return depths


def crease_rows(points, rows, samples, unit_mm, *, stationary=False):
    upper, lower = [np.asarray(rows[k]) for k in ("upper", "lower")]
    if unit_mm <= 0 or any(
        np.any(np.diff(points[row, 0]) <= 0) for row in (upper, lower)
    ):
        raise ValueError(
            "Ascending margin stations and a positive unit scale are required"
        )
    sx, sz = samples.T
    if stationary:
        sx, sz = points[lower, 0], points[lower, 2]
    uncertainty = np.median(np.diff(sx)) / 2 if not stationary else 1e-9
    curve = UnivariateSpline(sx, sz, s=len(sz) * uncertainty**2, ext=3)
    result = []
    for row, side in ((upper, 1), (lower, -1)):
        x = points[row, 0]
        u = (x - x[0]) / np.ptp(x)
        gap = 0.065 / unit_mm * np.minimum(1.0, np.minimum(u, 1 - u) * 12)
        result.append(curve(x) + side * gap)
    # On piecewise linear chains, checking the union of horizontal knots bounds the whole seam.
    # Never accept a crossing between a dense upper edge and a more sparsely sampled lower edge.
    x = np.unique(np.r_[points[upper, 0], points[lower, 0]])
    for _ in range(8):
        gu = np.interp(x, points[upper, 0], result[0])
        gl = np.interp(x, points[lower, 0], result[1])
        minimum = (
            0.02
            / unit_mm
            * np.minimum(1.0, 12 * np.minimum(x - x[0], x[-1] - x) / np.ptp(x))
        )
        fail = (gu - gl) < minimum - 1e-10
        if not fail.any():
            break
        for v in np.flatnonzero(fail):
            rownum = 0 if np.any(points[upper, 0] == x[v]) else 1
            row = (upper, lower)[rownum]
            i = np.argmin(abs(points[row, 0] - x[v]))
            result[rownum][i] += (1 if rownum == 0 else -1) * (
                minimum[v] - gu[v] + gl[v]
            )
    clearance_at_knots = np.interp(x, points[upper, 0], result[0]) - np.interp(
        x, points[lower, 0], result[1]
    )
    if (clearance_at_knots < minimum - 1e-9).any():
        raise ValueError("Opposing lid margins cross between sampled stations")
    return result


def orient(xz, material, quads, free_mask, *, iterations=75, all_front=False, area_fraction=0.004):
    corners = quads if quads.shape[1] == 3 else np.concatenate([np.roll(quads, -k, axis=1)[:, :3] for k in range(4)])
    refs = material[corners]

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    def area(x):
        p = x[corners]
        return cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])

    scale = np.median(np.linalg.norm(xz[quads[:, 1]] - xz[quads[:, 0]], axis=1))
    p = (xz - xz[quads[0, 0]]) / scale
    refarea = cross(refs[:, 1] - refs[:, 0], refs[:, 2] - refs[:, 0])
    if not 0 < area_fraction < 1:
        raise ValueError("Expected a positive chart area fraction below one")
    minimum = np.clip(abs(refarea) / np.median(abs(refarea)), .075, 6.25) * area_fraction
    demanded = ((refarea > 0) | all_front) & free_mask[corners].any(1)
    history = []
    for _ in range(iterations):
        ar = area(p)
        bad = (ar < minimum * 0.99) & demanded
        history.append(int(bad.sum()))
        if not bad.any():
            break
        free = np.unique(corners[bad])
        free = free[free_mask[free]]
        # One ring of neighbors can distribute excess material at a pinched corner.
        near = np.isin(corners, free).any(1)
        free = np.unique(corners[near])
        free = free[free_mask[free]]
        active = np.isin(corners, free).any(1) & demanded
        chosen = corners[active]
        l = np.full(len(p), -1)
        l[free] = np.arange(len(free))
        a, b, c = p[chosen].transpose(1, 0, 2)
        deriv = np.stack(
            ((b - c)[:, ::-1], (c - a)[:, ::-1], (a - b)[:, ::-1]), axis=1
        ) * [1, -1]
        cols = l[chosen]
        valid = cols >= 0
        n = 2 * len(free)
        m = len(chosen)
        xx = 2 * cols[valid]
        rr = np.broadcast_to(np.arange(m)[:, None], cols.shape)[valid]
        A = coo_matrix(
            (deriv[valid].ravel(), (np.repeat(rr, 2), np.c_[xx, xx + 1].ravel())),
            shape=(m, n),
        ).tocsr()
        I = eye(n)
        zero = coo_matrix((n, m))
        system = vstack(
            [
                hstack([-A, coo_matrix((m, n)), -eye(m)]),
                hstack([I, -I, zero]),
                hstack([-I, -I, zero]),
            ],
            format="csr",
        )
        rhs = np.r_[ar[active] - minimum[active], np.zeros(n * 2)]
        result = linprog(
            np.r_[np.zeros(n), np.ones(n), np.full(m, 2e4)],
            A_ub=system,
            b_ub=rhs,
            bounds=[(-0.7, 0.7)] * n + [(0, None)] * (n + m),
            method="highs",
            options={"time_limit": 30},
        )
        if not result.success:
            raise ValueError(result.message)
        step = result.x[:n].reshape(-1, 2)
        score = np.maximum(minimum[demanded] - ar[demanded], 0).sum()
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            test = p.copy()
            test[free] += fraction * step
            residual = np.maximum(minimum[demanded] - area(test)[demanded], 0).sum()
            if residual < score - 1e-10:
                break
        else:
            break
        p = test
    return p * scale + xz[quads[0, 0]], history


def fit(
    neutral,
    previous,
    rest,
    quads,
    exterior,
    core,
    protected,
    rows,
    seams,
    source,
    faces,
    uv,
    albedo,
    mm,
    *,
    stationary=False,
):
    lap, rings = topology(quads, rest)
    graph = abs(lap)
    graph.setdiag(0)
    graph.eliminate_zeros()
    x = previous.copy()
    x[protected] = neutral[protected]
    meta = {}
    for ring in rings:
        rim = ring[0]
        side = "L" if rest[rim, 0].mean() > 0 else "R"
        basal = core & (np.sign(rest[:, 0]) == np.sign(rest[rim, 0].mean()))
        basal[rim] = True
        dist = dijkstra(
            graph, unweighted=True, indices=np.flatnonzero(basal), min_only=True
        )
        patch = exterior & (dist[quads].min(1) <= 6) & ~protected[quads].any(1)
        qs = quads[patch]
        edges, counts = np.unique(
            np.sort(np.c_[qs.ravel(), np.roll(qs, -1, axis=1).ravel()], axis=1),
            axis=0,
            return_counts=True,
        )
        tips = np.unique(edges[counts == 1])
        setpos = crease_rows(
            neutral, rows[side], seams[side], mm, stationary=stationary
        )
        for key, z in zip(("upper", "lower"), setpos, strict=True):
            idx = rows[side][key]
            x[idx, 0] = neutral[idx, 0]
            x[idx, 2] = z
        mask = np.zeros(len(x), bool)
        mask[qs.ravel()] = True
        mask[tips] = False
        xz, meta[side] = orient(x[:, [0, 2]], rest[:, [0, 2]], qs, mask)
        use = np.unique(qs)
        x[use[:, None], [0, 2]] = xz[use]
        sx, sz = seams[side].T
        y = registered_tissue(
            x[use], source, faces, uv, albedo, sx, sz, np.ptp(sx), np.ptp(sx) / 190
        )
        blend = np.clip(1 - dist[use] / 7, 0, 1)
        blend[np.isin(use, np.setdiff1d(tips, rim))] = 0
        x[use, 1] += (y - x[use, 1]) * blend
        depths = np.linalg.norm(np.diff(neutral[ring], axis=0), axis=2).cumsum(0)
        for inner, dep in zip(ring[1:], depths, strict=True):
            x[inner] = x[rim]
            x[inner, 1] += dep
    x[protected] = neutral[protected]
    return x, meta


def fit_registered_depth(points, faces, region, source, observed, *, clearance):
    """Fit frontal depth at fixed chart coordinates using registered, area-weighted source observations."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    from ..skin_transfer import EmbreeScene, TriangleMesh, cast
    from ..surface_visibility import areas

    faces = faces[region]
    active = np.unique(faces)
    points = np.asarray(points, dtype=float)
    area, mass = areas(source, observed)
    ids = np.unique(observed)
    samples = np.vstack((source[ids], source[observed].mean(axis=1)))
    weight = np.r_[mass[ids], area] / 2
    scene = EmbreeScene()
    geometry = TriangleMesh(scene, points.astype("f4"), faces.astype("i4"))
    origin = samples.copy()
    origin[:, 1] = min(points[:, 1].min(), source[:, 1].min()) - 1
    hits, bary, travel = cast(scene, origin, np.broadcast_to([0, 1, 0], origin.shape))
    donor = EmbreeScene()
    donor_geometry = TriangleMesh(donor, source.astype("f4"), observed.astype("i4"))
    first, _, distance = cast(donor, origin, np.broadcast_to([0, 1, 0], origin.shape))
    visible = (first >= 0) & (
        np.abs(samples[:, 1] - origin[:, 1] - distance) < clearance
    )
    valid = (hits >= 0) & (weight > 0) & visible
    f = faces[hits[valid]]
    residual = samples[valid, 1] - origin[valid, 1] - travel[valid]
    local = np.searchsorted(active, f)
    n = len(f)
    P = coo_matrix(
        (bary[valid].ravel(), (np.repeat(np.arange(n), 3), local.ravel())),
        shape=(n, len(active)),
    ).tocsr()
    w = weight[valid]
    w = w * len(active) / w.sum()
    # Anchor vertices without observations to their registered tissue samples.
    D = diags(np.maximum(np.asarray(P.T @ w).ravel() * 0.03, 0.01))
    x = np.zeros(len(active))
    for _ in range(4):
        error = abs(residual - P @ x)
        W = P.T @ diags(w * np.clip(error / clearance, 0.25, 4))
        x = spsolve((W @ P + D).tocsc(), W @ residual)
    result = points.copy()
    sample_origin = points[active].copy()
    sample_origin[:, 1] = origin[0, 1]
    index, _, distance = cast(
        donor, sample_origin, np.broadcast_to([0, 1, 0], sample_origin.shape)
    )
    observed_delta = sample_origin[:, 1] + distance - points[active, 1]
    observed_delta[index < 0] = 0.0
    # Prevent poorly supported tip triangles from extrapolating beyond their
    # actual scan return by more than the declared geometric tolerance.
    result[active, 1] += np.clip(
        x,
        np.minimum(observed_delta, 0) - clearance,
        np.maximum(observed_delta, 0) + clearance,
    )
    return result


def _material_supports(rest, tri, i, j):
    """Signed area relative to each triangle's one-ring rotation and its frozen-rotation gradient."""
    e0 = rest[j] - rest[i]
    normals = np.cross(
        rest[tri[:, 1]] - rest[tri[:, 0]], rest[tri[:, 2]] - rest[tri[:, 0]]
    )
    mass = np.linalg.norm(normals, axis=1)
    if (mass <= 0).any():
        raise ValueError("Degenerate reference triangle")
    normals /= mass[:, None]

    def condition(p):
        cov = np.zeros((len(rest), 3, 3))
        np.add.at(cov, i, (p[j] - p[i])[:, :, None] * e0[:, None, :])
        u, _, vt = np.linalg.svd(cov[tri].sum(1))
        u[:, :, 2] *= np.where(np.linalg.det(u @ vt) < 0, -1, 1)[:, None]
        n = np.einsum("fij,fj->fi", u @ vt, normals)
        a, b, c = p[tri].transpose(1, 0, 2)
        value = (np.cross(b - a, c - a) * n).sum(1) / mass
        grad = (
            np.cross(np.stack((b - c, c - a, a - b), axis=1), n[:, None, :])
            / mass[:, None, None]
        )
        return value, grad

    return condition


def untangle_depth(
    reference, start, triangles, fixed, unit_mm, *, iterations=48, columns=()
):
    """Untangle local material orientations with depth corrections on a fixed frontal chart.

    Recompute the best rotation of each triangle's neighborhood after each constrained
    update. The signed area along that rotation is affine in the three vertex depths.
    """
    from scipy.sparse import coo_matrix, eye, hstack, vstack
    from scipy.optimize import linprog

    verts = np.unique(triangles)
    tri = np.searchsorted(verts, triangles)
    neutral = reference[verts].astype(float) * unit_mm
    initial = start[verts].astype(float) * unit_mm
    pose = initial.copy()
    free = np.flatnonzero(~fixed[verts])
    edge = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    i, j = np.vstack((edge, edge[:, ::-1])).T
    supports = _material_supports(neutral, tri, i, j)
    phases = (0.25, 0.5, 0.75, 1.0)
    pairs = np.asarray(columns, dtype=int).reshape(-1, 2)
    rows = np.searchsorted(verts, pairs)
    valid = (rows < len(verts)).all(1)
    rows = rows[valid]
    pairs = pairs[valid]
    rows = rows[(verts[rows] == pairs).all(1)]
    cm = coo_matrix(
        (
            np.tile([1.0, -1.0], len(rows)),
            (np.repeat(np.arange(len(rows)), 2), rows.ravel()),
        ),
        shape=(len(rows), len(verts)),
    ).tocsr()[:, free]
    history = []
    best = pose.copy()
    record = np.inf
    for _ in range(iterations):
        samples = [supports(neutral + phase * (pose - neutral)) for phase in phases]
        values = np.concatenate([v for v, g in samples])
        grad = np.concatenate([g[:, :, 1] * f for (_, g), f in zip(samples, phases)])
        alltri = np.tile(tri, (len(phases), 1))
        count = int((values < 0).sum())
        history.append(count)
        if count < record:
            record = count
            best = pose.copy()
        if not count:
            break
        active = (values < 0.32) & (~fixed[verts][alltri]).any(1)
        face = alltri[active]
        m = len(face)
        n = len(free)
        A = coo_matrix(
            (grad[active].ravel(), (np.repeat(np.arange(m), 3), face.ravel())),
            shape=(m, len(verts)),
        ).tocsr()[:, free]
        zero = coo_matrix((n, m))
        I = eye(n)
        system = vstack(
            [
                hstack([-A, coo_matrix((m, n)), -eye(m)]),
                hstack([I, -I, zero]),
                hstack([-I, -I, zero]),
            ],
            format="csr",
        )
        rhs = np.r_[values[active] - 0.035, np.zeros(n * 2)]
        if len(rows):
            system = vstack(
                [system, hstack([cm, coo_matrix((len(rows), n + m))])], format="csr"
            )
            rhs = np.r_[rhs, pose[rows[:, 1], 1] - pose[rows[:, 0], 1] - 0.015]
        step = linprog(
            np.r_[np.zeros(n), np.ones(n), np.full(m, 40.0)],
            A_ub=system,
            b_ub=rhs,
            bounds=[(-0.26, 0.26)] * n + [(0, None)] * (n + m),
            method="highs",
            options={"time_limit": 18},
        )
        if not step.success:
            break
        pose[free, 1] += (0.65 if len(history) < 12 else 0.27) * step.x[:n]
    out = start.copy()
    out[verts] = best / unit_mm
    return out, history


def untangle_patch(
    reference, start, triangles, fixed, rings, exterior_quads, units, *, iterations=80
):
    """Correct the remaining reversed material triangles through all sampled linear poses.

    The frontal chart keeps its winding at both triangulations of each exterior quad.
    The exposed rim keeps its horizontal position and lining columns retain their depth order.
    """
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, eye, hstack, vstack

    vertices = np.unique(triangles)
    tri = np.searchsorted(vertices, triangles)
    margin = np.unique(np.concatenate([r[0] for r in rings]))
    lock = np.broadcast_to(fixed[:, None], start.shape).copy()
    lock[margin, 0] = True
    lock[margin, 2] = True
    rest = reference[vertices].astype(float) * units
    pose = start[vertices].astype(float) * units
    edge = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    i, j = np.vstack((edge, edge[:, ::-1])).T
    condition = _material_supports(rest, tri, i, j)
    Q = exterior_quads[np.isin(exterior_quads, vertices).all(1)]
    face = np.searchsorted(
        vertices, np.vstack([np.roll(Q, -k, axis=1)[:, :3] for k in range(4)])
    )
    up = np.array([0.0, -1.0, 0.0])
    initial = pose[face]
    chart_floor = (
        np.minimum(
            np.cross(initial[:, 1] - initial[:, 0], initial[:, 2] - initial[:, 0]) @ up,
            0.00004,
        )
        - 1e-8
    )
    pairs = np.concatenate([np.c_[r[:-1].ravel(), r[1:].ravel()] for r in rings])
    rows = np.searchsorted(vertices, pairs[np.isin(pairs, vertices).all(1)])
    history = []
    best = pose.copy()
    record = np.inf
    for iteration in range(iterations):
        phases = (0.25, 0.5, 0.75, 1.0)
        samples = [condition(rest + f * (pose - rest)) for f in phases]
        value = np.concatenate([v for v, g in samples])
        gradient = np.concatenate([g * f for (v, g), f in zip(samples, phases)])
        alltri = np.tile(tri, (len(phases), 1))
        count = int((value < 0.01).sum())
        history.append(count)
        if count < record:
            best = pose.copy()
            record = count
        if not count:
            break
        free_v = np.unique(alltri[value < 0.02])
        selected = np.isin(alltri, free_v).any(1) & (value < 0.6)
        v = np.unique(alltri[selected])
        available = np.zeros(pose.shape, bool)
        available[v] = ~lock[vertices[v]]
        dof = np.full(pose.shape, -1, int)
        dof[available] = np.arange(available.sum())
        n = int(available.sum())

        def mat(t, d):
            ids = dof[t]
            ok = ids >= 0
            rr = np.broadcast_to(np.arange(len(t))[:, None, None], ids.shape)
            return coo_matrix((d[ok], (rr[ok], ids[ok])), shape=(len(t), n)).tocsr()

        t = alltri[selected]
        A = mat(t, gradient[selected])
        m = len(t)
        keep = np.isin(face, v).any(1)
        f = face[keep]
        a, b, c = pose[f].transpose(1, 0, 2)
        raw = np.cross(b - a, c - a) @ up
        C = mat(f, np.cross(np.stack((b - c, c - a, a - b), axis=1), up))
        dg = np.zeros((len(rows), 2, 3))
        dg[:, 0, 1] = 1
        dg[:, 1, 1] = -1
        D = mat(rows, dg)
        extra = vstack([-C, D])
        right = np.r_[
            raw - chart_floor[keep], pose[rows[:, 1], 1] - pose[rows[:, 0], 1] - 0.005
        ]
        zero = coo_matrix((n, m))
        I = eye(n)
        system = vstack(
            [
                hstack([-A, coo_matrix((m, n)), -eye(m)]),
                hstack([I, -I, zero]),
                hstack([-I, -I, zero]),
                hstack([extra, coo_matrix((len(right), n + m))]),
            ],
            format="csr",
        )
        rhs = np.r_[value[selected] - 0.035, np.zeros(n * 2), right]
        step = linprog(
            np.r_[np.zeros(n), np.ones(n), np.full(m, 30.0)],
            A_ub=system,
            b_ub=rhs,
            bounds=[(-0.12, 0.12)] * n + [(0, None)] * (n + m),
            method="highs",
            options={"time_limit": 20},
        )
        if not step.success:
            break
        pose[available] += (0.5 if iteration < 12 else 0.25) * step.x[:n]
    out = start.copy()
    out[vertices] = best / units
    return out, history


def retain_front_chart(reference, target, triangles, fixed):
    """Limit tangential updates wherever a triangle would reverse its accepted frontal winding."""
    xy = np.asarray(reference)[:, [0, 2]].astype(float)
    shift = target[:, [0, 2]] - xy
    scale = np.ones(len(xy))
    scale[fixed] = 0

    def areas(p):
        a, b, c = p[triangles].transpose(1, 0, 2)
        return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
            c[:, 0] - a[:, 0]
        )

    initial = areas(xy)
    for _ in range(40):
        chart = xy + shift * scale[:, None]
        bad = areas(chart) * np.sign(initial) < abs(initial) * 0.01
        if not bad.any():
            break
        scale[np.unique(triangles[bad])] *= 0.5
    else:
        raise ValueError("Unable to retain the frontal chart")
    result = target.copy()
    result[:, [0, 2]] = chart
    return result
