"""Fit the ICT carrier to measured tissue and a separately labelled under-hair envelope."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from .skin_transfer import nearest_triangle


def correspond(points, vertices, faces, tree):
    ids, b = nearest_triangle(points, vertices, faces, tree)
    return ids, b, np.einsum("ij,ijk->ik", b, vertices[faces[ids]])


def fit(
    points,
    smooth,
    triangles,
    selected,
    original,
    donor_faces,
    envelope,
    hair,
    observed,
    visible,
    *,
    iterations=12,
):
    """Bidirectional area-weighted closest-surface fit; retain the surroundings at the boundary."""
    target = np.vstack((original, envelope))
    faces = np.vstack(
        (donor_faces[observed], donor_faces[hair & visible] + len(original))
    )
    ids = np.unique(triangles[selected])
    selected = triangles[selected]
    # Include every touched triangle so the region has a fixed connection to its exterior.
    inside = np.zeros(len(points), bool)
    inside[ids] = True
    all_faces = triangles[inside[triangles].any(1)]
    anchors = np.unique(all_faces[~inside[all_faces].all(1)])
    domain = np.unique(all_faces)
    local = np.full(len(points), -1)
    local[domain] = np.arange(len(domain))
    fixed = np.isin(domain, anchors)
    tri = local[all_faces]
    old = points[domain]
    x = old.copy()
    # Restrict the scan search to the local support with a margin of one maximum receiver edge.
    mid = target[faces].mean(1)
    limit = np.max(
        np.linalg.norm(
            points[all_faces] - points[np.roll(all_faces, 1, axis=1)], axis=2
        )
    )
    near = cKDTree(old).query(mid, workers=2)[0] < limit * 2
    faces = faces[near]
    source_tree = cKDTree(target[faces].mean(1))
    area = np.linalg.norm(
        np.cross(
            target[faces[:, 1]] - target[faces[:, 0]],
            target[faces[:, 2]] - target[faces[:, 0]],
        ),
        axis=1,
    )
    # Under whiskers the source-only envelope supplies the initial continuous skin section.
    nearest = cKDTree(original).query(x, workers=2)[1]
    displacement = np.linalg.norm(envelope[nearest] - original[nearest], axis=1)
    edge = np.linalg.norm(old[tri[:, 1]] - old[tri[:, 0]], axis=1)
    x += np.minimum(1, displacement / np.median(edge))[:, None] * (smooth[domain] - old)
    x[fixed] = old[fixed]
    i, j = np.unique(
        np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
    ).T
    i, j = np.r_[i, j], np.r_[j, i]
    adj = coo_matrix(
        (
            1
            / np.maximum(np.linalg.norm(old[i] - old[j], axis=1), np.finfo(float).eps),
            (i, j),
        ),
        shape=(len(x),) * 2,
    ).tocsr()
    lap = diags(np.asarray(adj.sum(1)).ravel()) - adj
    lap = diags(1 / adj.sum(1).A.ravel()) @ lap
    # Uniform surface-area strata avoid preference for the very dense hair roots.
    rng = np.random.default_rng(0)
    chosen = rng.choice(len(faces), len(x) * 16, p=area / area.sum())
    b = rng.random((len(chosen), 2))
    b[b.sum(1) > 1] = 1 - b[b.sum(1) > 1]
    b = np.c_[1 - b.sum(1), b]
    samples = np.einsum("ij,ijk->ik", b, target[faces[chosen]])
    for _ in range(iterations):
        _, _, foot = correspond(x, target, faces, source_tree)
        owner, b, back = correspond(samples, x, tri, cKDTree(x[tri].mean(1)))
        residual = samples - back
        # Restrict reverse observations to samples owned by an editable triangle.
        valid = ~fixed[tri[owner]].all(1)
        index = np.flatnonzero(valid)
        P = coo_matrix(
            (
                b[valid].ravel(),
                (np.repeat(np.arange(len(index)), 3), tri[owner[valid]].ravel()),
            ),
            shape=(len(index), len(x)),
        ).tocsr()
        weights = np.linalg.norm(residual[valid], axis=1)
        w = np.maximum(weights, np.median(weights)) / max(
            np.mean(weights), np.finfo(float).eps
        )
        W = P.T @ diags(w)
        A = W @ P + diags(np.full(len(x), 2.0)) + lap.T @ lap
        rhs = W @ residual[valid] + 2 * (foot - x)
        free = ~fixed
        x[free] += spsolve(A[free][:, free].tocsc(), rhs[free])
    result = points.copy()
    result[domain] = x
    return result


def refine_region(
    points,
    triangles,
    region,
    reference,
    ref_faces,
    mm,
    *,
    limit=0.30,
    iterations=18,
    observed_faces=None,
):
    """Optimize both surface quadratures at the declared tolerance, with a stationary region boundary."""
    from .surface_visibility import areas

    local_faces = triangles[region]
    used = np.unique(local_faces)
    inside = np.zeros(len(points), bool)
    inside[used] = True
    faces = triangles[inside[triangles].any(1)]
    ids = np.unique(faces)
    mapping = np.full(len(points), -1)
    mapping[ids] = np.arange(len(ids))
    local = mapping[faces]
    active = mapping[local_faces]
    locked = ~inside[ids]
    x = points[ids].astype(float).copy()
    centers = reference[ref_faces].mean(1)
    lengths = np.linalg.norm(
        points[local_faces] - points[np.roll(local_faces, 1, axis=1)], axis=2
    )
    close = cKDTree(x).query(centers, workers=2)[0] < lengths.max() * 2
    labels = (
        (np.arange(len(ref_faces)) < observed_faces)[close]
        if observed_faces is not None
        else None
    )
    ref_faces = ref_faces[close]
    src_tree = cKDTree(reference[ref_faces].mean(1))
    ga, gm = areas(reference, ref_faces)
    vi = np.unique(ref_faces)
    obs = np.vstack((reference[vi], reference[ref_faces].mean(1)))
    mass = np.r_[gm[vi], ga] / 2
    # Fit the same area measure as the audit. Oversample the many thin triangles
    # without giving each thin triangle the weight of a whole visible skin patch.
    rng = np.random.default_rng(0)
    ss = rng.choice(
        len(obs), min(len(obs), len(x) * 36), p=mass / mass.sum(), replace=True
    )
    groups = None
    if labels is not None:
        observed_mass = np.bincount(
            ref_faces.ravel(),
            weights=np.repeat(ga * labels / 3, 3),
            minlength=len(reference),
        )
        groups = np.r_[observed_mass[vi] >= gm[vi] / 2, labels][ss]
    obs = obs[ss]
    edges = np.unique(
        np.sort(local[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
    )
    i, j = np.vstack((edges, edges[:, ::-1])).T
    adj = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(x),) * 2).tocsr()
    lap = diags(adj.sum(1).A.ravel()) - adj
    lap = diags(1 / adj.sum(1).A.ravel()) @ lap
    group_gain = np.ones(3)
    for _ in range(iterations):
        ta, tm = areas(x, active)
        v = np.unique(active)
        centers = x[active].mean(1)
        source = np.vstack((x[v], centers))
        owners = np.vstack((np.repeat(v[:, None], 3, axis=1), active))
        bary = np.full((len(owners), 3), 1 / 3)
        _, _, foot = correspond(source, reference, ref_faces, src_tree)
        w = np.r_[tm[v], ta] / 2
        who, b, back = correspond(obs, x, local, cKDTree(x[local].mean(1)))
        keep = ~locked[local[who]].any(1)
        rev = obs[keep] - back[keep]
        residual = np.vstack((foot - source, rev))
        weights = np.r_[w / w.sum(), np.full(len(rev), 1 / max(1, len(rev)))] * len(x)
        violations = np.linalg.norm(residual, axis=1) * mm / limit
        if groups is not None:
            assignment = np.r_[np.zeros(len(source), int), np.where(groups[keep], 1, 2)]
            for group in range(3):
                member = assignment == group
                if not member.any():
                    continue
                order = np.argsort(violations[member])
                wt = weights[member][order]
                ratio = np.interp(
                    0.95 * wt.sum(), np.cumsum(wt) - wt / 2, violations[member][order]
                )
                group_gain[group] = max(1.0, group_gain[group] * ratio)
            weights *= group_gain[assignment]
        weights *= np.minimum(violations, 4.0) ** 2
        support = np.vstack((owners, local[who[keep]]))
        bc = np.vstack((bary, b[keep]))
        P = coo_matrix(
            (bc.ravel(), (np.repeat(np.arange(len(bc)), 3), support.ravel())),
            shape=(len(bc), len(x)),
        ).tocsr()
        W = P.T @ diags(weights)
        A = W @ P + lap.T @ lap + diags(np.full(len(x), 0.5))
        rhs = W @ residual
        free = ~locked
        x[free] += spsolve(A[free][:, free].tocsc(), rhs[free])
    out = points.copy()
    out[ids] = x
    return out


def clear_brow_surface(
    points, triangles, scan, scan_triangles, facial_hair, landmarks, *, samples=384
):
    """Constrain frontal skin depth behind visible source brow fibers in the same rays."""
    from .skin_transfer import EmbreeScene, TriangleMesh, cast

    out = points.copy()
    donor = EmbreeScene()
    donor_mesh = TriangleMesh(donor, scan.astype("f4"), scan_triangles.astype("i4"))
    reports = {}
    for side, arc in (("R", landmarks[17:22]), ("L", landmarks[22:27])):
        lo, hi = arc.min(0), arc.max(0)
        span = hi[0] - lo[0]
        x = np.linspace(lo[0] - span * 0.1, hi[0] + span * 0.1, samples)
        z = np.arange(lo[2] - span / 5, hi[2] + span / 5, x[1] - x[0])
        xx, zz = np.meshgrid(x, z)
        origin = np.c_[
            xx.ravel(), np.full(xx.size, scan[:, 1].min() - span), zz.ravel()
        ]
        direction = np.broadcast_to([0, 1, 0], origin.shape)
        h, _, source_depth = cast(donor, origin, direction)
        receiver = EmbreeScene()
        receiver_mesh = TriangleMesh(receiver, out.astype("f4"), triangles.astype("i4"))
        i, bary, skin_depth = cast(receiver, origin, direction)
        observed = (h >= 0) & (i >= 0) & facial_hair[h]
        # Hold subpixel depth clearance so floating-point coplanarity cannot swap layers.
        deficit = source_depth[observed] - skin_depth[observed] + (x[1] - x[0]) / 16
        owners = triangles[i[observed]]
        coefficients = bary[observed]
        dy = np.zeros(len(points))
        for j in np.argsort(deficit)[::-1]:
            if deficit[j] <= 0:
                break
            verts, weights = owners[j], coefficients[j]
            unmet = deficit[j] - weights @ dy[verts]
            if unmet > 0:
                dy[verts] += unmet * weights / (weights @ weights)
        out[:, 1] += dy
        reports[side] = dict(
            source_hair_rays=int(observed.sum()),
            initially_occluded=int((deficit > 0).sum()),
            worst_remaining_deficit=float(
                np.maximum(0, deficit - (coefficients * dy[owners]).sum(1)).max()
            ),
            max_skin_retreat=float(dy.max()),
        )
    return out, reports


def fit_foreground_contour(
    points, faces, eligible, source, source_faces, *, view_axis, lift_axis, pitch
):
    """Lift a silhouette sliver to the measured transition between foreground and background.

    Sample triangle interiors as well as vertices. A long depth jump on the donor
    identifies a contour. Search in image space for the first return to the foreground
    at the skin depth, then distribute that distance over the triangle's vertices.
    """
    from .skin_transfer import EmbreeScene, TriangleMesh, cast

    if view_axis == lift_axis or pitch <= 0:
        raise ValueError(
            "Distinct view and contour axes and a positive sampling pitch required"
        )
    p = np.asarray(points, dtype=float)
    tri = faces[eligible[faces].all(1)]
    size = np.max(np.linalg.norm(p[tri] - p[np.roll(tri, 1, axis=1)], axis=2), axis=1)
    weights = (
        np.array([(i, j, 8 - i - j) for i in range(9) for j in range(9 - i)], float) / 8
    )
    xyz = np.einsum("wk,fkc->fwc", weights, p[tri]).reshape(-1, 3)
    diam = np.repeat(size, len(weights))
    scene = EmbreeScene()
    geo = TriangleMesh(scene, source.astype("f4"), source_faces.astype("i4"))
    camera = np.min(source[:, view_axis]) - np.ptp(source[:, view_axis])

    def depth(sample):
        o = sample.copy()
        o[:, view_axis] = camera
        direction = np.zeros_like(o)
        direction[:, view_axis] = 1
        h, _, dist = cast(scene, o, direction)
        return np.where(h >= 0, dist + camera, np.inf)

    # Include only samples on the silhouette's visible foreground sheet. Deep
    # interior and posterior jaw triangles do not own the frontal contour.
    own = EmbreeScene()
    tissue = TriangleMesh(own, p.astype("f4"), faces.astype("i4"))
    o = xyz.copy()
    o[:, view_axis] = camera
    direction = np.zeros_like(o)
    direction[:, view_axis] = 1
    h, _, dist = cast(own, o, direction)
    use = (
        (h >= 0)
        & (abs(o[:, view_axis] + dist - xyz[:, view_axis]) < pitch)
        & (depth(xyz) - xyz[:, view_axis] > diam)
    )
    ids = np.flatnonzero(use)
    origin = xyz[ids]
    height = np.zeros(len(ids))
    pending = np.arange(len(ids))
    for step in range(
        1, int(np.ceil(2 * diam[ids].max() / pitch)) + 1 if len(ids) else 1
    ):
        if not len(pending):
            break
        test = origin[pending].copy()
        test[:, lift_axis] += step * pitch
        near = depth(test) - origin[pending, view_axis] <= diam[ids[pending]]
        height[pending[near]] = step * pitch
        pending = pending[(~near) & (step * pitch < 2 * diam[ids[pending]])]
    delta = np.zeros(len(p))
    valid = height > 0
    # A uniform lift of the touched triangle bounds the displacement at every
    # measured barycentric station, including narrow slivers between its vertices.
    np.maximum.at(
        delta, tri[ids[valid] // len(weights)].ravel(), np.repeat(height[valid], 3)
    )
    out = p.copy()
    out[:, lift_axis] += delta
    return out
