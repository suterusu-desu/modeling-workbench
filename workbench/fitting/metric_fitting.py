"""Metric-aware finite elements on supplied recorded geometry: planar charts and 3D triangle surfaces."""

import numpy as np

def planar_fem_metric(chart, triangles, *, units, frame, relative_area_tolerance):
    """Assemble positive stiffness and lumped area mass; never select fit targets.

    Both chart axes use the same declared length unit in a Euclidean frame.
    Return sparse triplets as ordinary arrays for the preparation/NPZ route.
    Affine reproduction is checked on interior vertices, not boundary flux rows.
    """
    from scipy.sparse import coo_matrix

    points, tri = np.asarray(chart), np.asarray(triangles)
    if (points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in 'fiu'
            or not 3 <= len(points) <= 100000 or not np.isfinite(points).all()
            or tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in 'iu'
            or not 1 <= len(tri) <= 200000 or np.any(tri < 0) or np.any(tri >= len(points))):
        raise ValueError('Finite 2D chart and bounded valid integer triangles required')
    if (not isinstance(units, str) or not units.strip()
            or not isinstance(frame, str) or not frame.strip()
            or type(relative_area_tolerance) not in (int, float)
            or not np.isfinite(relative_area_tolerance) or not 0 < relative_area_tolerance < 1):
        raise ValueError('Explicit chart units, frame and dimensionless relative-area tolerance required')
    points, tri = points.astype(float), tri.astype(np.int64)
    if len(np.unique(np.sort(tri, axis=1), axis=0)) != len(tri):
        raise ValueError('Duplicate triangles do not define a planar metric')
    p = points[tri]
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        area2 = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        longest2 = np.maximum.reduce([np.sum(a*a, axis=1), np.sum(b*b, axis=1), np.sum((b-a)**2, axis=1)])
        relative_area = np.abs(area2) / longest2
    if (not np.isfinite(relative_area).all() or not np.isfinite(area2).all()
            or np.any(relative_area <= relative_area_tolerance)):
        raise ValueError('Degenerate or ill-conditioned chart triangle under the declared area tolerance')

    # Exact edge identities distinguish the boundary from interior weak loads.
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    unique, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    if np.any(counts > 2):
        raise ValueError('Nonmanifold chart edge; qualify a manifold planar patch')
    sides = np.tile(np.sign(area2), 3) * np.where(edges[:, 0] < edges[:, 1], 1, -1)
    side_sum = np.bincount(inverse, weights=sides, minlength=len(unique))
    if np.any((counts == 2) & (side_sum != 0)):
        raise ValueError('Adjacent chart triangles overlap across a shared edge')
    boundary_edges = unique[counts == 1]
    boundary = np.unique(boundary_edges)
    interior = np.setdiff1d(np.arange(len(points)), boundary)

    gradients = np.stack([
        np.stack([p[:, 1, 1]-p[:, 2, 1], p[:, 2, 0]-p[:, 1, 0]], axis=1),
        np.stack([p[:, 2, 1]-p[:, 0, 1], p[:, 0, 0]-p[:, 2, 0]], axis=1),
        np.stack([p[:, 0, 1]-p[:, 1, 1], p[:, 1, 0]-p[:, 0, 0]], axis=1)
    ], axis=1) / area2[:, None, None]
    area = np.abs(area2) / 2
    element = area[:, None, None] * np.einsum('tik,tjk->tij', gradients, gradients)
    stiffness = coo_matrix((element.ravel(),
        (np.repeat(tri, 3, axis=1).ravel(), np.tile(tri, (1, 3)).ravel())),
        shape=(len(points), len(points))).tocsr()
    stiffness.eliminate_zeros()
    mass = np.bincount(tri.ravel(), weights=np.repeat(area / 3, 3), minlength=len(points))
    if (not np.isfinite(stiffness.data).all() or not np.isfinite(mass).all()
            or np.any(mass <= 0) or not np.isfinite(area.sum())):
        raise ValueError('Finite stiffness and positive mass required for every supplied vertex')
    # Centering avoids introducing a large arbitrary translation into the test.
    affine_load = stiffness @ (points - points[0])
    constant_load = stiffness @ np.ones(len(points))
    if not np.isfinite(affine_load).all() or not np.isfinite(constant_load).all():
        raise ValueError('Metric diagnostic overflow')
    sparse = stiffness.tocoo()
    metrics = {'vertices': len(points), 'triangles': len(tri),
        'chart_area': float(area.sum()), 'length_unit': units,
        'interior_vertices': len(interior), 'boundary_vertices': len(boundary),
        'minimum_relative_area': float(relative_area.min()),
        'constant_stiffness_defect': float(np.max(np.abs(constant_load))),
        'affine_interior_defect': float(np.max(np.abs(affine_load[interior]))) if len(interior) else None,
        'orientation_counts': [int(np.count_nonzero(area2 > 0)), int(np.count_nonzero(area2 < 0))],
        'positive_offdiagonal_entries': int(np.count_nonzero((sparse.row != sparse.col) & (sparse.data > 0)))}
    return {'stiffness_rows': sparse.row.copy(), 'stiffness_columns': sparse.col.copy(),
        'stiffness_values': sparse.data.copy(), 'stiffness_shape': list(stiffness.shape),
        'lumped_mass': mass, 'triangle_areas': area, 'boundary_edges': boundary_edges,
        'boundary_vertices': boundary, 'interior_vertices': interior,
        'interior_affine_load': affine_load[interior], 'public_metrics': metrics,
        'metric': {'type': 'euclidean_planar', 'frame': frame, 'length_unit': units,
            'stiffness_units': 'dimensionless', 'mass_units': 'length^2',
            'mass_inverse_stiffness_units': 'length^-2',
            'squared_laplacian_matrix_units': 'length^-2',
            'affine_interior_defect_units': 'length', 'constant_stiffness_defect_units': 'dimensionless',
            'relative_area_tolerance': float(relative_area_tolerance),
            'sign': 'Positive semidefinite stiffness: integrated gradient dot gradient'},
        'limits': 'Supplied Euclidean 2D chart only; no intrinsic 3D metric, anatomical qualification, global overlap test or target admission. Boundary stiffness rows include flux. Interior affine reproduction and edge orientation do not approve appearance or ensure nonnegative interpolation weights.'}

def surface_fem_metric(positions, triangles, *, units, frame, relative_area_tolerance):
    """Assemble the intrinsic P1 stiffness and lumped area mass of a 3D triangle surface.

    Each element is the planar element in its own triangle plane, so the operator
    measures lengths along the recorded surface instead of in a projection; a planar
    chart of a steep or curved region distorts that metric. Same outputs as
    planar_fem_metric. Linear functions of ambient coordinates are harmonic only on
    a flat patch: their interior load is the discrete mean-curvature normal, reported
    as curvature, not as an error.
    """
    from scipy.sparse import coo_matrix

    points, tri = np.asarray(positions), np.asarray(triangles)
    if (points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in 'fiu'
            or not 3 <= len(points) <= 100000 or not np.isfinite(points).all()
            or tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in 'iu'
            or not 1 <= len(tri) <= 200000 or np.any(tri < 0) or np.any(tri >= len(points))):
        raise ValueError('Finite 3D positions and bounded valid integer triangles required')
    if (not isinstance(units, str) or not units.strip()
            or not isinstance(frame, str) or not frame.strip()
            or type(relative_area_tolerance) not in (int, float)
            or not np.isfinite(relative_area_tolerance) or not 0 < relative_area_tolerance < 1):
        raise ValueError('Explicit position units, frame and dimensionless relative-area tolerance required')
    points, tri = points.astype(float), tri.astype(np.int64)
    if len(np.unique(np.sort(tri, axis=1), axis=0)) != len(tri):
        raise ValueError('Duplicate triangles do not define a surface metric')
    p = points[tri]
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        normal = np.cross(a, b); area2 = np.linalg.norm(normal, axis=1)
        longest2 = np.maximum.reduce([np.sum(a*a, axis=1), np.sum(b*b, axis=1), np.sum((b-a)**2, axis=1)])
        relative_area = area2 / longest2
    if (not np.isfinite(relative_area).all() or not np.isfinite(area2).all()
            or np.any(relative_area <= relative_area_tolerance)):
        raise ValueError('Degenerate or ill-conditioned surface triangle under the declared area tolerance')

    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    unique, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    if np.any(counts > 2):
        raise ValueError('Nonmanifold surface edge; qualify a manifold patch')
    # Winding does not change intrinsic stiffness; mixed winding is reported, not refused.
    direction = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    inconsistent = int(np.count_nonzero((counts == 2) & (np.bincount(inverse, weights=direction, minlength=len(unique)) != 0)))
    boundary_edges = unique[counts == 1]
    boundary = np.unique(boundary_edges)
    interior = np.setdiff1d(np.arange(len(points)), boundary)

    # Local orthonormal element frames: the planar element in each triangle's own plane.
    u = a / np.linalg.norm(a, axis=1, keepdims=True)
    v = np.cross(normal / area2[:, None], u)
    local = np.stack([np.zeros((len(tri), 2)),
                      np.stack([np.sum(a*u, axis=1), np.zeros(len(tri))], axis=1),
                      np.stack([np.sum(b*u, axis=1), np.sum(b*v, axis=1)], axis=1)], axis=1)
    gradients = np.stack([
        np.stack([local[:, 1, 1]-local[:, 2, 1], local[:, 2, 0]-local[:, 1, 0]], axis=1),
        np.stack([local[:, 2, 1]-local[:, 0, 1], local[:, 0, 0]-local[:, 2, 0]], axis=1),
        np.stack([local[:, 0, 1]-local[:, 1, 1], local[:, 1, 0]-local[:, 0, 0]], axis=1)
    ], axis=1) / area2[:, None, None]
    area = area2 / 2
    element = area[:, None, None] * np.einsum('tik,tjk->tij', gradients, gradients)
    stiffness = coo_matrix((element.ravel(),
        (np.repeat(tri, 3, axis=1).ravel(), np.tile(tri, (1, 3)).ravel())),
        shape=(len(points), len(points))).tocsr()
    stiffness.eliminate_zeros()
    mass = np.bincount(tri.ravel(), weights=np.repeat(area / 3, 3), minlength=len(points))
    if (not np.isfinite(stiffness.data).all() or not np.isfinite(mass).all()
            or np.any(mass <= 0) or not np.isfinite(area.sum())):
        raise ValueError('Finite stiffness and positive mass required for every supplied vertex')
    curvature_load = stiffness @ (points - points[0])
    constant_load = stiffness @ np.ones(len(points))
    if not np.isfinite(curvature_load).all() or not np.isfinite(constant_load).all():
        raise ValueError('Metric diagnostic overflow')
    sparse = stiffness.tocoo()
    # K x = 2 H n A at interior vertices (lumped area A): report the discrete mean curvature |H|.
    mean_curvature = (np.linalg.norm(curvature_load[interior], axis=1) / (2 * mass[interior])) if len(interior) else None
    metrics = {'vertices': len(points), 'triangles': len(tri),
        'surface_area': float(area.sum()), 'length_unit': units,
        'interior_vertices': len(interior), 'boundary_vertices': len(boundary),
        'minimum_relative_area': float(relative_area.min()),
        'constant_stiffness_defect': float(np.max(np.abs(constant_load))),
        'interior_mean_curvature_max': float(mean_curvature.max()) if len(interior) else None,
        'inconsistently_wound_edges': inconsistent,
        'positive_offdiagonal_entries': int(np.count_nonzero((sparse.row != sparse.col) & (sparse.data > 0)))}
    return {'stiffness_rows': sparse.row.copy(), 'stiffness_columns': sparse.col.copy(),
        'stiffness_values': sparse.data.copy(), 'stiffness_shape': list(stiffness.shape),
        'lumped_mass': mass, 'triangle_areas': area, 'boundary_edges': boundary_edges,
        'boundary_vertices': boundary, 'interior_vertices': interior,
        'interior_curvature_load': curvature_load[interior], 'public_metrics': metrics,
        'metric': {'type': 'intrinsic_surface_p1', 'frame': frame, 'length_unit': units,
            'stiffness_units': 'dimensionless', 'mass_units': 'length^2',
            'mass_inverse_stiffness_units': 'length^-2',
            'squared_laplacian_matrix_units': 'length^-2',
            'interior_mean_curvature_units': 'length^-1', 'constant_stiffness_defect_units': 'dimensionless',
            'relative_area_tolerance': float(relative_area_tolerance),
            'sign': 'Positive semidefinite stiffness: integrated surface gradient dot gradient'},
        'limits': 'Recorded piecewise-linear surface only; no smooth-surface, anatomical or correspondence qualification. Boundary stiffness rows include flux. Ambient-coordinate loads measure discrete curvature, not error. Obtuse elements can give signed weights; reproduction checks and orientation do not approve appearance.'}

def _arap_setup(rest, start, tri, mask, units, frame, relative_area_tolerance):
    """The as-rigid-as-possible core shared by rigid_deform and conform_to_surface: the patch's own vertices, free and
    held sets, clamped intrinsic cotangent edge weights of the reference and their Laplacian."""
    from scipy.sparse import coo_matrix

    n = len(rest); tri = tri.astype(np.int64); used = np.unique(tri)
    local = np.full(n, -1, dtype=np.int64); local[used] = np.arange(len(used))
    metric = surface_fem_metric(rest[used], local[tri], units=units, frame=frame, relative_area_tolerance=relative_area_tolerance)
    held_local = mask.astype(bool)[used]
    free = np.flatnonzero(~held_local); fixed = np.flatnonzero(held_local)
    if not len(free) or not len(fixed):
        raise ValueError('Both free and held vertices are required in the patch')
    boundary = np.zeros(len(used), bool); boundary[np.asarray(metric['boundary_vertices'], dtype=np.int64)] = True
    if boundary[free].any():
        raise ValueError('Free vertices must be interior to the patch; hold its boundary')
    # Cotangent edge weights are the negated off-diagonal P1 stiffness entries of the reference surface.
    rows, cols, values = (np.asarray(metric[k]) for k in ('stiffness_rows', 'stiffness_columns', 'stiffness_values'))
    off = rows != cols
    i, j, w = rows[off].astype(np.int64), cols[off].astype(np.int64), -values[off].astype(float)
    positive = w[w > 0]
    floor = 1e-3 * float(positive.mean()) if len(positive) else 1e-12
    clamped = int((w < floor).sum()); w = np.maximum(w, floor)
    m = len(used); p = rest[used].astype(float); x = start[used].astype(float).copy()
    degree = np.bincount(i, weights=w, minlength=m)
    laplacian = (coo_matrix((-w, (i, j)), shape=(m, m)) + coo_matrix((degree, (np.arange(m), np.arange(m))), shape=(m, m))).tocsr()
    return tri, used, free, fixed, i, j, w, clamped, m, p, x, degree, laplacian

def _arap_rotations(i, j, w, edges, y, m):
    """Per-vertex best rotations of the reference edges onto the current ones (reflections removed)."""
    covariance = np.zeros((m, 3, 3))
    np.add.at(covariance, i, w[:, None, None] * edges[:, :, None] * (y[i] - y[j])[:, None, :])
    u, _, vt = np.linalg.svd(covariance)
    r = np.einsum('nji,nkj->nik', vt, u)
    flip = np.linalg.det(r) < 0
    if flip.any():
        u = u.copy(); u[flip, :, -1] *= -1; r[flip] = np.einsum('nji,nkj->nik', vt[flip], u[flip])
    return r

def _arap_right(i, j, w, edges, r, m):
    right = np.zeros((m, 3)); np.add.at(right, i, .5 * w[:, None] * np.einsum('nab,nb->na', r[i] + r[j], edges))
    return right

def rigid_deform(reference, initial, triangles, held, *, units, frame, relative_area_tolerance,
                 iterations=50, tolerance=1e-9, compressed_below=.5, targets=None, target_weights=None,
                 interval_axis=None, lower=None, upper=None, interval_weight=1e3, project_active=True):
    """As-rigid-as-possible deformation of a patch: free vertices keep the reference shape up to local rotations.

    Held vertices take their `initial` positions exactly (moved handles and preserved material alike). Every free
    vertex minimizes the as-rigid-as-possible energy (Sorkine and Alexa 2007) with the intrinsic cotangent weights
    of the reference surface, alternating per-vertex best rotations with a sparse global solve, starting from its
    `initial` position. Unlike the linear interpolation of relax_displacement, material may rotate, so large handle
    moves bend the patch instead of folding or creasing it. The reference must itself be fold-free: preserving a
    folded shape preserves its folds. Negative cotangent weights (obtuse elements) are clamped to a small positive
    value and counted. Free vertices must be interior to the supplied patch; hold its boundary.

    Optional soft targets add target_weights[i] * degree_i * |x_i - targets[i]|^2 for free vertices, where degree_i is
    the vertex's summed cotangent weight, so a weight of 1 pulls about as strongly as the local shape term. Use them to
    keep an achieved shape away from a correction without the seam a hard held boundary makes: zero weight near the
    material being replaced, rising with distance from it.

    Optional intervals keep each free vertex's coordinate along `interval_axis` (0, 1 or 2) inside
    [lower[i], upper[i]] (NaN or an infinite value leaves that side open), for example a guide's depth band. The
    vertices outside their interval form an active set pulled onto the violated bound by a penalty of
    interval_weight * degree_i in that coordinate only, re-solved with the rotations until the set stops changing; a
    vertex the solve keeps inside leaves the set, and the other two coordinates are never pulled. With
    project_active (the default) the active vertices finish exactly on their bound (the penalty alone leaves them
    outside by about force / weight). A small interval_weight without projection makes the band a soft pull that the
    shape term smooths: the material follows the band's volume instead of tracing a steep edge of it.
    """
    from scipy.sparse import diags
    from scipy.sparse.linalg import factorized
    from .construction_diagnostics import compare_stretch

    rest, start, tri = np.asarray(reference), np.asarray(initial), np.asarray(triangles)
    mask = np.asarray(held)
    if (rest.shape != start.shape or rest.ndim != 2 or rest.shape[1:] != (3,) or not np.isfinite(start).all()
            or not np.isfinite(rest).all() or mask.shape != (len(rest),) or mask.dtype.kind not in 'biu'):
        raise ValueError('Corresponding finite reference/initial positions and one held flag per vertex required')
    if not (int(iterations) >= 1 and np.isfinite(tolerance) and tolerance >= 0 and 0 < compressed_below < 1):
        raise ValueError('Require iterations >= 1, a finite nonnegative tolerance and 0 < compressed_below < 1')
    if tri.ndim != 2 or tri.shape[1:] != (3,) or tri.dtype.kind not in 'iu' or not len(tri) or tri.min() < 0 or tri.max() >= len(rest):
        raise ValueError('Patch triangles must index the supplied vertices')
    if (targets is None) != (target_weights is None):
        raise ValueError('Soft targets need both targets and target_weights')
    if targets is not None:
        targets, target_weights = np.asarray(targets, float), np.asarray(target_weights, float)
        if (targets.shape != rest.shape or target_weights.shape != (len(rest),) or not np.isfinite(targets).all()
                or not np.isfinite(target_weights).all() or (target_weights < 0).any()):
            raise ValueError('Soft targets need one finite position and one finite nonnegative weight per vertex')
    axis = None
    if interval_axis is not None or lower is not None or upper is not None:
        if interval_axis is None or lower is None or upper is None or isinstance(interval_axis, bool) or interval_axis not in (0, 1, 2):
            raise ValueError('Intervals need interval_axis 0, 1 or 2 and one lower and one upper bound per vertex')
        axis = int(interval_axis)
        low, high = np.asarray(lower, float), np.asarray(upper, float)
        if low.shape != (len(rest),) or high.shape != (len(rest),):
            raise ValueError('Intervals need interval_axis 0, 1 or 2 and one lower and one upper bound per vertex')
        low, high = np.where(np.isnan(low), -np.inf, low), np.where(np.isnan(high), np.inf, high)
        if (low > high).any() or (low == np.inf).any() or (high == -np.inf).any():
            raise ValueError('Each interval needs lower <= upper')
        if not (np.isfinite(interval_weight) and interval_weight > 0):
            raise ValueError('A finite positive interval_weight is required')
        if not isinstance(project_active, bool):
            raise ValueError('project_active must be True or False')
    tri, used, free, fixed, i, j, w, clamped, m, p, x, degree, laplacian = _arap_setup(
        rest, start, tri, mask, units, frame, relative_area_tolerance)
    soft = np.zeros(m) if targets is None else target_weights[used] * degree
    goal = np.zeros((m, 3)) if targets is None else targets[used]
    solve = factorized((laplacian + diags(soft))[free][:, free].tocsc()); coupling = laplacian[free][:, fixed]
    edges = p[i] - p[j]
    energies = []
    is_free = np.zeros(m, bool); is_free[free] = True
    if axis is not None:
        low_l, high_l = low[used], high[used]
        bounded = is_free & (np.isfinite(low_l) | np.isfinite(high_l))
        penalty = float(interval_weight) * degree
    active = np.zeros(m, bool); bound = np.zeros(m); solve_axis, active_solved = None, None

    def outside(v):
        return bounded & ((v < low_l) | (v > high_l))

    def violation(v):
        return np.where(bounded, np.maximum(np.maximum(low_l - v, v - high_l), 0.), 0.)

    def rotations(y):
        return _arap_rotations(i, j, w, edges, y, m)

    def energy(y, r):
        value = float((w * np.sum(((y[i] - y[j]) - np.einsum('nab,nb->na', r[i], edges)) ** 2, axis=1)).sum()
                      + (soft[free] * np.sum((y[free] - goal[free]) ** 2, axis=1)).sum())
        return value + (float((penalty[active] * (y[active, axis] - bound[active]) ** 2).sum()) if active.any() else 0.)

    if axis is not None:
        before_violation = violation(x[:, axis])
        active = outside(x[:, axis]); bound = np.where(x[:, axis] < low_l, low_l, np.where(active, high_l, 0.))
    converged, set_changes = False, 0
    for _ in range(int(iterations)):
        r = rotations(x)
        right = _arap_right(i, j, w, edges, r, m)
        right += soft[:, None] * goal
        for k in range(3):
            if k == axis and active.any():
                pulled = np.where(active, penalty, 0.)
                if active_solved is None or not np.array_equal(active_solved, active):
                    solve_axis = factorized((laplacian + diags(soft + pulled))[free][:, free].tocsc()); active_solved = active.copy()
                x[free, k] = solve_axis(right[free, k] + (pulled * bound)[free] - coupling @ x[fixed, k])
            else:
                x[free, k] = solve(right[free, k] - coupling @ x[fixed, k])
        energies.append(energy(x, rotations(x)))
        changed = False
        if axis is not None:
            # Vertices the penalty holds stay slightly outside; those the solve keeps inside leave the set.
            now = outside(x[:, axis]); changed = not np.array_equal(now, active)
            set_changes += int(changed); active = now
            bound = np.where(x[:, axis] < low_l, low_l, np.where(active, high_l, 0.))
        if (not changed and len(energies) > 1
                and abs(energies[-2] - energies[-1]) <= tolerance * max(energies[-2], 1e-300)):
            converged = True; break
    if not np.isfinite(x).all():
        raise ValueError('Rigid deformation did not produce finite positions; qualify the held set')
    if axis is not None:
        penalty_residual = float(violation(x[:, axis])[active].max()) if active.any() else 0.
        if project_active:
            x[active, axis] = bound[active]
    # Only free vertices receive recomputed positions; held and unused ones keep their exact bytes.
    deformed = start.astype(float).copy(); deformed[used[free]] = x[free]
    before = compare_stretch(rest, start, tri, compressed_below=compressed_below, limit=1)['all']
    after = compare_stretch(rest, deformed, tri, compressed_below=compressed_below, limit=1)['all']
    free_ids, fixed_ids = used[free], used[fixed]
    metrics = {'free_vertices': int(len(free_ids)), 'held_vertices': int(len(fixed_ids)), 'iterations': len(energies),
               'converged': converged, 'energy_first': energies[0], 'energy_last': energies[-1], 'clamped_weights': clamped,
               'soft_target_vertices': int((soft[free] > 0).sum()),
               'max_position_change': float(np.linalg.norm(deformed - start, axis=1).max()),
               'compressed_before': before['compressed'], 'compressed_after': after['compressed'],
               'stretched_before': before['stretched'], 'stretched_after': after['stretched'],
               'smallest_stretch_q01_before': before['smallest_stretch_q01'], 'smallest_stretch_q01_after': after['smallest_stretch_q01'],
               'normal_reversals_before': before['normal_reversals'], 'normal_reversals_after': after['normal_reversals'],
               'local_reversals_before': before['local_reversals'], 'local_reversals_after': after['local_reversals']}
    if axis is not None:
        after_violation = violation(x[:, axis])
        metrics.update({'interval_axis': axis, 'interval_vertices': int(bounded.sum()), 'interval_active': int(active.sum()),
                        'interval_outside_before': int((before_violation > 0).sum()), 'interval_outside_after': int((after_violation > 0).sum()),
                        'interval_max_violation_before': float(before_violation.max()),
                        'interval_max_violation_after': float(after_violation.max()),
                        'interval_penalty_residual': penalty_residual, 'interval_set_changes': set_changes,
                        'interval_projected': project_active})
    return {'delta': deformed - start, 'deformed': deformed, 'free_vertices': free_ids, 'held_vertices': fixed_ids,
            'energies': energies, 'public_metrics': metrics,
            'objective': 'As-rigid-as-possible energy of the reference shape with intrinsic cotangent weights, plus optional '
                         'degree-scaled soft position targets and interval penalties on one axis; held vertices exact',
            'limits': 'Shape preservation of the chosen reference only: no guide, depth, anatomical or appearance qualification '
                      'beyond the supplied intervals, which bound one coordinate and fit nothing inside them. '
                      'A folded reference keeps its folds; local minima depend on the initial positions; the held set is an explicit owner choice.'}

def _qualify_support(positions, triangles, relative_area_tolerance):
    """An oriented support surface: nondegenerate, manifold, consistently wound triangles; its components, area-weighted
    vertex normals and open-boundary edges and vertices."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    co, tri = np.asarray(positions), np.asarray(triangles)
    if (co.ndim != 2 or co.shape[1:] != (3,) or co.dtype.kind not in 'fiu' or not np.isfinite(co).all()
            or tri.ndim != 2 or tri.shape[1:] != (3,) or tri.dtype.kind not in 'iu' or not len(tri)
            or tri.min() < 0 or tri.max() >= len(co)):
        raise ValueError('A finite support surface with triangles indexing its positions is required')
    co, tri = co.astype(float), tri.astype(np.int64)
    if len(np.unique(np.sort(tri, axis=1), axis=0)) != len(tri):
        raise ValueError('Duplicate support triangles')
    a, b = co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]]
    normal = np.cross(a, b); area2 = np.linalg.norm(normal, axis=1)
    longest2 = np.maximum.reduce([np.sum(a*a, 1), np.sum(b*b, 1), np.sum((b-a)**2, 1)])
    if np.any(area2 <= relative_area_tolerance * longest2):
        raise ValueError('Degenerate support triangle under the declared area tolerance')
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    unique, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    if np.any(counts > 2):
        raise ValueError('Nonmanifold support edge; a signed offset needs a manifold support')
    direction = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    if np.any((counts == 2) & (np.bincount(inverse.ravel(), weights=direction, minlength=len(unique)) != 0)):
        raise ValueError('Inconsistently wound support: a signed offset needs one side of the surface; rewind it')
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(co), len(co)))
    _, vertex_component = connected_components(graph, directed=False)
    component = np.unique(vertex_component[tri[:, 0]], return_inverse=True)[1].ravel()
    vertex_normal = np.zeros_like(co)
    for k in range(3):
        np.add.at(vertex_normal, tri[:, k], normal)
    boundary_edges = unique[counts == 1]
    boundary_vertex = np.zeros(len(co), bool); boundary_vertex[boundary_edges.ravel()] = True
    edge_key = set((boundary_edges[:, 0] * len(co) + boundary_edges[:, 1]).tolist())
    return {'positions': co, 'triangles': tri, 'face_normal': normal / area2[:, None], 'vertex_normal': vertex_normal,
            'component': component, 'components': int(component.max()) + 1, 'boundary_vertex': boundary_vertex,
            'boundary_edge_key': edge_key, 'size': float(np.linalg.norm(np.ptp(co[np.unique(tri)], axis=0)))}

def _support_query(support, points):
    """Closest support point of each point, the offset along the interpolated support normal there (the winding's side
    is positive), the distance across the support's open boundary and the support component."""
    from .geometry import closest_points
    hit = closest_points(points, support['positions'], support['triangles'])
    t = hit['triangles']; bary = hit['barycentric']; corners = support['triangles'][t]
    normal = np.einsum('nk,nkd->nd', bary, support['vertex_normal'][corners])
    length = np.linalg.norm(normal, axis=1)
    face = support['face_normal'][t]
    normal = np.where(length[:, None] > 1e-12, normal / np.maximum(length, 1e-300)[:, None], face)
    offset_vector = np.asarray(points, float) - hit['points']
    offset = np.sum(offset_vector * normal, axis=1)
    # On the open boundary when the closest point is on a boundary edge (one barycentric zero) or boundary vertex.
    zero = bary <= 1e-9; nzero = zero.sum(axis=1)
    on_boundary = np.zeros(len(t), bool)
    at_vertex = nzero == 2
    if at_vertex.any():
        on_boundary[at_vertex] = support['boundary_vertex'][corners[at_vertex, np.argmax(bary[at_vertex], axis=1)]]
    on_edge = np.flatnonzero(nzero == 1)
    if len(on_edge):
        k = np.argmax(zero[on_edge], axis=1)
        e0, e1 = corners[on_edge, (k + 1) % 3], corners[on_edge, (k + 2) % 3]
        key = np.minimum(e0, e1) * len(support['positions']) + np.maximum(e0, e1)
        on_boundary[on_edge] = np.fromiter((q in support['boundary_edge_key'] for q in key.tolist()), bool, len(key))
    across = np.linalg.norm(offset_vector - face * np.sum(offset_vector * face, axis=1)[:, None], axis=1)
    return {'closest': hit['points'], 'distance': hit['distances'], 'normal': normal, 'offset': offset,
            'beyond': np.where(on_boundary, across, 0.), 'component': support['component'][t], 'triangle': t}

def conform_to_surface(reference, initial, triangles, held, support_positions, support_triangles, *, units, frame,
                       relative_area_tolerance, lower=0., upper=0., support_weights=1., band_weight=1e3, iterations=50,
                       tolerance=1e-9, compressed_below=.5, project_active=True, distance_tolerance=None,
                       position_tolerance=None, support_domains=None, support_assignment=None, qualified_domains=None,
                       ordered_charts=None, ordered_max_iterations=100, ordered_cell_mode='fixed'):
    """As-rigid-as-possible deformation of a patch whose free vertices are kept on (or within an offset band of) an
    arbitrary oriented triangle support surface, measured along the support's own normal.

    The shape term, held and free sets and the report are those of rigid_deform. Each iteration every free vertex with
    a positive support weight is matched to its exact closest point on the support (complete search) and the support's
    area-weighted vertex normals interpolated there; its signed offset along that normal (positive on the side the
    support's winding faces) should lie in [lower, upper]. A vertex outside is pulled onto the violated bound by a penalty
    band_weight * support_weight * degree on that normal component only (a 3x3 block n n^T in one coupled XYZ solve), so
    its position along the surface is left to the shape term. Closest points, normals and the active set are re-queried
    after every solve. The solve has converged when the set stops changing, the energy settles (relative `tolerance`)
    and no vertex moved further than `position_tolerance` in the last step (default: `distance_tolerance`, itself by
    default 1e-6 of the support's size); with no weighted free vertex it is exactly rigid_deform, criteria included.
    With project_active every free vertex still outside its band, whatever its positive weight, then moves onto the
    violated bound along the normal, re-queried three times; every measure is taken after that projection. Convergence
    of the solve and support of the result are reported separately.

    Unlike rigid_deform's intervals on one coordinate, the constraint does not weaken where the support turns away
    from an axis. It cannot create area: surplus material is compressed along the surface (reported), and a patch that
    is pushed past the support's open boundary slides off it (reported as beyond the boundary, not as supported).

    Optional assigned mode requires all three of support_domains (one integer label per support triangle),
    support_assignment (one domain label per candidate vertex; -1 only for unweighted/unused vertices) and
    qualified_domains (explicit caller-qualified labels). Each used domain must be one connected support component.
    Weighted vertices search only their assigned domain, with independent normals, throughout this same coupled solve.
    Assignment cannot qualify anatomy or prevent boundary escape; assignment_report distinguishes measured support
    from unknown/outside support even when the normal-band residual is zero. No raw section curve is converted here.

    Optional ordered_charts adds caller-declared source triangle cells, initial barycentric correspondence and
    connected chart faces to assigned mode. The coupled global step solves for interior barycentrics within those
    cells, enforcing positive mapped face area and the explicitly fixed initial UV footprint boundary. Chart vertices
    must initially realize their source coordinates within distance_tolerance; zero must lie in their normal band.
    Held positions stay exact. See the operator page for the bounded disk/cell contract and blocked-step semantics.
    With ordered_cell_mode='chart', interior UV coordinates may cross actual source cells in the same declared disk.
    Their piecewise source lifts are exact; initial and fixed positions must realize correspondence within roundoff.
    Fixed boundaries and connected UV area bounds remain in force. This does not qualify a self-crossing 3D source.
    """
    from scipy.sparse import coo_matrix, kron, identity
    from scipy.sparse.linalg import factorized
    from .construction_diagnostics import compare_stretch

    rest, start, tri = np.asarray(reference), np.asarray(initial), np.asarray(triangles)
    mask = np.asarray(held)
    if (rest.shape != start.shape or rest.ndim != 2 or rest.shape[1:] != (3,) or not np.isfinite(start).all()
            or not np.isfinite(rest).all() or mask.shape != (len(rest),) or mask.dtype.kind not in 'biu'):
        raise ValueError('Corresponding finite reference/initial positions and one held flag per vertex required')
    if not (int(iterations) >= 1 and np.isfinite(tolerance) and tolerance >= 0 and 0 < compressed_below < 1):
        raise ValueError('Require iterations >= 1, a finite nonnegative tolerance and 0 < compressed_below < 1')
    if tri.ndim != 2 or tri.shape[1:] != (3,) or tri.dtype.kind not in 'iu' or not len(tri) or tri.min() < 0 or tri.max() >= len(rest):
        raise ValueError('Patch triangles must index the supplied vertices')
    n = len(rest)
    low, high = (np.broadcast_to(np.asarray(v, float), (n,)).copy() for v in (lower, upper))
    weight = np.broadcast_to(np.asarray(support_weights, float), (n,)).copy()
    low, high = np.where(np.isnan(low), -np.inf, low), np.where(np.isnan(high), np.inf, high)
    if (low > high).any() or (low == np.inf).any() or (high == -np.inf).any():
        raise ValueError('Each offset band needs lower <= upper')
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError('Support weights must be finite and nonnegative')
    if not (np.isfinite(band_weight) and band_weight > 0) or not isinstance(project_active, bool):
        raise ValueError('A finite positive band_weight and a boolean project_active are required')
    assigned = any(v is not None for v in (support_domains, support_assignment, qualified_domains))
    domains = {}
    if not assigned:
        support = _qualify_support(support_positions, support_triangles, relative_area_tolerance)
    else:
        if any(v is None for v in (support_domains, support_assignment, qualified_domains)):
            raise ValueError('Assigned support needs domains, assignment and explicit qualified_domains together')
        labels, assignment, qualified = map(np.asarray, (support_domains, support_assignment, qualified_domains))
        sc, st = np.asarray(support_positions), np.asarray(support_triangles)
        if (sc.ndim != 2 or sc.shape[1:] != (3,) or sc.dtype.kind not in 'fiu' or not np.isfinite(sc).all()
                or st.ndim != 2 or st.shape[1:] != (3,) or st.dtype.kind not in 'iu' or not len(st)
                or st.min() < 0 or st.max() >= len(sc)):
            raise ValueError('Finite source positions and actual support triangle indices required')
        if (labels.shape != (len(st),) or labels.dtype.kind not in 'iu' or np.any(labels < 0)
                or assignment.shape != (n,) or assignment.dtype.kind not in 'iu' or np.any(assignment < -1)
                or qualified.ndim != 1 or qualified.dtype.kind not in 'iu'
                or any(np.any(v > np.iinfo(np.int64).max) for v in (labels, assignment, qualified))
                or len(np.unique(qualified)) != len(qualified) or not np.isin(qualified, labels).all()):
            raise ValueError('Integer triangle domains, vertex assignments and unique known qualified domain IDs required')
        watched_ids = np.unique(tri); watched_ids = watched_ids[weight[watched_ids] > 0]
        if not np.isin(assignment[watched_ids], qualified).all():
            raise ValueError('Every weighted patch vertex, including held vertices, needs a qualified assigned domain')
        for label in np.unique(assignment[watched_ids]):
            triangle_ids = np.flatnonzero(labels == label)
            source_ids, local = np.unique(st[triangle_ids], return_inverse=True)
            part = _qualify_support(sc[source_ids], local.reshape(-1, 3), relative_area_tolerance)
            if part['components'] != 1:
                raise ValueError('Each assigned domain must be one connected component; label components separately')
            part['original_triangle_ids'] = triangle_ids
            domains[int(label)] = part
        # Empty weighted scope remains ARAP, just as a zero-weight single support does.
        support = {'size': min((d['size'] for d in domains.values()), default=1.), 'components': len(domains)}
    tol = 1e-6 * support['size'] if distance_tolerance is None else float(distance_tolerance)
    step_tol = tol if position_tolerance is None else float(position_tolerance)
    if not (np.isfinite(tol) and tol >= 0 and np.isfinite(step_tol) and step_tol >= 0):
        raise ValueError('Finite nonnegative distance and position tolerances are required')

    tri, used, free, fixed, i, j, w, clamped, m, p, x, degree, laplacian = _arap_setup(
        rest, start, tri, mask, units, frame, relative_area_tolerance)
    low_l, high_l, weight_l = low[used], high[used], weight[used]
    is_free = np.zeros(m, bool); is_free[free] = True
    constrained = is_free & (weight_l > 0)
    watched = weight_l > 0                          # held ones are measured for conflicts, never moved
    kappa = float(band_weight) * weight_l * degree
    edges = p[i] - p[j]
    solve = factorized(laplacian[free][:, free].tocsc()); coupling = laplacian[free][:, fixed]
    stiffness3 = kron(laplacian[free][:, free], identity(3), format='csr')
    position_in_free = np.full(m, -1, np.int64); position_in_free[free] = np.arange(len(free))
    order = None
    if ordered_cell_mode not in ('fixed', 'chart') or (ordered_cell_mode == 'chart' and ordered_charts is None):
        raise ValueError('ordered_cell_mode must be fixed or chart; chart mode requires ordered_charts')
    if ordered_charts is not None:
        if not assigned:
            raise ValueError('Ordered source charts require explicit assigned support domains')
        from .ordered_fitting import OrderedFit, ChartOrderedFit
        order_type = ChartOrderedFit if ordered_cell_mode == 'chart' else OrderedFit
        order = order_type(ordered_charts, rest, start, tri, used, free, mask, sc.astype(float), st,
            labels, assignment, qualified, low, high, weight, tol, ordered_max_iterations)

    def query(y, which):
        out = {'offset': np.full(m, np.nan), 'normal': np.zeros((m, 3)), 'closest': np.full((m, 3), np.nan),
               'distance': np.full(m, np.nan), 'beyond': np.zeros(m), 'component': np.full(m, -1)}
        ids = np.flatnonzero(which)
        if len(ids):
            if not assigned:
                q = _support_query(support, y[ids])
                for key in out:
                    out[key][ids] = q[key]
            else:
                out['triangle'] = np.full(m, -1, np.int64)
                for label, part in domains.items():
                    selected = ids[assignment[used[ids]] == label]
                    if order is not None:
                        selected = selected[order.owner[used[selected]] < 0]
                    if not len(selected):
                        continue
                    q = _support_query(part, y[selected])
                    if any(not np.isfinite(q[k]).all() for k in ('closest', 'normal', 'offset', 'distance', 'beyond')):
                        raise ValueError('Assigned support query is numerically unresolved')
                    q['component'] = np.full(len(selected), label)
                    q['triangle'] = part['original_triangle_ids'][q['triangle']]
                    for key in out:
                        out[key][selected] = q[key]
                if order is not None:
                    order.query(y, which, domains, assignment, out)
        elif assigned:
            out['triangle'] = np.full(m, -1, np.int64)
        return out

    def residual(q):
        return np.where(watched, np.nan_to_num(np.maximum(np.maximum(low_l - q['offset'], q['offset'] - high_l), 0.)), 0.)

    def constraint(q):
        # Active: outside the band along the normal. The penalty's plane: n . y = n . closest + violated bound.
        active = constrained & ((q['offset'] < low_l) | (q['offset'] > high_l))
        if order is not None:
            # Ordered variables already realize their declared source cells. Adding a
            # redundant normal penalty can only amplify floating-point residuals.
            active &= order.owner[used] < 0
        bound = np.where(q['offset'] < low_l, low_l, high_l)
        level = np.where(active, np.sum(q['normal'] * q['closest'], axis=1) + np.where(active, bound, 0.), 0.)
        return active, level

    def energy(y, r, q, active, level):
        value = float((w * np.sum(((y[i] - y[j]) - np.einsum('nab,nb->na', r[i], edges)) ** 2, axis=1)).sum())
        if active.any():
            value += float((kappa[active] * (np.sum(q['normal'][active] * y[active], axis=1) - level[active]) ** 2).sum())
        return value

    q = query(x, watched); first_query = q
    before_residual, before_beyond = residual(q), q['beyond'].copy()
    initial_component = q['component'].copy()
    active, level = constraint(q)
    energies, converged, set_changes, component_changes, last_move = [], False, 0, 0, 0.
    for _ in range(int(iterations) if order is None or order.initial_valid else 0):
        r = _arap_rotations(i, j, w, edges, x, m)
        right = _arap_right(i, j, w, edges, r, m)
        previous = x.copy()
        if active.any():
            # Coupled XYZ solve: the normal penalty is a 3x3 block that leaves the tangential directions free.
            ids = np.flatnonzero(active); at = position_in_free[ids]
            block = kappa[ids, None, None] * q['normal'][ids, :, None] * q['normal'][ids, None, :]
            rows = (3 * at[:, None, None] + np.arange(3)[None, :, None]).repeat(3, axis=2)
            cols = (3 * at[:, None, None] + np.arange(3)[None, None, :]).repeat(3, axis=1)
            system = stiffness3 + coo_matrix((block.ravel(), (rows.ravel(), cols.ravel())), shape=stiffness3.shape)
            load = right[free] - coupling @ x[fixed]
            load[at] += (kappa[ids] * level[ids])[:, None] * q['normal'][ids]
            if order is None:
                x[free] = factorized(system.tocsc())(load.ravel()).reshape(-1, 3)
        else:
            if order is None:
                for k in range(3):
                    x[free, k] = solve(right[free, k] - coupling @ x[fixed, k])
            else:
                system, load = stiffness3, right[free] - coupling @ x[fixed]
        inner_settled = True
        if order is not None:
            x, inner_settled = order.solve(system, load, x)
        energies.append(energy(x, _arap_rotations(i, j, w, edges, x, m), q, active, level))
        last_move = float(np.linalg.norm(x - previous, axis=1).max())
        fresh = query(x, watched)
        component_changes += int(np.count_nonzero(constrained & (fresh['component'] != q['component'])))
        q = fresh
        now, level = constraint(q)
        changed = not np.array_equal(now, active); set_changes += int(changed); active = now
        # Closest points can keep sliding on an energy plateau: with a support the last step must be small too.
        if (inner_settled and not changed and len(energies) > 1
                and abs(energies[-2] - energies[-1]) <= tolerance * max(energies[-2], 1e-300)
                and (not constrained.any() or last_move <= step_tol)):
            converged = True; break
        if order is not None and order.blocked:
            break
    if not np.isfinite(x).all():
        raise ValueError('Surface-constrained deformation did not produce finite positions; qualify the held set')
    penalty_residual = float(residual(q)[constrained].max()) if constrained.any() else 0.
    projection_changes, projection_moves = 0, 0.
    if project_active and (order is None or order.initial_valid):
        for _ in range(3):
            active_now, _level = constraint(q)
            if order is not None:
                active_now &= order.owner[used] < 0
            if not active_now.any():
                break
            bound = np.where(q['offset'] < low_l, low_l, high_l)
            step = ((bound - q['offset'])[active_now])[:, None] * q['normal'][active_now]
            x[active_now] += step; projection_moves = max(projection_moves, float(np.linalg.norm(step, axis=1).max()))
            fresh = query(x, watched)
            projection_changes += int(np.count_nonzero(constrained & (fresh['component'] != q['component'])))
            q = fresh
    deformed = start.astype(float).copy(); deformed[used[free]] = x[free]
    after = query(x, watched)
    after_residual = residual(after)

    # Facing is measured only on patch triangles whose three vertices have a positive weight (held ones included),
    # against the mean support normal at their closest points; the others are not measured.
    loc = np.full(n, -1, np.int64); loc[used] = np.arange(m); tri_local = loc[tri]
    measured = watched[tri_local].all(axis=1)

    def facing(y, qq):
        if not measured.any():
            return [0, 0]
        t = tri_local[measured]
        tn = np.cross(y[t[:, 1]] - y[t[:, 0]], y[t[:, 2]] - y[t[:, 0]])
        dot = np.sum(tn * qq['normal'][t].sum(axis=1), axis=1)
        return [int(np.count_nonzero(dot > 0)), int(np.count_nonzero(dot <= 0))]

    stretch_before = compare_stretch(rest, start, tri, compressed_below=compressed_below, limit=1)['all']
    stretch_after = compare_stretch(rest, deformed, tri, compressed_below=compressed_below, limit=1)['all']
    unsupported_free = constrained & ((after_residual > tol) | (after['beyond'] > tol))
    held_watch = watched & ~is_free
    held_conflict = held_watch & ((after_residual > tol) | (after['beyond'] > tol))
    free_ids, fixed_ids = used[free], used[fixed]
    c = constrained

    def tail(values, mask_):
        return (float(values[mask_].max()), float(np.percentile(values[mask_], 95))) if mask_.any() else (0., 0.)
    band_max_after, band_p95_after = tail(after_residual, c)
    switched = int(np.count_nonzero(c & (after['component'] != initial_component)))
    metrics = {'free_vertices': int(len(free_ids)), 'held_vertices': int(len(fixed_ids)),
               'support_vertices': int(c.sum()), 'unconstrained_free_vertices': int((is_free & ~c).sum()),
               'iterations': len(energies), 'converged': converged, 'energy_first': energies[0] if energies else None,
               'energy_last': energies[-1] if energies else None,
               'last_step_max_move': last_move, 'position_tolerance': step_tol, 'clamped_weights': clamped,
               'band_active': int(active.sum()), 'projection_max_move': projection_moves,
               'band_set_changes': set_changes, 'band_penalty_residual': penalty_residual, 'band_projected': project_active,
               'distance_tolerance': tol,
               'band_outside_before': int(np.count_nonzero(c & (before_residual > tol))),
               'band_outside_after': int(np.count_nonzero(c & (after_residual > tol))),
               'band_max_before': float(before_residual[c].max()) if c.any() else 0.,
               'band_max_after': band_max_after, 'band_p95_after': band_p95_after,
               'support_distance_max_after': float(np.nanmax(after['distance'][c])) if c.any() else 0.,
               'beyond_boundary_before': int(np.count_nonzero(c & (before_beyond > tol))),
               'beyond_boundary_after': int(np.count_nonzero(c & (after['beyond'] > tol))),
               'beyond_boundary_max_after': float(after['beyond'][c].max()) if c.any() else 0.,
               'unsupported_after': int(unsupported_free.sum()), 'supported_after': int((c & ~unsupported_free).sum()),
               'held_on_support': int(held_watch.sum()), 'held_conflicts': int(held_conflict.sum()),
               'held_conflict_max': float(np.maximum(after_residual, after['beyond'])[held_conflict].max()) if held_conflict.any() else 0.,
               'support_components': support['components'], 'component_switches': switched,
               'component_changes_during': component_changes, 'component_changes_projection': projection_changes,
               'patch_triangles': int(len(tri)), 'support_facing_measured_triangles': int(measured.sum()),
               'support_facing_before': facing(np.asarray(start, float)[used], first_query),
               'support_facing_after': facing(x, after),
               'max_position_change': float(np.linalg.norm(deformed - start, axis=1).max()),
               'compressed_before': stretch_before['compressed'], 'compressed_after': stretch_after['compressed'],
               'stretched_before': stretch_before['stretched'], 'stretched_after': stretch_after['stretched'],
               'smallest_stretch_q01_before': stretch_before['smallest_stretch_q01'],
               'smallest_stretch_q01_after': stretch_after['smallest_stretch_q01'],
               'normal_reversals_before': stretch_before['normal_reversals'], 'normal_reversals_after': stretch_after['normal_reversals'],
               'local_reversals_before': stretch_before['local_reversals'], 'local_reversals_after': stretch_after['local_reversals']}
    warnings = []
    if switched or component_changes or projection_changes:
        warnings.append('Closest points moved between disconnected support components; the support does not say which '
                        'part a vertex belongs to')
    if metrics['beyond_boundary_after']:
        warnings.append('Vertices lie beyond the support\'s open boundary: their normal offset does not make them supported')
    if held_conflict.any():
        warnings.append('Held vertices lie off their support band; they keep their exact positions')
    if not converged:
        warnings.append(('Iteration limit reached' if order is None else 'Solve stopped') +
                        ' before the band set, energy and positions settled')
    if measured.sum() < len(tri):
        warnings.append('Support facing measured on %d of %d patch triangles (the rest have a vertex with zero weight)'
                        % (int(measured.sum()), len(tri)))
    offset = np.full(n, np.nan); offset[used] = after['offset']
    band = np.zeros(n); band[used] = after_residual
    beyond = np.zeros(n); beyond[used] = after['beyond']
    result = {'delta': deformed - start, 'deformed': deformed, 'free_vertices': free_ids, 'held_vertices': fixed_ids,
            'energies': energies, 'support_offset': offset, 'band_residual': band, 'beyond_boundary': beyond,
            'public_metrics': metrics, 'warnings': warnings,
            'objective': 'As-rigid-as-possible energy of the reference shape with intrinsic cotangent weights, plus a '
                         'degree-scaled penalty on the offset along the support\'s interpolated normal outside [lower, upper] '
                         'at each weighted free vertex\'s exact closest support point, re-queried every solve; held vertices exact',
            'limits': 'Keeps material on the supplied support only: no guide, anatomical or appearance qualification, and no '
                      'correspondence (the closest point is not a semantic match). It cannot create area; surplus is '
                      'compressed along the surface. A folded reference keeps its folds; the support facing counts and '
                      'reversals are measures on this result, not a proof of an unfolded or self-intersection-free sheet.'}
    if assigned:
        from .construction_diagnostics import _revision
        unknown = watched & ((after_residual > tol) | (after['beyond'] > tol))
        if order is not None:
            unknown |= watched & (order.owner[used] >= 0) & ((after['distance'] > tol) | (not order.initial_valid))
        source_triangle = np.full(n, -1, np.int64); source_triangle[used] = after['triangle']
        result['assigned_support_triangle'] = source_triangle
        result['assignment_report'] = {
            'status': 'unknown' if unknown.any() else ('measured' if watched.any() else 'unmeasured'),
            'scope': 'Weighted patch vertices, including held conflicts; unweighted free vertices have no support claim',
            'supported_vertices': used[watched & ~unknown].tolist(), 'unknown_vertices': used[unknown].tolist(),
            'unconstrained_free_vertices': used[is_free & ~watched].tolist(),
            'domains': [{'id': label, 'vertices': int(np.count_nonzero(watched & (assignment[used] == label))),
                'unknown_vertices': used[unknown & (assignment[used] == label)].tolist(),
                'beyond_boundary_vertices': used[watched & (assignment[used] == label) & (after['beyond'] > tol)].tolist()}
                for label in domains],
            'input_revision': _revision(np.asarray(support_positions), np.asarray(support_triangles), labels,
                assignment, qualified, rest, start, tri, mask, weight, low, high),
            'limits': 'Caller qualification is not anatomical or appearance approval. Nearest feet stay inside the '
                      'assigned connected domain; the solve does not pull escaped material back across its boundary. '
                      'Zero normal-band residual alone is insufficient. No coverage, collision or retention verdict.'}
    if order is not None:
        result['ordered_report'] = order.report(converged)
        import hashlib
        import json
        revision = {'assigned_input': result['assignment_report']['input_revision'],
            'charts': [{k: c[k] for k in ('array_sha256', 'minimum_area_ratio')} for c in result['ordered_report']['charts']],
            'numerics': result['ordered_report']['numerics'], 'boundary_mode': 'fixed',
            'fit_parameters': {'units': units, 'frame': frame, 'iterations': int(iterations),
                'relative_area_tolerance': float(relative_area_tolerance), 'tolerance': float(tolerance),
                'band_weight': float(band_weight), 'compressed_below': float(compressed_below),
                'position_tolerance': step_tol, 'project_active': project_active}}
        if ordered_cell_mode == 'chart':
            revision['cell_mode'] = ordered_cell_mode
        result['ordered_report']['input_revision'] = hashlib.sha256(
            json.dumps(revision, sort_keys=True, allow_nan=False).encode()).hexdigest()
        result['objective'] = ('Intrinsic-cotangent ARAP with ordered chart interiors parameterized by variable '
            'barycentrics inside explicit source cells, connected face area lower bounds and fixed chart boundaries; '
            'unlisted weighted free vertices retain the closest-support normal-band penalty; held positions exact')
        if ordered_cell_mode == 'chart':
            result['objective'] = ('Intrinsic-cotangent ARAP with interior UV variables and exact piecewise lifts across '
                'actual declared source-chart triangles, connected UV area lower bounds and fixed boundary/held positions; '
                'unlisted free vertices retain the coupled ARAP and weighted closest-support normal-band objective')
        result['assignment_report']['limits'] = ('Ordered vertices use declared source cells and barycentrics; '
            'unlisted weighted vertices use their assigned closest support. Unknown includes invalid ordered '
            'correspondence. Source ownership/support measurements do not certify connected order, coverage, '
            'collision, appearance or retention; read ordered_report separately.')
        result['limits'] = result['ordered_report']['limits']
        if not order.initial_valid:
            warnings.append('Invalid initial ordered correspondence; no deformation was attempted')
        elif order.blocked:
            warnings.append('Ordered constrained step blocked; returned state is not a completed requested fit')
    return result
