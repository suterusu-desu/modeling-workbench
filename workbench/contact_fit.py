"""A contact-limited neutral fit in Blender's native quad tessellation."""

import numpy as np
from mathutils.bvhtree import BVHTree


def contacts(points, quads):
    import bpy

    # Native Blender chooses a diagonal separately for each deformed quad.
    # BVHTree's implicit tessellator may choose a different surface at folds.
    mesh = bpy.data.meshes.new("Neutral contact tessellation")
    try:
        mesh.from_pydata(points.tolist(), [], quads.tolist())
        mesh.calc_loop_triangles()
        faces = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", faces)
        faces = faces.reshape(-1, 3)
    finally:
        bpy.data.meshes.remove(mesh)
    tree = BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True)
    pairs = np.asarray(tree.overlap(tree), dtype=int).reshape(-1, 2)
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    if not len(pairs):
        return np.empty(0, dtype=int)
    a, b = faces[pairs[:, 0]], faces[pairs[:, 1]]
    shared = (a[:, :, None] == b[:, None, :]).any(axis=(1, 2))
    return np.unique(faces[np.unique(pairs[~shared])])


def fit_without_crossings(reference, goal, quads):
    """Continue from a disjoint embedding. Backtrack only contacting material
    neighbourhoods. The anatomical measurements independently bound displacement."""
    A = np.column_stack((reference, np.ones(len(reference))))
    align = np.linalg.lstsq(A, goal, rcond=None)[0]
    if np.linalg.det(align[:3]) <= 0:
        raise ValueError("Reflected neutral registration")
    initial = A @ align
    if len(contacts(initial, quads)):
        raise ValueError("Reference skin is already intersecting before cage fitting")
    sides = np.stack((quads, np.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2)
    edges = np.unique(np.sort(sides, axis=1), axis=0)
    i, j = np.vstack((edges, edges[:, ::-1])).T
    weight = 1 / np.maximum(np.linalg.norm(reference[i] - reference[j], axis=1), 1e-8)
    degree = np.bincount(i, weight, minlength=len(goal)).clip(1e-8)

    def average(x):
        if x.ndim == 1:
            return np.bincount(i, weight * x[j], minlength=len(goal)) / degree
        return np.column_stack([average(v) for v in x.T])

    # Smooth the measured displacement in 3D reference space, so two
    # nearby but materially distinct sheets (e.g. the back of the helix
    # and the temple) receive a coherent starting motion.
    from itertools import product

    cell = 0.009
    g = (reference - reference.min(0)) / cell + 5
    ijk = np.floor(g).astype(int)
    shape = tuple((ijk.max(0) + 6).tolist())
    index = np.ravel_multi_index(ijk.T, shape)
    disp = goal - initial
    w = np.bincount(index, minlength=int(np.prod(shape))).reshape(shape)
    field = np.stack(
        [np.bincount(index, weights=v, minlength=w.size).reshape(shape) for v in disp.T]
        + [w],
        axis=-1,
    )
    kernel = np.exp(-0.5 * np.arange(-4, 5) ** 2 / 1.25**2)
    for axis in range(3):
        field = sum(k * np.roll(field, i - 4, axis=axis) for i, k in enumerate(kernel))
    field = field[:, :, :, :3] / np.maximum(field[:, :, :, 3:], 1e-12)
    frac = g - ijk
    direction = np.zeros_like(initial)
    for corner in product((0, 1), repeat=3):
        nodes = ijk + corner
        weights = np.prod(np.where(corner, frac, 1 - frac), axis=1)
        direction += weights[:, None] * field[tuple(nodes.T)]
    best = initial
    for scale in (1.0, 0.8, 0.6, 0.4, 0.2):
        smooth = initial + scale * direction
        if not len(contacts(smooth, quads)):
            best = smooth
            break
    start_contacts = len(contacts(goal, quads))
    # Try the full guide, reverting its local displacement to the smooth
    # feasible embedding only in neighborhoods involved in a collision.
    gains = np.ones(len(goal))
    for _ in range(65):
        candidate = best + gains[:, None] * (goal - best)
        risk = contacts(candidate, quads)
        if not len(risk):
            best = candidate
            break
        gains[risk] = np.maximum(0.0, gains[risk] - 0.09)
        for _ in range(2):
            gains = np.minimum(gains, average(gains))
    best = advance(best, goal, quads, average=average)
    return best, {
        "intersecting_vertices_before": start_contacts,
        "intersecting_vertices_after": len(contacts(best, quads)),
        "max_constraint_displacement": float(np.linalg.norm(best - goal, axis=1).max()),
    }


def advance(best, goal, quads, *, average=None):
    """Recover master detail without admitting a new crossing."""
    if average is None:
        sides = np.stack((quads, np.roll(quads, -1, axis=1)), axis=2).reshape(-1, 2)
        edges = np.unique(np.sort(sides, axis=1), axis=0)
        i, j = np.vstack((edges, edges[:, ::-1])).T
        degree = np.bincount(i, minlength=len(best))

        def average(x):
            return np.bincount(i, x[j], minlength=len(best)) / degree

    # Approach the intended master until the first measured contact, then
    # locally attenuate that update. A rejected step never replaces best.
    for _ in range(36):
        residual = goal - best
        remaining = np.linalg.norm(residual, axis=1)
        step = residual * np.minimum(1, 0.003 / np.maximum(remaining, 1e-12))[:, None]
        gain = np.ones(len(goal))
        for attempt in range(35):
            trial = best + gain[:, None] * step
            risk = contacts(trial, quads)
            if not len(risk):
                break
            if attempt < 5:
                gain[risk] *= 0.40
            else:
                gain[risk] = 0.0
            gain = np.minimum(gain, average(gain))
        else:
            break
        movement = np.linalg.norm(trial - best, axis=1).max()
        best = trial
        if movement < 1e-7:
            break
    return best

def clear_sphere(tree, center, radius, tolerance):
    """Find posterior travel that clears the measured exterior within one globe radius."""
    from mathutils import Vector
    center = np.array(center, dtype=float)
    if not np.isfinite(radius) or not 0 < tolerance < radius:
        raise ValueError("Invalid optical envelope or precision")
    def clearance(depth):
        return tree.find_nearest(Vector(center + [0, depth, 0]))[3] - radius

    if clearance(0) >= tolerance:
        return center, 0.0
    low, high = 0.0, radius
    if clearance(high) < tolerance:
        raise ValueError("Eye cannot clear the exterior within one globe radius")
    while high - low > tolerance / 4:
        middle = (low + high) / 2
        if clearance(middle) >= tolerance:
            high = middle
        else:
            low = middle
    center[1] += high
    return center, float(high)


def seat_optics(skin, rig, eyes, optical, exterior):
    """Seat actual rigid optical envelopes behind the measured bare-head exterior."""
    import bpy
    from mathutils import Vector
    from .face_fit import points, activate

    skin.data.calc_loop_triangles()
    tri = np.array([tuple(t.vertices) for t in skin.data.loop_triangles])
    if exterior.shape != (len(tri),) or exterior.dtype != bool:
        raise ValueError("Optical seating requires the native exterior triangle mask")
    vertices = points(skin)
    # Float32 mesh coordinates set the smallest meaningful positive separation.
    tol = 8 * np.finfo("f4").eps * np.max(abs(vertices))
    tree = BVHTree.FromPolygons(vertices.tolist(), tri[exterior].tolist(), all_triangles=True)
    moves, report = {}, {}
    for side, (center, _, _) in eyes.items():
        radius = max(np.linalg.norm(points(obj) - center, axis=1).max() for obj in optical[side])
        goal, depth = clear_sphere(tree, center, radius, tol)
        report[side] = dict(depth_world=depth, radius_world=float(radius),
                            clearance_world=float(tree.find_nearest(Vector(goal))[3] - radius))
        if depth:
            moves["eye_" + side] = Vector((0, depth, 0))
            center[:] = goal
            for obj in optical[side]:
                mat = obj.matrix_world.copy()
                mat.translation += moves["eye_" + side]
                obj.matrix_world = mat
    if moves:
        activate(rig)
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            for name, shift in moves.items():
                rig.data.edit_bones[name].translate(rig.matrix_world.to_3x3().inverted() @ shift)
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
    return report

def retain_disjoint(base,goal,quads):
    """Keep all unaffected fit updates when an active contacting patch cannot advance."""
    if len(contacts(base, quads)):
        raise ValueError("Starting surface already contacts itself")
    held = np.zeros(len(base), bool)
    current = goal.copy()
    while True:
        ids = contacts(current, quads)
        if not len(ids):
            return current
        new = ids[~held[ids]]
        if not len(new):
            raise ValueError(
                "Contact among vertices identical to the disjoint baseline"
            )
        held[new] = True
        current[new] = base[new]


def clear_posterior_rows(points, triangles, rings, optical_surfaces):
    """Retract intersecting posterior lining columns toward their own fixed exterior crest."""
    objects = [
        BVHTree.FromPolygons(
            np.asarray(v).tolist(), np.asarray(f).tolist(), all_triangles=True
        )
        for v, f in optical_surfaces
    ]
    rows = np.asarray(rings)
    if rows.ndim != 2 or len(rows) < 2 or len(np.unique(rows)) != rows.size:
        raise ValueError("Expected disjoint material rows following the exterior crest")
    columns = np.full(len(points), -1)
    columns[rows[1:]] = np.broadcast_to(np.arange(rows.shape[1]), rows[1:].shape)
    faces = triangles[(columns[triangles] >= 0).any(1)]
    scale = np.ones(rows.shape[1])
    origin = points[rows[0]]
    offset = points[rows[1:]] - origin
    history = []
    for _ in range(26):
        placed = points.copy()
        placed[rows[1:]] = origin + scale[None, :, None] * offset
        tree = BVHTree.FromPolygons(placed.tolist(), faces.tolist(), all_triangles=True)
        pairs = [pair[0] for obj in objects for pair in tree.overlap(obj)]
        history.append(len(pairs))
        if not pairs:
            return placed, dict(
                contact_history=history,
                adjusted_columns=int((scale < 1).sum()),
                min_retained_depth=float(scale.min()),
            )
        touched = columns[faces[np.unique(pairs)]]
        scale[np.unique(touched[touched >= 0])] *= 0.75
    raise ValueError("Optical envelope reaches the fixed exterior crest")
