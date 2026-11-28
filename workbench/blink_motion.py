"""Carry the evaluated detail shell through a measured blink about stationary globes."""

import numpy as np


def rolled_surface(neutral, closed, phases, weights, sides, pivots, *, axis=(1, 0, 0)):
    from .fitting.motion_paths import _pair, path_positions

    phases = np.asarray(phases, float)
    if (
        phases.ndim != 1
        or len(phases) < 2
        or phases[0] != 0
        or phases[-1] != 1
        or not np.all(np.diff(phases) > 0)
    ):
        raise ValueError("Need increasing phases including exact endpoints")
    neutral, closed = _pair(neutral, closed)
    weights = np.asarray(weights, float)
    if weights.shape != (len(neutral),):
        raise ValueError("Expected one roll weight per material point")
    both = neutral + (closed - neutral) * phases[:, None, None]
    assigned = np.zeros(len(neutral), bool)
    for side, indices in sides.items():
        idx = np.asarray(indices)
        if not neutral[idx].size or assigned[idx].any():
            raise ValueError("Expected nonempty disjoint orbital regions")
        assigned[idx] = True
        pace = np.broadcast_to(phases[:, None], (len(phases), len(neutral[idx])))
        both[:, idx] = path_positions(
            neutral[idx],
            closed[idx],
            pace,
            pivot=pivots[side],
            axis=axis,
            roll_weight=weights[idx],
        )["positions"]
    both[0] = neutral
    both[-1] = closed
    return both


def attach_path(obj, control, key, phases, positions, *, tolerance=1.0e-6, fit_endpoints=False):
    """Add sampled hinge corrections relative to the live skin, preserving both authored endpoints."""
    import bpy
    from .reopen_poses import evaluated

    if not np.allclose(obj.matrix_world, np.eye(4)):
        raise ValueError("World-space detail receiver required")
    phases = np.asarray(phases, float)
    if (
        len(phases) < 3
        or phases[0] != 0
        or phases[-1] != 1
        or (np.diff(phases) <= 0).any()
    ):
        raise ValueError("Incomplete hinge phase lattice")
    if len(positions) != len(phases) or obj.modifiers.get("Measured orbital roll"):
        raise ValueError("Mismatched or duplicate hinge path")
    previous = key.value
    delta = []
    for g, goal in zip(phases, positions, strict=True):
        key.value = float(g)
        bpy.context.view_layer.update()
        current, _ = evaluated(obj.name)
        if goal.shape != current.shape:
            raise ValueError("Hinge target topology differs")
        delta.append(goal - current)
    if not fit_endpoints and max(np.abs(delta[0]).max(), np.abs(delta[-1]).max()) > tolerance:
        raise ValueError("Hinge endpoints differ from the saved scene")
    group = bpy.data.node_groups.new("Measured orbital roll", "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )
    nodes, links = group.nodes, group.links
    start = nodes.new("NodeGroupInput")
    end = nodes.new("NodeGroupOutput")
    offset = None
    knots = range(len(phases)) if fit_endpoints else range(1, len(phases) - 1)
    for k in knots:
        name = f"Orbital roll {k}"
        attr = obj.data.attributes.new(name, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set(
            "vector", np.ascontiguousarray(delta[k], dtype="f4").ravel()
        )
        field = nodes.new("GeometryNodeInputNamedAttribute")
        field.data_type = "FLOAT_VECTOR"
        field.inputs["Name"].default_value = attr.name
        strength = nodes.new("ShaderNodeValue")
        drv = strength.outputs[0].driver_add("default_value").driver
        v = drv.variables.new()
        v.name = "blink"
        v.type = "SINGLE_PROP"
        v.targets[0].id_type = "KEY"
        v.targets[0].id = control.data.shape_keys
        v.targets[0].data_path = key.path_from_id("value")
        if k == 0:
            drv.expression = f"max(0.0,1.0-blink/{phases[1]:.12g})"
        elif k == len(phases) - 1:
            drv.expression = f"max(0.0,(blink-{phases[-2]:.12g})/{1-phases[-2]:.12g})"
        else:
            a, b, c = phases[k - 1 : k + 2]
            drv.expression = (
                f"max(0.0,min((blink-{a:.12g})/{b - a:.12g},({c:.12g}-blink)/{c - b:.12g}))"
            )
        mul = nodes.new("ShaderNodeVectorMath")
        mul.operation = "SCALE"
        links.new(field.outputs["Attribute"], mul.inputs[0])
        links.new(strength.outputs[0], mul.inputs[3])
        vec = mul.outputs["Vector"]
        if offset is not None:
            add = nodes.new("ShaderNodeVectorMath")
            add.operation = "ADD"
            links.new(offset, add.inputs[0])
            links.new(vec, add.inputs[1])
            vec = add.outputs["Vector"]
        offset = vec
    setpos = nodes.new("GeometryNodeSetPosition")
    links.new(start.outputs["Geometry"], setpos.inputs["Geometry"])
    links.new(offset, setpos.inputs["Offset"])
    links.new(setpos.outputs["Geometry"], end.inputs["Geometry"])
    mod = obj.modifiers.new("Measured orbital roll", "NODES")
    mod.node_group = group
    residual = []
    for g, goal in zip(phases, positions, strict=True):
        key.value = float(g)
        bpy.context.view_layer.update()
        actual, _ = evaluated(obj.name)
        residual.append(float(np.max(np.abs(actual - goal))))
    key.value = previous
    bpy.context.view_layer.update()
    if max(residual) > tolerance:
        raise ValueError(f"Evaluated hinge residual {max(residual):.6g}")
    return residual


def _depth_separation(a, b, clearance):
    """Rigid offset along camera depth on the common projection of two triangles."""
    pa, pb = a[:, [0, 2]], b[:, [0, 2]]
    scale = max(np.ptp(pa, axis=0).max(), np.ptp(pb, axis=0).max())
    origin = pa[0].copy()
    if scale == 0:
        raise ValueError("Degenerate projected triangles")
    pa, pb = (pa - origin) / scale, (pb - origin) / scale

    def cross(p, q):
        return p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]

    def bary(p, tri):
        u, v = tri[1:] - tri[0]
        det = cross(u, v)
        if abs(det) < 1e-12:
            return None
        return np.column_stack((cross(p - tri[0], v), cross(u, p - tri[0]))) / det

    hits = [*pa, *pb]
    for p, r in zip(pa, np.roll(pa, -1, axis=0) - pa, strict=True):
        for q, s in zip(pb, np.roll(pb, -1, axis=0) - pb, strict=True):
            det = cross(r, s)
            if abs(det) > 1e-12:
                u, v = cross(q - p, s) / det, cross(q - p, r) / det
                if 0 <= u <= 1 and 0 <= v <= 1:
                    hits.append(p + r * u)
    ab, bb = bary(np.asarray(hits), pa), bary(np.asarray(hits), pb)
    if ab is not None and bb is not None:
        inside = (np.minimum(ab.min(1), bb.min(1)) >= -1e-8) & (
            np.maximum(ab.sum(1), bb.sum(1)) <= 1 + 1e-8
        )
        if inside.any():
            delta = (b[0, 1] + bb[inside] @ (b[1:, 1] - b[0, 1])) - (
                a[0, 1] + ab[inside] @ (a[1:, 1] - a[0, 1])
            )
            return min(delta.min() - clearance, delta.max() + clearance, key=abs)
    return min(
        b[:, 1].min() - a[:, 1].max() - clearance,
        b[:, 1].max() - a[:, 1].min() + clearance,
        key=abs,
    )


def clear_motion_contacts(points, faces, obstacles, *, clearance, rounds=60):
    """Seat the inner lid in front of actual optical meshes and separate residual skin contacts."""
    from mathutils.bvhtree import BVHTree
    from .layer_review import contact_pairs

    def tree(vertices, triangles):
        return BVHTree.FromPolygons(
            vertices.tolist(), triangles.tolist(), all_triangles=True
        )

    if not np.isfinite(clearance) or clearance <= 0 or not len(obstacles):
        raise ValueError("Expected optical meshes and positive finite clearance")
    result = np.array(points, dtype=float)
    origin = min(np.min(v[:, 1]) for v, _ in obstacles) - np.ptp(points[:, 1])
    optics = [tree(v, t) for v, t in obstacles]
    for _ in range(rounds):
        shell = tree(result, faces)
        touched = False
        for obstacle in optics:
            overlaps = shell.overlap(obstacle)
            if not overlaps:
                continue
            touched = True
            for i in np.unique(faces[[a for a, b in overlaps]]):
                x, y, z = result[i]
                pt, _, _, _ = obstacle.ray_cast((x, origin, z), (0, 1, 0))
                result[i, 1] = min(y, pt.y if pt else y) - clearance
        pairs = contact_pairs(result, faces)
        if not touched and not len(pairs):
            return result
        for left, right in pairs:
            ia, ib = faces[left], faces[right]
            dy = _depth_separation(result[ia], result[ib], clearance)
            result[ia, 1] += dy / 2
            result[ib, 1] -= dy / 2
    raise ValueError("Motion clearance did not converge")
def refit_path(obj, control_key, phases, positions, *, tolerance=1e-6):
    """Rebind an existing full, uniformly sampled orbital roll in its native attributes."""
    import bpy
    from .reopen_poses import evaluated

    phases = np.asarray(phases)
    if len(phases) < 3 or not np.allclose(phases, np.linspace(0, 1, len(phases))):
        raise ValueError("Refit requires the complete uniform phase lattice")
    modifier = obj.modifiers.get("Measured orbital roll")
    if modifier is None:
        raise ValueError("Missing measured orbital roll")
    fields = [
        n.inputs["Name"].default_value
        for n in modifier.node_group.nodes
        if n.bl_idname == "GeometryNodeInputNamedAttribute"
    ]
    if len(fields) != len(phases):
        raise ValueError("Motion lattice differs from the requested phases")
    previous = control_key.value
    old = []
    updated = []

    def set_phase(h):
        control_key.value = float(h)
        bpy.context.view_layer.update()

    try:
        for h, field, want in zip(phases, fields, positions, strict=True):
            set_phase(h)
            actual, _ = evaluated(obj.name)
            data = obj.data.attributes[field].data
            offset = np.empty(actual.size, "f4")
            data.foreach_get("vector", offset)
            old.append(offset)
            updated.append(
                np.ascontiguousarray(offset + (want - actual).astype("f4").ravel())
            )
        for field, offset in zip(fields, updated, strict=True):
            obj.data.attributes[field].data.foreach_set("vector", offset)
        obj.data.update()
        error = []
        for h, want in zip(phases, positions, strict=True):
            set_phase(h)
            actual, _ = evaluated(obj.name)
            error.append(float(np.max(abs(actual - want))))
        if max(error) > tolerance:
            raise ValueError(f"Rebound path residual {max(error)}")
        return error
    except BaseException:
        for field, offset in zip(fields, old):
            obj.data.attributes[field].data.foreach_set("vector", offset)
        obj.data.update()
        raise
    finally:
        set_phase(previous)
