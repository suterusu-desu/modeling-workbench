"""Reversible head-to-head conform, brush, length and damp controls on artist geometry."""

import numpy as np

from .interchange import curve_points


def landmark_offsets(points, source, target, smoothing=1e-6):
    """3D polyharmonic interpolation with an exact affine term, in metres."""
    x, y = np.asarray(source, float), np.asarray(target, float)
    if (
        x.ndim != 2
        or x.shape != y.shape
        or x.shape[1] != 3
        or len(x) < 4
        or not np.isfinite([x, y]).all()
    ):
        raise ValueError(
            "Supply four or more corresponding non-coplanar head landmarks"
        )
    origin = x.mean(0)
    scale = np.linalg.norm(np.ptp(x, axis=0))
    if scale <= 0 or smoothing < 0:
        raise ValueError("Invalid landmark extent or smoothing")
    x = (x - origin) / scale
    aff = np.c_[np.ones(len(x)), x]
    if np.linalg.matrix_rank(aff) < 4:
        raise ValueError("Head landmarks must span 3D")
    radial = -np.linalg.norm(x[:, None] - x, axis=-1) + np.eye(len(x)) * smoothing
    system = np.block([[radial, aff], [aff.T, np.zeros((4, 4))]])
    coeff = np.linalg.solve(
        system, np.vstack((y - np.asarray(source), np.zeros((4, 3))))
    )
    out = np.empty_like(points, dtype=float)
    for i in range(0, len(points), 8192):
        q = (points[i : i + 8192] - origin) / scale
        out[i : i + len(q)] = (
            -np.linalg.norm(q[:, None] - x, axis=-1) @ coeff[:-4]
            + np.c_[np.ones(len(q)), q] @ coeff[-4:]
        )
    return out


def point_slider(obj, label, world_offset, initial=1.0):
    import bpy
    from ..strand_blender_nodes import attribute

    attr = "workbench_" + label
    local = world_offset @ np.linalg.inv(np.asarray(obj.matrix_world)[:3, :3]).T
    attribute(obj.data, attr, "POINT", "FLOAT_VECTOR", np.asarray(local, "f4"))
    graph = bpy.data.node_groups.new(label, "GeometryNodeTree")
    interface = graph.interface
    for direction in ("INPUT", "OUTPUT"):
        interface.new_socket(
            name="Geometry", in_out=direction, socket_type="NodeSocketGeometry"
        )
    factor = interface.new_socket(
        name=label, in_out="INPUT", socket_type="NodeSocketFloat"
    )
    factor.default_value = initial
    factor.min_value = 0
    factor.max_value = 1
    nodes = graph.nodes
    links = graph.links
    inp = nodes.new("NodeGroupInput")
    out = nodes.new("NodeGroupOutput")
    field = nodes.new("GeometryNodeInputNamedAttribute")
    field.data_type = "FLOAT_VECTOR"
    field.inputs["Name"].default_value = attr
    scale = nodes.new("ShaderNodeVectorMath")
    scale.operation = "SCALE"
    move = nodes.new("GeometryNodeSetPosition")
    links.new(field.outputs["Attribute"], scale.inputs[0])
    links.new(inp.outputs[label], scale.inputs["Scale"])
    links.new(inp.outputs["Geometry"], move.inputs["Geometry"])
    links.new(scale.outputs["Vector"], move.inputs["Offset"])
    links.new(move.outputs["Geometry"], out.inputs["Geometry"])
    mod = obj.modifiers.new(label, "NODES")
    mod.node_group = graph
    return mod


def install_edits(obj, edits):
    import bpy
    from mathutils.kdtree import KDTree
    from .adapt_scene import model_points

    seen = set()
    for edit in edits:
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(graph)
        p = model_points(ev)
        if len(p) != len(model_points(obj)):
            raise ValueError(
                "Apply edits to a topology-preserving artist mesh or evaluated curve export"
            )
        xf = np.asarray(obj.matrix_world)
        p = p @ xf[:3, :3].T + xf[:3, 3]
        n = None
        if ev.type == "CURVES":
            n, _ = curve_points(ev.data)
            starts = np.cumsum(n) - n
            owners = np.repeat(np.arange(len(n)), n)
            dst = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)
            dst[starts] = 0
            arc = np.cumsum(dst)
            arc -= np.repeat(arc[starts], n)
            u = arc / np.maximum(arc[np.repeat(starts + n - 1, n)], 1e-9)
        method = edit["method"]
        label = edit["name"]
        if not label or label in seen:
            raise ValueError("Use unique labels for editable sliders")
        seen.add(label)
        if method == "conform":
            offset = landmark_offsets(
                p, edit["source_m"], edit["target_m"], edit.get("smoothing", 1e-6)
            )
        elif method == "brush":
            radius = float(edit["radius_m"])
            if radius <= 0:
                raise ValueError("Brush radius must be positive")
            weight = np.clip(
                1 - np.linalg.norm(p - edit["center_m"], axis=1) / radius, 0, 1
            )
            offset = (weight * weight * (3 - 2 * weight))[:, None] * np.asarray(
                edit["delta_m"]
            )
        elif method == "length" and n is not None:
            factor = float(edit["scale"])
            if factor <= 0:
                raise ValueError("Length factor must be positive")
            offset = (factor - 1) * (p - p[starts[owners]])
        elif method == "damp" and n is not None:
            guide = bpy.data.objects[edit["guide"]].evaluated_get(graph)
            gn, g = curve_points(guide.data)
            gm = np.asarray(guide.matrix_world)
            g = g @ gm[:3, :3].T + gm[:3, 3]
            gs = np.cumsum(gn) - gn
            tree = KDTree(len(gn))
            for i, point in enumerate(g[gs]):
                tree.insert(point, i)
            tree.balance()
            matches = np.asarray([tree.find(q)[1] for q in p[starts]])
            offset = np.zeros_like(p)
            for i, j in enumerate(matches):
                loc = slice(starts[i], starts[i] + n[i])
                gr = g[gs[j] : gs[j] + gn[j]]
                dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gr, axis=0), axis=1))]
                target = np.stack(
                    [
                        np.interp(u[loc] * dist[-1], dist, gr[:, axis])
                        for axis in range(3)
                    ],
                    axis=1,
                )
                offset[loc] = (target - p[loc]) * u[loc, None] ** 2
        elif method == "field":
            offset = np.load(edit["offsets_m"], allow_pickle=False)
        else:
            raise ValueError(f"Unsupported {method} for {ev.type}")
        if n is not None and method != "conform":
            pin = max(0.000001, edit.get("pin_roots_mm", 1.0) * 0.001)
            fade = np.clip(arc / pin, 0, 1)
            offset = offset * (fade * fade * (3 - 2 * fade))[:, None]
        if offset.shape != p.shape or not np.isfinite(offset).all():
            raise ValueError("Invalid artist edit field")
        point_slider(obj, label, offset, edit.get("strength", 1.0))
