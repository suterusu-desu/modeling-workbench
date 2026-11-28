"""Build separate tapered upper eyelashes from the measured closed donor fringe."""

import numpy as np


def build(chart, upper, neutral, closed, faces, pivot, *, stations=12, sides=6):
    """Fit smooth shafts through observed root and tip samples and seat them on the upper material row."""
    from .skin_transfer import EmbreeScene, TriangleMesh, cast, unit

    traces = np.split(chart["trace"], np.cumsum(chart["lengths"])[:-1])
    row = np.asarray(upper)
    x = closed[row, 0]
    scan = EmbreeScene()
    _geometry = TriangleMesh(scan, closed.astype("f4"), faces.astype("i4"))
    poses = [[], []]
    polygons = []
    bindings = []
    fractions = []
    colors = []
    radii = []
    tip_spacing = np.median(np.diff(np.sort([tr[-1, 0] for tr in traces])))
    cell = np.diff(chart["x"]).mean()
    traces = sorted(traces, key=lambda tr: tr[0, 0])
    roots = np.array([tr[0, 0] for tr in traces])
    mids = (roots[:-1] + roots[1:]) / 2
    root_left = np.r_[roots[0] - tip_spacing * 0.5, mids]
    root_right = np.r_[mids, roots[-1] + tip_spacing * 0.5]
    for cluster, trace in enumerate(traces):
        root_x = trace[0, 0]
        k = np.searchsorted(x, root_x).clip(1, len(x) - 1)
        u = np.clip((root_x - x[k - 1]) / (x[k] - x[k - 1]), 0, 1)
        pair = row[k - 1 : k + 1]
        shut = (1 - u) * closed[pair[0]] + u * closed[pair[1]]
        base = (1 - u) * neutral[pair[0]] + u * neutral[pair[1]]
        chx, chz = chart["x"], chart["z"]
        ix = np.abs(chx[:, None] - trace[:, 0]).argmin(0)
        iz = np.abs(chz[:, None] - trace[:, 2]).argmin(0)
        # Measure a shaft on the distal third where adjacent roots have already separated.
        mask = np.isfinite(chart["deeper"])
        widths = []
        for col, r in zip(
            ix[len(ix) * 2 // 3 : -1], iz[len(ix) * 2 // 3 : -1], strict=True
        ):
            if not mask[r, col]:
                continue
            ends = np.flatnonzero(~mask[r])
            left = ends[ends < col]
            right = ends[ends > col]
            if len(left) and len(right):
                widths.append((right[0] - left[-1] - 1) * cell)
        radius = min(np.median(widths) / 2 if widths else cell, tip_spacing * 0.23)
        radius = max(radius, cell * 0.5)
        radii.append(radius)
        srgb = chart["color"][iz, ix]
        color = np.median(srgb[srgb.mean(1) <= np.median(srgb.mean(1))], axis=0) / 255
        colors.append(
            np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
        )
        t = np.linspace(0, 1, stations)
        # A quadratic Bezier removes facets while retaining the measured sweep and length.
        end = trace[-1] - trace[0]
        mid = (
            np.median(trace[len(trace) * 2 // 5 : len(trace) * 3 // 5 + 1], axis=0)
            - trace[0]
        )
        control = 2 * mid - 0.5 * end
        offsets = 2 * t[:, None] * (1 - t[:, None]) * control + t[:, None] ** 2 * end
        line = shut + offsets
        # Seat the shafts in front of the evaluated skin rather than following
        # the fused donor surface into the receiver. Preserve observed lift.
        o = line.copy()
        o[:, 1] = closed[:, 1].min() - 0.1
        h, _, dd = cast(scan, o, np.broadcast_to([0, 1, 0], o.shape))
        lift = chart["deeper"][iz, ix] - trace[:, 1]
        valid = np.isfinite(lift) & (lift > 0)
        clearance = np.median(lift[valid]) * 0.5 if valid.any() else radius
        skin_depth = o[:, 1] + dd
        line[:, 1] = np.where(
            h >= 0,
            np.minimum(
                line[:, 1], skin_depth - radius - clearance * np.sin(np.pi * t / 2)
            ),
            line[:, 1],
        )
        # Preserve a gently curved depth profile through the measured middle point;
        # anterior surface clipping only adds clearance where the tip would penetrate.
        ctrl = 2 * (line[stations // 2] - shut) - 0.5 * (line[-1] - shut)
        smooth = (
            shut
            + 2 * t[:, None] * (1 - t[:, None]) * ctrl
            + t[:, None] ** 2 * (line[-1] - shut)
        )
        line[:, 1] = np.minimum(line[:, 1], smooth[:, 1])
        line[0] = shut
        # In the open donor the shafts are foreshortened into its dark upper
        # margin. Preserve strand arc length by rolling it anteriorly from the
        # edge, with projected height limited to its measured optical thickness.
        projected = np.column_stack((line[:, 0] - shut[0], line[:, 2] - shut[2]))
        length = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
        open_height = radius * 2
        along = projected[:, 0]
        lateral = along * min(1, open_height / max(np.max(abs(along)), open_height))
        rise = open_height * t**2
        delta2 = np.diff(lateral) ** 2 + np.diff(rise) ** 2
        anterior = np.r_[
            0, np.sqrt(np.maximum(np.diff(length) ** 2 - delta2, 0)).cumsum()
        ]
        opened = base + np.c_[lateral, -anterior, rise]
        # Resolve a fused donor clump into tapered fibers at the measured chart
        # bandwidth. Their roots span the measured shaft and converge toward its tip.
        count = max(1, int(np.ceil(radius / (1.5 * cell))))
        fiber_radius = radius / (count + 0.5)
        for strand in range(count):
            across = (2 * (strand + 0.5) / count - 1) * radius
            fraction = (strand + 0.5) / count
            root_x = np.clip(
                (1 - fraction) * root_left[cluster] + fraction * root_right[cluster],
                x[0],
                x[-1],
            )
            k = np.searchsorted(x, root_x).clip(1, len(x) - 1)
            f = (root_x - x[k - 1]) / (x[k] - x[k - 1])
            ij = row[k - 1 : k + 1]
            offset = sum(len(v) for v in poses[0])
            theta = np.arange(sides) * 2 * np.pi / sides
            for dest, curve, material, original in zip(
                poses, (opened, line), (neutral, closed), (base, shut), strict=True
            ):
                root = (1 - f) * material[ij[0]] + f * material[ij[1]]
                shaft = root + (curve - original) * (1 - 0.12 * abs(across) / radius)
                # Roots occupy the source root interval. Tips form the smaller
                # resolved distal clump with its measured lateral sweep.
                shaft[:, 0] += (across - (root[0] - original[0])) * t * t
                tang = unit(np.gradient(shaft, axis=0))
                b = unit(np.cross(tang, np.broadcast_to([1, 0, 0], tang.shape)))
                a = unit(np.cross(b, tang))
                thick = fiber_radius * np.maximum((1 - t) ** 0.8, 0.018)
                tube = shaft[:, None, :] + thick[:, None, None] * (
                    a[:, None, :] * np.cos(theta)[None, :, None]
                    + b[:, None, :] * np.sin(theta)[None, :, None]
                )
                dest.append(tube.reshape(-1, 3))
            for i in range(stations - 1):
                for j in range(sides):
                    i0 = offset + i * sides + j
                    i1 = offset + i * sides + (j + 1) % sides
                    polygons.extend(
                        [[i0, i1, i1 + sides], [i0, i1 + sides, i0 + sides]]
                    )
            for j in range(1, sides - 1):
                polygons.append([offset, offset + j + 1, offset + j])
                tip = offset + (stations - 1) * sides
                polygons.append([tip, tip + j, tip + j + 1])
            fractions.extend([f] * (stations * sides))
            bindings.extend([ij] * (stations * sides))
    return dict(
        neutral=np.vstack(poses[0]),
        closed=np.vstack(poses[1]),
        faces=np.array(polygons),
        hosts=np.array(bindings),
        fraction=np.array(fractions),
        color=np.array(colors),
        radius=np.array(radii),
    )


def native(name, data, skin, detail, key):
    """Use the animated upper material edge as a translation carrier for each shaft."""
    import bpy

    m = bpy.data.meshes.new(name)
    m.from_pydata(data["neutral"].tolist(), [], data["faces"].tolist())
    m.update()
    obj = bpy.data.objects.new(name, m)
    bpy.context.collection.objects.link(obj)
    obj["workbench_role"] = "upper_lashes"
    m.polygons.foreach_set("use_smooth", np.ones(len(m.polygons), bool))
    mat = bpy.data.materials.new(name + " keratin")
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*np.median(data["color"], axis=0), 1.0)
    bs.inputs["Roughness"].default_value = 0.43
    m.materials.append(mat)
    obj.shape_key_add(name="Basis", from_mix=False)
    end = obj.shape_key_add(name="Closed shaft sweep", from_mix=False)
    end.data.foreach_set("co", np.ascontiguousarray(data["closed"], dtype="f4").ravel())
    drv = end.driver_add("value").driver
    var = drv.variables.new()
    var.name = "blink"
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "KEY"
    var.targets[0].id = skin.data.shape_keys
    var.targets[0].data_path = key.path_from_id("value")
    drv.expression = "blink"
    # Transport each root by the difference between its live edge and its
    # interpolated endpoint positions. Shaft tangents remain independent of skin shear.
    g = bpy.data.node_groups.new(name + " root binding", "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        g.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )
    nodes, links = g.nodes, g.links
    inp = nodes.new("NodeGroupInput")
    out = nodes.new("NodeGroupOutput")
    info = nodes.new("GeometryNodeObjectInfo")
    info.inputs["Object"].default_value = detail
    pos = nodes.new("GeometryNodeInputPosition")

    def attr(name, kind, vals):
        field = m.attributes.new(name, kind, "POINT")
        field.data.foreach_set(
            "vector" if kind == "FLOAT_VECTOR" else "value",
            np.ascontiguousarray(vals, dtype="i4" if kind == "INT" else "f4").ravel(),
        )
        n = nodes.new("GeometryNodeInputNamedAttribute")
        n.data_type = kind
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    def vec(op, a, b):
        n = nodes.new("ShaderNodeVectorMath")
        n.operation = op
        links.new(a, n.inputs[0])
        links.new(b, n.inputs[3] if op == "SCALE" else n.inputs[1])
        return n.outputs["Vector"]

    samples = []
    for i in range(2):
        ix = attr("Upper vertex " + str(i), "INT", data["hosts"][:, i])
        n = nodes.new("GeometryNodeSampleIndex")
        n.data_type = "FLOAT_VECTOR"
        n.domain = "POINT"
        links.new(info.outputs["Geometry"], n.inputs["Geometry"])
        links.new(pos.outputs[0], n.inputs["Value"])
        links.new(ix, n.inputs["Index"])
        samples.append(n.outputs["Value"])
    f = attr("Upper edge fraction", "FLOAT", data["fraction"])
    root = vec(
        "ADD", samples[0], vec("SCALE", vec("SUBTRACT", samples[1], samples[0]), f)
    )
    r0 = attr("Open root", "FLOAT_VECTOR", data["root0"])
    dr = attr("Root chord", "FLOAT_VECTOR", data["root1"] - data["root0"])
    weight = nodes.new("ShaderNodeValue")
    wdrv = weight.outputs[0].driver_add("default_value").driver
    wvar = wdrv.variables.new()
    wvar.name = "blink"
    wvar.type = "SINGLE_PROP"
    wvar.targets[0].id_type = "KEY"
    wvar.targets[0].id = skin.data.shape_keys
    wvar.targets[0].data_path = key.path_from_id("value")
    wdrv.expression = "blink"
    offset = vec("SUBTRACT", root, vec("ADD", r0, vec("SCALE", dr, weight.outputs[0])))
    sp = nodes.new("GeometryNodeSetPosition")
    links.new(inp.outputs[0], sp.inputs["Geometry"])
    links.new(offset, sp.inputs["Offset"])
    links.new(sp.outputs[0], out.inputs[0])
    mod = obj.modifiers.new("Upper lid attachment", "NODES")
    mod.node_group = g
    return obj
