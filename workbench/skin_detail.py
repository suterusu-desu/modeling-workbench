"""A conforming local subdivision of the evaluated ICT jaw; the rigged control cage is retained."""

import numpy as np


def subdivide(points, triangles, selected):
    """Split all edges of selected triangles, including conforming transitions to untouched triangles."""
    t = np.asarray(triangles)
    edge = np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edges, inv = np.unique(edge, axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    chosen = np.unique(inv[selected])
    midpoint = np.full(len(edges), -1)
    midpoint[chosen] = len(points) + np.arange(len(chosen))
    mid = midpoint[inv]
    faces = []
    owners = []
    for idx, (verts, splits) in enumerate(zip(t, mid, strict=True)):
        count = np.count_nonzero(splits >= 0)
        if count == 0:
            children = [verts]
        elif count == 3:
            a, b, c = verts
            ab, bc, ca = splits
            children = [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        elif count == 1:
            k = np.flatnonzero(splits >= 0)[0]
            a, b, c = np.roll(verts, -k)
            m = splits[k]
            children = [[a, m, c], [m, b, c]]
        else:
            k = np.flatnonzero(splits < 0)[0]
            a, b, c = np.roll(verts, -k)
            _, bc, ca = np.roll(splits, -k)
            children = [[c, ca, bc], [ca, a, b], [ca, b, bc]]
        faces.extend(children)
        owners.extend([idx] * len(children))
    return (
        np.vstack((points, points[edges[chosen]].mean(1))),
        np.asarray(faces, "i4"),
        np.asarray(owners, "i4"),
        edges[chosen],
    )


def fit_detail(base, triangles, region, reference, observed, inferred, mm):
    from .layered_skin import refine_region

    p, t, parents, edges = subdivide(base, triangles, region)
    result = refine_region(
        p,
        t,
        region[parents],
        reference,
        np.vstack((observed, inferred)),
        mm,
        observed_faces=len(observed),
        iterations=12,
    )
    # The rendered region is a deforming detail surface of the original cage.
    # Retain all original vertex values outside the refined region exactly.
    changed = np.unique(t[region[parents]])
    p[changed] = result[changed]
    return p, t, parents, edges


def native(detail, surface, skin):
    """Use the evaluated control surface for every vertex and locally displace the refined jaw."""
    import bpy
    from .facial_hair import follow

    dd = np.load(detail)
    d = np.load(surface)
    p, t, parent, edges = dd["goal"], dd["faces"], dd["parents"], dd["edges"]
    base, old_tri = dd["base"], dd["tri"]
    flat = np.unique(t)
    if len(flat) != len(p):
        raise ValueError("Detail surface contains isolated vertices")
    # Use the largest incident control triangle for a stable local frame.
    tri_area = np.linalg.norm(
        np.cross(
            base[old_tri[:, 1]] - base[old_tri[:, 0]],
            base[old_tri[:, 2]] - base[old_tri[:, 0]],
        ),
        axis=1,
    )
    incident = np.empty(len(p), int)
    for j in np.argsort(tri_area[parent]):
        incident[t[j]] = parent[j]
    hosts = old_tri[incident]
    a, b, c = base[hosts].transpose(1, 0, 2)
    e, f = b - a, c - a
    n = np.cross(e, f)
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], np.finfo(float).tiny)
    # No inverse is necessary for untouched original vertices.
    coeff = np.zeros((len(p), 3))
    for k in (1, 2):
        ids = np.flatnonzero(hosts[: len(base), k] == np.arange(len(base)))
        coeff[ids, k - 1] = 1
    changed = np.r_[
        np.flatnonzero(np.linalg.norm(p[: len(base)] - base, axis=1) > 0),
        np.arange(len(base), len(p)),
    ]
    coeff[changed] = np.linalg.solve(
        np.stack((e[changed], f[changed], n[changed]), axis=2),
        (p[changed] - a[changed])[..., None],
    )[..., 0]
    mesh = bpy.data.meshes.new("ICT render skin")
    mesh.from_pydata(p.tolist(), [], t.tolist())
    mesh.update()
    obj = bpy.data.objects.new("Detailed ICT skin", mesh)
    bpy.context.collection.objects.link(obj)
    obj["workbench_role"] = "ict_skin_detail"
    mesh.materials.append(skin.data.materials[0])
    # Keep material UV seams at the original loop corners on both sides of every edge.
    source_faces = old_tri[parent]
    corners = d["uv"][dd["uv_tri"][parent]]
    left = t.copy()
    right = t.copy()
    added = t >= len(base)
    left[added] = edges[t[added] - len(base), 0]
    right[added] = edges[t[added] - len(base), 1]

    def values(v, attr):
        hits = v[:, :, None] == source_faces[:, None, :]
        if not hits.any(2).all():
            raise ValueError("Detail UV correspondence crossed a source polygon")
        ids = hits.argmax(2)
        return np.take_along_axis(attr, ids[:, :, None], axis=1)

    uv = (values(left, corners) + values(right, corners)) / 2
    layer = mesh.uv_layers.new(name="ICT UV")
    layer.uv.foreach_set("vector", uv.astype("f4").ravel())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    follow(obj, skin, base, hosts, coeff)
    skin.hide_render = True
    return obj


def clear_render_rest(detail, carrier, *, clearance, attempts=6, attribute_prefix=""):
    """Repair roundoff contacts in the evaluated local detail binding and verify the native mesh."""
    import bpy
    from .reopen_poses import evaluated
    from .layer_review import contact_pairs
    from .sheet_contact import resolve_triangles

    if not np.allclose(detail.matrix_world, np.eye(4)):
        raise ValueError("World-space detail binding required")
    mesh = detail.data
    hosts = np.column_stack(
        [
            np.array([a.value for a in mesh.attributes[f"host{k}"].data])
            for k in range(3)
        ]
    )
    p, _ = evaluated(carrier.name)
    a, b, c = p[hosts].transpose(1, 0, 2)
    u, v = b - a, c - a
    n = np.cross(u, v)
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], np.finfo(float).tiny)
    basis = np.stack((u, v, n), axis=2)
    history = []
    for _ in range(attempts):
        p, t = evaluated(detail.name)
        contacts = contact_pairs(p, t)
        history.append(len(contacts))
        if not len(contacts):
            return history
        clear, _ = resolve_triangles(p, t, clearance=clearance)
        delta = clear - p
        take = np.any(delta != 0, axis=1)
        components = np.linalg.solve(basis[take], delta[take, :, None])[..., 0]
        for k in range(3):
            data = mesh.attributes[f"{attribute_prefix}component{k}"].data
            values = np.empty(len(p), dtype="f4")
            data.foreach_get("value", values)
            values[take] += components[:, k]
            data.foreach_set("value", values)
        mesh.update()
        bpy.context.view_layer.update()
    raise ValueError(f"Native detail exhibits residual rest contacts: {history}")


def bind_endpoint_detail(obj, skin, key, target, active):
    """Interpolate the surface attachment coefficients to a measured detail endpoint.

    The existing triangle frames continue to transport both endpoints with the rig.
    Call with the endpoint evaluated at full strength.
    """
    from .reopen_poses import evaluated
    import bpy

    if key.value != 1:
        raise ValueError("Evaluate the full endpoint before binding detail")
    if all(obj.data.attributes.get(f"Closed component{i}") for i in range(3)):
        current, _ = evaluated(obj.name)
        goal = current.copy()
        goal[active] = target[active]
        return fit_attachment_rest(obj, skin, goal, attribute_prefix="Closed ")
    points, _ = evaluated(obj.name)
    carrier, _ = evaluated(skin.name)
    if len(points) != len(target) or not np.isfinite(target).all():
        raise ValueError("Endpoint and native detail mesh must correspond")
    hosts = np.empty((3, len(points)), "i4")
    mesh = obj.data
    for i, indices in enumerate(hosts):
        mesh.attributes[f"host{i}"].data.foreach_get("value", indices)
    a, b, c = carrier[hosts]
    e, f = b - a, c - a
    normal = np.cross(e, f)
    length = np.linalg.norm(normal, axis=1)
    if np.any(length[active] < 1e-15):
        raise ValueError("Degenerate endpoint attachment")
    normal[active] /= length[active, None]
    delta = np.zeros_like(points, dtype=float)
    frame = np.stack((e[active], f[active], normal[active]), axis=2)
    delta[active] = np.linalg.solve(
        frame, (target[active] - points[active])[..., None]
    )[..., 0]
    group = obj.modifiers["ICT surface attachment"].node_group
    nodes, links = group.nodes, group.links
    factor = nodes.new("ShaderNodeValue")
    driver = factor.outputs[0].driver_add("default_value").driver
    variable = driver.variables.new()
    variable.name = "closure"
    variable.type = "SINGLE_PROP"
    variable.targets[0].id_type = "KEY"
    variable.targets[0].id = skin.data.shape_keys
    variable.targets[0].data_path = key.path_from_id("value")
    driver.expression = "closure"
    for i in range(3):
        name = f"component{i}"
        node = next(
            n
            for n in nodes
            if n.bl_idname == "GeometryNodeInputNamedAttribute"
            and n.inputs["Name"].default_value == name
        )
        out = node.outputs["Attribute"]
        destinations = [link.to_socket for link in out.links]
        field = mesh.attributes.new("Closed " + name, "FLOAT", "POINT")
        field.data.foreach_set("value", np.ascontiguousarray(delta[:, i], dtype="f4"))
        read = nodes.new("GeometryNodeInputNamedAttribute")
        read.data_type = "FLOAT"
        read.inputs["Name"].default_value = field.name
        mix = nodes.new("ShaderNodeMath")
        mix.operation = "MULTIPLY_ADD"
        links.new(factor.outputs[0], mix.inputs[0])
        links.new(read.outputs["Attribute"], mix.inputs[1])
        links.new(out, mix.inputs[2])
        for socket in destinations:
            links.new(mix.outputs[0], socket)
    bpy.context.view_layer.update()
    actual, _ = evaluated(obj.name)
    error = np.linalg.norm(actual - target, axis=1)
    if error[active].max() > 1e-6:
        raise ValueError(
            f"Endpoint surface attachment failed at {error[active].max():.6g}"
        )
    return float(error[active].max())


def fit_attachment_rest(obj, carrier, target, *, attribute_prefix=""):
    """Update an attached surface in its existing triangle frames at the evaluated pose."""
    import bpy
    from .reopen_poses import evaluated

    if not np.allclose(obj.matrix_world, np.eye(4)):
        raise ValueError("World-space attachment required")
    mesh = obj.data
    positions, _ = evaluated(obj.name)
    surface, _ = evaluated(carrier.name)
    active = np.linalg.norm(target - positions, axis=1) > 1e-9
    hosts = np.column_stack(
        [
            np.array([v.value for v in mesh.attributes[f"host{i}"].data])
            for i in range(3)
        ]
    )
    a, b, c = surface[hosts[active]].transpose(1, 0, 2)
    e, f = b - a, c - a
    normal = np.cross(e, f)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    change = np.linalg.solve(
        np.stack((e, f, normal), axis=2),
        (target[active] - positions[active])[..., None],
    )[..., 0]
    for i in range(3):
        data = mesh.attributes[f"{attribute_prefix}component{i}"].data
        values = np.empty(len(positions), "f4")
        data.foreach_get("value", values)
        values[active] += change[:, i]
        data.foreach_set("value", values)
    mesh.update()
    bpy.context.view_layer.update()
    actual, _ = evaluated(obj.name)
    error = float(np.linalg.norm(actual - target, axis=1).max())
    if error > 1e-6:
        raise ValueError(f"Rest attachment residual {error:.6g}")
    return error
def fair_orbital_sheet(
    points, triangles, exterior, rows, reference, *, mm, radius_mm=1.15
):
    """Reconstruct the front skin depth continuously around a closed aperture.

    The separate lining retains its thickness. The visible marginal row stays
    seated while the surrounding cheek, brow and both canthi approach the
    measured skin envelope. The reference contains the observed donor skin.
    """
    from .fitting.anchored_blink import depth_chart, fade

    result = points.copy()
    outer_ids = np.unique(triangles[exterior])
    shell = np.zeros(len(points), bool)
    shell[outer_ids] = True
    for name, row in rows.items():
        lower = points[row["lower"]]
        upper = points[row["upper"]]
        width = np.ptp(lower[:, 0])
        center = lower.mean(0)
        x, z = points[:, 0], points[:, 2]
        box = [
            lower[0, 0] - width * 0.92,
            lower[-1, 0] + width * 0.92,
            center[2] - width * 1.05,
            center[2] + width * 1.65,
        ]
        smooth = depth_chart(
            points, triangles[exterior], box, 0.21 / mm, smoothing=radius_mm / mm
        )
        target = depth_chart(*reference, box, 0.21 / mm, smoothing=radius_mm / mm)
        X = (x - center[0]) / width
        Z = (z - center[2]) / width
        support = fade(abs(X) - 0.72, 0.53) * fade(abs(Z - 0.19) - 0.63, 0.45)
        support *= fade(abs(points[:, 1] - center[1]) - 0.6 * width, 0.25 * width)
        ids = np.flatnonzero(shell & (support > 0))
        pos = points[ids][:, [2, 0]]
        sur = smooth(pos)
        goal = target(pos)
        # Outside the measured donor footprint only the receiver envelope is defined.
        blend = fade(abs(goal - sur) - 0.45 / mm, 1.25 / mm)
        y = sur + np.nan_to_num((goal - sur) * blend)
        line = np.interp(x[ids], lower[:, 0], lower[:, 2])
        horizontal = np.maximum(lower[0, 0] - x[ids], x[ids] - lower[-1, 0]).clip(0)
        rim = np.hypot(line - z[ids], horizontal)
        w = support[ids] * (1 - fade(rim, 0.65 / mm))
        w *= fade(abs(y - points[ids, 1]) - 1.8 / mm, 1.9 / mm)
        good = np.isfinite(y)
        result[ids[good], 1] += w[good] * (y[good] - points[ids[good], 1])
        result[row["lower"]] = points[row["lower"]]
        result[row["upper"]] = points[row["upper"]]
    return result
