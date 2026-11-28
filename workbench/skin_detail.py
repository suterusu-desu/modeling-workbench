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


def clear_render_rest(detail, carrier, *, clearance, attempts=6):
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
            data = mesh.attributes[f"component{k}"].data
            values = np.empty(len(p), dtype="f4")
            data.foreach_get("value", values)
            values[take] += components[:, k]
            data.foreach_set("value", values)
        mesh.update()
        bpy.context.view_layer.update()
    raise ValueError(f"Native detail exhibits residual rest contacts: {history}")
