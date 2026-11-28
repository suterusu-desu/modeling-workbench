"""Apply an indexed fit while preserving ICT shape-key deltas and native polygon identities."""

import numpy as np


def rebase(skin, original, goal, *, fixed_keys=()):
    from .facial_hair import cKDTree_native
    from .face_fit import points
    import bpy

    before = points(skin)
    distance, ids = cKDTree_native(original, before)
    if distance > 1e-6 or len(np.unique(ids)) != len(before):
        raise ValueError("Trial skin diverges from its measured carrier")
    transform = np.asarray(skin.matrix_world)[:3, :3]
    shift = np.empty_like(before)
    shift[ids] = (goal - original) @ np.linalg.inv(transform).T
    collections = [skin.data.vertices]
    if skin.data.shape_keys:
        collections += [
            key.data
            for key in skin.data.shape_keys.key_blocks
            if key.name not in fixed_keys
        ]
    for collection in collections:
        coords = np.empty(len(before) * 3, "f4")
        collection.foreach_get("co", coords)
        collection.foreach_set(
            "co", (coords.reshape(-1, 3) + shift).astype("f4").ravel()
        )
    skin.data.update()
    bpy.context.view_layer.update()
    return ids


def receiver(skin, reference, output):
    """Capture the evaluated surface and its genuine per-loop ICT tangent frames."""
    import bpy

    g = bpy.context.evaluated_depsgraph_get()
    ev = skin.evaluated_get(g)
    me = ev.to_mesh()
    try:
        uv = me.uv_layers.active
        me.calc_tangents(uvmap=uv.name)
        me.calc_loop_triangles()
        if reference is None:
            data = {"uv": np.asarray([v.uv[:] for v in uv.data], dtype="f4")}
        else:
            with np.load(reference) as base:
                data = {k: base[k] for k in base.files}
        ids = np.array([l.vertex_index for l in me.loops])
        data["vertices"] = ids
        transform = np.asarray(ev.matrix_world)
        data["pos"] = (
            np.array([v.co[:] for v in me.vertices])[ids] @ transform[:3, :3].T
            + transform[:3, 3]
        ).astype("f4")
        data["normal"] = np.array([n.vector[:] for n in me.corner_normals], "f4")
        data["tangent"] = np.array([l.tangent[:] for l in me.loops], "f4")
        data["sign"] = np.array([l.bitangent_sign for l in me.loops], "f4")
        data["tri"] = np.array([t.loops[:] for t in me.loop_triangles], "i4")
        np.savez(output, **data)
    finally:
        ev.to_mesh_clear()


def endpoint(skin, neutral, goal, *, replace=False):
    from .facial_hair import cKDTree_native
    from .face_fit import points

    error, ids = cKDTree_native(neutral, points(skin))
    if error > 1e-6 or len(np.unique(ids)) != len(neutral):
        raise ValueError("Neutral binding differs")
    name = "Registered closed lids"
    if replace:
        key = skin.data.shape_keys.key_blocks[name]
    else:
        key = skin.shape_key_add(name=name, from_mix=False)
    shift = np.empty_like(neutral)
    shift[ids] = (goal - neutral) @ np.linalg.inv(
        np.asarray(skin.matrix_world)[:3, :3]
    ).T
    coords = np.empty(len(neutral) * 3, "f4")
    key.relative_key.data.foreach_get("co", coords)
    key.data.foreach_set("co", (coords.reshape(-1, 3) + shift).astype("f4").ravel())
    return key
