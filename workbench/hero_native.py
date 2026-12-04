"""Capture a native DNA body, bind skeleton and Mikk tangent frames on a CPU Blender worker."""

import numpy as np

from .metahuman.runtime import Runtime, Surface


def capture(bindings, body_dna, head_dna, lod, destination):
    import bpy

    body = Runtime(bindings, body_dna)
    reader = body.reader
    meshes = list(reader.getMeshIndicesForLOD(lod))
    names = [reader.getMeshName(i) for i in meshes]
    if len(meshes) != 1 or "body" not in names[0].lower():
        raise ValueError(f"Expected one native body mesh at LOD {lod}: {names}")
    surface = Surface(reader, meshes[0])
    mesh = bpy.data.meshes.new("Body")
    # Native positions already use DNA axes. Do not ask Blender's scene exporter
    # to reinterpret this numerical buffer as a rotated, scaled armature.
    mesh.from_pydata(surface.rest * 0.01, [], surface.faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    uv = np.asarray(surface.uv, "f4").copy()
    uv[:, 1] = 1 - uv[:, 1]  # glTF texture coordinates use a top-left origin.
    tex = mesh.uv_layers.new(name="UVMap")
    tex.uv.foreach_set("vector", uv.ravel())
    idx = np.asarray(reader.getVertexLayoutNormalIndices(meshes[0]))
    layout = np.concatenate(
        [
            reader.getFaceVertexLayoutIndices(meshes[0], i)
            for i in range(reader.getFaceCount(meshes[0]))
        ]
    )
    normals = np.column_stack(
        [getattr(reader, "getVertexNormal" + axis + "s")(meshes[0]) for axis in "XYZ"]
    )
    if len(normals):
        mesh.normals_split_custom_set(normals[idx[layout]].tolist())
    mesh.calc_loop_triangles()
    mesh.calc_tangents(uvmap=tex.name)
    loops = np.empty(len(mesh.loops), "i4")
    mesh.loops.foreach_get("vertex_index", loops)
    tris = np.empty((len(mesh.loop_triangles), 3), "i4")
    mesh.loop_triangles.foreach_get("loops", tris.ravel())
    normal = np.empty((len(loops), 3), "f4")
    tangent = np.empty_like(normal)
    signs = np.empty(len(loops), "f4")
    mesh.corner_normals.foreach_get("vector", normal.ravel())
    mesh.loops.foreach_get("tangent", tangent.ravel())
    mesh.loops.foreach_get("bitangent_sign", signs)
    head = Runtime(bindings, head_dna)
    h = head.reader
    head_meshes = list(h.getMeshIndicesForLOD(0))
    roles = [h.getMeshName(i).split("_lod")[0] for i in head_meshes]
    face = Surface(h, head_meshes[roles.index("head")])
    head_neutral = np.zeros_like(head.neutral)
    head_neutral[:, 6] = 1
    head_frames = head.global_joints(head_neutral)
    morph_rows = []
    from .hero_model import clean_morph

    for mesh_index, role in zip(head_meshes, roles, strict=True):
        total = retained = 0
        for i in range(h.getBlendShapeTargetCount(mesh_index)):
            metres = (
                np.column_stack(
                    [
                        getattr(h, "getBlendShapeTargetDelta" + axis + "s")(
                            mesh_index, i
                        )
                        for axis in "XYZ"
                    ]
                )
                * 0.01
            )
            active = clean_morph(metres)
            total += len(active)
            retained += int(active.sum())
        morph_rows.append([total, retained])
    eye_centres = []
    eye_spans = {}
    for i in head.reader.getMeshIndicesForLOD(0):
        name = head.reader.getMeshName(i)
        if name.startswith(("eyeLeft_", "eyeRight_")):
            points = np.column_stack(
                [
                    getattr(head.reader, "getVertexPosition" + axis + "s")(i)
                    for axis in "XYZ"
                ]
            )
            eye_centres.append((points.max(0) + points.min(0)) * 0.005)
            eye_spans[name] = (points.max(0) - points.min(0)) * 10
    neutral_delta = np.zeros_like(body.neutral)
    neutral_delta[:, 6] = 1
    frames = body.global_joints(neutral_delta)
    axes = reader.getCoordinateSystem()
    import dna

    if (axes.x, axes.y, axes.z) != (
        dna.Direction_left,
        dna.Direction_up,
        dna.Direction_front,
    ):
        raise ValueError(
            "Expected the native MetaHuman left/up/front basis for the bind space"
        )
    if len(eye_centres) != 2:
        raise ValueError("DNA has no paired LOD0 eyes")
    np.savez(
        destination,
        positions=surface.rest * 0.01,
        loops=loops,
        triangles=tris,
        head_joints=np.array([h.getJointName(i) for i in range(h.getJointCount())]),
        head_parents=head.parents,
        head_frames=head_frames,
        head_cm=face.rest,
        head_border=boundary(face.faces),
        body_border=boundary(surface.faces),
        head_roles=roles,
        head_mesh_names=[h.getMeshName(i) for i in head_meshes],
        animated=[h.getAnimatedMapName(i) for i in h.getAnimatedMapIndicesForLOD(0)],
        native_morph_rows=morph_rows,
        normal=normal,
        tangent=np.column_stack((tangent, signs)),
        uv=uv,
        skin_vertices=surface.vertices,
        skin_weights=surface.weights,
        skin_joints=surface.joints,
        joint_names=np.array(
            [reader.getJointName(i) for i in range(reader.getJointCount())]
        ),
        parents=body.parents,
        frames=frames,
        eyes=np.array(eye_centres),
        native_eye_extents_mm=np.array(list(eye_spans.values())),
        raw_controls=np.array(head.names),
        version=head.version,
    )


def boundary(faces):
    """Return vertex indices on topological boundaries, independent of UV seams."""
    edges = np.concatenate([np.column_stack((f, np.roll(f, -1))) for f in faces])
    edge, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return np.unique(edge[count == 1])


def locked_images(folder, names):
    """Read the signed blend's actual packed bytes, including locally retouched maps."""
    from pathlib import Path

    import bpy

    folder = Path(folder)
    folder.mkdir()
    for name in names:
        image = bpy.data.images.get(name)
        if image and image.users and image.packed_file:
            (folder / name).write_bytes(image.packed_file.data)


def mikkt_tangents(source, destination):
    """Compute MikkTSpace corner tangents in Blender for a batch of indexed triangle meshes."""
    import bpy

    out = {}
    with np.load(source, allow_pickle=False) as data:
        count = int(data["count"])
        for i in range(count):
            positions = data[f"pos_{i}"]
            normals = data[f"nrm_{i}"]
            uvs = data[f"uv_{i}"]
            indices = data[f"idx_{i}"].reshape(-1, 3)
            mesh = bpy.data.meshes.new(f"Mikk_{i}")
            mesh.from_pydata(positions.tolist(), [], indices.tolist())
            mesh.update()
            mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
            loops = np.empty(len(mesh.loops), "i4")
            mesh.loops.foreach_get("vertex_index", loops)
            tex = mesh.uv_layers.new(name="UVMap")
            # Blender uses bottom-left V while glTF uses top-left V.
            bl_uv = uvs[loops].astype("f4", copy=True)
            bl_uv[:, 1] = 1.0 - bl_uv[:, 1]
            tex.uv.foreach_set("vector", bl_uv.ravel())
            mesh.normals_split_custom_set(normals[loops].tolist())
            mesh.calc_tangents(uvmap=tex.name)
            tangent = np.empty((len(loops), 3), "f4")
            signs = np.empty(len(loops), "f4")
            mesh.loops.foreach_get("tangent", tangent.ravel())
            mesh.loops.foreach_get("bitangent_sign", signs)
            # Degenerate UV triangles can yield zero tangents; fall back to an orthogonal frame.
            lengths = np.linalg.norm(tangent, axis=1)
            bad = ~np.isfinite(lengths) | (lengths < 1e-6)
            if np.any(bad):
                n = normals[loops[bad]]
                n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
                ref = np.where(
                    np.abs(n[:, 1:2]) < 0.9,
                    np.array([0.0, 1.0, 0.0], dtype="f4"),
                    np.array([1.0, 0.0, 0.0], dtype="f4"),
                )
                t = np.cross(ref, n)
                t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
                tangent[bad] = t
                signs[bad] = 1.0
            else:
                tangent /= lengths[:, None]
            signs = np.where(signs < 0.0, -1.0, 1.0).astype("f4")
            out[f"loops_{i}"] = loops
            out[f"tangent_{i}"] = np.column_stack((tangent, signs)).astype("<f4")
            bpy.data.meshes.remove(mesh)
    np.savez(destination, count=count, **out)
