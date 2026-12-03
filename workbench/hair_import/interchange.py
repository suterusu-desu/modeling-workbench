"""Read authored card or curve assets, attach them to an existing head, verify interchange."""

import json
from pathlib import Path

import numpy as np


def _open(source, objects=None):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    return import_objects(source, objects)


def import_objects(source, objects=None):
    """Append named artist objects into the current actor without resetting its scene."""
    import bpy

    before = set(bpy.context.scene.objects)
    source = Path(source).resolve(strict=True)
    args = {"filepath": str(source)}
    ext = source.suffix.lower()
    if ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(**args)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(**args)
    elif ext == ".abc":
        bpy.ops.wm.alembic_import(
            **args, as_background_job=False, set_frame_range=False
        )
    elif ext == ".blend":
        # Link data explicitly and evaluate native curves/Geometry Nodes locally.
        with bpy.data.libraries.load(str(source), link=False) as (src, dst):
            dst.objects = [n for n in src.objects if not objects or n in objects]
        for obj in dst.objects:
            if obj and obj.name not in bpy.context.scene.objects:
                bpy.context.scene.collection.objects.link(obj)
    else:
        raise ValueError(f"Unsupported hair interchange {ext}")
    added = set(bpy.context.scene.objects) - before
    found = [
        o
        for o in sorted(added, key=lambda ob: ob.name)
        if o.type in {"MESH", "CURVE", "CURVES"} and (not objects or o.name in objects)
    ]
    if not found or objects and set(objects) - {o.name for o in found}:
        raise ValueError("Missing named card meshes or authored curves")
    for other in added.difference(found):
        if other.type in {"MESH", "CURVE", "CURVES", "LIGHT", "CAMERA"}:
            other.hide_render = True
            other.hide_viewport = True
    return found


def legacy_points(data):
    """Alembic poly/NURBS centerline controls; Bezier controls have a three-component co."""
    curves = []
    for s in data.splines:
        points = s.bezier_points if s.type == "BEZIER" else s.points
        width = 3 if s.type == "BEZIER" else 4
        points_xyz = np.empty((len(points), width), "f4")
        points.foreach_get("co", points_xyz.ravel())
        curves.append(points_xyz[:, :3])
    if not curves or any(len(c) < 2 for c in curves):
        raise ValueError("Empty or invalid curve soup")
    return np.asarray([len(c) for c in curves]), np.concatenate(curves)


def curve_points(data):
    p = np.empty((len(data.points), 3), dtype="f4")
    data.position_data.foreach_get("vector", p.ravel())
    offsets = np.empty(len(data.curve_offset_data), "i4")
    data.curve_offset_data.foreach_get("value", offsets)
    return np.diff(offsets), p


def card_checks(mesh):
    if not mesh.uv_layers.active:
        raise ValueError(f"{mesh.name} has no card UVs")
    mesh.calc_loop_triangles()
    mesh.calc_tangents(uvmap=mesh.uv_layers.active.name)
    uv = np.empty((len(mesh.loops), 2), "f4")
    mesh.uv_layers.active.uv.foreach_get("vector", uv.ravel())
    frame = np.empty((len(mesh.loops), 3), "f4")
    mesh.loops.foreach_get("tangent", frame.ravel())
    signs = np.empty(len(mesh.loops), "f4")
    mesh.loops.foreach_get("bitangent_sign", signs)
    indices = np.empty((len(mesh.loop_triangles), 3), "i4")
    mesh.loop_triangles.foreach_get("loops", indices.ravel())
    e = uv[indices[:, 1]] - uv[indices[:, 0]]
    f = uv[indices[:, 2]] - uv[indices[:, 0]]
    area = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])
    if (
        not len(area)
        or not np.isfinite(uv).all()
        or not np.isfinite(frame).all()
        or np.max(area) < 1e-12
    ):
        raise ValueError("Invalid native card UV or tangent basis")
    valid = indices[area > 1e-12].ravel()
    if np.min(np.linalg.norm(frame[valid], axis=1)) < 0.99 or not np.all(
        np.isin(signs[valid], [-1, 1])
    ):
        raise ValueError("Non-unit tangent or invalid handedness on a mapped face")
    return {
        "triangles": len(area),
        "uv_degenerate_triangles": int((area <= 1e-12).sum()),
        "tangent_frame": "MikkTSpace",
        "uv_layer": mesh.uv_layers.active.name,
    }


def bind_points(tree, vertices, triangles, p):
    """Project the attachment and preserve the exact signed rest-space offset."""
    ids = np.fromiter(
        (tree.find_nearest(tuple(point))[2] for point in p),
        dtype=np.int32,
        count=len(p),
    )
    tri = vertices[triangles[ids]]
    e = tri[:, 1] - tri[:, 0]
    f = tri[:, 2] - tri[:, 0]
    n = np.cross(e, f)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    if np.min(norm) <= 1e-15:
        raise ValueError("Degenerate triangle in target binding")
    n /= norm
    basis = np.stack((e, f, n), axis=-1)
    coordinate = np.linalg.solve(basis, (p - tri[:, 0])[..., None])[..., 0].astype("f4")
    reconstructed = tri[:, 0] + np.einsum("nij,nj->ni", basis, coordinate)
    return (
        ids,
        coordinate,
        float(np.linalg.norm(reconstructed - p, axis=1).max(initial=0)),
    )


def bind_asset(
    source, head, topology, output, objects=None, transform=None, write_asset=True
):
    import bpy
    from mathutils import Matrix
    from mathutils.bvhtree import BVHTree

    from ..trials import fingerprint
    from .studio import select_only

    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    meshes = _open(source, objects)

    def load(path):
        with np.load(path) as archive:
            return archive["head"]

    vertices = load(head).astype("f8")
    triangles = load(topology).astype("i4")
    surface = BVHTree.FromPolygons(
        vertices.tolist(), triangles.tolist(), all_triangles=True
    )
    xf = np.asarray(transform if transform is not None else np.eye(4), dtype="f8")
    if (
        xf.shape != (4, 4)
        or not np.isfinite(xf).all()
        or not np.allclose(xf[3], [0, 0, 0, 1])
        or abs(np.linalg.det(xf[:3, :3])) < 1e-12
    ):
        raise ValueError("Expected nonsingular affine input-to-head transform")
    report = []
    fields = {}
    cards = []
    curves = []
    deps = bpy.context.evaluated_depsgraph_get()
    # Snapshot before attaching transforms: children can share an imported parent.
    original = {o.name: o.matrix_world.copy() for o in meshes}
    for i, obj in enumerate(meshes):
        checked = obj.evaluated_get(deps)
        geom = checked.data
        world = xf @ np.asarray(original[obj.name])
        entry = {"object": obj.name, "field": f"object{i:03d}"}
        if checked.type == "MESH":
            entry.update(card_checks(geom))
            p = np.empty((len(geom.vertices), 3), "f4")
            geom.vertices.foreach_get("co", p.ravel())
            cards.append(obj)
        elif checked.type in {"CURVE", "CURVES"}:
            counts, p = (legacy_points if checked.type == "CURVE" else curve_points)(
                geom
            )
            if (counts < 2).any() or not np.isfinite(p).all():
                raise ValueError("Invalid authored curve data")
            entry.update(curves=len(counts), points=len(p))
            p = p[np.cumsum(counts, dtype=np.int64) - counts]
            curves.append(obj)
        else:
            raise ValueError(f"Unsupported evaluated geometry {checked.type}")
        p = p @ world[:3, :3].T + world[:3, 3]
        ids, bind, residual = bind_points(surface, vertices, triangles, p)
        if residual > 1e-6:
            raise ValueError("Rest reconstruction exceeded one micrometre")
        fields[entry["field"] + "_host"] = ids
        fields[entry["field"] + "_bind"] = bind
        entry["rest_max_mm"] = 1000 * residual
        report.append(entry)
    np.savez_compressed(dest / "binding.npz", **fields)
    if write_asset:
        for obj in meshes:
            obj.parent = None
            obj.matrix_world = Matrix(xf.tolist()) @ original[obj.name]
        if cards:
            select_only(cards)
            bpy.ops.export_scene.gltf(
                filepath=str(dest / "cards.glb"),
                use_selection=True,
                export_tangents=True,
            )
        if curves:
            select_only(curves)
            bpy.ops.wm.alembic_export(
                filepath=str(dest / "strands.abc"),
                selected=True,
                as_background_job=False,
                start=bpy.context.scene.frame_current,
                end=bpy.context.scene.frame_current,
                curves_as_mesh=False,
            )
    record = {
        "format": "workbench.hair-import/1",
        "source_sha256": fingerprint(Path(source)),
        "target_sha256": fingerprint(Path(head)),
        "topology_sha256": fingerprint(Path(topology)),
        "space": "head-local Blender metres",
        "objects": report,
    }
    (dest / "binding.json").write_text(json.dumps(record, indent=2))
    return record
