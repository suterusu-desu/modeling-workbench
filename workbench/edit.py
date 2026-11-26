"""Small explicit edits to an isolated copy. Input coordinates are Blender-local."""

import math

from . import materials


def assemble(spec, out):
    from .assemble_native import assemble as build

    return build(spec, out)


def apply(spec, out):
    import bpy
    from mathutils import Matrix, Vector

    from .inspect import bounds

    supported = {
        "scale",
        "floor",
        "offsets",
        "assignments",
        "texture_limit",
        "normalize_weights",
        "origin",
        "weld",
        "bake_color",
    }
    if set(spec) - supported:
        raise ValueError("Unknown edit operation")
    roots = [o for o in bpy.context.scene.objects if o.parent is None]
    scale = float(spec.get("scale", 1))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be finite and positive")
    for obj in roots:
        obj.matrix_world = Matrix.Scale(scale, 4) @ obj.matrix_world
    for item in spec.get("offsets", []):
        obj = bpy.data.objects[item["object"]]
        obj.data = obj.data.copy()
        delta = Vector(item["delta"])
        if len(delta) != 3 or not all(map(math.isfinite, delta)):
            raise ValueError("Expected a finite XYZ offset")
        for index in set(item["vertices"]):
            if not 0 <= index < len(obj.data.vertices):
                raise ValueError("Vertex index outside the mesh")
            obj.data.vertices[index].co += delta
    for item in spec.get("assignments", []):
        obj = bpy.data.objects[item["object"]]
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        materials.assign(obj, item["source"], item["role"], item["faces"])
    for name in spec.get("normalize_weights", []):
        obj = bpy.data.objects[name]
        rig = obj.find_armature()
        if rig is None:
            raise ValueError("Expected an armature-bound mesh")
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        groups = {
            g.index: g
            for g in obj.vertex_groups
            if g.name in rig.data.bones and rig.data.bones[g.name].use_deform
        }
        for vertex in obj.data.vertices:
            weights = [
                (groups[w.group], w.weight) for w in vertex.groups if w.group in groups
            ]
            total = sum(v for _, v in weights)
            if total:
                for group, weight in weights:
                    group.add([vertex.index], weight / total, "REPLACE")
    if "texture_limit" in spec:
        for image in bpy.data.images:
            if image.source == "FILE":
                materials.resize(image, spec["texture_limit"])
    for item in spec.get("origin", []):
        obj = bpy.data.objects[item["object"]]
        if obj.type != "MESH" or obj.children or obj.modifiers or obj.animation_data:
            raise ValueError(
                "Origin relocation requires an unmodified static mesh with no children"
            )
        pivot = Vector(item["local_xyz"])
        obj.data = obj.data.copy()
        obj.data.transform(Matrix.Translation(-pivot), shape_keys=True)
        obj.matrix_world = obj.matrix_world @ Matrix.Translation(pivot)
    for item in spec.get("weld", []):
        import bmesh

        obj = bpy.data.objects[item["object"]]
        if obj.type != "MESH" or obj.data.shape_keys or obj.vertex_groups:
            raise ValueError("Seam welding requires static geometry")
        distance = float(item["distance"])
        if not math.isfinite(distance) or distance <= 0:
            raise ValueError("Expected a positive local-space weld distance")
        obj.data = obj.data.copy()
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.verts.ensure_lookup_table()
            ids = set(item["vertices"])
            if any(i < 0 or i >= len(bm.verts) for i in ids):
                raise ValueError("Weld vertex outside mesh")
            bmesh.ops.remove_doubles(
                bm, verts=[bm.verts[i] for i in ids], dist=distance
            )
            bm.to_mesh(obj.data)
        finally:
            bm.free()
    if bake := spec.get("bake_color"):
        materials.bake_color(
            bpy.data.objects[bake["object"]], bake["size"], out / "diffuse.png"
        )
    bpy.context.view_layer.update()
    if spec.get("floor"):
        low, _ = bounds()
        for obj in roots:
            obj.location.z -= low[2]
        bpy.context.view_layer.update()
