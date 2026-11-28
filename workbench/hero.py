"""Derive a UV-preserving hero and bake the original Ultra surface normal field."""

import bpy
import numpy as np
from pathlib import Path
from .face_fit import activate, points
from .blender import load_asset


def derive(out, target_count, slot=None):
    sources = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    counts = [sum(p.loop_total - 2 for p in o.data.polygons) for o in sources]
    raw = sum(counts)
    minimum = 1 if slot in {"head", "garment"} else 2
    if len(sources) < minimum or not 1000 <= target_count <= 150000:
        raise ValueError("Expected source geometry for the selected part and a runtime budget")
    heroes = []
    for obj, count in zip(sources, counts, strict=True):
        if count < 1:
            raise ValueError("Empty part: " + obj.name)
        heroes.append(
            reduce_part(
                obj, min(count, max(16, round(target_count * count / raw))), count
            )
        )
    activate(heroes[0])
    for hero in heroes:
        hero.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(out / "hero.glb"), use_selection=True, export_animations=False
    )
    return {
        "source_triangles": raw,
        "hero_triangles": sum(
            sum(f.loop_total - 2 for f in o.data.polygons) for o in heroes
        ),
        "parts": [o.name for o in heroes],
        "normal_resolution": 4096,
    }


def reduce_part(source, target_count, raw):
    hero = source.copy()
    hero.data = source.data.copy()
    bpy.context.collection.objects.link(hero)
    hero.name = source.name + " (hero)"
    activate(hero)
    # Join coincident import splits. Blender retains UVs on face corners.
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(hero.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bm.to_mesh(hero.data)
    bm.free()
    xyz = points(hero)
    h = max(np.ptp(xyz[:, 2]), 1e-6 * np.ptp(xyz, axis=0).max(), 1e-12)
    mod = hero.modifiers.new("Curvature-sensitive hero reduction", "DECIMATE")
    mod.ratio = target_count / raw
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    nr = sum(p.loop_total - 2 for p in hero.data.polygons)
    if nr < 1 or nr > max(target_count + 8, target_count * 1.08):
        raise ValueError(
            f"Part {source.name} produced {nr} triangles for a budget of {target_count}"
        )
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.render.bake.use_clear = True
    maps = []
    for i, original in enumerate(list(hero.data.materials)):
        mat = original.copy()
        hero.data.materials[i] = mat
        nodes = mat.node_tree.nodes
        # A 4K map on the dominant surface; match smaller packed UV islands to their texel allocation.
        sizes = [max(n.image.size) for n in nodes if n.type == "TEX_IMAGE" and n.image]
        resolution = 4096 if raw >= 100000 else min(2048, max(sizes, default=256))
        im = bpy.data.images.new(
            "Ultra tangent normal " + str(i), resolution, resolution, alpha=False
        )
        im.colorspace_settings.name = "Non-Color"
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = im
        nodes.active = tex
        maps.append((mat, tex, im))
    activate(hero)
    source.select_set(True)
    bpy.ops.object.bake(
        type="NORMAL",
        normal_space="TANGENT",
        use_selected_to_active=True,
        cage_extrusion=0.0018 * h,
        max_ray_distance=0.0048 * h,
        margin=12,
    )
    for mat, tex, im in maps:
        im.pack()
        ns = mat.node_tree.nodes
        normal = ns.new("ShaderNodeNormalMap")
        mat.node_tree.links.new(tex.outputs[0], normal.inputs["Color"])
        mat.node_tree.links.new(
            normal.outputs[0],
            next(n for n in ns if n.type == "BSDF_PRINCIPLED").inputs["Normal"],
        )
    return hero


def bind_donor(path, out):
    original = set(bpy.context.scene.objects)
    heroes = [o for o in original if o.type == "MESH"]
    p = np.vstack([points(o) for o in heroes])
    load_asset(Path(path))
    imported = set(bpy.context.scene.objects) - original
    donors = sorted(
        (o for o in imported if o.type == "MESH" and o.find_armature()),
        key=lambda o: o.name,
    )
    if not donors or len({o.find_armature() for o in donors}) != 1:
        raise ValueError("Supply one humanoid donor armature with its skinned meshes")
    donor = donors[0]
    rig = donor.find_armature()
    activate(donor)
    for obj in donors:
        obj.select_set(True)
    if len(donors) > 1:
        bpy.ops.object.join()
        imported = set(bpy.context.scene.objects) - original
    q = points(donor)
    from mathutils import Matrix, Vector

    def origin(a):
        return (a.max(0) + a.min(0)) * 0.5

    scale = np.ptp(p[:, 2]) / np.ptp(q[:, 2])
    xf = Matrix.Translation(Vector(origin(p) - scale * origin(q))) @ Matrix.Scale(
        scale, 4
    )
    for o in imported:
        if o.parent not in imported:
            o.matrix_world = xf @ o.matrix_world
    bpy.context.view_layer.update()
    for hero in heroes:
        rest = points(hero)
        activate(donor)
        hero.select_set(True)
        bpy.ops.object.data_transfer(
            data_type="VGROUP_WEIGHTS",
            vert_mapping="POLYINTERP_NEAREST",
            layers_select_src="ALL",
            layers_select_dst="NAME",
            use_create=True,
        )
        activate(hero)
        bpy.ops.object.vertex_group_limit_total(limit=4, group_select_mode="ALL")
        bpy.ops.object.vertex_group_normalize_all(lock_active=False)
        if any(
            abs(sum(g.weight for g in v.groups) - 1) > 1e-4 for v in hero.data.vertices
        ):
            raise ValueError("Invalid transferred weights")
        world = hero.matrix_world.copy()
        hero.parent = rig
        hero.matrix_world = world
        hero.modifiers.new("Humanoid skin", "ARMATURE").object = rig
        bpy.context.view_layer.update()
        if abs(points(hero) - rest).max() > 1e-6:
            raise ValueError("Rest surface moved")
        activate(hero)
    for hero in heroes:
        hero.select_set(True)
    rig.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(out / "hero-rig.glb"), use_selection=True, export_animations=False
    )
    return {"joints": len(rig.data.bones), "vertices": len(p), "scale": float(scale)}
