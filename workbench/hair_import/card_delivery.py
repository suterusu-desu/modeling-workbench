"""Export normalized card UVs with a Mikk frame and the artist's material channels."""

import json
from pathlib import Path

import numpy as np

from .asset_scene import load_case, members, representation
from .interchange import card_checks
from .studio import select_only


def export(path, destination=None):
    import bpy

    root, cfg = load_case(path)
    dst = Path(destination) if destination else root / "deployment"
    representation(cfg, "cards")
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    records = []
    assets = []
    material_cache = {}
    for obj in members(cfg, "cards"):
        ev = obj.evaluated_get(graph)
        mesh = bpy.data.meshes.new_from_object(
            ev, preserve_all_data_layers=True, depsgraph=graph
        )
        ob = bpy.data.objects.new("Hair · " + obj.name, mesh)
        bpy.context.scene.collection.objects.link(ob)
        ob.matrix_world = obj.matrix_world.copy()
        assets.append(ob)
        layer = next(s for s in cfg["layers"] if obj.name in s["objects"])
        uv = mesh.uv_layers.active
        coords = np.empty((len(mesh.loops), 2), "f4")
        uv.uv.foreach_get("vector", coords.ravel())
        slots = np.empty(len(mesh.polygons), "i4")
        mesh.polygons.foreach_get("material_index", slots)
        loop_faces = np.repeat(
            np.arange(len(mesh.polygons)), [p.loop_total for p in mesh.polygons]
        )
        for i, original in enumerate(list(mesh.materials)):
            key = layer.get("material_atlases", {}).get(original.name, "default")
            folder = dst / "atlases" / key
            info = json.loads((folder / "channels.json").read_text())
            direction = info["source_axis"]
            use = slots[loop_faces] == i
            # Blender UVs are bottom-origin. The exported GLTF and PNG are top-origin.
            q = coords[use].copy()
            q[:, 1] = 1 - q[:, 1]
            u, v = q.T
            transformed = {
                "-v": (u, v),
                "+v": (u, 1 - v),
                "+u": (v, 1 - u),
                "-u": (1 - v, u),
            }[direction]
            coords[use] = np.column_stack((transformed[0], 1 - transformed[1]))
            cache_key = (original.name, key)
            if cache_key not in material_cache:
                material = original.copy()
                material.name = original.name + " · Bureau"
                tree = material.node_tree
                shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")

                def texture(name):
                    node = tree.nodes.new("ShaderNodeTexImage")
                    node.image = bpy.data.images.load(
                        str(folder / (name + ".png")), check_existing=False
                    )
                    if name != "color":
                        node.image.colorspace_settings.name = "Non-Color"
                    else:
                        node.image.alpha_mode = "CHANNEL_PACKED"
                    return node

                color = texture("color")
                tree.links.new(color.outputs["Color"], shader.inputs["Base Color"])
                tree.links.new(color.outputs["Alpha"], shader.inputs["Alpha"])
                if "normal" in info["channels"]:
                    normal = tree.nodes.new("ShaderNodeNormalMap")
                    normal.uv_map = uv.name
                    tree.links.new(
                        texture("normal").outputs["Color"], normal.inputs["Color"]
                    )
                    tree.links.new(normal.outputs[0], shader.inputs["Normal"])
                if "tangent" in info["channels"]:
                    flow = tree.nodes.new("ShaderNodeNormalMap")
                    flow.uv_map = uv.name
                    tree.links.new(
                        texture("tangent").outputs["Color"], flow.inputs["Color"]
                    )
                    tree.links.new(flow.outputs[0], shader.inputs["Tangent"])
                material["bureau_atlas"] = key
                material["bureau"] = {"response": "strands", "family": "fitted"}
                material_cache[cache_key] = material
            mesh.materials[i] = material_cache[cache_key]
        uv.uv.foreach_set("vector", coords.ravel())
        mesh.update()
        for attr in list(mesh.attributes):
            if attr.name.startswith(
                ("artist_", "source_index_", "source_weight_", "workbench_")
            ):
                mesh.attributes.remove(attr)
        records.append(dict(object=obj.name, **card_checks(mesh)))
    select_only(assets)
    if len(assets) > 1:
        bpy.ops.object.join()
    hair = bpy.context.view_layer.objects.active
    for collection, asset in ((bpy.data.meshes, hair.data), (bpy.data.objects, hair)):
        occupied = collection.get("Hair")
        if occupied and occupied != asset:
            occupied.name = "Hair · source"
        asset.name = "Hair"
    hair["bureau_parent_joint"] = cfg.get("head_joint", "head")
    bpy.ops.export_scene.gltf(
        filepath=str(dst / "hair-cards.glb"),
        use_selection=True,
        export_tangents=True,
        export_extras=True,
    )
    from .card_check import orient_tangents

    orient_tangents(dst / "hair-cards.glb")
    (dst / "card-mesh.json").write_text(json.dumps(records, indent=2))
