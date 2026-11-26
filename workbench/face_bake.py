"""CPU rebake from source surface correspondence into the two ICT UV tiles."""

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from .face_fit import activate, points


def correspondence(source, target):
    """Map target corners to real source triangles and interpolate their UVs and colours."""
    mesh = source.data
    mesh.calc_loop_triangles()
    tris = np.array([t.vertices[:] for t in mesh.loop_triangles])
    loops = np.array([t.loops[:] for t in mesh.loop_triangles])
    material_ids = np.array([t.material_index for t in mesh.loop_triangles])
    xyz = points(source)
    tree = BVHTree.FromPolygons(xyz.tolist(), tris.tolist(), all_triangles=True)
    pos = points(target)
    centers = [np.mean(pos[list(f.vertices)], axis=0) for f in target.data.polygons]
    face_tri = np.array([tree.find_nearest(p)[2] for p in centers])
    result = [tree.find_nearest(p) for p in pos]
    nearest = np.array([r[2] for r in result])
    p = np.array([r[0] for r in result])
    corners = np.array([l.vertex_index for l in target.data.loops])
    poly = np.repeat(face_tri, [f.loop_total for f in target.data.polygons])
    face = nearest[corners]
    # Never interpolate a triangle across two source materials or two UV islands.
    # Use the face-centre chart for a corner that falls across an atlas seam.
    if mesh.uv_layers.active:
        uv = np.array([l.uv[:] for l in mesh.uv_layers.active.data])
        seam = (
            np.linalg.norm(uv[loops[face]].mean(1) - uv[loops[poly]].mean(1), axis=1)
            > 0.25
        )
    else:
        seam = np.zeros(len(face), bool)
    face = np.where(seam | (material_ids[face] != material_ids[poly]), poly, face)
    a, b, c = xyz[tris[face]].transpose(1, 0, 2)
    ab, ac, ap = b - a, c - a, p[corners] - a
    dot = lambda v, w: np.einsum("ij,ij->i", v, w)
    aa, cc, bc = dot(ab, ab), dot(ac, ac), dot(ab, ac)
    denom = np.maximum(aa * cc - bc * bc, 1e-24)
    v = (cc * dot(ap, ab) - bc * dot(ap, ac)) / denom
    w = (aa * dot(ap, ac) - bc * dot(ap, ab)) / denom
    weights = np.clip(np.column_stack((1 - v - w, v, w)), 0, 1)
    weights /= weights.sum(1)[:, None]
    return material_ids[face_tri], tris[face], loops[face], weights


def bake(source, target, size, project_surface=False):
    if size not in (64, 128, 256, 512, 1024, 2048, 4096):
        raise ValueError("Unsupported facial bake size")
    if not source.data.materials:
        raise ValueError("Source skin has no PBR material to bake")
    src_ids, src_vertices, src_loops, weights = correspondence(source, target)
    # A disposable copy samples the imported shader using projected source UVs.
    # The destination UV map stays explicit on every bake; no cage rays can miss.
    proxy = bpy.data.objects.new("Bake correspondence", target.data.copy())
    bpy.context.collection.objects.link(proxy)
    proxy.shape_key_clear()
    proxy.matrix_world = target.matrix_world.copy()
    mesh = proxy.data
    dst_uv = mesh.uv_layers.active
    dst_uv.name = "FacialBakeDestination"
    orig = source.data
    for layer in orig.uv_layers:
        mapped = mesh.uv_layers.new(name=layer.name)
        coords = np.array([item.uv[:] for item in layer.data])
        mapped.uv.foreach_set(
            "vector",
            np.einsum("ni,nij->nj", weights, coords[src_loops]).astype("f4").ravel(),
        )
        if layer == orig.uv_layers.active:
            mapped.active_render = True
    for attr in orig.color_attributes:
        if attr.domain not in ("POINT", "CORNER"):
            continue
        color = mesh.color_attributes.new(
            name=attr.name, type="FLOAT_COLOR", domain="CORNER"
        )
        values = np.array([entry.color[:] for entry in attr.data])
        mapped = values[src_vertices if attr.domain == "POINT" else src_loops]
        color.data.foreach_set(
            "color", np.einsum("ni,nij->nj", weights, mapped).astype("f4").ravel()
        )
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.render.bake.use_selected_to_active = False
    scene.render.bake.margin = max(3, size // 128)
    slots = list(target.data.materials)
    dst_ids = np.array([p.material_index for p in mesh.polygons])
    mesh.materials.clear()
    src_uv = orig.uv_layers.active.name if orig.uv_layers.active else None
    pairs = sorted(set(zip(dst_ids, src_ids)))
    for dst, src in pairs:
        original = orig.materials[int(src)]
        mat = original.copy()
        mat.use_nodes = True
        mesh.materials.append(mat)
        nt = mat.node_tree
        if src_uv:
            uv_node = nt.nodes.new("ShaderNodeUVMap")
            uv_node.uv_map = src_uv
            for node in list(nt.nodes):
                if node.type == "TEX_IMAGE" and not node.inputs["Vector"].is_linked:
                    nt.links.new(uv_node.outputs[0], node.inputs["Vector"])
                if node.type == "NORMAL_MAP" and not node.uv_map:
                    node.uv_map = src_uv
    by_pair = {pair: i for i, pair in enumerate(pairs)}
    mesh.polygons.foreach_set(
        "material_index",
        np.array([by_pair[p] for p in zip(dst_ids, src_ids)], dtype="i4"),
    )
    activate(proxy)
    images = {}
    for kind in ("DIFFUSE", "NORMAL", "ROUGHNESS"):
        maps = [
            bpy.data.images.new(mat.name + " " + kind, size, size, alpha=False)
            for mat in slots
        ]
        for im in maps:
            if kind != "DIFFUSE":
                im.colorspace_settings.name = "Non-Color"
        for i, (dst, _) in enumerate(pairs):
            nt = mesh.materials[i].node_tree
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = maps[dst]
            nt.nodes.active = node
        args = {"type": kind, "uv_layer": dst_uv.name}
        if kind == "DIFFUSE":
            args["pass_filter"] = {"COLOR"}
        bpy.ops.object.bake(**args)
        if project_surface:
            # The interpolated proxy fills occluded texels. Ray-bake the intact
            # source per texel to preserve details across fragmented atlas charts.
            for material, image in zip(slots, maps, strict=True):
                node = material.node_tree.nodes.new("ShaderNodeTexImage")
                node.image = image
                material.node_tree.nodes.active = node
            activate(target)
            source.select_set(True)
            reach = float(np.ptp(points(target)[:, 2]) * 0.16)
            bpy.ops.object.bake(
                **{**args, "uv_layer": target.data.uv_layers.active.name},
                use_selected_to_active=True,
                cage_extrusion=reach,
                max_ray_distance=reach * 2.5,
                use_clear=False,
            )
            activate(proxy)
            scene.render.bake.use_selected_to_active = False
        for im in maps:
            im.pack()
        images[kind] = maps
    bpy.data.objects.remove(proxy, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    if project_surface:
        from .face_projection import projected_albedo

        projected_albedo(source, target, images["DIFFUSE"])
    for i, mat in enumerate(slots):
        tree = mat.node_tree
        shader = tree.nodes.get("Principled BSDF")
        for kind, socket in [
            ("DIFFUSE", "Base Color"),
            ("ROUGHNESS", "Roughness"),
            ("NORMAL", "Normal"),
        ]:
            tex = tree.nodes.new("ShaderNodeTexImage")
            tex.image = images[kind][i]
            output = tex.outputs["Color"]
            if kind == "NORMAL":
                normal = tree.nodes.new("ShaderNodeNormalMap")
                if project_surface:
                    normal.inputs["Strength"].default_value = 0.18
                tree.links.new(output, normal.inputs["Color"])
                output = normal.outputs["Normal"]
            tree.links.new(output, shader.inputs[socket])
    return {k: [im.name for im in maps] for k, maps in images.items()}
