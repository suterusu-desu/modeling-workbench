"""Native quad-strip cards and feathered scalp carrier for the two shared-rig outputs."""

from pathlib import Path

import numpy as np

from ..strand_lss import json_file
from ..trials import fingerprint
from .layered_optics import LAYERS


def mesh_object(name, points, faces, role):
    import bpy

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    obj = bpy.data.objects.new(name, mesh)
    obj["scalp_role"] = role
    bpy.context.scene.collection.objects.link(obj)
    return obj


def card_material(root):
    import bpy

    mat = bpy.data.materials.new("Wet card fibres · two longitudinal lobes")
    mat.use_nodes = True
    mat.surface_render_method = "DITHERED"
    tree = mat.node_tree
    nodes = tree.nodes
    link = tree.links.new
    primary = nodes.get("Principled BSDF")
    secondary = nodes.new("ShaderNodeBsdfPrincipled")
    for shader, dark, rough, anis, coat in (
        (primary, (0.004, 0.003, 0.0025), 0.16, 0.78, 0.06),
        (secondary, (0.009, 0.0065, 0.0045), 0.24, 0.70, 0.11),
    ):
        shader.inputs["Base Color"].default_value = (*dark, 1)
        shader.inputs["Roughness"].default_value = rough
        shader.inputs["IOR"].default_value = 1.55
        shader.inputs["Specular IOR Level"].default_value = 0.24
        shader.inputs["Anisotropic"].default_value = anis
        shader.inputs["Coat Weight"].default_value = coat
        shader.inputs["Coat Roughness"].default_value = rough
    maps = {}
    for key in (
        "alpha",
        "normal",
        "tangent",
        "ao",
        "depth",
        "root-to-tip",
        "strand-id",
    ):
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(
            str(root / "atlas" / (key + ".png")), check_existing=True
        )
        tex.image.colorspace_settings.name = "Non-Color"
        tex.image.pack()
        tex.label = key
        tex.extension = "CLIP"
        maps[key] = tex.outputs["Color"]

    def vector(op, a, b):
        node = nodes.new("ShaderNodeVectorMath")
        node.operation = op
        link(a, node.inputs[0])
        if isinstance(b, (tuple, list)):
            node.inputs[1].default_value = b
        else:
            link(b, node.inputs[1])
        return node.outputs[0]

    def scale(vec, scalar):
        node = nodes.new("ShaderNodeVectorMath")
        node.operation = "SCALE"
        link(vec, node.inputs[0])
        link(scalar, node.inputs["Scale"])
        return node.outputs[0]

    u = nodes.new("ShaderNodeTangent")
    u.direction_type = "UV_MAP"
    u.uv_map = "WetAtlas"
    surface_normal = nodes.new("ShaderNodeNewGeometry").outputs["Normal"]
    v = vector("CROSS_PRODUCT", surface_normal, u.outputs["Tangent"])
    signed = vector(
        "SUBTRACT", vector("MULTIPLY", maps["tangent"], (2, 2, 2)), (1, 1, 1)
    )
    split = nodes.new("ShaderNodeSeparateXYZ")
    link(signed, split.inputs[0])
    tangent = vector(
        "ADD", scale(u.outputs[0], split.outputs["X"]), scale(v, split.outputs["Y"])
    )
    normal = nodes.new("ShaderNodeNormalMap")
    normal.uv_map = "WetAtlas"
    normal.inputs["Strength"].default_value = 0.46
    link(maps["normal"], normal.inputs["Color"])
    for shader in (primary, secondary):
        link(tangent, shader.inputs["Tangent"])
        link(normal.outputs[0], shader.inputs["Normal"])
    # A darker recessed strand has less secondary body reflection. Shadows
    # and both anisotropic highlights are evaluated in the actual portrait rig.
    lobes = nodes.new("ShaderNodeMixShader")
    response = nodes.new("ShaderNodeMath")
    response.operation = "MULTIPLY"
    link(maps["ao"], response.inputs[0])
    response.inputs[1].default_value = 0.25
    link(response.outputs[0], lobes.inputs[0])
    link(primary.outputs[0], lobes.inputs[1])
    link(secondary.outputs[0], lobes.inputs[2])
    alpha = nodes.new("ShaderNodeMixShader")
    link(maps["alpha"], alpha.inputs[0])
    link(nodes.new("ShaderNodeBsdfTransparent").outputs[0], alpha.inputs[1])
    link(lobes.outputs[0], alpha.inputs[2])
    link(alpha.outputs[0], nodes.get("Material Output").inputs["Surface"])
    return mat


def attach_cap(head, signed, root):
    import bpy

    from ..strand_blender_nodes import attribute

    p = np.empty(len(head.data.vertices) * 3, "f4")
    head.data.vertices.foreach_get("co", p)
    p = p.reshape(-1, 3)
    normals = np.empty(p.size, "f4")
    head.data.vertices.foreach_get("normal", normals)
    normals = normals.reshape(-1, 3)
    head.data.calc_loop_triangles()
    all_tri = np.asarray([t.vertices[:] for t in head.data.loop_triangles])
    if len(signed) != len(p):
        raise ValueError("Scalp cap does not share the native head topology")
    f = all_tri[(signed[all_tri] > -0.0018).all(1)]
    # The scalp perimeter's geodesic support excludes internal oral/ocular surfaces.
    exterior = (
        (p[f].mean(1) - np.array([p[:, 0].mean(), 0, p[:, 2].max() - 0.10]))
        * normals[f].mean(1)
    ).sum(1) > 0
    f = f[exterior]
    idx, local = np.unique(f, return_inverse=True)
    faces = local.reshape(-1, 3)
    cap = mesh_object(
        "Scalp root transition", p[idx] + 0.00045 * normals[idx], faces, "root cap"
    )
    coverage = np.clip((signed[idx] + 0.0015) / 0.012, 0, 1)
    coverage = coverage**2 * (3 - 2 * coverage)
    attribute(cap.data, "root_opacity", "POINT", "FLOAT", 0.94 * coverage)
    attribute(cap.data, "source_vertex", "POINT", "INT", idx)
    mat = bpy.data.materials.new("Feathered eumelanin roots")
    mat.use_nodes = True
    mat.surface_render_method = "DITHERED"
    bs = mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (0.010, 0.007, 0.005, 1)
    bs.inputs["Roughness"].default_value = 0.52
    bs.inputs["Specular IOR Level"].default_value = 0.22
    attr = mat.node_tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "root_opacity"
    mat.node_tree.links.new(attr.outputs["Fac"], bs.inputs["Alpha"])
    cap.data.materials.append(mat)
    np.savez_compressed(
        root / "cap-binding.npz",
        source_vertex=idx,
        faces=faces,
        offset_m=np.float32(0.00045),
        rest=np.asarray([v.co[:] for v in cap.data.vertices], "f4"),
    )
    return cap


def install(root, head):
    from ..strand_blender_nodes import attribute

    root = Path(root)
    material = card_material(root)
    with np.load(root / "ribbon-rig.npz") as rig:
        xyz, layer = rig["surface"], rig["layer"]
        cap = attach_cap(head, rig["perimeter"], root)
    arms = {}
    for j, label in enumerate(LAYERS):
        rows = np.flatnonzero(layer == j)
        geo = xyz[rows]
        n, k, c, _ = geo.shape
        ids = np.arange(n * k * c).reshape(n, k, c)
        # Positive V points from the tip toward the follicle.
        faces = np.stack(
            (ids[:, :-1, :-1], ids[:, :-1, 1:], ids[:, 1:, 1:], ids[:, 1:, :-1]),
            axis=-1,
        ).reshape(-1, 4)
        obj = mesh_object(
            label + " · ribbon strips", geo.reshape(-1, 3), faces, "ribbon"
        )
        obj["rig_sha256"] = fingerprint(root / "ribbon-rig.npz")
        obj.data.materials.append(material)
        uv = obj.data.uv_layers.new(name="WetAtlas")
        tiles = (
            np.choose(j, [0, 1, 2, 5])
            + np.where((rows % 3 == 1) & (j == 1), 1, 0)
            + np.where((rows % 2 == 1) & (j == 2), 1, 0)
        )
        cu = (tiles[:, None, None] + np.linspace(0.012, 0.988, c)[None, None, :]) / 6
        cv = np.linspace(0.992, 0.008, k)[None, :, None]
        coords = np.stack(np.broadcast_arrays(cu, cv), axis=-1).reshape(-1, 2)
        uv.data.foreach_set("uv", coords[faces].astype("f4").ravel())
        attribute(obj.data, "author_rest", "POINT", "FLOAT_VECTOR", geo)
        attribute(
            obj.data, "ribbon_id", "FACE", "INT", np.repeat(rows, (k - 1) * (c - 1))
        )
        obj.hide_render = True
        obj.hide_set(True)
        arms[label] = obj
    return arms, cap


def save_card_arm(root):
    import bpy

    root = Path(root)
    for obj in bpy.context.scene.objects:
        role = obj.get("scalp_role")
        if role == "ribbon":
            obj.hide_render = False
            obj.hide_set(False)
        elif role == "fibres":
            obj.hide_render = True
            obj.hide_set(True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "cards.blend"), compress=True)
    json_file(
        root / "cards.json",
        {
            "rig_sha256": fingerprint(root / "ribbon-rig.npz"),
            "blend_sha256": fingerprint(root / "cards.blend"),
            "atlas_sha256": fingerprint(root / "atlas/atlas.json"),
            "strips": sum(
                len(set(a.value for a in o.data.attributes["ribbon_id"].data))
                for o in bpy.context.scene.objects
                if o.get("scalp_role") == "ribbon"
            ),
        },
    )
