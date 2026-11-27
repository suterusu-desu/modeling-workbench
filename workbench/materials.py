"""Native material evidence and explicit artist-supplied face assignments."""

ROLES = ("skin", "hair", "eyes", "cloth", "glass")


def describe(mat):
    nodes = mat.node_tree.nodes if mat.node_tree else []
    return {
        "name": mat.name,
        "role": mat.get("material_role"),
        "principled": [
            {
                name: (list(s.default_value) if name == "Base Color" else s.default_value)
                for name in ("Base Color", "Metallic", "Roughness", "Alpha")
                if (s := n.inputs.get(name)) is not None and not s.is_linked
            }
            for n in nodes
            if n.type == "BSDF_PRINCIPLED"
        ],
        "nodes": [n.type for n in nodes],
        "textures": [
            {
                "node": n.name,
                "image": n.image.name if n.image else None,
                "size": list(n.image.size) if n.image else [],
                "outputs_to": [link.to_socket.name for sock in n.outputs for link in sock.links],
            }
            for n in nodes
            if n.type == "TEX_IMAGE"
        ],
    }


def assign(obj, source, role, faces):
    """Duplicate an authored shader so splitting a region preserves its texture graph."""
    if role not in ROLES or not faces:
        raise ValueError("Supply a supported material role and explicit polygon IDs")
    mesh = obj.data
    index = mesh.materials.find(source)
    if index < 0 or any(
        i < 0 or i >= len(mesh.polygons) or mesh.polygons[i].material_index != index for i in faces
    ):
        raise ValueError("Face list must belong to the named source slot")
    mat = mesh.materials[index].copy()
    mat.name = role
    mat["material_role"] = role
    mesh.materials.append(mat)
    for i in faces:
        mesh.polygons[i].material_index = len(mesh.materials) - 1


def resize(image, limit):
    if limit <= 0 or not all(image.size):
        raise ValueError("Positive texture limit and loaded image required")
    scale = min(1.0, limit / max(image.size))
    if scale < 1:
        image.scale(*(max(1, round(n * scale)) for n in image.size))
        image.pack()


def bake_color(obj, size, destination):
    """Bake the diffuse color pass of authored shaders into the object's active UV map."""
    import bpy

    if not obj.data.uv_layers.active or not 16 <= size <= 4096:
        raise ValueError("A UV map and a 16–4096 px texture size are required")
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    image = bpy.data.images.new("Baked diffuse", width=size, height=size)
    previous = []
    try:
        for mat in set(obj.data.materials):
            if mat is None or not mat.node_tree:
                raise ValueError("Baking requires a shader in each material slot")
            nodes = mat.node_tree.nodes
            old = nodes.active
            target = nodes.new("ShaderNodeTexImage")
            target.image = image
            nodes.active = target
            previous.append((nodes, old, target))
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, margin=2)
        image.filepath_raw = str(destination)
        image.file_format = "PNG"
        image.save()
    finally:
        for nodes, old, target in previous:
            nodes.remove(target)
            nodes.active = old

def bind_transferred_pbr(skin, source_material, folder):
    """Keep the imported unsegmented glTF shader and replace only its three images."""
    import bpy

    material = source_material.copy()
    tree = material.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")

    def texture(socket):
        nodes = [link.from_node for link in socket.links]
        leaves = set()
        visited = set()
        while nodes:
            node = nodes.pop()
            if node in visited:
                continue
            visited.add(node)
            if node.type == "TEX_IMAGE":
                leaves.add(node)
            else:
                nodes.extend(link.from_node for i in node.inputs for link in i.links)
        if len(leaves) != 1:
            raise ValueError(f"Expected one source image feeding {socket.name}")
        return leaves.pop()

    bindings = {
        "DIFFUSE": (texture(shader.inputs["Base Color"]), "albedo"),
        "NORMAL": (texture(shader.inputs["Normal"]), "normal"),
        "ROUGHNESS": (texture(shader.inputs["Roughness"]), "metallic-roughness"),
    }
    if {node for node, _ in bindings.values()} != {n for n in tree.nodes if n.type == "TEX_IMAGE"}:
        raise ValueError("Source material has unsupported additional texture inputs")
    if shader.inputs["Metallic"].is_linked and texture(shader.inputs["Metallic"]) != bindings["ROUGHNESS"][0]:
        raise ValueError("Expected glTF packed metallic and roughness")
    result = {}
    for role, (node, name) in bindings.items():
        if node.inputs["Vector"].is_linked:
            raise ValueError("Transferred PBR requires the source primitive's default UV set")
        image = bpy.data.images.load(str(folder / (name + ".png")))
        image.colorspace_settings.name = node.image.colorspace_settings.name
        node.image = image
        image.pack()
        result[role] = image.name
    skin.data.materials[0] = material
    return result

def remove_authored_margins(skin):
    """Restore the transferred skin on polygons assigned workbench cosmetic margins."""
    for index in reversed(range(1, len(skin.data.materials))):
        slot = skin.data.materials[index]
        if slot and slot.name in {"Wet lower lid margin", "Upper lash root"}:
            for polygon in skin.data.polygons:
                if polygon.material_index == index:
                    polygon.material_index = 0
            skin.data.materials.pop(index=index)

def bind_optical_albedo(globe, image_path, center, radius):
    """Bind source-backed optical color in its measured aperture, retaining the existing unseen surface."""
    import bpy
    import numpy as np
    from .face_fit import points

    mesh = globe.data
    uv = mesh.uv_layers.new(name="Source optical coverage")
    xyz = points(globe)
    coords = (xyz[:, [0, 2]] - np.asarray(center)[[0, 2]]) / (2 * radius) + .5
    loops = coords[[l.vertex_index for l in mesh.loops]].astype("f4")
    for poly in mesh.polygons:
        if xyz[list(poly.vertices), 1].mean() >= center[1]:
            loops[poly.loop_start:poly.loop_start+poly.loop_total] = -1
    uv.uv.foreach_set("vector", loops.ravel())
    image = bpy.data.images.load(str(image_path))
    image.colorspace_settings.name = "sRGB"
    image.pack()
    for i, src in enumerate(list(mesh.materials)):
        mat = src.copy()
        mesh.materials[i] = mat
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        bs = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
        color = bs.inputs["Base Color"]
        prior = color.links[0].from_socket if color.is_linked else None
        mix = nodes.new("ShaderNodeMixRGB")
        mix.inputs[1].default_value = color.default_value
        if prior is not None:
            links.new(prior, mix.inputs[1])
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.extension = "CLIP"
        coords_node = nodes.new("ShaderNodeUVMap")
        coords_node.uv_map = uv.name
        links.new(coords_node.outputs["UV"], tex.inputs["Vector"])
        links.new(tex.outputs["Alpha"], mix.inputs[0])
        links.new(tex.outputs["Color"], mix.inputs[2])
        links.new(mix.outputs[0], color)
