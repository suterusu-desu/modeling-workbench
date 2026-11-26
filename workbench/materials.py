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
