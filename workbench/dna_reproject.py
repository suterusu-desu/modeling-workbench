"""Bake a registered donor head onto an exported DNA skin mesh's native UV layout."""

from pathlib import Path


def bake_skin(source, target, output, *, reach_m, size=4096):
    """Run on disposable, co-registered static meshes in meter world space.

    The caller supplies the measured projection reach. Occluded anatomy needs
    inspection against the donor after baking and before replacing the DCC maps.
    """
    import bpy

    from .face_fit import activate

    if source == target or not 0 < reach_m or not target.data.uv_layers.active:
        raise ValueError(
            "Specify separate registered meshes, a UV map and positive projection reach"
        )
    if not source.data.materials or size <= 0:
        raise ValueError("A textured donor and positive image size are required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    temporary = bpy.data.materials.new("DNA projection target")
    temporary.use_nodes = True
    # The caller retains its material assignments and any previously exported images.
    receiver = target.copy()
    receiver.data = target.data.copy()
    scene.collection.objects.link(receiver)
    receiver.data.materials.clear()
    receiver.data.materials.append(temporary)
    tree = temporary.node_tree
    destination = tree.nodes.new("ShaderNodeTexImage")
    tree.nodes.active = destination
    paths = {}
    try:
        activate(receiver)
        source.select_set(True)
        for key, args in (
            ("albedo", {"type": "DIFFUSE", "pass_filter": {"COLOR"}}),
            ("normal", {"type": "NORMAL", "normal_space": "TANGENT"}),
        ):
            img = bpy.data.images.new("DNA " + key, size, size, alpha=True)
            try:
                img.colorspace_settings.name = (
                    "Non-Color" if key == "normal" else "sRGB"
                )
                destination.image = img
                bpy.ops.object.bake(
                    **args,
                    use_selected_to_active=True,
                    cage_extrusion=reach_m,
                    max_ray_distance=2 * reach_m,
                    uv_layer=receiver.data.uv_layers.active.name,
                    use_clear=True,
                    margin=max(2, size // 256),
                )
                path = output / (key + ".png")
                img.file_format = "PNG"
                img.filepath_raw = str(path)
                img.save()
                paths[key] = str(path)
            finally:
                bpy.data.images.remove(img)
    finally:
        mesh = receiver.data
        bpy.data.objects.remove(receiver, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        bpy.data.materials.remove(temporary)
    return paths
