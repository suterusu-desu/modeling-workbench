"""Isolate a visible material discontinuity under its existing camera and transform."""

from pathlib import Path


def render(scene, head, view_camera, box, destination):
    import bpy
    from ..hair_author.finalist_studio import camera

    camera(scene, view_camera)
    w, h = view_camera["size"]
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    scene.render.use_border = True
    scene.render.use_crop_to_border = True
    scene.render.border_min_x = box[0] / w
    scene.render.border_max_x = box[2] / w
    scene.render.border_min_y = 1 - box[3] / h
    scene.render.border_max_y = 1 - box[1] / h
    scene.cycles.samples = 16
    tree = head.data.materials[0].node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    output = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL").inputs[
        "Surface"
    ]
    emit = tree.nodes.new("ShaderNodeEmission")
    for label in (
        "Appearance",
        "Base Color",
        "Roughness",
        "Specular IOR Level",
        "Metallic",
        "Sheen Weight",
        "Normal",
    ):
        if label != "Appearance":
            socket = shader.inputs[label]
            if socket.links:
                tree.links.new(socket.links[0].from_socket, emit.inputs[0])
            else:
                for link in list(emit.inputs[0].links):
                    tree.links.remove(link)
                raw = socket.default_value
                emit.inputs[0].default_value = (
                    (raw, raw, raw, 1) if isinstance(raw, float) else raw
                )
            tree.links.new(emit.outputs[0], output)
        scene.render.filepath = str(dest / (label.replace(" ", "-") + ".png"))
        bpy.ops.render.render(write_still=True)
