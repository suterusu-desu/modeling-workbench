"""Translate the installed Epic wrinkle-mask connections to Blender material nodes."""

import json
import re
from pathlib import Path


def channels(folder):
    folder = Path(folder)
    layers = json.loads((folder / "mask-array.json").read_text())
    result = []
    for group in (1, 2, 3):
        text = (folder / f"MF_HeadMask_0{group}A.t3d").read_text()
        nodes = dict(
            re.findall(
                r'Begin Object Name="([^"]+)"[^\n]*\n(.*?)End Object', text, re.S
            )
        )

        def inputs(node):
            return {
                name: expression
                for expression, name in re.findall(
                    r'FunctionInputs[^\n]*?Expression="[^"\n]+:([A-Za-z_0-9]+)\'"[^\n]*?InputName="(\w+)"',
                    node,
                )
            }

        for node in nodes.values():
            pins = inputs(node)
            if "Weights" not in pins:
                continue
            index = re.search(r"\bR=(\d+)", nodes[pins["Index"]])
            texture = layers[int(index[1]) if index else 0].removeprefix("T_")
            for channel, scalar in inputs(nodes[pins["Weights"]]).items():
                param = re.search(r'ParameterName="([^"]+)"', nodes[scalar])
                if param:
                    result.append((group, texture, "XYZA".index(channel), param[1]))
    return result


def skin_graph(
    mat,
    graph_dir,
    texture,
    names,
    *,
    reprojected=None,
    fallback_gain=None,
    gain_attribute=None,
    concept_albedo=None,
    use_hair_mask=True,
    physical_detail=None,
):
    """Use native region weights and wrinkle-minus-neutral deltas on either skin base."""
    import bpy

    tree = mat.node_tree
    links = tree.links
    shader = tree.nodes.get("Principled BSDF")
    if physical_detail is None:
        shader.inputs["Roughness"].default_value = 0.48
    weights = {}
    cached = {}

    def image(path, data=False):
        path = Path(path)
        if (path, data) not in cached:
            node = tree.nodes.new("ShaderNodeTexImage")
            node.image = bpy.data.images.load(str(path), check_existing=True)
            if data:
                node.image.colorspace_settings.name = "Non-Color"
                node.image.alpha_mode = "CHANNEL_PACKED"
            cached[path, data] = node
        return cached[path, data]

    def vector(op, a, b):
        n = tree.nodes.new("ShaderNodeVectorMath")
        n.operation = op
        links.new(a, n.inputs[0])
        links.new(b, n.inputs["Scale"] if op == "SCALE" else n.inputs[1])
        return n.outputs[0]

    def scalar(op, a, b):
        n = tree.nodes.new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = op == "ADD"
        links.new(a, n.inputs[0])
        links.new(b, n.inputs[1])
        return n.outputs[0]

    mapping = channels(graph_dir)
    if physical_detail is not None:
        shader.subsurface_method = "RANDOM_WALK_SKIN"
        for name, value in {
            "Subsurface Weight": 0.29, "Subsurface Scale": 0.0015,
            "Subsurface Radius": (1.0, 0.35, 0.20), "Subsurface Anisotropy": 0.4,
            "Subsurface IOR": 1.40, "IOR": 1.40,
        }.items():
            shader.inputs[name].default_value = value
        packed = image(texture("head_srmf"), True)
        split = tree.nodes.new("ShaderNodeSeparateColor")
        links.new(packed.outputs["Color"], split.inputs[0])
        cavity = image(Path(physical_detail) / "pore-cavity.png", True).outputs[0]
        domain = tree.nodes.new("ShaderNodeAttribute")
        domain.attribute_name = "Native facial detail"
        coverage = domain.outputs["Fac"]
        for socket, donor, native in (
            ("Specular IOR Level", None, scalar("MULTIPLY", split.outputs["Red"], cavity)),
            ("Roughness", image(Path(physical_detail) / "roughness.png", True).outputs[0], split.outputs["Green"]),
        ):
            mix = tree.nodes.new("ShaderNodeMixRGB")
            links.new(coverage, mix.inputs[0])
            if donor is None:
                mix.inputs[1].default_value = (0.16, 0.16, 0.16, 1)
            else:
                # The scan's lower neck UV border returns zero roughness. Keep
                # the native facial micro-specular channel intact above the fade.
                neck_roughness = tree.nodes.new("ShaderNodeMath")
                neck_roughness.operation = "MAXIMUM"
                links.new(donor, neck_roughness.inputs[0])
                neck_roughness.inputs[1].default_value = 0.60
                links.new(neck_roughness.outputs[0], mix.inputs[1])
            photo_roughness = Path(physical_detail) / "photo-roughness.png"
            if socket == "Roughness" and photo_roughness.is_file():
                measured = tree.nodes.new("ShaderNodeMixRGB")
                measured.inputs[0].default_value = 0.32
                links.new(native, measured.inputs[1])
                links.new(image(photo_roughness, True).outputs[0], measured.inputs[2])
                native = measured.outputs[0]
            links.new(native, mix.inputs[2])
            links.new(mix.outputs[0], shader.inputs[socket])
        links.new(split.outputs["Blue"], shader.inputs["Metallic"])
        fuzz = tree.nodes.new("ShaderNodeMath")
        fuzz.operation = "MULTIPLY"
        links.new(packed.outputs["Alpha"], fuzz.inputs[0])
        fuzz.inputs[1].default_value = 0.08
        links.new(fuzz.outputs[0], shader.inputs["Sheen Weight"])
    for family, kind in (("color", "cm"), ("normal", "wm")):
        is_normal = family == "normal"
        neutral = image(texture("head_" + family), is_normal).outputs[0]
        transferred = None
        if reprojected:
            transferred = reprojected / ("normal.png" if is_normal else "albedo.png")
            if physical_detail and is_normal:
                registered = Path(physical_detail) / "normal-registered.png"
                if registered.is_file():
                    transferred = registered
        base = (
            image(
                (
                    concept_albedo
                    if concept_albedo and not is_normal
                    else transferred
                ),
                is_normal,
            ).outputs[0]
            if reprojected
            else neutral
        )
        if reprojected:
            # Cycles leaves a transparent hole when the open scan cannot supply skin.
            # Fill these occluded UV islands with the matching native DCC channel.
            blend = tree.nodes.new("ShaderNodeMixRGB")
            coverage = image(
                (
                    concept_albedo
                    if not is_normal and concept_albedo
                    else reprojected / "albedo.png"
                )
            ).outputs["Alpha"]
            safe = tree.nodes.new("ShaderNodeAttribute")
            safe.attribute_name = (
                "Donor normal coverage" if is_normal else "Donor skin coverage"
            )
            visible = scalar("MULTIPLY", coverage, safe.outputs["Fac"])
            if is_normal and physical_detail:
                visible = scalar("MULTIPLY", visible, image(transferred, True).outputs["Alpha"])
            if use_hair_mask and (is_normal or not concept_albedo) and (
                reprojected / "skin-hair-mask.png"
            ).is_file():
                # Native pore grain replaces the fused fiber bumps underneath bound hairs.
                # Preserve part of the scanned follicle pigment in the diffuse base.
                keep = tree.nodes.new("ShaderNodeMath")
                keep.operation = "MULTIPLY_ADD"
                links.new(
                    image(reprojected / "skin-hair-mask.png", True).outputs[0],
                    keep.inputs[0],
                )
                keep.inputs[1].default_value = -1.0 if is_normal else -0.91
                keep.inputs[2].default_value = 1.0
                visible = scalar("MULTIPLY", visible, keep.outputs[0])
            links.new(visible, blend.inputs[0])
            fallback = neutral
            if not is_normal and physical_detail:
                fallback = image(Path(physical_detail) / "fallback-albedo.png").outputs[0]
                observed = Path(physical_detail) / "observed-skin-fill.png"
                if observed.is_file():
                    lining = tree.nodes.new("ShaderNodeMixRGB")
                    links.new(safe.outputs["Fac"], lining.inputs[0])
                    links.new(fallback, lining.inputs[1])
                    links.new(image(observed).outputs[0], lining.inputs[2])
                    fallback = lining.outputs[0]
            if not is_normal and fallback_gain is not None:
                tint = tree.nodes.new("ShaderNodeVectorMath")
                tint.operation = "MULTIPLY"
                links.new(neutral, tint.inputs[0])
                tint.inputs[1].default_value = fallback_gain
                if gain_attribute:
                    gain = tree.nodes.new("ShaderNodeVertexColor")
                    gain.layer_name = gain_attribute
                    links.new(gain.outputs["Color"], tint.inputs[1])
                fallback = tint.outputs[0]
            links.new(fallback, blend.inputs[1])
            links.new(base, blend.inputs[2])
            base = blend.outputs[0]
        for group in (1, 2, 3):
            strength = None
            for number, mask, component, param in mapping:
                if group != number:
                    continue
                suffix = param.split("_normal_", 1)[-1]
                name = f"head_{kind}{group}_{family}." + suffix
                if name not in names:
                    continue
                mask_tex = image(texture(mask), True)
                if component == 3:
                    band = mask_tex.outputs["Alpha"]
                else:
                    separate = tree.nodes.new("ShaderNodeSeparateColor")
                    links.new(mask_tex.outputs[0], separate.inputs[0])
                    band = separate.outputs[component]
                w = tree.nodes.new("ShaderNodeValue")
                w.label = name
                weights[name] = w.outputs[0]
                weighted = scalar("MULTIPLY", w.outputs[0], band)
                strength = (
                    weighted if strength is None else scalar("ADD", strength, weighted)
                )
            if strength is not None:
                animated = image(
                    texture(f"head_{kind}{group}_{family}"), is_normal
                ).outputs[0]
                delta = vector("SUBTRACT", animated, neutral)
                base = vector("ADD", base, vector("SCALE", delta, strength))
        if is_normal:
            if physical_detail is not None and reprojected:
                # Add slopes in the shared tangent frame. The Normal Map node
                # normalizes its decoded vector, including the native WM deltas.
                detail = image(Path(physical_detail) / "native-pores.png", True)
                separate = tree.nodes.new("ShaderNodeSeparateXYZ")
                links.new(detail.outputs[0], separate.inputs[0])
                slope = tree.nodes.new("ShaderNodeCombineXYZ")
                nz = tree.nodes.new("ShaderNodeMath")
                nz.operation = "MULTIPLY_ADD"
                links.new(separate.outputs[2], nz.inputs[0])
                nz.inputs[1].default_value = 2
                nz.inputs[2].default_value = -1
                for axis in range(2):
                    diff = tree.nodes.new("ShaderNodeMath")
                    diff.operation = "SUBTRACT"
                    links.new(separate.outputs[axis], diff.inputs[0])
                    diff.inputs[1].default_value = 0.5
                    links.new(scalar("DIVIDE", diff.outputs[0], nz.outputs[0]), slope.inputs[axis])
                base_z = tree.nodes.new("ShaderNodeSeparateXYZ")
                links.new(base, base_z.inputs[0])
                scale = tree.nodes.new("ShaderNodeMath")
                scale.operation = "MULTIPLY_ADD"
                links.new(base_z.outputs[2], scale.inputs[0])
                scale.inputs[1].default_value = 2
                scale.inputs[2].default_value = -1
                base = vector("ADD", base, vector("SCALE", slope.outputs[0],
                              scalar("MULTIPLY", scale.outputs[0], domain.outputs["Fac"])))
            normal = tree.nodes.new("ShaderNodeNormalMap")
            links.new(base, normal.inputs["Color"])
            links.new(normal.outputs[0], shader.inputs["Normal"])
        else:
            links.new(base, shader.inputs["Base Color"])
    missing = set(names) - weights.keys()
    if missing:
        raise ValueError(f"Unmapped animated outputs: {sorted(missing)}")
    return weights
