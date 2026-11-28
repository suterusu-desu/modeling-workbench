"""Thin-cornea reflection over measured visible iris and sclera color."""


def thin_cornea(obj):
    for slot in obj.material_slots:
        mat = slot.material.copy()
        slot.material = mat
        tree = mat.node_tree
        bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
        output = next(
            n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output
        )
        fresnel = tree.nodes.new("ShaderNodeFresnel")
        fresnel.inputs["IOR"].default_value = bs.inputs["IOR"].default_value
        glossy = tree.nodes.new("ShaderNodeBsdfGlossy")
        glossy.inputs["Roughness"].default_value = bs.inputs["Roughness"].default_value
        transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
        mix = tree.nodes.new("ShaderNodeMixShader")
        tree.links.new(fresnel.outputs[0], mix.inputs[0])
        tree.links.new(transparent.outputs[0], mix.inputs[1])
        tree.links.new(glossy.outputs[0], mix.inputs[2])
        tree.links.new(mix.outputs[0], output.inputs["Surface"])
