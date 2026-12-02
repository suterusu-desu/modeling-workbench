# SPDX-License-Identifier: MIT
"""Install an editable, energy-preserving wet-clump reflection on existing Blender Curves.

All normals and tangents are measured in each scalp object's local space. Optical
coverage lives on the existing control points. No procedural image or geometry is created.
"""

import numpy as np
from workbench.strand_blender_nodes import attribute

TOGGLE = "Wet lock reflection"
NAMES = {
    "weight": "wet_lock_weight",
    "normal": "wet_lock_normal",
    "tangent": "wet_lock_tangent",
}


def install(
    objects,
    source,
    coordinates,
    *,
    index_of_refraction=1.333,
    roughness=0.18,
    anisotropy=0.62,
):

    if not objects:
        raise ValueError("Expected at least one native scalp Curves layer")
    original = next(iter(objects.values())).data.materials[0]
    if not (
        1.0 <= index_of_refraction <= 3.0
        and 0 <= roughness <= 1
        and 0 <= anisotropy <= 1
    ):
        raise ValueError("Invalid dielectric lobe settings")
    for key, ob in objects.items():
        geom = ob.data
        if geom.materials[0] != original:
            raise ValueError(
                "All linked layers must share the original scalp master material"
            )
        arr = coordinates[key]
        verify = np.empty(arr.size, "f4")
        geom.position_data.foreach_get("vector", verify)
        if not np.array_equal(verify, arr.ravel()):
            raise ValueError(
                "Native geometry does not match the supplied measured control"
            )
        if any(attr in geom.attributes for attr in NAMES.values()):
            raise ValueError("Wet-lock attributes already exist on this layer")
        if key + "_rows" in source:
            rows = np.asarray(source[key + "_rows"])
            if (
                rows.ndim != 1
                or not np.issubdtype(rows.dtype, np.integer)
                or len(np.unique(rows)) != len(rows)
                or np.any(rows < 0)
                or np.any(rows >= len(arr))
            ):
                raise ValueError("Packet rows must index unique physical strands")
            for name in NAMES:
                v = np.asarray(source[key + "_" + name])
                shape = (len(rows), arr.shape[1]) + (() if name == "weight" else (3,))
                if v.shape != shape or not np.isfinite(v).all():
                    raise ValueError("Invalid strand-point field: " + name)
                if name == "weight" and (np.any(v < 0) or np.any(v > 1)):
                    raise ValueError("Wet optical weight must be in the unit interval")
    shared = original.copy()
    shared.name = original.name + " • wet lock reflection"
    counts = {}
    for key, ob in objects.items():
        geom = ob.data
        arr = coordinates[key]
        geom.materials[0] = shared
        if key + "_rows" not in source:
            continue
        rows = source[key + "_rows"]
        dims = arr.shape[:2]
        for name, attr in NAMES.items():
            vector = name != "weight"
            value = source[key + "_" + name]
            res = np.zeros((*dims, 3) if vector else dims, "f4")
            res[rows] = value
            attribute(geom, attr, "POINT", "FLOAT_VECTOR" if vector else "FLOAT", res)
            read = np.empty(res.size, "f4")
            geom.attributes[attr].data.foreach_get(
                "vector" if vector else "value", read
            )
            if not np.array_equal(res.ravel(), read):
                raise ValueError("Open native Curves attribute readback differs")
        counts[key] = {
            "native_fibres": len(geom.curves),
            "native_points": len(geom.points),
            "affected_fibres": len(rows),
        }
    tree = shared.node_tree
    dst = next(
        n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output
    )
    base = dst.inputs["Surface"].links[0].from_socket

    def node(t, name, loc):
        n = tree.nodes.new(t)
        n.label = name
        n.name = name
        n.location = loc
        return n

    def field(name, output, loc):
        attr = node("ShaderNodeAttribute", NAMES[name], loc)
        attr.attribute_name = NAMES[name]
        attr.attribute_type = "GEOMETRY"
        return attr.outputs[output]

    def world(name, kind, yp):
        src = field(name, "Vector", (-760, yp))
        xf = node("ShaderNodeVectorTransform", name.title() + " to world", (-555, yp))
        xf.vector_type = kind
        xf.convert_from = "OBJECT"
        xf.convert_to = "WORLD"
        tree.links.new(src, xf.inputs["Vector"])
        unit = node("ShaderNodeVectorMath", name.title() + " unit vector", (-365, yp))
        unit.operation = "NORMALIZE"
        tree.links.new(xf.outputs["Vector"], unit.inputs[0])
        return unit.outputs["Vector"]

    n = world("normal", "NORMAL", -80)
    t = world("tangent", "VECTOR", -285)
    weight = field("weight", "Fac", (-550, 220))
    f = node("ShaderNodeFresnel", "Water Fresnel", (-120, 200))
    f.inputs["IOR"].default_value = index_of_refraction
    tree.links.new(n, f.inputs["Normal"])
    aw = node("ShaderNodeMath", "Wet contact × Fresnel", (75, 210))
    aw.operation = "MULTIPLY"
    tree.links.new(weight, aw.inputs[0])
    tree.links.new(f.outputs["Fac"], aw.inputs[1])
    toggle = node("ShaderNodeValue", TOGGLE, (65, 370))
    toggle.label = "Wet lock reflection  •  0 off / 1 on"
    toggle.outputs[0].default_value = 1.0
    mask = node("ShaderNodeMath", "Editable wet fraction", (277, 230))
    mask.operation = "MULTIPLY"
    mask.use_clamp = True
    tree.links.new(aw.outputs[0], mask.inputs[0])
    tree.links.new(toggle.outputs[0], mask.inputs[1])
    gl = node("ShaderNodeBsdfAnisotropic", "Wet bundle interface", (65, -80))
    gl.inputs["Color"].default_value = (1, 1, 1, 1)
    gl.inputs["Roughness"].default_value = roughness
    gl.inputs["Anisotropy"].default_value = anisotropy
    tree.links.new(n, gl.inputs["Normal"])
    tree.links.new(t, gl.inputs["Tangent"])
    mix = node("ShaderNodeMixShader", "Measured wet surface", (491, 105))
    tree.links.new(mask.outputs[0], mix.inputs[0])
    tree.links.new(base, mix.inputs[1])
    tree.links.new(gl.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs["Shader"], dst.inputs["Surface"])
    return shared, counts
