"""Oral PBR based on tooth-local height, sulcus shading and tongue papillae."""

import numpy as np


def bake(obj):
    from .face_native import material

    mesh = obj.data
    xyz = np.array([v.co[:] for v in mesh.vertices])
    # Find actual separate dental crowns, including disconnected incisors.
    parent = list(range(len(xyz)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for edge in mesh.edges:
        a, b = edge.vertices
        parent[root(a)] = root(b)
    labels = np.array([root(i) for i in range(len(xyz))])
    dental = np.unique(
        [v for p in mesh.polygons if p.material_index == 2 for v in p.vertices]
    )
    center_z = np.median(xyz[dental, 2])
    tooth_root = np.zeros(len(xyz))
    for lab in np.unique(labels[dental]):
        ids = dental[labels[dental] == lab]
        z = xyz[ids, 2]
        t = (z - z.min()) / max(np.ptp(z), 1e-8)
        tooth_root[ids] = t if z.mean() > center_z else 1 - t
    # Vertex colors are exported by glTF and retain their physical registration
    # on gums, crowns and the moving tongue even across the template's UV tiles.
    attrs = mesh.color_attributes.new(
        name="Oral pigmentation", type="FLOAT_COLOR", domain="CORNER"
    )
    norm = (xyz - xyz.min(0)) / np.maximum(np.ptp(xyz, axis=0), 1e-8)
    rng = np.random.default_rng(319)
    tone = np.zeros((len(mesh.loops), 4), dtype="f4")
    tone[:, 3] = 1
    papillae = rng.normal(0, 0.023, len(xyz))
    gums = material("Moist gingiva", (0.33, 0.073, 0.065), 0.22)
    mesh.materials.append(gums)
    # On ICT's continuous GumsTongue sheet, the gum around each tooth is
    # distinct from the mobile tongue dorsum. Grade pigment at the sulcus.
    from mathutils.kdtree import KDTree

    crowns = KDTree(len(dental))
    for v in dental:
        crowns.insert(xyz[v], int(v))
    crowns.balance()
    span = np.ptp(xyz[dental, 0])
    gum_share = np.clip(
        1 - np.asarray([crowns.find(v)[2] for v in xyz]) / (0.18 * span), 0, 1
    )
    for p in mesh.polygons:
        ids = np.array(p.vertices)
        x, y, z = norm[ids].T
        if p.material_index == 2:
            base = np.array([0.52, 0.48, 0.42])
            root_t = tooth_root[ids]
            rgb = base - root_t[:, None] * np.array([0.075, 0.095, 0.105])
            # The narrow lateral walls of each crown are sheltered by its neighbours.
            lateral = abs(np.array([mesh.vertices[i].normal.x for i in ids]))
            rgb *= (1 - 0.14 * lateral[:, None] ** 3) * (1 - 0.18 * y[:, None])
        elif p.material_index == 1:
            g = gum_share[ids, None]
            rgb = (1 - g) * np.array([0.36, 0.077, 0.095]) * (
                1 + papillae[ids, None]
            ) + g * np.array([0.30, 0.061, 0.059])
            if g.mean() > 0.45:
                p.material_index = 3
        else:
            rgb = np.array([0.071, 0.014, 0.018]) * (1 - 0.87 * y[:, None] ** 1.3)
        tone[np.array(p.loop_indices), :3] = rgb
    attrs.data.foreach_set("color", tone.ravel())
    for i, m in enumerate(mesh.materials):
        nt = m.node_tree
        bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        attr = nt.nodes.new("ShaderNodeVertexColor")
        attr.layer_name = attrs.name
        nt.links.new(attr.outputs["Color"], bs.inputs["Base Color"])
        bs.inputs["Roughness"].default_value = (0.34, 0.24, 0.18, 0.22)[i]
        bs.inputs["Subsurface Weight"].default_value = (0.035, 0.095, 0.045, 0.11)[i]
        bs.inputs["Subsurface Scale"].default_value = 0.00055
        bs.inputs["Coat Weight"].default_value = (0.18, 0.46, 0.35, 0.5)[i]
        bs.inputs["Coat Roughness"].default_value = 0.09
        if i == 1:
            noise = nt.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 155.0
            bump = nt.nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.21
            bump.inputs["Distance"].default_value = 0.00009
            nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bs.inputs["Normal"])
