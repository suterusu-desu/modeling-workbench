"""Separate measured facial hair from a fused, textured scan and bind it to ICT triangles."""

import numpy as np


from .skin_gate import inside


def boundary_coverage(points, faces, eligible, width):
    """Feather exposed cut edges of the donor sheet in physical surface units."""
    from scipy.spatial import cKDTree

    if width <= 0:
        raise ValueError("Expected a positive edge width")
    _, weld = np.unique(points, axis=0, return_inverse=True)
    tri = weld.ravel()[faces]
    edges = np.sort(np.concatenate((tri[:, :2], tri[:, 1:], tri[:, ::2])), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = np.isin(weld.ravel(), unique[counts == 1]) & eligible
    coverage = np.ones(len(points), dtype=np.float32)
    if boundary.any():
        distance = cKDTree(points[boundary]).query(points[eligible])[0]
        t = np.clip(distance / width, 0, 1)
        coverage[eligible] = t * t * (3 - 2 * t)
    return coverage


def bind_coverage(obj, values):
    """Apply interpolated donor-edge coverage without changing shaft topology."""
    field = obj.data.attributes.new("Donor edge coverage", "FLOAT", "POINT")
    field.data.foreach_set("value", np.ascontiguousarray(values, "f4"))
    for slot in obj.material_slots:
        material = slot.material.copy()
        slot.material = material
        tree = material.node_tree
        out = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
        surface = out.inputs["Surface"].links[0].from_socket
        mask = tree.nodes.new("ShaderNodeAttribute")
        mask.attribute_name = field.name
        mix = tree.nodes.new("ShaderNodeMixShader")
        transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
        tree.links.new(mask.outputs["Fac"], mix.inputs[0])
        tree.links.new(transparent.outputs[0], mix.inputs[1])
        tree.links.new(surface, mix.inputs[2])
        tree.links.new(mix.outputs[0], out.inputs["Surface"])


def split_luminance(values):
    """Otsu threshold on the two observed albedo populations in a hair-bearing region."""
    hist = np.bincount(np.rint(values).astype(int).clip(0, 255), minlength=256).astype(
        float
    )
    n = hist.cumsum()
    sums = (hist * np.arange(256)).cumsum()
    denom = n * (n[-1] - n)
    score = np.divide(
        (n * sums[-1] - n[-1] * sums) ** 2, denom, out=np.zeros(256), where=denom > 0
    )
    if not score.max():
        raise ValueError("No separable albedo populations")
    return float(np.flatnonzero(score == score.max()).mean())


def partition(
    points, faces, uv, albedo, envelope, landmarks, collar, *, apertures=None
):
    """Select original donor triangles by anatomical support, albedo and source-only relief."""
    from .skin_transfer import lookup

    lm = landmarks
    p = points[faces].mean(1)
    x, y, z = p.T
    mouth_width = np.linalg.norm(lm[54] - lm[48])
    # Exclude the actual lip polygon, and keep the lateral beard up to the measured mandible.
    lip = inside(p[:, [0, 2]], lm[48:60][:, [0, 2]])
    beard = (
        (z < lm[33, 2]) & (z > lm[8, 2] - mouth_width) & (y < np.max(lm[:17, 1])) & ~lip
    )
    brow = np.zeros(len(faces), bool)
    brow_width = np.mean(
        [np.linalg.norm(lm[i] - lm[i + 1]) for i in (17, 18, 19, 20, 22, 23, 24, 25)]
    )
    for chain in (lm[17:22], lm[22:27]):
        for a, b in zip(chain, chain[1:]):
            segment = b - a
            t = np.clip((p - a) @ segment / (segment @ segment), 0, 1)
            brow |= np.linalg.norm(p - (a + t[:, None] * segment), axis=1) < brow_width
    relief = np.linalg.norm(points - envelope, axis=1)[faces].mean(1)
    color = lookup(albedo, uv[faces].mean(1)) @ [0.2126, 0.7152, 0.0722]
    # Registration UV seams duplicate vertex indices. Trace across identical source positions.
    _, weld = np.unique(points, axis=0, return_inverse=True)
    welded = weld.ravel()[faces]
    longest = np.maximum.reduce(
        [
            np.linalg.norm(points[faces[:, k]] - points[faces[:, (k + 1) % 3]], axis=1)
            for k in range(3)
        ]
    )
    selected = np.zeros(len(faces), bool)
    report = {}
    for name, mask in [("beard", beard), ("brows", brow)]:
        mask &= ~collar[faces].any(1)
        threshold = split_luminance(color[mask])
        # Color separates roots even when fused flush with the tissue. Include
        # brighter hair facets contiguous with the dark root at positive relief.
        dark = mask & (color <= threshold)
        root = np.zeros(welded.max() + 1, bool)
        root[welded[dark]] = True
        keep = dark | (mask & root[welded].any(1) & (relief > np.finfo("f4").eps))
        # Follow the connected protrusion around bright sides and along its tip.
        # A displacement larger than the local sampling edge resolves the protrusion
        # in geometry independently of the texture or of any receiver fit error.
        resolved = mask & (relief > longest)
        while True:
            root[welded[keep]] = True
            more = resolved & ~keep & root[welded].any(1)
            if not more.any():
                break
            keep |= more
        if name == "brows" and apertures is not None:
            keep &= brow_ownership(p, lm, apertures)
        selected |= keep
        report[name] = dict(triangles=int(keep.sum()), luminance_threshold=threshold)
    return selected, report


def bind_points(points, skin, triangles):
    """Store the full affine tangent and signed unit-normal offset on the nearest skin face."""
    from scipy.spatial import cKDTree
    from .skin_transfer import nearest_triangle, unit

    domain = cKDTree(skin[triangles].mean(1))
    parents, bary = nearest_triangle(points, skin, triangles, domain)
    hosts = triangles[parents]
    a, b, c = skin[hosts].transpose(1, 0, 2)
    e, f = b - a, c - a
    n = unit(np.cross(e, f))
    basis = np.stack((e, f, n), axis=2)
    if np.any(abs(np.linalg.det(basis)) < np.finfo(float).eps):
        raise ValueError("Degenerate carrier triangle")
    coefficients = np.linalg.solve(basis, (points - a)[..., None])[..., 0]
    return hosts, coefficients


def attach_native(archive, guide, skin):
    """Sample the evaluated deforming carrier in Geometry Nodes, including shape keys and rig."""
    import bpy
    from .seamless_head import registered_scan

    data = np.load(archive)
    donor = registered_scan(guide)
    mesh = bpy.data.meshes.new("Facial hair")
    mesh.from_pydata(data["points"].tolist(), [], data["faces"].tolist())
    mesh.update()
    obj = bpy.data.objects.new("Facial hair", mesh)
    bpy.context.collection.objects.link(obj)
    obj["workbench_role"] = "facial_hair"
    mesh.materials.append(donor.data.materials[0])
    bpy.data.objects.remove(donor, do_unlink=True)
    uv = mesh.uv_layers.new(name="Source UV")
    loops = np.array([l.vertex_index for l in mesh.loops])
    coords = data["uv"].copy()
    coords[:, 1] = 1 - coords[:, 1]
    uv.uv.foreach_set("vector", coords[loops].astype("f4").ravel())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mesh.normals_split_custom_set_from_vertices(data["normals"].tolist())
    follow(obj, skin, data["skin"], data["hosts"], data["coefficients"])
    return obj


def follow(obj, skin, reference, bindings, coefficients):
    import bpy
    from .face_fit import points

    mesh = obj.data
    # Resolve the welded template index to Blender's native vertex order once.
    coords = points(skin)
    distance, native = cKDTree_native(reference, coords)
    if distance > 1e-6 or len(np.unique(native)) != len(coords):
        raise ValueError("Carrier position or topology differs from its fit")
    hosts = native[bindings]
    for k in range(3):
        attr = mesh.attributes.new(f"host{k}", "INT", "POINT")
        attr.data.foreach_set("value", np.ascontiguousarray(hosts[:, k], dtype="i4"))
        attr = mesh.attributes.new(f"component{k}", "FLOAT", "POINT")
        attr.data.foreach_set(
            "value", np.ascontiguousarray(coefficients[:, k], dtype="f4")
        )
    group = bpy.data.node_groups.new("Follow ICT surface", "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )
    nodes, links = group.nodes, group.links

    def node(t):
        return nodes.new(t)

    def link(out, inp):
        links.new(out, inp)

    source = node("GeometryNodeObjectInfo")
    source.transform_space = "RELATIVE"
    source.inputs["Object"].default_value = skin
    pos = node("GeometryNodeInputPosition")

    def attr(name, kind):
        a = node("GeometryNodeInputNamedAttribute")
        a.data_type = kind
        a.inputs["Name"].default_value = name
        return a.outputs["Attribute"]

    def at(k):
        sample = node("GeometryNodeSampleIndex")
        sample.data_type = "FLOAT_VECTOR"
        sample.domain = "POINT"
        link(source.outputs["Geometry"], sample.inputs["Geometry"])
        link(pos.outputs["Position"], sample.inputs["Value"])
        link(attr(f"host{k}", "INT"), sample.inputs["Index"])
        return sample.outputs["Value"]

    def op(kind, a, b=None):
        n = node("ShaderNodeVectorMath")
        n.operation = kind
        link(a, n.inputs[0])
        if b is not None:
            link(b, n.inputs["Scale"] if kind == "SCALE" else n.inputs[1])
        return n.outputs["Vector"]

    a, b, c = map(at, range(3))
    e = op("SUBTRACT", b, a)
    f = op("SUBTRACT", c, a)
    normal = op("NORMALIZE", op("CROSS_PRODUCT", e, f))
    result = a
    for k, axis in enumerate((e, f, normal)):
        result = op("ADD", result, op("SCALE", axis, attr(f"component{k}", "FLOAT")))
    setpos = node("GeometryNodeSetPosition")
    link(node("NodeGroupInput").outputs["Geometry"], setpos.inputs["Geometry"])
    link(result, setpos.inputs["Position"])
    link(setpos.outputs[0], node("NodeGroupOutput").inputs["Geometry"])
    mod = obj.modifiers.new("ICT surface attachment", "NODES")
    mod.node_group = group
    bpy.context.view_layer.update()
    return obj


def cKDTree_native(reference, native):
    from mathutils.kdtree import KDTree

    tree = KDTree(len(native))
    for i, p in enumerate(native):
        tree.insert(p, i)
    tree.balance()
    pairs = [tree.find(p) for p in reference]
    return max(hit[2] for hit in pairs), np.array([hit[1] for hit in pairs])


def brow_ownership(centers, landmarks, apertures):
    """Assign the brow side of the measured inter-feature boundary in the frontal chart."""
    centers = np.asarray(centers)
    owner = np.zeros(len(centers), bool)
    for side, arc in (("R", landmarks[17:22]), ("L", landmarks[22:27])):
        lid = np.asarray(apertures[side][0])
        x = centers[:, 0]
        brow_height = np.interp(x, arc[:, 0], arc[:, 2])
        lid_height = np.interp(x, lid[:, 0], lid[:, 1])
        on_side = np.sign(x) == np.sign(arc[:, 0].mean())
        owner |= on_side & (centers[:, 2] >= (brow_height + lid_height) / 2)
    return owner


def join_lateral_roots(
    scan, faces, normals, uv, selected, skin, skin_faces, landmarks, *, rings=2
):
    """Extend cut lateral beard roots across adjacent donor faces and seat the outer edge on the skin."""
    from .skin_transfer import nearest_triangle, unit
    from scipy.spatial import cKDTree

    if rings < 1:
        raise ValueError("At least one donor transition ring required")
    ctr = scan[faces].mean(1)
    front = ctr[:, 1] < np.max(landmarks[:17, 1])
    cheek = (ctr[:, 0] < landmarks[48, 0]) | (ctr[:, 0] > landmarks[54, 0])
    side = (
        cheek
        & front
        & (ctr[:, 2] < landmarks[33, 2])
        & (ctr[:, 2] > landmarks[8, 2] - np.linalg.norm(landmarks[54] - landmarks[48]))
    )
    _, inv = np.unique(scan, axis=0, return_inverse=True)
    welded = inv.ravel()[faces]
    count = int(welded.max()) + 1
    connected = np.zeros(count, bool)
    connected[welded[selected]] = True
    depth = np.full(count, rings + 1, int)
    depth[connected] = 0
    added = selected.copy()
    for step in range(1, rings + 1):
        new = side & ~added & connected[welded].any(1)
        ids = np.unique(welded[new])
        depth[ids] = np.minimum(depth[ids], step)
        connected[ids] = True
        added |= new
    ids, tri = np.unique(faces[added], return_inverse=True)
    tri = tri.reshape(-1, 3)
    position = scan[ids].astype(float)
    normal = normals[ids].astype(float).copy()
    w = depth[inv.ravel()[ids]] / rings
    edit = w > 0
    owners, bary = nearest_triangle(
        position[edit], skin, skin_faces, cKDTree(skin[skin_faces].mean(1))
    )
    verts = skin[skin_faces[owners]]
    target = np.einsum("ij,ijk->ik", bary, verts)
    n = unit(np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0]))
    distance = np.linalg.norm(np.roll(verts, 1, axis=1) - verts, axis=2).mean(1)
    target -= n * (distance * np.sqrt(np.finfo("f4").eps))[:, None]
    w = w[edit, None]
    position[edit] += w * (target - position[edit])
    normal[edit] = unit((1 - w) * normal[edit] + w * n)
    hosts, coeff = bind_points(position, skin, skin_faces)
    return dict(
        points=position,
        faces=tri,
        normals=normal,
        uv=uv[ids],
        hosts=hosts,
        coefficients=coeff,
        original_vertices=ids,
        original_faces=np.flatnonzero(added),
        transition=~selected[added],
    )
def translation_binding(points, skin, eligible, support, spacing):
    """Smooth the motion of a measured hair sheet over multiple dermal support samples."""
    from scipy.spatial import cKDTree

    ids = np.flatnonzero(support)
    if spacing <= 0 or len(ids) < 8:
        raise ValueError("Need at least eight local skin supports")
    _, first = np.unique(
        np.rint(skin[ids] / spacing).astype(int), axis=0, return_index=True
    )
    chosen = ids[first]
    if len(chosen) < 8:
        raise ValueError("Insufficient independent dermal samples")
    distance, index = cKDTree(skin[chosen]).query(points[eligible], k=8)
    weight = np.exp(-0.5 * (distance**2 - distance[:, :1] ** 2) / spacing**2)
    weight /= weight.sum(1, keepdims=True)
    hosts = np.zeros((len(points), 8), dtype="i4")
    hosts[eligible] = chosen[index]
    weights = np.zeros_like(hosts, dtype="f4")
    weights[eligible] = weight
    offsets = points - np.einsum("ij,ijk->ik", weights, skin[hosts])
    return dict(hosts=hosts, weights=weights, offsets=offsets, eligible=eligible)


def follow_translation(obj, carrier, binding):
    """Carry selected hairs by skin displacement while keeping their original measured relief."""
    import bpy

    mesh = obj.data
    mod = obj.modifiers.new("Smooth dermal translation", "NODES")
    group = bpy.data.node_groups.new(
        "Measured hair sheet translation", "GeometryNodeTree"
    )
    mod.node_group = group
    for direction in ("INPUT", "OUTPUT"):
        group.interface.new_socket(
            name="Geometry", in_out=direction, socket_type="NodeSocketGeometry"
        )
    nodes = group.nodes
    link = group.links.new

    def field(name, kind, values):
        a = mesh.attributes.new(name, kind, "POINT")
        key = "vector" if kind == "FLOAT_VECTOR" else "value"
        dtype = {"BOOLEAN": "bool", "INT": "i4"}.get(kind, "f4")
        a.data.foreach_set(key, np.ascontiguousarray(values, dtype=dtype).ravel())
        n = nodes.new("GeometryNodeInputNamedAttribute")
        n.data_type = kind
        n.inputs["Name"].default_value = a.name
        return n.outputs["Attribute"]

    source = nodes.new("GeometryNodeObjectInfo")
    source.transform_space = "RELATIVE"
    source.inputs["Object"].default_value = carrier
    position = nodes.new("GeometryNodeInputPosition").outputs[0]
    out = field("Rest hair offset", "FLOAT_VECTOR", binding["offsets"])
    for i in range(binding["hosts"].shape[1]):
        sample = nodes.new("GeometryNodeSampleIndex")
        sample.data_type = "FLOAT_VECTOR"
        sample.domain = "POINT"
        link(source.outputs["Geometry"], sample.inputs["Geometry"])
        link(position, sample.inputs["Value"])
        link(
            field(f"Dermal support {i}", "INT", binding["hosts"][:, i]),
            sample.inputs["Index"],
        )
        scale = nodes.new("ShaderNodeVectorMath")
        scale.operation = "SCALE"
        link(sample.outputs["Value"], scale.inputs[0])
        link(
            field(f"Dermal share {i}", "FLOAT", binding["weights"][:, i]),
            scale.inputs["Scale"],
        )
        add = nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        link(out, add.inputs[0])
        link(scale.outputs[0], add.inputs[1])
        out = add.outputs[0]
    setpos = nodes.new("GeometryNodeSetPosition")
    link(nodes.new("NodeGroupInput").outputs["Geometry"], setpos.inputs["Geometry"])
    link(
        field("Use dermal translation", "BOOLEAN", binding["eligible"]),
        setpos.inputs["Selection"],
    )
    link(out, setpos.inputs["Position"])
    link(setpos.outputs[0], nodes.new("NodeGroupOutput").inputs["Geometry"])


def signed_skin_depth(points, triangles, samples):
    """Find frontal skin depth at each hair point, preserving the sign of buried roots."""
    from .skin_transfer import EmbreeScene, TriangleMesh, cast

    scene = EmbreeScene()
    surface = TriangleMesh(
        scene, np.ascontiguousarray(points, "f4"), np.ascontiguousarray(triangles, "i4")
    )
    origins = np.asarray(samples, "f4").copy()
    origins[:, 1] = points[:, 1].min() - 0.01
    hit, _, depth = cast(scene, origins, np.broadcast_to([0, 1, 0], origins.shape))
    if (hit < 0).any():
        raise ValueError("Selected hair points leave the skin chart")
    return origins[:, 1] + depth


def conform_translation(points, poses, triangles, binding):
    """Retain each brow root's measured skin clearance on the animated dermal sheet."""
    ix = np.flatnonzero(binding["eligible"])
    hosts = binding["hosts"][ix]
    weights = binding["weights"][ix]
    neutral = signed_skin_depth(poses[0], triangles, points[ix])
    clear = points[ix, 1] - neutral
    rows = []
    for pose in poses:
        p = binding["offsets"][ix] + np.einsum("ij,ijk->ik", weights, pose[hosts])
        rows.append(signed_skin_depth(pose, triangles, p) + clear - p[:, 1])
    return ix, np.array(rows, dtype="f4")


def attach_depth_samples(obj, control, phases, ids, offsets):
    """Correct dermal depth after the interpolated sheet translation in Geometry Nodes."""
    data = obj.data
    group = obj.modifiers["Smooth dermal translation"].node_group
    setpos = next(n for n in group.nodes if n.type == "SET_POSITION")
    base = setpos.inputs["Position"].links[0].from_socket
    total = None
    for i, h in enumerate(phases):
        if np.max(abs(offsets[i])) < 1e-8:
            continue
        values = np.zeros(len(data.vertices), "f4")
        values[ids] = offsets[i]
        field = data.attributes.new(f"Hair depth {i}", "FLOAT", "POINT")
        field.data.foreach_set("value", values)
        attr = group.nodes.new("GeometryNodeInputNamedAttribute")
        attr.data_type = "FLOAT"
        attr.inputs["Name"].default_value = field.name
        val = group.nodes.new("ShaderNodeValue")
        drv = val.outputs[0].driver_add("default_value").driver
        var = drv.variables.new()
        var.name = "blink"
        var.type = "SINGLE_PROP"
        var.targets[0].id_type = "KEY"
        var.targets[0].id = control.id_data
        var.targets[0].data_path = control.path_from_id("value")
        drv.expression = f"max(0.,1.-abs(blink-{float(h):.12g})*{len(phases) - 1})"
        mul = group.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        group.links.new(val.outputs[0], mul.inputs[0])
        group.links.new(attr.outputs["Attribute"], mul.inputs[1])
        if total is None:
            total = mul.outputs[0]
        else:
            add = group.nodes.new("ShaderNodeMath")
            add.operation = "ADD"
            group.links.new(total, add.inputs[0])
            group.links.new(mul.outputs[0], add.inputs[1])
            total = add.outputs[0]
    if total is None:
        return
    vec = group.nodes.new("ShaderNodeCombineXYZ")
    group.links.new(total, vec.inputs["Y"])
    add = group.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    group.links.new(base, add.inputs[0])
    group.links.new(vec.outputs[0], add.inputs[1])
    group.links.new(add.outputs[0], setpos.inputs["Position"])
