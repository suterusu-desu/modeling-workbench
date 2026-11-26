"""World-space registration and topology operations. Imported only by Blender."""

import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def points(obj):
    xyz = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", xyz)
    matrix = np.asarray(obj.matrix_world)
    return xyz.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def skin_source(objects, options):
    if options.get("mesh"):
        obj = bpy.data.objects.get(options["mesh"])
        if obj not in objects:
            raise ValueError("Unknown facial source mesh")
        return obj

    def score(obj):
        name = obj.name.lower()
        slots = " ".join(s.name.lower() for s in obj.material_slots)
        if any(
            word in name for word in ("hair", "beard", "lash", "eye", "teeth", "cloth")
        ):
            return -1
        return (
            3 * ("head" in name or "face" in name)
            + 2 * ("skin" in slots)
            + ("body" in name),
            len(obj.data.vertices),
        )

    candidates = [o for o in objects if score(o) != -1]
    if not candidates:
        raise ValueError("No skin surface found; specify mesh in --fit")
    return max(candidates, key=score)


def prepare_parts(source, objects, options):
    """Retain identifiable garment/hair islands and retire the optics being replaced."""
    import re

    def tokens(name):
        split = re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower()
        return set(re.findall(r"[a-z]+", split))

    optics = {
        "eye",
        "eyes",
        "eyeball",
        "eyeballs",
        "sclera",
        "cornea",
        "iris",
        "pupil",
        "teeth",
        "tongue",
        "gums",
    }
    preserved = {
        "hair",
        "beard",
        "brow",
        "brows",
        "eyebrows",
        "poncho",
        "cloth",
        "shirt",
        "jacket",
        "collar",
    }
    replace_names = set(options.get("replace_objects", []))
    if replace_names - {obj.name for obj in objects if obj != source}:
        raise ValueError("Unknown replace_objects entry in facial fit")
    removed = []
    for obj in objects:
        words = tokens(obj.name)
        if obj != source and (
            obj.name in replace_names
            or words & optics
            and not words & {"mask", "patch", "visor", "glasses"}
        ):
            removed.append(obj.name)
            bpy.data.objects.remove(obj, do_unlink=True)
    materials = {slot.name: i for i, slot in enumerate(source.material_slots)}
    preserve_names = set(options.get("keep_materials", []))
    replace_materials = set(options.get("replace_materials", []))
    if (
        preserve_names | replace_materials
    ) - materials.keys() or preserve_names & replace_materials:
        raise ValueError("Unknown or conflicting material names in facial fit")
    masks = {
        i
        for name, i in materials.items()
        if (tokens(name) & preserved or name in preserve_names)
        and name not in replace_materials
    }
    retired = {
        i
        for name, i in materials.items()
        if (tokens(name) & optics or name in replace_materials) and i not in masks
    }
    if masks or retired:
        if not any(
            f.material_index not in masks | retired for f in source.data.polygons
        ):
            raise ValueError("No skin remains after source material selection")

        def keep_faces(mesh, allowed):
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                bmesh.ops.delete(
                    bm,
                    geom=[f for f in bm.faces if f.material_index not in allowed],
                    context="FACES",
                )
                bm.to_mesh(mesh)
            finally:
                bm.free()

        if masks:
            layer = source.copy()
            layer.data = source.data.copy()
            layer.name = source.name + " retained surfaces"
            bpy.context.collection.objects.link(layer)
            keep_faces(layer.data, masks)
        # Work on a private mesh when another imported node shares the original data.
        if source.data.users > 1:
            source.data = source.data.copy()
        keep_faces(source.data, set(materials.values()) - masks - retired)
    return {
        "retained_materials": [n for n, i in materials.items() if i in masks],
        "replaced_materials": [n for n, i in materials.items() if i in retired],
        "replaced_objects": removed,
    }


def fit(data, obj, objects, options):
    xyz = points(obj)
    scene = np.concatenate([points(o) for o in objects])
    height = np.ptp(scene[:, 2])
    if height < 1e-5:
        raise ValueError("Face fitting needs upright geometry in Blender axes")
    basis = data["basis"].astype(float)
    lm = data["landmarks"].astype(int)
    # Use skin crown, not hair height. Separate heads can include neck and shoulders.
    crown = xyz[:, 2].max()
    head_height = float(
        options.get(
            "head_height",
            height * 0.136
            if height > np.ptp(xyz[:, 2]) * 2
            or np.ptp(xyz[:, 2]) > height * 0.6
            and not ("head" in obj.name.lower() and len(objects) == 1)
            else np.ptp(xyz[:, 2]) * 0.70,
        )
    )
    if not math.isfinite(head_height) or head_height <= 0:
        raise ValueError("Invalid head height")
    scale = head_height / (basis[:11248, 2].max() - basis[lm[8], 2])
    band = xyz[xyz[:, 2] > crown - head_height]
    if len(band) < 30:
        raise ValueError("Too few head samples for registration")
    cx = (np.percentile(band[:, 0], 1) + np.percentile(band[:, 0], 99)) * 0.5
    near = band[np.abs(band[:, 0] - cx) < 0.20 * head_height]
    if not len(near):
        raise ValueError("No midline face samples")
    nose_y = near[:, 1].min()
    offset = np.array(
        [cx, nose_y - scale * basis[lm[30], 1], crown - scale * basis[:11248, 2].max()]
    )
    p = basis * scale + offset
    surface = BVHTree.FromPolygons(
        xyz.tolist(), [list(f.vertices) for f in obj.data.polygons]
    )
    # The Multi-PIE landmarks and two ear extrema initialize surface correspondence.
    # Optional measured world points override ambiguous landmarks on unusual scans.
    ears = [basis[:11248, 0].argmin(), basis[:11248, 0].argmax()]
    ids = list(lm) + ears
    # The 68 facial points leave the crown, forehead and sidewalls unconstrained.
    # Distribute extra shrinkwrap controls over exposed skin, away from lips and
    # eyelids, then carry the deformation through the internal anatomy with RBF.
    front = basis[:11248]
    candidates = np.flatnonzero(
        (front[:, 2] > basis[lm[8], 2])
        & ((front[:, 2] > basis[lm[19], 2] + 0.014) | (abs(front[:, 0]) > 0.047))
    )
    spacing = np.min(
        np.linalg.norm(front[candidates, None] - basis[ids], axis=2), axis=1
    )
    for _ in range(32):
        index = int(spacing.argmax())
        if spacing[index] < 0.015:
            break
        vertex = int(candidates[index])
        ids.append(vertex)
        spacing = np.minimum(
            spacing, np.linalg.norm(front[candidates] - front[vertex], axis=1)
        )
    anchors = p[ids]
    override = dict(options.get("landmarks", {}))
    for key, pixel in options.get("front_landmarks", {}).items():
        # Frontal orthographic calibration stores offsets as fractions of body height.
        x = (scene[:, 0].max() + scene[:, 0].min()) * 0.5 + pixel[0] * height
        z = scene[:, 2].min() + pixel[1] * height
        hit = surface.ray_cast(
            Vector((x, xyz[:, 1].min() - height, z)), Vector((0, 1, 0))
        )[0]
        if hit is None:
            raise ValueError("Frontal landmark does not hit the scan: " + key)
        override[key] = tuple(hit)
    if not isinstance(override, dict) or not set(override) <= {
        str(i) for i in range(70)
    }:
        raise ValueError("Expected landmark indices 0 through 69")
    goal = []
    for i, anchor in enumerate(anchors):
        nearest = surface.find_nearest(anchor)[0]
        measured = override.get(str(i))
        delta = np.asarray(measured if measured is not None else nearest) - anchor
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("Expected finite world-space landmark triples")
        if measured is None:
            delta *= min(1.0, head_height * 0.075 / max(1e-10, np.linalg.norm(delta)))
        goal.append(delta / scale)
    # 3D polyharmonic spline phi(r)=r with affine tail. Use normalized template metres.
    nodes = basis[ids]
    affine = np.column_stack((np.ones(len(ids)), nodes))
    k = np.linalg.norm(nodes[:, None] - nodes[None, :], axis=2)
    system = np.block(
        [[k - np.eye(len(k)) * 0.002, affine], [affine.T, np.zeros((4, 4))]]
    )
    coeff = np.linalg.lstsq(system, np.vstack((goal, np.zeros((4, 3)))), rcond=1e-10)[0]
    diff = basis[:, None] - nodes
    r = np.linalg.norm(diff, axis=2)
    correction = r @ coeff[:-4] + np.column_stack((np.ones(len(p)), basis)) @ coeff[-4:]
    jac = (
        np.eye(3)[None]
        + np.einsum("nki,kj->nji", diff / np.maximum(r[:, :, None], 1e-9), coeff[:-4])
        + coeff[-3:].T
    )
    return (
        p + correction * scale,
        jac * scale,
        scale,
        {
            "landmarks": (anchors + scale * np.array(goal))[:70].tolist(),
            "surface_controls": len(ids) - 70,
            "head_height": head_height,
            "source_mesh": obj.name,
            "landmark_override_count": len(override),
        },
    )


def fit_neck(source, fitted, basis, z, scale):
    """Taper the donor collar into the source cross-section over the lower neck."""
    xyz = points(source)
    edges = np.array([edge.vertices[:] for edge in source.data.edges])
    a, b = xyz[edges].transpose(1, 0, 2)
    cross = (a[:, 2] < z) != (b[:, 2] < z)
    if cross.sum() < 3:
        raise ValueError("No source neck cross-section; inspect neck_z")
    a, b = a[cross], b[cross]
    ring = a + (b - a) * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
    center = (ring[:, :2].max(0) + ring[:, :2].min(0)) * 0.5
    if np.ptp(ring[:, :2], axis=0).max() > 0.24 * scale:
        raise ValueError(
            "Neck plane crosses shoulders or accessories; inspect neck_z and mesh selection"
        )

    def polar(xy):
        vec = xy - center
        return np.arctan2(vec[:, 1], vec[:, 0]), np.linalg.norm(vec, axis=1)

    angle, radius = polar(ring[:, :2])
    phase, dist = polar(fitted[:, :2])
    goal = np.interp(phase, angle, radius, period=2 * math.pi)
    # Give bridge_loops a narrow, finite annulus. Preserve the authored chin.
    fade = np.clip(1 - np.abs(fitted[:, 2] - z) / (0.030 * scale), 0, 1)
    fade = fade**2 * (3 - 2 * fade)
    # Keep mouth, dentition and optics outside the collar adjustment.
    skin_corners = basis["corners"][: int(basis["sizes"][:11144].sum())]
    skin_mask = np.zeros(len(fade), dtype=bool)
    skin_mask[skin_corners] = True
    fade[~skin_mask] = 0
    gain = 1 + fade * (0.986 * goal / np.maximum(dist, 0.00001 * scale) - 1)
    fitted[:, :2] = center + (fitted[:, :2] - center) * gain[:, None]


def cut(obj, z, remove_above):
    """Cut in world Z, retaining shape-key layers, material/UV loops and deform weights."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        m = obj.matrix_world
        plane = m.inverted() @ Vector((0, 0, z))
        normal = m.to_3x3().transposed() @ Vector((0, 0, 1))
        bmesh.ops.bisect_plane(
            bm,
            geom=[*bm.verts, *bm.edges, *bm.faces],
            dist=1e-7,
            plane_co=plane,
            plane_no=normal.normalized(),
            clear_outer=remove_above,
            clear_inner=not remove_above,
        )
        bm.to_mesh(obj.data)
    finally:
        bm.free()


def activate(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def match_cut_rims(body, head, cut_z, scale):
    """Match the bisected collar itself, including the source rig's seam weights."""

    def boundary(obj):
        xyz = points(obj)
        return [(i, p) for i, p in enumerate(xyz) if abs(p[2] - cut_z) < scale * 2e-5]

    lower, upper = boundary(body), boundary(head)
    if len(lower) < 3 or len(upper) < 3:
        raise ValueError("Missing fitted neck rim")
    coords = np.array([p for _, p in lower])
    center = (coords[:, :2].min(0) + coords[:, :2].max(0)) * 0.5
    order = np.argsort(np.arctan2(coords[:, 1] - center[1], coords[:, 0] - center[0]))
    # Angular sorting leaves coincident UV seam endpoints adjacent.
    xy = coords[order, :2]
    ends = np.roll(xy, -1, axis=0)
    source_angles = np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0])
    inv = head.matrix_world.inverted().to_3x3()
    for index, p in upper:
        phase = math.atan2(p[1] - center[1], p[0] - center[0])
        edge = (np.searchsorted(source_angles, phase, side="right") - 1) % len(xy)
        a, b = xy[edge], ends[edge]
        direction = p[:2] - center
        # Intersect the radial line with the source rim segment in XY.
        cross = lambda v, w: v[0] * w[1] - v[1] * w[0]
        denom = cross(b - a, direction)
        t = (
            float(np.clip(cross(center - a, direction) / denom, 0, 1))
            if abs(denom) > 1e-12
            else 0.0
        )
        point = a + t * (b - a)
        offset = inv @ Vector((point[0] - p[0], point[1] - p[1], 0.00018 * scale))
        for key in head.data.shape_keys.key_blocks:
            key.data[index].co += offset
        head.data.vertices[index].co = head.data.shape_keys.key_blocks[0].data[index].co
        # Interpolate original body influences at the stitch to keep it closed in poses.
        weights = {}
        for row, w in ((edge, 1 - t), ((edge + 1) % len(xy), t)):
            source_index = lower[order[row]][0]
            for g in body.data.vertices[source_index].groups:
                name = body.vertex_groups[g.group].name
                weights[name] = weights.get(name, 0.0) + w * g.weight
        if weights:
            for group in head.vertex_groups:
                group.remove([index])
            for name, w in weights.items():
                group = head.vertex_groups.get(name) or head.vertex_groups.new(
                    name=name
                )
                group.add([index], w, "REPLACE")
    head.data.update()


def stitch(body, head, cut_z, scale):
    match_cut_rims(body, head, cut_z, scale)
    # Join with body active to preserve its armature, existing materials and transforms.
    activate(body)
    head.select_set(True)
    bpy.ops.object.join()
    bm = bmesh.new()
    try:
        bm.from_mesh(body.data)

        def at_cut(v):
            dz = (body.matrix_world @ v.co).z - cut_z
            return min(abs(dz), abs(dz - 0.00018 * scale)) < scale * 2e-5

        edges = [
            e for e in bm.edges if e.is_boundary and all(at_cut(v) for v in e.verts)
        ]
        if not edges:
            raise ValueError("No neck loops at the fitted cut plane")
        # Imported glTF splits vertices at UV seams; weld coincident cut ends only.
        bmesh.ops.remove_doubles(
            bm, verts=list({v for e in edges for v in e.verts}), dist=scale * 1e-6
        )
        edges = [
            e for e in bm.edges if e.is_boundary and all(at_cut(v) for v in e.verts)
        ]
        if edges:
            result = bmesh.ops.bridge_loops(bm, edges=edges)
            for face in result.get("faces", []):
                face.smooth = True
            if not result.get("faces") or any(
                e.is_valid and e.is_boundary for e in edges
            ):
                raise ValueError(
                    "Unclosed or ambiguous neck boundary; inspect source skin segmentation"
                )
        bm.to_mesh(body.data)
    finally:
        bm.free()
    # Imported glTF carries per-corner normals. Bisect/bridge can interpolate them
    # inconsistently across the two tessellations. Average the actual adjacent
    # surface normals by angle only at the new seam, preserving shading elsewhere.
    mesh = body.data
    xyz = points(body)
    seam = np.abs(xyz[:, 2] - cut_z) < 0.00022 * scale
    center = (xyz[seam, :2].min(0) + xyz[seam, :2].max(0)) * 0.5
    angles = np.arctan2(xyz[:, 1] - center[1], xyz[:, 0] - center[0])
    samples = []
    for poly in mesh.polygons:
        indices = list(poly.vertices)
        on = seam[indices]
        if np.any(on) and not np.all(on) and poly.area > 1e-12:
            normal = np.asarray(poly.normal)
            for i in np.asarray(indices)[on]:
                samples.append((angles[i], normal))
    if not samples:
        raise ValueError("No adjacent neck surfaces")
    directions = np.array([n for _, n in samples])
    phase = np.array([a for a, _ in samples])
    normals = np.array([n.vector[:] for n in mesh.corner_normals])
    for loop in mesh.loops:
        i = loop.vertex_index
        if seam[i]:
            weight = np.exp((np.cos(angles[i] - phase) - 1) / 0.02)
            n = weight @ directions
            normals[loop.index] = n / max(np.linalg.norm(n), 1e-12)
    mesh.normals_split_custom_set(normals.tolist())
    return body
