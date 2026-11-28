"""Transfer the measured exposed ocular surface and its material response to the rigid eye."""

from pathlib import Path
import numpy as np


def chart(guide, curves, center, radius, size, out):
    from PIL import Image
    from .skin_transfer import (
        scanned_surface,
        cast,
        EmbreeScene,
        TriangleMesh,
        lookup,
        unit,
    )
    from .skin_gate import inside

    p, n, f, uv, images = scanned_surface(guide)
    scene = EmbreeScene()
    geometry = TriangleMesh(scene, p, f)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    u = (np.arange(size) + 0.5) / size
    x, z = np.meshgrid(
        center[0] + (u - 0.5) * 2 * radius, center[2] + (0.5 - u) * 2 * radius
    )
    up, lo = map(np.asarray, curves)
    pol = np.vstack((up, lo[-2:0:-1]))
    mask = inside(np.c_[x.ravel(), z.ravel()], pol)
    origins = np.c_[
        x.ravel()[mask],
        np.full(mask.sum(), p[:, 1].min() - np.ptp(p[:, 1])),
        z.ravel()[mask],
    ]
    hit, b, d = cast(scene, origins, np.broadcast_to([0, 1, 0], origins.shape))
    if (hit < 0).any():
        raise ValueError("Unobserved optical samples")
    idx = f[hit]
    tex = np.einsum("ij,ijk->ik", b, uv[idx])

    def save(label, values):
        rgba = np.zeros((size * size, 4), "u1")
        rgba[mask, :3] = np.rint(values).clip(0, 255)
        rgba[mask, 3] = 255
        Image.fromarray(rgba.reshape(size, size, 4)).save(out / (label + ".png"))

    save("color", lookup(images[0], tex))
    save("mr", lookup(images[2], tex))
    # Resolve the normal in the original UV's tangent frame before transfer.
    st = uv[idx]
    sp = p[idx]
    e, g = sp[:, 1] - sp[:, 0], sp[:, 2] - sp[:, 0]
    s, t = st[:, 1] - st[:, 0], st[:, 2] - st[:, 0]
    h = np.where(s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0] >= 0, 1.0, -1.0)[:, None]
    norm = unit(np.einsum("ij,ijk->ik", b, n[idx]))
    tan = unit((e * t[:, 1, None] - g * s[:, 1, None]) * h)
    tan = unit(tan - norm * (norm * tan).sum(1)[:, None])
    bit = unit(np.cross(norm, tan)) * (-h)
    detail = lookup(images[1], tex) / 127.5 - 1
    normal = unit(
        tan * detail[:, 0, None] + bit * detail[:, 1, None] + norm * detail[:, 2, None]
    )
    save("normal-object", (normal + 1) * 127.5)
    np.savez_compressed(
        out / "surface.npz",
        center=center,
        radius=radius,
        mask=mask.reshape(size, size),
        depth=(origins[:, 1] + d).astype("f4"),
        source_faces=np.unique(hit),
    )


def bind(obj, folder):
    """Apply full measured PBR on the observed anterior footprint and retain the unseen material."""
    import bpy
    from .face_fit import points

    folder = Path(folder)
    data = np.load(folder / "surface.npz")
    center, radius = data["center"], float(data["radius"])
    mesh = obj.data
    pts = points(obj)
    uv = mesh.uv_layers.new(name="Measured optical surface")
    coords = (pts[:, [0, 2]] - center[[0, 2]]) / (2 * radius) + 0.5
    loops = coords[[loop.vertex_index for loop in mesh.loops]].astype("f4")
    # Only forward-facing polygons may receive the measured optical surface.
    for face in mesh.polygons:
        if pts[list(face.vertices), 1].mean() >= center[1] or (
            obj.name.startswith("Cornea.") and face.normal.y >= 0
        ):
            loops[face.loop_start : face.loop_start + face.loop_total] = -1
    uv.uv.foreach_set("vector", loops.ravel())
    images = {}
    for role in ("color", "mr", "normal-object"):
        image = bpy.data.images.load(str(folder / (role + ".png")))
        image.colorspace_settings.name = "sRGB" if role == "color" else "Non-Color"
        image.pack()
        images[role] = image
    for slot in obj.material_slots:
        mat = slot.material.copy()
        slot.material = mat
        t = mat.node_tree
        out = next(
            n for n in t.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output
        )
        old = out.inputs["Surface"].links[0].from_socket
        coords = t.nodes.new("ShaderNodeUVMap")
        coords.uv_map = uv.name
        maps = {}
        for role, image in images.items():
            tex = t.nodes.new("ShaderNodeTexImage")
            tex.image = image
            tex.extension = "CLIP"
            t.links.new(coords.outputs["UV"], tex.inputs["Vector"])
            maps[role] = tex
        bs = t.nodes.new("ShaderNodeBsdfPrincipled")
        t.links.new(maps["color"].outputs["Color"], bs.inputs["Base Color"])
        channels = t.nodes.new("ShaderNodeSeparateColor")
        t.links.new(maps["mr"].outputs["Color"], channels.inputs[0])
        t.links.new(channels.outputs["Green"], bs.inputs["Roughness"])
        t.links.new(channels.outputs["Blue"], bs.inputs["Metallic"])
        normal = t.nodes.new("ShaderNodeNormalMap")
        normal.space = "OBJECT"
        t.links.new(maps["normal-object"].outputs["Color"], normal.inputs["Color"])
        t.links.new(normal.outputs[0], bs.inputs["Normal"])
        mix = t.nodes.new("ShaderNodeMixShader")
        t.links.new(maps["color"].outputs["Alpha"], mix.inputs[0])
        t.links.new(old, mix.inputs[1])
        t.links.new(bs.outputs[0], mix.inputs[2])
        t.links.new(mix.outputs[0], out.inputs["Surface"])


def clear_cornea(obj, *, ior=1.376, roughness=0.035, normal_image=None):
    """Keep source pigmentation on the globe and Fresnel reflection on its tear film."""
    import bpy

    material = bpy.data.materials.new(obj.name + " tear film")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    glossy = tree.nodes.new("ShaderNodeBsdfGlossy")
    glossy.inputs["Roughness"].default_value = roughness
    weight = tree.nodes.new("ShaderNodeFresnel")
    weight.inputs["IOR"].default_value = ior
    if normal_image is not None:
        image = bpy.data.images.load(str(normal_image), check_existing=True)
        image.colorspace_settings.name = "Non-Color"
        image.pack()
        coords = tree.nodes.new("ShaderNodeUVMap")
        coords.uv_map = "Measured optical surface"
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.extension = "CLIP"
        tex.image = image
        tree.links.new(coords.outputs[0], tex.inputs["Vector"])
        normal = tree.nodes.new("ShaderNodeNormalMap")
        normal.space = "OBJECT"
        tree.links.new(tex.outputs["Color"], normal.inputs["Color"])
        tree.links.new(tex.outputs["Alpha"], normal.inputs["Strength"])
        tree.links.new(normal.outputs[0], glossy.inputs["Normal"])
        tree.links.new(normal.outputs[0], weight.inputs["Normal"])
    # Apply the air/tear interface once. Exit faces on a closed optical shell
    # otherwise reflect the dark interior under total internal reflection.
    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    front = tree.nodes.new("ShaderNodeMath")
    front.operation = "SUBTRACT"
    front.inputs[0].default_value = 1
    tree.links.new(geometry.outputs["Backfacing"], front.inputs[1])
    reflection = tree.nodes.new("ShaderNodeMath")
    reflection.operation = "MULTIPLY"
    tree.links.new(front.outputs[0], reflection.inputs[0])
    tree.links.new(weight.outputs[0], reflection.inputs[1])
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(reflection.outputs[0], mix.inputs[0])
    tree.links.new(transparent.outputs[0], mix.inputs[1])
    tree.links.new(glossy.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    for slot in obj.material_slots:
        slot.material = material


def seat_anterior(scene_poses, reference, targets, *, local_clearance=False):
    """Realize an optical fit at rest and check exact native meshes against every supplied skin pose."""
    import bpy
    from mathutils.bvhtree import BVHTree
    from .reopen_poses import evaluated, pose

    def tree(co, tri):
        return BVHTree.FromPolygons(co.tolist(), tri.tolist(), all_triangles=True)

    targets = dict(targets)
    obstacles = []
    for state in scene_poses:
        pose(reference, state)
        obstacles.append(tree(*evaluated("Detailed ICT skin")))
    pose(reference, scene_poses[0])
    old = {}
    shifts = {}
    for name, goal in targets.items():
        obj = bpy.data.objects[name]
        world, _ = evaluated(name)
        blocks = obj.data.shape_keys.key_blocks if obj.data.shape_keys else []
        arrays = []
        for collection in [obj.data.vertices, *[key.data for key in blocks]]:
            co = np.empty(world.size, "f4")
            collection.foreach_get("co", co)
            arrays.append((collection, co.reshape(-1, 3)))
        if blocks:
            arrays[0] = (arrays[0][0], arrays[1][1].copy())
        old[name] = arrays
        shifts[name] = (goal - world) @ np.linalg.inv(
            np.array(obj.matrix_world)[:3, :3]
        ).T
    if local_clearance:
        from .layer_review import guarded_displacement, contact_pairs

        shells = []
        for state in scene_poses:
            pose(reference, state)
            shells.append(evaluated("Detailed ICT skin"))
        pose(reference, scene_poses[0])
        limits = {}
        for name in targets:
            world, tri = evaluated(name)
            old_pairs = contact_pairs(world, tri)
            fitted, limits[name] = guarded_displacement(
                world, targets[name], tri, obstacles=shells, inherited_pairs=old_pairs
            )
            limits[name]["inherited_optical_pairs"] = len(old_pairs)
            shifts[name] = (fitted - world) @ np.linalg.inv(
                np.array(bpy.data.objects[name].matrix_world)[:3, :3]
            ).T
            targets[name] = fitted

    def assign(scale):
        hits = {}
        for name, arrays in old.items():
            obj = bpy.data.objects[name]
            for collection, original in arrays:
                collection.foreach_set(
                    "co",
                    np.asarray(original + scale * shifts[name], dtype="f4").ravel(),
                )
            obj.data.update()
        bpy.context.view_layer.update()
        for name, goal in targets.items():
            actual, faces = evaluated(name)
            error = np.max(
                abs(
                    actual
                    - (
                        goal
                        - (1 - scale)
                        * shifts[name]
                        @ np.array(bpy.data.objects[name].matrix_world)[:3, :3].T
                    )
                )
            )
            if error > 1e-6:
                raise ValueError(
                    "Native optical geometry did not realize the requested fit"
                )
            optic = tree(actual, faces)
            hits[name] = [len(obstacle.overlap(optic)) for obstacle in obstacles]
        return hits

    history = []
    for scale in [1.0, 0.75, 0.5, 0.25, 0.125, 0.0]:
        hits = assign(scale)
        history.append(dict(scale=scale, contacts=hits))
        if not any(sum(row) for row in hits.values()):
            return dict(
                scale=scale,
                trials=history,
                local_limits=limits if local_clearance else {},
            )
    raise ValueError("Accepted optical baseline collides with the declared skin states")
def separate_wet_surface(globe, cornea):
    """Keep donor pigment on the intraocular tissue and the air/tear reflection on the cornea."""
    for slot in globe.material_slots:
        tree = slot.material.node_tree
        for shader in tree.nodes:
            if shader.type != "BSDF_PRINCIPLED":
                continue
            # An unsegmented donor's gloss and optical normals describe its wet outer surface.
            for name, value in [
                ("Metallic", 0.0),
                ("Roughness", 0.58),
                ("Specular IOR Level", 0.08),
            ]:
                socket = shader.inputs[name]
                for link in list(socket.links):
                    tree.links.remove(link)
                socket.default_value = value
            for link in list(shader.inputs["Normal"].links):
                tree.links.remove(link)
    clear_cornea(cornea, ior=1.376, roughness=0.035)
