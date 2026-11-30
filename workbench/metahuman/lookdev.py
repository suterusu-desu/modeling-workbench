"""Render both scan skin treatments with the exported MetaHuman facial motion."""

import json
from pathlib import Path

import numpy as np


def make_material(name):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    return mat, mat.node_tree.nodes.get("Principled BSDF")


def textures(dcc):
    lookup = {
        p.stem.lower(): p
        for p in dcc.rglob("*")
        if p.suffix.lower() in (".png", ".tga")
    }

    def resolve(name):
        key = {"head_color": "head_basecolor"}.get(name, name)
        for i in (1, 2, 3):
            key = key.replace(f"head_cm{i}_color", f"head_basecolor_animated_cm{i}")
            key = key.replace(f"head_wm{i}_normal", f"head_normal_animated_wm{i}")
        if key.endswith("a") and key[:-1] in lookup:
            key = key[:-1]
        return lookup[key]

    return resolve


def optics(role, texture, iris=None, *, physical=False):
    from .conform import material

    if role in ("eyeLeft", "eyeRight", "teeth", "eyelashes"):
        prefix = "eyes" if role.startswith("eye") and role != "eyelashes" else role
        mat = material(
            role,
            iris if iris is not None else texture(prefix + "_color"),
            texture(prefix + "_normal") if prefix != "eyelashes" else None,
        )
        tree = mat.node_tree
        shader = tree.nodes.get("Principled BSDF")
        tex = shader.inputs["Base Color"].links[0].from_node
        if prefix == "eyes":
            ao = tree.nodes.new("ShaderNodeAmbientOcclusion")
            ao.inputs["Distance"].default_value = 0.005 if physical else 0.003
            ao.samples = 8
            tree.links.new(tex.outputs[0], ao.inputs["Color"])
            occlusion = tree.nodes.new("ShaderNodeMixRGB")
            occlusion.inputs[0].default_value = 0.43 if physical else 0.24
            tree.links.new(tex.outputs[0], occlusion.inputs[1])
            tree.links.new(ao.outputs["Color"], occlusion.inputs[2])
            tree.links.new(occlusion.outputs[0], shader.inputs["Base Color"])
            shader.inputs["Roughness"].default_value = 0.17
            shader.inputs["Coat Weight"].default_value = 0.12 if physical else 0.5
            shader.inputs["Coat Roughness"].default_value = 0.035
        elif prefix == "eyelashes":
            tree.links.remove(shader.inputs["Base Color"].links[0])
            shader.inputs["Base Color"].default_value = (0.036, 0.019, 0.013, 1)
            tree.links.new(tex.outputs["Alpha"], shader.inputs["Alpha"])
        return mat
    mat, shader = make_material(role)
    if role == "cartilage" and physical:
        tree = mat.node_tree
        shader.inputs["Base Color"].default_value = (0.31, 0.091, 0.072, 1)
        shader.inputs["Roughness"].default_value = 0.27
        shader.inputs["Coat Weight"].default_value = 0.34
        shader.inputs["Coat Roughness"].default_value = 0.065
        shader.inputs["Subsurface Weight"].default_value = 0.26
        shader.inputs["Subsurface Scale"].default_value = 0.001
        coverage = tree.nodes.new("ShaderNodeAttribute")
        coverage.attribute_name = "Medial canthus"
        tree.links.new(coverage.outputs["Fac"], shader.inputs["Alpha"])
        return mat
    # Specular-only clear film over the authored shell and tearline geometry.
    tree = mat.node_tree
    glass = tree.nodes.new("ShaderNodeBsdfGlossy")
    glass.inputs["Roughness"].default_value = 0.035
    film = tree.nodes.new("ShaderNodeFresnel")
    film.inputs["IOR"].default_value = 1.336
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(film.outputs[0], mix.inputs[0])
    tree.links.new(
        tree.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1]
    )
    tree.links.new(glass.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes.get("Material Output").inputs[0])
    return mat


def restrict_hidden_fills(material, path):
    """Keep photographed exterior lid and lip texels on every material channel."""
    import bpy

    tree = material.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(path), check_existing=True)
    tex.image.colorspace_settings.name = "Non-Color"
    donor = tree.nodes.new("ShaderNodeTexImage")
    donor.image = bpy.data.images.load(
        str(path.with_name("lid-donor-coverage.png")), check_existing=True
    )
    donor.image.colorspace_settings.name = "Non-Color"
    inverse = tree.nodes.new("ShaderNodeMath")
    inverse.operation = "SUBTRACT"
    inverse.inputs[0].default_value = 1
    tree.links.new(tex.outputs[0], inverse.inputs[1])
    for node in list(tree.nodes):
        if node.type != "ATTRIBUTE" or node.attribute_name not in (
            "Wet lip interior",
            "Donor skin coverage",
            "Donor normal coverage",
        ):
            continue
        previous = [link.to_socket for link in node.outputs["Fac"].links]
        op = tree.nodes.new("ShaderNodeMath")
        wet = node.attribute_name == "Wet lip interior"
        op.operation = "MULTIPLY" if wet else "MAXIMUM"
        tree.links.new(node.outputs["Fac"], op.inputs[0])
        tree.links.new(inverse.outputs[0] if wet else donor.outputs[0], op.inputs[1])
        for socket in previous:
            tree.links.new(op.outputs[0], socket)


def seat_eye_film(shell, neutral, *, physical=False):
    """Feather extrapolated film outside the globe, using the unmodified rest meshes."""
    from mathutils.kdtree import KDTree

    globes = np.vstack([neutral["eyeLeft"], neutral["eyeRight"]])
    tree = KDTree(len(globes))
    for i, point in enumerate(globes):
        tree.insert(point, i)
    tree.balance()
    distance = np.array([tree.find(point)[2] for point in neutral["eyeshell"]])
    # Estimate the globe sampling interval using its actual topology in metres.
    neighbors = [tree.find_n(point, 2)[1][2] for point in globes]
    spacing = np.median(neighbors)
    if spacing <= 0:
        raise ValueError("Degenerate eye film reference")
    weight = np.clip((2.5 * spacing - distance) / spacing, 0, 1)
    # Only the anterior dome is cornea. The native tearline handles the canthi.
    shell_points = neutral["eyeshell"]
    centers = np.array([neutral[key].mean(0) for key in ("eyeLeft", "eyeRight")])
    radii = np.array(
        [np.ptp(neutral[key][:, 1]) / 2 for key in ("eyeLeft", "eyeRight")]
    )
    side = np.linalg.norm(shell_points[:, None] - centers, axis=2).argmin(1)
    anterior = (shell_points[:, 0] - centers[side, 0]) / radii[side]
    if physical:
        # The corneal shell sits about one millimetre above the native globe.
        # Nearest-vertex spacing approaches zero at its pole and masks the pupil's reflection.
        radial = np.linalg.norm(shell_points[:, 1:] - centers[side, 1:], axis=1) / radii[side]
        weight = np.clip((1.04 - radial) / 0.14, 0, 1)
    weight *= np.clip((anterior - 0.78) / 0.15, 0, 1)
    att = shell.data.attributes.new("Corneal film coverage", "FLOAT", "POINT")
    att.data.foreach_set("value", (weight**2 * (3 - 2 * weight)).astype("f4"))
    nodes = shell.data.materials[0].node_tree
    mix = next(n for n in nodes.nodes if n.type == "MIX_SHADER")
    fresnel = mix.inputs[0].links[0].from_socket
    region = nodes.nodes.new("ShaderNodeAttribute")
    region.attribute_name = att.name
    product = nodes.nodes.new("ShaderNodeMath")
    product.operation = "MULTIPLY"
    nodes.links.new(fresnel, product.inputs[0])
    nodes.links.new(region.outputs["Fac"], product.inputs[1])
    nodes.links.new(product.outputs[0], mix.inputs[0])
    shell.visible_shadow = False


def hair_layer(root, archive, head_tri, globe_height):
    import bpy
    from mathutils.bvhtree import BVHTree

    from .conform import material

    def unit(v):
        return v / np.maximum(1e-12, np.linalg.norm(v, axis=1, keepdims=True))

    export = json.loads((root / "input/export.json").read_text())
    frame = np.asarray(export["frame"])
    data = np.load(archive)
    receiver = np.load(root / "lookdev/receiver.npy")
    tree = BVHTree.FromPolygons(
        receiver.tolist(), head_tri.tolist(), all_triangles=True
    )
    points = data["points"] @ frame[:3, :3].T + frame[:3, 3]
    hits = [tree.find_nearest(p) for p in points]
    hosts = head_tri[[h[2] for h in hits]]
    closest = np.asarray([h[0] for h in hits])
    a, b, c = receiver[hosts].transpose(1, 0, 2)
    e, f = b - a, c - a
    normal = unit(np.cross(e, f))
    basis = np.stack((e, f, normal), axis=2)
    nondegenerate = abs(np.linalg.det(basis)) > 1e-15
    if not nondegenerate.all():
        raise ValueError("Degenerate facial-hair bindings")
    coeff = np.linalg.solve(basis, (closest - a)[..., None])[..., 0]
    # Retain measured protrusion above the original clean skin carrier.
    coeff[:, 2] = data["coefficients"][:, 2] * export["registered_to_meters"]
    mesh = bpy.data.meshes.new("Measured scan stubble")
    # Only retain the beard/stubble partition. Brow sheets in the fused scan
    # include adjacent eyelid skin and cannot serve as independent brow hairs.
    faces = data["faces"][(points[data["faces"], 2] < globe_height).all(1)]
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    uv = data["uv"].copy()
    uv[:, 1] = 1 - uv[:, 1]
    mesh.uv_layers.new(name="Source").uv.foreach_set(
        "vector", uv[faces.ravel()].astype("f4").ravel()
    )
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    maps = root / "input/textures"
    mesh.materials.append(
        material(
            "Scan facial hair",
            maps / "source-albedo.jpg",
            maps / "source-normal.png",
            maps / "source-roughness.png",
        )
    )

    def move(xyz):
        aa, bb, cc = xyz[hosts].transpose(1, 0, 2)
        e, f = bb - aa, cc - aa
        co = (
            aa
            + e * coeff[:, :1]
            + f * coeff[:, 1:2]
            + unit(np.cross(e, f)) * coeff[:, 2:]
        )
        mesh.vertices.foreach_set("co", co.astype("f4").ravel())
        mesh.update()

    return obj, move


def source_registration(root, fit):
    """Record the measured source object transform used to prepare the UE input."""
    root = Path(root)
    export = json.loads((root / "input/export.json").read_text())
    options = json.loads(Path(fit).read_text())
    guide = options["source_skin"]
    if Path(guide["path"]).resolve() != Path(
        export["source"]
    ).resolve() or not np.allclose(
        options["landmarks"]["8"], export["chin"], atol=1e-8, rtol=0
    ):
        raise ValueError("Fit and UE export describe different source registrations")
    (root / "lookdev/source-registration.json").write_text(
        json.dumps(
            {k: guide[k] for k in ("path", "mesh", "translation", "scale")}, indent=2
        )
    )


def run(
    bindings,
    dna,
    root,
    hair,
    *,
    mode="proof",
    resolution=512,
    samples=12,
    appearance=None,
    evidence=None,
):
    import bpy
    from mathutils import Matrix

    from ..layer_review import tessellate
    from ..mesh_io import registered_scan
    from .conform import studio, view
    from .runtime import Runtime, Surface
    from .smoke import _mesh
    from .wrinkles import skin_graph

    root = Path(root)
    pose_dir = root / "poses"
    meta = json.loads((pose_dir / "poses.json").read_text())
    dirs = list((root / "ue-dcc-export").glob("*/head.dna"))
    if len(dirs) != 1:
        raise ValueError("Expected one DCC head package")
    tex = textures(dirs[0].parent)
    rt = Runtime(bindings, dna)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    meshes = {}
    for i in rt.reader.getMeshIndicesForLOD(0):
        s = Surface(rt.reader, i)
        role = s.name.split("_")[0]
        obj = _mesh(s, rt, root / "lookdev")
        meshes[role] = obj
        obj.hide_render = role == "cartilage"
        if role == "head":
            skin_surface = s
            head_tri = tessellate(s.rest, np.asarray(s.faces, dtype=object))[0]
            skin, shader = make_material("scan skin")
            obj.data.materials.append(skin)
        else:
            obj.data.materials.append(optics(role, tex))
    appearance = Path(appearance) if appearance else None
    material_settings = {}
    if appearance and (appearance / "material.json").is_file():
        material_settings = json.loads((appearance / "material.json").read_text())
    direct = material_settings.get("transfer") == "direct-cage"
    eye_maps = appearance if material_settings else root / "lookdev"
    donor_eyes = {
        k: optics(k, tex, eye_maps / (k + ".png")) for k in ("eyeLeft", "eyeRight")
    }
    native_eyes = {k: meshes[k].data.materials[0] for k in donor_eyes}
    a = skin_graph(skin, root / "lookdev/ue-graphs", tex, meta["maps"])
    b_mat, _ = make_material("Reprojected scan skin")
    rest_eye = np.load(pose_dir / "neutral.npz")
    if direct:
        seat_eye_film(meshes["eyeshell"], rest_eye)
    verts = rest_eye["head"]
    lids = np.zeros(len(verts), bool)
    for k in ("eyeLeft", "eyeRight"):
        center_eye = rest_eye[k].mean(0)
        rad = np.ptp(rest_eye[k][:, 1]) / 2
        local = (verts - center_eye) / rad
        lids |= (
            (abs(local[:, 1]) < 0.85)
            & (local[:, 2] > -0.83)
            & (local[:, 2] < -0.48)
            & (local[:, 0] > 0.62)
        )
    uv_samples = skin_surface.uv[lids[np.concatenate(skin_surface.faces)]]

    def samples_at(path, coordinates=uv_samples):
        im = bpy.data.images.load(str(path), check_existing=False)
        im.scale(256, 256)
        px = np.empty((256, 256, 4), "f4")
        im.pixels.foreach_get(px.ravel())
        bpy.data.images.remove(im)
        ix, iy = np.clip((coordinates * 256).astype(int), 0, 255).T
        return np.median(px[iy, ix, :3], axis=0)

    albedo = (
        appearance / "albedo.png"
        if appearance and not direct
        else root / "lookdev/albedo.png"
    )
    gain = samples_at(albedo) / samples_at(tex("head_color"))
    if not np.isfinite(gain).all() or np.any(gain <= 0):
        raise ValueError("Missing matched orbital skin samples")
    if mode != "canonical-scene":
        (root / "lookdev/lid-color-match.json").write_text(
            json.dumps({"sample_count": len(uv_samples), "linear_gain": gain.tolist()})
        )
    canonical = mode.startswith("canonical-")
    showcase = canonical or mode.startswith("showcase-")
    if showcase:
        gids = np.concatenate(skin_surface.faces)
        v = verts[gids]
        # Adjacent forehead samples give the clean brow under-skin its own exposure.
        brow_uv = skin_surface.uv[
            (v[:, 0] > 0.080)
            & (abs(v[:, 1]) < 0.056)
            & (abs(v[:, 1]) > 0.019)
            & (v[:, 2] > 0.150)
            & (v[:, 2] < 0.160)
        ]
        brow_gain = samples_at(albedo, brow_uv) / samples_at(tex("head_color"), brow_uv)
        mix = np.clip((v[:, 2] - 0.128) / 0.009, 0, 1)[:, None]
        gains = gain + (brow_gain - gain) * mix
        # Match the native wet rim to the visible dry vermilion above and below it.
        lip_uv = skin_surface.uv[
            (abs(v[:, 1]) < 0.017)
            & (v[:, 0] > 0.110)
            & (v[:, 2] > 0.033)
            & (v[:, 2] < 0.050)
            & (abs(v[:, 2] - 0.041) > 0.003)
        ]
        lip_gain = samples_at(albedo, lip_uv) / samples_at(tex("head_color"), lip_uv)
        lip_mix = (
            np.clip((0.042 - abs(v[:, 1])) / 0.009, 0, 1)
            * np.clip((0.017 - abs(v[:, 2] - 0.041)) / 0.005, 0, 1)
        )[:, None]
        colors = np.c_[gains * (1 - lip_mix) + lip_gain * lip_mix, np.ones(len(v))]
        attr = meshes["head"].data.color_attributes.new(
            name="Native skin match", type="FLOAT_COLOR", domain="CORNER"
        )
        attr.data.foreach_set("color", colors.astype("f4").ravel())
    b = skin_graph(
        b_mat,
        root / "lookdev/ue-graphs",
        tex,
        meta["maps"],
        reprojected=root / "lookdev",
        concept_albedo=albedo if appearance and not direct else None,
        use_hair_mask=not direct,
        fallback_gain=gain.tolist(),
        gain_attribute="Native skin match" if showcase else None,
    )
    if appearance and not direct:
        # Dry outer skin retains its measured roughness. Separate eye and tear films keep their own IOR.
        b_mat.node_tree.nodes.get("Principled BSDF").inputs["IOR"].default_value = 1.4
    rest = np.load(pose_dir / "neutral.npz")
    shut = np.load(pose_dir / "40.npz")
    vertices = rest["head"]
    travel = np.linalg.norm(vertices - shut["head"], axis=1)
    coverage = np.ones(len(vertices))
    normal_coverage = coverage.copy()
    for role in ("eyeLeft", "eyeRight"):
        globe = rest[role]
        center = globe.mean(0)
        radius = np.ptp(globe[:, 1]) / 2
        dist = np.linalg.norm(vertices - center, axis=1)
        orbital = np.clip((2.05 * radius - dist) / (0.35 * radius), 0, 1)
        retract = np.clip((travel / radius - 0.09) / 0.17, 0, 1)
        coverage = np.minimum(coverage, 1 - orbital * retract)
        # The fused scan has no observed underlying eyebrow skin normal.
        brow = np.clip(
            (vertices[:, 2] - center[2] - 0.40 * radius) / (0.28 * radius), 0, 1
        )
        normal_coverage = np.minimum(normal_coverage, 1 - orbital * brow)
    if showcase:
        from .groom import hair as brow_hair
        from .groom import masks, trim

        clean, mucosa = masks(root, vertices, include_brows=not direct)
        for role, sign in (("eyeLeft", 1), ("eyeRight", -1)):
            eye_points = rest[role]
            c = eye_points.mean(0)
            rad = np.ptp(eye_points[:, 1]) / 2
            u = (vertices - c) / rad
            medial = -sign * u[:, 1]
            corner = (
                np.clip((medial - 0.48) / 0.27, 0, 1)
                * np.clip((1.56 - medial) / 0.28, 0, 1)
                * np.clip((0.67 - abs(u[:, 2] + 0.13)) / 0.22, 0, 1)
                * np.clip((u[:, 0] - 0.08) / 0.28, 0, 1)
            )
            if not direct:
                clean = np.minimum(clean, 1 - corner)
        if direct:
            coverage *= clean
            normal_coverage = coverage.copy()
        elif canonical:
            # Keep the observed brow pigment under the measured strands. The native
            # feather remains on the concha, mucosa, occluded lid and medial corner.
            brow_band = (
                vertices[:, 2]
                > max(rest[k][:, 2].mean() for k in ("eyeLeft", "eyeRight")) + 0.009
            )
            coverage *= np.where(brow_band, 1, clean)
        else:
            coverage *= clean
        if not direct:
            normal_coverage *= clean
        if canonical and not direct:
            # Reject the donor garment below the registered bare-neck boundary.
            frame = np.asarray(
                json.loads((root / "input/export.json").read_text())["frame"]
            )
            chin = np.asarray(
                json.loads((root / "input/export.json").read_text())["chin"]
            )
            plane = (chin @ frame[:3, :3].T + frame[:3, 3])[2]
            posterior = np.clip((0.085 - vertices[:, 0]) / 0.10, 0, 1)
            collar_height = plane + 0.033 * posterior**2
            neck = np.clip((vertices[:, 2] - collar_height + 0.005) / 0.016, 0, 1)
            coverage *= neck
            normal_coverage *= neck
        wet = meshes["head"].data.attributes.new("Wet lip interior", "FLOAT", "POINT")
        wet.data.foreach_set("value", mucosa.astype("f4"))
        tree = b_mat.node_tree
        region = tree.nodes.new("ShaderNodeAttribute")
        region.attribute_name = wet.name
        gloss = tree.nodes.new("ShaderNodeMapRange")
        gloss.inputs["To Min"].default_value = 0.48
        gloss.inputs["To Max"].default_value = 0.28
        tree.links.new(region.outputs["Fac"], gloss.inputs[0])
        tree.links.new(
            gloss.outputs[0], tree.nodes.get("Principled BSDF").inputs["Roughness"]
        )
        if canonical:
            bind_surface_maps(
                b_mat, root / "lookdev", gloss.outputs[0], material_settings
            )
        else:
            update_brow = brow_hair(root, vertices, head_tri)
            trim_lashes = trim(
                meshes["eyelashes"], rest["eyelashes"], vertices, head_tri
            )
    for name, values in (
        ("Donor skin coverage", coverage),
        ("Donor normal coverage", np.minimum(coverage, normal_coverage)),
    ):
        attr = meshes["head"].data.attributes.new(name, "FLOAT", "POINT")
        attr.data.foreach_set("value", values.astype("f4"))
    if direct:
        if material_settings.get("visible_skin"):
            restrict_hidden_fills(
                b_mat, root / "lookdev" / material_settings["visible_skin"]
            )
        beard = None
        if material_settings.get("bound_groom"):
            from .cage_groom import strands
            beard, move = strands(appearance)
    elif canonical:
        from .cage_groom import strands

        beard, move = strands(appearance if appearance else root)
    else:
        beard, move = hair_layer(root, hair, head_tri, rest["eyeLeft"][:, 2].mean())
    export = json.loads((root / "input/export.json").read_text())
    donor = None
    if mode in (
        "source",
        "proof",
        "reference-eyes",
        "canonical-proof",
        "canonical-whisker-probe",
    ):
        donor = registered_scan(
            json.loads((root / "lookdev/source-registration.json").read_text())
        )
        donor.matrix_world = Matrix(export["frame"]) @ donor.matrix_world
        donor.hide_render = True
    xyz = np.load(pose_dir / "neutral.npz")
    center, width = (0.015, 0, 0.113), 0.275
    eye = xyz["eyeLeft"].mean(0)
    if showcase:
        eye = np.load(root.parent / "poses/neutral.npz")["eyeLeft"].mean(0)
    scene = studio(center, width, resolution, samples)
    scene.cycles.transparent_max_bounces = 12
    scene.render.use_persistent_data = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if "OPTIX" in [d[0] for d in prefs.get_device_types(bpy.context)]:
        prefs.compute_device_type = "OPTIX"
        prefs.refresh_devices()
        devices = [d for d in prefs.devices if d.type == "OPTIX"]
        if devices:
            for d in prefs.devices:
                d.use = d in devices
            scene.cycles.device = "GPU"
    settings = {
        "front": (center, width, 0),
        "three-quarter": (center, width, 45),
        "left-profile": (center, width, 90),
        "eye-front": (eye, 0.046, 0),
        "eye-profile": (eye, 0.046, 90),
    }
    if showcase or mode in ("baseline-eyes", "reference-eyes"):
        ref_root = root.parent if showcase else root
        original = np.load(ref_root / "poses/neutral.npz")
        settings["eye-right"] = (original["eyeRight"].mean(0), 0.046, 0)
    if mode == "showcase-wrinkles":
        settings["glabella"] = (eye + np.array([0, -eye[1], 0.019]), 0.080, 0)
        settings["crow-feet"] = (eye + np.array([-0.006, 0.010, 0.002]), 0.068, 32)
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"

    def apply(label, look):
        pose = np.load(pose_dir / (meta["poses"][label] + ".npz"))
        apply_pose(pose, look)

    def apply_pose(pose, look):
        for role, obj in meshes.items():
            points = (
                trim_lashes(pose[role])
                if showcase and not canonical and role == "eyelashes"
                else pose[role]
            )
            obj.data.vertices.foreach_set("co", np.asarray(points, "f4").ravel())
            obj.data.update()
            obj.hide_render = look == "source" or role == "cartilage"
        for role in donor_eyes:
            meshes[role].data.materials[0] = (
                donor_eyes[role] if look == "B" else native_eyes[role]
            )
        if look == "B" and material_settings.get("cornea_on_globe"):
            # Coat and eyelid AO are evaluated on the convex eye. The separate
            # tearline remains wet; a second glossy shell would shade lid skin.
            meshes["eyeshell"].hide_render = True
        if beard is not None:
            beard.hide_render = look != "B"
        if donor is not None:
            donor.hide_render = look != "source"
        if look == "B":
            if beard is not None:
                move(pose["head"])
            if showcase and not canonical:
                update_brow(pose["head"])
        meshes["head"].data.materials[0] = b_mat if look == "B" else skin
        for name, val in zip(meta["maps"], pose["weights"]):
            (b if look == "B" else a)[name].default_value = float(val)
        bpy.context.view_layer.update()

    if mode == "canonical-scene":
        apply("neutral", "B")
        for role, obj in meshes.items():
            obj["riglogic_role"] = role
        for name, socket in b.items():
            socket.node["riglogic_map"] = name
        return scene

    def render(path, camera):
        path.parent.mkdir(exist_ok=True, parents=True)
        target, scale, angle = settings[camera]
        scene.camera.data.ortho_scale = scale
        view(scene, target, scale, angle)
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)

    def acting_poses():
        from .calibration import NativePerformer
        from .performance import FPS, performance

        performer = NativePerformer(bindings, dna, root)
        speech = json.loads((root / "speech.json").read_text())
        for frame, label in ((277, "speech"), (334, "wince")):
            controls, neck = performance(frame / FPS, FPS, speech)
            geom, outputs, _ = performer.evaluate(controls, neck)
            apply_pose(dict(**geom, weights=outputs[3]), "B")
            yield label, geom

    out = root / "portraits"
    if mode in ("baseline-eyes", "reference-eyes"):
        look = "source" if mode == "reference-eyes" else "B"
        target = root / "showcase" / ("reference" if look == "source" else "before")
        for label in (
            ("neutral",) if look == "source" else ("neutral", "32", "40", "jaw-open")
        ):
            apply(label, look)
            render(target / label / "eye-right.png", "eye-right")
    elif mode == "showcase-optics":
        apply("neutral", "B")
        for role in ("all", "eyeEdge", "eyeshell", "eyelashes"):
            if role != "all":
                meshes[role].hide_render = True
            render(root / "optics" / (role + ".png"), "eye-front")
            if role != "all":
                meshes[role].hide_render = False
        meshes["head"].data.materials[0] = skin
        render(root / "optics" / "native-skin.png", "eye-front")
        meshes["head"].hide_render = True
        render(root / "optics" / "without-skin.png", "eye-front")
    elif mode == "canonical-acting-macros":
        for label, geom in acting_poses():
            # Track the anatomical eye center through the approved head/neck performance.
            settings["brow"] = (geom["eyeLeft"].mean(0) + [0, 0, 0.010], 0.065, 45)
            render(Path(evidence) / label / "brow.png", "brow")
    elif mode == "canonical-skin-check":
        target = Path(evidence)
        lips = np.asarray(json.loads((root / "anatomy.json").read_text())["lips"])
        mouth = np.median(lips, axis=0) - [0, 0, 0.007]
        settings.update(
            {
                "beard-front": (mouth, 0.097, 0),
                "beard-three-quarter": (mouth, 0.097, 45),
                "brow-front": (eye + [0, 0, 0.010], 0.065, 0),
                "brow-three-quarter": (eye + [0, 0, 0.010], 0.065, 45),
            }
        )
        apply("neutral", "B")
        for visible, label in ((True, "groomed"), (False, "shaved")):
            beard.hide_render = not visible
            for cam in (
                "front",
                "three-quarter",
                "beard-front",
                "beard-three-quarter",
                "brow-front",
                "brow-three-quarter",
            ):
                render(target / label / (cam + ".png"), cam)
        render(target / "repeat/front.png", "front")
    elif mode == "canonical-fill-probe":
        # Isolate tangent relief, pigment and native fallback using the same mesh,
        # light and closed frame as the visible defect.
        lips = np.asarray(json.loads((root / "anatomy.json").read_text())["lips"])
        settings["beard"] = (np.median(lips, axis=0) - [0, 0, 0.007], 0.097, 45)
        next(acting_poses())
        render(Path(evidence) / "speech.png", "beard")
        meshes["saliva"].hide_render = True
        render(Path(evidence) / "without-saliva.png", "beard")
        apply("40", "B")
        tree = b_mat.node_tree
        shader = tree.nodes.get("Principled BSDF")
        render(Path(evidence) / "combined.png", "eye-front")
        tree.links.remove(shader.inputs["Normal"].links[0])
        render(Path(evidence) / "pigment.png", "eye-front")
        tree.links.remove(shader.inputs["Base Color"].links[0])
        shader.inputs["Base Color"].default_value = (0.5, 0.35, 0.28, 1)
        render(Path(evidence) / "clay.png", "eye-front")
    elif mode == "canonical-whisker-probe":
        lips = np.asarray(json.loads((root / "anatomy.json").read_text())["lips"])
        settings["beard-front"] = (np.median(lips, axis=0) - [0, 0, 0.007], 0.097, 0)
        filters = {}
        for label, look in (("cage", "source"), ("direct", "B"), ("nearest", "B")):
            if label == "nearest":
                for node in b_mat.node_tree.nodes:
                    if (
                        node.type == "TEX_IMAGE"
                        and node.image
                        and Path(bpy.path.abspath(node.image.filepath)).name
                        in ("albedo.png", "roughness.png", "normal.png")
                    ):
                        filters[node] = node.interpolation
                        node.interpolation = "Closest"
            apply("neutral", look)
            render(Path(evidence) / (label + ".png"), "beard-front")
        for node, interpolation in filters.items():
            node.interpolation = interpolation
        # Isolate sampled pigment from the relief and cast shadows of fused
        # whiskers. Both emission passes retain the proof camera and AgX.
        for label, look, materials in (
            ("cage-pigment", "source", donor.data.materials),
            ("direct-pigment", "B", [b_mat]),
        ):
            for material in materials:
                tree = material.node_tree
                shader = next(
                    node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"
                )
                pigment = shader.inputs["Base Color"]
                emission = tree.nodes.new("ShaderNodeEmission")
                if pigment.is_linked:
                    tree.links.new(
                        pigment.links[0].from_socket, emission.inputs["Color"]
                    )
                else:
                    emission.inputs["Color"].default_value = pigment.default_value
                output = next(
                    node
                    for node in tree.nodes
                    if node.type == "OUTPUT_MATERIAL" and node.is_active_output
                )
                tree.links.new(emission.outputs[0], output.inputs["Surface"])
            apply("neutral", look)
            render(Path(evidence) / (label + ".png"), "beard-front")
    elif mode == "canonical-identity-probe":
        from .calibration import NativePerformer

        performer = NativePerformer(bindings, dna, root)
        neutral, outputs, _ = performer.evaluate({})
        apply_pose(dict(**neutral, weights=outputs[3]), "B")
        for camera in ("eye-front", "eye-profile", "eye-right", "front"):
            render(Path(evidence) / (camera + ".png"), camera)

    elif mode == "canonical-proof":
        apply("neutral", "source")
        for camera in settings:
            render(out / "source/neutral" / (camera + ".png"), camera)
        for label in ("neutral", "32", "40"):
            apply(label, "B")
            for camera in (
                settings if label == "neutral" else ("eye-front", "eye-profile")
            ):
                render(out / "B" / label / (camera + ".png"), camera)
        lips = np.array(json.loads((root / "anatomy.json").read_text())["lips"])
        settings["beard"] = (np.median(lips, axis=0) - [0, 0, 0.007], 0.097, 45)
        if appearance:
            for camera, angle in (
                ("beard-front", 0),
                ("beard-three-quarter", 45),
                ("brow-three-quarter", 45),
                *((("brow-front", 0),) if material_settings else ()),
            ):
                center = (
                    settings["beard"][0]
                    if camera.startswith("beard")
                    else eye + [0, 0, 0.010]
                )
                settings[camera] = (
                    center,
                    0.097 if camera.startswith("beard") else 0.065,
                    angle,
                )
                apply("neutral", "B")
                render(out / "B/neutral" / (camera + ".png"), camera)
                if beard is not None:
                    beard.hide_render = True
                    render(out / "without-fibers/neutral" / (camera + ".png"), camera)
        if material_settings.get("visible_skin"):
            apply("jaw-open", "B")
            render(out / "B/jaw-open/beard.png", "beard")
            apply("40", "B")
            render(out / "B/40/eye-right.png", "eye-right")
        for key, geometry in acting_poses():
            if material_settings:
                settings["acting-brow"] = (
                    geometry["eyeLeft"].mean(0) + [0, 0, 0.010],
                    0.065,
                    45,
                )
                render(out / "B" / key / "brow.png", "acting-brow")
            render(out / "B" / key / "beard.png", "beard")
            if beard is not None:
                beard.hide_render = True
                render(out / "without-fibers" / key / "beard.png", "beard")
                beard.hide_render = False
        if material_settings:
            from .calibration import NativePerformer
            from .performance import FPS, performance

            performer = NativePerformer(bindings, dna, root)
            speech = json.loads((root / "speech.json").read_text())
            for frame in range(43, 64):
                controls, neck = performance(frame / FPS, FPS, speech)
                geometry, outputs, _ = performer.evaluate(controls, neck)
                apply_pose(dict(**geometry, weights=outputs[3]), "B")
                settings["acting-eye"] = (geometry["eyeLeft"].mean(0), 0.046, 0)
                render(root / "blink-macro" / f"{frame:04}.png", "acting-eye")
    elif mode == "showcase-proof":
        for label in ("neutral", "32", "40", "jaw-open", "gaze-left", "gaze-right"):
            apply(label, "B")
            for camera in (
                settings
                if label == "neutral"
                else ("front", "eye-front", "eye-profile", "eye-right")
                if label in ("32", "40")
                else ("front", "eye-right")
            ):
                render(out / "B" / label / (camera + ".png"), camera)
    elif mode == "showcase-wrinkles":
        from .calibration import Performer
        from .performance import FPS, performance

        performer = Performer(bindings, dna, root)
        speech = json.loads((root / "speech.json").read_text())
        for index, camera in ((122, "glabella"), (191, "crow-feet")):
            raw, neck = performance(index / FPS, FPS, speech)
            geom, outputs, _ = performer.evaluate(raw, neck)
            apply_pose(dict(**geom, weights=outputs[3]), "B")
            for arm in ("active", "repeat", "disabled"):
                if arm == "disabled":
                    for socket in b.values():
                        socket.default_value = 0.0
                render(root / "wrinkles" / camera / (arm + ".png"), camera)
    elif mode in (
        "showcase-motion",
        "showcase-preview",
        "canonical-motion",
        "canonical-preview",
    ):
        from .performance import sequence

        sequence(
            bindings,
            dna,
            root,
            apply_pose,
            render,
            preview=mode.endswith("-preview"),
            native=canonical,
        )
    elif mode == "source":
        apply("neutral", "source")
        for camera in settings:
            render(out / "source" / "neutral" / (camera + ".png"), camera)
    elif mode == "wrinkles":
        apply("40", "B")
        render(out / "wrinkles" / "active.png", "eye-front")
        render(out / "wrinkles" / "repeat.png", "eye-front")
        for socket in b.values():
            socket.default_value = 0.0
        render(out / "wrinkles" / "disabled.png", "eye-front")
    elif mode == "proof":
        for label in ("neutral", "32", "40"):
            for look in ("source", "A", "B") if label == "neutral" else ("A", "B"):
                apply(label, look)
                for camera in (
                    settings if label == "neutral" else ("eye-front", "eye-profile")
                ):
                    render(out / look / label / (camera + ".png"), camera)
    elif mode == "expressions":
        from .measure import expressions

        for label in expressions():
            apply(label, "B")
            render(out / "expressions" / (label + ".png"), "front")
    elif mode == "motion":
        from shutil import copyfile

        unique = {}
        for f in range(105):
            key = meta["poses"][str(f)]
            if key not in unique:
                apply(str(f), "B")
            for camera in ("front", "three-quarter", "left-profile"):
                path = out / "motion" / camera / f"{f:04}.png"
                if key in unique:
                    copyfile(path.with_name(f"{unique[key]:04}.png"), path)
                else:
                    render(path, camera)
            unique[key] = f
    else:
        raise ValueError(mode)


def bind_surface_maps(material, folder, native_roughness, settings=None):
    """Apply scan roughness and short-range occlusion through the same native-skin mask."""
    import bpy

    tree = material.node_tree
    bs = tree.nodes.get("Principled BSDF")
    coverage = tree.nodes.new("ShaderNodeAttribute")
    coverage.attribute_name = "Donor skin coverage"

    def image(name):
        n = tree.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(
            str(folder / (name + ".png")), check_existing=True
        )
        n.image.colorspace_settings.name = "Non-Color"
        return n

    rough = image("roughness")
    valid = tree.nodes.new("ShaderNodeMath")
    valid.operation = "MULTIPLY"
    tree.links.new(rough.outputs["Alpha"], valid.inputs[0])
    if settings and settings.get("transfer") == "direct-cage":
        tree.links.new(coverage.outputs["Fac"], valid.inputs[1])
        mix = tree.nodes.new("ShaderNodeMixRGB")
        tree.links.new(valid.outputs[0], mix.inputs[0])
        tree.links.new(native_roughness, mix.inputs[1])
        tree.links.new(rough.outputs[0], mix.inputs[2])
        tree.links.new(mix.outputs[0], bs.inputs["Roughness"])
        return
    safe = tree.nodes.new("ShaderNodeMath")
    safe.operation = "SUBTRACT"
    safe.inputs[0].default_value = 1.0
    tree.links.new(image("skin-hair-mask").outputs[0], safe.inputs[1])
    masked = tree.nodes.new("ShaderNodeMath")
    masked.operation = "MULTIPLY"
    tree.links.new(safe.outputs[0], masked.inputs[0])
    tree.links.new(coverage.outputs["Fac"], masked.inputs[1])
    tree.links.new(masked.outputs[0], valid.inputs[1])
    mix = tree.nodes.new("ShaderNodeMixRGB")
    tree.links.new(valid.outputs[0], mix.inputs[0])
    tree.links.new(native_roughness, mix.inputs[1])
    tree.links.new(rough.outputs[0], mix.inputs[2])
    roughness = mix.outputs[0]
    if settings:
        remap = tree.nodes.new("ShaderNodeMapRange")
        tree.links.new(roughness, remap.inputs["Value"])
        remap.inputs["To Min"].default_value, remap.inputs["To Max"].default_value = (
            settings["roughness"]
        )
        dry = tree.nodes.new("ShaderNodeMixRGB")
        tree.links.new(coverage.outputs["Fac"], dry.inputs[0])
        tree.links.new(native_roughness, dry.inputs[1])
        tree.links.new(remap.outputs["Result"], dry.inputs[2])
        roughness = dry.outputs[0]
        bs.inputs["Specular IOR Level"].default_value = settings["specular_ior_level"]
        bs.inputs["Subsurface Weight"].default_value = settings["subsurface_weight"]
        bs.inputs["Subsurface Scale"].default_value = 0.0013
        normal = bs.inputs["Normal"].links[0].from_node
        normal.inputs["Strength"].default_value = settings["normal_strength"]
    tree.links.new(roughness, bs.inputs["Roughness"])
    color = bs.inputs["Base Color"].links[0].from_socket
    cavity = image("cavity")
    blend = tree.nodes.new("ShaderNodeMixRGB")
    blend.blend_type = "MULTIPLY"
    strength = tree.nodes.new("ShaderNodeMath")
    strength.operation = "MULTIPLY"
    strength.inputs[1].default_value = (settings or {}).get("cavity_strength", 0.18)
    tree.links.new(valid.outputs[0], strength.inputs[0])
    tree.links.new(strength.outputs[0], blend.inputs[0])
    tree.links.new(color, blend.inputs[1])
    tree.links.new(cavity.outputs[0], blend.inputs[2])
    tree.links.new(blend.outputs[0], bs.inputs["Base Color"])
