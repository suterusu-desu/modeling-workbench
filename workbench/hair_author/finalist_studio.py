"""Native daylight comparisons of the locked head, its new facial hair and fitted artist strands."""

import json
from pathlib import Path

import numpy as np

from ..strand_binding import GROUPS, transport

VIEWS = ("front", "left", "right", "front-left", "back")


def camera(scene, cam):
    from mathutils import Matrix, Vector

    m = np.asarray(cam["projection"])
    target = Vector(np.linalg.pinv(m[:, :3]) @ (np.array(cam["size"]) * 0.5 - m[:, 3]))
    axis = Vector(cam["toward_camera"])
    scene.camera.location = target + axis * 0.95
    right, down = (Vector(row).normalized() for row in m[:, :3])
    scene.camera.rotation_euler = (
        Matrix([right, -down, axis.normalized()]).transposed().to_euler()
    )
    scene.camera.data.ortho_scale = cam["size"][0] / cam["pixel_scale_per_m"]
    scene.render.resolution_x, scene.render.resolution_y = cam["size"]


def daylight(center, width):
    from mathutils import Vector

    from ..metahuman.scan_portraits import lights

    scene = lights(center, width, "raking", 1254, 384)
    scene.cycles.adaptive_threshold = 0.008
    scene.cycles.filter_width = 1.0
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.47
    specs = [
        ((2.2, -0.55, 1.75), 2.85, 111),
        ((1.4, 1.8, 0.55), 2.45, 23),
        ((-0.22, -0.45, 2.05), 2.10, 82),
    ]
    for o, (pos, size, power) in zip(
        sorted((o for o in scene.objects if o.type == "LIGHT"), key=lambda o: o.name),
        specs,
        strict=True,
    ):
        offset = Vector(pos) * width
        o.location = Vector(center) + offset
        o.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()
        o.data.shape = "DISK"
        o.data.size = size * width
        o.data.energy = power * width**2
        o.data.color = (0.96, 0.98, 1.0)
    scene.view_settings.exposure = -0.78
    scene.cycles_curves.shape = "THICK_LINEAR"
    scene.cycles.transparent_max_bounces = 32
    return scene


def shade_head(head, dst):
    from ..metahuman.scan_portraits import point_attribute

    m = head.data.materials[0]
    tree = m.node_tree
    s = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    s.inputs["Specular IOR Level"].default_value = 0.22
    if (dst / "facial-hair/root-shadow.npy").is_file():
        point_attribute(
            head, "Follicle density", np.load(dst / "facial-hair/root-shadow.npy")
        )
        prev = s.inputs["Base Color"].links[0].from_socket
        mix = tree.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        attr = tree.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "Follicle density"
        tree.links.new(attr.outputs["Fac"], mix.inputs[0])
        tree.links.new(prev, mix.inputs[1])
        mix.inputs[2].default_value = (0.79, 0.85, 0.92, 1)
        tree.links.new(mix.outputs[0], s.inputs["Base Color"])
    return tree, s


def black_hair(scalp, damp=False, *, ribbons=False):
    from ..strand_studio import hair_material

    mat = hair_material()
    shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
    for name, value in {
        "Melanin": 0.98,
        "Melanin Redness": 0.0,
        "Random Color": 0.025,
        "Random Roughness": 0.13,
        "Roughness": 0.34 if scalp else 0.35,
        "Radial Roughness": 0.31 if scalp else 0.38,
        "Tint": (0.48, 0.68, 0.94, 1.0),
    }.items():
        shader.inputs[name].default_value = value
    if damp:
        shader.inputs["Random Color"].default_value = 0
        shader.inputs["Random Roughness"].default_value = 0
        shader.inputs["Melanin"].default_value = 0.997
        if not scalp:
            shader.inputs["Radial Roughness"].default_value = 0.34
    if scalp:
        tree = mat.node_tree
        strand = tree.nodes.new("ShaderNodeHairInfo").outputs["Random"]
        lock = tree.nodes.new("ShaderNodeAttribute")
        lock.attribute_name = "Lock variation"
        ranges = (
            ("Offset", 0.031, 0.029, lock.outputs["Fac"]),
            ("Melanin", 0.985 if damp else 0.951, 0.015 if damp else 0.044, strand),
            (
                "Roughness",
                0.13 if damp else 0.235,
                0.07 if damp else 0.095,
                lock.outputs["Fac"],
            ),
            *(
                [
                    ("Radial Roughness", 0.18, 0.06, lock.outputs["Fac"]),
                    ("Coat", 0.25, 0.15, lock.outputs["Fac"]),
                ]
                if damp
                else []
            ),
        )
        if ribbons:
            signal = lock.outputs["Fac"]
            shader.inputs["Melanin"].default_value = 0.99
            ranges = (
                ("Offset", 0.031, 0.029, signal),
                ("Roughness", 0.09, 0.05, signal),
                ("Radial Roughness", 0.14, 0.06, signal),
                ("Coat", 0.55, 0.25, signal),
            )
        for key, base, spread, signal in ranges:
            node = tree.nodes.new("ShaderNodeMath")
            node.operation = "MULTIPLY_ADD"
            tree.links.new(signal, node.inputs[0])
            node.inputs[1].default_value = spread
            node.inputs[2].default_value = base
            tree.links.new(node.outputs[0], shader.inputs[key])
    return mat


def draw_curves(disk, groups, posed, rest, tri, mat):
    from ..strand_blender_nodes import curve_object

    result = set()
    for k in groups:
        h, b = disk[k + "_host"], disk[k + "_bind"]
        p = transport(disk[k], h, b, rest, posed, tri)
        obj = curve_object("Final " + k, p, disk[k + "_radius"], mat)
        if k + "_lock" in disk:
            from ..strand_blender_nodes import attribute

            label = disk[k + "_lock"]
            attribute(
                obj.data,
                "Lock variation",
                "CURVE",
                "FLOAT",
                (label * 0.61803398875) % 1,
            )
        obj.data.set_types(type="POLY")
        result.add(obj.name)
    return result


def render(
    root,
    views=VIEWS,
    *,
    stage="artist",
    pose="neutral",
    diagnose=False,
    legacy_camera=False,
    destination=None,
    preview=False,
    eye_probe=None,
    neck_probe=None,
    camera_set=None,
    crop=None,
    denoiser=None,
    sample_count=None,
    seed=None,
    scalp_groups=None,
):
    import bpy

    from ..metahuman.scan_portraits import build, camera_frame
    from .photography import hair_matte

    root = Path(root)
    cfg = json.loads((root / "case.json").read_text())
    damp = cfg.get("polish_profile") == "damp-sweep"
    floor = Path(cfg["floor"])
    src = Path(cfg["bakeoff"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    appearance = root / "lookdev"
    measured = appearance.is_dir()
    apply = build(
        floor,
        apply_gain=not measured,
        appearance=appearance if measured else None,
        native_fibers=not damp,
    )
    apply(pose)
    if damp:
        for obj in bpy.context.scene.objects:
            role = obj.get("riglogic_role")
            if role == "eyelashes":
                obj.hide_render = True
            if role in ("eyeLeft", "eyeRight") and eye_probe != "control":
                shader = obj.data.materials[0].node_tree.nodes.get("Principled BSDF")
                shader.inputs["Coat Weight"].default_value = cfg.get("corneal_coat", 0)
                if cfg.get("corneal_coat"):
                    shader.inputs["Coat IOR"].default_value = 1.336
                    shader.inputs["Coat Roughness"].default_value = 0.055
                shader.inputs["Specular IOR Level"].default_value = 0
                shader.inputs["Roughness"].default_value = 0.40
    head = next(
        o for o in bpy.context.scene.objects if o.get("riglogic_role") == "head"
    )
    with np.load(floor / "lookdev/surface.npz") as s:
        tri, rest = s["triangles"], s["xyz"]
    posed = np.load(floor / "poses" / (pose + ".npz"))["head"]
    center, width = camera_frame(floor)
    scene = daylight(center, width)
    if measured:
        scene.cycles.samples = 128
    tree, skin = shade_head(head, root)
    if damp and not eye_probe:
        from mathutils import Vector

        from ..metahuman.portrait_polish import posed_lid_shadow, smooth
        from ..metahuman.scan_portraits import point_attribute

        def pigment(obj, shader, attr_name, values, color, *, multiply=True):
            point_attribute(obj, attr_name, values)
            nodes = obj.data.materials[0].node_tree
            mix = nodes.nodes.new("ShaderNodeMixRGB")
            mix.blend_type = "MULTIPLY" if multiply else "MIX"
            attr = nodes.nodes.new("ShaderNodeAttribute")
            attr.attribute_name = attr_name
            nodes.links.new(attr.outputs["Fac"], mix.inputs[0])
            nodes.links.new(
                shader.inputs["Base Color"].links[0].from_socket, mix.inputs[1]
            )
            if isinstance(color, tuple):
                mix.inputs[2].default_value = color
            else:
                nodes.links.new(color, mix.inputs[2])
            nodes.links.new(mix.outputs[0], shader.inputs["Base Color"])

        pigment(
            head,
            skin,
            "Scalp follicles",
            np.load(appearance / "scalp-shadow.npy"),
            (0.19, 0.20, 0.22, 1),
        )
        neck = json.loads((floor / "lookdev/scan-pbr.json").read_text())["neck_z_m"]
        collar = head.data.color_attributes.new("Collar colour", "FLOAT_COLOR", "POINT")
        swatches = np.load(appearance / "collar-continuation.npy")
        collar.data.foreach_set(
            "color", np.c_[swatches, np.ones(len(rest))].astype("f4").ravel()
        )
        dye = tree.nodes.new("ShaderNodeAttribute")
        dye.attribute_name = collar.name
        rear = smooth((0.037 - rest[:, 0]) / 0.094)
        pigment(
            head,
            skin,
            "Lower scan transition",
            smooth(
                (neck + 0.029 + 0.036 * rear - rest[:, 2])
                / (
                    0.020
                    + 0.002 * rear
                    + (
                        0.010 * 4 * rear * (1 - rear)
                        if cfg.get("rebind_previous")
                        else 0
                    )
                )
            ),
            dye.outputs["Color"],
            multiply=False,
        )
        anterior_detail = np.zeros(len(rest))
        if cfg.get("lower_face_polish"):
            anterior_detail = (1 - rear) * smooth((rest[:, 2] - neck + 0.002) / 0.009)
            with np.load(appearance / "lip-finish.npz") as lip:
                pigment(head, skin, "Oral seal interreflection", lip["sulcus"], (0.35,0.26,0.25,1))
                point_attribute(head, "Lower lip moisture", lip["damp"])
            moisture = tree.nodes.new("ShaderNodeAttribute")
            moisture.attribute_name = "Lower lip moisture"
            for name, target in (("Roughness", 0.32), ("Coat Weight", 0.18)):
                plug = skin.inputs[name]
                mix = tree.nodes.new("ShaderNodeMixRGB")
                if plug.is_linked:
                    tree.links.new(plug.links[0].from_socket, mix.inputs[1])
                else:
                    mix.inputs[1].default_value = (plug.default_value,) * 3 + (1,)
                mix.inputs[2].default_value = (target,) * 3 + (1,)
                tree.links.new(moisture.outputs["Fac"], mix.inputs[0])
                tree.links.new(mix.outputs[0], plug)
            follicle = np.load(root / "facial-hair/root-shadow.npy")
            chin = smooth((0.067 - rest[:,2]) / 0.023) * smooth((rest[:,0] - 0.019) / 0.035)
            pigment(head, skin, "Chin follicle occlusion", chin * follicle, (0.61,0.64,0.66,1))
        # The donor cut crosses a UV island above the bottom of the bust.
        point_attribute(
            head,
            "Native facial detail",
            np.maximum(0.58 * anterior_detail, smooth((rest[:, 2] - neck - 0.014 - 0.031 * rear) / (0.010 + 0.012 * rear))),
        )
        point_attribute(
            head,
            "Neck normal coverage",
            np.maximum(0.53 * anterior_detail, smooth((rest[:, 2] - neck - 0.023 - 0.023 * rear) / 0.021)),
        )
        # Project the photograph's high-frequency exposed neck grain once in rest space.
        cam = json.loads((root / "studio-cameras.json").read_text())["back"]
        matrix = np.asarray(cam["projection"])
        coords = (rest @ matrix[:, :3].T + matrix[:, 3]) / cam["size"]
        uv_layers = head.data.uv_layers
        active = uv_layers.active_index
        render_uv = next(layer for layer in uv_layers if layer.active_render)
        uv = uv_layers.new(name="Rear neck grain")
        uv_layers.active_index = active
        render_uv.active_render = True
        loops = np.empty(len(head.data.loops), "i4")
        head.data.loops.foreach_get("vertex_index", loops)
        uv.data.foreach_set(
            "uv",
            np.column_stack((coords[:, 0], 1 - coords[:, 1]))[loops]
            .astype("f4")
            .ravel(),
        )
        sampler = tree.nodes.new("ShaderNodeUVMap")
        sampler.uv_map = uv.name
        grain = tree.nodes.new("ShaderNodeTexImage")
        grain.image = bpy.data.images.load(str(appearance / "rear-neck-grain.png"))
        grain.image.colorspace_settings.name = "Non-Color"
        grain.extension = "EXTEND"
        tree.links.new(sampler.outputs[0], grain.inputs[0])
        gain = tree.nodes.new("ShaderNodeVectorMath")
        gain.operation = "SCALE"
        gain.inputs["Scale"].default_value = 2.0
        tree.links.new(grain.outputs[0], gain.inputs[0])
        pigment(
            head,
            skin,
            "Posterior neck grain",
            rear * smooth((neck + 0.083 - rest[:, 2]) / 0.025),
            gain.outputs[0],
        )
        pigment_tex = tree.nodes.new("ShaderNodeTexImage")
        pigment_tex.image = bpy.data.images.load(str(appearance / "lash-root-bed.png"))
        pigment_tex.image.colorspace_settings.name = "Non-Color"
        mix = tree.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        tree.links.new(pigment_tex.outputs["Color"], mix.inputs[0])
        tree.links.new(skin.inputs["Base Color"].links[0].from_socket, mix.inputs[1])
        mix.inputs[2].default_value = (0.25, 0.23, 0.24, 1)
        tree.links.new(mix.outputs[0], skin.inputs["Base Color"])
        border = tree.nodes.new("ShaderNodeMapRange")
        border.interpolation_type = "SMOOTHERSTEP"
        border.inputs["From Min"].default_value = neck
        border.inputs["From Max"].default_value = neck + 0.0028
        height = tree.nodes.new("ShaderNodeAttribute")
        height.attribute_name = "Capture height"
        tree.links.new(height.outputs["Fac"], border.inputs[0])
        tree.links.new(border.outputs[0], skin.inputs["Alpha"])
        with (
            np.load(floor / "scan-landmarks.npz") as lm,
            np.load(floor / "poses" / (pose + ".npz")) as pack,
        ):
            for obj in scene.objects:
                role = obj.get("riglogic_role")
                if role not in ("eyeLeft", "eyeRight"):
                    continue
                side = "l" if role == "eyeLeft" else "r"
                values = posed_lid_shadow(
                    pack[role], rest, posed, lm["crv_eyelid_upper_" + side]
                )
                shader = obj.data.materials[0].node_tree.nodes.get("Principled BSDF")
                pigment(
                    obj, shader, "Upper tarsal shadow", values, (0.26, 0.26, 0.28, 1)
                )
        # The photographic rear neck faces the soft sky. Supply that missing
        # hemisphere with a flagged rear bounce, without lifting scalp reflections.
        bounce = bpy.data.lights.new("Posterior neck bounce", "AREA")
        bounce.shape = "DISK"
        bounce.size = 0.42
        bounce.energy = (
            cfg.get("neck_bounce_watts", 2.0) if neck_probe is None else neck_probe
        )
        obj = bpy.data.objects.new(bounce.name, bounce)
        scene.collection.objects.link(obj)
        target = Vector((-0.053, 0, neck + 0.034))
        obj.location = target + Vector((-0.40, 0, -0.018))
        obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()
        receivers = bpy.data.collections.new("Neck bounce receiver")
        receivers.objects.link(head)
        obj.light_linking.receiver_collection = receivers
        scene.cycles.samples = 256
        scene.cycles.adaptive_threshold = 0.004
    patch = root / "facial-hair/forehead-repair.json"
    if patch.exists():
        for key, name in json.loads(patch.read_text()).get("images", {}).items():
            for n in tree.nodes:
                if (
                    n.type == "TEX_IMAGE"
                    and n.image
                    and Path(bpy.path.abspath(n.image.filepath)).name == key
                ):
                    old = n.image
                    n.image = bpy.data.images.load(str(root / "facial-hair" / name))
                    n.image.colorspace_settings.name = old.colorspace_settings.name
    mat = black_hair(False, damp)
    with np.load(root / "facial-hair/attachment.npz") as f:
        groups = [k[:-5] for k in f.files if k.endswith("_host")]
        for k in groups + (
            ["UpperLashes", "LowerLashes"] if "Eyelashes" in groups else []
        ):
            if k in scene.objects:
                scene.objects[k].hide_render = True
        draw_curves(f, groups, posed, rest, tri, mat)
    hair = ()
    if stage != "bare":
        chosen = {
            "artist": root / "artist/qualified.npz",
            "ridge": root / "ridge/qualified.npz",
            "ridge-probe": root / "ridge/evaluated.npz",
            "witness": root / "artist/evaluated.npz",
            "control": src / "artist/seated.npz",
        }[stage]
        scalp = black_hair(
            True, damp, ribbons=cfg.get("groom_profile") == "damp-ribbons"
        )
        with np.load(chosen) as f:
            hair = draw_curves(f, GROUPS[:-1] if scalp_groups is None else scalp_groups, posed, rest, tri, scalp)
        # Flag the hair softbox off the cheek and cut neck. The key and fill remain common.
        receivers = bpy.data.collections.new("Hair rim receivers")
        for name in sorted(hair):
            receivers.objects.link(scene.objects[name])
        rim = max(
            (
                o
                for o in scene.objects
                if o.type == "LIGHT" and o.data.name != "Posterior neck bounce"
            ),
            key=lambda o: o.name,
        )
        rim.light_linking.receiver_collection = receivers
        if measured:
            from mathutils import Vector

            # Long grazing reflections reveal separated locks without a broad
            # overhead stripe or any change to the cheek and neck lighting.
            for pos, energy in [((0.7, -1.95, 1.05), 69), ((-0.95, 1.6, 1.25), 56)]:
                light = bpy.data.lights.new("Grazing hair strip", "AREA")
                light.shape = "RECTANGLE"
                light.size = width * 1.48
                light.size_y = width * 0.31
                light.energy = energy * width**2
                obj = bpy.data.objects.new(light.name, light)
                scene.collection.objects.link(obj)
                direction = Vector(pos) * width
                obj.location = Vector(center) + direction
                obj.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
                obj.light_linking.receiver_collection = receivers
    if cfg.get("corneal_fill_watts"):
        from mathutils import Vector

        eyes = [
            o
            for o in scene.objects
            if o.get("riglogic_role") in ("eyeLeft", "eyeRight", "eyeshell", "eyeEdge")
        ]
        target = Vector(
            np.mean(
                [
                    np.load(floor / "poses/neutral.npz")[role].mean(0)
                    for role in ("eyeLeft", "eyeRight")
                ],
                axis=0,
            )
        )
        light = bpy.data.lights.new("Corneal window reflection", "AREA")
        light.shape = "RECTANGLE"
        light.size, light.size_y = 0.128, 0.080
        light.energy = cfg["corneal_fill_watts"]
        light.diffuse_factor = 0
        lamp = bpy.data.objects.new(light.name, light)
        scene.collection.objects.link(lamp)
        lamp.location = target + Vector((0.44, -0.11, 0.095))
        lamp.rotation_euler = (
            (target - lamp.location).to_track_quat("-Z", "Y").to_euler()
        )
        receivers = bpy.data.collections.new("Corneal reflection receivers")
        for obj in eyes:
            receivers.objects.link(obj)
        lamp.light_linking.receiver_collection = receivers
    registration = root / (camera_set or "studio-cameras.json")
    cams = json.loads(
        (
            registration
            if registration.exists() and not legacy_camera
            else src / "cage/carved/cameras.json"
        ).read_text()
    )
    dest = root / (destination or stage) / (pose if pose != "neutral" else "studio")
    dest.mkdir(parents=True, exist_ok=True)
    if isinstance(diagnose, dict):
        from ..metahuman.surface_components import render as isolate

        isolate(scene, head, cams[diagnose["view"]], diagnose["box"], dest)
        return
    from ..trials import fingerprint

    recipe = {
        "dna": cfg["dna_sha256"],
        "pose": pose,
        "eye_probe": eye_probe,
        "camera_set": registration.name,
        "facial_attachment": fingerprint(root / "facial-hair/attachment.npz"),
        "skin_albedo": fingerprint(
            appearance / "skin-albedo.png"
            if measured
            else root / "facial-hair/forehead-albedo.png"
        ),
        "shafts": fingerprint(chosen) if hair else None,
        "scalp_groups": list(GROUPS[:-1] if scalp_groups is None else scalp_groups) if hair else [],
        "samples": scene.cycles.samples,
        "filter_width": scene.cycles.filter_width,
        "exposure": scene.view_settings.exposure,
    }
    if measured:
        recipe["maps"] = {
            name: fingerprint(appearance / name)
            for name in (
                "eyeLeft.png",
                "eyeRight.png",
                "native-pores.png",
                "photo-roughness.png",
                "normal-registered.png",
            )
        }
        recipe["lights"] = {
            o.name: {"watts": o.data.energy, "size_m": o.data.size}
            for o in scene.objects
            if o.type == "LIGHT"
        }
    for view in views:
        camera(scene, cams[view])
        if crop is not None:
            x0, y0, x1, y1 = crop
            width, height = cams[view]["size"]
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError("Crop lies outside the native frame")
            scene.render.use_border = scene.render.use_crop_to_border = True
            scene.render.border_min_x, scene.render.border_max_x = (
                x0 / width,
                x1 / width,
            )
            scene.render.border_min_y, scene.render.border_max_y = (
                1 - y1 / height,
                1 - y0 / height,
            )
            scene.cycles.samples = 64
        if neck_probe is not None:
            scene.render.use_border = True
            scene.render.border_min_x, scene.render.border_max_x = 0.34, 0.72
            scene.render.border_min_y, scene.render.border_max_y = 0.01, 0.21
            scene.cycles.samples = 48
        if eye_probe:
            # Same seed, film, camera and native pixels for the two substrate passes.
            scene.render.use_border = True
            scene.render.border_min_x, scene.render.border_max_x = 0.31, 0.76
            scene.render.border_min_y, scene.render.border_max_y = 0.42, 0.55
        if cfg.get("groom_profile") == "damp-ribbons":
            mode = denoiser or cfg.get("denoiser", "raw")
            if mode not in ("raw", "optix"):
                raise ValueError("Choose raw or optix hair sampling")
            scene.cycles.use_denoising = mode == "optix"
            scene.cycles.denoiser = "OPTIX"
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            scene.cycles.filter_width = 0.75
            scene.cycles.samples = 384
            scene.cycles.adaptive_threshold = 0.003
        if sample_count is not None:
            if sample_count < 1:
                raise ValueError("Positive sample count required")
            scene.cycles.samples = sample_count
        if seed is not None:
            scene.cycles.seed = seed
        if preview:
            scene.render.resolution_percentage = 45
            scene.cycles.samples = 12
        scene.render.filepath = str(dest / (view + ".png"))
        bpy.ops.render.render(write_still=True)
        if hair and pose == "neutral" and neck_probe is None:
            hair_matte(scene, dest / (view + "-matte.png"), hair_objects=hair)
        (dest / (view + ".json")).write_text(
            json.dumps(
                {
                    **recipe,
                    "camera": cams[view],
                    "crop": crop,
                    "denoised": bool(scene.cycles.use_denoising),
                    "seed": scene.cycles.seed,
                    "filter_width": scene.cycles.filter_width,
                    "samples": scene.cycles.samples,
                },
                indent=2,
            ),
            encoding="utf8",
        )
    if diagnose:
        camera(scene, cams["front"])

        def shot(n):
            scene.render.filepath = str(dest / (n + ".png"))
            bpy.ops.render.render(write_still=True)

        skin.inputs["Normal"].links and tree.links.remove(
            skin.inputs["Normal"].links[0]
        )
        shot("flat-normal")
        out = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
        emit = tree.nodes.new("ShaderNodeEmission")
        tree.links.new(skin.inputs["Base Color"].links[0].from_socket, emit.inputs[0])
        tree.links.new(emit.outputs[0], out.inputs["Surface"])
        shot("pigment")


def render_samples(root):
    """Render a repeat, a denoised pair and a converged independent reference in Blender."""
    root = Path(root)
    box = json.loads((root / "case.json").read_text(encoding="utf8"))["denoise_crop"]
    for name, mode, sample_count, seed in (
        ("raw", "raw", 384, 0),
        ("optix", "optix", 384, 0),
        ("reference", "raw", 1152, 3),
        ("repeat", "raw", 384, 0),
    ):
        render(
            root,
            ["back"],
            stage="ridge",
            destination="denoise-" + name,
            denoiser=mode,
            crop=tuple(box),
            sample_count=sample_count,
            seed=seed,
        )
