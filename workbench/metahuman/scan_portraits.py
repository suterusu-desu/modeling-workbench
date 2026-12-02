"""Render registered native poses under a common overcast or raking light rig."""

import json
import os
from pathlib import Path

import numpy as np


VIEWS = {
    "front": 0,
    "three-quarter": 45,
    "left-profile": 90,
    "right-profile": -90,
    "back": 180,
}


def point_attribute(obj, name, values):
    attr = obj.data.attributes.get(name)
    if attr is None:
        attr = obj.data.attributes.new(name, "FLOAT", "POINT")
    attr.data.foreach_set("value", np.asarray(values, "f4"))


def shade_ocular_lining(obj, surface, neutral, measured):
    from .lookdev import make_material
    from .scan_clearance import socket_chart
    from .groom import smooth

    mat, shader = make_material("Wet conjunctiva")
    shader.inputs["Roughness"].default_value = 0.29
    shader.inputs["Coat Weight"].default_value = 0.30
    shader.inputs["Coat Roughness"].default_value = 0.07
    tree = mat.node_tree
    mix = tree.nodes.new("ShaderNodeMixRGB")
    for socket, key in zip((1, 2), ("canthus", "sclera"), strict=True):
        srgb = np.asarray(measured[key]) / 255
        linear = np.where(srgb < 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        mix.inputs[socket].default_value = (*linear, 1)
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Ocular lining blend"
    tree.links.new(attr.outputs["Fac"], mix.inputs[0])
    tree.links.new(mix.outputs[0], shader.inputs["Base Color"])
    obj.data.materials.append(mat)
    slot = len(obj.data.materials) - 1
    weight = np.zeros(len(neutral["head"]))
    for role in ("eyeLeft", "eyeRight"):
        _, verts, ids, _ = socket_chart(surface, neutral["head"], neutral[role])
        members = set(verts[ids].tolist())
        for poly in obj.data.polygons:
            if members.issuperset(poly.vertices):
                poly.material_index = slot
        eye = neutral[role]
        center = (eye.max(0) + eye.min(0)) / 2
        radius = np.ptp(eye[:, 1]) / 2
        distance = np.linalg.norm(neutral["head"][verts[ids]] - center, axis=1)
        weight[verts[ids]] = smooth((radius + 0.002 - distance) / 0.002)
    point_attribute(obj, attr.attribute_name, weight)


def camera_frame(root):
    # Kept independent of host-only photographic processing inside Blender.
    height = json.loads((root / "input/export.json").read_text())["height_m"]
    width = height / 0.74
    return np.array([0.0, 0.0, 0.5 * height - 0.06 * width]), width


def lights(center, width, kind, resolution, samples):
    import bpy
    from mathutils import Vector
    from .conform import studio
    from ..strand_studio import local_cycles_device

    scene = studio(center, width, resolution, samples)
    for obj in list(scene.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    bg.inputs["Strength"].default_value = 0.83 if kind == "overcast" else 0.12
    if kind == "overcast":
        # Broad diffuse fill with black studio flags outside the softboxes.
        # The eye reflects a discrete window instead of an all-white hemisphere.
        tree = scene.world.node_tree
        rays = tree.nodes.new("ShaderNodeLightPath")
        value = tree.nodes.new("ShaderNodeMath")
        value.operation = "MULTIPLY_ADD"
        tree.links.new(rays.outputs["Is Glossy Ray"], value.inputs[0])
        value.inputs[1].default_value = -0.69
        value.inputs[2].default_value = 0.83
        tree.links.new(value.outputs[0], bg.inputs["Strength"])
    light_specs = (
        [((0, 0, 2), 3.5, 18)]
        if kind == "overcast"
        else [
            ((1.3, -2.5, 1.3), 1.1, 160),
            ((1.8, 1.3, 0.2), 2.4, 24),
            ((-1.3, 1.5, 0.8), 0.82, 90),
        ]
    )
    for direction, scale, power in light_specs:
        data = bpy.data.lights.new("Portrait softbox", "AREA")
        data.shape = "DISK"
        data.size = scale * width
        data.energy = power * width**2
        obj = bpy.data.objects.new(data.name, data)
        scene.collection.objects.link(obj)
        pos = Vector(direction) * width
        obj.location = Vector(center) + pos
        obj.rotation_euler = (-pos).to_track_quat("-Z", "Y").to_euler()
    if kind == "overcast":
        # A studio reflection card must appear in the cornea without adding
        # a second frontal key to the dry skin or changing the photo exposure.
        bpy.ops.mesh.primitive_plane_add(size=1)
        obj = bpy.context.object
        obj.name = "Window reflection"
        obj.scale = (width * 0.42, width * 0.28, 1)
        delta = Vector((2.0, -0.8, 0.5)) * width
        obj.location = Vector(center) + delta
        obj.rotation_euler = (-delta).to_track_quat("Z", "Y").to_euler()
        for ray in ("camera", "diffuse", "shadow", "volume_scatter", "transmission"):
            setattr(obj, "visible_" + ray, False)
        window = bpy.data.materials.new("Reflected portrait window")
        window.use_nodes = True
        window.cycles.emission_sampling = "NONE"
        emit = window.node_tree.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 45
        window.node_tree.links.new(
            emit.outputs[0], window.node_tree.nodes["Material Output"].inputs[0]
        )
        obj.data.materials.append(window)
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.use_denoising = True
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.8 if kind == "raking" else 0
    # Transparent film is composited over an identical solid #CCC after exposure.
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    devices = local_cycles_device(scene)
    if devices == ["CPU"] and os.environ.get("WORKBENCH_CYCLES_DEVICE") != "cpu":
        raise RuntimeError("The review requires an OptiX renderer")
    return scene


def build(root, *, apply_gain=True, appearance=None, native_fibers=True):
    import bpy
    from mathutils.bvhtree import BVHTree
    from .runtime import Runtime, Surface
    from .smoke import _mesh
    from .wrinkles import skin_graph
    from .lookdev import make_material, optics, textures, seat_eye_film
    from .groom import smooth

    lookdev = Path(appearance) if appearance else root / "lookdev"
    cfg = json.loads((root / "pass.json").read_text())
    rt = Runtime(cfg["bindings"], root / "veteran_head.dna")
    dcc = next((root / "ue-dcc-export").glob("*/head.dna")).parent
    tex = textures(dcc)
    names = json.loads((root / "poses/native.json").read_text())["maps"]
    neutral = np.load(root / "poses/neutral.npz")
    closed = np.load(root / "poses/blink.npz")
    curves = np.load(root / "scan-landmarks.npz")
    xyz = neutral["head"]
    meshes = {}
    for i in rt.reader.getMeshIndicesForLOD(0):
        s = Surface(rt.reader, i)
        role = s.name.split("_")[0]
        obj = _mesh(s, rt, root / "lookdev")
        obj["riglogic_role"] = role
        meshes[role] = obj
        obj.hide_render = False
        obj.data.vertices.foreach_set("co", neutral[role].astype("f4").ravel())
        obj.data.update()
        if role == "head":
            mat, shader = make_material("Registered physical skin")
            weights = skin_graph(
                mat,
                Path(cfg.get("wrinkle_graph_dir", Path(cfg["floor"]) / "lookdev/ue-graphs")),
                tex,
                names,
                reprojected=lookdev,
                use_hair_mask=False,
                concept_albedo=lookdev / "skin-albedo.png",
                physical_detail=lookdev,
            )
            tree = mat.node_tree
            gain = lookdev / "overcast-gain.json"
            if gain.is_file() and apply_gain:
                old = shader.inputs["Base Color"].links[0].from_socket
                node = tree.nodes.new("ShaderNodeVectorMath")
                node.operation = "MULTIPLY"
                tree.links.new(old, node.inputs[0])
                node.inputs[1].default_value = json.loads(gain.read_text())[
                    "linear_rgb"
                ]
                tree.links.new(node.outputs[0], shader.inputs["Base Color"])
            # Stop at the scanned bare neck. The scalar is bound to resting
            # vertices so the same cut deforms with the neck in every pose.
            point_attribute(obj, "Capture height", xyz[:, 2])
            neck = json.loads((root / "lookdev/scan-pbr.json").read_text())["neck_z_m"]
            # The native DCC face maps include a saturated coverage border
            # inside the captured low neck. The scan supplies that bare skin.
            point_attribute(
                obj, "Native facial detail", smooth((xyz[:, 2] - neck - 0.014) / 0.010)
            )
            if cfg.get("reference_pack"):
                # Selected-to-active tangent normals at the scan cut encode the
                # end of the donor, where the receiver's anatomical neck continues.
                normal_map = shader.inputs["Normal"].links[0].from_node
                collar = tree.nodes.new("ShaderNodeAttribute")
                collar.attribute_name = "Neck normal coverage"
                point_attribute(
                    obj,
                    collar.attribute_name,
                    smooth((xyz[:, 2] - neck - 0.023) / 0.021),
                )
                tree.links.new(collar.outputs["Fac"], normal_map.inputs["Strength"])
            attr = tree.nodes.new("ShaderNodeAttribute")
            attr.attribute_name = "Capture height"
            gate = tree.nodes.new("ShaderNodeMath")
            gate.operation = "GREATER_THAN"
            gate.inputs[1].default_value = neck
            tree.links.new(attr.outputs["Fac"], gate.inputs[0])
            tree.links.new(gate.outputs[0], shader.inputs["Alpha"])
            head_tree = BVHTree.FromPolygons(xyz.tolist(), [list(f) for f in s.faces])
            visible = np.zeros(len(xyz), bool)
            for angle in (0, 45, -45, 90, -90, 180):
                a = np.deg2rad(angle)
                direction = np.array([np.cos(a), np.sin(a), 0])
                for j in np.flatnonzero(~visible):
                    hit = head_tree.ray_cast(xyz[j] + direction * 0.5, -direction)[0]
                    visible[j] = (
                        hit is not None
                        and np.linalg.norm(np.asarray(hit) - xyz[j]) < 0.00020
                    )
            travel = np.linalg.norm(closed["head"] - xyz, axis=1)
            coverage = np.ones(len(xyz))
            for eye in ("eyeLeft", "eyeRight"):
                c = neutral[eye].mean(0)
                r = np.ptp(neutral[eye][:, 1]) / 2
                coverage -= (
                    ~visible
                    * smooth((2 - np.linalg.norm(xyz - c, axis=1) / r) / 0.45)
                    * smooth((travel / r - 0.04) / 0.16)
                )
            lip = np.median(
                np.concatenate(
                    [
                        curves[k]
                        for k in curves.files
                        if k.startswith("crv_lip_") and "inner" in k
                    ]
                ),
                axis=0,
            )
            lining = (
                (~visible)
                * smooth((0.036 - abs(xyz[:, 1] - lip[1])) / 0.008)
                * smooth((0.015 - abs(xyz[:, 2] - lip[2])) / 0.005)
            )
            coverage = np.clip(coverage * (1 - lining), 0, 1)
            point_attribute(obj, "Donor skin coverage", 1 - lining)
            lid_curves = np.concatenate(
                [curves[k] for k in curves.files if k.startswith("crv_eyelid_")]
            )
            from mathutils.kdtree import KDTree

            lid_tree = KDTree(len(lid_curves))
            for j, point in enumerate(lid_curves):
                lid_tree.insert(point, j)
            lid_tree.balance()
            rim_distance = np.array([lid_tree.find(point)[2] for point in xyz])
            point_attribute(
                obj,
                "Donor normal coverage",
                coverage * smooth((rim_distance - 0.002) / 0.0035),
            )
        elif role == "cartilage":
            corners = np.vstack(
                [curves["pt_eye_corner_inner_" + s] for s in ("l", "r")]
            )
            dist = np.min(
                np.linalg.norm(neutral[role][:, None] - corners, axis=2), axis=1
            )
            point_attribute(obj, "Medial canthus", smooth((0.0055 - dist) / 0.0025))
            mat = optics(role, tex, physical=True)
        else:
            iris = (
                lookdev / (role + ".png") if role in ("eyeLeft", "eyeRight") else None
            )
            mat = optics(role, tex, iris, physical=True)
        obj.data.materials.append(mat)
        if role == "head" and (lookdev / "ocular-lining.json").is_file():
            shade_ocular_lining(
                obj,
                s,
                neutral,
                json.loads((lookdev / "ocular-lining.json").read_text()),
            )
    seat_eye_film(meshes["eyeshell"], neutral, physical=True)
    fibers = None
    if native_fibers and cfg.get("facial_attachment"):
        from .photo_fibers_native import FaceFibers

        with np.load(root / "lookdev/surface.npz") as skin:
            fibers = FaceFibers(root, skin["triangles"])

    def pose(label):
        with np.load(root / "poses" / (label + ".npz")) as data:
            for role, obj in meshes.items():
                obj.data.vertices.foreach_set("co", data[role].astype("f4").ravel())
                obj.data.update()
            for name, value in zip(names, data["weights"], strict=True):
                weights[name].default_value = float(value)
            if fibers is not None:
                fibers.pose(data["head"])
        bpy.context.view_layer.update()

    return pose


def render(root, light, mode="full"):
    import bpy
    from .conform import view
    from .scan_fit import scan_object
    from .lookdev import run

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    center, width = camera_frame(root)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if mode == "cage":
        scan_object(root)
        apply = lambda label: None
    elif mode == "v1":
        floor = Path(cfg["floor"])
        run(
            cfg["bindings"],
            floor / "veteran_head.dna",
            floor,
            None,
            mode="canonical-scene",
            appearance=floor / "appearance",
        )
        # Use crown/chin scale and scan-world axis convention across both captures.
        exp = json.loads((floor / "input/export.json").read_text())
        height = exp["target_cm"] * 0.01
        center = np.array([0.0, 0.0, height * 0.5 - 0.06 * height / 0.74])
        width = height / 0.74
        apply = lambda label: None
    else:
        apply = build(root, apply_gain=mode != "probe")
    scene = lights(center, width, light, 1024, 40 if mode != "probe" else 12)
    base = root / "renders" / mode / light

    def save(label, view_name, target, span, angle, size):
        folder = base / label
        folder.mkdir(parents=True, exist_ok=True)
        scene.render.resolution_x = scene.render.resolution_y = size
        scene.camera.data.ortho_scale = span
        view(scene, target, span, angle)
        scene.render.filepath = str(folder / (view_name + ".png"))
        bpy.ops.render.render(write_still=True)

    apply("neutral")
    views = dict(VIEWS)
    views.update(cfg.get("additional_portrait_yaws", {}))
    for name, angle in views.items():
        if mode == "probe" and name != "front":
            continue
        save("neutral", name, center, width, angle, 640 if mode == "probe" else 1024)
    if mode in ("cage", "v1"):
        return
    curves = np.load(root / "scan-landmarks.npz")
    eye = curves["crv_iris_l"].mean(0)
    other = curves["crv_iris_r"].mean(0)
    lips = curves["pt_lip_upper_inner_m"][0]
    ear = curves["crv_ear_inner_helix_l"].mean(0)
    tip = curves["crv_nostril_l"].mean(0)
    macros = {
        "eyes": (eye, 0.052, 0),
        "forehead": ((eye + other) / 2 + [0, 0, 0.044], 0.078, 0),
        "cheek": ((tip + eye) / 2 + [0, 0.012, -0.006], 0.062, 25),
        "lips": (lips, 0.082, 0),
        **(
            {"jaw": (lips + [0, 0, -0.014], 0.10, 25)}
            if cfg.get("facial_attachment")
            else {}
        ),
        "ear": (ear, 0.096, 90),
    }
    if mode == "probe":
        save("macros", "eyes", eye, 0.052, 0, 512)
        apply("blink")
        save("blink", "detail", eye, 0.052, 0, 512)
        return
    for name, (target, span, angle) in macros.items():
        save("macros", name, target, span, angle, 512)
    if light == "overcast":
        for label in ("blink", "jaw-open", "speech", "head-turn-35"):
            apply(label)
            save(label, "front", center, width, 0, 1024)
            if label in ("blink", "speech"):
                target, span, angle = macros["eyes" if label == "blink" else "lips"]
                save(label, "detail", target, span, angle, 512)
