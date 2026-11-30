"""Blender-native serialization and matched-camera capture."""

import json
from pathlib import Path
import numpy as np


def save_topology(root, performer=None):
    from .calibration import NativePerformer, tessellate

    root = Path(root)
    if performer is None:
        performer = NativePerformer(
            json.loads((root / "pass.json").read_text())["bindings"],
            root / "veteran_head.dna",
            root,
        )
    np.savez(
        root / "pose-topology.npz",
        **{
            k: tessellate(s.rest, np.asarray(s.faces, dtype=object))[0]
            for k, s in performer.parts.items()
            if k in ("eyeshell", "eyeLeft", "eyeRight")
        },
    )


def serialize(root, floor):
    from mathutils.kdtree import KDTree
    from .calibration import NativePerformer
    from .dna_bake import write_native
    from ..strand_binding import unit

    root, floor = Path(root), Path(floor)
    p = NativePerformer(
        json.loads((root / "pass.json").read_text())["bindings"],
        floor / "veteran_head.dna",
        root,
    )
    reader = p.rt.reader
    save_topology(root, p)
    diff = np.load(root / "photo-fit.npz")["delta"]
    head = p.rest["head"]
    tree = KDTree(len(head))
    native = {}
    for i, point in enumerate(head):
        tree.insert(point, i)
    tree.balance()

    def query(points):
        found = [tree.find(p) for p in points]
        return np.array([v[2] for v in found]), np.array(
            [v[1] for v in found], dtype=int
        )

    for i in reader.getMeshIndicesForLOD(0):
        name = reader.getMeshName(i).split("_")[0]
        surface = p.parts[name]
        if name == "head":
            change = diff
        elif name in ("eyelashes", "cartilage", "eyeEdge"):
            dist, near = query(p.rest[name])
            change = diff[near] * np.exp(-0.5 * (dist / 0.004) ** 2)[:, None]
        else:
            continue
        native[i] = surface.rest + change @ np.linalg.inv(p.basis)
    tmp = root / "photo-fit.pending.dna"
    write_native(tmp, reader, native, p.rt.neutral[:, :3], [], {})
    tmp.replace(root / "veteran_head.dna")
    surface = root / "lookdev/surface.npz"
    with np.load(floor / "lookdev/surface.npz") as g:
        data = dict(g)
    data["xyz"] = data["xyz"] + diff
    a, b, c = data["xyz"][data["triangles"]].transpose(1, 0, 2)
    n = np.zeros_like(data["xyz"])
    for ids in data["triangles"].T:
        np.add.at(n, ids, np.cross(b - a, c - a))
    data["normals"] = unit(n)
    np.savez(surface, **data)
    with np.load(floor / "scan-landmarks.npz") as g:
        curves = {}
        for k in g:
            x = g[k]
            flat = x.reshape(-1, 3)
            dist, ids = query(flat)
            curves[k] = (
                flat + diff[ids] * np.exp(-0.5 * (dist / 0.005) ** 2)[:, None]
            ).reshape(x.shape)
    np.savez(root / "scan-landmarks.npz", **curves)


def portraits(
    root,
    groom,
    light="overcast",
    destination="portraits",
    *,
    labels=None,
    appearance=None,
    calibration_gain=1.0,
    cameras=None,
    samples=64,
    facial_fibers=True,
    scalp_fibers=True,
    denoise=True,
    scalp_pigment_control=None,
    scalp_underlay=None,
    resolution=1254,
):
    import bpy
    from ..hair_author.photography import calibrated_fibers, hair_matte
    from ..hair_author.scan_photography import camera, scalp_shadow
    from ..strand_binding import GROUPS, transport
    from .scan_portraits import build, lights, camera_frame

    root, groom = Path(root), Path(groom)
    cams = json.loads(
        (Path(cameras) if cameras else groom / "portrait-cameras.json").read_text()
    )
    locks = json.loads((groom / "locks.json").read_text())["locks"]
    look = json.loads((groom / "appearance-calibration.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    apply = build(root, appearance=appearance)
    scene = lights(*camera_frame(root), light, resolution, samples)
    scene.cycles.use_denoising = denoise
    scene.camera.data.type = "ORTHO"
    scene.cycles_curves.shape = "THICK_LINEAR"
    scene.cycles.seed = 2087
    dst = root / destination / light
    dst.mkdir(parents=True, exist_ok=True)
    head = next(o for o in scene.objects if o.get("riglogic_role") == "head")
    unfold = None
    if not appearance and (root / "lookdev" / "photo-transfer.json").is_file():
        optical = root / "lookdev/cornea-window.json"
        if light == "overcast" and optical.is_file():
            from mathutils import Vector

            spec = json.loads(optical.read_text())
            card = bpy.data.objects["Window reflection"]
            eye_center = np.vstack(
                [
                    np.load(root / "poses/neutral.npz")[k]
                    for k in ("eyeLeft", "eyeRight")
                ]
            ).mean(0)
            direction = Vector(spec["direction"])
            distance = camera_frame(root)[1] * 2
            card.location = Vector(eye_center) + direction * distance
            card.rotation_euler = (-direction).to_track_quat("Z", "Y").to_euler()
            card.scale = (*[s * distance for s in spec["angular_span"]], 1)
            emission = next(
                n
                for n in card.data.materials[0].node_tree.nodes
                if n.type == "EMISSION"
            )
            emission.inputs["Strength"].default_value = spec["radiance"]
        for globe in (
            o
            for o in scene.objects
            if o.get("riglogic_role") in ("eyeLeft", "eyeRight")
        ):
            # The transparent corneal shell already supplies Fresnel reflection.
            # A second coated iris fills the pupil and limbus with the studio grey.
            iris = next(
                n
                for n in globe.data.materials[0].node_tree.nodes
                if n.type == "BSDF_PRINCIPLED"
            )
            iris.inputs["Specular IOR Level"].default_value = 0
            iris.inputs["Coat Weight"].default_value = 0
        tree = head.data.materials[0].node_tree
        if (root / "lookdev/lid-unfolded.png").exists():
            with np.load(root / "poses/neutral.npz") as neutral:
                centers = np.stack(
                    [neutral[k].mean(0) for k in ("eyeLeft", "eyeRight")]
                )
                sides = np.linalg.norm(
                    neutral["head"][:, None] - centers, axis=2
                ).argmin(1)
            attr = head.data.attributes.new("Native lid unfold", "FLOAT", "POINT")
            control = tree.nodes.new("ShaderNodeAttribute")
            control.attribute_name = attr.name
            direct = next(
                n
                for n in tree.nodes
                if n.type == "TEX_IMAGE"
                and Path(n.image.filepath).name == "skin-albedo.png"
            )
            closed = tree.nodes.new("ShaderNodeTexImage")
            closed.image = bpy.data.images.load(
                str(root / "lookdev/lid-unfolded.png"), check_existing=True
            )
            base = direct.outputs["Color"]
            downstream = [link.to_socket for link in base.links]
            blend = tree.nodes.new("ShaderNodeMixRGB")
            tree.links.new(control.outputs["Fac"], blend.inputs[0])
            tree.links.new(base, blend.inputs[1])
            tree.links.new(closed.outputs["Color"], blend.inputs[2])
            for socket in downstream:
                tree.links.new(blend.outputs[0], socket)
            native_weights = json.loads((root / "poses/native.json").read_text())[
                "poses"
            ]

            def unfold(label):
                values = np.asarray(native_weights[label]["eye_blink_lr"], "f4").clip(
                    0, 1
                )
                attr.data.foreach_set("value", values[sides])
                head.data.update()

        underlay = Path(scalp_underlay) if scalp_underlay else groom / "scalp-lookdev"
        if (underlay / "underlay.json").is_file():
            for node in tree.nodes:
                if node.type == "TEX_IMAGE" and node.image:
                    name = Path(node.image.filepath).name
                    if name in ("skin-albedo.png", "lid-unfolded.png"):
                        node.image = bpy.data.images.load(
                            str(underlay / name), check_existing=True
                        )
        shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
        bump = tree.nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 1.0
        bump.inputs["Strength"].default_value = 1.0
        height = tree.nodes.new("ShaderNodeTexImage")
        height.image = bpy.data.images.load(
            str(
                (
                    underlay
                    if (underlay / "underlay.json").is_file()
                    else root / "lookdev"
                )
                / "photo-height-m.exr"
            ),
            check_existing=True,
        )
        height.image.colorspace_settings.name = "Non-Color"
        tree.links.new(height.outputs["Color"], bump.inputs["Height"])
        tree.links.new(
            shader.inputs["Normal"].links[0].from_socket, bump.inputs["Normal"]
        )
        tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    else:
        scalp_shadow(head, groom / "root-shadow.png")
    if calibration_gain != 1:
        tree = head.data.materials[0].node_tree
        base = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED").inputs[
            "Base Color"
        ]
        gain = tree.nodes.new("ShaderNodeVectorMath")
        gain.operation = "SCALE"
        gain.inputs["Scale"].default_value = calibration_gain
        tree.links.new(base.links[0].from_socket, gain.inputs[0])
        tree.links.new(gain.outputs[0], base)
    pose_names = ("head-turn-35", "speech", "blink", "jaw-open")
    labels = labels or [
        "front",
        "left-profile",
        "right-profile",
        "three-quarter",
        "front-right",
        "back",
    ]
    with (
        np.load(groom / "geometry.npz") as geometry,
        np.load(groom / "bound.npz") as bundle,
    ):
        scalp = bundle
        if scalp_pigment_control == "as-grown":
            with (
                np.load(groom / "fiber-metadata.npz") as uncalibrated,
                np.load(groom / "native-admission.npz") as admitted,
            ):
                scalp = dict(bundle)
                for name in GROUPS:
                    key = name + "_pigment"
                    scalp[key] = uncalibrated[key][admitted[name]]
                    if scalp[key].shape != bundle[key].shape:
                        raise ValueError("Pigment control differs from admitted follicles")
        elif scalp_pigment_control is not None:
            if not 0 < scalp_pigment_control <= 100:
                raise ValueError("Expected a positive optical calibration gain")
            scalp = dict(bundle)
            for name in GROUPS:
                scalp[name + "_pigment"] = np.full_like(
                    scalp[name + "_pigment"], scalp_pigment_control
                )
        fibers = calibrated_fibers(scalp, look)
        if not scalp_fibers:
            for obj in fibers.values():
                obj.hide_render = True
        rest, tri = geometry["xyz"], geometry["triangles"]
        previous = None
        face = None
        if (
            not appearance
            and facial_fibers
            and (root / "facial-hair" / "attachment.npz").is_file()
        ):
            from .photo_fibers_native import FaceFibers

            face = FaceFibers(root, tri)
        for view in labels:
            label = view if view in pose_names else "neutral"
            if previous != label:
                apply(label)
                if unfold:
                    unfold(label)
                with np.load(root / "poses" / (label + ".npz")) as pose:
                    for name in GROUPS:
                        line = transport(
                            bundle[name],
                            bundle[name + "_host"],
                            bundle[name + "_bind"],
                            rest,
                            pose["head"],
                            tri,
                        )
                        fibers[name].data.position_data.foreach_set(
                            "vector", line.astype("f4").ravel()
                        )
                        fibers[name].data.update_tag()
                    if face:
                        face.pose(pose["head"])
                previous = label
            camera(scene, "front" if view in pose_names else view, cams, locks)
            scene.render.filepath = str(dst / (view + ".png"))
            bpy.ops.render.render(write_still=True)
            if view not in pose_names:
                # Facial fibers occlude scalp hair like the rest of the head.
                hair_matte(scene, dst / (view + "-alpha.png"))
