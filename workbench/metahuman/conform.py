"""Static FBX inputs for landmark fitting, in centimeters with anatomical forward +X."""

import json
import math
from pathlib import Path

import numpy as np


def prepare_maps(guide, neutral_maps, optical_dirs, output):
    """Copy original compressed scan images and pad only unobserved optical texels."""
    import shutil

    from PIL import Image
    from scipy.ndimage import distance_transform_edt

    from ..shape_rig import read_glb

    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    doc, blob = read_glb(guide["path"])
    node = next(n for n in doc["nodes"] if n.get("name") == guide["mesh"])
    (primitive,) = doc["meshes"][node["mesh"]]["primitives"]
    material = doc["materials"][primitive["material"]]
    for role, reference in (
        ("albedo", material["pbrMetallicRoughness"]["baseColorTexture"]),
        ("normal", material["normalTexture"]),
    ):
        image = doc["images"][doc["textures"][reference["index"]]["source"]]
        view = doc["bufferViews"][image["bufferView"]]
        suffix = {"image/jpeg": ".jpg", "image/png": ".png"}[image["mimeType"]]
        start = view.get("byteOffset", 0)
        (output / ("source-" + role + suffix)).write_bytes(
            blob[start : start + view["byteLength"]]
        )
        shutil.copyfile(
            Path(neutral_maps) / (role + ".png"), output / ("clean-" + role + ".png")
        )
    from io import BytesIO

    ref = material["pbrMetallicRoughness"]["metallicRoughnessTexture"]
    packed = doc["images"][doc["textures"][ref["index"]]["source"]]
    view = doc["bufferViews"][packed["bufferView"]]
    start = view.get("byteOffset", 0)
    source_mr = BytesIO(blob[start : start + view["byteLength"]])
    for label, path in (
        ("source", source_mr),
        ("clean", Path(neutral_maps) / "metallic-roughness.png"),
    ):
        with Image.open(path) as image:
            for channel, role in (("G", "roughness"), ("B", "metallic")):
                image.getchannel(channel).save(output / f"{label}-{role}.png")
    for side, folder in optical_dirs.items():
        with Image.open(Path(folder) / "color.png") as image:
            rgba = np.array(image.convert("RGBA"))
        missing = rgba[:, :, 3] == 0
        if missing.all():
            raise ValueError("Empty optical footprint")
        nearest = distance_transform_edt(
            missing, return_distances=False, return_indices=True
        )
        Image.fromarray(rgba[tuple(nearest)][:, :, :3]).save(output / f"eye-{side}.png")


def material(name, color, normal=None, roughness=None, metallic=None):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    shader = tree.nodes.get("Principled BSDF")
    for role, path in (
        ("Base Color", color),
        ("Normal", normal),
        ("Roughness", roughness),
        ("Metallic", metallic),
    ):
        if path is None:
            continue
        texture = tree.nodes.new("ShaderNodeTexImage")
        texture.image = bpy.data.images.load(str(path), check_existing=True)
        target = shader.inputs[role]
        if role != "Base Color":
            texture.image.colorspace_settings.name = "Non-Color"
        if role == "Normal":
            bump = tree.nodes.new("ShaderNodeNormalMap")
            tree.links.new(bump.outputs[0], target)
            target = bump.inputs["Color"]
        tree.links.new(texture.outputs["Color"], target)
    return mat


def export_pair(scene, fit, optical_dirs, out, prefix, head_cm=24.0):
    import bpy
    from mathutils import Matrix, Vector

    from ..face_fit import points
    from ..mesh_io import registered_scan

    out = Path(out)
    maps = out / "textures"
    options = json.loads(Path(fit).read_text())
    guide = options["source_skin"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    original = registered_scan(guide)
    xyz = points(original)
    chin = Vector(options["landmarks"]["8"])
    crown = float(xyz[:, 2].max())
    factor = head_cm / (100 * (crown - chin.z))
    origin = Vector((chin.x, guide["translation"][1], chin.z))
    frame = (
        Matrix.Rotation(math.pi / 2, 4, "Z")
        @ Matrix.Scale(factor, 4)
        @ Matrix.Translation(-origin)
    )

    def skin(label, baked_normal=None):
        return material(
            label.title() + " Skin",
            next(maps.glob(label + "-albedo.*")),
            baked_normal or next(maps.glob(label + "-normal.*")),
            maps / (label + "-roughness.png"),
            maps / (label + "-metallic.png"),
        )

    original.data.materials.clear()
    raw_skin = skin("source")
    original.data.materials.append(raw_skin)
    ocular = raw_skin.copy()
    ocular.name = "Exposed ocular surface"
    original.data.materials.append(ocular)
    # Use measured aperture and anterior depth. This preserves the source triangle order and UVs.
    polygon_count = len(original.data.polygons)
    centers = np.empty((polygon_count, 3), "f4")
    original.data.polygons.foreach_get("center", centers.ravel())
    world = np.asarray(original.matrix_world)
    centers = centers @ world[:3, :3].T + world[:3, 3]
    slots = np.zeros(polygon_count, "i4")
    for folder in optical_dirs.values():
        with np.load(Path(folder) / "surface.npz") as chart:
            center, radius, mask = (
                chart["center"],
                float(chart["radius"]),
                chart["mask"],
            )
            uv = (centers[:, [0, 2]] - center[[0, 2]]) / (2 * radius) + 0.5
            row = np.floor((1 - uv[:, 1]) * mask.shape[0]).astype(int)
            col = np.floor(uv[:, 0] * mask.shape[1]).astype(int)
            valid = (row >= 0) & (row < len(mask)) & (col >= 0) & (col < mask.shape[1])
            valid &= centers[:, 1] < center[1]
            ids = np.flatnonzero(valid)
            hits = ids[mask[row[ids], col[ids]]]
            if not len(hits):
                raise ValueError("No scan triangles in measured eye aperture")
            slots[hits] = 1
    original.data.polygons.foreach_set("material_index", slots)
    original.name = "Scanned head"
    report = {
        "blender": bpy.app.version_string,
        "target_cm": head_cm,
        "chin": list(chin),
        "crown_z": crown,
        "registered_to_meters": factor,
        "frame": [list(row) for row in frame],
        "source": guide["path"],
        "neutral_scene": str(scene),
        "candidates": {},
    }

    def export(objects, label):
        bpy.ops.object.select_all(action="DESELECT")
        counts = {}
        for obj in objects:
            obj.data.transform(Matrix.Scale(100.0, 4) @ frame @ obj.matrix_world)
            obj.parent = None
            obj.matrix_world = Matrix.Identity(4)
            obj.hide_set(False)
            obj.select_set(True)
            counts[obj.name] = len(obj.data.polygons)
        bpy.context.view_layer.objects.active = objects[0]
        bpy.context.scene.unit_settings.system = "METRIC"
        bpy.context.scene.unit_settings.scale_length = 0.01
        path = out / f"{prefix}-{label}-ue.fbx"
        bpy.ops.export_scene.fbx(
            filepath=str(path),
            use_selection=True,
            object_types={"MESH"},
            axis_forward="Y",
            axis_up="Z",
            apply_scale_options="FBX_SCALE_UNITS",
            bake_anim=False,
            mesh_smooth_type="FACE",
            path_mode="COPY",
            embed_textures=True,
        )
        report["candidates"][label] = {"path": str(path), "polygon_counts": counts}

    export([original], "bare-head")
    bpy.ops.wm.open_mainfile(filepath=str(scene), load_ui=False, use_scripts=False)
    carrier = bpy.data.objects["Wrapped skin"]
    carrier.data.shape_keys.key_blocks["Registered closed lids"].value = 0
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    copies = []
    for name in ("Detailed ICT skin", "Globe.L", "Globe.R"):
        obj = bpy.data.objects[name]
        evaluated = obj.evaluated_get(graph)
        mesh = bpy.data.meshes.new_from_object(
            evaluated, preserve_all_data_layers=True, depsgraph=graph
        )
        static = bpy.data.objects.new(name + " static", mesh)
        bpy.context.scene.collection.objects.link(static)
        static.matrix_world = evaluated.matrix_world.copy()
        if name.startswith("Globe"):
            mesh.materials.clear()
            side = name.split(".")[-1]
            for uv in list(mesh.uv_layers):
                if uv.name != "Measured optical surface":
                    mesh.uv_layers.remove(uv)
            if len(mesh.uv_layers) != 1:
                raise ValueError("Missing optical UV")
            mat = material("Ocular " + side, maps / f"eye-{side}.png")
        else:
            evaluated_normal = maps / "clean-evaluated-tangent.png"
            bake_native_normal(static, evaluated_normal, 4096)
            mesh.materials.clear()
            mat = skin("clean", evaluated_normal)
        mesh.materials.append(mat)
        mesh.polygons.foreach_set("material_index", np.zeros(len(mesh.polygons), "i4"))
        copies.append(static)
    export(copies, "clean-skin")
    (out / "export.json").write_text(json.dumps(report, indent=2))


def bake_native_normal(obj, output, size):
    """Preserve effective source shading when its tangent binding is not portable."""
    import bpy

    from ..face_fit import activate

    image = bpy.data.images.new(
        "Evaluated neutral tangent normal", size, size, alpha=False
    )
    image.colorspace_settings.name = "Non-Color"
    material = obj.data.materials[0].copy()
    obj.data.materials[0] = material
    nodes = material.node_tree.nodes
    destination = nodes.new("ShaderNodeTexImage")
    destination.image = image
    nodes.active = destination
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    activate(obj)
    bpy.ops.object.bake(
        type="NORMAL",
        normal_space="TANGENT",
        uv_layer=obj.data.uv_layers.active.name,
        use_selected_to_active=False,
        margin=12,
    )
    image.filepath_raw = str(output)
    image.file_format = "PNG"
    image.save()


def studio(center, width, resolution=512, samples=12):
    import bpy
    from mathutils import Vector

    from ..blender import studio_lighting

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.seed = 0
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.world = bpy.data.worlds.new("Verification environment")
    scene.world.use_nodes = True
    target = Vector(center)
    studio_lighting(scene, [target, target + Vector((0, 0, width))], target)
    # The workbench softboxes are authored for a head facing -Y.
    from mathutils import Matrix

    rotation = Matrix.Rotation(math.pi / 2, 3, "Z")
    for light in (o for o in scene.objects if o.type == "LIGHT"):
        light.location = target + rotation @ (light.location - target)
        light.rotation_euler = (
            (target - light.location).to_track_quat("-Z", "Y").to_euler()
        )
    camera = bpy.data.cameras.new("Orthographic")
    camera.type = "ORTHO"
    camera.ortho_scale = width
    camera.clip_start = width / 100
    camera.clip_end = width * 20
    scene.camera = bpy.data.objects.new("Review camera", camera)
    scene.collection.objects.link(scene.camera)
    return scene


def view(scene, center, width, angle):
    from mathutils import Vector

    target = Vector(center)
    direction = Vector(
        (math.cos(math.radians(angle)), math.sin(math.radians(angle)), 0)
    )
    scene.camera.location = target + width * 3 * direction
    scene.camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()


def reopen(output):
    import bpy

    from ..blender import load_asset
    from ..face_fit import points

    output = Path(output)
    report = json.loads((output / "export.json").read_text())
    results = {}
    transform = np.array(report["frame"])
    chin = (transform @ [*report["chin"], 1])[:3]
    for label, record in report["candidates"].items():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        load_asset(Path(record["path"]))
        objects = list(bpy.context.scene.objects)
        counts = {o.name: len(o.data.polygons) for o in objects}
        if counts != record["polygon_counts"]:
            raise ValueError(f"Reopened geometry differs: {counts}")
        points_skin = points(max(objects, key=lambda o: len(o.data.polygons)))
        menton = points_skin[np.argmin(np.linalg.norm(points_skin - chin, axis=1))]
        cm = float(100 * (points_skin[:, 2].max() - menton[2]))
        if not 23 <= cm <= 25 or points_skin[:, 0].max() <= menton[0]:
            raise ValueError("Head ruler or frontal landmark failed")
        materials = {}
        for obj in objects:
            indices = np.empty(len(obj.data.polygons), "i4")
            obj.data.polygons.foreach_get("material_index", indices)
            for i, slot in enumerate(obj.material_slots):
                nodes = slot.material.node_tree.nodes
                materials[slot.name] = {
                    "faces": int((indices == i).sum()),
                    "maps": {
                        n.image.name: list(n.image.size)
                        for n in nodes
                        if n.type == "TEX_IMAGE" and n.image
                    },
                }
        results[label] = {
            "reopened_crown_to_nearest_menton_cm": cm,
            "materials": materials,
            "facing": "+X",
            "up": "+Z",
            "polygon_counts": counts,
            "payload": fbx_payload(record["path"]),
        }
        center = (0.015, 0, 0.085)
        width = 0.35
        scene = studio(center, width)
        for name, angle in (("front", 0), ("three-quarter", 45), ("left-profile", 90)):
            view(scene, center, width, angle)
            scene.render.filepath = str(output / f"{label}-{name}.png")
            bpy.ops.render.render(write_still=True)
    (output / "reopen.json").write_text(json.dumps(results, indent=2))


def native_controls(output, guide):
    """Matched renders from both original native assets, prior to FBX material conversion."""
    import bpy
    from mathutils import Matrix, Vector

    from ..mesh_io import registered_scan

    output = Path(output)
    report = json.loads((output / "export.json").read_text())
    frame = Matrix(report["frame"])
    for label in ("bare-head", "clean-skin"):
        if label == "bare-head":
            bpy.ops.wm.read_factory_settings(use_empty=True)
            visible = [registered_scan(guide)]
        else:
            bpy.ops.wm.open_mainfile(
                filepath=report["neutral_scene"], load_ui=False, use_scripts=False
            )
            bpy.data.objects["Wrapped skin"].data.shape_keys.key_blocks[
                "Registered closed lids"
            ].value = 0
            bpy.context.view_layer.update()
            visible = [
                bpy.data.objects[name]
                for name in (
                    "Detailed ICT skin",
                    "Globe.L",
                    "Globe.R",
                    "Cornea.L",
                    "Cornea.R",
                )
            ]
            for obj in list(bpy.context.scene.objects):
                if obj.type == "LIGHT":
                    bpy.data.objects.remove(obj, do_unlink=True)
                elif obj.type == "MESH":
                    obj.hide_render = obj not in visible
        # Keep all native shader coordinate frames and live deformers in their original space.
        center = frame.inverted() @ Vector((0.015, 0, 0.085))
        width = 0.35 / report["registered_to_meters"]
        scene = studio(center, width)
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0
        scene.view_settings.gamma = 1
        for light in (o for o in scene.objects if o.type == "LIGHT"):
            rot = Matrix.Rotation(-math.pi / 2, 3, "Z")
            light.location = center + rot @ (light.location - center)
            light.rotation_euler = (
                (center - light.location).to_track_quat("-Z", "Y").to_euler()
            )
        for name, angle in (("front", 0), ("three-quarter", 45), ("left-profile", 90)):
            view(scene, center, width, angle - 90)
            scene.render.filepath = str(output / f"native-{label}-{name}.png")
            bpy.ops.render.render(write_still=True)


def compare_views(output):
    from ..portrait_parity import compare

    output = Path(output)
    result = {}
    for label in ("bare-head", "clean-skin"):
        for angle in ("front", "three-quarter", "left-profile"):
            name = f"{label}-{angle}"
            result[name] = compare(
                output / f"native-{name}.png",
                output / f"{name}.png",
                output / f"diff-{name}.png",
            )
    (output / "appearance.json").write_text(json.dumps(result, indent=2))


def fbx_payload(path):
    """Check actual on-disk FBX units and embedded image payloads, independent of image search."""
    import hashlib
    from pathlib import PureWindowsPath

    from io_scene_fbx.parse_fbx import parse

    from ..trials import fingerprint

    root, version = parse(str(path))
    settings = next(n for n in root.elems if n.id == b"GlobalSettings")
    props = {
        p.props[0]: p.props[-1]
        for group in settings.elems
        for p in group.elems
        if p.id == b"P"
    }
    if not math.isclose(props[b"UnitScaleFactor"], 1.0, abs_tol=1e-6) or (
        props[b"UpAxis"],
        props[b"UpAxisSign"],
    ) != (
        2,
        1,
    ):
        raise ValueError("Expected centimeter units and +Z up in the FBX payload")
    objects = next(n for n in root.elems if n.id == b"Objects")
    textures = {}
    for video in (n for n in objects.elems if n.id == b"Video"):
        values = {e.id: e.props[0] for e in video.elems if e.props}
        filename = PureWindowsPath(values[b"RelativeFilename"].decode()).name
        content = values.get(b"Content", b"")
        sha = hashlib.sha256(content).hexdigest()
        if not content or sha != fingerprint(Path(path).parent / "textures" / filename):
            raise ValueError(f"Embedded texture differs from original {filename}")
        textures[filename] = {"bytes": len(content), "sha256": sha}
    if not textures:
        raise ValueError("No textures embedded")
    return {
        "version": version,
        "unit_cm": props[b"UnitScaleFactor"],
        "sha256": fingerprint(path),
        "textures": textures,
    }


def verify_unreal(output):
    """Compare UE's single imported StaticMesh bounds with the signed FBX mesh payload."""
    from io_scene_fbx.parse_fbx import parse

    from ..trials import fingerprint

    output = Path(output)
    native = json.loads((output / "export.json").read_text())
    imported = json.loads((output / "unreal-import.json").read_text())
    result = {}
    for label, record in native["candidates"].items():
        path = Path(record["path"])
        root, _ = parse(str(path))
        objects = next(n for n in root.elems if n.id == b"Objects")
        bounds = []
        for geo in (n for n in objects.elems if n.id == b"Geometry"):
            values = next(n.props[0] for n in geo.elems if n.id == b"Vertices")
            xyz = np.asarray(values).reshape(-1, 3) * [1, -1, 1]
            bounds.extend([xyz.min(0), xyz.max(0)])
        expected = np.array([np.min(bounds, axis=0), np.max(bounds, axis=0)])
        (asset,) = imported["candidates"][label]
        error = float(np.abs(expected - asset["bounds_cm"]).max())
        if error > 0.01:
            raise ValueError(f"{label} UE axis or scale mismatch of {error} cm")
        result[label] = {
            "bounds_max_error_cm": error,
            "fbx_sha256": fingerprint(path),
            "static_mesh": asset["name"],
            "material_slots": asset["material_slots"],
        }
    (output / "unreal-verified.json").write_text(json.dumps(result, indent=2))
