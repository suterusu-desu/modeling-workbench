"""Repeatable orthographic review of reopened UE-facing static meshes."""

import json
import math
from pathlib import Path

import numpy as np


def studio(center, width, resolution=512, samples=12):
    import bpy
    from mathutils import Vector

    from .blender import studio_lighting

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

    from .blender import load_asset
    from .face_fit import points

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

    from .seamless_head import registered_scan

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
    from .portrait_parity import compare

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

    from .trials import fingerprint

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

    from .trials import fingerprint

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
