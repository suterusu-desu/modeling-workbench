"""Native Blender workers for a new registered scalp groom. Private geometry is read-only."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..strand_blender_nodes import attribute
from ..strand_lss import json_file
from ..trials import fingerprint
from .studio import LAYERS, crop, verify_native


def _scene(threads):
    import bpy

    scene = bpy.context.scene
    scene.cycles.device = "CPU"
    scene.cycles.samples = 384
    scene.cycles.seed = 707
    scene.cycles.filter_width = 0.75
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles_curves.shape = "THICK_LINEAR"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = threads
    scene.render.use_persistent_data = True
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    return scene


def _non_scalp():
    import bpy

    witness = {}
    for obj in bpy.context.scene.objects:
        if obj.name in (*LAYERS, "Guides") or obj.get("scalp_role"):
            continue
        if obj.type == "MESH":
            xyz = np.empty(len(obj.data.vertices) * 3, "f4")
            obj.data.vertices.foreach_get("co", xyz)
        elif obj.type == "CURVES":
            xyz = np.empty(len(obj.data.points) * 3, "f4")
            obj.data.position_data.foreach_get("vector", xyz)
        else:
            continue
        witness[obj.name] = hashlib.sha256(xyz.tobytes()).hexdigest()
    return witness


def studio_witness(output):
    """Record the locked actor, lights and colour management independently of the scalp."""
    import bpy

    scene = bpy.context.scene
    lamps = {}
    for obj in scene.objects:
        if obj.type == "LIGHT":
            lamp = obj.data
            lamps[obj.name] = {
                "type": lamp.type,
                "energy": lamp.energy,
                "color": list(lamp.color),
                "size": getattr(lamp, "size", None),
                "size_y": getattr(lamp, "size_y", None),
                "shape": getattr(lamp, "shape", None),
                "matrix": np.asarray(obj.matrix_world).tolist(),
            }
    background = (
        scene.world.node_tree.nodes.get("Background")
        if scene.world and scene.world.use_nodes
        else None
    )
    json_file(
        Path(output),
        {
            "actor_coordinates_sha256": _non_scalp(),
            "lights": lamps,
            "view_transform": scene.view_settings.view_transform,
            "look": scene.view_settings.look,
            "exposure": scene.view_settings.exposure,
            "gamma": scene.view_settings.gamma,
            "world": {
                "color": list(background.inputs["Color"].default_value),
                "strength": background.inputs["Strength"].default_value,
            }
            if background
            else None,
        },
    )


def _classes(geom, classes, palette_size):
    attribute(geom, "material_index", "CURVE", "INT", classes)
    attribute(
        geom, "optical_coordinate", "CURVE", "FLOAT", classes / (palette_size - 1)
    )
    geom.update_tag()


def update_native(root):
    import bpy

    root = Path(root)
    plan = json.loads((root / "proof-plan.json").read_text())
    initial = _non_scalp()
    palette = json.loads((root / "palette.json").read_text())["classes"]
    with np.load(root / "bound.npz") as data:
        for group in (*LAYERS, "Guides"):
            obj = bpy.data.objects[group]
            geom = obj.data
            xyz, radius = data[group], data[group + "_radius"]
            if len(geom.curves) != len(xyz) or len(geom.points) != xyz.size // 3:
                raise ValueError(
                    "This overlay must retain native strand and knot IDs for " + group
                )
            geom.position_data.foreach_set(
                "vector", xyz.astype("f4", copy=False).ravel()
            )
            attribute(geom, "radius", "POINT", "FLOAT", radius)
            attr = geom.attributes.get("strand_id")
            want = data[group + "_strand_id"]
            if attr is not None:
                if attr.domain != "CURVE" or attr.data_type != "INT":
                    raise ValueError(
                        "Existing native strand IDs have an incompatible type"
                    )
                original = np.empty(len(xyz), "i4")
                attr.data.foreach_get("value", original)
                if not np.array_equal(original, want):
                    raise ValueError("Existing strand IDs disagree with bound order")
            attribute(geom, "strand_id", "CURVE", "INT", want)
            _classes(geom, data[group + "_mat"], len(palette))
    bpy.context.view_layer.update()
    if initial != _non_scalp():
        raise ValueError("Non-scalp coordinates changed during groom installation")
    _scene(plan["threads"])
    bpy.context.preferences.filepaths.save_version = 0
    save = root / "full-head.building.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(save), relative_remap=True, compress=True)
    save.replace(root / "full-head.blend")
    json_file(root / "non-scalp.json", initial)


def reopened(root):
    import bpy

    root = Path(root)
    verify_native(root)
    with np.load(root / "bound.npz") as data:
        for group in (*LAYERS, "Guides"):
            geom = bpy.data.objects[group].data
            out = np.empty(len(geom.curves), "i4")
            geom.attributes["strand_id"].data.foreach_get("value", out)
            if not np.array_equal(out, data[group + "_strand_id"]):
                raise ValueError("Reopened strand IDs changed in " + group)
    if _non_scalp() != json.loads((root / "non-scalp.json").read_text()):
        raise ValueError("Reopened non-scalp coordinates changed")
    json_file(
        root / "reopen.json",
        {
            "blend_sha256": fingerprint(bpy.data.filepath),
            "native_groups": list(LAYERS),
            "all_bound_properties_exact": True,
            "non_scalp_coordinates_exact": True,
        },
    )


def optical_crops(root, modes):
    import bpy

    root = Path(root)
    p = json.loads((root / "proof-plan.json").read_text())
    cameras = json.loads(Path(p["camera_file"]).read_text())
    scene = _scene(p["threads"])
    rows = json.loads((root / "palette.json").read_text())["classes"]
    with np.load(root / "wet-candidates.npz") as a:
        for mode in modes:
            for group in p["optical_layers"]:
                _classes(bpy.data.objects[group].data, a[group + "_" + mode], len(rows))
            bpy.context.view_layer.update()
            for k, patch in p["patches"].items():
                dest = root / "optical-crops" / (k + "-" + mode + ".png")
                dest.parent.mkdir(exist_ok=True)
                crop(scene, cameras[patch["view"]], patch["box"])
                scene.render.filepath = str(dest)
                bpy.ops.render.render(write_still=True)
                json_file(
                    dest.with_suffix(".json"),
                    {
                        "source_candidate_sha256": fingerprint(bpy.data.filepath),
                        "assignment_sha256": fingerprint(root / "wet-candidates.npz"),
                        "mode": mode,
                        "patch": patch,
                        "samples": scene.cycles.samples,
                        "seed": scene.cycles.seed,
                        "sha256": fingerprint(dest),
                    },
                )


def guard_hits(root, selected_patches=None):
    """Sample the genuinely frontmost stable shaft IDs in the protected native camera rays."""
    import bpy

    from .studio import solid_occluders

    root = Path(root)
    p = json.loads((root / "proof-plan.json").read_text())
    cameras = json.loads(Path(p["camera_file"]).read_text())
    scene = _scene(p["threads"])
    solid_occluders(scene)
    scene.cycles.max_bounces = 0
    scene.cycles.samples = 1
    scene.cycles.pixel_filter_type = "BOX"
    material = bpy.data.materials.new("Guarded first-hit strand ID")
    material.use_nodes = True
    tree = material.node_tree
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "proof_first_hit"
    emission = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(attr.outputs["Vector"], emission.inputs["Color"])
    tree.links.new(emission.outputs[0], tree.nodes["Material Output"].inputs[0])
    sizes = [len(bpy.data.objects[g].data.curves) for g in LAYERS]
    denom = 1 << int(max(sizes)).bit_length()
    result = {g: np.zeros(n, "i8") for g, n in zip(LAYERS, sizes, strict=True)}
    for layer, name in enumerate(LAYERS):
        geom = bpy.data.objects[name].data
        n = sizes[layer]
        code = np.ones((n, 3), "f4")
        code[:, 0] = (np.arange(n, dtype="i4") + 1) / denom
        code[:, 1] = (layer + 1) / 4
        attribute(geom, "proof_first_hit", "CURVE", "FLOAT_VECTOR", code)
        for i in range(len(geom.materials)):
            geom.materials[i] = material
        geom.update_tag()
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    folder = root / "guard-rays"
    folder.mkdir(exist_ok=True)
    receipt = {}
    for k, c in p["patches"].items():
        if (selected_patches is None and not c.get("protect")) or (
            selected_patches is not None and k not in selected_patches
        ):
            continue
        cam = cameras[c["view"]]
        margin = p["protection_margin_px"]
        x, y, r, b = c["box"]
        w, h = cam["size"]
        bounds = [
            max(0, x - margin),
            max(0, y - margin),
            min(w, r + margin),
            min(h, b + margin),
        ]
        crop(scene, cam, bounds)
        s = scene.render
        s.resolution_x, s.resolution_y = w * 8, h * 8
        path = folder / (k + ".exr")
        s.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(str(path), check_existing=False)
        image.colorspace_settings.name = "Non-Color"
        rgba = np.empty(image.size[0] * image.size[1] * 4, "f4")
        image.pixels.foreach_get(rgba)
        rgba = rgba.reshape(-1, 4)
        hit = rgba[:, 3] > 0.999
        index = np.rint(rgba[hit, 0] * denom).astype("i4") - 1
        layer = np.rint(4 * rgba[hit, 1]).astype("i4") - 1
        if not hit.any() or np.any((layer < 0) | (layer >= len(LAYERS))):
            raise ValueError("Invalid native first-hit encoding in " + k)
        for j, g in enumerate(LAYERS):
            rows = index[layer == j]
            if np.any((rows < 0) | (rows >= sizes[j])):
                raise ValueError("Invalid first-hit row in " + g)
            result[g] += np.bincount(rows, minlength=sizes[j])
        receipt[k] = {
            "bounds": bounds,
            "view": c["view"],
            "hit_samples": int(hit.sum()),
            "sha256": fingerprint(path),
        }
        bpy.data.images.remove(image)
    np.savez_compressed(root / "guard-hits.npz", **result)
    json_file(
        root / "guard-rays.json",
        {
            "supersampling": [8, 8],
            "samples": 1,
            "encoding_denominator": denom,
            "verified_coordinates_sha256": p["geometry_sha256"],
            "patches": receipt,
            "hit_strands": {
                g: int(np.count_nonzero(count)) for g, count in result.items()
            },
        },
    )
