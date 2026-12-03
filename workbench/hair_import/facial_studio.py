"""Put native facial grooms on the saved scalp scene under its registered CPU studio cameras."""

import json
from pathlib import Path

import numpy as np

from .studio import native_curves, select_only, strand_material


def native_camera(camera, registration, side):
    """Express the unchanged camera in original sheet-cell pixels."""
    scale = float(registration["uniform_scale"])
    offset = np.asarray(registration["translation_xy"])
    matrix = np.array(camera["projection"], dtype=float)
    matrix[:, 3] -= offset
    return dict(
        camera,
        projection=(matrix / scale).tolist(),
        size=[side, side],
        pixel_scale_per_m=camera["pixel_scale_per_m"] / scale,
    )


def beard_material():
    mat = strand_material()
    mat.name = "Native facial hair · dark coarse bristles"
    shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
    for name, value in {
        "Melanin": 0.96,
        "Melanin Redness": 0.04,
        "Roughness": 0.34,
        "Radial Roughness": 0.34,
        "Coat": 0.04,
    }.items():
        shader.inputs[name].default_value = value
    return mat


def make_curves(name, counts, xyz, radius, material):
    import bpy

    from ..strand_blender_nodes import attribute

    if (
        len(counts) == 0
        or np.any(counts < 2)
        or counts.sum() != len(xyz)
        or len(radius) != len(xyz)
    ):
        raise ValueError(f"Invalid curves for {name}")
    data = bpy.data.hair_curves.new(name)
    data.add_curves(counts.tolist())
    data.position_data.foreach_set("vector", np.asarray(xyz, "f4").ravel())
    data.set_types(type="POLY")
    attribute(data, "radius", "POINT", "FLOAT", np.asarray(radius, "f4"))
    data.materials.append(material)
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def assemble(path, variant, publish=False):
    import bpy

    from .adapt_scene import sculpt_surface
    from .witness import locked_objects

    cfg = json.loads(Path(path).read_text(encoding="utf8"))
    root = Path(path).parent
    spec = cfg["variants"][variant]
    scene = bpy.context.scene
    scene.cycles.device = "CPU"
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    before = locked_objects()
    facial = [o for o in scene.objects if o.name.startswith("Photo ")]
    head = next(o for o in scene.objects if o.get("riglogic_role") == "head")
    mat = beard_material()
    dest = root / variant
    dest.mkdir(exist_ok=True)
    groom = []
    for obj in facial:
        if not spec.get("existing") and obj.name.removeprefix("Photo ") not in {
            "Brows",
            "Eyelashes",
        }:
            bpy.data.objects.remove(obj, do_unlink=True)
    if spec.get("trim"):
        from ..strand_blender_nodes import curve_object

        old = bpy.data.objects["Photo Brows"]
        brow_name, brow_mat = old.name, old.data.materials[0]
        with np.load(root / "trim/brows.npz") as z:
            bpy.data.objects.remove(old, do_unlink=True)
            brow = curve_object(brow_name, z["xyz"], z["radius"], brow_mat)
            brow.data.set_types(type="POLY")
        for source in spec["styles"]:
            with np.load(root / "trim" / (source + ".npz")) as data:
                obj = make_curves(
                    source, data["counts"], data["xyz"], data["radius"], mat
                )
            if publish:
                sculpt_surface(obj, head)
            groom.append(obj)
    elif not spec.get("existing"):
        with np.load(cfg["mount"]) as xf:
            for source in spec["styles"]:
                files = sorted(
                    (root / "native" / cfg["families"][source] / source).glob(
                        "*_strands.bin"
                    )
                )
                if not files:
                    raise ValueError(f"Missing native group for {source}")
                for file in files:
                    obj, _ = native_curves(file, xf, mat)
                    obj.name = source + "_" + file.stem
                    groom.append(obj)
    else:
        groom = [o for o in facial if o.name not in {"Photo Brows", "Photo Eyelashes"}]
    protected = {
        k: v
        for k, v in before.items()
        if not k.startswith("Photo ") or k == "Photo Eyelashes"
    }
    after = locked_objects()
    if any(after.get(key) != value for key, value in protected.items()):
        raise ValueError("A protected facial surface or the eyelashes changed")
    scene.cycles.use_denoising = False
    scene.cycles.filter_width = 0.75
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.samples = cfg.get("samples", 256)
    scene.cycles.seed = 41
    scene.cycles.use_animated_seed = False
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    if spec.get("trim") and publish:
        from ..hair_author.finalist_studio import camera

        face = Path(cfg["face"])
        reg = json.loads((Path(cfg["reference"]) / "epipolar-audit.json").read_text())
        cam = json.loads((face / "studio-cameras.json").read_text())["front"]
        camera(scene, native_camera(cam, reg["views"]["front"], cfg["sensor_px"]))
        select_only(groom + [bpy.data.objects["Photo Brows"]])
        bpy.ops.wm.alembic_export(
            filepath=str(dest / "facial-hair.abc"),
            selected=True,
            start=1,
            end=1,
            as_background_job=False,
            curves_as_mesh=False,
        )
        bpy.ops.file.pack_all()
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(dest / "Veteran.blend"), compress=True)
    if publish:
        (dest / "scene-check.json").write_text(
            json.dumps(
                {
                    "protected": protected,
                    "scalp": cfg["scalp"],
                    "curves": {o.name: len(o.data.curves) for o in groom},
                    "device": scene.cycles.device,
                    "brows": len(bpy.data.objects["Photo Brows"].data.curves),
                },
                indent=2,
            )
        )
    return cfg


def render(path, variant, views, samples, resolution=1, matte=False, reveal_ears=False):
    import bpy

    from ..hair_author.finalist_studio import camera

    root = Path(path).parent
    cfg = assemble(path, variant, publish=samples > 32 and not matte)
    face = Path(cfg["face"])
    cameras = json.loads((face / "studio-cameras.json").read_text())
    registration = json.loads(
        (Path(cfg["reference"]) / "epipolar-audit.json").read_text()
    )
    scene = bpy.context.scene
    if matte:
        eligible = set(cfg["variants"][variant]["styles"])
        for obj in scene.objects:
            if obj.type in {"MESH", "CURVE", "CURVES"}:
                active = obj.name in eligible or any(
                    obj.name.startswith(s + "_group_") for s in eligible
                )
                if cfg["variants"][variant].get("existing"):
                    active = (
                        obj.name.startswith("Photo ") and obj.name != "Photo Eyelashes"
                    )
                obj.is_holdout = not (active or obj.name == "Photo Brows")
                if (
                    reveal_ears
                    and obj.type == "CURVES"
                    and obj.name.endswith("_strands")
                    and obj.name.startswith("group_")
                ):
                    obj.hide_render = True
    dst = (
        root
        / variant
        / (
            "ear-matte"
            if reveal_ears
            else "matte"
            if matte
            else ("probe" if samples <= 32 else "portraits")
        )
    )
    dst.mkdir(exist_ok=True)
    scene.cycles.samples = samples
    scene.cycles.seed = 41
    scene.cycles.use_animated_seed = False
    scene.render.resolution_percentage = 100
    for name in views:
        cam = native_camera(
            cameras[name], registration["views"][name], cfg["sensor_px"]
        )
        camera(scene, cam)
        scene.render.resolution_x *= resolution
        scene.render.resolution_y *= resolution
        scene.render.filepath = str(dst / (name + ".png"))
        bpy.ops.render.render(write_still=True)
    if matte or samples <= 32:
        return
    macros = root / variant / "macros"
    macros.mkdir(exist_ok=True)
    scene.cycles.samples = cfg.get("macro_samples", 384)
    for label, spec in cfg["macros"].items():
        view = spec["view"]
        cam = native_camera(
            cameras[view], registration["views"][view], cfg["sensor_px"]
        )
        render_crop(scene, cam, spec["box"], macros / (label + ".png"))
    (root / variant / "render-settings.json").write_text(
        json.dumps(
            {
                "backend": scene.render.engine,
                "device": scene.cycles.device,
                "seed": scene.cycles.seed,
                "samples": samples,
                "macro_samples": scene.cycles.samples,
                "denoising": scene.cycles.use_denoising,
                "filter_width": scene.cycles.filter_width,
                "raw_reference_sensor": cfg["sensor_px"],
                "macros": cfg["macros"],
            },
            indent=2,
        )
    )


def render_crop(scene, cam, box, destination):
    import bpy

    from ..hair_author.finalist_studio import camera

    x, y, x1, y1 = box
    if not (0 <= x < x1 <= cam["size"][0] and 0 <= y < y1 <= cam["size"][1]):
        raise ValueError("Macro outside registered sensor")
    matrix = np.array(cam["projection"])
    matrix[:, 3] -= [x, y]
    cam = dict(cam, projection=matrix.tolist(), size=[x1 - x, y1 - y])
    camera(scene, cam)
    scene.render.resolution_x *= 2
    scene.render.resolution_y *= 2
    scene.render.filepath = str(destination)
    bpy.ops.render.render(write_still=True)


def exposed_detail(path, variant):
    """Show the repair itself where a finished scalp would conceal the evidence."""
    import bpy

    root = Path(path).parent
    cfg = assemble(path, variant)
    scene = bpy.context.scene
    for obj in scene.objects:
        if (
            obj.type == "CURVES"
            and obj.name.startswith("group_")
            and obj.name.endswith("_strands")
        ):
            obj.hide_render = True
    face = Path(cfg["face"])
    cams = json.loads((face / "studio-cameras.json").read_text())
    reg = json.loads((Path(cfg["reference"]) / "epipolar-audit.json").read_text())
    scene.cycles.samples = cfg.get("macro_samples", 384)
    directory = root / variant / "macros"
    directory.mkdir(exist_ok=True)
    for name in ("right-brow", "right-sideburn-jaw"):
        spec = cfg["macros"][name]
        view = spec["view"]
        cam = native_camera(cams[view], reg["views"][view], cfg["sensor_px"])
        render_crop(scene, cam, spec["box"], directory / (name + "-exposed.png"))
