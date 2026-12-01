"""Photograph the evaluated LSS fibers on the signed character using native Cycles."""

import json
from pathlib import Path

import numpy as np

from .. import strand_studio as studio
from ..trials import run_native
from .geometry import digest

MATCHED = {
    "front": "face",
    "left-profile": "left",
    "right-profile": "right",
    "back": "back",
    "three-quarter": "front-left",
    "front-right": "front-right",
    "back-three-quarter": "back-three-quarter",
}
MACROS = (
    "macro-hairline-brow",
    "macro-temple-ear",
    "macro-parting",
    "macro-nape",
    "macro-back-clumps",
)
RIMS = ("rim-front", "rim-three-quarter")
POSES = ("head-turn-35", "speech-frame")
RADIUS = {
    "HairMain": (32e-6, 52e-6),
    "BabyHairFront": (18e-6, 35e-6),
    "BabyHairBack": (18e-6, 35e-6),
    "Guides": (18e-6, 52e-6),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def frame_for_photo(cam):
    """Frame a square head crop and preserve the photograph's native projection."""
    x0, y0, x1, y1 = cam["head_window"]["box"]
    width = int(max(x1 - x0, y1 - y0))
    x0 = round((x0 + x1 - width) / 2)
    y0 = round((y0 + y1 - width) / 2)
    p = np.asarray(cam["projection"])
    center = np.array([x0 + width / 2, y0 + width / 2])
    target = np.linalg.pinv(p[:, :3]) @ (center - p[:, 3])
    return [x0, y0, x0 + width, y0 + width], target, width / np.linalg.norm(p[0, :3])


def set_camera(scene, name, cams):
    from mathutils import Vector

    if name in MATCHED:
        cam = cams[MATCHED[name]]
        box, target, width = frame_for_photo(cam)
        direction = Vector(cam["toward_camera"])
        scene.camera.location = Vector(target) + direction * 0.95
        scene.camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        scene.camera.data.ortho_scale = width
        scene.camera.data.clip_end = 100
        return box
    if name == "macro-back-clumps":
        studio.camera(scene, "back")
        scene.camera.location.z += 0.036
        scene.camera.data.ortho_scale = 0.14
    else:
        studio.camera(scene, name)
    return None


def calibrated_materials(calibration):
    from .appearance import material

    config = calibration["cycles"]
    mats = []
    for silver in (False, True):
        c = dict(config)
        if silver:
            c.update(
                name=c["name"] + " Â· silver", linear_reflectance=[0.17, 0.185, 0.20]
            )
        mat = material(c)
        tree = mat.node_tree
        hair = next(n for n in tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
        for attribute in ("roughness", "pigment"):
            node = tree.nodes.new("ShaderNodeAttribute")
            node.attribute_name = "strand_" + attribute
            output = node.outputs["Fac"]
            if attribute == "pigment":
                multiply = tree.nodes.new("ShaderNodeVectorMath")
                multiply.operation = "SCALE"
                multiply.inputs[0].default_value = c["linear_reflectance"]
                tree.links.new(output, multiply.inputs["Scale"])
                tree.links.new(multiply.outputs["Vector"], hair.inputs["Color"])
            else:
                tree.links.new(output, hair.inputs["Roughness"])
        mats.append(mat)
    return mats


def calibrated_fibers(archive, calibration):
    mats = calibrated_materials(calibration)
    bounds = (
        {
            key: np.asarray(value) * 1e-6
            for key, value in calibration["root_radius_um"].items()
        }
        if "root_radius_um" in calibration
        else RADIUS
    )
    objects = studio.add_groom(archive, mats, bounds)
    for name, obj in objects.items():
        for prop in ("roughness", "pigment"):
            values = np.asarray(archive[name + "_" + prop], dtype="f4")
            if (
                values.shape != (len(obj.data.curves),)
                or not np.isfinite(values).all()
                or values.min() <= 0
            ):
                raise ValueError(f"Invalid {name} optical attribute {prop}")
            attr = obj.data.attributes.new("strand_" + prop, "FLOAT", "CURVE")
            attr.data.foreach_set("value", values)
    return objects


def studio_angle(name, cams):
    """Turn the neutral softboxes with the view as in a turntable photo booth."""
    if name in RIMS or name in POSES:
        return 0.0
    if name in MATCHED:
        return np.deg2rad(cams[MATCHED[name]]["yaw_deg"])
    if name == "macro-back-clumps":
        return np.pi
    return np.deg2rad(studio.VIEWS[name][2])


def orient_lights(lights, transforms, angle):
    from mathutils import Matrix, Vector

    pivot = Vector(studio.PORTRAIT[0])
    turn = (
        Matrix.Translation(pivot)
        @ Matrix.Rotation(float(angle), 4, "Z")
        @ Matrix.Translation(-pivot)
    )
    for light in lights:
        light.matrix_world = turn @ transforms[light]


def hair_matte(scene, path, *, hair_objects=studio.GROUPS):
    """Render a coverage matte with the original head, including ears, as occluder."""
    import bpy

    opaque = [
        o
        for o in scene.objects
        if o.type in ("MESH", "CURVE", "CURVES")
        and o.name not in hair_objects
        and not o.hide_render
    ]
    flags = [o.is_holdout for o in opaque]
    previous = (
        scene.render.film_transparent,
        scene.render.image_settings.color_mode,
        scene.cycles.samples,
        scene.render.filepath,
    )
    try:
        for o in opaque:
            o.is_holdout = True
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"
        scene.cycles.samples = 8
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
    finally:
        for o, flag in zip(opaque, flags, strict=True):
            o.is_holdout = flag
        (
            scene.render.film_transparent,
            scene.render.image_settings.color_mode,
            scene.cycles.samples,
            scene.render.filepath,
        ) = previous


def native_run(folder, destination, preview=False, requested=None):
    import bpy
    from mathutils import Vector

    folder, out = Path(folder), Path(destination)
    spec = read(folder / "case.json")
    floor = Path(spec["rest"]).parent
    scene = bpy.context.scene
    if scene.get("native_dna_sha256") != digest(spec["dna"]):
        raise ValueError("Studio DNA differs from target")
    devices = studio.local_cycles_device(scene)
    if devices == ["CPU"]:
        raise ValueError("Cycles OptiX device is unavailable")
    scene.render.engine = "CYCLES"
    size = 640 if preview else 1254
    samples = 20 if preview else 160
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.camera.data.type = "ORTHO"
    scene.camera.data.shift_x = scene.camera.data.shift_y = 0
    scene.render.film_transparent = False
    scene.cycles.samples = samples
    scene.cycles.seed = 2087
    scene.cycles.use_animated_seed = False
    scene.cycles_curves.shape = "THICK_LINEAR"
    cams = read(folder / "cameras.json") | read(folder / "cameras-heldout.json")
    wall = studio.concrete()
    lights = {
        light: light.data.energy for light in scene.objects if light.type == "LIGHT"
    }
    transforms = {light: light.matrix_world.copy() for light in lights}
    frames = {}
    # Re-evaluate both poses from DNA before any proof is photographed.
    studio.pose_assets(floor, out)
    rig = read(out / "native-poses.json")
    with (
        np.load(out / "native-poses.npz") as poses,
        np.load(spec["native_poses"]) as qualified,
        np.load(spec["rest"]) as rest,
        np.load(folder / "bound.npz") as src,
    ):
        if set(poses) != set(qualified) or not all(
            np.array_equal(poses[k], qualified[k]) for k in poses
        ):
            raise ValueError("Native replay differs from qualified motion coordinates")
        furthest = studio.overhead_depth(src)
        top_far_clip = max(studio.OVERHEAD_FAR_M, furthest + 0.005)
        far_plane_margin = top_far_clip - furthest
        calibrated_fibers(src, read(folder / "appearance-calibration.json"))

        def verify_pose(tag):
            reports = studio.evaluate_pose(
                floor, tag, src, poses, rest["xyz"], rest["triangles"]
            )
            if any(entry["detached_over_1um"] for entry in reports.values()):
                raise ValueError(f"Detached root in {tag}")
            return reports

        pose_reports = {"neutral": verify_pose("neutral")}
        views = (
            ("front", "three-quarter", "back", "top-part")
            if preview
            else (*MATCHED, "top-part", *RIMS, *MACROS, *POSES)
        )
        if requested is not None:
            if not set(requested) <= set(views):
                raise ValueError("Unknown photographic view")
            views = tuple(requested)
        for name in views:
            if name in POSES:
                pose_reports[name] = verify_pose(name)
            box = set_camera(scene, name, cams)
            if name == "top-part":
                scene.camera.data.clip_end = top_far_clip
            orient_lights(lights, transforms, studio_angle(name, cams))
            wall.hide_render = name not in RIMS
            for light, energy in lights.items():
                ratio = {
                    "Rim strip": 2.5,
                    "Key softbox": 0.52,
                    "Fill softbox": 0.32,
                }.get(light.name, 1)
                light.data.energy = energy * (ratio if name in RIMS else 1)
            if name in RIMS:
                target = Vector(studio.VIEWS[name][0])
                toward = (scene.camera.location - target).normalized()
                wall.location = target - toward * 0.32
                wall.rotation_euler = toward.to_track_quat("Z", "Y").to_euler()
            bpy.context.view_layer.update()
            frames[name] = {
                "source_box": box,
                "neutral_light_yaw_deg": float(np.rad2deg(studio_angle(name, cams))),
                "camera_world": np.asarray(scene.camera.matrix_world).tolist(),
                "ortho_width": scene.camera.data.ortho_scale,
                "watts": {l.name: l.data.energy for l in lights},
            }
            beauty = out / (name + ".png")
            if not beauty.exists():
                scene.render.filepath = str(out / (name + ".partial.png"))
                bpy.ops.render.render(write_still=True)
                Path(scene.render.filepath).replace(beauty)
            if not preview and name in (*MATCHED, *RIMS):
                mask = out / (name + "-alpha.png")
                if mask.exists():
                    continue
                partial = out / (name + "-alpha.partial.png")
                hair_matte(scene, partial)
                partial.replace(mask)
    receipt = {
        "dna": rig,
        "devices": devices,
        "poses": pose_reports,
        "frames": frames,
        "shader": read(folder / "appearance-calibration.json")["cycles"],
        "samples": samples,
        "seed": 2087,
        "width": size,
        "display": scene.view_settings.view_transform,
        "overhead_far_clip_margin_mm": far_plane_margin * 1000,
    }
    (out / "photography.json").write_text(json.dumps(receipt, indent=2))


def render(folder, *, preview=False):
    import hashlib
    import shutil

    from .showdown import publish

    folder = Path(folder)
    spec = read(folder / "case.json")
    source = Path(spec["studio"])
    bound = digest(folder / "bound.npz")
    receipt = read(folder / "synthesis.json")
    if (
        receipt["bound_sha256"] != bound
        or any(
            digest(folder / name) != expected
            for name, expected in receipt["sources"].items()
        )
        or receipt["native_poses_sha256"] != digest(spec["native_poses"])
    ):
        raise ValueError("Synthesized curves differ from qualified inputs")
    inputs = [
        source,
        Path(spec["dna"]),
        Path(spec["rest"]),
        Path(spec["native_poses"]),
        folder / "appearance-calibration.json",
        folder / "cameras.json",
        folder / "cameras-heldout.json",
        Path(__file__),
        Path(studio.__file__),
    ]
    signature = hashlib.sha256(
        (bound + "".join(digest(p) for p in inputs)).encode()
    ).hexdigest()
    out = folder / "render-cache" / signature
    if preview:
        out = out / "preview"
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "photography.json").is_file():
        run_native(
            source,
            f"from workbench.hair_author.photography import native_run; native_run(*sys.argv[-2:], preview={preview!r})",
            [folder, out],
            threads=8,
            timeout=7200,
            progress_dir=out,
            stall_timeout=300,
        )
    if preview:
        return {"preview": str(out)}
    for name in (*MATCHED, "top-part", *RIMS, *MACROS, *POSES):
        shutil.copyfile(out / (name + ".png"), folder / (name + ".png"))
    return publish(folder, out)
