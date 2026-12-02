"""Matched Cycles Hair Curves photography and native DNA binding checks for strand A/B trials."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

GROUPS = ("HairMain", "BabyHairFront", "BabyHairBack", "Guides")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_stage(floor, output):
    import bpy

    from .metahuman.conform import view
    from .metahuman.lookdev import run

    floor, output = Path(floor), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    case = json.loads((floor / "case.json").read_text())
    signed = json.loads((floor / "native-replay.json").read_text())
    dna = floor / case["dna_name"]
    if signed["dna_sha256"] != digest(dna):
        raise ValueError("Head DNA differs from the signed replay")
    scene = run(
        case["bindings"],
        str(dna),
        floor,
        None,
        mode="canonical-scene",
        samples=28,
        resolution=512,
        appearance=floor / "appearance",
    )
    scene.camera.data.ortho_scale = 0.275
    view(scene, (0.015, 0, 0.113), 0.275, 0)
    bpy.context.preferences.filepaths.save_version = 0
    scene["native_dna_sha256"] = signed["dna_sha256"]
    scene["native_runtime"] = signed["runtime"]
    scene.render.filepath = str(output / "bare-control.png")
    bpy.ops.render.render(write_still=True)
    scene.render.filepath = str(output / "bare-repeat.png")
    bpy.ops.render.render(write_still=True)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "studio.blend"), compress=True)


# Targets are in the signed head's metre basis, +X forward, +Y character left.
PORTRAIT = ((0.015, 0, 0.127), 0.300)
VIEWS = {
    "front": (*PORTRAIT, 0, 0),
    "three-quarter": (*PORTRAIT, 45, 0),
    "left-profile": (*PORTRAIT, 90, 0),
    "right-profile": (*PORTRAIT, -90, 0),
    "back": (*PORTRAIT, 180, 0),
    "top-part": ((0.008, 0, 0.184), 0.255, 0, 76),
    "rim-front": (*PORTRAIT, 0, 0),
    "rim-three-quarter": (*PORTRAIT, 45, 0),
    "macro-hairline-brow": ((0.083, -0.013, 0.167), 0.141, -4, 8),
    "macro-temple-ear": ((0.001, -0.076, 0.121), 0.117, -76, 5),
    "macro-parting": ((0.025, 0.012, 0.226), 0.132, 4, 64),
    "macro-nape": ((-0.064, -0.015, 0.093), 0.160, 165, -2),
    "head-turn-35": (*PORTRAIT, 0, 0),
    "speech-frame": (*PORTRAIT, 0, 0),
}


def hair_material(silver=False):
    import bpy

    label = "Silver" if silver else "Charcoal"
    material = bpy.data.materials.new(f"{label} hair - melanin")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    hair = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.model = "CHIANG"
    hair.parametrization = "MELANIN"
    for key, value in {
        "Melanin": 0.22 if silver else 0.82,
        "Melanin Redness": 0.15,
        "Roughness": 0.32,
        "Radial Roughness": 0.34,
        "IOR": 1.55,
        "Offset": math.radians(3),
        "Random Color": 0,
        "Random Roughness": 0,
    }.items():
        hair.inputs[key].default_value = value
    tree.links.new(hair.outputs[0], output.inputs["Surface"])
    return material


def validated_fibers(archive, name, root_radius_range=(30e-6, 55e-6)):
    points, radii, silver = (archive[name + k] for k in ("", "_radius", "_silver"))
    if (
        points.ndim != 3
        or points.shape[2] != 3
        or min(points.shape[:2]) < 1
        or points.shape[1] < 2
        or radii.shape != points.shape[:2]
        or silver.shape != (len(points),)
        or not np.isfinite(points).all()
        or not np.isfinite(radii).all()
        or (radii <= 0).any()
        or (np.diff(radii, axis=1) > 1e-11).any()
        or radii[:, 0].min() < root_radius_range[0] - 1e-9
        or radii[:, 0].max() > root_radius_range[1] + 1e-9
    ):
        raise ValueError(
            f"Invalid physical strand points, taper, pigment, or root radii in {name}"
        )
    return points, radii, silver


def add_groom(archive, materials=None, root_radius_ranges=None):
    import bpy

    materials = materials or (hair_material(), hair_material(True))
    objects = {}
    for name in GROUPS:
        bounds = (root_radius_ranges or {}).get(name, (30e-6, 55e-6))
        points, radii, silver = validated_fibers(archive, name, bounds)
        curves = bpy.data.hair_curves.new(name)
        curves.add_curves([points.shape[1]] * len(points))
        curves.set_types(type="POLY")
        curves.position_data.foreach_set("vector", np.asarray(points, "f4").ravel())
        radius = curves.attributes.new("radius", "FLOAT", "POINT")
        radius.data.foreach_set("value", np.asarray(radii, "f4").ravel())
        obj = bpy.data.objects.new(name, curves)
        bpy.context.scene.collection.objects.link(obj)
        obj.hide_render = name == "Guides"
        obj.hide_viewport = name == "Guides"
        for material in materials:
            curves.materials.append(material)
        variant = curves.attributes.new("material_index", "INT", "CURVE")
        variant.data.foreach_set("value", np.asarray(silver, "i4"))
        objects[name] = obj
    return objects


OVERHEAD_FAR_M = 1.136


def overhead_depth(archive):
    """Measure the furthest swept strand extent along the overhead camera axis."""
    target, _, yaw, pitch = VIEWS["top-part"]
    yaw, pitch = map(math.radians, (yaw, pitch))
    unit = np.array(
        (
            math.cos(yaw) * math.cos(pitch),
            math.sin(yaw) * math.cos(pitch),
            math.sin(pitch),
        )
    )
    origin = np.asarray(target) + unit * 0.95
    furthest = max(
        float(np.max((origin - archive[key]) @ unit + archive[key + "_radius"]))
        for key in GROUPS
    )
    return furthest


def overhead_clearance(archive):
    """Return the margin of the standard studio far plane over a complete groom."""
    furthest = overhead_depth(archive)
    if furthest >= OVERHEAD_FAR_M:
        raise ValueError(f"Top camera cuts a hair strand at {furthest:.6f} m")
    return OVERHEAD_FAR_M - furthest


def camera(scene, name):
    from mathutils import Vector

    target, width, yaw, pitch = VIEWS[name]
    yaw, pitch = map(math.radians, (yaw, pitch))
    direction = Vector(
        (
            math.cos(yaw) * math.cos(pitch),
            math.sin(yaw) * math.cos(pitch),
            math.sin(pitch),
        )
    )
    scene.camera.location = Vector(target) + direction * 0.95
    scene.camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    scene.camera.data.ortho_scale = width
    # The overhead view sees the scan bib behind the head. The entire groom is nearer.
    scene.camera.data.clip_end = OVERHEAD_FAR_M if name == "top-part" else 100.0


def concrete():
    """Physical rough wall for the raking-light portraits."""
    import bpy

    target = bpy.data.materials.new("Studio concrete")
    target.use_nodes = True
    tree = target.node_tree
    shader = tree.nodes.get("Principled BSDF")
    shader.inputs["Roughness"].default_value = 0.92
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 10
    noise.inputs["Detail"].default_value = 4
    tex = tree.nodes.new("ShaderNodeTexCoord")
    tree.links.new(tex.outputs["Object"], noise.inputs["Vector"])
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.016, 0.019, 0.022, 1)
    ramp.color_ramp.elements[1].color = (0.061, 0.063, 0.065, 1)
    tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    tree.links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
    bpy.ops.mesh.primitive_plane_add(size=3)
    wall = bpy.context.object
    wall.name = "Rim studio concrete wall"
    wall.data.materials.append(target)
    wall.hide_render = True
    return wall


def local_cycles_device(scene):
    import bpy

    if os.environ.get("WORKBENCH_CYCLES_DEVICE") == "cpu":
        scene.cycles.device = "CPU"
        return ["CPU"]

    prefs = bpy.context.preferences.addons["cycles"].preferences
    if "OPTIX" in {d[0] for d in prefs.get_device_types(bpy.context)}:
        prefs.compute_device_type = "OPTIX"
        prefs.refresh_devices()
        devices = [d for d in prefs.devices if d.type == "OPTIX"]
        if devices:
            for dev in prefs.devices:
                dev.use = dev in devices
            scene.cycles.device = "GPU"
            return [d.name for d in devices]
    scene.cycles.device = "CPU"
    return ["CPU"]


def render_views(scene, arm, requested):
    import bpy
    from mathutils import Vector

    energies = {o: o.data.energy for o in scene.objects if o.type == "LIGHT"}
    wall = concrete()
    framing = {}
    try:
        for name in requested:
            camera(scene, name)
            rim = name.startswith("rim-")
            for light, energy in energies.items():
                ratio = {
                    "Rim strip": 2.5,
                    "Key softbox": 0.52,
                    "Fill softbox": 0.32,
                }.get(light.name, 1)
                light.data.energy = energy * (ratio if rim else 1)
            wall.hide_render = not rim
            if rim:
                target = Vector(VIEWS[name][0])
                toward = (scene.camera.location - target).normalized()
                wall.location = target - toward * 0.32
                wall.rotation_euler = toward.to_track_quat("Z", "Y").to_euler()
            bpy.context.view_layer.update()
            framing[name] = {
                "ortho_height_m": scene.camera.data.ortho_scale,
                "far_clip_m": scene.camera.data.clip_end,
                "camera_to_world": np.asarray(scene.camera.matrix_world).tolist(),
                "light_watts": {o.name: o.data.energy for o in energies},
                "concrete_wall": rim,
            }
            scene.render.filepath = str(arm / (name + ".png"))
            bpy.ops.render.render(write_still=True)
    finally:
        bpy.data.objects.remove(wall, do_unlink=True)
        for light, energy in energies.items():
            light.data.energy = energy
    return framing


def shared_head_pose(native, floor, tag):
    from mathutils import Quaternion

    if tag == "speech-frame":
        with np.load(floor / "performance.npz") as archive:
            index = 277
            controls = dict(
                zip(archive["names"].tolist(), archive["controls"][index], strict=True)
            )
            quats = {
                n: Quaternion(q)
                for n, q in zip(
                    ("head", "neck_02", "neck_01"), archive["neck"][index], strict=True
                )
            }
        return native.evaluate(controls, quats), {"source_frame_zero_based": index}
    if tag != "head-turn-35":
        raise ValueError(tag)
    reference = native.rt.global_joints(native.rt.evaluate({})[0])
    quats = {}
    for name, angle in (("neck_01", 10), ("neck_02", 10), ("head", 15)):
        basis = native.basis.T @ reference[native.neck[name], :3, :3]
        axis = np.linalg.solve(basis, [0, 0, 1])
        quats[name] = Quaternion(axis / np.linalg.norm(axis), math.radians(angle))
    result = native.evaluate({}, quats)
    raw = result[1][0].copy().reshape(-1, 10)
    for name, q in quats.items():
        if np.linalg.norm(raw[native.neck[name], 3:6]) > 1.0e-6:
            raise ValueError("Conflicting procedural rotation on the neck")
        raw[native.neck[name], 3:7] = (q.x, q.y, q.z, q.w)
    j = native.neck["head"]
    relative = (native.rt.global_joints(raw)[j] @ native.inverse[j])[:3, :3]
    world = native.basis.T @ relative @ np.linalg.inv(native.basis.T)
    yaw = float(np.rad2deg(np.arctan2(world[1, 0], world[0, 0])))
    if abs(yaw - 35) > 0.01:
        raise ValueError(f"Wrong world head yaw {yaw}")
    return result, {
        "skull_yaw_deg": yaw,
        "neck_01_deg": 10,
        "neck_02_deg": 10,
        "head_deg": 15,
    }


def prepare_arm(floor, arm, pixels, samples):
    import bpy

    floor, arm = Path(floor), Path(arm)
    scene = bpy.context.scene
    if (
        scene.get("native_dna_sha256")
        != json.loads((floor / "native-replay.json").read_text())["dna_sha256"]
    ):
        raise ValueError("The studio must contain the signed head")
    with np.load(arm / "bound.npz") as source:
        add_groom(source)
    scene["groom_sha256"] = digest(arm / "bound.npz")
    scene.render.resolution_x = scene.render.resolution_y = int(pixels)
    scene.cycles.samples = int(samples)
    scene.cycles.seed = 2087
    scene.cycles.use_animated_seed = False
    scene.render.film_transparent = False
    scene.cycles_curves.shape = "THICK_LINEAR"
    camera(scene, "front")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(arm / "studio.blend"), compress=True)


def array_hash(array):
    return hashlib.sha256(
        np.ascontiguousarray(array, dtype="<f4").tobytes()
    ).hexdigest()


def pose_assets(floor, output):
    """Resolve both motion targets directly from the self-contained DNA in native Blender."""
    from .metahuman.calibration import NativePerformer

    floor, output = Path(floor), Path(output)
    case = json.loads((floor / "case.json").read_text())
    native = NativePerformer(case["bindings"], floor / case["dna_name"], floor)
    with np.load(floor / "rest.npz") as archive:
        if not np.array_equal(archive["triangles"], native.tri["head"]):
            raise ValueError(
                "Binding and native runtime use different LOD0 triangulation"
            )
    data, receipt = {}, {}
    for tag in ("head-turn-35", "speech-frame"):
        (geom, channels, _), meta = shared_head_pose(native, floor, tag)
        data.update({tag + "_" + k: q for k, q in geom.items()})
        data[tag + "_weights"] = channels[3]
        receipt[tag] = meta
    receipt.update(
        dna_sha256=digest(floor / case["dna_name"]), runtime=native.rt.version
    )
    np.savez(output / "native-poses.npz", **data)
    (output / "native-poses.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )


def evaluate_pose(floor, tag, source, poses, rest, triangles, proof_directory=None):
    import bpy

    from .strand_binding import rooted, transport

    scene = bpy.context.scene
    if tag == "neutral":
        head = rest
    else:
        for obj in scene.objects:
            role = obj.get("riglogic_role")
            if role:
                obj.data.vertices.foreach_set("co", poses[tag + "_" + role].ravel())
                obj.data.update()
        meta = json.loads((floor / "poses/poses.json").read_text())
        sockets = {
            node["riglogic_map"]: node.outputs[0]
            for node in bpy.data.objects["head_lod0_mesh"]
            .data.materials[0]
            .node_tree.nodes
            if node.get("riglogic_map")
        }
        for key, v in zip(meta["maps"], poses[tag + "_weights"], strict=True):
            sockets[key].default_value = float(v)
        head = poses[tag + "_head"]
    report = {}
    for name in GROUPS:
        curves = scene.objects[name].data
        host, bind = source[name + "_host"], source[name + "_bind"]
        p = source[name]
        if tag != "neutral":
            p = transport(p, host, bind, rest, head, triangles)
            curves.position_data.foreach_set("vector", p.ravel())
            curves.update_tag()
        actual = np.empty_like(p)
        curves.position_data.foreach_get("vector", actual.ravel())
        if not np.array_equal(actual, p):
            raise ValueError(
                f"{name} rendered control points differ from the transported data"
            )
        radii = np.empty(actual.shape[:2], "f4")
        curves.attributes["radius"].data.foreach_get("value", radii.ravel())
        if not np.array_equal(radii, source[name + "_radius"]):
            raise ValueError(f"{name} packed radius differs")
        opt = np.empty(len(p), "i4")
        curves.attributes["material_index"].data.foreach_get("value", opt)
        if not np.array_equal(opt, source[name + "_silver"]):
            raise ValueError(f"{name} material assignments differ")
        err = np.linalg.norm(actual[:, 0] - rooted(head, triangles, host, bind), axis=1)
        if proof_directory is not None and tag != "neutral":
            proof_directory.mkdir(parents=True, exist_ok=True)
            np.save(proof_directory / (tag + "-" + name + ".npy"), actual)
        report[name] = {
            "strands": len(p),
            "points": p.shape[1],
            "silver": int(opt.sum()),
            "root_max_mm": float(err.max() * 1000),
            "detached_over_1um": int((err > 1e-6).sum()),
            "reopened_xyz_sha256": array_hash(actual),
        }
    return report


def photograph(floor, arm, requested, preview=False, pose_directory=None):
    import bpy

    floor, arm = Path(floor), Path(arm)
    pose_directory = Path(pose_directory) if pose_directory else arm.parent
    requested = requested.split(",")
    if "all" in requested:
        requested = list(VIEWS)
    if set(requested) - VIEWS.keys():
        raise ValueError(f"Unknown requested views {requested}")
    scene = bpy.context.scene
    devices = local_cycles_device(scene)
    if scene["groom_sha256"] != digest(arm / "bound.npz"):
        raise ValueError("Packed Blender curves are stale")
    target = arm / "previews" / scene["groom_sha256"][:12] if preview else arm
    target.mkdir(exist_ok=True, parents=True)
    if preview:
        scene.render.resolution_x = scene.render.resolution_y = 512
        scene.cycles.samples = 8
    with (
        np.load(arm / "bound.npz") as src,
        np.load(floor / "rest.npz") as mesh,
        np.load(pose_directory / "native-poses.npz") as poses,
    ):
        rest, triangles = mesh["xyz"], mesh["triangles"]
        info = {
            "signed_dna": scene["native_dna_sha256"],
            "groom_sha256": scene["groom_sha256"],
            "runtime": scene["native_runtime"],
            "overhead_groom_clearance_mm": overhead_clearance(src) * 1000,
            "render": {
                "size": [scene.render.resolution_x, scene.render.resolution_y],
                "samples": scene.cycles.samples,
                "model": "Chiang",
                "devices": devices,
                "geometry": scene.cycles_curves.shape,
                "projection": "orthographic",
                "display": scene.view_settings.view_transform,
                "exposure": scene.view_settings.exposure,
                "radius_units": "metres",
                "materials": {
                    m.name: {
                        key: float(n.inputs[key].default_value)
                        for key in (
                            "Melanin",
                            "Melanin Redness",
                            "Roughness",
                            "Radial Roughness",
                            "Offset",
                            "IOR",
                        )
                    }
                    for m in scene.objects["HairMain"].data.materials
                    for n in m.node_tree.nodes
                    if n.type == "BSDF_HAIR_PRINCIPLED"
                },
                "seed": scene.cycles.seed,
            },
            "poses": {},
        }
        info["poses"]["neutral"] = evaluate_pose(
            floor, "neutral", src, poses, rest, triangles
        )
        neutral = [k for k in requested if k not in ("head-turn-35", "speech-frame")]
        info["cameras"] = render_views(scene, target, neutral)
        for tag in ["head-turn-35", "speech-frame"]:
            if tag in requested:
                info["poses"][tag] = evaluate_pose(
                    floor,
                    tag,
                    src,
                    poses,
                    rest,
                    triangles,
                    None if preview else target / "deformed-points",
                )
                info["cameras"].update(render_views(scene, target, [tag]))
    (target / "studio.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


def penetration_report(floor, arm):
    """Verify exactly the reopened render coordinates, including every finite shaft segment."""
    from .strand_binding import contacts, transport

    floor, arm = Path(floor), Path(arm)
    receipt = json.loads((arm / "studio.json").read_text())
    result = {}
    with (
        np.load(floor / "rest.npz") as mesh,
        np.load(arm / "bound.npz") as src,
        np.load(arm.parent / "native-poses.npz") as poses,
    ):
        rest, triangles = mesh["xyz"], mesh["triangles"]
        for tag, groups in receipt["poses"].items():
            head = rest if tag == "neutral" else poses[tag + "_head"]
            result[tag] = {}
            for name, record in groups.items():
                points = src[name]
                if tag != "neutral":
                    points = transport(
                        points,
                        src[name + "_host"],
                        src[name + "_bind"],
                        rest,
                        head,
                        triangles,
                    )
                observed = (
                    np.load(
                        arm / "deformed-points" / (tag + "-" + name + ".npy"),
                        mmap_mode="r",
                    )
                    if tag != "neutral"
                    else points
                )
                if array_hash(observed) != record["reopened_xyz_sha256"]:
                    raise ValueError(
                        f"Stored Cycles control points changed {tag}/{name}"
                    )
                transport_error = (
                    float(np.linalg.norm(observed - points, axis=2).max()) * 1000
                )
                if transport_error > 0.001:
                    raise ValueError(
                        f"Independent native transport differs {tag}/{name}: {transport_error} mm"
                    )
                mask = contacts(observed, head, triangles)
                result[tag][name] = {
                    "independent_transport_max_mm": transport_error,
                    "centerline_triangle_hits": int(mask.sum()),
                    "crossing_strands": int(mask.any(axis=1).sum()),
                }
    (arm / "motion-contacts.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def baseline_parity(floor, output):
    from PIL import Image

    floor, output = Path(floor), Path(output)
    paths = (
        floor / "portraits/B/neutral/front.png",
        output / "bare-control.png",
        output / "bare-repeat.png",
    )
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(np.asarray(im.convert("RGBA"), dtype=np.int16))
    report = {}
    for name, first, second in (
        ("floor", images[0], images[1]),
        ("repeat", images[1], images[2]),
    ):
        delta = np.abs(first - second)
        report[name] = {
            "foreground_mean_rgb8": float(delta[first[:, :, 3] > 0, :3].mean()),
            "max_rgb8": int(delta[:, :, :3].max()),
            "alpha_max": int(delta[:, :, 3].max()),
        }
        Image.fromarray(np.uint8(np.minimum(delta[:, :, :3] * 4, 255))).save(
            output / f"bare-{name}-diff-4x.png"
        )
    (output / "bare-parity.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if (
        report["floor"]["max_rgb8"] > max(1, report["repeat"]["max_rgb8"])
        or report["floor"]["alpha_max"] != 0
    ):
        raise ValueError("Rebuilt signed head differs above the stock rendering repeat")
    return report


def compare_receipts(output):
    """Verify that the two reopened arms have identical signed base, cameras, lights, samples and optics."""
    output = Path(output)
    a, b = [
        json.loads((output / arm / "studio.json").read_text()) for arm in ("A", "B")
    ]
    complete = set(a["cameras"]) == set(b["cameras"]) == set(VIEWS)
    identical = all(
        a[k] == b[k] for k in ("signed_dna", "render", "cameras", "runtime")
    )
    result = {
        "all_14_views": complete,
        "identical_render_setup": identical,
        "arm_hashes": {"A": a["groom_sha256"], "B": b["groom_sha256"]},
        "views": list(VIEWS),
    }
    (output / "camera-parity.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    if not complete or not identical:
        raise ValueError("Incomplete or unmatched strand A/B views")
    return result


def main():
    from .trials import run_native

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("floor", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "stage", choices=("base", "prepare", "photograph", "contacts", "compare")
    )
    p.add_argument("--arm", choices=("A", "B"))
    p.add_argument("--views", default="all")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--pixels", type=int, default=1254)
    p.add_argument("--samples", type=int, default=32)
    a = p.parse_args()
    floor, out = a.floor.resolve(), a.output.resolve()
    if floor.is_relative_to(out) or out.is_relative_to(floor):
        p.error("Use an isolated output directory")
    if a.stage == "compare":
        print(compare_receipts(out))
        return
    if a.stage != "base" and not a.arm:
        p.error("Choose an arm for this stage")
    if a.stage == "contacts":
        print(penetration_report(floor, out / a.arm))
        return
    scene = None
    if a.stage == "base":
        body = "make_stage(*sys.argv[-2:]); pose_assets(*sys.argv[-2:])"
        args = [floor, out]
    elif a.stage == "prepare":
        scene = out / "studio.blend"
        body = "prepare_arm(*sys.argv[-4:])"
        args = [floor, out / a.arm, str(a.pixels), str(a.samples)]
    else:
        scene = out / a.arm / "studio.blend"
        body = f"photograph(*sys.argv[-3:], preview={a.preview!r})"
        args = [floor, out / a.arm, a.views]
    print(
        run_native(
            scene,
            "from workbench.strand_studio import make_stage, pose_assets, prepare_arm, photograph; "
            + body,
            args,
            threads=6,
            timeout=1800,
            progress_dir=out / a.arm if a.stage == "photograph" else None,
            stall_timeout=180,
        )
    )
    if a.stage == "base":
        print(baseline_parity(floor, out))


if __name__ == "__main__":
    main()
