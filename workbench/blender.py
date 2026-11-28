"""One isolated, bounded Blender process per import or edit."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def executable():
    override = os.environ.get("MODELING_BLENDER")
    if override:
        return str(Path(override).resolve(strict=True))
    found = shutil.which("blender")
    if found:
        return found
    base = (
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blender Foundation"
    )
    paths = sorted(base.glob("Blender */blender.exe"), reverse=True)
    paths += [Path("/Applications/Blender.app/Contents/MacOS/Blender")]
    for path in paths:
        if path.is_file():
            return str(path)
    raise ValueError("Set MODELING_BLENDER to your Blender executable")


def doctor():
    path = executable()
    result = subprocess.run(
        [path, "--version"], capture_output=True, text=True, timeout=15, check=True
    )
    return {"blender": path, "version": result.stdout.splitlines()[0]}


def run(job, timeout=180):
    with TemporaryDirectory(prefix="workbench-blender-") as tmp:
        folder = Path(tmp)
        env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "TRIPO_API_KEY", "FAL_KEY"):
            env.pop(key, None)
        env["PYTHONNOUSERSITE"] = "1"
        for key in ("RESOURCES", "CONFIG", "SCRIPTS", "EXTENSIONS", "DATAFILES"):
            path = folder / "profile" / key.lower()
            path.mkdir(parents=True)
            env["BLENDER_USER_" + key] = str(path)
        env["MODELING_HOST_PYTHON"] = sys.executable
        config = folder / "request.json"
        config.write_text(json.dumps(job), encoding="utf-8")
        cmd = [
            executable(),
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "-t",
            "2",
            "--python-exit-code",
            "7",
            "-P",
            str(Path(__file__).resolve()),
            "--",
            str(config),
        ]
        proc = subprocess.run(
            cmd,
            env=env,
            cwd=tmp,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        if proc.returncode:
            raise ValueError("Blender failed: " + (proc.stdout + proc.stderr)[-1800:])
        return json.loads((folder / "result.json").read_text(encoding="utf-8"))


def studio_lighting(scene, bounds, target):
    """Meter three neutral area lights in proportion to the subject's world scale."""
    import bpy
    from mathutils import Vector

    lo, hi = map(Vector, bounds)
    h = max(hi.z - lo.z, 0.001)
    center = Vector(target)
    scene.cycles.caustics_refractive = False
    scene.cycles.caustics_reflective = False
    scene.cycles.sample_clamp_indirect = 2.0
    for name, offset, width, height, power in (
        ("Key softbox", (-0.43, -1.06, 0.34), 0.18, 0.18, 31),
        ("Fill softbox", (0.68, -0.65, 0.15), 0.54, 0.70, 13),
        ("Rim strip", (0.40, 0.44, 0.64), 0.24, 0.72, 32),
    ):
        data = bpy.data.lights.new(name, "AREA")
        data.shape = "DISK" if name == "Key softbox" else "RECTANGLE"
        data.size, data.size_y, data.energy = width*h, height*h, power*h*h
        data.specular_factor = .85 if name == "Key softbox" else 0.
        data.transmission_factor = 1. if name == "Key softbox" else 0.
        light = bpy.data.objects.new(name, data)
        light.visible_glossy = name == "Key softbox"
        light.visible_transmission = name == "Key softbox"
        scene.collection.objects.link(light)
        light.location = center + Vector(offset)*h
        light.rotation_euler = (center - light.location).to_track_quat("-Z","Y").to_euler()
    tree = scene.world.node_tree
    ambient = tree.nodes.get("Background")
    ambient.inputs[0].default_value = (0.30, 0.30, 0.30, 1)
    ambient.inputs[1].default_value = 0.46
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    separate = tree.nodes.new("ShaderNodeSeparateXYZ")
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.075, 0.082, 0.087, 1)
    ramp.color_ramp.elements[1].color = (0.30, 0.32, 0.33, 1)
    background = tree.nodes.new("ShaderNodeBackground")
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(coordinates.outputs["Window"], separate.inputs[0])
    tree.links.new(separate.outputs["Y"], ramp.inputs[0])
    tree.links.new(ramp.outputs[0], background.inputs[0])
    tree.links.new(tree.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], mix.inputs[0])
    tree.links.new(ambient.outputs[0], mix.inputs[1])
    tree.links.new(background.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes.get("World Output").inputs["Surface"])


def load_asset(path):
    import bpy

    if path.suffix.lower() == ".glb":
        # The default importer adds an icosphere for bone handles; it is not asset geometry.
        bpy.ops.import_scene.gltf(filepath=str(path), disable_bone_shape=True)
    elif path.suffix.lower() == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path), use_image_search=False)
    else:
        raise ValueError("Use a GLB or FBX export")
    bpy.context.view_layer.update()


def worker(config):
    import bpy

    # Standard-library package discovery only; Blender supplies bpy, mathutils and NumPy.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from workbench import edit, inspect

    job = json.loads(config.read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if (job.get("deformation") or job.get("cage_review")) and Path(job["source"]).suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(
            filepath=str(job["source"]), load_ui=False, use_scripts=False
        )
    else:
        load_asset(Path(job["source"]))
    out = Path(job["output"])
    if "cage_review" in job:
        from workbench.cage_inspect import measure
        result = measure(out, job["cage_review"])
        (config.parent / "result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        return
    if "hero_triangles" in job or "ultra_rig_donor" in job:
        from workbench import hero

        result = (
            hero.derive(out, job["hero_triangles"], job.get("slot"))
            if "hero_triangles" in job
            else hero.bind_donor(job["ultra_rig_donor"], out)
        )
        (config.parent / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return
    if "assembly" in job:
        result = edit.assemble(job["assembly"], out)
        (config.parent / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return
    if job.get("deformation"):
        from workbench.deformation import capture

        result = capture(out)
        (config.parent / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return
    if "motion" in job:
        from workbench.face_motion import animate

        result = animate(job["motion"], out)
        (config.parent / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return
    if "poncho" in job:
        from workbench.garment import construct, review

        result = construct(job["poncho"], out)
        review(out, result)
        (config.parent / "result.json").write_text(
            json.dumps(result, allow_nan=False), encoding="utf-8"
        )
        return
    if "face_rig" in job:
        from workbench.face_native import author

        result = author(out, job["face_rig"])
        (config.parent / "result.json").write_text(
            json.dumps(result, allow_nan=False), encoding="utf-8"
        )
        return
    if job.get("edit"):
        edit.apply(job["edit"], out)
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "edited.blend"))
    result = inspect.inventory()
    if job.get("contact"):
        result["contact"] = inspect.contact(*job["contact"])
    if job.get("render", True):
        inspect.render(
            out,
            result,
            job.get("pose"),
            job.get("guide"),
            job.get("view"),
            job.get("turntable", True),
        )
    (config.parent / "result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    worker(Path(sys.argv[-1]))
