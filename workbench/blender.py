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
    base = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blender Foundation"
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
    load_asset(Path(job["source"]))
    out = Path(job["output"])
    if "face_rig" in job:
        from workbench.face_native import author
        result = author(out, job["face_rig"])
        (config.parent / "result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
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
