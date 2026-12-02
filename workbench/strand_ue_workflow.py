"""Build the private UE editor bridge and run the signed-strand transfer offline."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path


def editor_template():
    return Path(__file__).with_name("strand_ue_editor")


def build_editor(engine, workspace, timeout, sdk_root=None):
    workspace.mkdir(parents=True, exist_ok=True)
    template = editor_template()
    project = workspace / "StrandLab.uproject"
    projects = set(workspace.glob("*.uproject"))
    if projects - {project}:
        raise ValueError("Use a separate private StrandLab project directory")
    shutil.copy2(template / project.name, project)
    shutil.copytree(template / "Source", workspace / "Source", dirs_exist_ok=True)
    env = os.environ.copy()
    if sdk_root:
        env["UE_SDKS_ROOT"] = str(sdk_root)
    subprocess.run(
        [
            str(engine / "Build/BatchFiles/Build.bat"),
            "StrandLabEditor",
            "Win64",
            "Development",
            f"-Project={project}",
            "-WaitMutex",
            "-NoHotReloadFromIDE",
            "-MaxParallelActions=4",
        ],
        check=True,
        timeout=timeout,
        env=env,
    )
    return project


def editor_job(engine, project, job, log, timeout):
    if not project.is_file() or not job.is_file():
        raise FileNotFoundError(f"Missing project or job: {project} / {job}")
    env = dict(os.environ, WORKBENCH_STRAND_UE_JOB=str(job.resolve()), PYTHONUTF8="1")
    workbench_root = str(Path(__file__).resolve().parents[1])
    existing = env.get("UE_PYTHONPATH")
    env["UE_PYTHONPATH"] = os.pathsep.join((workbench_root, existing)) if existing else workbench_root
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as output:
        subprocess.run(
            [
                str(engine / "Binaries/Win64/UnrealEditor-Cmd.exe"),
                str(project.resolve()),
                "-run=pythonscript",
                f"-script={Path(__file__).with_name('strand_ue.py')}",
                "-unattended",
                "-nop4",
                "-nosplash",
                "-nullrhi",
                "-nosound",
                "-NoShaderCompile",
                "-stdout",
                "-FullStdOutLogOutput",
            ],
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=True,
            env=env,
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="command", required=True)
    build = cmd.add_parser(
        "build-editor", help="Copy and compile the isolated UE 5.8 editor module"
    )
    for key in ("engine", "workspace"):
        build.add_argument(key, type=Path)
    build.add_argument("--sdk-root", type=Path)
    build.add_argument("--timeout", type=int, default=360)
    job = cmd.add_parser(
        "editor-job",
        help="Run native extraction, target readback, binding, or facial coverage from a job JSON",
    )
    for key in ("engine", "project", "job", "log"):
        job.add_argument(key, type=Path)
    job.add_argument("--timeout", type=int, default=210)
    args = {
        "signed-target": ("floor", "archetype", "output"),
        "verify-target": ("floor", "mesh_dir"),
        "compose": ("native_bake", "mount", "rest", "output"),
        "comb": ("groups", "output"),
        "library-sheet": (
            "native_dir",
            "front_reference",
            "profile_reference",
            "output",
        ),
    }
    for name, fields in args.items():
        action = cmd.add_parser(name)
        for k in fields:
            action.add_argument(k, type=Path)
        if name == "library-sheet":
            action.add_argument("--profile-crop", nargs=4, type=float, metavar="N")
    v = p.parse_args(argv)
    if v.command == "build-editor":
        build_editor(v.engine, v.workspace, v.timeout, v.sdk_root)
    elif v.command == "editor-job":
        editor_job(v.engine, v.project, v.job, v.log, v.timeout)
    elif v.command == "signed-target":
        from .strand_ue_fit import signed_target

        return signed_target(v.floor, v.archetype, v.output)
    elif v.command == "verify-target":
        from .strand_ue_topology import compare

        return compare(v.floor, v.mesh_dir)
    elif v.command == "compose":
        from .strand_ue_fit import compose_arm

        return compose_arm(v.native_bake, v.mount, v.rest, v.output)
    elif v.command == "comb":
        from .strand_ue_comb import refine

        refine(v.groups, v.output)
    else:
        from .strand_ue_fit import library_sheet

        library_sheet(
            v.native_dir,
            [v.front_reference, v.profile_reference],
            v.output,
            [None, v.profile_crop],
        )


if __name__ == "__main__":
    result = main()
    if result is not None:
        print(json.dumps(result, indent=2))
