"""Project-bound adapters for the four vendored authoring skills."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import blender, workspace
from .provider import GRANT

HERE = Path(__file__).resolve().parent
ENTRY = {
    "image-to-sculpt": "i2s.py",
    "blockout-to-real": "b2r.py",
    "multiview-to-real": "mvb2r.py",
}
ORIGINS = ("original-art", "own-greybox", "non-metahuman-mesh")


def skill_list():
    """List the installed MIT authoring skills and pinned upstream revisions."""
    return json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))


def skill_info(name: str):
    """Locate the manual, lessons, executable helpers, license and credits."""
    catalog = skill_list()
    if name not in catalog:
        raise ValueError(f"Unknown authoring skill {name!r}")
    folder = HERE / name
    scripts = sorted(
        p.stem for p in (folder / "scripts").glob("*.py") if p.stem != "integ_common"
    )
    return {
        **catalog[name],
        "name": name,
        "manual": str(folder / "SKILL.md"),
        "lessons": str(folder / "references/lessons.md"),
        "license_file": str(folder / "LICENSE"),
        "credits": str(folder / "CREDITS.md"),
        "scripts": scripts,
    }


def _lowpoly_new(root, case, args):
    if len(args) != 2 or args[0] != "--input":
        raise ValueError("Use new --input project-relative-reference.png")
    source = workspace.local(root, args[1])
    from PIL import Image

    with Image.open(source) as im:
        if im.format != "PNG":
            raise ValueError("Supply a native PNG reference for the low-poly contract")
        im.verify()
    case.mkdir(parents=True, exist_ok=False)
    for name in ("reference", "contract", "variants", "outputs", "proxy"):
        (case / name).mkdir()
    (case / "contract/vocabulary.json").write_text(
        json.dumps(
            {
                "regions": ["surface"],
                "materials": ["base"],
                "sharp_landmarks": [],
                "fuzzy_landmarks": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (case / "contract/scene.json").write_text(
        json.dumps({"materials_linear_rgb": {"base": [0.4, 0.4, 0.4]}}, indent=2),
        encoding="utf-8",
    )
    target = case / "reference/reference.png"
    shutil.copyfile(source, target)
    (case / "reference/provenance.json").write_text(
        json.dumps(
            {
                "source": args[1],
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"case": str(case), "reference": str(target)}


def _check_paths(root, tokens):
    """Resolve path-bearing tokens against the project, including existing symlinks."""
    for token in tokens:
        val = (
            token.partition("=")[2]
            if token.startswith("--") and "=" in token
            else token
        )
        path = Path(val)
        if not val or val.startswith("-") or "\x00" in val:
            continue
        if path.drive or path.root or ".." in path.parts or val.startswith("~"):
            raise ValueError("Use project-relative files in authoring skill arguments")
        if len(val) < 240 or "/" in val or "\\" in val:
            workspace.local(root, val)
        if any(
            "metahuman" in p.lower() or p.lower().endswith((".dna", ".uasset"))
            for p in path.parts
        ):
            raise ValueError(
                "Epic MetaHuman assets and their renders cannot enter these lanes"
            )


def run(
    root,
    name,
    case,
    arguments,
    *,
    authorize_fal=False,
    max_calls=0,
    key_file=None,
    source_origin=None,
):
    """Run a named upstream stage in a private v2 project with a bounded fal grant."""
    info = skill_info(name)
    root = Path(root).resolve()
    workspace.read(root)
    _check_paths(root, [case, *arguments])
    case_path = workspace.local(root, case)
    if case_path == root:
        raise ValueError("Use a separate case directory in the project")
    args = list(arguments)
    stage = args.pop(0) if args else "--help"
    if any(arg.split("=", 1)[0] == "--case" for arg in args):
        raise ValueError("Use the case directory bound to this invocation")
    if authorize_fal:
        if (
            name not in ENTRY
            or type(max_calls) is not int
            or max_calls < 1
            or source_origin not in ORIGINS
        ):
            raise ValueError(
                "Paid stages require an approved source origin and a positive maximum call count"
            )
    elif max_calls or key_file:
        raise ValueError(
            "A key file or paid budget requires explicit fal authorization"
        )
    scripts = HERE / name / "scripts"
    if name == "image-to-lowpoly":
        if stage in ("--help", "-h", "help"):
            return {
                "commands": ["new --input PNG", *info["scripts"]],
                "manual": info["manual"],
            }
        if stage == "new":
            return _lowpoly_new(root, case_path, args)
        if stage not in info["scripts"]:
            raise ValueError("Select a listed low-poly helper and the bound case")
        path = scripts / (stage + ".py")
        if stage in ("assemble_variant", "render_variant"):
            command = [
                blender.executable(),
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(path),
                "--",
                *args,
            ]
        else:
            command = [sys.executable, str(path), *args]
    else:
        general = {"--help", "-h", "help", "--version", "doctor", "imagine"}
        if name == "blockout-to-real":
            general.update(("render", "inspect"))
        command = [sys.executable, str(scripts / ENTRY[name]), stage]
        if stage not in general:
            command.append(str(case_path))
        command.extend(args)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("FAL_", "TRIPO_", "LOWPOLY_"))
        and k not in (GRANT, "PYTHONHOME", "PYTHONPATH")
    }
    env.update(
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        PYTHONDONTWRITEBYTECODE="1",
        B2R_PYTHON=sys.executable,
        MVB2R_PYTHON=sys.executable,
        LOWPOLY_PYTHON=sys.executable,
        LOWPOLY_CASE=str(case_path),
        PYTHONPATH=str(HERE.parent.parent),
    )
    try:
        env["BLENDER"] = blender.executable()
    except ValueError:
        if stage not in ("-h", "--help", "help", "doctor", "status"):
            raise
    with TemporaryDirectory(prefix="workbench-authoring-") as tmp:
        if authorize_fal:
            key = (
                Path(key_file).read_text(encoding="utf-8-sig").strip()
                if key_file
                else os.environ.get("FAL_KEY")
            )
            if not key:
                raise ValueError("Provide FAL_KEY or an explicit local key file")
            grant = Path(tmp) / "fal.json"
            grant.write_text(json.dumps({"remaining": max_calls}), encoding="utf-8")
            env.update(FAL_KEY=key)
            env[GRANT] = str(grant)
        proc = subprocess.run(
            command,
            check=False,
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=7200,
        )
        output = proc.stdout[-16000:]
        if authorize_fal:
            output = output.replace(key, "[redacted]")
        if proc.returncode:
            raise ValueError(f"{name} exited {proc.returncode}\n{output}")
        return {
            "skill": name,
            "case": case,
            "output": output,
            "fal_attempts": max_calls - json.loads(grant.read_text())["remaining"]
            if authorize_fal
            else 0,
        }


def add_cli(commands):
    ops = commands.add_parser(
        "skill", help="Discover and run the vendored authoring skills"
    ).add_subparsers(dest="operation", required=True)
    ops.add_parser("list")
    ops.add_parser("info").add_argument("name")
    p = ops.add_parser(
        "run",
        description="Put Workbench options before NAME PROJECT CASE, then pass the upstream stage and its options.",
    )
    p.add_argument("--authorize-fal", action="store_true")
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--key-file", type=Path)
    p.add_argument("--source-origin", choices=ORIGINS)
    p.add_argument("name")
    p.add_argument("root", type=Path)
    p.add_argument("case")
    p.add_argument("arguments", nargs=argparse.REMAINDER)


def execute_cli(args):
    if args.operation == "list":
        return skill_list()
    if args.operation == "info":
        return skill_info(args.name)
    return run(
        args.root,
        args.name,
        args.case,
        args.arguments,
        authorize_fal=args.authorize_fal,
        max_calls=args.max_calls,
        key_file=args.key_file,
        source_origin=args.source_origin,
    )
