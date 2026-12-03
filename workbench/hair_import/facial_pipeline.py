"""Local wardrobe trials, photo-guided native beard trim, CPU comparisons and readback."""

import json
from pathlib import Path

from .pipeline import blender_call


def add_cli(commands):
    cmd = commands.add_parser(
        "facial-wardrobe",
        help="Compare and trim real UE facial grooms against a private photographic sheet",
    )
    cmd.add_argument("recipe", type=Path)
    cmd.add_argument(
        "stage", choices=("transfer", "trials", "fit", "render", "verify", "review")
    )
    cmd.add_argument("--threads", type=int, default=16)


def run(args):
    path = args.recipe.resolve(strict=True)
    root = path.parent
    if any((p / ".git").exists() for p in (root, *root.parents)):
        raise ValueError(
            "Facial wardrobe assets require a private directory outside Git"
        )
    cfg = json.loads(path.read_text(encoding="utf8"))
    threads = args.threads
    if not 1 <= threads <= 256:
        raise ValueError("Choose a positive CPU thread count")
    if args.stage == "transfer":
        from ..strand_ue_workflow import editor_job

        base = json.loads(Path(cfg["native_source_recipe"]).read_text())
        jobs = root / "jobs"
        jobs.mkdir(exist_ok=True)
        for family in dict.fromkeys(cfg["families"].values()):
            names = [n for n, f in cfg["families"].items() if f == family]
            job = jobs / (family + ".json")
            job.write_text(
                json.dumps(
                    dict(
                        base,
                        family=family,
                        candidates=names,
                        export_cards=False,
                        output=str(root / "native" / family),
                    ),
                    indent=2,
                )
            )
            editor_job(
                Path(cfg["engine"]),
                Path(cfg["ue_project"]),
                job,
                jobs / (family + ".log"),
                540,
            )
    elif args.stage == "trials":
        for name in cfg["trial_variants"]:
            blender_call(
                "facial_studio",
                "render",
                [path, name, ["right", "front", "front-right"], 24],
                scene=cfg["stock_scene"],
                threads=threads,
                timeout=540,
                progress=root / name,
            )
    elif args.stage == "fit":
        from .facial_trim import fit

        return fit(path)
    elif args.stage == "render":
        for name in cfg["render_variants"]:
            options = {
                "scene": cfg["stock_scene"],
                "threads": threads,
                "timeout": 1200,
                "progress": root / name,
            }
            blender_call(
                "facial_studio",
                "render",
                [path, name, cfg["views"], cfg["samples"]],
                **options,
            )
            if name in (cfg["baseline"], cfg["winner"]):
                blender_call(
                    "facial_studio",
                    "render",
                    [path, name, cfg["views"], 36, 1, True],
                    **options,
                )
                blender_call(
                    "facial_studio",
                    "render",
                    [path, name, ["right", "left"], 36, 1, True, True],
                    **options,
                )
                blender_call("facial_studio", "exposed_detail", [path, name], **options)
    elif args.stage == "verify":
        from .facial_check import reference_inputs, verify_poses

        (root / "inputs.json").write_text(json.dumps(reference_inputs(path), indent=2))
        verify_poses(path)
        blender_call(
            "facial_check",
            "reopen",
            [path],
            scene=cfg["stock_scene"],
            threads=threads,
            timeout=420,
        )
    elif args.stage == "review":
        from .facial_review import publish

        return publish(path)
    return {"stage": args.stage, "output": str(root)}
