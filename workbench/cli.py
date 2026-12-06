"""Offline modeling workbench command line."""

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import httpx

from . import blender, export_bureau, review_ui, skills, tripo, turnaround
from . import workspace as ws


def candidate(root, key=None):
    state = ws.read(root)
    choices = state["candidates"]
    if key in choices:
        return key
    if key is None:
        if state["selected"]:
            return state["selected"]
        if len(choices) == 1:
            return next(iter(choices))
    raise ValueError("Select a candidate in review or supply its full --candidate ID")


def inspection(root, key=None):
    state = ws.read(root)
    path = ws.local(root, state["candidates"][candidate(root, key)]["report"])
    return json.loads(path.read_text(encoding="utf-8"))


async def api(args):
    async with tripo.OpenAPI(args.key_file) as client:
        if args.api_op == "submit":
            return await client.multiview(args.root, args.model, args.quad)
        if args.api_op == "status":
            return await client.status(args.task_id)
        if args.api_op == "collect":
            return await client.collect(args.root, args.task_id)
        return await client.postprocess(
            args.api_op, args.task_id, getattr(args, "face_limit", 5000)
        )


def parser():
    app = argparse.ArgumentParser(description=__doc__)
    commands = app.add_subparsers(dest="cmd", required=True)
    from .hair_import.commands import add_cli as add_hair_import
    add_hair_import(commands)
    from .hair_import.asset_pipeline import add_cli as add_hero_hair
    add_hero_hair(commands)
    from .hair_import.pipeline import add_cli as add_wardrobe
    add_wardrobe(commands)
    from .hair_import.facial_pipeline import add_cli as add_facial_wardrobe
    add_facial_wardrobe(commands)
    from .hair_author.pipeline import add_cli as add_hair_cli
    from .hero_qa import add_cli as add_hero_qa
    from .mesh_untangle import add_cli as add_mesh_untangle
    from .tripo_workflow.commands import add_cli as add_pack_cli
    add_pack_cli(commands)
    add_hair_cli(commands)
    from .hair_author.pipeline import add_shell_cli
    add_shell_cli(commands)
    add_hero_qa(commands)
    add_mesh_untangle(commands)
    prototype = commands.add_parser(
        "hair-engine", help="Deprecated procedural scalp trials; use hero-hair for realistic characters",
        description="Replay a legacy procedural scalp trial. Use workbench hero-hair to fit artist assets on realistic heroes."
    )
    prototype.add_argument("root", type=Path)
    prototype.add_argument(
        "stage", choices=("all", "register", "geometry", "studio", "review")
    )
    prototype.add_argument("--device", choices=("auto", "cpu"), default="auto")
    from .likeness_audit.__main__ import arguments as audit_arguments

    audit_arguments(
        commands.add_parser(
            "likeness-audit",
            help="Measure a candidate against its original photo packet",
        )
    )
    skills.add_cli(commands)
    commands.add_parser("doctor", help="Locate and execute Blender")

    def project(name, help_text):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("root", type=Path, help="Private workspace folder")
        return p

    project("init", "Create or reopen a private project")
    project("status", "Read project state")
    project("concept", "Prepare the reference and ImageGen prompt").add_argument(
        "image", type=Path
    )
    project(
        "turnaround", "Register a generated 4×2 sheet or eight named PNGs"
    ).add_argument("source", type=Path)
    ingest = project(
        "ingest", "Inspect a local Studio export and render its CPU turntable"
    )
    ingest.add_argument("source", type=Path)
    ingest.add_argument("--label")
    ingest.add_argument("--slot", choices=("body", "head", "garment"))
    project(
        "inspect", "Read geometry, weights, materials and rig measurements"
    ).add_argument("--candidate")
    p = project("concept-lock", "Render registered mesh guides and project concept pigment into UV space")
    p.add_argument("specification")
    p.add_argument("stage", choices=("guides", "requests", "project", "check"))
    p = project("metahuman-canonical", "Bake and review a native LOD0 DNA character")
    p.add_argument("specification")
    p.add_argument("stage", nargs="?", default="canonical", choices=("canonical","bake","direct-bake","local-plan","local-bake","local-material","groom","skin-check","identity-material","identity-probe","identity-solve","identity-measure","proof","reel","publish"))
    p = project("metahuman", "Evaluate a realistic-human DNA rig in isolated Blender")
    p.add_argument("dna", type=Path)
    p.add_argument("--bindings", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    from .metahuman.scan_pipeline import STAGES
    p = project("metahuman-scan", "Fit, shade, and compare an isolated mesh Identity export")
    p.add_argument("specification")
    p.add_argument("stage", choices=STAGES)
    p = project(
        "derive-part",
        "Build a runtime mesh from a segmented source and bake tangent normals",
    )
    p.add_argument("candidate")
    p.add_argument("--triangles", type=int, required=True)
    p = project("assemble", "Preview the selected parts with a tunable collar fit")
    p.add_argument("fit", type=Path)
    for part in ("body", "head", "garment"):
        p.add_argument("--" + part)
    p = project(
        "face-motion",
        "Drive facial morphs from timed coefficients or a tracked portrait video",
    )
    p.add_argument("input", type=Path)
    p.add_argument("--candidate")
    p.add_argument(
        "--model", type=Path, help="MediaPipe Face Landmarker task for video inputs"
    )
    p.add_argument("--fps", type=int, default=30)
    p = project(
        "poncho",
        "Fit a separate rain shell to a face-tested candidate and render both layers",
    )
    p.add_argument("--candidate")
    p.add_argument(
        "garment", type=Path, help="Isolated garment GLB exported from segmentation"
    )
    p.add_argument("--style", choices=("frosted", "matte"), required=True)
    p = project("pose", "Render a reversible, named local-axis bone rotation")
    p.add_argument("--candidate")
    p.add_argument("--rig", required=True)
    p.add_argument("--bone", required=True)
    p.add_argument("--axis", choices=list("XYZ"), required=True)
    p.add_argument("--degrees", type=float, required=True)
    p = project("edit", "Apply explicit edits to an isolated Blender copy")
    p.add_argument("spec", type=Path, help="JSON edit specification")
    p.add_argument("--candidate")
    p = project("overlay", "Compare a registered guide wire with the candidate")
    p.add_argument("guide", type=Path)
    p.add_argument("--candidate")
    p = project("view", "Render an orthographic view in Blender world coordinates")
    p.add_argument("--candidate")
    p.add_argument("--azimuth", type=float, required=True)
    p.add_argument("--elevation", type=float, default=0)
    p.add_argument("--target", nargs=3, type=float)
    p.add_argument("--width", type=float)
    p = project(
        "contact", "Measure evaluated triangle intersections between two objects"
    )
    p.add_argument("objects", nargs=2)
    p.add_argument("--candidate")
    p = project("review", "Open the private loopback review board")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p = commands.add_parser("export-hero", help="Write a private DNA hero pack and run Bureau's CPU admission")
    p.add_argument("case", help="Private workbench.hero-export/1 JSON")
    p.add_argument("--threads", type=int, choices=range(1, 9), default=2)
    p.add_argument(
        "--strict-qa",
        action="store_true",
        help="Fail export before publication if exact CPU mesh QA exceeds configured defect thresholds",
    )
    p = commands.add_parser("export-plan", help="Inspect Bureau export contracts")
    p.add_argument("kind", choices=export_bureau.CONTRACTS)
    p = commands.add_parser(
        "api", help="Optional separately billed Tripo OpenAPI operations"
    )
    p.add_argument(
        "--key-file",
        type=Path,
        help="Read a secret from this local file instead of TRIPO_API_KEY",
    )
    ops = p.add_subparsers(dest="api_op", required=True)
    submit = ops.add_parser(
        "submit",
        help="Upload the four approved cardinal views and create one paid task",
    )
    submit.add_argument("root", type=Path)
    submit.add_argument("--model", required=True, help="Exact API model ID from Tripo")
    submit.add_argument("--quad", action="store_true")
    for name in ("status", "collect", "rig", "segment", "texture", "retopo"):
        op = ops.add_parser(name)
        if name == "collect":
            op.add_argument("root", type=Path)
        op.add_argument("task_id")
        if name == "retopo":
            op.add_argument("--face-limit", type=int, default=5000)
    return app


def execute(args):
    if args.cmd in {
        "tripo-pack", "tripo-qa", "tripo-handoff", "tripo-ingest-batch", "tripo-bakeoff"
    }:
        from .tripo_workflow.commands import execute as execute_pack
        return execute_pack(args)
    match args.cmd:
        case "hair-import":
            from .hair_import.commands import run
            return run(args)
        case "hero-hair":
            from .hair_import.asset_pipeline import run
            return run(args)
        case "hair-wardrobe":
            from .hair_import.pipeline import run
            return run(args)
        case "facial-wardrobe":
            from .hair_import.facial_pipeline import run
            return run(args)
        case "likeness-audit":
            from .likeness_audit.__main__ import execute as likeness
            return likeness(args)
        case "hair-from-shell" | "hair-refine-4view" | "hair-shell-nodes":
            from .hair_author.pipeline import run_shell_cli
            return run_shell_cli(args)
        case "hero-qa":
            from .hero_qa import run_cli as run_hero_qa
            return run_hero_qa(args)
        case "mesh-untangle":
            from .mesh_untangle import run_cli as run_mesh_untangle
            return run_mesh_untangle(args)
        case "hair-engine":
            from .hair_engine.pipeline import run as prototype
            return prototype(args.root,args.stage,args.device)
        case "hair":
            if args.hair_stage == "photo":
                from .hair_author.photo_pass import run as photo
                return {"passed": photo(args.stage, args.face_case, args.output)}
            from .hair_author.pipeline import run
            return run(args.root,args.hair_stage,args.case,getattr(args,"operation",None))
        case "skill":
            return skills.execute_cli(args)
        case "doctor":
            return blender.doctor()
        case "init":
            return ws.init(args.root)
        case "status":
            return ws.read(args.root)
        case "concept":
            return turnaround.prepare(args.root, args.image)
        case "turnaround":
            return turnaround.register(args.root, args.source)
        case "ingest":
            return tripo.ingest(args.root, args.source, args.label, args.slot)
        case "concept-lock":
            from .concept_lock import run
            return run(args.root, args.specification, args.stage)
        case "metahuman-canonical":
            from .metahuman.pipeline import run
            return run(args.root,args.specification,args.stage)
        case "metahuman":
            from .metahuman import evaluate
            return evaluate(args.root, args.dna, args.bindings, args.output)
        case "metahuman-scan":
            from .metahuman.scan_pipeline import run
            return run(args.root, args.specification, args.stage)
        case "inspect":
            return inspection(args.root, args.candidate)
        case "derive-part":
            from .assembly import derive_part

            return derive_part(args.root, args.candidate, args.triangles)
        case "assemble":
            from .assembly import trial

            parts = dict(ws.read(args.root)["selected_parts"])
            parts.update(
                {
                    s: getattr(args, s)
                    for s in ("body", "head", "garment")
                    if getattr(args, s)
                }
            )
            return trial(
                args.root, parts, json.loads(args.fit.read_text(encoding="utf-8-sig"))
            )
        case "face-motion":
            from .face_motion import publish

            return publish(
                args.root,
                candidate(args.root, args.candidate),
                args.input,
                args.model,
                args.fps,
            )
        case "poncho":
            from .layer_trial import build

            return build(
                args.root,
                candidate(args.root, args.candidate),
                args.garment,
                translucent=args.style == "frosted",
            )
        case "pose":
            pose = {
                key: getattr(args, key) for key in ("rig", "bone", "axis", "degrees")
            }
            return tripo.trial(
                args.root, candidate(args.root, args.candidate), pose=pose
            )
        case "edit":
            spec = json.loads(args.spec.read_text(encoding="utf-8-sig"))
            return tripo.trial(
                args.root, candidate(args.root, args.candidate), edit=spec
            )
        case "overlay":
            return tripo.trial(
                args.root, candidate(args.root, args.candidate), guide=args.guide
            )
        case "view":
            view = {
                k: v
                for k in ("azimuth", "elevation", "target", "width")
                if (v := getattr(args, k)) is not None
            }
            return tripo.trial(
                args.root, candidate(args.root, args.candidate), view=view
            )
        case "contact":
            result = tripo.trial(
                args.root, candidate(args.root, args.candidate), contact=args.objects
            )
            return json.loads(
                ws.local(args.root, result["report"]).read_text(encoding="utf-8")
            )["contact"]
        case "review":
            return review_ui.serve(args.root, args.port, not args.no_browser)
        case "export-hero":
            return export_bureau.export_hero(
                args.case, args.threads, strict_qa=args.strict_qa
            )
        case "export-plan":
            return export_bureau.plan(args.kind)
        case "api":
            return asyncio.run(api(args))


def main():
    args = parser().parse_args()
    try:
        result = execute(args)
        if result is not None:
            print(json.dumps(result, indent=2, ensure_ascii=True))
        gated = (
            args.cmd in ("tripo-qa", "likeness-audit")
            or (args.cmd == "hair" and args.hair_stage == "photo")
            or (args.cmd == "mesh-untangle" and args.untangle_op in ("audit", "repair"))
            or (args.cmd == "hero-qa" and args.strict_qa)
        )
        if (gated or (args.cmd=="hair-engine" and args.stage in ("review","all"))) and not result["passed"]:
            sys.exit(2)
    except httpx.HTTPError:
        sys.exit(
            "Tripo transport failed. Check account task history before repeating a submission."
        )
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
