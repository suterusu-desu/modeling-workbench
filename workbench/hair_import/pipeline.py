"""Run a private, local UE wardrobe export and CPU visual review from a saved recipe."""

import json
from pathlib import Path

from ..trials import run_native


def add_cli(commands):
    parser = commands.add_parser(
        "hair-wardrobe",
        help="Review locally installed artist hairstyles on a signed head",
    )
    parser.add_argument(
        "recipe",
        type=Path,
        help="Private JSON with paths, styles, winner, and reference crop",
    )
    parser.add_argument(
        "stage", choices=("survey", "transfer", "stock", "edit", "review")
    )
    parser.add_argument("--threads", type=int, default=8)


def blender_call(
    module, operation, args, *, scene=None, threads=4, timeout=900, progress=None
):
    # Blender does not inherit site-packages. Pass data through JSON and load
    # only modules from this pinned workbench install.
    expression = (
        f"import json;from workbench.hair_import.{module} import {operation};"
        f"{operation}(*json.loads(sys.argv[-1]))"
    )
    return run_native(
        scene,
        expression,
        [json.dumps(args, default=str)],
        threads=threads,
        timeout=timeout,
        progress_dir=progress,
        stall_timeout=360,
    )


def run(args):
    from ..strand_ue_workflow import editor_job
    from .adapt_fit import fit
    from .adapt_scene import prepared_card_colour
    from .archives import publish_sources
    from .cards import unpack_atlas
    from .gate import publish
    from .mattes import registered_inputs

    cfg = json.loads(args.recipe.read_text(encoding="utf8"))
    root = Path(cfg["output"]).resolve()
    if any((p / ".git").exists() for p in (root, *root.parents)):
        raise ValueError(
            "Private hair exports require a destination outside a Git checkout"
        )
    root.mkdir(exist_ok=True, parents=True)
    names = cfg["styles"]
    if not names or any(not n or not n.replace("_", "").isalnum() for n in names):
        raise ValueError("Expected local UE wardrobe asset names")
    stage = args.stage
    threads = args.threads
    if not 1 <= threads <= 256:
        raise ValueError("Select a positive CPU thread budget")

    def job(label, params):
        d = root / "jobs"
        d.mkdir(exist_ok=True)
        path = d / (label + ".json")
        path.write_text(json.dumps(params, default=str, indent=2))
        editor_job(
            Path(cfg["engine"]),
            Path(cfg["ue_project"]),
            path,
            root / (label + ".log"),
            900,
        )

    if stage == "survey":
        library = (
            Path(cfg["engine"])
            / "Plugins/MetaHuman/MetaHumanCharacter/Content/Optional/Grooms/GroomAssets/Hair"
        )
        job(
            "wardrobe",
            {
                "wardrobe_survey": True,
                "styles": sorted(p.name for p in library.iterdir() if p.is_dir()),
                "output": root / "wardrobe",
            },
        )
        return {"inventory": str(root / "wardrobe/styles.json")}
    face = Path(cfg["face"])
    floor = Path(cfg["floor"])
    if stage == "transfer":
        run_native(
            None,
            "from workbench.strand_ue_fit import signed_target;signed_target(*sys.argv[-3:])",
            [floor, cfg["archetype_geometry"], root / "mesh"],
            timeout=300,
        )
        signed = json.loads((root / "mesh/target.json").read_text())
        job(
            "bind",
            {
                "positions": root / "mesh/signed-target.f32",
                "dna": cfg["dna"],
                "target_name": "Signed_" + signed["dna_sha256"][:16],
                "archetype": cfg["archetype_asset"],
                "output": root / "baked",
                "candidates": names,
                "export_cards": True,
            },
        )
        job(
            "atlas",
            {"card_textures": True, "output": root / "atlas", "candidates": names},
        )
    cams = face / "studio-cameras.json"
    box = cfg["macro_box"]
    winner = cfg["winner"]
    if winner not in names:
        raise ValueError("The chosen style must be a stock comparison participant")
    if stage == "stock":
        for name in names:
            unpack_atlas(root / "atlas" / name)
            publish_sources(root, name)
            for kind, ext in (("cards", "glb"), ("strands", "abc")):
                out = root / name / kind
                blender_call(
                    "studio",
                    "prepare",
                    [root, name, face, kind, cfg.get("samples", 64)],
                    threads=threads,
                    timeout=3000,
                    progress=out,
                )
                blender_call(
                    "studio",
                    "macro",
                    [root, name, face, kind, box],
                    scene=out / "fitted.blend",
                    threads=threads,
                )
                blender_call(
                    "interchange",
                    "bind_asset",
                    [
                        out / ("hair." + ext),
                        floor / "poses/neutral.npz",
                        floor / "pose-topology.npz",
                        out / "reopen",
                        None,
                        None,
                        False,
                    ],
                    threads=threads,
                )
            blender_call("archives", "export_guides", [root, name], threads=threads)
            strands = root / name / "strands"
            native = [p.stem for p in (root / name / "native").glob("*_strands.bin")]
            blender_call(
                "mattes",
                "render",
                [strands / "matte", cams, native],
                scene=strands / "fitted.blend",
                threads=threads,
            )
        blender_call("witness", "verify_scenes", [root, face, names], threads=threads)
    if stage in {"edit", "review"}:
        registered_inputs(
            root,
            cfg["reference"],
            cfg["reference_mattes"],
            cfg.get("reference_mask_pattern", "{view}.png"),
            verify_only=stage == "review",
        )
    if stage == "edit":
        fit(root, winner, cams)
        prepared_card_colour(root, winner)
        edit = root / winner / "roll-02-edit"
        for kind in ("cards", "strands"):
            out = edit / kind
            blender_call(
                "adapt_scene",
                "make",
                [root, winner, face, kind, box],
                scene=root / winner / kind / "fitted.blend",
                threads=threads,
                timeout=3000,
                progress=out,
            )
        out = edit / "strands"
        blender_call(
            "finish",
            "sculpt_copy",
            [out / "sculpt.blend"],
            scene=out / "artist-editable.blend",
            threads=threads,
        )
        native = [p.stem for p in (root / winner / "native").glob("*_strands.bin")]
        blender_call(
            "mattes",
            "render",
            [out / "matte", cams, native],
            scene=out / "artist-editable.blend",
            threads=threads,
        )
    if stage == "review":
        blender_call(
            "witness", "verify_scenes", [root, face, names, winner], threads=threads
        )
        return publish(root, Path(cfg["reference"]), names, winner, box)
    return {"stage": stage, "output": str(root)}
