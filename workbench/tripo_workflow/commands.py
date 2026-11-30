"""Command surface for the offline reference-to-mesh comparison."""

from pathlib import Path

from .packs import SLOTS


def add_cli(commands):
    for name, help_text in (
        (
            "tripo-pack",
            "Bind original art, prepare native prompts and normalize registered views",
        ),
        (
            "tripo-qa",
            "Measure the current normalized pack and publish native detail crops",
        ),
        ("tripo-handoff", "Prepare verified inputs for direct Studio Canvas operation"),
        (
            "tripo-ingest-batch",
            "Register raw GLBs with provider tags and content hashes",
        ),
        (
            "tripo-bakeoff",
            "Photograph registered candidates under overcast and clay lighting",
        ),
    ):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("root", type=Path)
        if name == "tripo-ingest-batch":
            p.add_argument("manifest", type=Path)
            p.add_argument("--seam-mm", type=float)
            continue
        if name == "tripo-bakeoff":
            p.add_argument(
                "slot",
                choices=SLOTS,
                nargs="?",
                help="Omit to compare all registered slots; accepts <slot>__<generator>.glb or manifest.json in candidates/tripo-v2-inbox",
            )
        else:
            p.add_argument("slot", choices=SLOTS)
        if name == "tripo-pack":
            ops = p.add_subparsers(dest="pack_stage", required=True)
            init = ops.add_parser("init")
            init.add_argument("original_id")
            init.add_argument(
                "--design",
                type=Path,
                help="Owner-designated original wardrobe concept under concepts/",
            )
            init.add_argument("--design-sha256", help="Locked concept file digest")
            init.add_argument(
                "--subject", help="Character or object appearance for this slot"
            )
            request = ops.add_parser("request")
            request.add_argument("view")
            record = ops.add_parser("record")
            record.add_argument("view")
            record.add_argument("native_file", type=Path)
            record.add_argument("prompt_file", type=Path)
            for action in (request, record):
                action.add_argument(
                    "--anchor",
                    choices=("front", "left", "back", "right"),
                    help="Use a registered wardrobe view as the camera-scale reference",
                )
            ops.add_parser("normalize").add_argument("--size", type=int, default=1254)
        if name == "tripo-bakeoff":
            p.add_argument("--references", type=Path)
            p.add_argument(
                "--provider-error",
                type=Path,
                action="append",
                help="Project-relative HTTP or Canvas terminal receipt for this slot (repeatable)",
            )
            p.add_argument("--calibration", type=Path)
            p.add_argument("--resolution", type=int, default=512)
            p.add_argument("--samples", type=int, default=48)


def execute(args):
    from . import packs

    if args.cmd == "tripo-ingest-batch":
        from .ingest import ingest_batch

        return ingest_batch(args.root, args.manifest, seam_mm=args.seam_mm)
    if args.cmd == "tripo-bakeoff":
        from .bakeoff import run_bakeoff

        return run_bakeoff(
            args.root,
            args.slot,
            references=args.references,
            provider_error=args.provider_error,
            calibration=args.calibration,
            resolution=args.resolution,
            samples=args.samples,
        )
    if args.cmd == "tripo-qa":
        from .qa import run

        return run(args.root, args.slot)
    if args.cmd == "tripo-handoff":
        from .handoff import publish

        return publish(args.root, args.slot)
    if args.pack_stage == "init":
        return packs.initialize(
            args.root,
            args.slot,
            args.original_id,
            subject=args.subject,
            design=args.design,
            design_sha256=args.design_sha256,
        )
    if args.pack_stage == "normalize":
        from .normalize import normalize_pack

        return normalize_pack(args.root, args.slot, size=args.size)
    if args.pack_stage == "record":
        return packs.record_native(
            args.root,
            args.slot,
            args.view,
            args.native_file,
            packs.native_output_root(),
            args.prompt_file.read_text(encoding="utf8"),
            anchor=args.anchor,
        )
    spec = packs.read(packs.pack(args.root, args.slot) / "pack.json")
    stage = (
        "Make one four-panel horizontal strip: front | left | back | right, aligned to one scale."
        if args.view == "sheet"
        else f"Make one native square photograph of the {args.view} view, at least 1254 pixels per side. "
        + (
            f"Match the scale of the last reference, the {args.anchor} view."
            if args.anchor
            else "The last reference is its strip cell."
        )
    )
    return {
        "provider": "native-codex",
        "references": [
            str(p)
            for p in packs.input_paths(
                args.root, args.slot, args.view, anchor=args.anchor
            )
        ],
        "prompt": " ".join([stage, spec["camera"], spec["frame"], spec["subject"]]),
    }
