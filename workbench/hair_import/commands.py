"""Local hair ingestion entry point. Inputs must already have a declared head-space placement."""

import json
from pathlib import Path

from ..trials import run_native


def add_cli(commands):
    parser = commands.add_parser(
        "hair-import", help="Bind authored cards or strands to a head"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "head", type=Path, help="Neutral head NPZ with head vertices, in local metres"
    )
    parser.add_argument(
        "topology", type=Path, help="LOD0 NPZ with head triangle indices"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--object", action="append", dest="objects")
    parser.add_argument(
        "--transform", type=Path, help="JSON 4x4 asset-to-head affine matrix"
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Write attachments and checks only"
    )


def run(args):
    from .asset_scene import private_path
    xf = json.loads(args.transform.read_text()) if args.transform else None
    paths = [
        str(private_path(p)) for p in (args.source, args.head, args.topology, args.output)
    ]
    run_native(
        None,
        "import json; from workbench.hair_import.interchange import bind_asset; "
        "a=json.loads(sys.argv[-1]);bind_asset(*a['paths'],a['objects'],a['xf'],write_asset=a['write'])",
        [
            json.dumps(
                {
                    "paths": paths,
                    "objects": args.objects,
                    "xf": xf,
                    "write": not args.verify_only,
                }
            )
        ],
        timeout=1200,
        threads=4,
    )
    return json.loads((args.output / "binding.json").read_text())
