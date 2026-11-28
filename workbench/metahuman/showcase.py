"""Reopen, render or republish a calibrated MetaHuman showcase from its private case file."""

import argparse
import hashlib
import json
from pathlib import Path

from ..trials import run_native
from .media import dialogue


def case(root, hair):
    root = Path(root).resolve(strict=True)
    rig = json.loads((root / "rig-verification/evaluation.json").read_text())
    (head,) = (root / "ue-dcc-export").glob("*/head.dna")
    if hashlib.sha256(head.read_bytes()).hexdigest() != rig["sha256"]:
        raise ValueError("DCC package differs from evaluated rig")
    paths = {
        "bindings": rig["bindings"],
        "dna": str(head.relative_to(root)),
        "hair": str(Path(hair).resolve(strict=True)),
        "dna_sha256": rig["sha256"],
        "ue_asset": json.loads((root / "sculpt-ue.json").read_text())["asset"],
        "runtime": rig["riglogic"],
        "blender": rig["blender"],
        "required_sidecars": [
            "lookdev",
            "input",
            "calibration.json",
            "anatomy.json",
            "speech.json",
            dialogue(root).name,
            "poses",
        ],
        "views": ["front", "three-quarter"],
        "resolution": 640,
        "samples": 20,
    }
    (root / "showcase.json").write_text(json.dumps(paths, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("proof", "reel", "publish"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    config = json.loads((root / "showcase.json").read_text())
    dna = root / config["dna"]
    if hashlib.sha256(dna.read_bytes()).hexdigest() != config["dna_sha256"]:
        raise ValueError("Showcase rig identity changed")
    if args.stage in ("proof", "reel"):
        mode, size, samples = (
            ("showcase-proof", 512, 28)
            if args.stage == "proof"
            else ("showcase-motion", config["resolution"], config["samples"])
        )
        print(
            run_native(
                None,
                "from workbench.metahuman.lookdev import run; run(*sys.argv[-7:-3],mode=sys.argv[-3],resolution=int(sys.argv[-2]),samples=int(sys.argv[-1]))",
                [config["bindings"], dna, root, config["hair"], mode, size, samples],
                timeout=3600,
                threads=8,
            )
        )
    if args.stage in ("reel", "publish"):
        from .movies import movies
        from .review import publish

        movies(root)
        publish(root)


if __name__ == "__main__":
    main()
