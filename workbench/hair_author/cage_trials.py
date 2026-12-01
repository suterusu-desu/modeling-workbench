"""Run the isolated photographic hair-method comparison from its private case."""

import argparse
from pathlib import Path

from ..trials import run_native
from ..tripo_workflow import packs


def run(root, stage, arm=None):
    root = Path(root).resolve()
    case = packs.read(root / "case.json")
    floor = Path(case["floor"]).resolve()
    if floor == root or floor in root.parents or root in floor.parents:
        raise ValueError("The scalp trial requires a separate private output directory")
    if packs.sha(floor / "veteran_head.dna") != case["dna_sha256"]:
        raise ValueError("Scalp comparison head changed")
    if stage == "carve":
        from .scan_carve import carve

        info = packs.read(root / "cage/submission.json")
        source = (root / "cage" / info["file"]).resolve(strict=True)
        if not source.is_relative_to(root) or packs.sha(source) != info["sha256"]:
            raise ValueError("Cage export differs from the recorded Studio download")
        return carve(root / "cage/carved", floor, source, Path(case["pack"]))
    if stage == "cards":
        from .cage_cards import build

        return build(root)
    if stage == "artist":
        from .cage_artist import build

        return build(root)
    if stage == "render":
        if arm not in ("cage", "clay", "cards", "artist"):
            raise ValueError("Select one physical arm to photograph")
        return run_native(
            None,
            "from workbench.hair_author.cage_photography import render; render(*sys.argv[-2:])",
            [root, arm],
            threads=8,
            timeout=600,
            progress_dir=root / arm,
            stall_timeout=150,
        )
    if stage == "review":
        from .cage_review import publish

        return publish(root)
    raise ValueError("Unknown cage trial stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_directory", type=Path)
    parser.add_argument(
        "stage", choices=["carve", "cards", "artist", "render", "review"]
    )
    parser.add_argument("--arm", choices=["cage", "clay", "cards", "artist"])
    args = parser.parse_args()
    run(args.case_directory, args.stage, args.arm)
