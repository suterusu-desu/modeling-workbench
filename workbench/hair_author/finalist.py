"""Run the locked-head artist groom comparison in an isolated private case directory."""

import argparse
from pathlib import Path

from ..trials import run_native
from ..tripo_workflow import packs


def case(root):
    root = Path(root).resolve(strict=True)
    cfg = packs.read(root / "case.json")
    for field in ("floor", "bakeoff", "artist_style", "artist_floor", "pack"):
        source = Path(cfg[field]).resolve(strict=True)
        if source == root or source.is_relative_to(root) or root.is_relative_to(source):
            raise ValueError("The trial must be separate from " + field)
    for dest in (
        "artist",
        "facial-hair",
        "geom-hair",
        "plates",
        "witness",
        "control",
        "repeat",
        "legacy",
        "hairline-witness",
    ):
        if not (root / dest).resolve().is_relative_to(root):
            raise ValueError("Output directory escapes case")
    inputs = [
        (Path(cfg["floor"]) / "veteran_head.dna", "dna_sha256"),
        (Path(cfg["bakeoff"]) / "artist/seated.npz", "artist_sha"),
        (Path(cfg["bakeoff"]) / "cage/carved/hair-volume-v2.glb", "cage_sha"),
    ]
    if any(packs.sha(path) != cfg[key] for path, key in inputs):
        raise ValueError("Locked source signature changed")
    return root, cfg


def run(root, stage):
    root, cfg = case(root)

    def blender(expression, progress=None):
        output = run_native(
            None,
            expression,
            [root],
            timeout=480,
            threads=8,
            progress_dir=progress,
            stall_timeout=150,
        )
        print(output)

    if stage == "face":
        from ..metahuman import finalist_bristles, finalist_pigment

        finalist_bristles.build(root)
        finalist_pigment.repair(root, cfg["suprabrow_polygon"])
    elif stage == "registration-witness":
        blender(
            "from workbench.hair_author.finalist_studio import render; render(sys.argv[-1],('front-left',),stage='control',legacy_camera=True,destination='witness')",
            root / "witness",
        )
    elif stage == "observe":
        from .finalist_camera import observe

        observe(root)
    elif stage == "register":
        from .finalist_camera import fit

        fit(root)
        blender(
            "from workbench.hair_author.finalist_studio import render;render(sys.argv[-1],stage='control')",
            root / "control",
        )
    elif stage == "artist":
        from . import finalist_fit, finalist_locks, finalist_nodes, finalist_relief

        finalist_fit.fit(root)
        finalist_relief.seat(root)
        finalist_locks.retarget(root)
        finalist_nodes.prepare(root)
        blender(
            "from workbench.hair_author.finalist_nodes import evaluate;evaluate(sys.argv[-1])"
        )
    elif stage == "qualify":
        from . import finalist_clearance, finalist_hairline

        finalist_clearance.repair(root)
        blender(
            "from workbench.hair_author.finalist_studio import render;render(sys.argv[-1],destination='hairline-witness')",
            root / "hairline-witness",
        )
        finalist_hairline.cover(root)
        finalist_clearance.repair(root, covered=True)
        finalist_clearance.export(root)
    elif stage == "render":
        blender(
            "from workbench.metahuman.eye_clearance_audit import reopened_sweep;from pathlib import Path;import json;p=Path(sys.argv[-1]);f=Path(json.loads((p/'case.json').read_text())['floor']);reopened_sweep(f,destination=p);reopened_sweep(f,performance_frames=True,destination=p)"
        )
        blender(
            "from workbench.hair_author.finalist_studio import render; p=sys.argv[-1]; render(p); [render(p,('front',),pose=v) for v in ('head-turn-35','speech','blink')]; render(p,('front',),destination='repeat'); render(p,('front-left',),legacy_camera=True,destination='legacy')",
            root,
        )
    elif stage == "review":
        from .finalist_review import publish

        publish(root)
    else:
        raise ValueError("Unknown finalist stage")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case_directory", type=Path)
    cli.add_argument(
        "stage",
        choices=(
            "face",
            "registration-witness",
            "observe",
            "register",
            "artist",
            "qualify",
            "render",
            "review",
        ),
    )
    args = cli.parse_args()
    run(args.case_directory, args.stage)
