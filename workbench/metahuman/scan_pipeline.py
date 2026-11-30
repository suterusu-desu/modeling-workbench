"""Reproduce local material and pose stages of an isolated UE mesh Identity export."""

import json
from pathlib import Path

from ..trials import fingerprint, run_native
from ..workspace import local

STAGES = ("fit", "transfer", "materials", "probe", "render", "review")


def run(project, specification, stage):
    project = Path(project).resolve()
    spec = local(project, specification).resolve(strict=True)
    root = spec.parent
    cfg = json.loads(spec.read_text())
    if spec.name != "pass.json" or stage not in STAGES:
        raise ValueError("Expected a scan pass.json and a supported local stage")
    floor = Path(cfg["floor"]).resolve()
    if root == floor or root in floor.parents or floor in root.parents:
        raise ValueError(
            "The working scan and comparison floor require isolated folders"
        )
    configured_source = Path(cfg["source"])
    source = local(
        project,
        configured_source.relative_to(project)
        if configured_source.is_absolute()
        else configured_source,
    )
    if fingerprint(source) != cfg["source_sha256"]:
        raise ValueError("The registered source scan changed")
    capture = json.loads((root / "input/export.json").read_text())
    if (
        Path(capture["source"]).resolve() != source.resolve()
        or capture["sha256"] != cfg["source_sha256"]
    ):
        raise ValueError("The UE capture and scan pass bind different sources")
    if stage == "fit":
        for code in (
            "from workbench.metahuman.scan_calibration import fit; fit(sys.argv[-1])",
            "from workbench.metahuman.scan_clearance import bake; from workbench.metahuman.scan_bake import poses; from workbench.metahuman.scan_lids import inspect; bake(sys.argv[-1]); poses(sys.argv[-1]); inspect(sys.argv[-1])",
            "from workbench.metahuman.scan_bake import poses; poses(sys.argv[-1],verify=True)",
        ):
            run_native(None, code, [root], threads=8, timeout=600)
    elif stage == "transfer":
        from .scan_normals import transfer
        from .scan_photos import prepare

        run_native(
            None,
            "from workbench.metahuman.scan_bake import bake; bake(sys.argv[-1])",
            [root],
            threads=8,
            timeout=900,
        )
        transfer(root)
        prepare(project, root)
        from .scan_lid_fill import fill

        fill(root)
    elif stage == "materials":
        from . import scan_photos, skin_detail

        dcc = next((root / "ue-dcc-export").glob("*/head.dna")).parent
        skin_detail.prepare(dcc / "Maps/Head_Normal.png", root / "lookdev")
        skin_detail.match_hidden_skin(
            dcc / "Maps/Head_Basecolor.png",
            root / "photography/albedo.png",
            root / "lookdev/fallback-albedo.png",
        )
        scan_photos.iris(root, project, dcc)
    elif stage == "probe":
        from .scan_review import calibrate

        run_native(
            None,
            "from workbench.metahuman.scan_portraits import render; render(sys.argv[-1],'overcast','probe')",
            [root],
            threads=8,
            timeout=240,
        )
        calibrate(root)
    elif stage == "render":
        for arm, light in (
            ("full", "overcast"),
            ("full", "raking"),
            ("cage", "overcast"),
            ("v1", "overcast"),
        ):
            run_native(
                None,
                "from workbench.metahuman.scan_portraits import render; render(*sys.argv[-3:])",
                [root, light, arm],
                threads=8,
                timeout=900,
                progress_dir=root / "renders",
                stall_timeout=180,
            )
    else:
        from .scan_review import publish

        publish(project, root)
    return {"stage": stage, "output": str(root)}
