"""Reproduce local material and pose stages of an isolated UE mesh Identity export."""

import json
from pathlib import Path

from ..trials import fingerprint, run_native
from ..workspace import local

STAGES = (
    "fit",
    "landmarks",
    "transfer",
    "materials",
    "facial-hair",
    "probe",
    "render",
    "review",
)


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
    if stage == "landmarks":
        from .scan_photos import measure_clean_landmarks

        measure_clean_landmarks(project, root)
    elif stage == "fit":
        fit_clearance = (
            ""
            if cfg.get("geometry_policy") == "native-rest"
            else "bake(sys.argv[-1]); "
        )
        if cfg.get("bounded_orbit"):
            if cfg.get("geometry_policy") != "native-rest":
                raise ValueError(
                    "Apply bounded orbital fitting only to the native UE rest"
                )
            fit_clearance = "from workbench.metahuman.orbital_envelope import install; install(sys.argv[-1]); "
        for code in (
            "from workbench.metahuman.scan_calibration import fit; fit(sys.argv[-1])",
            "from workbench.metahuman.scan_clearance import bake; from workbench.metahuman.scan_bake import poses; from workbench.metahuman.scan_lids import inspect; "
            + fit_clearance
            + "poses(sys.argv[-1]); inspect(sys.argv[-1])",
            "from workbench.metahuman.scan_bake import poses; poses(sys.argv[-1],verify=True)",
        ):
            run_native(None, code, [root], threads=8, timeout=600)
        if cfg.get("bounded_orbit"):
            run_native(
                None,
                "from workbench.metahuman.eye_clearance_audit import inspect,reopened_sweep; inspect(sys.argv[-1]); reopened_sweep(sys.argv[-1]); reopened_sweep(sys.argv[-1],performance_frames=True)",
                [root],
                threads=8,
                timeout=600,
            )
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
        if cfg.get("reference_pack"):
            from .scan_domains import apply

            apply(root)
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
    elif stage == "facial-hair":
        from .face_rebind import rebind

        attachment = local(
            project,
            (root.parent / Path(cfg["facial_attachment"]))
            .resolve()
            .relative_to(project),
        )
        if (
            attachment.name != "attachment.npz"
            or attachment.parent.name != "facial-hair"
        ):
            raise ValueError("Expected a verified facial-hair/attachment.npz")
        rebind(attachment.parent.parent, root)
    elif stage == "probe":
        from .scan_review import calibrate
        from .scan_photos import iris, rendered_stroma

        if cfg.get("reference_pack"):
            dcc = next((root / "ue-dcc-export").glob("*/head.dna")).parent
            iris(root, project, dcc)

        run_native(
            None,
            "from workbench.metahuman.scan_portraits import render; render(sys.argv[-1],'overcast','probe')",
            [root],
            threads=8,
            timeout=240,
        )
        calibrate(root)
        if cfg.get("reference_pack"):
            observed = rendered_stroma(
                root, root / "renders/probe/overcast/neutral/front.png"
            )
            iris(root, project, dcc, observed=observed)
    elif stage == "render":
        lighting = [("full", "overcast"), ("full", "raking"), ("cage", "overcast")]
        if not cfg.get("bounded_orbit"):
            lighting.append(("v1", "overcast"))
        for arm, light in lighting:
            run_native(
                None,
                "from workbench.metahuman.scan_portraits import render; render(*sys.argv[-3:])",
                [root, light, arm],
                threads=8,
                timeout=900,
                progress_dir=root / "renders",
                stall_timeout=180,
            )
        if cfg.get("bounded_orbit"):
            run_native(
                None,
                "from workbench.metahuman.eye_clearance_audit import lining_plate; lining_plate(sys.argv[-1])",
                [root],
                threads=8,
                timeout=240,
            )
    elif cfg.get("bounded_orbit"):
        from .scan_face_review import publish

        publish(root)
    else:
        from .scan_review import publish

        publish(project, root)
    return {"stage": stage, "output": str(root)}
