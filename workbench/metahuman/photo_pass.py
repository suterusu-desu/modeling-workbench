"""Run an isolated photographic DNA pass against a frozen audit and compiled UE bridge."""

import argparse
import hashlib
import json
from pathlib import Path

from ..trials import run_native


def geometry_observations(case, root):
    import numpy as np
    from ..likeness_audit.audit import FRONTAL, VIEWS
    from ..likeness_audit.features import Landmarks, rgb

    detector = Landmarks()
    try:
        data = {"original_native": detector(rgb(case["original"]))}
        for v in FRONTAL:
            data[v + "_photo"] = detector(
                rgb(Path(case["pack"]) / "normalized" / (v + ".png"))
            )
            data[v + "_render"] = detector(
                rgb(root / "geometry-control/overcast" / (VIEWS[v] + ".png"))
            )
        if any(v is None for v in data.values()):
            raise ValueError("Missing photographic calibration observation")
        np.savez(root / "geometry-control/landmarks.npz", **data)
    finally:
        detector.close()
    return root / "geometry-control"


def native(expression, args, progress=None, timeout=420):
    return run_native(
        None,
        expression,
        args,
        timeout=timeout,
        threads=8,
        progress_dir=progress,
        stall_timeout=180,
    )


def render(root, groom, output, settings):
    expression = (
        "from workbench.metahuman.photo_native import portraits; import json; "
        "portraits(*sys.argv[-4:-2],destination=sys.argv[-2],**json.loads(sys.argv[-1]))"
    )
    native(expression, [root, groom, output, json.dumps(settings)], Path(output))


def run(stage, recipe):
    from ..likeness_audit.audit import measure, read, save
    from ..likeness_audit.review import publish
    from ..likeness_audit.camera_fit import calibrate
    from .photo_identity import solve
    from .photo_material import transfer
    from .photo_optics import calibrate as reflection
    from .photo_fibers import build

    spec = read(recipe)
    case = read(spec["baseline_case"])
    root = Path(spec["output"]).resolve()
    floor = Path(case["floor"]).resolve()
    groom = Path(case["baseline_hair"]).resolve()
    for path in (floor, groom, Path(case["pack"]).resolve()):
        if root == path or root.is_relative_to(path) or path.is_relative_to(root):
            raise ValueError(
                "The output pass must be separate from all protected sources"
            )
    prior = Path(spec["baseline_audit"])
    angles = root / "camera-control/portrait-cameras.json"
    names = [
        "front",
        "three-quarter",
        "front-right",
        "left-profile",
        "right-profile",
        "back",
    ]
    if stage == "fit":
        solve(case, prior.parent, root)
        native(
            "from workbench.metahuman.photo_native import serialize; serialize(*sys.argv[-2:])",
            [root, floor],
        )
        native(
            "from workbench.metahuman.scan_bake import poses; poses(sys.argv[-1]); poses(sys.argv[-1],verify=True,blink_samples=24)",
            [root],
        )
        render(
            root,
            groom,
            root / "geometry-control",
            dict(appearance=str(floor / "lookdev"), labels=names),
        )
        render(
            root,
            groom,
            root / "reflectance-control",
            dict(
                appearance=str(floor / "lookdev"),
                labels=names[:-1],
                calibration_gain=0.45,
            ),
        )
    elif stage == "peachfuzz":
        from ..strand_ue_workflow import editor_job

        ue = Path(spec["engine"])
        project = Path(spec["strand_editor_project"])
        target = root / "facial-hair/mesh"
        target.mkdir(parents=True, exist_ok=True)
        native(
            "from workbench.strand_ue_fit import signed_target; signed_target(*sys.argv[-3:])",
            [root, spec["ue_archetype"], target],
        )
        dna = root / "veteran_head.dna"
        with dna.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        for folder, settings in (
            ("ue", {}),
            (
                "ue-bound",
                dict(
                    archetype="/MetaHumanCharacter/Face/SKM_Face",
                    dna=str(dna),
                    positions=str(target / "signed-target.f32"),
                    target_name="PhotoHead_" + sha[:10],
                ),
            ),
        ):
            dst = root / "facial-hair" / folder
            dst.mkdir(exist_ok=True)
            job = dst / "job.json"
            save(
                job,
                dict(
                    output=str(dst),
                    family="Peachfuzz",
                    candidates=["Peachfuzz_M_Thin"],
                    **settings,
                ),
            )
            editor_job(ue, project, job, dst / "export.log", 210)
    elif stage == "appearance":
        build(case, root)
        transfer(case, root)
        capture = (
            Path(spec["calibration_observations"])
            if spec.get("calibration_observations")
            else geometry_observations(case, root)
        )
        reflection(root, case, capture / "landmarks.npz")
    elif stage == "cameras":
        capture = (
            Path(spec["calibration_observations"])
            if spec.get("calibration_observations")
            else geometry_observations(case, root)
        )
        calibrate(
            dict(case, neutral=str(root / "poses/neutral.npz")),
            capture,
            root / "camera-control",
        )
    elif stage == "render":
        settings = dict(cameras=str(angles), samples=192)
        control = root / "registered-floor"
        render(
            floor,
            groom,
            control,
            dict(settings, appearance=str(floor / "lookdev"), labels=names),
        )
        render(
            root,
            groom,
            root / "portraits",
            dict(
                settings, labels=names + ["blink", "speech", "head-turn-35", "jaw-open"]
            ),
        )
        save(
            control / "audit-case.json",
            dict(case, images=str(control / "overcast"), cameras=str(angles)),
        )
        save(
            root / "audit-case.json",
            dict(
                case,
                neutral=str(root / "poses/neutral.npz"),
                cameras=str(angles),
                images=str(root / "portraits/overcast"),
                face_control_images=str(control / "overcast"),
            ),
        )
    else:
        control = root / "registered-floor"
        measure(read(control / "audit-case.json"), control / "likeness-audit")
        case = read(root / "audit-case.json")
        receipt = control / "likeness-audit/audit.json"
        result = measure(case, root / "likeness-audit", receipt, phase="face")
        publish(root, case, receipt)
        return result["passed"]
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=("fit", "peachfuzz", "cameras", "appearance", "render", "audit"),
    )
    p.add_argument("recipe", type=Path)
    args = p.parse_args()
    return 0 if run(args.stage, args.recipe) else 1


if __name__ == "__main__":
    raise SystemExit(main())
