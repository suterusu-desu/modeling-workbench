"""Project-bound offline macro-lock authoring, with gated strand synthesis and inspection."""

import json
from pathlib import Path

from filelock import FileLock

DEFAULT_CASE = "exports/hair-author-v1/phase1/case.json"
PHASE_TWO = ("refine", "synthesize", "export", "render")
STAGES = ("ingest", "decompose", "edit", "fit", "inspect", *PHASE_TWO)


def authorized_guides(branch, proof):
    """A private owner decision may waive named silhouette deltas on one frozen revision."""
    if not all(proof["prerequisites"].values()):
        return False
    if proof["qualified"]:
        return True
    path = branch / "guide-acceptance.json"
    if not path.is_file():
        return False
    approval = json.loads(path.read_text())
    if approval.get("revision") != proof["frozen_revision"]:
        return False
    failures = {
        n: v["iou_delta"] for n, v in proof["heldout"].items() if v["iou_delta"] <= 0
    }
    return (
        bool(failures)
        and failures == approval.get("accepted_silhouette_deltas")
        and all(v["orientation_delta_deg"] < 0 for v in proof["heldout"].values())
    )


def add_cli(commands):
    stages = commands.add_parser(
        "hair", help="Legacy macro-lock research; use hero-hair for realistic characters"
    ).add_subparsers(dest="hair_stage", required=True)
    from .photo_pass import arguments

    arguments(
        stages.add_parser(
            "photo", help="Fit a native scalp groom to a registered photo packet"
        )
    )
    for name in STAGES:
        help_text = "Deprecated procedural scalp synthesis. Use hero-hair for realistic scalp and facial hair." if name == "synthesize" else name
        p = stages.add_parser(name, help=help_text, description=help_text)
        p.add_argument("root", type=Path, help="Private character workspace")
        p.add_argument(
            "--case", default=DEFAULT_CASE, help="Project-relative case.json"
        )
        if name == "edit":
            p.add_argument(
                "--operation", type=json.loads, required=True, help="JSON edit object"
            )


def run(root, stage, case=DEFAULT_CASE, operation=None):
    from ..workspace import read

    root = Path(root).resolve(strict=True)
    read(root)
    path = (root / case).resolve(strict=True)
    if path.name != "case.json" or not path.is_relative_to(
        (root / "exports").resolve()
    ):
        raise ValueError("Choose a private exports subdirectory containing case.json")
    folder = path.parent
    spec = json.loads(path.read_text(encoding="utf8"))
    scan = bool(spec.get("scan_carve"))
    inputs = ["rest", "volume", "dna"]
    if scan:
        inputs.extend(["floor", "scan_carve", "native_poses"])
        if spec.get("groom_contract"):
            inputs.append("groom_contract")
    else:
        inputs.extend(["volume_registration", "source_registration", "export_frame"])
    for name in inputs:
        if not Path(spec[name]).resolve(strict=True).is_relative_to(root):
            raise ValueError(f"{name} resolves outside the bound workspace")
    if any(
        not Path(p).resolve(strict=True).is_relative_to(root)
        for p in spec["references"].values()
    ):
        raise ValueError("Reference resolves outside the bound workspace")
    if scan and stage != "edit":
        from .scan_fields import run_stage

        with FileLock(str(folder / ".author-stage.lock"), timeout=10):
            return run_stage(folder, stage, spec)
    if stage in PHASE_TWO:
        # Use the approved input only for reading, including when acquiring the stage lock.
        branch = (folder.parent / "phase2").resolve()
        if branch == folder or not branch.is_relative_to((root / "exports").resolve()):
            raise ValueError(
                "Pass the approved Gate 1 case and a distinct Phase 2 destination"
            )
        branch.mkdir(exist_ok=True)
        with FileLock(str(branch / ".author-stage.lock"), timeout=10):
            if stage == "refine":
                from .geometry import digest
                from .native_editor import build_blend, verify_blend
                from .refinement import refine

                result = refine(branch, baseline=folder)
                scene = branch / "locks.blend"
                witness = branch / "guide-scene.json"
                current = json.loads(witness.read_text()) if witness.exists() else {}
                if (
                    current.get("revision") != result["frozen_revision"]
                    or not scene.exists()
                    or digest(scene) != current.get("sha256")
                ):
                    build_blend(branch)
                    verification = verify_blend(branch)
                    witness.write_text(
                        json.dumps(
                            {
                                "revision": verification["original_revision"],
                                "sha256": digest(scene),
                            },
                            indent=2,
                        )
                    )
                from .showdown import publish_guides

                publish_guides(branch, result)
                return result
            from .edits import read_state
            from .geometry import digest

            proof = json.loads((branch / "refinement-report.json").read_text())
            if not (
                authorized_guides(branch, proof)
                and proof["frozen_sha256"] == digest(branch / "locks.json")
                and proof["frozen_revision"] == read_state(branch)[2]
            ):
                raise ValueError(
                    "Guide clearance and all held-out improvements must pass on this revision"
                )
            settings = json.loads((branch / "case.json").read_text())
            for name in ("native_poses", "groom_contract", "studio", "rim_reference"):
                if name in settings and not Path(settings[name]).resolve(
                    strict=True
                ).is_relative_to(root):
                    raise ValueError(f"{name} resolves outside the character workspace")
            if stage == "synthesize":
                from .synthesis import synthesize

                return synthesize(branch)
            if stage == "export":
                from .export import export

                return export(branch)
            from .photography import render

            return render(branch)
    with FileLock(str(folder / ".author-stage.lock"), timeout=10):
        if stage == "ingest":
            from .fields import ingest_fields
            from .geometry import prepare

            prepare(folder)
            ingest_fields(folder)
        elif stage == "decompose":
            from .decomposition import decompose
            from .native_editor import build_blend, snapshot_original

            # A native save can fail after the numerical decomposition succeeded.
            # Resume from the editable manifest without overwriting its face edits.
            if not (folder / "locks.json").exists():
                decompose(folder)
            snapshot_original(folder)
            if not (folder / "locks.blend").exists():
                build_blend(folder)
        elif stage == "edit":
            from .edits import apply_edit
            from .native_editor import build_blend

            apply_edit(folder, operation)
            build_blend(folder)
        elif stage == "fit":
            from .fitting import fit
            from .native_editor import build_blend

            fit(folder)
            build_blend(folder)
        elif stage == "inspect":
            from .fields import validation_fields
            from .native_editor import verify_blend
            from .review import inspect

            if not (folder / "fit-report.json").exists():
                raise ValueError(
                    "Fit the training views before registering held-out photos"
                )
            validation_fields(folder)
            verify_blend(folder)
            return inspect(folder)
        else:
            raise ValueError(f"Unknown hair authoring stage {stage}")
    return {"stage": stage, "folder": str(folder)}
