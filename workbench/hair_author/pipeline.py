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


def add_shell_cli(commands):
    p = commands.add_parser(
        "hair-shell-nodes",
        help="Fit shell guides to four views and synthesize an editable layered node groom",
    )
    for field in ("rest", "config", "output", "domain", "sculpt", "views", "poses"):
        p.add_argument(field, type=Path)
    p.add_argument("--length-reference", type=Path)
    p.add_argument("--coverage-repair", type=Path, help="Replant only underfill from a previous synthesis and measured close-ups")
    p.add_argument(
        "--measured-guides",
        type=Path,
        help="Refined guide NPZ that produced the supplied opacity mattes",
    )
    p.add_argument(
        "--underfill-mattes",
        type=Path,
        help="Optional four-view JSON mapping to measured groom opacity PNGs",
    )
    p.add_argument("--guides", type=int, default=2200)
    p.add_argument("--iterations", type=int, default=16)
    p.add_argument("--seconds", type=float, default=150)
    for name in ("hair-from-shell", "hair-refine-4view"):
        p = commands.add_parser(
            name,
            help={
                "hair-from-shell": "Trace a bound groom inside aligned sculpted hair layers on CPU",
                "hair-refine-4view": "Fit a bound groom to four calibrated views on CPU",
            }[name],
        )
        p.add_argument("rest", type=Path, help="Native Z-up metre head NPZ")
        p.add_argument(
            "config", type=Path, help="Existing strand_lss export configuration JSON"
        )
        p.add_argument("output", type=Path, help="New output directory")
        if name == "hair-from-shell":
            p.add_argument(
                "shells",
                type=Path,
                nargs="+",
                help="Aligned closed shell layer(s), NPZ, OBJ or GLB",
            )
            p.add_argument("--resolution", type=int, default=96)
            p.add_argument(
                "--length-reference",
                type=Path,
                help="Optional registered curve NPZ (xyz in metres, counts) for local main and guide arc budgets",
            )
            p.add_argument(
                "--coverage-views",
                type=Path,
                help="Fit a single shell margin to four calibrated scalp mattes before tracing",
            )
            p.add_argument(
                "--margin-pitch",
                type=float,
                default=0.0016,
                help="Metric voxel pitch for local margin completion",
            )

            p.add_argument(
                "--counts", type=int, nargs=4, default=(50000, 1000, 1000, 1500)
            )
            p.add_argument("--points", type=int, default=24)
            p.add_argument("--seed", type=int, default=715)
        else:
            p.add_argument("groom", type=Path, help="Source bound.npz")
            p.add_argument("views", type=Path, help="Calibrated four-view JSON packet")
            p.add_argument("--seconds", type=float, default=120)
            p.add_argument("--iterations", type=int, default=35)
            p.add_argument("--grid-size", type=int, default=5)


def load_shell(path):
    import numpy as np

    from ..mesh_untangle import MeshData, load_mesh_file

    if path.suffix.lower() == ".npz":
        with np.load(path) as src:
            return MeshData("Shell", src["xyz"], src["triangles"])
    parts = load_mesh_file(path)
    if len(parts) != 1:
        raise ValueError("Supply one aligned shell mesh per layer")
    mesh = parts[0]
    xyz = mesh.vertices
    if path.suffix.lower() == ".glb":
        xyz = xyz[:, [0, 2, 1]] * [1, -1, 1]
    return MeshData("Shell", xyz, mesh.faces)


def read_observations(path):
    import numpy as np
    from PIL import Image

    from .fields import gabor_field
    from .hair_refine_4view import VIEWS

    views = json.loads(path.read_text(encoding="utf8"))
    if set(views) != set(VIEWS):
        raise ValueError("Expected front, back, left and right observations")
    observations = {}
    for name, item in views.items():
        with Image.open(path.parent / item["alpha"]) as image:
            alpha = np.asarray(image.convert("L"), dtype=float) / 255
        if "field" in item:
            with np.load(path.parent / item["field"]) as field:
                angle, confidence = field["angle"], field["confidence"]
        else:
            with Image.open(path.parent / item["rgb"]) as image:
                rgb = np.asarray(image.convert("RGB"))
            if rgb.shape[:2] != alpha.shape or not np.any(alpha > 0):
                raise ValueError(
                    f"RGB and nonempty alpha must share a pixel grid in {name}"
                )
            angle, confidence = gabor_field(rgb, alpha > 0, item["head_width_px"])
        observations[name] = {
            "camera": item["camera"],
            "physical_opacity": True,
            "alpha": alpha,
            "confidence": confidence,
            "axial": np.stack((np.cos(2 * angle), np.sin(2 * angle)), axis=-1),
        }
    return observations


def read_underfill_repair(path, rest):
    import numpy as np
    from PIL import Image

    from ..strand_blender import replant_exposed_underfill

    packet = json.loads(path.read_text(encoding="utf8"))
    source = path.parent / packet["source"]
    observations = []
    for item in packet["observations"]:
        with Image.open(path.parent / item["opacity"]) as image:
            opacity = (
                np.array(
                    image.getchannel("A")
                    if "A" in image.getbands()
                    else image.convert("L"),
                    dtype=float,
                )
                / 255
            )
        target = np.ones(opacity.shape, bool)
        if item.get("target"):
            with Image.open(path.parent / item["target"]) as image:
                target = np.asarray(image.convert("L")) > 127
        observations.append((item["camera"], opacity, target, item["box"]))
    if not observations:
        raise ValueError("Supply measured opacity for at least one scalp region")
    with np.load(source / "synthesis" / "follicles.npz") as f:
        follicles, moved = replant_exposed_underfill(
            rest,
            dict(f),
            observations,
            extra=packet.get("extra_underfill", 0),
            feather_front=packet.get("feather_front", False),
        )
    with np.load(source / "refined-guides.npz") as f:
        guides = dict(f)
    key = "added_underfill" if packet.get("extra_underfill") else "replanted_underfill"
    if packet.get("feather_front"):
        key = "feathered_front_babies"
    return guides, follicles, {"source": str(source), key: moved}


def run_shell_cli(args):
    from tempfile import TemporaryDirectory

    import numpy as np

    from .. import strand_lss, strand_validate
    from ..strand_binding import GROUPS
    from .hair_refine_4view import refine
    from .hair_shell import LockLengths, complete_scalp_margin, from_shell

    dest = args.output.resolve()
    if dest.exists():
        raise ValueError("Choose a new groom output directory")
    config = json.loads(args.config.read_text(encoding="utf8"))
    with np.load(args.rest) as source:
        rest = dict(source)
    if args.cmd == "hair-shell-nodes":
        from ..strand_blender import (
            LAYER_RADIUS_UM,
            retain_shell_nodes,
            synthesize_guides,
            underfill_density,
        )
        from ..strand_clearance import qualify_guided_groom
        from .hair_refine_4view import fit_measured_contours, refine_guides
        from .hair_shell import shell_guides

        views = read_observations(args.views)
        density = None
        if args.underfill_mattes:
            from PIL import Image

            packet = json.loads(args.underfill_mattes.read_text(encoding="utf8"))
            mattes = {}
            for name, path in packet.items():
                with Image.open(args.underfill_mattes.parent / path) as image:
                    band = (
                        image.getchannel("A")
                        if "A" in image.getbands()
                        else image.convert("L")
                    )
                    mattes[name] = np.asarray(band, dtype=float) / 255
            density = underfill_density(rest, views, mattes)
        lengths = None
        if args.length_reference:
            with np.load(args.length_reference) as ref:
                lengths = LockLengths(ref["xyz"], ref["counts"])
        poses = {}
        for label, path in json.loads(args.poses.read_text(encoding="utf8")).items():
            with np.load(args.poses.parent / path) as pose:
                poses[label] = pose["head"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            folder = Path(tmp) / "groom"
            folder.mkdir()
            follicles = None
            if args.coverage_repair:
                if args.measured_guides or args.underfill_mattes:
                    raise ValueError(
                        "Coverage repair consumes the retained source and observations in its own packet"
                    )
                guides, follicles, fitted = read_underfill_repair(
                    args.coverage_repair, rest
                )
                refined = guides
                traced = {"retained_guides": len(guides["Guides"])}
            elif args.measured_guides:
                if density is None:
                    raise ValueError(
                        "Measured guide feedback requires its rendered opacity mattes"
                    )
                with np.load(args.measured_guides) as source:
                    guides = dict(source)
                refined, fitted = fit_measured_contours(guides, rest, views, mattes)
                traced = {
                    "input_guides": str(args.measured_guides),
                    "guides": len(guides["Guides"]),
                }
            else:
                guides, traced = shell_guides(
                    rest,
                    load_shell(args.domain),
                    load_shell(args.sculpt),
                    views,
                    count=args.guides,
                    lengths=lengths,
                )
                refined, fitted = refine_guides(
                    guides,
                    rest,
                    views,
                    iterations=args.iterations,
                    seconds=args.seconds,
                )
            np.savez(folder / "guides.npz", **guides)
            np.savez(folder / "refined-guides.npz", **refined)
            strand_lss.json_file(folder / "guide-trace.json", traced)
            strand_lss.json_file(folder / "guide-fit.json", fitted)
            nodes, final = folder / "synthesis", folder / "qualified"
            synthesize_guides(
                nodes, args.rest, refined, density=density, follicles=follicles
            )
            qualify_guided_groom(nodes, final, rest, poses)
            config["rootRadiusBoundsUm"] = LAYER_RADIUS_UM
            strand_lss.export(final, rest, config, portable_guides=True)
            checked = strand_validate.validate(final, rest)
            retain_shell_nodes(nodes, final, folder / "artist-editable.blend")
            folder.rename(dest)
        return {"output": str(dest), "validation": checked}
    if args.cmd == "hair-from-shell":
        shells = [load_shell(p) for p in args.shells]
        coverage = None
        if args.coverage_views:
            if len(shells) != 1:
                raise ValueError("Fit a single shell to its own calibrated hair mask")
            from PIL import Image

            from .hair_refine_4view import VIEWS

            packet = json.loads(args.coverage_views.read_text(encoding="utf8"))
            if set(packet) != set(VIEWS):
                raise ValueError("Supply the four calibrated scalp coverage views")
            masks = {}
            for name, item in packet.items():
                with Image.open(args.coverage_views.parent / item["alpha"]) as image:
                    masks[name] = {
                        "camera": item["camera"],
                        "alpha": np.asarray(image.convert("L")) > 127,
                    }
            shells[0], coverage = complete_scalp_margin(
                shells[0], rest, masks, args.margin_pitch
            )
        lengths = None
        if args.length_reference:
            with np.load(args.length_reference) as reference:
                lengths = LockLengths(reference["xyz"], reference["counts"])
        data, receipt = from_shell(
            rest,
            shells,
            counts=args.counts,
            lock_lengths=lengths,
            resolution=args.resolution,
            points=args.points,
            seed=args.seed,
        )
        if coverage is not None:
            receipt["opaque_shell_coverage"] = coverage
    else:
        with np.load(args.groom) as source:
            data, receipt = refine(
                dict(source),
                rest,
                read_observations(args.views),
                grid_size=args.grid_size,
                iterations=args.iterations,
                seconds=args.seconds,
            )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        arm = Path(tmp) / "groom"
        arm.mkdir()
        np.savez(arm / "bound.npz", **data)
        bindings = None
        if any(
            n + "_guides" in data or n + "_guide_weights" in data for n in GROUPS[:-1]
        ):
            bindings = {
                n: (data[n + "_guides"], data[n + "_guide_weights"])
                for n in GROUPS[:-1]
            }
            config.setdefault(
                "guideInterpolation", "authored rest guide indices and weights"
            )
        strand_lss.export(arm, rest, config, bindings=bindings)
        layers = GROUPS[:-1] if "physicalLayers" in config else None
        checked = strand_validate.validate(
            arm, rest, patch_layers=layers, expected_guides=bindings
        )
        strand_lss.json_file(arm / "authoring.json", receipt)
        arm.rename(dest)
    return {"output": str(dest), "validation": checked}
