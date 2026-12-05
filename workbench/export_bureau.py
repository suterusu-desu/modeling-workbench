"""Export private DNA heroes and inspect the other Bureau authoring contracts."""

import json
import math
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from .trials import fingerprint, run_native

CONTRACTS = {
    "character": {
        "descriptor_format": "sandbox.character/1",
        "example": "crates/bureau-base/examples/packs/foundation-courier/characters/courier.character.json",
        "references": ["model (asset locator with scene)", "rig", "motion.library"],
        "body_fields": ["height", "radius", "mass", "eye_height"],
        "motion_import": {
            "declaration": ".soma",
            "samples": "explicit NPZ locator",
            "requires": [
                "exact SOMA77 order and parents",
                "rest channels and revision",
                "coordinate and matrix convention",
                "clock and loop endpoint",
                "root, heading and floor semantics",
                "six contact bindings",
                "provenance",
            ],
        },
        "author_checks": [
            "glTF Y-up/metres",
            "floor",
            "rest pose and binding",
            "skin/hair/eyes/cloth material separation",
            "exact CPU mesh intersection and winding QA (reports/mesh-qa.json)",
        ],
    },
    "anymachine": {
        "manifest": "actuators.json",
        "version": 1,
        "fields": ["version", "asset", "scene", "bodies", "actuators"],
        "body_fields": ["id", "node", "motion", "mesh", "draws", "local_bounds"],
        "joint_fields": [
            "id",
            "parent",
            "child",
            "parent_frame",
            "child_frame",
            "axis",
            "motion",
            "min",
            "max",
            "rest",
        ],
        "bind_frame": {"translation": "local XYZ", "rotation": "unit xyzw"},
        "drive": "unit axis; 0..1 selects min..max; rest lies inside an increasing finite range",
        "motion": {"revolute": "radians, at most one turn", "prismatic": "metres"},
    },
    "anyscene": {
        "status": "awaiting upstream tools/authoring/anyscene/",
        "planned_outputs": ["room GLB", "scene recipe", "Cycles reference"],
    },
}


def plan(kind):
    if kind == "character":
        return {
            "kind": kind,
            "stage": "DNA pack writer",
            "command": "workbench export-hero CASE.json",
            "pack": "sandbox.pack/1",
            "face": "bureau.face/2",
            "contract": CONTRACTS[kind],
        }
    return {
        "stage": "contract stub",
        "bureau_revision": "6c7bcac4b688cb3dcc955c81889aed48accb50ff",
        "kind": kind,
        "contract": CONTRACTS[kind],
    }


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def inventory(root):
    return {
        p.relative_to(root).as_posix(): fingerprint(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "reports/file-hashes.json"
    }


def _validate_outside_git(paths, label="The private pack"):
    repo_root = Path(__file__).resolve().parents[1]
    for p in paths:
        if p.is_relative_to(repo_root) or any(
            (parent / ".git").exists() for parent in (p, *p.parents)
        ):
            raise ValueError(f"{label} must be outside any Git working tree")


def _validate_non_overlapping(writes, inputs):
    for k, dest in writes.items():
        if any((parent / ".git").exists() for parent in (dest, *dest.parents)):
            raise ValueError(f"{k} must be outside Git")
        for source_key, p in inputs.items():
            if source_key in (k, "project"):
                continue
            if dest.is_relative_to(p) or p.is_relative_to(dest):
                raise ValueError(f"{k} overlaps {source_key}")


def _merge_qa_thresholds(case_thresholds, override_thresholds):
    from . import hero_qa

    merged = {}
    if case_thresholds is not None:
        merged.update(hero_qa.resolve_thresholds(case_thresholds))
    if override_thresholds is not None:
        merged.update(override_thresholds)
    return hero_qa.resolve_thresholds(merged or None)


def _validate_common_fields(data):
    from . import hero_qa

    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", data["slug"]):
        raise ValueError("Expected a hero-export case with a lowercase slug")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_ -]*", data["name"]):
        raise ValueError("Invalid scene name")
    for k in ("mass_kg", "radius_m"):
        if not math.isfinite(data[k]) or data[k] <= 0:
            raise ValueError(f"{k} must be finite and positive")
    floor = float(data.get("morph_floor", 1e-6))
    if not math.isfinite(floor) or not 0.0 <= floor <= 1e-4:
        raise ValueError("morph_floor must lie between 0 and 1e-4 metres")
    data["morph_floor"] = floor
    strict_qa = data.get("strict_qa", False)
    if not isinstance(strict_qa, bool):
        raise ValueError("strict_qa must be a boolean")  # noqa: TRY004
    data["strict_qa"] = strict_qa
    if "qa_thresholds" in data and data["qa_thresholds"] is not None:
        data["qa_thresholds"] = hero_qa.resolve_thresholds(data["qa_thresholds"])


def _case(path):
    path = Path(path).resolve(strict=True)
    data = _read(path)
    if data.get("format") != "workbench.hero-export/1":
        raise ValueError("Expected a hero-export case with a lowercase slug")
    _validate_common_fields(data)
    inputs = {
        k: (path.parent / data[k]).resolve(strict=True)
        for k in (
            "project",
            "locked",
            "material_graph",
            "body_dna",
            "head_dna",
            "bindings",
            "dcc",
            "lookdev",
            "consumer",
        )
    }
    garment_ref = data.get("garment") or data.get("poncho")
    if bool(data.get("prep")) != bool(garment_ref):
        raise ValueError(
            "Pass 4 preparation takes both a reference donor and a separate destination"
        )
    if garment_ref:
        inputs["poncho"] = (path.parent / garment_ref).resolve(strict=True)
    for k in ("output", "cache", *(["prep"] if data.get("prep") else [])):
        inputs[k] = (path.parent / data[k]).resolve()
    if data.get("target_dir"):
        inputs["target_dir"] = (path.parent / data["target_dir"]).resolve()
    if data.get("hero_inspect_exe"):
        data["hero_inspect_exe"] = str(
            (path.parent / data["hero_inspect_exe"]).resolve(strict=True)
        )
    if data.get("dressed_model"):
        inputs["dressed_model"] = (path.parent / data["dressed_model"]).resolve(
            strict=True
        )
        if not inputs["dressed_model"].is_relative_to(inputs["project"]) or inputs[
            "dressed_model"
        ].is_relative_to(inputs["output"]):
            raise ValueError(
                "Dressed source belongs in a separate private project directory"
            )
    project = inputs["project"]
    for k in (
        "locked",
        "body_dna",
        "head_dna",
        "dcc",
        "lookdev",
        "output",
        *(["poncho", "prep"] if "prep" in inputs else []),
    ):
        if not inputs[k].is_relative_to(project) or inputs[k] == project:
            raise ValueError(f"{k} must be inside the private project")
    _validate_outside_git((project, inputs["output"], inputs["material_graph"]))
    writes = {
        k: inputs[k]
        for k in ("output", "cache", "prep", "target_dir")
        if k in inputs
    }
    _validate_non_overlapping(writes, inputs)
    for key in ("build_wrapper", "control_map"):
        if data.get(key):
            data[key] = str((path.parent / data[key]).resolve(strict=True))
    return data, inputs


def _arkit_case(path):
    path = Path(path).resolve(strict=True)
    data = _read(path)
    if data.get("format") != "workbench.hero-arkit-export/1":
        raise ValueError("Expected a workbench.hero-arkit-export/1 case")
    _validate_common_fields(data)
    inputs = {
        k: (path.parent / data[k]).resolve(strict=True)
        for k in ("project", "source_glb", "ict_license", "consumer")
    }
    for k in ("output", "cache"):
        inputs[k] = (path.parent / data[k]).resolve()
    if data.get("target_dir"):
        inputs["target_dir"] = (path.parent / data["target_dir"]).resolve()
    if data.get("hero_inspect_exe"):
        data["hero_inspect_exe"] = str(
            (path.parent / data["hero_inspect_exe"]).resolve(strict=True)
        )
    if data.get("build_wrapper"):
        data["build_wrapper"] = str(
            (path.parent / data["build_wrapper"]).resolve(strict=True)
        )
    project = inputs["project"]
    for k in ("source_glb", "ict_license", "output"):
        if not inputs[k].is_relative_to(project) or inputs[k] == project:
            raise ValueError(f"{k} must be inside the private project")
    _validate_outside_git((project, inputs["output"]))
    writes = {k: inputs[k] for k in ("output", "cache", "target_dir") if k in inputs}
    _validate_non_overlapping(writes, inputs)
    roles = data.get(
        "roles",
        {
            "hips": "mixamorig:Hips",
            "neck": "mixamorig:Neck",
            "head": "mixamorig:Head",
        },
    )
    if not {"hips", "neck", "head"} <= set(roles):
        raise ValueError("Rig roles must bind hips, neck and head")
    data["roles"] = roles
    return data, inputs


def _verify_lock(d):
    root = d["locked"]
    signed = _read(root / "canonical.json")
    case = _read(root / "case.json")
    if (
        fingerprint(root / "artist-editable.blend") != signed["scene"]
        or fingerprint(d["head_dna"]) != signed["dna_sha256"]
        or signed["dna_sha256"] != case["dna_sha256"]
    ):
        raise ValueError("Signed artist scene or locked head DNA differs")
    for rel, digest in signed["package_files"].items():
        path = (root / "deployment" / rel).resolve(strict=True)
        if not path.is_relative_to(root / "deployment") or fingerprint(path) != digest:
            raise ValueError(f"Artist deployment changed at {rel}")
    return signed, case


def _declarations(root, case, body, common, head, controls_origin):
    from .hero_prep import write

    name = case["slug"]
    actor = case["name"]
    model = f"../models/{name}-body.glb"
    seam = case.get("seam", {"kind": "collar", "inside_mm": 2.0})
    write(
        root / "pack.json",
        {
            "format": "sandbox.pack/1",
            "id": "hero-" + name,
            "name": actor,
            "version": "0.1.0",
            "provenance": "user-metahuman",
            "requires": [{"id": "sandbox", "version": "^1.1"}],
            "characters": [f"characters/{name}.character.json"],
            "licenses": ["licenses/METAHUMAN.md", "licenses/ART.md"],
        },
    )
    write(
        root / f"characters/{name}.character.json",
        {
            "format": "sandbox.character/1",
            "name": actor,
            "model": f"{model}#scene/{actor}",
            "rig": f"../rigs/{name}.rig.json",
            "face": f"../face/{name}.face.json",
            "groom": f"../groom/{name}.groom.json",
            "body": {
                "height": body["height"],
                "eye_height": body["eye_height"],
                "radius": case["radius_m"],
                "mass": case["mass_kg"],
            },
        },
    )
    write(
        root / f"rigs/{name}.rig.json",
        {
            "format": "sandbox.rig/1",
            "skeleton": f"{model}#skin/{actor}Rig",
            "roles": {"hips": "pelvis", "neck": "neck_01", "head": "head"},
            "reference_pose": "bind",
            "forward": "+z",
            "head_attachment": {
                "joints": {j: j for j in common},
                "followers": "parent",
                "neck_split": {},
                "seam": seam,
            },
        },
    )
    dest = root / "licenses"
    dest.mkdir()
    provenance = body["authoring"]
    (dest / "METAHUMAN.md").write_text(
        f"# {actor} private MetaHuman content\n\n"
        "The head and body DNA, native maps, hair cards and paired groom include Epic Games MetaHuman "
        "content supplied by the owner for this private Bureau pack. Keep these assets outside Git "
        "and external AI services.\n\n"
        f"Head SHA-256 `{head}`.\n\n"
        f"MetaHuman Creator {provenance['creator']}. Unreal Engine {provenance['unreal']}. "
        f"DCC exporter {provenance['exporter']}. DCC export timestamp {provenance['exported']} (as recorded by Unreal).\n\n"
        f"Body SHA-256 `{case['body_sha256']}`.\n\n"
        "The owner records the Unreal Engine EULA Non-Engine Product basis for these exported character assets. "
        "This private pack contains asset data for Bureau's independent runtime.\n",
        encoding="utf8",
    )
    (dest / "ART.md").write_text(
        f"# Character art\n\n{actor}'s approved look development, facial groom trims and native asset bindings come from the signed private hero lock. Control mapping provenance is {controls_origin}.\n",
        encoding="utf8",
    )


def _arkit_declarations(root, case, stats, ict_license_path):
    import shutil

    from .hero_arkit import ARKIT_52
    from .hero_prep import write

    name = case["slug"]
    actor = case["name"]
    model = f"../models/{name}.glb"
    write(
        root / "pack.json",
        {
            "format": "sandbox.pack/1",
            "id": "hero-" + name,
            "name": actor,
            "version": "0.1.0",
            "provenance": case.get("provenance", "ict-facekit-arkit"),
            "requires": [{"id": "sandbox", "version": "^1.1"}],
            "characters": [f"characters/{name}.character.json"],
            "licenses": ["licenses/ICT-LICENSE.txt", "licenses/ART.md"],
        },
    )
    write(
        root / f"characters/{name}.character.json",
        {
            "format": "sandbox.character/1",
            "name": actor,
            "model": f"{model}#scene/{actor}",
            "rig": f"../rigs/{name}.rig.json",
            "face": f"../face/{name}.face.json",
            "body": {
                "height": stats["height"],
                "eye_height": stats["eye_height"],
                "radius": case["radius_m"],
                "mass": case["mass_kg"],
            },
        },
    )
    write(
        root / f"rigs/{name}.rig.json",
        {
            "format": "sandbox.rig/1",
            "skeleton": f"{model}#skin/{actor}Rig",
            "roles": dict(case["roles"]),
            "reference_pose": "bind",
            "forward": "+z",
        },
    )
    write(
        root / f"face/{name}.face.json",
        {
            "format": "bureau.face/1",
            "space": "arkit",
            "morph_floor": case["morph_floor"],
            "channels": list(ARKIT_52),
            "meshes": ["Head", "Mouth"],
        },
    )
    dest = root / "licenses"
    dest.mkdir()
    shutil.copyfile(ict_license_path, dest / "ICT-LICENSE.txt")
    (dest / "ART.md").write_text(
        f"# Character art\n\n{actor}'s private ARKit-52 hero pack exported from local workbench source SHA-256 `{stats['source_sha256']}`.\n",
        encoding="utf8",
    )


def export_arkit_hero(path, threads=2, *, strict_qa=False, qa_thresholds=None):
    """Export an existing ARKit-52 hero GLB into a bureau.face/1 pack and run live Bureau admission."""
    from . import hero_arkit, hero_inspection, hero_qa
    from .hero_prep import write

    if not 1 <= threads <= 8:
        raise ValueError("Use between one and eight Blender CPU threads")
    case, d = _arkit_case(path)
    effective_strict = bool(strict_qa or case.get("strict_qa", False))
    merged_thresholds = _merge_qa_thresholds(case.get("qa_thresholds"), qa_thresholds)
    name = case["slug"]
    actor = case["name"]
    output = d["output"]
    output.parent.mkdir(parents=True, exist_ok=True)
    d["cache"].mkdir(parents=True, exist_ok=True)
    with (
        FileLock(d["cache"] / ("publish-" + name + ".lock"), timeout=1),
        TemporaryDirectory(dir=output.parent, prefix=f".{name}-export-") as directory,
    ):
        tmp = Path(directory)
        root = tmp / "pack"
        models = root / "models"
        models.mkdir(parents=True)
        prior_manifest = output / "reports/file-hashes.json"
        if output.exists() and (
            not prior_manifest.is_file() or inventory(output) != _read(prior_manifest)
        ):
            raise ValueError("Existing pack contains unowned or modified files")
        model = models / (name + ".glb")
        stats = hero_arkit.package(
            d["source_glb"],
            model,
            scene=actor,
            skin=actor + "Rig",
            hair_joint=case["roles"]["head"],
            part_map=case.get("part_map"),
            material_responses=case.get("material_responses"),
            scale_override=case.get("scale"),
            threads=threads,
        )
        qa_report = hero_qa.audit_hero_model(
            model,
            strict_qa=effective_strict,
            thresholds=merged_thresholds,
            report_path=root / "reports/mesh-qa.json",
            model_label=model.relative_to(root).as_posix(),
        )
        _arkit_declarations(root, case, stats, d["ict_license"])
        receipt = hero_inspection.inspect(
            d["consumer"],
            d["cache"],
            root,
            model,
            build_wrapper=case.get("build_wrapper"),
            target_dir=d.get("target_dir"),
            executable=case.get("hero_inspect_exe"),
            require_raw_clean=True,
        )
        receipt["raw_example"] = receipt["raw_example"].replace(
            str(model), model.relative_to(root).as_posix()
        )
        receipt["pack_open"] = receipt["pack_open"].replace(str(root), ".")
        stats.update(
            face_format="bureau.face/1",
            floor_m=case["morph_floor"],
            mesh_qa=hero_qa.compact_summary(qa_report),
            missing_dna_inputs=case.get("missing_dna_inputs", []),
            wardrobe_status=case.get(
                "wardrobe_status",
                "pre-dna ARKit trial export; UE 5.8 MetaHuman head.dna/body.dna, artist hair cards/groom, and rigged outerwear pending",
            ),
        )
        write(root / "reports/hero-inspect.json", receipt)
        write(root / "reports/export.json", stats)
        write(root / "reports/file-hashes.json", inventory(root))
        previous = tmp / "previous"
        if output.exists():
            os.replace(output, previous)
        try:
            os.replace(root, output)
        except OSError:
            if previous.exists():
                os.replace(previous, output)
            raise
    return {
        "output": str(output),
        "inspection": str(output / "reports/hero-inspect.json"),
        "mesh_qa": str(output / "reports/mesh-qa.json"),
        "mesh_qa_passed": qa_report["passed"],
        "mesh_qa_summary": qa_report["summary"],
        "triangles": stats["total_triangles"],
        "pack_open": receipt["pack_open"],
        "globe_diameters_mm": stats["globe_diameters_mm"],
    }


def export_hero(path, threads=2, *, strict_qa=False, qa_thresholds=None):
    """Build beside the destination, admit with the live consumer, then publish atomically."""
    if _read(Path(path).resolve(strict=True)).get("format") == "workbench.hero-arkit-export/1":
        return export_arkit_hero(
            path,
            threads=threads,
            strict_qa=strict_qa,
            qa_thresholds=qa_thresholds,
        )
    from . import (
        hero_inspection,
        hero_model,
        hero_payload,
        hero_prep,
        hero_qa,
        hero_registration,
    )
    from .hero_prep import write

    if not 1 <= threads <= 8:
        raise ValueError("Use between one and eight Blender CPU threads")
    case, d = _case(path)
    effective_strict = bool(strict_qa or case.get("strict_qa", False))
    merged_thresholds = _merge_qa_thresholds(case.get("qa_thresholds"), qa_thresholds)
    name = case["slug"]
    actor = case["name"]
    signed, hair_case = _verify_lock(d)
    body_hash = fingerprint(d["body_dna"])
    if case["head_sha256"] != signed["dna_sha256"] or case["body_sha256"] != body_hash:
        raise ValueError("The registration describes a different head or body")
    output = d["output"]
    output.parent.mkdir(parents=True, exist_ok=True)
    d["cache"].mkdir(parents=True, exist_ok=True)
    with (
        FileLock(d["cache"] / ("publish-" + name + ".lock"), timeout=1),
        TemporaryDirectory(dir=output.parent, prefix=f".{name}-export-") as directory,
    ):
        tmp = Path(directory)
        root = tmp / "pack"
        models = root / "models"
        models.mkdir(parents=True)
        prior_manifest = output / "reports/file-hashes.json"
        if output.exists() and (
            not prior_manifest.is_file() or inventory(output) != _read(prior_manifest)
        ):
            raise ValueError("Existing pack contains unowned or modified files")
        capture = tmp / "body.npz"
        run_native(
            None,
            "from workbench.hero_native import capture; capture(*sys.argv[-4:-1],0,sys.argv[-1])",
            [d["bindings"], d["body_dna"], d["head_dna"], capture],
            threads=threads,
            timeout=180,
        )
        registered = tmp / "registration.npz"
        native = hero_registration.register(
            capture, hair_case["rest"], d["material_graph"], registered
        )
        ctrl, origin = hero_inspection.control_map(
            d["consumer"], d["cache"], native["controls"], case.get("control_map")
        )
        model = models / (name + "-body.glb")
        maps = {
            k: d["dcc"] / "Maps" / f
            for k, f in (
                ("albedo", "Body_Basecolor.png"),
                ("normal", "Body_Normal.png"),
            )
        }
        stats = hero_model.assemble(
            d["locked"] / "deployment/hair-cards.glb",
            capture,
            registered,
            maps,
            model,
            scene=actor,
            skin=actor + "Rig",
        )
        readback = hero_model.inspect_model(model)
        if "dressed_model" in d:
            readback = hero_model.dressed_model(
                d["dressed_model"],
                model,
                readback,
                garment_parts=case.get("garment_parts"),
            )
            stats["total_triangles"] = sum(readback["parts"].values())
        stats["readback"] = readback
        stats["border_vertices"] = native["border_vertices"]
        stats["registration_max_mm"] = native["portrait_max_mm"]
        stats["joint_rotation_max_deg"] = native["joint_rotation_max_deg"]
        stats["native_psd_floor_audit"] = native["morph_entries_per_role"]
        stats["mapped_joint_error_mm"] = max(native["common_joints"].values())
        stats["mapped_joints"] = len(native["common_joints"])
        if stats["mapped_joint_error_mm"] > 1:
            raise ValueError("Head attachment exceeds the 1 mm bind tolerance")
        stats["native_globes_within_24_plus_minus_1_mm"] = all(
            23 <= max(v) <= 25 for v in stats["native_eye_extents_mm"]
        )
        qa_report = hero_qa.audit_hero_model(
            model,
            strict_qa=effective_strict,
            thresholds=merged_thresholds,
            report_path=root / "reports/mesh-qa.json",
            model_label=model.relative_to(root).as_posix(),
        )
        stats["mesh_qa"] = hero_qa.compact_summary(qa_report)
        embedded = tmp / "packed-images"
        names = sorted(
            {
                p.name
                for folder in (d["lookdev"], d["dcc"] / "Maps", d["dcc"] / "Masks")
                for p in folder.iterdir()
                if p.suffix.lower() in (".png", ".tga")
            }
        )
        run_native(
            d["locked"] / "artist-editable.blend",
            "from workbench.hero_native import locked_images; import json; locked_images(sys.argv[-2],json.loads(sys.argv[-1]))",
            [embedded, json.dumps(names)],
            threads=threads,
            timeout=160,
        )
        stats["animated_outputs"], stats["map_sizes"] = hero_payload.face_files(
            root,
            name,
            d["head_dna"],
            d["body_dna"],
            d["dcc"],
            d["lookdev"],
            native,
            ctrl,
            origin,
            embedded,
            morph_floor=case["morph_floor"],
        )
        stats["control_sources"] = len(ctrl["map"])
        stats["control_map_origin"] = origin
        stats["groom"] = hero_payload.groom_files(
            root, d["locked"], hair_case["topology"], stats, name, capture
        )
        manifest = _read(d["dcc"] / "ExportManifest.json")
        stats["authoring"] = {
            "creator": case["creator_version"],
            "unreal": manifest["exportEngineVersion"],
            "exporter": manifest["exportPluginVersion"],
            "exported": manifest["exportedAt"],
        }
        _declarations(
            root, case, stats, native["common_joints"], signed["dna_sha256"], origin
        )
        receipt = hero_inspection.inspect(
            d["consumer"],
            d["cache"],
            root,
            model,
            build_wrapper=case.get("build_wrapper"),
            target_dir=d.get("target_dir"),
            executable=case.get("hero_inspect_exe"),
        )
        receipt["raw_example"] = receipt["raw_example"].replace(
            str(model), model.relative_to(root).as_posix()
        )
        receipt["pack_open"] = receipt["pack_open"].replace(str(root), ".")
        stats.update(
            head_sha256=signed["dna_sha256"],
            body_sha256=body_hash,
            scene_sha256=signed["scene"],
            model_sha256=fingerprint(model),
            floor_m=case["morph_floor"],
            wardrobe_status="dressed model supplied"
            if "dressed_model" in d
            else "native base body; garment assembly pending",
        )
        write(root / "reports/hero-inspect.json", receipt)
        write(root / "reports/export.json", stats)
        if "prep" in d:
            hero_prep.plan(
                d["project"],
                tmp / "prep",
                d["poncho"],
                stats,
                d["body_dna"],
                d["head_dna"],
                wardrobe=case.get("wardrobe"),
            )
        write(root / "reports/file-hashes.json", inventory(root))
        previous = tmp / "previous"
        if output.exists():
            os.replace(output, previous)
        try:
            os.replace(root, output)
        except OSError:
            if previous.exists():
                os.replace(previous, output)
            raise
        if "prep" in d:
            d["prep"].mkdir(parents=True, exist_ok=True)
            for p in (tmp / "prep").iterdir():
                os.replace(p, d["prep"] / p.name)
    return {
        "output": str(output),
        "inspection": str(output / "reports/hero-inspect.json"),
        "mesh_qa": str(output / "reports/mesh-qa.json"),
        "mesh_qa_passed": qa_report["passed"],
        "mesh_qa_summary": qa_report["summary"],
        "pass4": str(d["prep"] / "pass4-export-manifest.json") if "prep" in d else None,
        "triangles": stats["total_triangles"],
        "pack_open": receipt["pack_open"],
        "native_globe_extents_mm": stats["native_eye_extents_mm"],
    }
