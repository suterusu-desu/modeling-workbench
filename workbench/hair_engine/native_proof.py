"""Install a registered curve overlay, calibrate native wetness, and render a fixed-camera proof."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..strand_lss import json_file
from ..trials import fingerprint, run_native
from .registration import photo_mask
from .review import rgba_over_gray
from .studio import LAYERS
from .wetness import assign, projected_protection, shoulder_order


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save_npz(path, arrays):
    pending = path.with_suffix(".building.npz")
    np.savez(pending, **arrays)
    pending.replace(path)


def _native(scene, expression, args, area, threads, timeout):
    log = run_native(
        scene,
        expression,
        args,
        threads=threads,
        timeout=timeout,
        progress_dir=area,
        stall_timeout=min(timeout, 1200),
    )
    return log


def _geometry(source, path):
    with np.load(source / "bound.npz") as arch:
        data = dict(arch)
    with np.load(path) as overlay:
        supplied = [g for g in LAYERS if g in overlay.files]
        if not supplied:
            raise ValueError("No scalp coordinate arrays found in geometry overlay")
        for g in (*LAYERS, "Guides"):
            original = data[g]
            if g in overlay.files:
                coords = np.asarray(overlay[g], "f4")
                if coords.shape != original.shape or not np.isfinite(coords).all():
                    raise ValueError("Native stable row/knot topology differs in " + g)
                data[g] = coords
                if g + "_radius" in overlay.files:
                    rad = np.asarray(overlay[g + "_radius"], "f4")
                    if (
                        rad.shape != data[g + "_radius"].shape
                        or not np.isfinite(rad).all()
                        or np.any(rad <= 0)
                    ):
                        raise ValueError("Invalid physical radius in " + g)
                    data[g + "_radius"] = rad
            expected = data.get(
                g + "_strand_id", np.arange(len(original), dtype=np.int32)
            )
            if g + "_strand_id" in overlay and not np.array_equal(
                overlay[g + "_strand_id"], expected
            ):
                raise ValueError("Overlay rows do not preserve stable IDs in " + g)
            data[g + "_strand_id"] = expected
            # Position-only overlays retain all existing rig and export identity.
            for suffix in ("_host", "_bind", "_lock", "_uv", "_ids", "_weights"):
                key = g + suffix
                if (
                    key in data
                    and key in overlay
                    and not np.array_equal(data[key], overlay[key])
                ):
                    raise ValueError(
                        "Overlay changed inherited binding or family " + key
                    )
    return data


def make_assignments(data, plan, radial, first_hits):
    cameras = _read(plan["camera_file"])
    alternatives = {}
    for g in plan["optical_layers"]:
        xyz, radius = data[g], data[g + "_radius"]
        families, classes, ids = (
            data[g + suffix] for suffix in ("_lock", "_mat", "_strand_id")
        )
        rank = shoulder_order(xyz, families, radial, ids)
        seen = first_hits[g] > 0
        if seen.shape != (len(xyz),):
            raise ValueError("Native first-hit rows differ for " + g)
        covered_families = np.isin(families, np.unique(families[seen]))
        projected = seen.copy()
        for patch in plan["patches"].values():
            if patch.get("protect"):
                projected |= projected_protection(
                    xyz,
                    radius,
                    cameras[patch["view"]],
                    patch["box"],
                    plan["protection_margin_px"],
                )
        alternatives[g + "_baseline"] = classes
        alternatives[g + "_crest"] = assign(classes, families, rank, stable_ids=ids)
        alternatives[g + "_guarded"] = assign(classes, families, rank, seen, ids)
        alternatives[g + "_guarded_projection"] = assign(
            classes, families, rank, projected, ids
        )
        alternatives[g + "_guarded_families"] = assign(
            classes, families, rank, covered_families, ids
        )
    return alternatives


def _apply(data, assignments, mode, palette):
    rows = palette["classes"]
    for name in LAYERS:
        key = name + "_" + mode
        if key not in assignments:
            continue
        classes = assignments[key].astype("i4")
        data[name + "_mat"] = classes
        data[name + "_optical"] = classes
        data[name + "_roughness"] = np.asarray([r["roughness"] for r in rows], "f4")[
            classes
        ]
        data[name + "_pigment"] = np.asarray([r["melanin"] for r in rows], "f4")[
            classes
        ]


def _measure(root, plan, mode, *, full_frame=False):
    result = {}
    src = Path(plan["source"])
    for k, patch in plan["patches"].items():
        v = patch["view"]
        x, y, x1, y1 = patch["box"]
        photo, photo_mask_full = photo_mask(Path(plan["haired"]) / (v + ".png"))
        native_visible = (
            cv2.imread(str(src / "matte" / (v + ".png")), cv2.IMREAD_UNCHANGED)[..., 3]
            / 255
        )
        common = cv2.erode(
            (photo_mask_full & (native_visible >= 0.5)).astype("u1"),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        ).astype(bool)
        mask = (common & (native_visible >= 0.8))[y:y1, x:x1].copy()
        mask[:6] = mask[-6:] = False
        mask[:, :6] = mask[:, -6:] = False
        if mask.sum() < 64:
            raise ValueError("Too few shared optical target pixels in " + k)
        floor = rgba_over_gray(
            cv2.imread(str(src / "renders" / (v + ".png")), cv2.IMREAD_UNCHANGED)
        )
        if full_frame:
            trial = rgba_over_gray(
                cv2.imread(str(root / "renders" / (v + ".png")), cv2.IMREAD_UNCHANGED)
            )[y:y1, x:x1]
        else:
            trial = rgba_over_gray(
                cv2.imread(
                    str(root / "optical-crops" / (k + "-" + mode + ".png")),
                    cv2.IMREAD_UNCHANGED,
                )
            )
        arm = {}
        for label, im in (
            ("reference", photo[y:y1, x:x1]),
            ("floor", floor[y:y1, x:x1]),
            ("candidate", trial),
        ):
            l = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype("f4")
            band = cv2.GaussianBlur(l, (0, 0), 1.1) - cv2.GaussianBlur(l, (0, 0), 4.2)
            arm[label] = {
                "p99": float(np.quantile(l[mask], 0.99)),
                "median": float(np.median(l[mask])),
                "lock_rms": float(band[mask].std()),
            }
        arm["p99_limit"] = (
            max(arm["reference"]["p99"], arm["floor"]["p99"])
            + plan["p99_tolerance_levels"]
        )
        arm["protected"] = bool(patch.get("protect"))
        arm["p99_passed"] = arm["candidate"]["p99"] <= arm["p99_limit"]
        arm["pixels"] = int(mask.sum())
        result[k] = arm
    return result


def prepare(source, geometry, dest, recipe, threads):
    source, geometry, dest, recipe = (
        Path(x).resolve() for x in (source, geometry, dest, recipe)
    )
    if source == dest or source in dest.parents or dest in source.parents:
        raise ValueError("Use an isolated sibling candidate directory")
    dest.mkdir(exist_ok=True, parents=True)
    cfg, calibration = _read(source / "case.json"), _read(recipe)
    if not any(p.get("protect") for p in calibration["patches"].values()):
        raise ValueError(
            "At least one visible crop must protect the frontal highlight tail"
        )
    plan = dict(
        calibration,
        source=str(source),
        haired=cfg["haired"],
        camera_file=cfg["camera_file"],
        geometry=str(geometry),
        threads=threads,
        source_blend_sha256=fingerprint(source / "full-head.blend"),
        geometry_sha256=fingerprint(geometry),
        camera_sha256=fingerprint(cfg["camera_file"]),
    )
    modules = (
        "native_proof.py",
        "native_candidate_scene.py",
        "wetness.py",
        "full_studio.py",
    )
    plan["authoring_source_sha256"] = {
        m: fingerprint(Path(__file__).with_name(m)) for m in modules
    }
    outplan = dest / "proof-plan.json"
    if (
        outplan.is_file()
        and _read(outplan) == plan
        and (dest / "optical-selection.json").is_file()
        and (dest / "reopen.json").is_file()
    ):
        receipt = _read(dest / "reopen.json")
        if receipt["blend_sha256"] == fingerprint(dest / "full-head.blend"):
            return _read(dest / "optical-selection.json")
    json_file(outplan, plan)
    json_file(dest / "case.json", cfg)
    palette = _read(source / "palette.json")
    json_file(dest / "palette.json", palette)
    data = _geometry(source, geometry)
    _save_npz(dest / "bound.npz", data)

    def install():
        _native(
            source / "full-head.blend",
            "from workbench.hair_engine.native_candidate_scene import update_native;update_native(sys.argv[-1])",
            [dest],
            None,
            threads,
            150,
        )

    install()
    _native(
        dest / "full-head.blend",
        "from workbench.hair_engine.native_candidate_scene import guard_hits;guard_hits(sys.argv[-1])",
        [dest],
        None,
        threads,
        150,
    )
    with (
        np.load(source / "families.npz") as family,
        np.load(dest / "guard-hits.npz") as hits,
    ):
        choices = make_assignments(data, plan, family["radial_center"], hits)
    _save_npz(dest / "wet-candidates.npz", choices)
    scores = {}
    sequence = (
        "baseline",
        "crest",
        "guarded",
        "guarded_projection",
        "guarded_families",
    )
    winners = []
    (dest / "optical-crops").mkdir(exist_ok=True)
    for mode in sequence:
        exp = "from workbench.hair_engine.native_candidate_scene import optical_crops;optical_crops(sys.argv[-2],[sys.argv[-1]])"
        _native(
            dest / "full-head.blend",
            exp,
            [dest, mode],
            dest / "optical-crops",
            threads,
            900,
        )
        scores[mode] = _measure(dest, plan, mode)
        safe = all(p["p99_passed"] for p in scores[mode].values() if p["protected"])
        if safe:
            winners.append(mode)
        if safe and mode != "baseline":
            break
    selected = winners[-1] if winners else "baseline"
    _apply(data, choices, selected, palette)
    _save_npz(dest / "bound.npz", data)
    install()
    _native(
        dest / "full-head.blend",
        "from workbench.hair_engine.native_candidate_scene import reopened;reopened(sys.argv[-1])",
        [dest],
        None,
        threads,
        150,
    )
    selection = {
        "selected": selected,
        "protected_highlights_passed": bool(winners),
        "trials": scores,
        "bound_sha256": fingerprint(dest / "bound.npz"),
        "native_sha256": fingerprint(dest / "full-head.blend"),
        "stable_order": "Layer and original within-layer row",
        "geometry_sha256": plan["geometry_sha256"],
    }
    json_file(dest / "optical-selection.json", selection)
    return selection


def freeze_trial(source, trial, selected, dest, recipe, threads):
    """Install the exact controlled optical arm from two or more measured native crops."""
    source, trial, dest, recipe = (
        Path(item).resolve() for item in (source, trial, dest, recipe)
    )
    if any(
        dest == loc or dest in loc.parents or loc in dest.parents
        for loc in (source, trial)
    ):
        raise ValueError(
            "Keep the original scene, measured trial and final publication separate"
        )
    measurement = _read(trial / "proof-plan.json")
    if measurement["source_blend_sha256"] != fingerprint(source / "full-head.blend"):
        raise ValueError("Optical trial used a different native source")
    geom = Path(measurement["geometry"])
    if measurement["geometry_sha256"] != fingerprint(geom):
        raise ValueError("Measured 3D geometry was replaced")
    results = _read(trial / "scores.json")
    if selected not in results or len(results[selected]) < 2:
        raise ValueError(
            "Select an arm with a frontal and an independent camera measurement"
        )
    views = {p["view"] for p in measurement["patches"].values()}
    if len(views) < 2:
        raise ValueError("Optical selection requires at least two cameras")
    entries = trial / "wet-candidates.npz"
    sha = fingerprint(entries)
    for crop in results[selected]:
        image = trial / "optical-crops" / (crop + "-" + selected + ".png")
        receipt = _read(image.with_suffix(".json"))
        if (
            receipt["assignment_sha256"] != sha
            or receipt["sha256"] != fingerprint(image)
            or receipt["samples"] != 384
        ):
            raise ValueError(
                "Measured native optical assignment no longer matches " + crop
            )
    dest.mkdir(parents=True, exist_ok=True)
    plan = dict(measurement, threads=threads, macros=_read(recipe)["macros"])
    json_file(dest / "proof-plan.json", plan)
    json_file(dest / "case.json", _read(source / "case.json"))
    palette = _read(source / "palette.json")
    json_file(dest / "palette.json", palette)
    data = _geometry(source, geom)
    with np.load(entries) as choices:
        _apply(data, choices, selected, palette)
    _save_npz(dest / "bound.npz", data)
    _native(
        source / "full-head.blend",
        "from workbench.hair_engine.native_candidate_scene import update_native;update_native(sys.argv[-1])",
        [dest],
        None,
        threads,
        150,
    )
    _native(
        dest / "full-head.blend",
        "from workbench.hair_engine.native_candidate_scene import reopened;reopened(sys.argv[-1])",
        [dest],
        None,
        threads,
        150,
    )
    limited = [q for q in results[selected].values() if q["protected"]]
    record = {
        "selected": selected,
        "protected_highlights_passed": all(q["p99_passed"] for q in limited)
        if limited
        else None,
        "trials": results,
        "measured_trial": str(trial),
        "measured_assignments_sha256": sha,
        "geometry_sha256": measurement["geometry_sha256"],
        "bound_sha256": fingerprint(dest / "bound.npz"),
        "native_sha256": fingerprint(dest / "full-head.blend"),
        "stable_order": "Original layer and within-layer row",
    }
    json_file(dest / "optical-selection.json", record)
    return record


def render(dest, threads=16):
    dest = Path(dest).resolve(strict=True)
    proof = _read(dest / "optical-selection.json")
    scene = dest / "full-head.blend"
    if (
        fingerprint(scene) != proof["native_sha256"]
        or fingerprint(dest / "bound.npz") != proof["bound_sha256"]
    ):
        raise ValueError("Final groom differs from the reopened candidate")
    cams = _read(_read(dest / "case.json")["camera_file"])
    for stage in ("renders", "matte"):
        out = dest / stage
        out.mkdir(exist_ok=True)
        missing = []
        for view in cams:
            receipt = out / (view + ".json")
            png = out / (view + ".png")
            if receipt.is_file() and png.is_file():
                r = _read(receipt)
                if (
                    r.get("blend_sha256") == proof["native_sha256"]
                    and r.get("image_sha256") == fingerprint(png)
                    and r.get("camera") == cams[view]
                    and r.get("samples") == 384
                    and r.get("device") == "CPU"
                    and r.get("denoised") is False
                    and r.get("filter_width") == 0.75
                ):
                    continue
            missing.append(view)
        if missing:
            exp = "from workbench.hair_engine.full_studio import render;render(sys.argv[-4],sys.argv[-3],sys.argv[-2].split(','),int(sys.argv[-1]),384)"
            log = _native(
                scene,
                exp,
                [dest, stage, ",".join(missing), threads],
                out,
                threads,
                10800,
            )
            (out / "native.log").write_text(log, encoding="utf-8")
    from .native_candidate_review import publish

    publish(dest)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "freeze", "export", "render"))
    parser.add_argument("--source")
    parser.add_argument("--geometry")
    parser.add_argument("--output", required=True)
    parser.add_argument("--recipe")
    parser.add_argument("--trial")
    parser.add_argument("--arm")
    parser.add_argument("--threads", type=int, default=16)
    a = parser.parse_args()
    if a.threads < 1:
        parser.error("threads must be positive")
    if a.stage == "prepare":
        if not all((a.source, a.geometry, a.recipe)):
            parser.error("prepare requires --source, --geometry and --recipe")
        result = prepare(a.source, a.geometry, a.output, a.recipe, a.threads)
        print(
            "Selected",
            result["selected"],
            "protected P99 passed",
            result["protected_highlights_passed"],
        )
    elif a.stage == "freeze":
        if not all((a.source, a.trial, a.arm, a.recipe)):
            parser.error("freeze requires --source, --trial, --arm and --recipe")
        result = freeze_trial(a.source, a.trial, a.arm, a.output, a.recipe, a.threads)
        print("Reopened measured native arm", result["selected"])
    elif a.stage == "export":
        from .candidate_lss import run

        result = run(a.output, a.threads)
        print("Exported", result["physical_curve_counts"])
    else:
        render(a.output, a.threads)


if __name__ == "__main__":
    main()
