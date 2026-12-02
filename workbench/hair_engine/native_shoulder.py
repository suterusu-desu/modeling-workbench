"""Publish a preselected physical shoulder allocation on final registered native coordinates."""

import argparse
from pathlib import Path

import numpy as np

from ..strand_lss import json_file
from ..trials import fingerprint
from .native_proof import _apply, _geometry, _native, _read, _save_npz, render
from .wetness import assign, shoulder_order


def publish(
    source, geometry, output, recipe, prior, threads, retain_materials_from=None
):
    source, geometry, output, recipe, prior = (
        Path(v).resolve() for v in (source, geometry, output, recipe, prior)
    )
    cfg = _read(source / "case.json")
    if geometry.parent == source or output == source:
        raise ValueError("Use a fresh final destination and registered output geometry")
    output.mkdir(parents=True, exist_ok=True)
    recipe = _read(recipe)
    reviewed = _read(prior / "scores.json")
    plan = dict(
        recipe,
        source=str(source),
        geometry=str(geometry),
        geometry_sha256=fingerprint(geometry),
        camera_file=cfg["camera_file"],
        haired=cfg["haired"],
        source_blend_sha256=fingerprint(source / "full-head.blend"),
        threads=threads,
    )
    json_file(output / "proof-plan.json", plan)
    json_file(output / "case.json", cfg)
    palette = _read(source / "palette.json")
    json_file(output / "palette.json", palette)
    data = _geometry(source, geometry)
    allocations = {}
    retained = None
    if retain_materials_from:
        measured = Path(retain_materials_from).resolve()
        release = _read(measured / "optical-selection.json")
        if release["bound_sha256"] != fingerprint(
            measured / "bound.npz"
        ) or fingerprint(measured / "palette.json") != fingerprint(
            output / "palette.json"
        ):
            raise ValueError("The material control's reopened bound or palette changed")
        with np.load(measured / "bound.npz") as control:
            retained = {}
            for g in ("Undercoat", "DampRibbons", "Heroes"):
                for suffix in ("_strand_id", "_lock", "_host", "_bind"):
                    if not np.array_equal(data[g + suffix], control[g + suffix]):
                        raise ValueError(
                            "Physical row identity changed relative to the material control"
                        )
                retained[g] = control[g + "_mat"].copy()
    with np.load(source / "families.npz") as fam:
        center = fam["radial_center"]
        for g in plan["optical_layers"]:
            families = data[g + "_lock"]
            classes = data[g + "_mat"]
            ids = data[g + "_strand_id"]
            if retained is None:
                rank = shoulder_order(data[g], families, center, ids)
                v = assign(classes, families, rank, stable_ids=ids)
            else:
                v = retained[g]
            if any(
                not np.array_equal(
                    np.sort(v[families == k]), np.sort(classes[families == k])
                )
                for k in np.unique(families)
            ):
                raise ValueError(
                    "Published optical inventory changed within family " + g
                )
            allocations[g + "_shoulder"] = v
    _apply(data, allocations, "shoulder", palette)
    if retained is not None:
        for g, classes in retained.items():
            if not np.array_equal(classes, data[g + "_mat"]):
                raise ValueError("A physical material class changed")
        json_file(
            output / "frozen-materials.json",
            {
                "previous_bound_sha256": release["bound_sha256"],
                "previous_palette_sha256": fingerprint(measured / "palette.json"),
                "each_physical_class_exact": {g: len(c) for g, c in retained.items()},
            },
        )
    _save_npz(output / "bound.npz", data)
    _native(
        source / "full-head.blend",
        "from workbench.hair_engine.native_candidate_scene import update_native;update_native(sys.argv[-1])",
        [output],
        None,
        threads,
        180,
    )
    _native(
        output / "full-head.blend",
        "from workbench.hair_engine.native_candidate_scene import reopened;reopened(sys.argv[-1])",
        [output],
        None,
        threads,
        180,
    )
    result = {
        "selected": "shoulder",
        "protected_highlights_passed": None,
        "selection_reason": "Preselected by blinded native broad-packet comparisons. Per-lock material count is conserved and shoulder order is recomputed on each actual final physical centreline. Final full-frame measurements are recorded independently.",
        "prior_native_trial": str(prior),
        "prior_geometry_sha256": _read(prior / "proof-plan.json")["geometry_sha256"],
        "trials": reviewed,
        "geometry_sha256": plan["geometry_sha256"],
        "bound_sha256": fingerprint(output / "bound.npz"),
        "native_sha256": fingerprint(output / "full-head.blend"),
        "stable_order": "Original native layer and within-layer row",
    }
    if retained is not None:
        result["selection_reason"] = (
            "Every physical strand inherits the preceding reopened native groom's exact material class on the same stable row. The only deliberate difference is registered strand geometry."
        )
        result["frozen_control"] = str(measured)
    json_file(output / "optical-selection.json", result)
    from .candidate_lss import run

    run(output, threads)
    render(output, threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "geometry", "output", "recipe", "prior"):
        parser.add_argument("--" + k, required=True)
    parser.add_argument("--threads", default=16, type=int)
    parser.add_argument("--retain-materials-from")
    publish(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
