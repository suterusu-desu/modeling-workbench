"""Bind a fresh four-layer groom and qualify its actual fibres on the native actor."""

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np

from ..strand_binding import transport
from ..strand_clearance import Probe
from ..strand_lss import json_file
from ..trials import fingerprint
from .full_motion import guide_array, poses, verify_batch
from .guides import allocate
from .layered_optics import LAYERS as GROUPS
from .layered_optics import Pigment
from .registration import read
from .volume import head_mesh, sources


def initialize(source, dest):
    """Import the character, signed-off references and native pose evidence only."""
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if source == dest:
        raise ValueError("Select a separate destination for the new groom")
    cfg, cameras = sources(source)
    case = {
        k: cfg[k]
        for k in (
            "floor",
            "face",
            "haired",
            "camera_file",
            "dna_sha256",
            "roll_sha256",
            "perimeter_m",
            "part_m",
        )
    }
    case["mode"] = "layered-guide-curves"
    for optional in ("dna_file", "actor_scene"):
        if optional in cfg:
            case[optional] = cfg[optional]
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "case.json").exists() and read(dest / "case.json") != case:
        raise ValueError("Destination is already bound to another character or release")
    json_file(dest / "case.json", case)
    if not (dest / "review-recipe.json").exists():
        regions = {}
        for view, label, box in (
            ("front", "part-and-fringe", (0.15, 0.144, 0.797, 0.55)),
            ("right", "right-temple", (0.30, 0.23, 0.716, 0.684)),
            ("back", "crown-flow", (0.242, 0.144, 0.773, 0.578)),
        ):
            w, h = cameras[view]["size"]
            regions[view] = {
                label: np.rint(np.array(box) * [w, h, w, h]).astype(int).tolist()
            }
        json_file(dest / "review-recipe.json", {"model": "CHIANG", "regions": regions})
    (dest / "poses").mkdir(exist_ok=True)
    for file in ("tilt.json", "tilt.npy"):
        shutil.copyfile(source / "poses" / file, dest / "poses" / file)
    return case


def measure_group(data, group, head, posed, probe):
    curves, radii, host, bind = (
        data[group + k] for k in ("", "_radius", "_host", "_bind")
    )
    accepted = np.ones(len(curves), bool)
    records = {}
    for label, surface in posed.items():
        totals = {
            "strands": len(curves),
            "centreline": 0,
            "swept_radius": 0,
            "inward": 0,
            "detached": 0,
            "max_root_error_um": 0.0,
            "affected_strands": 0,
        }
        for start in range(0, len(curves), 8192):
            rows = slice(start, start + 8192)
            xyz = curves[rows]
            if label != "neutral":
                xyz = transport(
                    xyz, host[rows], bind[rows], head.xyz, surface.xyz, head.tri
                )
            centre, swept, inward, err = verify_batch(
                probe, surface, xyz, radii[rows], host[rows], bind[rows]
            )
            detached = err > 1e-6
            failed = centre.any(1) | swept.any(1) | inward | detached
            accepted[rows] &= ~failed
            totals["centreline"] += int(centre.sum())
            totals["swept_radius"] += int(swept.sum())
            totals["inward"] += int(inward.sum())
            totals["detached"] += int(detached.sum())
            totals["max_root_error_um"] = max(
                totals["max_root_error_um"], float(err.max() * 1e6)
            )
            totals["affected_strands"] += int(failed.sum())
        records[label] = totals
    return accepted, records


def physical_guides(data):
    """Bind simulation to actual qualified family members and retain their owner rows."""
    budget = sum(3 * len(np.unique(data[g + "_lock"])) for g in GROUPS)
    picks, weights = allocate(data, GROUPS, budget)
    knots = max(data[g].shape[1] for g in GROUPS)
    for k in ("", "_radius", "_host", "_bind", "_uv", "_optical", "_lock"):
        data["Guides" + k] = guide_array(data, picks, k, knots)
    labels = np.asarray(
        [(GROUPS.index(g), data[g + "_lock"][i]) for g, i in picks], "i4"
    )
    data["Guides_family"] = labels
    data["Guides_owner"] = np.asarray([i for _, i in picks], "i4")
    for i, g in enumerate(GROUPS):
        ids, w = weights[g]
        match = (labels[ids, 0] == i) & (labels[ids, 1] == data[g + "_lock"][:, None])
        if np.any((w > 0) & ~match):
            raise ValueError(f"Cross-family binding in {g}")
        data[g + "_ids"], data[g + "_weights"] = ids, w
    for i, g in enumerate((*GROUPS, "Guides")):
        n = len(data[g])
        data[g + "_mat"] = np.zeros(n, "u4")
        data[g + "_roughness"] = np.full(n, Pigment().roughness, "f4")
        data[g + "_pigment"] = np.full(n, Pigment().melanin, "f4")
        data[g + "_layer"] = np.full(n, i, "u4")
        layer = i if g != "Guides" else labels[:, 0]
        data[g + "_export_family"] = (data[g + "_lock"] + 10000 * layer).astype("u4")


def qualify(root, *, max_trim_fraction=0.02):
    """Filter isolated contacts only. A coherent colliding lock requires reauthoring."""
    if not 0 <= max_trim_fraction < 1:
        raise ValueError("Expected a fraction in [0, 1)")
    root = Path(root)
    cfg, _ = sources(root)
    mesh, _ = head_mesh(cfg)
    posed = poses(root, cfg, mesh)
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    with np.load(root / "authored.npz") as arc:
        data = dict(arc)
    stats = {}
    omitted = {}
    gates = []
    for group in GROUPS:
        print("Checking", group, len(data[group]), flush=True)
        keep, pose_stats = measure_group(data, group, mesh, posed, probe)
        ids = data[group + "_lock"]
        unique, labels = np.unique(ids, return_inverse=True)
        fractions = np.bincount(labels, weights=~keep) / np.bincount(labels)
        worst = int(np.argmax(fractions))
        good = 1 - keep.mean() <= max_trim_fraction and fractions[worst] <= 0.25
        gates.append(good)
        stats[group] = {
            "poses": pose_stats,
            "authored": len(keep),
            "retained": int(keep.sum()),
            "worst_family": int(unique[worst]),
            "worst_family_trim": float(fractions[worst]),
        }
        omitted[group] = np.flatnonzero(~keep)
        for key in (k for k in data if k == group or k.startswith(group + "_")):
            data[key] = data[key][keep]
    receipt = {
        "authored_sha256": fingerprint(root / "authored.npz"),
        "dna_sha256": cfg["dna_sha256"],
        "groups": stats,
        "passed": bool(all(gates)),
        "follicle_seat_mm": 0.5,
        "root_tolerance_um": 1,
        "evaluation": "Every retained shaft passed every segment on all five complete LOD0 heads, including pinnae. Finite radius excludes the first 0.50 mm of follicle seat.",
    }
    np.savez_compressed(root / "pose-rejected-rows.npz", **omitted)
    json_file(root / "five-poses.json", receipt)
    if not all(gates):
        raise ValueError(
            "Coherent authoring contact: see five-poses.json before export"
        )
    physical_guides(data)
    pending = root / "bound.building.npz"
    np.savez(pending, **data)
    pending.replace(root / "bound.npz")
    receipt.update(
        bound_sha256=fingerprint(root / "bound.npz"),
        guides=len(data["Guides"]),
        guide_witness="Each guide is an exact copy of a retained, five-pose-tested physical fibre in its own family.",
    )
    json_file(root / "five-poses.json", receipt)
    return receipt


def verify_bound(root):
    """Independently reopen and inspect every finite-radius exported fibre and guide."""
    cfg, _ = sources(root)
    head, _ = head_mesh(cfg)
    surfaces = poses(root, cfg, head)
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    sha = fingerprint(root / "bound.npz")
    author = read(root / "five-poses.json")
    if not author["passed"] or author["bound_sha256"] != sha:
        raise ValueError("Stale authoring qualification")
    groups = {}
    passed = True
    with np.load(root / "bound.npz") as data:
        for name in (*GROUPS, "Guides"):
            ok, groups[name] = measure_group(data, name, head, surfaces, probe)
            passed &= bool(ok.all())
    receipt = {
        "bound_sha256": sha,
        "dna_sha256": cfg["dna_sha256"],
        "openriglogic": read(root / "poses/tilt.json")["runtime"],
        "passed": passed,
        "follicle_seat_mm": 0.5,
        "root_tolerance_um": 1.0,
        "groups": groups,
    }
    json_file(root / "posed-geometry.json", receipt)
    if not passed:
        raise ValueError("The frozen physical geometry failed the independent reopen")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    init = sub.add_parser("initialize")
    init.add_argument("source", type=Path)
    init.add_argument("destination", type=Path)
    check = sub.add_parser("qualify")
    check.add_argument("destination", type=Path)
    verify = sub.add_parser("verify")
    verify.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.stage == "initialize":
        initialize(args.source, args.destination)
    elif args.stage == "qualify":
        qualify(args.destination)
    else:
        verify_bound(args.destination)


def run_layered(root, stage):
    """Drive the editable layered asset through the standard hair-engine entry point."""
    import subprocess
    import sys

    from .capillary_fibres import author
    from .layered_review import guide_plates
    from .ribbon_comparison import capture, publish
    from .ribbon_rig import author_guides

    recipe_path = root / "review-recipe.json"
    guide_path = root / "layer-guides.npz"
    if stage in ("register", "geometry", "all"):
        sources(root)
        # An artist can provide a previously edited and rooted guide archive.
        # Explicitly regenerating those controls is a separate author_guides operation.
        if not guide_path.is_file():
            author_guides(root)
        guide_plates(root)
    if stage in ("geometry", "all"):
        author(root, guide_path, count=99000, knots=20)
        qualify(root)
        verify_bound(root)
    if stage in ("studio", "all"):
        plan = read(recipe_path)
        studio = [sys.executable, "-m", "workbench.hair_engine.layered_studio"]

        def native(operation, *opts, timeout=800):
            subprocess.run(
                [*studio, operation, str(root), *opts], check=True, timeout=timeout
            )

        if not (root / "atlas/atlas.json").is_file():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "workbench.hair_engine.card_atlas",
                    str(root / "atlas"),
                ],
                check=True,
                timeout=900,
            )
        native("build")
        from .card_clearance import check

        check(root)
        if not read(root / "card-clearance.json")["passed"]:
            raise ValueError(
                "Card surface or root cap intersects a native pose; inspect card-clearance.json"
            )
        for model in ("CHIANG", "HUANG"):
            native("ab", "--model", model)
        native("ab-matte", "--samples", "64")
        from .layered_optics_compare import compare

        compare(root, plan.get("model", "CHIANG"), plan.get("optics_observation"))
        native("select", "--model", plan.get("model", "CHIANG"))
        subprocess.run(
            [sys.executable, "-m", "workbench.hair_engine.layered_exchange", str(root)],
            check=True,
            timeout=600,
        )
        for arm in ("cards", "lss"):
            for pass_name, samples in (("renders", 384), ("matte", 64)):
                capture(root, arm, pass_name, samples, 16)
    if stage in ("review", "all"):
        publish(root)
        return {
            "posed_clearance": read(root / "posed-geometry.json")["passed"]
            and read(root / "card-clearance.json")["passed"],
            "owner_accepted": False,
            "review": str(root / "review.html"),
        }
    return {"stage": stage, "output": str(root)}


if __name__ == "__main__":
    main()
