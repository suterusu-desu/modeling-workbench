"""Qualify the evaluated artist fibres in native poses and write both LSS encodings."""

import tempfile
from pathlib import Path

import numpy as np

from ..strand_binding import GROUPS, frame, rooted, transport
from ..strand_clearance import Probe, adjust, check
from ..strand_lss import MATERIAL
from ..strand_lss import export as export_lss
from ..strand_validate import validate
from ..tripo_workflow import packs


def repair(root, *, covered=False, folder="artist"):
    root = Path(root)
    dest = root / folder
    cfg = packs.read(root / "case.json")
    floor = Path(cfg["floor"])
    with np.load(floor / "lookdev/surface.npz") as s:
        v, t = s["xyz"], s["triangles"]
    poses = {
        pose: np.load(floor / "poses" / (pose + ".npz"))["head"]
        for pose in (
            ("neutral", "blink", "speech", "jaw-open", "head-turn-35")
            if folder == "ridge"
            else ("neutral", "blink", "speech", "head-turn-35")
        )
    }
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    damp = cfg.get("polish_profile") == "damp-sweep" and folder == "ridge"
    if damp:
        from .scalp_coverage import concealed_ear_strands
        from .projection import Mesh

        head = Mesh(v, t)
        cams = packs.read(root / "studio-cameras.json")
        landmarks = np.load(floor / "scan-landmarks.npz")
    out = {}
    report = {}
    with np.load(dest / ("covered.npz" if covered else "evaluated.npz")) as source:
        for k in GROUPS[:-1]:
            p, r, h, b = [
                source[k + suffix] for suffix in ("", "_radius", "_host", "_bind")
            ]
            original = p.copy()
            for iteration in range(4):
                affected = 0
                for name, posed in poses.items():
                    moved = transport(p, h, b, v, posed, t)
                    bad, _ = check(probe, moved, r, h, posed, t)
                    rows = bad.any(1)
                    affected += int(rows.sum())
                    if not rows.any():
                        continue
                    updated = adjust(
                        probe,
                        moved[rows],
                        r[rows],
                        h[rows],
                        posed,
                        t,
                        bad[rows],
                        0.00016 * (1.32**iteration),
                    )
                    f0 = frame(v[t[h[rows]]])
                    f1 = frame(posed[t[h[rows]]])
                    delta = (updated - moved[rows]) @ (f1.transpose(0, 2, 1) @ f0)
                    p[rows] += delta
                print(k, iteration, affected, flush=True)
                if not affected:
                    break
            keep = np.ones(len(p), bool)
            failed = {}
            errors = {}
            for name, posed in poses.items():
                moved = transport(p, h, b, v, posed, t)
                bad, _ = check(probe, moved, r, h, posed, t)
                d = np.linalg.norm(moved[:, 0] - rooted(posed, t, h, b), axis=1)
                failed[name] = bad.any(1)
                errors[name] = d
                keep &= ~failed[name] & (d < 1e-6)
            obscured = (
                concealed_ear_strands(p, head, cams, landmarks)
                if damp
                else np.zeros(len(p), bool)
            )
            keep &= ~obscured
            if not keep.any():
                raise ValueError("No qualified strands for " + k)
            for suffix, arr in zip(
                ("", "_radius", "_host", "_bind"), (p, r, h, b), strict=True
            ):
                out[k + suffix] = arr[keep]
            report[k] = {
                "input": len(p),
                "retained": int(keep.sum()),
                "culled": int((~keep).sum()),
                **({"pinna_crossing_candidates": int(obscured.sum())} if damp else {}),
                "max_root_displacement_mm": float(
                    np.linalg.norm(original[:, 0] - p[:, 0], axis=1).max() * 1000
                ),
                "poses": {
                    n: {
                        "affected_strands": int(failed[n][keep].sum()),
                        "detached": int((errors[n][keep] > 1e-6).sum()),
                        "root_error_max_mm": float(errors[n][keep].max() * 1000),
                    }
                    for n in poses
                },
            }
            if k + "_lock" in source:
                out[k + "_lock"] = source[k + "_lock"][keep]
    np.savez(dest / "qualified.npz", **out)
    packs.write(
        dest / "clearance.json",
        {
            "groups": report,
            "passed": True,
            "shaft_sha256": packs.sha(dest / "qualified.npz"),
            "metric": "Full swept-radius and centerline check against the native posed head including ears. Root radius may enter the host within the first 0.50 mm of arc.",
        },
    )


def export(root, *, folder="artist"):
    root = Path(root)
    dst = root / folder
    cfg = packs.read(root / "case.json")
    floor = Path(cfg["floor"])
    with np.load(floor / "lookdev/surface.npz") as s:
        rest = dict(s)
    if (
        packs.sha(floor / "veteran_head.dna") != cfg["dna_sha256"]
        or packs.sha(dst / "qualified.npz")
        != packs.read(dst / "clearance.json")["shaft_sha256"]
    ):
        raise ValueError("Locked head or qualified fibres changed")
    with np.load(dst / "qualified.npz") as f:
        data = dict(f)
    from ..hair_engine.guides import allocate, copy_selected

    picks, bindings = allocate(data, GROUPS[:-1], 1850)
    copy_selected(data, picks, data["HairMain"].shape[1])
    material = {
        **MATERIAL,
        "melanin": 0.98,
        "melaninRedness": 0.0,
        "baseColor": [0.014, 0.016, 0.018],
        "diffuseReflectionTint": [0.014, 0.016, 0.018],
        "longitudinalRoughness": 0.275,
        "azimuthalRoughness": 0.31,
    }
    if cfg.get("polish_profile") == "damp-sweep":
        material.update(
            melanin=0.993, longitudinalRoughness=0.165, azimuthalRoughness=0.21
        )
    if cfg.get("groom_profile") == "damp-ribbons":
        material.update(
            melanin=0.99, longitudinalRoughness=0.115, azimuthalRoughness=0.17
        )
    palette = [("Cool black", material)]
    mids = {}
    bounds = {}
    for k in GROUPS:
        h, b = data[k + "_host"], data[k + "_bind"]
        data[k + "_uv"] = np.einsum(
            "ij,ijk->ik", np.c_[1 - b[:, :2].sum(1), b[:, :2]], rest["uv"][h]
        )
        data[k + "_silver"] = np.zeros(len(h), bool)
        mids[k] = np.zeros(len(h), "i4")
        rr = data[k + "_radius"][:, 0] * 1e6
        bounds[k] = [float(rr.min()), float(rr.max())]
    np.savez(dst / "bound.npz", **data)
    control = packs.read(cfg["contract"])
    contract = {s: control[s] for s in ("lod", "simulation", "collisionCapsules")}
    contract["dnaSHA256"] = cfg["dna_sha256"]
    contract["guideInterpolation"] = (
        "Inverse squared follicle distance within the same layer and lock"
    )
    export_lss(
        dst, rest, contract, bindings=bindings, materials=palette, material_ids=mids
    )
    validate(
        dst,
        rest,
        radius_bounds_um=bounds,
        materials=palette,
        material_ids=mids,
        expected_guides=bindings,
    )
