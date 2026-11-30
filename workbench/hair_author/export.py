"""Publish the collision-qualified physical strand streams and validate their binary readback."""

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from ..strand_binding import GROUPS
from ..strand_lss import export as write_lss
from ..strand_validate import validate
from .edits import atomic
from .synthesis import sha

RADIUS_UM = {
    "HairMain": (32, 52),
    "BabyHairFront": (18, 35),
    "BabyHairBack": (18, 35),
    "Guides": (18, 52),
}


def optical_palette(data, material, reflectances=None):
    """Quantize per-fiber optics for RTXCR, retaining exact authored values on Bureau lines."""
    base = dict(material)
    palette = [("Calibrated charcoal", base)]
    seeds = [(0.0, 1.0)]
    samples = (
        (-0.017, 0.86),
        (-0.017, 1.12),
        (0.017, 0.86),
        (0.017, 1.12),
    )
    if reflectances is not None:
        samples = [(rough, float(p)) for rough in (-0.017, 0.017) for p in reflectances]
    for rough, pigment in samples:
        m = dict(base)
        m.update(
            longitudinalRoughness=float(base["longitudinalRoughness"] + rough),
            azimuthalRoughness=float(base["azimuthalRoughness"] + rough),
            baseColor=(np.array(base["baseColor"]) * pigment).tolist(),
            melanin=float(np.clip(base["melanin"] - 0.065 * (pigment - 1), 0, 1)),
        )
        m["diffuseReflectionTint"] = m["baseColor"]
        palette.append((f"Charcoal {len(palette)}", m))
        seeds.append((rough, pigment))
    m = dict(base)
    m.update(
        baseColor=[0.26, 0.275, 0.29],
        melanin=0.22,
        melaninRedness=0.0,
        diffuseReflectionTint=[0.26, 0.275, 0.29],
    )
    palette.append(("Cool silver", m))
    ids = {}
    for group in GROUPS[:-1]:
        rough = data[group + "_roughness"] - base["longitudinalRoughness"]
        pigment = data[group + "_pigment"]
        distance = np.stack(
            [
                ((rough - r) / 0.017) ** 2 + ((pigment - p) / 0.13) ** 2
                for r, p in seeds
            ],
            axis=1,
        )
        ids[group] = np.where(
            data[group + "_silver"], len(palette) - 1, distance.argmin(1)
        ).astype("i4")
    return palette, ids


def qualified_inputs(folder):
    """Reject independently stale source, attachment, guide, motion and clearance receipts."""
    folder = Path(folder)
    spec = json.loads((folder / "case.json").read_text())
    synthesis = json.loads((folder / "synthesis.json").read_text())
    if (
        any(sha(folder / n) != v for n, v in synthesis["sources"].items())
        or sha(folder / "bound.npz") != synthesis["bound_sha256"]
        or sha(folder / "guide-bindings.npz") != synthesis["guide_bindings_sha256"]
        or sha(folder / "clearance.json") != synthesis["clearance_sha256"]
    ):
        raise ValueError(
            "Source guides or the clearance-qualified strand packet have changed"
        )
    if sha(spec["native_poses"]) != synthesis["native_poses_sha256"]:
        raise ValueError("Active motion differs from the collision-tested poses")
    clear = json.loads((folder / "clearance.json").read_text())
    if not clear["passed"]:
        raise ValueError("The posed clearance test is open")
    if not spec.get("groom_contract"):
        raise ValueError(
            "The export requires the signed head’s simulation and collision contract in case.groom_contract"
        )
    cfg = json.loads(Path(spec["groom_contract"]).read_text())
    if (
        cfg["dnaSHA256"] != sha(spec["dna"])
        or cfg["dnaSHA256"] != synthesis["dna_sha256"]
    ):
        raise ValueError("Groom contract and signed head DNA differ")
    return spec, synthesis, cfg


def export(folder):
    folder = Path(folder)
    spec, synthesis, cfg = qualified_inputs(folder)
    contract_hash = sha(spec["groom_contract"])
    cfg["physicalLayers"] = [
        {"id": i, "name": name, "curves": synthesis["layers"][name], "mesh": mesh}
        for i, (name, mesh) in enumerate(
            zip(
                ("underfill", "main", "front", "back"),
                ("HairMain", "HairMain", "BabyHairFront", "BabyHairBack"),
            )
        )
    ]
    cfg["guideInterpolation"] = synthesis.get(
        "guide_interpolation",
        "three nearest guides in the same physical layer and macro/sub-clump family; inverse squared rest distance in follicle, mid-shaft and tip displacement",
    )
    look = json.loads((folder / "appearance-calibration.json").read_text())
    with np.load(folder / "geometry.npz") as src:
        rest = {k: src[k] for k in ("xyz", "triangles", "uv")}
    with np.load(folder / "bound.npz") as data:
        mat, ids = optical_palette(
            data, look["NV_materials_hair"], look.get("reflectance_palette")
        )
    with np.load(folder / "guide-bindings.npz") as g:
        guide = {k: (g[k + "_guides"], g[k + "_guide_weights"]) for k in GROUPS[:-1]}
    with tempfile.TemporaryDirectory(dir=folder, prefix=".lss-build-") as temp:
        work = Path(temp)
        try:
            os.link(folder / "bound.npz", work / "bound.npz")
        except OSError:
            shutil.copyfile(folder / "bound.npz", work / "bound.npz")
        write_lss(
            work,
            rest,
            cfg,
            bindings=guide,
            materials=mat,
            material_ids=ids,
            portable_guides=bool(spec.get("scan_carve")),
        )
        proof = validate(
            work,
            rest,
            radius_bounds_um=look.get("root_radius_um", RADIUS_UM),
            expected_guides=guide,
            materials=mat,
            material_ids=ids,
        )
        proof.update(
            bound_sha256=synthesis["bound_sha256"],
            guide_bindings_sha256=synthesis["guide_bindings_sha256"],
            material_sha256=sha(folder / "appearance-calibration.json"),
            contract_sha256=contract_hash,
            layers=synthesis["layers"],
            asset_sha256={
                p.relative_to(work).as_posix(): sha(p)
                for p in [
                    work / "groom.glb",
                    work / "groom.json",
                    *sorted((work / "rtxcr").iterdir()),
                ]
            },
        )
        qualified_inputs(folder)
        if sha(spec["groom_contract"]) != contract_hash:
            raise ValueError("Simulation and collision contract changed during export")
        rtx = folder / "rtxcr"
        rtx.mkdir(exist_ok=True)
        for p in (work / "rtxcr").iterdir():
            os.replace(p, rtx / p.name)
        for n in ("groom.glb", "groom.json"):
            os.replace(work / n, folder / n)
        atomic(folder / "export-check.json", json.dumps(proof, indent=2).encode())
    return proof
