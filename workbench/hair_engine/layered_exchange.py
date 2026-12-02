# SPDX-License-Identifier: MIT
"""Encode the qualified four-layer groom and verify portable LSS geometry and absorption."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..strand_lss import export, head_capsule, json_file
from ..strand_validate import validate
from ..trials import fingerprint
from .layered_optics import LAYERS, Pigment


def encode(root, rest, config, model):
    """Write both formats from the same rooted shaft arrays, then read all segments back."""
    pigment = Pigment()
    # A uniform hair pigment drives all four anatomical layers in both consumers.
    mapping = pigment.mapping(model)
    material = [("Scalp eumelanin", pigment.exchange())]
    groups = (*LAYERS, "Guides")
    with np.load(root / "bound.npz") as source:
        ids = {name: source[name + "_mat"] for name in groups}
        bindings = {
            name: (source[name + "_ids"], source[name + "_weights"]) for name in LAYERS
        }
        for name in groups:
            if (
                np.any(source[name + "_optical"])
                or np.any(ids[name])
                or np.any(source[name + "_roughness"] != np.float32(pigment.roughness))
                or np.any(source[name + "_pigment"] != np.float32(pigment.melanin))
            ):
                raise ValueError("Nonuniform authored pigment/roughness in " + name)
            if name in LAYERS:
                root_um = source[name + "_radius"][:, 0] * 1e6
                pop = source[name + "_pop"]
                if not np.isin(pop, (0, 1, 2)).all():
                    raise ValueError("Unknown strand population in " + name)
                for cls, low, high in ((0, 16, 24), (1, 24, 38), (2, 42, 58)):
                    values = root_um[pop == cls]
                    if np.any((values < low - 0.01) | (values > high + 0.01)):
                        raise ValueError(
                            "Root radius outside its authored population in " + name
                        )
        config = dict(
            config,
            physicalLayers=[
                {"id": i, "name": g, "curves": len(source[g]), "mesh": g}
                for i, g in enumerate(LAYERS)
            ],
        )
    export(
        root,
        rest,
        config,
        bindings=bindings,
        materials=material,
        material_ids=ids,
        groups=groups,
        material_extras=[mapping],
    )
    results = validate(
        root,
        rest,
        patch_layers=LAYERS,
        radius_bounds_um={g: (16, 58) for g in groups},
        expected_guides=bindings,
        materials=material,
        material_ids=ids,
    )
    portable = {}
    for name in LAYERS:
        path = root / "rtxcr" / (name + ".gltf")
        doc = json.loads(path.read_text())
        if len(doc["materials"]) != 1 or doc["materials"][0].get("extras") != mapping:
            raise ValueError("Portable material mapping differs")
        portable[name] = {
            "gltf_sha256": fingerprint(path),
            "bin_sha256": fingerprint(path.parent / doc["buffers"][0]["uri"]),
        }
    json_file(
        root / "exchange-parity.json",
        {
            "coordinates_radii_and_buffers_read_back": results,
            "matched_native_material": material[0][1],
            "mapping": mapping,
            "portable": portable,
            "bound_sha256": fingerprint(root / "bound.npz"),
            "native_blend_sha256": fingerprint(root / "full-head.blend"),
            "receipt_scope": "Physical geometry, root bindings, radii and material parameters verified. RTXCR shading was not rendered.",
        },
    )
    return results


def main():
    from .volume import head_mesh, sources

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    cfg, _ = sources(root)
    native = json.loads((root / "native-parity.json").read_text())
    if native["bound_sha256"] != fingerprint(root / "bound.npz") or native[
        "blend_sha256"
    ] != fingerprint(root / "full-head.blend"):
        raise ValueError(
            "Native groom or first-party coordinates changed after the Blender readback"
        )
    mesh, uv = head_mesh(cfg)
    with np.load(Path(cfg["floor"]) / "scan-landmarks.npz") as marks:
        eyes = np.array(
            [marks[k].reshape(-1, 3).mean(0) for k in ("crv_iris_r", "crv_iris_l")]
        )
    options = {
        "dnaSHA256": cfg["dna_sha256"],
        "lod": [{"minDistance_m": 0, "strandFraction": 1, "radiusScale": 1}],
        "simulation": {
            "solver": "family-bound guides",
            "space": "head-local metres",
            "substeps": 4,
            "fixedStep_s": 1 / 120,
        },
        "collisionCapsules": [head_capsule(mesh.xyz, mesh.tri, eyes)],
        "guideInterpolation": "Three native rooted shafts in the authored anatomical layer and sub-clump family",
    }
    encode(
        root,
        {"xyz": mesh.xyz, "triangles": mesh.tri, "uv": uv},
        options,
        native["shader"]["model"],
    )


if __name__ == "__main__":
    main()
