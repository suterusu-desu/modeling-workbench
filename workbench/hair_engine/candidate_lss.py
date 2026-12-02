"""Refresh native simulation guides from their exact released owner fibres and export both LSS encodings."""

from pathlib import Path

import numpy as np

from ..shape_rig import read_glb
from ..strand_lss import json_file
from ..strand_validate import accessor
from ..trials import fingerprint
from .exchange import encode
from .full_motion import guide_array
from .guides import allocate
from .registration import read
from .studio import LAYERS


def refit_guides(source, proposed):
    budget = len(source["Guides"])
    knots = source["Guides"].shape[1]
    owners, connections = allocate(source, LAYERS, budget)
    if len(owners) != budget:
        raise ValueError("Original scalp guide budget was not reproducible")
    for group in LAYERS:
        old_ids, old_weights = connections[group]
        if not (
            np.array_equal(old_ids, source[group + "_ids"])
            and np.array_equal(old_weights, source[group + "_weights"])
        ):
            raise ValueError(
                "Could not recover original interpolation indices or weights in "
                + group
            )
    if not np.array_equal(guide_array(source, owners, "", knots), source["Guides"]):
        raise ValueError("Original guide centreline does not match its actual owner")
    if not np.array_equal(
        guide_array(source, owners, "_radius", knots), source["Guides_radius"]
    ):
        raise ValueError("Original guide radius does not match its actual owner")
    for suffix in ("", "_radius", "_host", "_bind", "_uv", "_optical", "_lock"):
        proposed["Guides" + suffix] = guide_array(proposed, owners, suffix, knots)
    proposed["Guides_mat"] = proposed["Guides_optical"]
    labels = np.asarray(
        [(LAYERS.index(g), proposed[g + "_lock"][i]) for g, i in owners]
    )
    if not np.array_equal(labels, source["Guides_family"]):
        raise ValueError("A physical guide changed owner family")
    changed = (
        np.linalg.norm(proposed["Guides"] - source["Guides"], axis=2).max(axis=1) * 1000
    )
    owner_rows = np.asarray([i for g, i in owners], dtype="i4")
    layer_rows = labels[:, 0].astype("i4")
    summary = {
        "guides": len(owners),
        "owner_resolution": "Deterministic source allocator reproduced all original guide centerlines, radii, IDs and weights byte-for-byte. Each updated guide is copied directly from its unchanged physical owner, with nested subdivision where needed.",
        "physical_groups": {},
        "nonzero_cross_family_weights": 0,
    }
    for layer, g in enumerate(LAYERS):
        owner_ids = np.flatnonzero(layer_rows == layer)
        rows = owner_rows[owner_ids]
        stride = (knots - 1) // (proposed[g].shape[1] - 1)
        a = proposed["Guides"][owner_ids, ::stride]
        b = proposed[g][rows]
        if not np.array_equal(a, b):
            raise ValueError(
                "Rerouted guides differ from their own physical shafts in " + g
            )
        bad = (
            (labels[proposed[g + "_ids"], 0] != layer)
            | (labels[proposed[g + "_ids"], 1] != proposed[g + "_lock"][:, None])
        ) & (proposed[g + "_weights"] > 0)
        if bad.any():
            raise ValueError("Guide influence outside physical family in " + g)
        diff = changed[owner_ids]
        summary["physical_groups"][g] = {
            "guides": len(rows),
            "rerouted_guides_above_0_001mm": int((diff > 0.001).sum()),
            "max_owner_path_delta_mm_p50_p95_max": np.quantile(
                diff, [0.5, 0.95, 1]
            ).tolist(),
            "all_authored_owner_knots_exact": True,
        }
    return summary, {
        "owner_layer": layer_rows,
        "owner_strand_row": owner_rows,
        "max_path_change_mm": changed,
    }


def run(root, threads):
    from .native_proof import _native, _save_npz

    root = Path(root)
    plan = read(root / "proof-plan.json")
    selection = read(root / "optical-selection.json")
    if selection["native_sha256"] != fingerprint(root / "full-head.blend") or selection[
        "bound_sha256"
    ] != fingerprint(root / "bound.npz"):
        raise ValueError("Optical selection is stale relative to the native candidate")
    previous = root / "lss-proof.json"
    if previous.is_file():
        old = read(previous)
        if old.get("native_sha256") == selection["native_sha256"] and all(
            (root / k).is_file() and fingerprint(root / k) == v
            for k, v in old["files_sha256"].items()
        ):
            return old
    source = Path(plan["source"])
    with np.load(source / "bound.npz") as old, np.load(root / "bound.npz") as current:
        data = dict(current)
        guide_proof, owner_rows = refit_guides(dict(old), data)
    _save_npz(root / "settled.npz", data)
    expansion = read(source / "expansion.json")
    json_file(
        root / "expansion.json",
        {
            "nominal_wet_classes": expansion["nominal_wet_classes"],
            "retained_family_names_from": fingerprint(source / "expansion.json"),
        },
    )
    encode(root)
    _native(
        source / "full-head.blend",
        "from workbench.hair_engine.native_candidate_scene import update_native;update_native(sys.argv[-1])",
        [root],
        None,
        threads,
        150,
    )
    _native(
        root / "full-head.blend",
        "from workbench.hair_engine.native_candidate_scene import reopened;reopened(sys.argv[-1])",
        [root],
        None,
        threads,
        150,
    )
    json_file(root / "guide-refit.json", guide_proof)
    np.savez_compressed(root / "guide-owners.npz", **owner_rows)
    doc, blob = read_glb(root / "groom.glb")
    counts = {}
    offset = 0
    for mesh in doc["meshes"]:
        name = mesh["name"]
        knots = data[name].shape[1]
        seen = []
        for prim in mesh["primitives"]:
            rows = accessor(doc, blob, prim["attributes"]["_STRAND"]).reshape(-1, knots)
            if np.any(rows != rows[:, :1]):
                raise ValueError("Segment IDs differ inside a strand in " + name)
            seen.extend(rows[:, 0].tolist())
        start = 0 if name == "Guides" else offset
        if sorted(seen) != list(range(start, start + len(data[name]))):
            raise ValueError(
                "Missing or duplicated stable exported strand ID in " + name
            )
        counts[name] = len(seen)
        if name != "Guides":
            offset += len(seen)
    files = [
        "groom.glb",
        "groom.json",
        "bound.npz",
        "exchange-parity.json",
        "guide-owners.npz",
        "guide-refit.json",
    ]
    files.extend(
        str(v.relative_to(root)).replace("\\", "/")
        for v in sorted((root / "rtxcr").glob("*"))
        if v.is_file()
    )
    files = [k for k in files if (root / k).is_file()]
    selection["native_sha256"] = fingerprint(root / "full-head.blend")
    selection["bound_sha256"] = fingerprint(root / "bound.npz")
    json_file(root / "optical-selection.json", selection)
    result = {
        "native_sha256": selection["native_sha256"],
        "physical_curve_counts": counts,
        "stable_global_strand_ids_complete": True,
        "guide_centrelines_match_new_owner_paths": True,
        "files_sha256": {k: fingerprint(root / k) for k in files},
    }
    json_file(previous, result)
    return result
