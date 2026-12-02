"""Recover physical packet authorship through explicitly named coordinate-only postprocesses."""

from pathlib import Path

import numpy as np

from ..trials import fingerprint
from .review import read


def lineage(layer, geometry, observed, assembly, pass_through):
    """Later authoring replaces an owner; later declared smoothing preserves that owner's identity."""
    observed = Path(observed).resolve()
    assembly = Path(assembly).resolve()
    recipe = read(assembly)
    entries = [
        (Path(item["path"]).resolve(), item["sha256"]) for item in recipe["regions"]
    ]
    transparent = {Path(p).resolve() for p in pass_through}
    known = {p for p, h in entries}
    if observed not in known or not transparent <= known or observed in transparent:
        raise ValueError(
            "Packet and smoothing provenance must be distinct recorded inputs"
        )
    with np.load(observed) as original:
        rows = original[layer + "_rows"]
        start = original[layer + "_points"]
    index = np.full(len(geometry), -1, "i4")
    index[rows] = np.arange(len(rows))
    state = np.zeros(len(rows), bool)
    last = None
    for path, sha in entries:
        if fingerprint(path) != sha:
            raise ValueError("Recorded geometry input changed: " + str(path))
        with np.load(path) as patch:
            if layer + "_rows" not in patch.files:
                continue
            material = index[patch[layer + "_rows"]]
            hit = material >= 0
            local = material[hit]
            if path == observed:
                last = start.copy()
            if last is None:
                continue
            if path not in transparent:
                state[local] = path == observed
            last[local] = patch[layer + "_points"][hit]
    if last is None or not np.array_equal(last, geometry[rows]):
        raise ValueError(
            "Recorded assembly does not reconstruct the actual measured coordinates"
        )
    owners = np.zeros(len(geometry), bool)
    owners[rows] = state
    return owners


def audit(trial, observations, assembly, pass_through):
    trial = Path(trial)
    plan = read(trial / "proof-plan.json")
    result = {}
    with np.load(trial / "bound.npz") as geometry:
        for group in plan["optical_layers"]:
            result[group] = lineage(
                group, geometry[group], observations, assembly, pass_through
            )
    np.savez_compressed(trial / "rail-owners-lineage.npz", **result)
    return {k: int(v.sum()) for k, v in result.items()}
