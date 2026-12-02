"""Compose approved whole-shaft edits and verify the assembled groom in native poses."""

from pathlib import Path
import tempfile

import numpy as np

from ..strand_binding import transport
from ..strand_clearance import Probe
from ..strand_lss import json_file
from ..trials import fingerprint

LAYERS = ("Undercoat", "DampRibbons", "Heroes")


def overlay(layer, stock, patches):
    """Later, more localized regions own an overlapping shaft in its entirety."""
    result = stock.copy()
    owner = np.zeros(len(stock), np.int16)
    overlaps = []
    for index, patch in enumerate(patches, 1):
        if layer + "_rows" not in patch:
            continue
        rows, xyz = patch[layer + "_rows"], patch[layer + "_points"]
        if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer):
            raise ValueError("Row IDs must be an integer vector")
        if (
            np.any(rows < 0)
            or np.any(rows >= len(stock))
            or len(np.unique(rows)) != len(rows)
        ):
            raise ValueError("Duplicate or invalid native shaft index")
        if xyz.shape != (len(rows), *stock.shape[1:]) or not np.isfinite(xyz).all():
            raise ValueError("Invalid shaft coordinates or topology")
        if not np.array_equal(xyz[:, 0], stock[rows, 0]):
            raise ValueError("Region moved a frozen follicle")
        overlaps.append(np.bincount(owner[rows], minlength=len(patches) + 1).tolist())
        result[rows] = xyz
        owner[rows] = index
    return result, owner, overlaps


def compose(base, patches, destination):
    from contextlib import ExitStack

    destination = Path(destination)
    destination.mkdir(exist_ok=True, parents=True)
    counts, owners, coordinates = {}, {}, {}
    with ExitStack() as files:
        stock = files.enter_context(np.load(Path(base) / "bound.npz"))
        regions = [files.enter_context(np.load(p)) for p in patches]
        for layer in LAYERS:
            points, owner, overlaps = overlay(layer, stock[layer], regions)
            coordinates[layer] = points
            owners[layer] = owner
            counts[layer] = {
                "ownership": np.bincount(owner, minlength=len(patches) + 1).tolist(),
                "overwritten_by_region": overlaps,
            }
    np.savez(destination / "coordinates.npz", **coordinates)
    np.savez_compressed(destination / "ownership.npz", **owners)
    json_file(
        destination / "assembly.json",
        {
            "regions": [{"path": str(p), "sha256": fingerprint(p)} for p in patches],
            "stock": fingerprint(Path(base) / "bound.npz"),
            "layers": counts,
        },
    )


def verify(base, destination):
    from .full_motion import poses, verify_batch
    from .volume import head_mesh, sources

    base, destination = Path(base), Path(destination)
    cfg, _ = sources(base)
    head, _ = head_mesh(cfg)
    posed = poses(base, cfg, head)
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    stats = {}
    with (
        np.load(base / "bound.npz") as stock,
        np.load(destination / "coordinates.npz") as merged,
    ):
        for layer in LAYERS:
            xyz, rad, host, bind = (
                merged[layer],
                stock[layer + "_radius"],
                stock[layer + "_host"],
                stock[layer + "_bind"],
            )
            for name, mesh in posed.items():
                key = name + "/" + layer
                total = {
                    "shaft_center_hits": 0,
                    "finite_radius_hits": 0,
                    "inward_roots": 0,
                    "root_error_max_mm": 0.0,
                }
                for start in range(0, len(xyz), 4800):
                    q = slice(start, start + 4800)
                    p = (
                        xyz[q]
                        if name == "neutral"
                        else transport(
                            xyz[q], host[q], bind[q], head.xyz, mesh.xyz, head.tri
                        )
                    )
                    c, s, inward, error = verify_batch(
                        probe, mesh, p, rad[q], host[q], bind[q]
                    )
                    total["shaft_center_hits"] += int(c.sum())
                    total["finite_radius_hits"] += int(s.sum())
                    total["inward_roots"] += int(inward.sum())
                    total["root_error_max_mm"] = max(
                        total["root_error_max_mm"], float(np.max(error) * 1000)
                    )
                stats[key] = total
        json_file(destination / "five-poses.json", stats)
    return stats
