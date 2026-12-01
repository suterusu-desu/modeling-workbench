"""Cover photo-supported visible scalp gaps with nearby donor shafts, leaving exposed skin free."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ..likeness_audit.surface import bindings
from ..strand_binding import GROUPS, unit
from ..tripo_workflow import packs
from .projection import Mesh


def cover(root):
    """Read native Cycles coverage and route proximal shafts; actual follicles and distal locks stay fixed."""
    root = Path(root)
    cfg = packs.read(root / "case.json")
    floor = Path(cfg["floor"])
    src = Path(cfg["bakeoff"])
    dst = root / "artist"
    with np.load(dst / "evaluated.npz") as f:
        data = dict(f)
    with np.load(floor / "lookdev/surface.npz") as s:
        mesh = Mesh(s["xyz"], s["triangles"])
    norms = unit(
        np.cross(
            mesh.xyz[mesh.tri[:, 1]] - mesh.xyz[mesh.tri[:, 0]],
            mesh.xyz[mesh.tri[:, 2]] - mesh.xyz[mesh.tri[:, 0]],
        )
    )
    root_positions = np.vstack([data[k][:, 0] for k in GROUPS[:-1]])
    root_tree = cKDTree(root_positions)
    gaps = []
    normal = []
    for view, cam in packs.read(root / "studio-cameras.json").items():
        matte = root / "hairline-witness/studio" / (view + "-matte.png")
        if not matte.is_file():
            continue
        coverage = np.array(Image.open(matte).getchannel("A")) / 255
        target = (
            np.array(
                Image.open(src / "cage/carved/refs" / (view + "_mask.png")).convert("L")
            )
            > 127
        )
        y, x = np.where((target & (coverage < 0.42))[::3, ::3])
        xy = np.c_[x * 3, y * 3]
        h, b = bindings(mesh, cam, xy)
        keep = h >= 0
        h, b = h[keep], b[keep]
        pts = np.einsum("ij,ijk->ik", b, mesh.xyz[mesh.tri[h]])
        eligible = (root_tree.query(pts)[0] < 0.004) & (
            norms[h] @ cam["toward_camera"] > 0.1
        )
        gaps.append(pts[eligible])
        normal.append(norms[h[eligible]])
    if not gaps:
        raise ValueError("Missing native scalp witness")
    points = np.vstack(gaps)
    normals = np.vstack(normal)
    if not len(points):
        np.savez(dst / "covered.npz", **data)
        packs.write(
            dst / "hairline-coverage.json",
            {"measured_gap_samples": 0, "redirected_proximal_shafts": {}},
        )
        return
    _, ids = np.unique(np.floor(points / 0.0009).astype(int), axis=0, return_index=True)
    points, normals = points[ids], normals[ids]
    tree = cKDTree(points)
    report = {}
    for group in GROUPS[:-1]:
        p = data[group]
        roots = p[:, 0]
        d, idx = tree.query(roots, k=8)
        direction = unit(p[:, min(3, p.shape[1] - 1)] - roots)
        towards = points[idx] - roots[:, None]
        alignment = (unit(towards) * direction[:, None]).sum(2)
        # Choose a nearby gap reachable in the shaft's original growth hemisphere.
        penalty = (
            abs(d - 0.0037) + 0.003 * (1 - alignment) + 0.008 * (alignment < -0.28)
        )
        best = penalty.argmin(1)
        row = np.arange(len(p))
        d = d[row, best]
        idx = idx[row, best]
        use = (d < 0.008) & (d > 0.0009) & (penalty[row, best] < 0.009)
        if group == "HairMain":
            use &= np.random.default_rng(9881).random(len(p)) < 0.58
        strands = p[use].copy()
        g = points[idx[use]] + 0.00048 * normals[idx[use]]
        arc = np.c_[
            np.zeros(len(strands)),
            np.linalg.norm(np.diff(strands, axis=1), axis=2).cumsum(1),
        ]
        station = np.maximum(0.0046, d[use] + 0.0012)
        # A constrained displacement has zero value and derivative at both endpoints.
        # Compare to the first *actual* station for coarse native 20-point scalp shafts.
        pick = np.clip(np.abs(arc - station[:, None]).argmin(1), 1, p.shape[1] - 2)
        row = np.arange(len(strands))
        at = arc[row, pick]
        u = arc / np.maximum(at[:, None], 1e-6)
        influence = np.sin(np.pi * 0.5 * np.minimum(u, 1)) ** 2 * np.exp(
            -(np.maximum(u - 1, 0) ** 2) / 0.9
        )
        delta = g - strands[row, pick]
        delta *= np.minimum(
            0.91,
            0.008 / np.maximum(1.0e-9, np.linalg.norm(delta, axis=1, keepdims=True)),
        )
        p[use] += delta[:, None] * influence[:, :, None]
        report[group] = int(use.sum())
    np.savez(dst / "covered.npz", **data)
    packs.write(
        dst / "hairline-coverage.json",
        {"measured_gap_samples": len(points), "redirected_proximal_shafts": report},
    )
