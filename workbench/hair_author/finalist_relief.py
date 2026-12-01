"""Seat the outer artist shafts along the visible lock ridges of the registered hair shell."""

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from ..strand_binding import unit
from ..tripo_workflow import packs
from .cameras import load_photo
from .fields import gabor_field
from .finalist_fit import arc_factor
from .projection import Mesh, project


def photographed_flow(root, src, pack, xyz, tri, samples):
    """Lift measured photographic axes to each locally visible external shell tangent."""
    mesh = Mesh(xyz, tri)
    tree = cKDTree(samples)
    _, near = tree.query(samples, k=12)
    local = samples[near] - samples[near].mean(1)[:, None]
    normal = np.linalg.eigh(local.transpose(0, 2, 1) @ local)[1][:, :, 0]
    radial = samples - np.median(samples, axis=0)
    normal *= np.where((normal * radial).sum(1) >= 0, 1, -1)[:, None]
    tensor = np.zeros((len(samples), 3, 3))
    for view, cam in packs.read(root / "studio-cameras.json").items():
        if view not in ("front", "front-left", "left", "right", "back"):
            continue
        from PIL import Image

        mask = (
            np.array(
                Image.open(src / "cage/carved/refs" / (view + "_mask.png")).convert("L")
            )
            > 127
        )
        theta, conf = gabor_field(
            load_photo(pack / "normalized" / (view + ".png")),
            mask,
            cam["head_window"]["width"],
        )
        # A quarter-scale, geometrically exact ray grid suffices for 4 mm shell clearance.
        quarter = dict(cam, projection=(np.asarray(cam["projection"]) * 0.25).tolist())
        size = np.ceil(np.array(cam["size"]) / 4).astype(int)
        _, depth = mesh.raster(quarter, (0, 0, *size))
        xy = project(cam, samples)
        x, y = xy.round().astype(int).clip(0, np.array(cam["size"]) - 1).T
        dx, dy = (xy * 0.25).round().astype(int).clip(0, size - 1).T
        toward = np.asarray(cam["toward_camera"])
        valid = mask[y, x] & (np.abs(samples @ toward - depth[dy, dx]) < 0.006)
        q = theta[y, x]
        side = np.c_[-np.sin(q), np.cos(q)] @ np.asarray(cam["projection"])[:, :3]
        axis = unit(np.cross(side, normal))
        w = np.nan_to_num(conf[y, x]) * np.maximum(0, normal @ toward) ** 1.5 * valid
        axis = np.nan_to_num(axis)
        tensor += w[:, None, None] * axis[:, :, None] * axis[:, None, :]
    vals, vectors = np.linalg.eigh(tensor)
    return vectors[:, :, -1], np.clip((vals[:, -1] - vals[:, -2]) / 0.12, 0, 1)


def ridges(shell, center):
    """Find positive radial relief relative to a 12 mm neighbourhood on the outer shell."""
    rel = shell - center
    radius = np.linalg.norm(rel, axis=1)
    direction = unit(rel)
    key = np.round(direction / 0.023).astype(int)
    # Eliminate hidden inner shell walls and duplicate sculpt tessellation.
    sorted_ids = np.argsort(-radius)
    _, first = np.unique(key[sorted_ids], axis=0, return_index=True)
    surface = shell[sorted_ids[first]]
    axis = direction[sorted_ids[first]]
    radial = radius[sorted_ids[first]]
    tree = cKDTree(axis)
    d, j = tree.query(axis, k=65)
    w = np.exp(-((d / 0.110) ** 2))
    relief = radial - (w * radial[j]).sum(1) / w.sum(1)
    # One geometric ridge sample per sector. Dense valleys cannot dominate nearest queries.
    kept = (relief > 0.0010) & (d[:, 24] < 0.19)
    return surface, surface[kept], relief[kept]


def seat(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    src = Path(cfg["bakeoff"])
    dst = root / "artist"
    with np.load(dst / "fitted.npz") as f:
        data = dict(f)
    with np.load(src / "cage/carved/geometry.npz") as f:
        xyz, tri = f["hair_xyz"], f["hair_tri"]
    shell = xyz[::4]
    lines = data["HairMain"]
    center = np.median(lines[:, 0], axis=0)
    center[2] = (np.quantile(shell[:, 2], 0.02) + np.quantile(shell[:, 2], 0.98)) * 0.5
    skin, crests, relief = ridges(shell, center)
    if len(crests) < 200:
        raise ValueError("Insufficient measured cage relief")
    bank = cKDTree(crests)
    surface = cKDTree(skin)
    axes, confidence = photographed_flow(root, src, Path(cfg["pack"]), xyz, tri, skin)
    max_change = 0.0
    for p in np.array_split(lines, 64):
        q = p.reshape(-1, 3)
        d, j = bank.query(q, k=5)
        w = np.exp(-((d / (0.003 + d[:, :1])) ** 2))
        target = (crests[j] * w[:, :, None]).sum(1) / w.sum(1)[:, None]
        exterior, i = surface.query(q)
        signed = ((q - skin[i]) * unit(skin[i] - center)).sum(1)
        gate = np.clip(1 - exterior / 0.023, 0, 1) * np.clip(
            (signed + 0.010) / 0.009, 0, 1
        )
        pull = (target - q) * gate[:, None]
        pull *= np.minimum(
            0.78, 0.008 / np.maximum(1e-8, np.linalg.norm(pull, axis=1, keepdims=True))
        )
        delta = gaussian_filter1d(pull.reshape(p.shape), 0.82, axis=1) * arc_factor(p)
        shaft = np.diff(p, axis=1)
        axial = axes[i].reshape(p.shape)[:, 1:].copy()
        axial *= np.where((shaft * axial).sum(2) >= 0, 1, -1)[:, :, None]
        axial = unit(gaussian_filter1d(axial, 1.15, axis=1))
        step = axial * np.linalg.norm(shaft, axis=2, keepdims=True) - shaft
        weight = (gate * confidence[i]).reshape(p.shape[:2])[:, 1:, None]
        correction = np.zeros_like(p)
        for k in range(1, p.shape[1]):
            correction[:, k] = (
                0.78 * correction[:, k - 1] + 0.78 * step[:, k - 1] * weight[:, k - 1]
            )
        correction *= np.minimum(
            1,
            0.013
            / np.maximum(1.0e-8, np.linalg.norm(correction, axis=2, keepdims=True)),
        )
        delta += correction * arc_factor(p)
        p += delta
        max_change = max(max_change, float(np.linalg.norm(delta, axis=2).max()))
    np.savez(dst / "fitted.npz", **data)
    packs.write(
        dst / "shell-relief.json",
        {
            "outer_samples": len(skin),
            "ridge_samples": len(crests),
            "median_crest_mm": float(np.median(relief) * 1000),
            "maximum_shaft_move_mm": max_change * 1000,
        },
    )
