"""Redirect existing artist locks through hand-traced, triangulated photograph correspondences."""

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from ..tripo_workflow import packs
from .projection import Mesh, project


def triangulate(cameras, observations):
    # Every annotation is a genuine 2D pixel coordinate in the named registered view.
    m = np.vstack([np.asarray(cameras[k]["projection"]) for k in observations])
    b = np.concatenate([np.asarray(points) for points in observations.values()], axis=1)
    return (b - m[:, 3]) @ np.linalg.pinv(m[:, :3]).T


def retarget(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    src = Path(cfg["bakeoff"])
    dst = root / "artist"
    cams = packs.read(src / "cage/carved/cameras.json")
    spec = packs.read(root / "lock-traces.json")
    with np.load(dst / "fitted.npz") as f:
        data = dict(f)
    with np.load(Path(cfg["floor"]) / "lookdev/surface.npz") as skin:
        mesh = Mesh(skin["xyz"], skin["triangles"])
    cm = cams["front"]
    _, z = mesh.raster(cm, (0, 0, *cm["size"]))
    lines = data["HairMain"]
    roots = lines[:, 0]
    arcs = []
    for lock in spec:
        c = triangulate(cams, lock["views"])
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        l = CubicSpline(distance / distance[-1], c, bc_type="natural")
        arcs.append((c, l))
    weights = []
    for lock, (c, _) in zip(spec, arcs, strict=True):
        rad = lock["root_radius_mm"] * 0.001
        cost = np.linalg.norm(roots - c[0], axis=1) / rad
        weights.append(np.exp(-1.7 * cost**2))
    w = np.stack(weights, axis=1)
    rng = np.random.default_rng(7703)
    # Select coherent follicles across small patches with interleaved boundary fibres.
    cell = np.floor(roots / 0.003).astype("i4")
    _, which = np.unique(cell, axis=0, return_inverse=True)
    pick = rng.uniform(0.025, 0.93, (which.max() + 1, len(spec)))
    assignment = (w * (0.35 + 0.65 * pick[which])).argmax(1)
    report = {}
    for j, (lock, (c, spline)) in enumerate(zip(spec, arcs, strict=True)):
        mask = (assignment == j) & (
            rng.random(len(lines)) < np.clip(2.5 * w[:, j], 0, 0.96)
        )
        ids = np.flatnonzero(mask)
        if not len(ids):
            continue
        p = lines[ids].copy()
        cr = p[:, 0]
        diff = cr - c[0]
        lengths = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)
        t = np.linspace(0, 1, p.shape[1])[None, :]
        tip = np.clip(
            0.98
            + 0.095 * (lengths - np.median(lengths)) / (np.std(lengths) + 1e-7)
            + rng.normal(0, 0.035, len(ids)),
            0.69,
            1.15,
        )
        u = t * tip[:, None]
        target = spline(u.clip(0, 1)) + np.maximum(0, u - 1)[:, :, None] * spline(
            1.0, 1
        )
        # Preserve root diversity and actual within-lock artist detail. Wider groups break into
        # several asymmetrically staggered locks because each receives an independent target.
        target += diff[:, None] * (0.28 + 0.72 * (1 - t) ** 2)[:, :, None]
        residual = p - p.mean(0) - (cr - cr.mean(0))[:, None]
        target += (
            0.27
            * residual
            * np.minimum(
                1,
                0.018
                / np.maximum(0.00001, np.linalg.norm(residual, axis=2, keepdims=True)),
            )
        )
        if lock.get("over_forehead"):
            xy = (
                project(cm, target)
                .round()
                .astype(int)
                .clip(0, np.array(z.shape[::-1]) - 1)
            )
            native = z[xy[:, :, 1], xy[:, :, 0]]
            need = np.maximum(0, native + 0.0019 - target @ cm["toward_camera"])
            target += gaussian_filter1d(np.minimum(0.030, need), 0.8, axis=1)[
                :, :, None
            ] * np.array(cm["toward_camera"])
        fac = np.clip(t / 0.22, 0, 1)
        fac = fac**2 * (3 - 2 * fac)
        lines[ids] = p * (1 - fac[:, :, None]) + target * fac[:, :, None]
        report[lock["name"]] = len(ids)
    np.savez(dst / "fitted.npz", **data)
    packs.write(dst / "traced-locks.json", report)
