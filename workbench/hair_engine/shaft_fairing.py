"""Fair sharp shaft joints inside a bounded 3D corridor and qualify their native motion."""

from pathlib import Path
import numpy as np

from ..strand_binding import unit
from ..strand_lss import json_file
from .photographic_canopy import qualify_delta


def joint_turns(points, minimum_span=0.0015):
    edges = np.diff(points, axis=1)
    lens = np.linalg.norm(edges, axis=-1)
    tangents = unit(edges)
    cosine = (tangents[:, 1:] * tangents[:, :-1]).sum(-1)
    turns = np.arccos(np.clip(cosine, -1, 1))
    return np.where(
        (lens[:, 1:] > minimum_span) & (lens[:, :-1] > minimum_span), turns, 0
    )


def fair(points, max_offset, smooth_angle, steps=6):
    trial = points.copy()
    for _ in range(steps):
        prev, here, nxt = trial[:, :-2], trial[:, 1:-1], trial[:, 2:]
        before = np.linalg.norm(here - prev, axis=-1)
        after = np.linalg.norm(nxt - here, axis=-1)
        t = before / np.maximum(1.0e-12, before + after)
        foot = prev + (nxt - prev) * t[..., None]
        excess = (joint_turns(trial) - smooth_angle) / np.radians(45)
        weight = np.minimum(0.65, np.maximum(0, excess))
        trial[:, 1:-1] += (foot - here) * weight[..., None]
        movement = trial - points
        movement *= np.minimum(
            1,
            max_offset
            / np.maximum(1e-10, np.linalg.norm(movement, axis=-1, keepdims=True)),
        )
        trial = points + movement
        trial[:, :3] = points[:, :3]
        trial[:, -1] = points[:, -1]
    return trial


def run(base, geometry, output, max_mm=2.4, angle=38):
    from .full_motion import poses
    from .volume import head_mesh, sources

    base, geometry, output = map(Path, (base, geometry, output))
    output.mkdir(parents=True, exist_ok=True)
    cfg, _ = sources(base)
    head, _ = head_mesh(cfg)
    surfaces = poses(base, cfg, head)
    delta, report = {}, {}
    with np.load(geometry) as groom, np.load(base / "bound.npz") as stock:
        for group in ("Undercoat", "DampRibbons", "Heroes"):
            old = groom[group]
            initial = joint_turns(old)
            ids = np.flatnonzero(initial[:, 2:].max(1) > np.radians(angle + 4))
            included, shafts = [], []
            for rows in np.array_split(ids, max(1, int(np.ceil(len(ids) / 3200)))):
                if not len(rows):
                    continue
                trial = fair(old[rows], max_mm * 0.001, np.radians(angle))
                radius, host, bind = (
                    stock[group + k][rows] for k in ("_radius", "_host", "_bind")
                )
                ok, _ = qualify_delta(head, surfaces, trial, radius, host, bind)
                # A seated follicle and free silhouette tip must stay exact even if a
                # clearance adjustment would otherwise put the tip somewhere safer.
                ok &= np.linalg.norm(trial[:, -1] - old[rows, -1], axis=1) < 1.0e-8
                ok &= (
                    np.max(np.linalg.norm(trial - old[rows], axis=2), axis=1)
                    < max_mm * 0.001 + 1.0e-7
                )
                included.append(rows[ok])
                shafts.append(trial[ok])
            chosen = np.concatenate(included) if included else ids[:0]
            new = np.concatenate(shafts) if shafts else old[:0]
            after = initial.copy()
            after[chosen] = joint_turns(new)

            def describe(v):
                return {
                    "p95_per_shaft_worst_deg": float(
                        np.rad2deg(np.quantile(v.max(1), 0.95))
                    ),
                    "shafts_with_joint_over_120deg": int(
                        (v.max(1) > np.radians(120)).sum()
                    ),
                }

            report[group] = {
                "attempted": len(ids),
                "accepted": len(chosen),
                "before": describe(initial),
                "after": describe(after),
            }
            delta[group + "_rows"] = chosen
            delta[group + "_points"] = new
    np.savez_compressed(output / "strand-delta.npz", **delta)
    json_file(output / "curvature.json", report)
