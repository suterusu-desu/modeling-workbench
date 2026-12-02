"""Lift individual crown and silhouette strands from two registered camera constraints."""

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from ..strand_binding import unit
from ..strand_lss import json_file
from .photographic_canopy import lift_outside, qualify_delta, sample_curve


def reconstruct(stations, primary, secondary):
    a, b = (np.asarray(cam["projection"]) for cam in (primary, secondary))
    basis = np.stack((a[0], a[1], b[0]))
    if np.linalg.cond(basis[:, :3]) > 8:
        raise ValueError("The second camera cannot resolve depth on these strokes")
    return np.linalg.solve(basis[:, :3], (np.asarray(stations) - basis[:, 3]).T).T


def evaluate(base, front, recipe, output, halo_radius=None):
    """Keep existing follicles and vary arc length and cross-section inside each stroke."""
    from .registration import read
    from .surface import project
    from .volume import head_mesh, sources
    from .full_motion import poses

    base, front, output = map(Path, (base, front, output))
    output.mkdir(exist_ok=True, parents=True)
    cfg, cams = sources(base)
    head, _ = head_mesh(cfg)
    posed = poses(base, cfg, head)
    art = read(recipe)
    primary, secondary = (cams[art[k]] for k in ("primary", "secondary"))
    axis = np.asarray(primary["toward_camera"])
    down = np.linalg.pinv(np.asarray(primary["projection"])[:, :3])[:, 1]
    rng = np.random.default_rng(512493)
    result, observations = {}, {}
    with np.load(base / "bound.npz") as disk, np.load(front) as before:
        if halo_radius is not None:
            if halo_radius <= 0:
                raise ValueError("The physical halo radius must be positive")
            supporting = []
            for group in ("Undercoat", "DampRibbons", "Heroes"):
                p = disk[group].copy()
                if group + "_rows" in before:
                    p[before[group + "_rows"]] = before[group + "_points"]
                supporting.extend(
                    [
                        p[:, 2::2].reshape(-1, 3),
                        ((p[:, 2:-1] + p[:, 3:]) * 0.5)[:, ::2].reshape(-1, 3),
                    ]
                )
            surface = cKDTree(np.concatenate(supporting))
        for name in ("DampRibbons", "Heroes"):
            rows = before[name + "_rows"].copy()
            stock = disk[name][rows]
            points = before[name + "_points"].copy()
            radius, host, bind = (
                disk[name + suffix][rows] for suffix in ("_radius", "_host", "_bind")
            )
            xy = project(primary, points)
            # The opaque crown ends below the loose fine tips visible against the sky.
            # Depress its support only where hand-marked outer hairs will emerge.
            backing = art["crown_support"]
            shape = np.exp(
                -0.5 * ((xy[..., 0] - backing["center_x"]) / backing["width"]) ** 2
            )
            phase = np.clip(
                (backing["lower_y"] - xy[..., 1]) / backing["transition"], 0, 1
            )
            shift = shape * phase**2 * (3 - 2 * phase) * backing["recess_px"]
            shift[:, :3] = 0
            points += (shift[..., None] * down).astype(points.dtype)
            used = np.zeros(len(rows), bool)
            for number, arc in enumerate(art["arcs"]):
                main = name == "DampRibbons"
                if main != (arc["count"] >= 24):
                    continue
                length = points.shape[1]
                route = sample_curve(
                    reconstruct(arc["stations"], primary, secondary),
                    np.linspace(0, 1, 81),
                )
                route = gaussian_filter1d(route, 0.7, axis=0, mode="nearest")
                distance = np.linalg.norm(points[:, 2] - route[0], axis=1)
                tangent = unit(points[:, 2] - points[:, 0])
                aim = unit(route[0] - points[:, 2])
                cost = (
                    distance
                    + 0.008 * (1 - (tangent * aim).sum(1))
                    + rng.uniform(0, 0.009, len(rows))
                )
                cost[used] = np.inf
                use = np.argsort(cost)[: arc["count"]]
                used[use] = True
                root = stock[use, 2]
                v = np.linspace(0, 1, length - 3)
                last = np.clip(rng.normal(0.89, 0.10, len(use)), 0.61, 1)
                last[0] = 1
                f = v * last[:, None]

                def sample(data):
                    return np.stack(
                        [
                            np.interp(f, np.linspace(0, 1, len(data)), col)
                            for col in data.T
                        ],
                        -1,
                    )

                side = unit(np.cross(np.gradient(route, axis=0), axis))
                up = unit(np.cross(side, np.gradient(route, axis=0)))
                half = arc["spread_native_px"] / primary["pixel_scale_per_m"]
                offsets = rng.uniform(-1, 1, (len(use), 1, 2))
                taper = (0.30 + 0.70 * np.maximum(0, 1 - v**2.8))[None, :, None]
                shape = sample(route) + half * taper * (
                    offsets[..., 0, None] * sample(side)
                    + 0.8 * offsets[..., 1, None] * sample(up)
                )
                # A buried curved inlet meets the observed peeling lock along its own tangent.
                d = np.linalg.norm(shape[:, 0] - root, axis=1)
                q = np.clip(v[None] / np.clip(0.17 + d * 2, 0.17, 0.38)[:, None], 0, 1)
                w = (q * q * (3 - 2 * q))[..., None]
                start = root[:, None] + tangent[use, None] * (
                    0.001 + 0.013 * v[None, :, None]
                )
                shape = start * (1 - w) + shape * w
                if halo_radius is not None:
                    # Corresponding positions along independent turnarounds can triangulate
                    # into empty space. Constrain the *entire* arc, including its inlet,
                    # to a narrow halo around the already rooted surrounding groom.
                    flat = shape.reshape(-1, 3)
                    _, ids = surface.query(flat, k=6)
                    nearest = surface.data[ids].mean(axis=1).reshape(shape.shape)
                    offset = shape - nearest
                    distance = np.linalg.norm(offset, axis=-1, keepdims=True)
                    limited = nearest + offset * np.minimum(
                        1, halo_radius / np.maximum(distance, 1e-12)
                    )
                    limited = gaussian_filter1d(limited, 0.75, axis=1, mode="nearest")
                    shape = limited
                shape, _ = lift_outside(head, shape, 0.00043)
                points[use, 3:] = shape
            keep, history = qualify_delta(head, posed, points, radius, host, bind)
            result[name + "_rows"] = rows[keep]
            result[name + "_points"] = points[keep]
            result[name + "_accent_rows"] = rows[used & keep]
            observations[name] = {
                "reassigned": int((used & keep).sum()),
                "total": int(keep.sum()),
                "history": history,
            }
    np.savez_compressed(output / "strand-delta.npz", **result)
    json_file(output / "geometry.json", observations)
