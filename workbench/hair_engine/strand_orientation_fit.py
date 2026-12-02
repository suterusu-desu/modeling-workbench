"""Adjust visible portions of a rooted groom to multi-view measured hair orientations.

The photograph constrains the projection of a tangent to a line. Each camera
therefore supplies one normal plane in 3D. Depth and sign are retained from
the incumbent shaft, with the unseen portion and native root kept fixed.
"""

from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from ..strand_binding import unit
from ..strand_lss import json_file
from .image_flow import orientation_field
from .photographic_canopy import qualify_delta
from .visible_strands import native_depth


def angle_constraints(d, planes, weights, stiffness):
    tensor = np.broadcast_to(np.eye(3), (*d.shape[:-1], 3, 3)).copy()
    for plane, weight in zip(planes, weights, strict=True):
        tensor += (
            stiffness
            * weight[..., None, None]
            * plane[..., None, :]
            * plane[..., :, None]
        )
    corrected = np.linalg.solve(tensor, d[..., None])[..., 0]
    return unit(corrected) * np.linalg.norm(d, axis=-1, keepdims=True)


def follow_targets(p, desired):
    # Integrate the measured increments through one bounded elastic correction.
    # The second difference term smooths the displacement rather than erasing curl.
    m = p.shape[1]
    eye = np.eye(m)
    d1 = np.diff(eye, axis=0)
    d2 = np.diff(eye, n=2, axis=0)
    system = 0.036 * eye + d1.T @ d1 + 1.05 * d2.T @ d2
    free = np.arange(3, m)
    operator = np.linalg.solve(system[np.ix_(free, free)], d1[:, free].T)
    change = np.einsum("kj,njc->nkc", operator, desired - np.diff(p, axis=1))
    shift = np.zeros_like(p)
    shift[:, free] = change
    return shift


def field_fit(base, composed, dest, train, allowed_owners, fixed_tip_owner=None):
    from .full_motion import poses
    from .registration import photo_mask
    from .surface import project
    from .volume import head_mesh, sources

    base, composed, dest = map(Path, (base, composed, dest))
    dest.mkdir(exist_ok=True, parents=True)
    cfg, cams = sources(base)
    head, _ = head_mesh(cfg)
    posed = poses(base, cfg, head)
    sources_by_view = {}
    with np.load(composed / "coordinates.npz") as data:
        arrays = [data[k] for k in ("Undercoat", "DampRibbons", "Heroes")]
    for view in train:
        photo, mask = photo_mask(Path(cfg["haired"]) / (view + ".png"))
        angle, conf = orientation_field(
            photo[:, :, ::-1], mask, np.ptp(np.where(mask)[1])
        )
        sources_by_view[view] = (
            cams[view],
            np.cos(2 * angle),
            np.sin(2 * angle),
            conf,
            native_depth(cams[view], arrays),
        )
    report, delta = {}, {}
    with (
        np.load(composed / "ownership.npz") as owned,
        np.load(base / "bound.npz") as stock,
    ):
        for name, pool in zip(("DampRibbons", "Heroes"), arrays[1:], strict=True):
            owner = owned[name]
            rows = np.flatnonzero(np.isin(owner, allowed_owners))
            accepted_ids, accepted_points = [], []
            histories = []
            for chunk in np.array_split(rows, max(1, int(np.ceil(len(rows) / 3000)))):
                p = pool[chunk]
                centres = (p[:, 1:] + p[:, :-1]) * 0.5
                step = np.diff(p, axis=1)
                planes, weights = [], []
                for cam, ax, ay, conf, depth in sources_by_view.values():
                    xy = project(cam, centres)
                    location = np.moveaxis(xy[..., ::-1], -1, 0)
                    sample = lambda x: map_coordinates(
                        x, location, order=1, mode="constant", cval=0
                    )
                    th = 0.5 * np.arctan2(sample(ay), sample(ax))
                    m = np.asarray(cam["projection"])
                    plane = unit(
                        -np.sin(th)[..., None] * m[0, :3]
                        + np.cos(th)[..., None] * m[1, :3]
                    )
                    distance = sample(depth) - centres @ cam["toward_camera"]
                    incidence = np.linalg.norm(step @ m[:, :3].T, axis=-1) / np.maximum(
                        1e-12, np.linalg.norm(step, axis=-1) * cam["pixel_scale_per_m"]
                    )
                    w = (
                        sample(conf) ** 1.25
                        * np.clip(1 - np.maximum(0, distance - 0.0012) / 0.0045, 0, 1)
                        * incidence**2
                    )
                    planes.append(plane)
                    weights.append(w)
                desired = angle_constraints(step, planes, weights, 7.5)
                shift = follow_targets(p, desired)
                confidence = np.maximum.reduce(weights)
                influence = np.clip(
                    gaussian_filter1d(
                        np.pad(confidence, ((0, 0), (0, 1)), mode="edge"), 2.5, axis=1
                    )
                    * 3,
                    0,
                    1,
                )
                shift *= influence[..., None]
                length = np.linalg.norm(shift, axis=-1, keepdims=True)
                shift *= np.minimum(1, 0.010 / np.maximum(length, 1e-9))
                shift[:, :3] = 0
                # Existing nape extensions keep their checked distal hem exactly.
                nape = (
                    owner[chunk] == fixed_tip_owner
                    if fixed_tip_owner is not None
                    else np.zeros(len(chunk), bool)
                )
                shift[nape, -10:] *= np.linspace(1, 0, 10)[None, :, None]
                shift[nape, -3:] = 0
                eligible = np.max(np.linalg.norm(shift, axis=2), axis=1) > 0.0007
                ii = chunk[eligible]
                if not len(ii):
                    continue
                trial = (p[eligible] + shift[eligible]).copy()
                rad, host, bind = (
                    stock[name + suffix][ii] for suffix in ("_radius", "_host", "_bind")
                )
                keep, hist = qualify_delta(head, posed, trial, rad, host, bind)
                accepted_ids.append(ii[keep])
                accepted_points.append(trial[keep])
                histories.append(hist)
            delta[name + "_rows"] = (
                np.concatenate(accepted_ids) if accepted_ids else np.empty(0, "i8")
            )
            delta[name + "_points"] = (
                np.concatenate(accepted_points) if accepted_points else pool[:0]
            )
            report[name] = {
                "considered": len(rows),
                "qualified": len(delta[name + "_rows"]),
                "five_pose_repair": histories,
            }
    np.savez_compressed(dest / "strand-delta.npz", **delta)
    json_file(
        dest / "flow.json",
        {
            "fit": list(train),
            "withheld": sorted(set(cams) - set(train)),
            "layers": report,
        },
    )
