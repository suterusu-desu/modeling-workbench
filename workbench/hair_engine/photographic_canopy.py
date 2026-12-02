"""Route existing surface-bound fibres into a photographed canopy of overlapping locks."""

from pathlib import Path
import tempfile

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from ..strand_binding import frame, transport, unit
from ..strand_clearance import Probe, adjust
from ..strand_lss import json_file


def sample_curve(points, fractions):
    """Interpolate an observed polyline with arc-length parameterization."""
    points = np.asarray(points, dtype=float)
    stations = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if len(points) < 2 or np.any(np.diff(stations) <= 0):
        raise ValueError("A stroke requires distinct consecutive stations")
    return PchipInterpolator(stations / stations[-1], points)(fractions)


def triangulate(cameras, observations):
    matrices = [np.asarray(cameras[view]["projection"]) for view in observations]
    basis = np.vstack([m[:, :3] for m in matrices])
    if len(matrices) < 2 or np.linalg.cond(basis) > 8:
        raise ValueError("Use matched stations observed from two different directions")
    rhs = np.vstack(
        [
            (np.asarray(line) - m[:, 3]).T
            for m, line in zip(matrices, observations.values(), strict=True)
        ]
    )
    stations = np.linalg.lstsq(basis, rhs, rcond=None)[0].T
    return gaussian_filter1d(
        sample_curve(stations, np.linspace(0, 1, 81)), 0.75, axis=0, mode="nearest"
    )


def lift_outside(head, points, margin):
    face, _, foot = head.query(points)
    if np.any(face < 0):
        raise ValueError("Unregistered shaft outside head query range")
    normals = head.normal[face]
    distance = ((points.reshape(-1, 3) - foot) * normals).sum(1)
    lift = np.maximum(0, margin - distance)
    return points + (normals * lift[:, None]).reshape(points.shape), lift.reshape(
        points.shape[:-1]
    )


def visible_path(bank, camera, prior, profile):
    f = np.linspace(0, 1, 81)
    pixels = sample_curve(np.asarray(bank["points"]), f)
    axis = np.asarray(camera["toward_camera"])
    projection = np.asarray(camera["projection"])
    plane = (pixels - projection[:, 3]) @ np.linalg.pinv(projection[:, :3]).T
    face, _, hits = prior.image_points(camera, pixels)
    seen = face >= 0
    if seen.sum() < 3:
        raise ValueError("No usable range prior on the observed track")
    depth = np.interp(f, f[seen], hits[seen] @ axis)
    depth = gaussian_filter1d(depth, 3.0, mode="nearest")
    # The second view triangulates the fall nearest the face. The outer banks roll
    # backwards into the cap and take increasingly more depth from the registered clay.
    central = sample_curve(profile, f) @ axis
    influence = bank["depth"]
    depth = depth * (1 - influence) + central * influence
    path = plane + (depth - plane @ axis)[:, None] * axis
    tangent = unit(np.gradient(path, axis=0))
    side = unit(np.cross(tangent, axis))
    normal = unit(np.cross(side, tangent))
    return path, side, normal


def choose_tracks(paths, old, camera, rng, reserve):
    from .surface import project

    xy = project(camera, old)
    avg = xy[:, 6:23].mean(axis=1)
    depth = old[:, 4:19] @ camera["toward_camera"]
    # Select native exteriors which already supply this side of the photographed cap.
    within = (
        (avg[:, 0] > reserve[0]) & (avg[:, 0] < reserve[2]) & (avg[:, 1] < reserve[3])
    )
    valid = within & (depth.mean(1) > reserve[1])
    rows = np.flatnonzero(valid)
    roots = old[rows, 2]
    choices = np.stack([p[0][np.arange(0, 52, 6)] for p in paths])
    costs = cdist(roots, choices.reshape(-1, 3)).reshape(len(roots), len(paths), -1)
    # A follicle can join a lock along its shoulder. Penalize late, short trips
    # gently and avoid nearest-line Voronoi boundaries as visible bands.
    costs += np.linspace(0, 0.010, costs.shape[2])
    cost = costs.min(2)
    choice = np.argmin(cost + rng.gumbel(0, 0.005, cost.shape), axis=1)
    start_index = np.argmin(costs[np.arange(len(rows)), choice], axis=1) * 6
    return rows, choice, start_index


def route_rows(stock, head, tracks, assignment, start, widths, rng):
    curves = stock.copy()
    knots = curves.shape[1]
    # Keeping three knots preserves the exact root, tangent and attachment frame.
    t = np.linspace(0, 1, knots - 3)
    for i, (centre, side, normal) in enumerate(tracks):
        indices = np.flatnonzero(assignment == i)
        n = len(indices)
        if not n:
            continue
        root = stock[indices, 2]
        span = widths[i]
        entry = np.clip(start[indices] / 80 + rng.uniform(-0.07, 0.075, n), 0, 0.63)
        lane = rng.integers(0, 9, n)
        lane_side = rng.uniform(-0.92, 0.92, 9)
        lane_roll = rng.uniform(-0.46, 0.56, 9)
        lane_end = rng.uniform(0.71, 1.02, 9)
        longest = np.argmax(abs(lane_side))
        lane_end[longest] = 1
        stop = np.clip(lane_end[lane] + rng.normal(0, 0.054, n), 0.65, 1)
        f = entry[:, None] + (stop - entry)[:, None] * t

        def value(table):
            return np.stack(
                [np.interp(f, np.linspace(0, 1, len(table)), a) for a in table.T], -1
            )

        profile = np.maximum(0.015, (1 - f**2.75)) ** 0.74
        # Within a bank, neighbouring rafts separate in depth and overlap. Each
        # terminates at a different station with a narrow cross section of its own.
        tuft = (1 - t**2.8)[None] * rng.normal(0, 0.27, (n, 1))
        u = lane_side[lane, None] + tuft + 0.17 * (f - 0.35) * rng.normal(size=(n, 1))
        v = lane_roll[lane, None] + 0.30 * (1 - u**2) + rng.normal(0, 0.10, (n, 1))
        target = value(centre) + span * profile[..., None] * (
            u[..., None] * value(side) + v[..., None] * value(normal)
        )
        # Fan out from a distributed scalp bed. Entry into the visible shoulder
        # is a position- and tangent-continuous cubic blend, with no common plug.
        distance = np.linalg.norm(target[:, 0] - root, axis=1)
        prefix = np.clip(0.19 + 1.7 * distance, 0.19, 0.37)
        blend = np.clip(t[None] / prefix[:, None], 0, 1)
        blend = blend**2 * (3 - 2 * blend)
        tangent = unit(stock[indices, 2] - stock[indices, 1])
        origin = root[:, None] + tangent[:, None] * ((0.002 + 0.018 * t)[None, :, None])
        points = origin * (1 - blend[..., None]) + target * blend[..., None]
        points, _ = lift_outside(head, points, 0.00045)
        curves[indices, 3:] = points
    return curves


def qualify_delta(mesh, posed, points, radius, host, bind):
    from .full_motion import verify_batch

    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    failed = np.zeros(len(host), bool)
    history = []
    for step in range(4):
        counts = {}
        for name, pose in posed.items():
            xyz = (
                points
                if name == "neutral"
                else transport(points, host, bind, mesh.xyz, pose.xyz, mesh.tri)
            )
            centre, swept, inward, _ = verify_batch(
                probe, pose, xyz, radius, host, bind
            )
            flags = centre | swept
            flags[:, 0] |= inward
            rows = np.flatnonzero(flags.any(1))
            counts[name] = len(rows)
            if step == 3:
                failed[rows] = True
            elif len(rows):
                moved = (
                    adjust(
                        probe,
                        xyz[rows],
                        radius[rows],
                        host[rows],
                        pose.xyz,
                        pose.tri,
                        flags[rows],
                        0.0004 * 1.6**step,
                    )
                    - xyz[rows]
                )
                if name != "neutral":
                    tris = mesh.tri[host[rows]]
                    moved = moved @ (
                        frame(pose.xyz[tris]).transpose(0, 2, 1) @ frame(mesh.xyz[tris])
                    )
                points[rows, 3:] += moved[:, 3:]
        history.append(counts)
        if not any(counts.values()):
            break
    return ~failed, history


def build(base, study, dest):
    from .full_motion import poses
    from .registration import clay_arrays, read
    from .volume import head_mesh, sources
    from .surface import Surface

    base, study, dest = map(Path, (base, study, dest))
    cfg, cameras = sources(base)
    head, _ = head_mesh(cfg)
    poses_by_name = poses(base, cfg, head)
    art = read(dest / "banks.json")
    cam = cameras[art["view"]]
    prior = Surface(*clay_arrays(study / art["prior"]))
    profile = triangulate(
        cameras,
        read(study / art["station_file"])["locks"][art["station_lock"]]["observations"],
    )
    tracks = [visible_path(bank, cam, prior, profile) for bank in art["banks"]]
    widths = [b["width"] / cam["pixel_scale_per_m"] for b in art["banks"]]
    rng = np.random.default_rng(824713)
    delta, evidence = {}, {}
    with np.load(base / "bound.npz") as stock:
        for group in ("DampRibbons", "Heroes"):
            old = stock[group]
            roots = old[:, 0] @ cam["toward_camera"]
            # Front-facing half of this 3D cap, allowing the upper near-crown rows.
            selection = art["native_region"]
            rows, choice, start = choose_tracks(
                tracks,
                old,
                cam,
                rng,
                (
                    selection["left"],
                    np.quantile(roots, selection["min_depth_quantile"]),
                    selection["right"],
                    selection["bottom"],
                ),
            )
            radius, host, bind = (
                stock[group + k][rows] for k in ("_radius", "_host", "_bind")
            )
            points = route_rows(old[rows], head, tracks, choice, start, widths, rng)
            keep, hist = qualify_delta(head, poses_by_name, points, radius, host, bind)
            delta[group + "_rows"] = rows[keep]
            delta[group + "_points"] = points[keep]
            delta[group + "_bank"] = choice[keep]
            evidence[group] = {
                "eligible": len(rows),
                "retained": int(keep.sum()),
                "per_bank": np.bincount(choice[keep], minlength=len(tracks)).tolist(),
                "five_pose_repairs": hist,
            }
    np.savez_compressed(dest / "strand-delta.npz", **delta)
    json_file(dest / "geometry.json", evidence)
