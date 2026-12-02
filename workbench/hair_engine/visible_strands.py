"""Extract visible lock ridges and lift partial observations onto rooted native shafts."""

from pathlib import Path
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from ..strand_binding import unit
from ..strand_lss import json_file
from .canopy_assembly import LAYERS
from .photographic_canopy import lift_outside, qualify_delta, sample_curve


def ridge_paths(photo, support, region, root_ref):
    """Trace the bright shoulder of a visible lock; gaps and junctions end a stroke."""
    g = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype("f4")
    g = cv2.GaussianBlur(g, (0, 0), 0.75)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    av = lambda a: cv2.GaussianBlur(a, (0, 0), 2.0)
    ang = 0.5 * np.arctan2(av(2 * gx * gy), av(gx * gx - gy * gy))
    normal = np.stack((np.cos(ang), np.sin(ang)), -1)
    tangent = np.stack((-normal[..., 1], normal[..., 0]), -1)
    fine = g - cv2.GaussianBlur(g, (0, 0), 2.4)
    broad = g - cv2.GaussianBlur(g, (0, 0), 6.5)
    response = np.maximum(0, 0.7 * fine + 0.3 * broad)
    x0, y0, x1, y1 = region
    inside = np.zeros_like(support)
    inside[y0:y1, x0:x1] = True
    inside &= cv2.erode(support.astype("u1"), np.ones((5, 5), "u1")).astype(bool)
    seeds = np.argwhere(inside & (response > 6))
    seeds = seeds[np.argsort(-response[tuple(seeds.T)], kind="stable")]
    used = np.zeros_like(inside, "u1")
    paths = []
    for yy, xx in seeds:
        if used[yy, xx]:
            continue
        start = np.array([xx, yy], float)

        def march(direction):
            at = start.copy()
            heading = tangent[yy, xx] * direction
            points = []
            for _ in range(100):
                j, i = np.rint(at).astype(int)
                orient = tangent[i, j]
                if orient @ heading < 0:
                    orient = -orient
                if orient @ heading < 0.71:
                    break
                heading = unit((0.66 * heading + 0.34 * orient)[None])[0]
                lateral = np.array([-heading[1], heading[0]])
                d = np.linspace(-1.15, 1.15, 7)
                sample = at + 1.9 * heading + lateral * d[:, None]
                cp = np.rint(sample).astype(int)
                if (
                    (cp < 0).any()
                    or (cp[:, 0] >= g.shape[1]).any()
                    or (cp[:, 1] >= g.shape[0]).any()
                ):
                    break
                e = (
                    map_coordinates(response, [sample[:, 1], sample[:, 0]], order=1)
                    - 0.65 * d * d
                )
                k = e.argmax()
                px, py = cp[k]
                if not inside[py, px] or used[py, px] or e[k] < 1.15:
                    break
                new = sample[k]
                if len(points) > 8 and np.linalg.norm(new - points[-7]) < 6:
                    break
                points.append(new)
                at = new
            return points

        points = march(-1)[::-1] + [start] + march(1)
        if len(points) < 12:
            continue
        path = gaussian_filter1d(np.array(points), 1.35, axis=0, mode="nearest")
        if np.linalg.norm(path[-1] - root_ref) < np.linalg.norm(path[0] - root_ref):
            path = path[::-1]
        cv2.polylines(used, [path.round().astype("i4")], False, 1, 4)
        paths.append(path)
    return paths


def shoulder_width(grey, line, scale):
    """Measure nearest troughs on both sides in the photograph's native pixels."""
    tangent = unit(np.gradient(line, axis=0))
    normal = np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)
    distances = np.linspace(1, 7, 19)
    widths = []
    for sign in (-1, 1):
        probe = line[:, None] + sign * distances[None, :, None] * normal[:, None]
        level = map_coordinates(grey, [probe[..., 1], probe[..., 0]], order=1)
        # Prefer the nearer valley when several overlapping locks share a cross-section.
        widths.append(distances[np.argmin(level + 0.60 * distances, axis=1)])
    physical = gaussian_filter1d((widths[0] + widths[1]) / scale, 4.0, mode="nearest")
    return np.clip(physical, 0.0011, 0.004)


def open_join(old, cut, observed, normal_camera):
    """Join a photographed distal arc to a donor travelling into its inlet."""
    start = old[cut]
    forward = unit((old[cut] - old[cut - 1])[None])[0]
    target = observed[0]
    heading = unit((observed[1] - target)[None])[0]
    gap = target - start
    distance = np.linalg.norm(gap)
    if distance > 0.022:
        return None
    if distance > 0.002 and min(forward @ gap, heading @ gap) < -0.08 * distance:
        return None
    if forward @ heading < 0.25:
        return None
    remaining = len(observed)
    arc = np.linalg.norm(np.diff(observed, axis=0), axis=1).sum()
    n = int(
        np.clip(
            np.rint(remaining * distance / (distance + arc + 1.0e-9)), 2, remaining // 2
        )
    )
    t = np.linspace(0, 1, n + 1)[1:, None]
    p1 = start + forward * (distance / 3)
    p2 = target - heading * (distance / 3)
    inlet = (
        (1 - t) ** 3 * start
        + 3 * (1 - t) ** 2 * t * p1
        + 3 * (1 - t) * t * t * p2
        + t**3 * target
    )
    clean = sample_curve(observed, np.linspace(0, 1, remaining - n + 1))[1:]
    whole = np.vstack((old[: cut + 1], inlet, clean))
    # Verify that the newly visible shoulder does not double back onto a prior
    # exposed part of this same hair. Other fibres may cross this one freely.
    old_side = whole[max(2, cut - 5) : cut + 1]
    new_side = whole[cut + n + max(2, (remaining - n) // 4) :]
    if len(old_side) and len(new_side):
        off = old_side[:, None] - new_side
        flat = off - (off @ normal_camera)[..., None] * normal_camera
        if (
            np.min(np.linalg.norm(off, axis=-1)) < 0.0022
            or np.min(np.linalg.norm(flat, axis=-1)) < 0.0011
        ):
            return None
    edges = unit(np.diff(whole[max(1, cut - 1) : cut + n + 3], axis=0))
    if np.min((edges[1:] * edges[:-1]).sum(1)) < 0.47:
        return None
    return whole[cut + 1 :]


def native_depth(camera, shapes):
    from .surface import project

    size = camera["size"]
    depth = np.full((size[1], size[0]), -np.inf, "f4")
    for curves in shapes:
        for chunk in np.array_split(curves, 12):
            for t in (0, 0.25, 0.5, 0.75, 1):
                p = chunk[:, :-1] * (1 - t) + chunk[:, 1:] * t
                pos = project(camera, p).round().astype(int).reshape(-1, 2)
                z = (p @ camera["toward_camera"]).ravel()
                ok = (
                    (pos[:, 0] >= 0)
                    & (pos[:, 0] < size[0])
                    & (pos[:, 1] >= 0)
                    & (pos[:, 1] < size[1])
                )
                np.maximum.at(depth, (pos[ok, 1], pos[ok, 0]), z[ok])
    bad = ~np.isfinite(depth)
    near = distance_transform_edt(bad, return_distances=False, return_indices=True)
    depth[bad] = depth[tuple(near[:, bad])]
    return cv2.medianBlur(depth, 5)


def sparse_route(base, input_patch, recipe, output):
    from .full_motion import poses
    from .registration import photo_mask
    from .volume import head_mesh, sources

    base, output = Path(base), Path(output)
    output.mkdir(exist_ok=True, parents=True)
    cfg, cams = sources(base)
    cam = cams[recipe["view"]]
    matrix = np.asarray(cam["projection"])
    axis = np.asarray(cam["toward_camera"])
    head, _ = head_mesh(cfg)
    all_poses = poses(base, cfg, head)
    photo, mask = photo_mask(Path(cfg["haired"]) / (recipe["view"] + ".png"))
    paths = ridge_paths(photo, mask, recipe["box"], np.array(recipe["part"]))
    bundled = recipe.get("measured_shoulders", False)
    grey = cv2.GaussianBlur(
        cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype("f4"), (0, 0), 0.8
    )
    rng = np.random.default_rng(628253)
    with np.load(base / "bound.npz") as stock, np.load(input_patch) as patch:
        assembled = []
        for name in LAYERS:
            p = stock[name].copy()
            if name + "_rows" in patch:
                p[patch[name + "_rows"]] = patch[name + "_points"]
            assembled.append(p)
        z = native_depth(cam, assembled)
        overlay = photo.copy()
        out, record, packet = {}, {}, {}
        for group in ("DampRibbons", "Heroes"):
            rows = patch[group + "_rows"]
            start = patch[group + "_points"]
            routed = start.copy()
            used = np.zeros(len(rows), bool)
            track_id = np.full(len(rows), -1, dtype=np.int32)
            cut_index = np.full(len(rows), -1, dtype=np.int32)
            host, bind, radius = [
                stock[group + k][rows] for k in ("_host", "_bind", "_radius")
            ]
            # Search suitable original shaft attachment points in actual three dimensions.
            joins = np.arange(3, 16, 2)
            origins = start[:, joins].reshape(-1, 3)
            tree = cKDTree(origins)
            strand_ids = []
            for track, line in enumerate(paths):
                line = sample_curve(line, np.linspace(0, 1, 55))
                profile = map_coordinates(z, [line[:, 1], line[:, 0]], order=1)
                # Depth changes smoothly along the photographed shoulder; millimetres of relief
                # are geometry. The RGB photograph is never sampled as a fibre material.
                profile = gaussian_filter1d(profile, 3.5, mode="nearest")
                plane = (line - matrix[:, 3]) @ np.linalg.pinv(matrix[:, :3]).T
                lift = rng.uniform(0.0010, 0.0032)
                depth = (
                    profile
                    + lift * np.sin(np.linspace(0, np.pi * 0.92, len(line))) ** 0.8
                )
                path = plane + (depth - plane @ axis)[:, None] * axis
                packet["track_" + str(track)] = path
                widths = shoulder_width(grey, line, cam["pixel_scale_per_m"])
                packet["width_" + str(track)] = widths
                tangent = unit(np.gradient(path, axis=0))
                side = unit(np.cross(tangent, axis))
                L = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
                amount = (
                    int(np.clip(8 + 160 * L, 8, 24)) if group == "DampRibbons" else 2
                )
                if bundled:
                    # Sample a multi-row packet at the measured transverse width;
                    # actual optical classes and fibre radii remain native.
                    width_mm = 1000 * np.median(widths)
                    amount = (
                        int(np.clip(width_mm * (18 + 165 * L), 18, 109))
                        if group == "DampRibbons"
                        else int(width_mm * 2.2)
                    )
                nearby = tree.query(path[0], k=min(2100, len(origins)))[1]
                si, ji = np.divmod(nearby, len(joins))
                jj = joins[ji]
                goodness = np.linalg.norm(origins[nearby] - path[0], axis=1)
                d = unit(start[si, jj] - start[si, jj - 1])
                goodness += 0.0045 * (1 - (d * tangent[0]).sum(1))
                if recipe.get("open_routes"):
                    travel = path[0] - origins[nearby]
                    distances = np.linalg.norm(travel, axis=1)
                    compatible = ((d * tangent[0]).sum(1) > 0.25) & (distances < 0.022)
                    compatible &= (distances < 0.002) | (
                        ((d * travel).sum(1) > -0.08 * distances)
                        & ((travel * tangent[0]).sum(1) > -0.08 * distances)
                    )
                    goodness[~compatible] = np.inf
                goodness += np.where(used[si], 100, 0) + rng.random(len(si)) * 0.002
                chosen = set()
                for j in np.argsort(goodness):
                    row = si[j]
                    if row in chosen or used[row] or goodness[j] > 0.042:
                        continue
                    cut = jj[j]
                    old = start[row]
                    f = np.linspace(0, rng.uniform(0.78, 1), len(old) - cut - 1)
                    coords = np.stack(
                        [np.interp(f, np.linspace(0, 1, len(path)), c) for c in path.T],
                        axis=1,
                    )
                    u = np.stack(
                        [np.interp(f, np.linspace(0, 1, len(path)), c) for c in side.T],
                        axis=1,
                    )
                    if bundled:
                        halfwidth = 0.5 * np.interp(
                            f, np.linspace(0, 1, len(widths)), widths
                        )
                        radial = rng.uniform(-1, 1)
                        section = rng.uniform(0.12, 0.9) * np.sqrt(
                            max(0, 1 - radial**2)
                        )
                        # No view-facing cards: the lock's glancing surface is formed by
                        # original round filaments in a convex, tapered physical section.
                        surface_normal = unit(np.cross(u, np.gradient(coords, axis=0)))
                        face_camera = np.sign(np.mean(surface_normal @ axis))
                        surface_normal *= face_camera or 1
                        coords += (u * radial + surface_normal * section * 0.9) * (
                            halfwidth * (1 - f**3)
                        )[:, None]
                    else:
                        coords += (
                            u * rng.uniform(-0.00057, 0.00057)
                            + axis * rng.uniform(-0.0003, 0.00032)
                        ) * (1 - f[:, None] ** 2)
                    if recipe.get("open_routes"):
                        coords = open_join(old, cut, coords, axis)
                        if coords is None:
                            continue
                    else:
                        progress = np.clip(np.linspace(0, 1, len(f)) / 0.33, 0, 1)
                        t = (progress**2 * (3 - 2 * progress))[:, None]
                        oldtan = unit((old[cut] - old[cut - 1])[None])[0]
                        prefix = (
                            old[cut]
                            + oldtan * (0.001 + np.linspace(0, 0.019, len(f)))[:, None]
                        )
                        coords = (1 - t) * prefix + t * coords
                    coords, _ = lift_outside(head, coords, 0.0005)
                    routed[row, cut + 1 :] = coords
                    chosen.add(row)
                    used[row] = True
                    track_id[row] = track
                    cut_index[row] = cut
                    if len(chosen) == amount:
                        break
                strand_ids.append(len(chosen))
                if group == "DampRibbons":
                    cv2.polylines(
                        overlay,
                        [line.round().astype("i4")],
                        False,
                        (70, 200, 240),
                        1,
                        cv2.LINE_AA,
                    )
            ii = np.flatnonzero(used)
            trial = routed[ii].copy()
            keep, history = qualify_delta(
                head, all_poses, trial, radius[ii], host[ii], bind[ii]
            )
            out[group + "_rows"] = rows[ii[keep]]
            out[group + "_points"] = trial[keep]
            packet[group + "_rows"] = rows[ii[keep]]
            packet[group + "_track"] = track_id[ii[keep]]
            packet[group + "_cut"] = cut_index[ii[keep]]
            record[group] = {
                "selected": len(ii),
                "qualified": int(keep.sum()),
                "history": history,
                "fibres_per_observation": strand_ids,
            }
    cv2.imwrite(str(output / "observed-ridges.png"), overlay)
    json_file(
        output / "capture.json",
        {"tracks": len(paths), "recipe": recipe, "layers": record},
    )
    np.savez_compressed(output / "strand-delta.npz", **out)
    np.savez_compressed(output / "observed-packets.npz", **packet)
