"""Seat posterior locks on the native neck and feather the photographed frontal boundary."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..skin_transfer import cast
from ..strand_binding import unit
from .projection import project


def fade(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def seat_nape(points, mesh, helix, station, *, profiles=(), layers=None):
    """Move free posterior lengths onto successive horizontal neck sections."""
    origin = np.median(helix, axis=0)
    ear_floor = np.min(helix[:, 2])
    offset = 0
    for line in np.array_split(points, max(1, len(points) // 1200)):
        strata = layers[offset : offset + len(line)] if layers is not None else None
        offset += len(line)
        shape = line.shape
        p = line.reshape(-1, 3)
        low = fade((ear_floor + 0.037 - p[:, 2]) / 0.036)
        rear = fade((origin[0] - p[:, 0] - 0.008) / 0.041)
        w = low * rear * np.broadcast_to(fade(station / 0.23), shape[:2]).ravel()
        active = np.flatnonzero(w > 0)
        if not len(active):
            continue
        q = p[active]
        axis = np.column_stack((np.full(len(q), origin[0]), np.zeros(len(q)), q[:, 2]))
        outward = unit(q - axis)
        start = axis + 0.28 * outward
        hit, _, distance = cast(mesh.scene, start, -outward)
        feet = start - np.where(hit >= 0, distance, 0)[:, None] * outward
        gap = np.einsum("ij,ij->i", q - feet, outward)
        # Leave a soft thickness gradient where locks emerge from behind the pinna.
        keep = 0.0033 + 0.0048 * (1 - low[active])
        for side, cam, edge in profiles:
            xy = project(cam, feet)
            row = xy[:, 1].round().astype(int).clip(0, len(edge) - 1)
            slope = outward @ np.array(cam["projection"])[0, :3]
            valid = (
                (q[:, 1] * side >= 0)
                & (abs(slope) > 0.22 * cam["pixel_scale_per_m"])
                & (hit >= 0)
            )
            reach = (edge[row] - xy[:, 0]) / np.where(valid, slope, 1)
            available = np.clip(reach, 0.004, 0.105)
            # The photograph supports several layers between neck and silhouette.
            # The inner layer fills the air wedge while outer locks keep the nape mass.
            depth_fraction = strata[active // shape[1]]
            keep = np.where(valid, 0.002 + depth_fraction * available, keep)
        shift = np.where(hit >= 0, np.maximum(0, gap - keep) * w[active], 0)
        p[active] -= shift[:, None] * outward


def profile_edges(cameras, source):
    from PIL import Image
    from scipy.ndimage import median_filter

    rows = []
    for name, side in (("left", 1), ("right", -1)):
        mask = np.array(Image.open(source / (name + "_mask.png")).convert("L"))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), "u1")) > 127
        edge = (
            mask.shape[1] - 1 - mask[:, ::-1].argmax(1) if side == 1 else mask.argmax(1)
        )
        valid = mask.any(1)
        edge = np.interp(np.arange(len(mask)), np.flatnonzero(valid), edge[valid])
        rows.append(
            (side, cameras[name], gaussian_filter1d(median_filter(edge, 15), 6))
        )
    return rows


def scatter_margin_roots(points, hosts, bary, mesh, cam, mask, rng):
    from ..likeness_audit.surface import bindings

    binary = (mask > 0).astype("u1")
    field = cv2.distanceTransform(binary, cv2.DIST_L2, 5) - cv2.distanceTransform(
        1 - binary, cv2.DIST_L2, 5
    )
    field = cv2.GaussianBlur(field, (0, 0), 3.5)
    gy, gx = np.gradient(field)
    xy = project(cam, points[:, 0])
    x, y = xy.round().astype(int).clip(0, np.array(cam["size"]) - 1).T
    depth = field[y, x] / cam["pixel_scale_per_m"]
    active = np.flatnonzero(
        (depth < 0.009)
        & (depth > -0.012)
        & (points[:, 0, 0] > 0.027)
        & (points[:, 0, 2] > 0.15)
        & (abs(points[:, 0, 1]) < 0.071)
    )
    gradient = unit(np.c_[gx[y[active], x[active]], gy[y[active], x[active]]])
    distance = (
        rng.triangular(0.001, 0.006, 0.015, len(active))
        * cam["pixel_scale_per_m"]
        * fade((0.010 - depth[active]) / 0.009)
    )
    jitter = rng.normal(0, 0.23, len(active)) * distance
    sample = (
        xy[active]
        + distance[:, None] * gradient
        + jitter[:, None] * gradient[:, ::-1] * [-1, 1]
    )
    hit, weights = bindings(mesh, cam, sample)
    valid = hit >= 0
    ids = active[valid]
    corners = mesh.xyz[mesh.tri[hit[valid]]]
    roots = np.einsum("ij,ijk->ik", weights[valid], corners)
    near = np.linalg.norm(roots - points[ids, 0], axis=1) < 0.032
    ids = ids[near]
    shift = roots[near] - points[ids, 0]
    t = np.linspace(0, 1, points.shape[1])
    points[ids] += shift[:, None] * (1 - t[None, :, None]) ** 3.3
    hosts[ids], bary[ids] = hit[valid][near], weights[valid][near]
    return len(ids)


def fill_profile_locks(points, labels, mesh, cameras, traces, rng):
    """Bind a photographed interior nape layer to existing follicles behind each ear."""
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial import cKDTree

    roots = points[:, 0].copy()
    u = np.linspace(0, 1, points.shape[1])
    report = {}
    for view, paths in traces.items():
        cam = cameras[view]
        P = np.array(cam["projection"])
        inv = np.linalg.pinv(P[:, :3])
        axis = unit(np.asarray(cam["toward_camera"]))
        xy = project(cam, roots)
        near_side = roots @ axis > np.quantile(roots @ axis, 0.50)
        used = np.zeros(len(points), bool)
        _, depth = mesh.raster(cam, (0, 0, *cam["size"]))
        for index, observed in enumerate(paths):
            path = np.asarray(observed["profile_px"], dtype=float)
            back_marks = np.asarray(observed["back_x_px"], dtype=float)
            back = cameras["back"]
            available = np.flatnonzero(near_side & ~used)
            tree = cKDTree(xy[available])
            _, nearest = tree.query(path[0], k=min(720, len(available)))
            group = rng.choice(
                available[nearest], min(260, len(nearest)), replace=False
            )
            used[group] = True
            arclength = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
            rail = PchipInterpolator(arclength / arclength[-1], path)
            stop = rng.uniform(0.82, 1, len(group))
            s = u[None, :] * stop[:, None]
            base = rail(s)
            # Family members share a rail, with fine staggered tips and shallow lateral arcs.
            across = rng.uniform(-15, 15, len(group))
            base[:, :, 0] += across[:, None] * (1 - 0.88 * s)
            sign = (-1) ** index
            base[:, :, 0] += sign * 8 * np.sin(np.pi * s) ** 2
            base[:, :, 1] -= 16 * s**6 + 14 * fade((s - 0.64) / 0.36)
            # Do not expose the entire interior layer beyond the exterior J tips.
            base += (xy[group] - base[:, 0])[:, None] * (1 - u[None, :, None]) ** 2.4
            plane = (base - P[:, 3]) @ inv.T
            x, y = (
                base.round()
                .astype(int)
                .clip(0, np.array(cam["size"]) - 1)
                .transpose(2, 0, 1)
            )
            skin_depth = depth[y, x]
            back_x = project(back, roots[group])[:, 0]
            # Three independent measurements define each station: both profile pixels
            # and the back-view horizontal position, including the hooked return.
            back_targets = np.column_stack(
                [back_x, np.broadcast_to(back_marks, (len(group), 3))]
            )
            nodes = np.array([0, 0.53, 0.85, 1.0])
            # Assign a centreline to each small tuft; taper its remaining width into the hook.
            offsets = rng.choice(np.linspace(-13, 13, 5), len(group))
            back_targets[:, 1:] += offsets[:, None] * [1, 0.63, 0.25]
            back_targets[:, -1] += rng.normal(0, 1.4, len(group))
            pchip = PchipInterpolator(nodes, back_targets.T, axis=0)
            stations = np.linspace(0, 1, 101)
            dense = pchip(stations).T
            dest_x = np.array(
                [
                    np.interp(span, stations, trace)
                    for span, trace in zip(s, dense, strict=True)
                ]
            )
            back_row = np.array(back["projection"])[0, :3]
            denominator = back_row @ axis
            if abs(denominator) < 0.4 * back["pixel_scale_per_m"]:
                raise ValueError(
                    "Back and profile cameras do not constrain independent rays"
                )
            along = (
                plane @ axis + (dest_x - project(back, plane)[:, :, 0]) / denominator
            )
            along = np.where(
                np.isfinite(skin_depth), np.maximum(along, skin_depth + 0.0012), along
            )
            along = gaussian_filter1d(along, 0.55, axis=1, mode="nearest")
            line = plane + (along - plane @ axis)[:, :, None] * axis
            line += (roots[group] - line[:, 0])[:, None] * (1 - u[None, :, None]) ** 3
            points[group] = line
            labels[group] = np.bincount(labels[group]).argmax()
        report[view] = int(used.sum())
    return report


def style_guides(guides, fringe_count, cam, ear):
    """Redirect the medial-most long temple fall over the upper helix."""
    if not fringe_count:
        raise ValueError("The photograph has no traced temple locks")
    group = guides[-fringe_count:]
    i = np.argmin(project(cam, group[:, -1])[:, 0])
    q = group[i]
    ear_top = ear[ear[:, 2].argmax()]
    end = ear_top + [-0.006, -0.003, 0.009]
    s = np.linspace(0, 1, len(q))
    j = len(q) // 3
    u = np.clip((s - s[j]) / (1 - s[j]), 0, 1)[:, None]
    base = q[j].copy()
    first = base + (q[j] - q[j - 1]) * 4
    last = end + [0.030, -0.006, 0.014]
    path = (
        (1 - u) ** 3 * base
        + 3 * (1 - u) ** 2 * u * first
        + 3 * (1 - u) * u**2 * last
        + u**3 * end
    )
    q[j:] = path[j:]
    # Smooth the direction frame before ribbon extrusion in the right mid-crown.
    # A binormal flip near a short or radial segment otherwise folds every sub-ribbon.
    return len(guides) - fringe_count + i


def fair_crown(guides, cam, box):
    """Remove lateral backtracking from descending crests inside a photographed profile region."""
    matrix = np.asarray(cam["projection"])[:, :3]
    inverse = np.linalg.pinv(matrix)
    toward = np.asarray(cam["toward_camera"])
    fixed = []
    for i, path in enumerate(guides):
        xy = project(cam, path)
        x, y = xy.T
        low, high = np.array(box).reshape(2, 2)
        in_box = np.all((xy >= low) & (xy <= high), axis=1) & (path @ toward > 0.035)
        # Only the descending side of a crown crest is constrained. Its lift is preserved.
        in_box[: y.argmin() + 1] = False
        rows = np.flatnonzero(in_box)
        if len(rows) < 4:
            continue
        start, end = max(0, rows[0] - 1), min(len(path) - 1, rows[-1] + 2)
        section = xy[start : end + 1]
        chord = section[-1] - section[0]
        if chord[1] < 18:
            continue
        backtracking = np.abs(np.diff(section[:, 0])).sum() - abs(chord[0])
        if backtracking < 9:
            continue
        u = np.linspace(0, 1, len(section))[:, None]
        # Native depth remains intact. Match the end tangents without allowing a
        # handle to point backwards relative to the downstream photographic sweep.
        slopes = []
        for v in (
            xy[start] - xy[max(0, start - 2)],
            xy[min(end + 2, len(path) - 1)] - xy[end],
        ):
            alignment = np.dot(v, chord) / (
                np.linalg.norm(chord) * max(np.linalg.norm(v), 1e-8)
            )
            tangent = unit(v) * np.linalg.norm(chord) if alignment > 0.45 else chord
            slopes.append(np.sign(chord) * np.minimum(abs(tangent), 1.65 * abs(chord)))
        curve = (2 * u**3 - 3 * u**2 + 1) * section[0] + (u**3 - 2 * u**2 + u) * slopes[
            0
        ]
        curve += (-2 * u**3 + 3 * u**2) * section[-1] + (u**3 - u**2) * slopes[1]
        path[start : end + 1] += (curve - section) @ inverse.T
        fixed.append(i)
    return fixed


def ribbon_side(path, center):
    radial = unit(path - center)
    tangent = unit(
        np.gradient(gaussian_filter1d(path, 1.1, axis=1, mode="nearest"), axis=1)
    )
    side = unit(np.cross(radial, tangent))
    for j in range(1, side.shape[1]):
        opposed = np.sum(side[:, j] * side[:, j - 1], axis=1) < 0
        side[opposed, j] *= -1
    return unit(gaussian_filter1d(side, 1.15, axis=1, mode="nearest"))


def feather(mesh, line, h, b, faces, cam, mask, rng):
    polygon = mask.astype("u1")
    inside = cv2.distanceTransform((polygon > 0).astype("u1"), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((polygon == 0).astype("u1"), cv2.DIST_L2, 5)
    depth = inside - outside
    centers = faces.mean(1)
    xy = project(cam, centers).round().astype(int).clip(0, np.array(cam["size"]) - 1)
    d = depth[xy[:, 1], xy[:, 0]] / cam["pixel_scale_per_m"]
    frontal = (
        (centers[:, 0] > 0.02) & (abs(centers[:, 1]) < 0.075) & (centers[:, 2] > 0.15)
    )
    zone = np.flatnonzero(frontal & (d > -0.0045) & (d < 0.0045))
    if not len(zone):
        raise ValueError("Photo hairline misses the anterior scalp")
    n = len(line) // 6
    cross = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    weights = np.linalg.norm(cross[zone], axis=1) * np.exp(
        -0.5 * ((d[zone] - 0.0013) / 0.0022) ** 2
    )
    host = rng.choice(zone, n, p=weights / weights.sum())
    bc = rng.dirichlet([1, 1, 1], n)
    roots = np.einsum("ij,ijk->ik", bc, faces[host])
    norm = unit(cross[host])
    side = np.tanh((roots[:, 1] - 0.016) / 0.009)
    direction = np.column_stack((-np.full(n, 0.55), 0.48 * side, np.ones(n)))
    tangent = unit(direction - (direction * norm).sum(1)[:, None] * norm)
    across = unit(np.cross(norm, tangent))
    u = np.linspace(0, 1, line.shape[1])[None, :, None]
    length = rng.uniform(0.007, 0.021, (n, 1, 1))
    arc = (
        u * tangent[:, None]
        + 0.43 * u * u * side[:, None, None] * across[:, None]
        + (0.11 * u + 0.16 * np.sin(np.pi * u)) * norm[:, None]
    )
    rows = rng.choice(len(line), n, replace=False)
    line[rows] = roots[:, None] + length * arc
    h[rows], b[rows] = host, bc
    return rows
