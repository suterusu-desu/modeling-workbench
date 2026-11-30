"""Measure continuous contour branches where one macro lock spans multiple detached tips."""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..strand_binding import Surface, unit
from .edits import arc, protected_count
from .envelopes import directions, loft
from .geometry import fit_views
from .lock_graph import adjacency
from .projection import Mesh, crop_box


def sections(triangles, p, tangent, lateral, depth, tolerance):
    """Cut original triangles by a transverse plane and find physically connected contours."""
    d = (triangles - p) @ tangent
    hits = (d.min(1) < 0) & (d.max(1) > 0)
    if not hits.any():
        return []
    d = d[hits]
    shape = triangles[hits]
    end = []
    for first, last in ((0, 1), (1, 2), (2, 0)):
        i, j = d[:, first], d[:, last]
        cross = (i < 0) != (j < 0)
        ratio = np.divide(-i, j - i, out=np.zeros_like(i), where=(i != j))
        point = shape[:, first] + ratio[:, None] * (shape[:, last] - shape[:, first])
        end.append(np.where(cross[:, None], point, np.nan))
    end = np.stack(end, axis=1)
    pairs = end[np.isfinite(end).all(2)].reshape(-1, 2, 3)
    # Native triangle adjacency supplies true contour edges, even when pixels
    # in a meshed strand rasterize as disconnected at profile scale.
    coordinates, indices = np.unique(
        np.round(pairs.reshape(-1, 3), 6), axis=0, return_inverse=True
    )
    edges = indices.reshape(-1, 2)
    neighbors = cKDTree(coordinates).query_pairs(tolerance, output_type="ndarray")
    if len(neighbors):
        edges = np.vstack((edges, neighbors))
    n, lab = connected_components(
        adjacency(edges[:, 0], edges[:, 1], np.ones(len(edges)), len(coordinates))
    )
    groups = []
    for i in range(n):
        pts = coordinates[lab == i]
        if len(pts) < 3:
            continue
        xy = np.column_stack(((pts - p) @ lateral, (pts - p) @ depth))
        _, axes = np.linalg.eigh(np.cov(xy.T))
        q = np.quantile(xy @ axes, [0.015, 0.985], axis=0)
        size = q[1] - q[0]
        mid = axes @ q.mean(0)
        center = p + mid[0] * lateral + mid[1] * depth
        groups.append(
            (
                center,
                np.maximum(size[::-1], tolerance * 0.18) * 1000,
                np.arctan2(axes[1, 1], axes[0, 1]),
                len(pts),
            )
        )
    return groups


def branches(lock, vertices, faces, origin):
    """Associate actual, separated level-set contours across consecutive stations."""
    p = np.asarray(lock["points_m"])
    tangent = unit(np.gradient(p, axis=0))
    lateral, depth = directions(p, origin)
    tri = vertices[faces]
    step = np.median(np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1))
    width = np.asarray(lock["width_mm"]) * 0.001
    first = protected_count(p)
    active = []
    tracks = []
    for k in range(first, len(p)):
        contours = sections(
            tri, p[k], tangent[k], lateral[k], depth[k], max(0.00015, step * 0.42)
        )
        contours = [
            c
            for c in contours
            if np.linalg.norm(c[0] - p[k]) < max(0.012, width[k] * 0.85)
        ]
        if not contours:
            active = []
            continue
        matched = set()
        next_active = []
        if active:
            old = np.array([t[-1][1][0] for t in active])
            aim = old + (p[k] - p[k - 1])
            new = np.array([c[0] for c in contours])
            dist = np.linalg.norm(aim[:, None] - new[None], axis=2)
            for i, j in zip(*linear_sum_assignment(dist)):
                if dist[i, j] < max(0.008, np.linalg.norm(p[k] - p[k - 1]) * 1.4):
                    active[i].append((k, contours[j]))
                    next_active.append(active[i])
                    matched.add(j)
        for j, c in enumerate(contours):
            if j not in matched:
                track = [(k, c)]
                tracks.append(track)
                next_active.append(track)
        active = next_active
    return sorted(tracks, key=lambda t: (len(t), sum(x[1][3] for x in t)), reverse=True)


def diagnostic(folder, lock_id):
    folder = Path(folder)
    d = json.loads((folder / "locks.json").read_text(encoding="utf8"))
    lock = next(l for l in d["locks"] if l["lock_id"] == lock_id)
    labels = np.load(folder / d["face_labels"])
    with np.load(folder / "geometry.npz") as g:
        tracks = branches(
            lock,
            g["hair_xyz"],
            g["hair_tri"][labels == lock_id],
            d["profile_frame"]["origin_m"],
        )
    return [
        {
            "stations": [e[0] for e in t],
            "diameter_mm": [np.round(e[1][1], 1).tolist() for e in t],
            "centers": [e[1][0].tolist() for e in t],
        }
        for t in tracks
        if len(t) >= 3
    ]


def choose_tracks(tracks, spine, cap):
    """Retain long branches only when their centers are resolvably distinct."""
    start = protected_count(spine)
    required = max(4, int((len(spine) - start) * 0.4))
    valid = [
        t
        for t in tracks
        if len(t) >= required and arc(np.asarray([s[1][0] for s in t]))[-1] >= 0.025
    ]
    if not valid:
        return []
    kept = [valid[0]]
    while len(kept) < cap:
        candidates = []
        for t in valid:
            if any(t is s for s in kept):
                continue
            points = {i: s[0] for i, s in t}
            separations = []
            for previous in kept:
                overlap = [
                    np.linalg.norm(p - points[i])
                    for i, (p, *_) in previous
                    if i in points
                ]
                if len(overlap) >= 3:
                    separations.append(np.median(overlap))
            separation = min(separations, default=0.0)
            if separation >= 0.003:
                candidates.append((separation * np.sqrt(len(t)), t))
        if not candidates:
            break
        kept.append(max(candidates, key=lambda x: x[0])[1])
    return kept


def branch_lock(parent, track, xyz, head_tri, new_id):
    from copy import deepcopy

    from .edits import bind_root, color

    p = np.asarray(parent["points_m"])
    at = np.array([a for a, s in track])
    centers = np.array([s[0] for a, s in track])
    sizes = np.array([s[1] for a, s in track])
    first = at[0]
    # Keep the buried proximal section. Once the scan physically forks each
    # representative terminates at its *own* last measurable section.
    delta = centers[0] - p[first]
    prefix = p[:first].copy()
    distance = arc(p)[:first]
    u = distance / max(arc(p)[first], 1e-8)
    root_offset = (
        delta * min(1, 0.005 / max(np.linalg.norm(delta), 1e-8))
        if new_id != parent["lock_id"]
        else np.zeros(3)
    )
    prefix += root_offset * (1 - u[:, None]) + delta * u[:, None] ** 2
    pts = np.vstack((prefix, centers))
    # Preserve the original parent's entire 40mm rooted arc and use a real
    # independent barycentric attachment for each branch leaving the same mass.
    if new_id == parent["lock_id"]:
        root_count = protected_count(p)
        pts[:root_count] = p[:root_count]
    else:
        root_count = 1
    wid = np.r_[np.full(first, sizes[0, 0]), sizes[:, 0]]
    thick = np.r_[np.full(first, sizes[0, 1]), sizes[:, 1]]
    phi = np.unwrap(2 * np.array([s[2] for a, s in track])) / 2
    angle = np.r_[np.full(first, phi[0]), phi]
    if new_id == parent["lock_id"]:
        wid[:root_count] = parent["width_mm"][:root_count]
        thick[:root_count] = parent["thickness_mm"][:root_count]
        angle[:root_count] = parent["twist_rad"][:root_count]
    d = arc(pts)
    tail = d[root_count - 1 :]
    tk = np.r_[
        d[: root_count - 1], np.linspace(tail[0], tail[-1], len(p) - root_count + 1)
    ]
    center = np.column_stack([np.interp(tk, d, col) for col in pts.T])
    lock = deepcopy(parent)
    for key in (
        "profile_clearance_scale",
        "exterior_measurement_faces",
        "section_patch",
        "edit_curve",
    ):
        lock.pop(key, None)
    lock.update(
        lock_id=new_id,
        points_m=center.tolist(),
        width_mm=np.interp(tk, d, wid).round(4).tolist(),
        thickness_mm=np.interp(tk, d, thick).round(4).tolist(),
        twist_rad=np.interp(tk, d, angle).round(6).tolist(),
        section_parent_id=parent["lock_id"],
        tracked_parent_stations=at.tolist(),
        profile_source="Physically connected original triangle-plane intersection contour, 1.5-98.5% widths and PCA twist",
    )
    if new_id != parent["lock_id"]:
        lock["rgba"] = color(new_id)
        bind_root(lock, center, {"xyz": xyz, "triangles": head_tri})
    return lock


def separate(doc, labels, mesh, op):
    from .decomposition import qualify_wires

    idx = int(op["lock_id"])
    parent = next((x for x in doc["locks"] if x["lock_id"] == idx), None)
    if parent is None or not np.any(labels == idx):
        raise ValueError("Choose a measured source mesh lock for contour separation")
    limit = op.get("max_branches", 4)
    if type(limit) is not int or not 1 <= limit <= 8:
        raise ValueError("max_branches must be 1-8")
    remaining = 120 - len(doc["locks"]) + 1
    if remaining < 1:
        raise ValueError("Macro-lock manifest is over the 120-guide limit")
    rows = np.flatnonzero(labels == idx)
    tr = mesh["hair_tri"][rows]
    v = mesh["hair_xyz"]
    tracks = choose_tracks(
        branches(parent, v, tr, doc["profile_frame"]["origin_m"]),
        np.asarray(parent["points_m"]),
        min(limit, remaining),
    )
    if not tracks:
        raise ValueError("No persistent measured transverse branch")
    keys = [idx] + list(
        range(doc["next_lock_id"], doc["next_lock_id"] + len(tracks) - 1)
    )
    out = [
        branch_lock(parent, t, mesh["xyz"], mesh["triangles"], i)
        for t, i in zip(tracks, keys)
    ]
    root_prefix = protected_count(np.asarray(parent["points_m"]))
    qualified = qualify_wires(out, Surface(mesh["xyz"], mesh["triangles"]))
    if not np.array_equal(
        np.array(out[0]["points_m"])[:root_prefix],
        np.array(parent["points_m"])[:root_prefix],
    ):
        raise ValueError("Separated branch would move its protected parent root arc")
    # Allocate the original faces by distance to measured branches in the scan,
    # never by screen coordinates. A shared or hidden base stays assigned too.
    cent = v[tr].mean(1)
    distances = []
    for lock in out:
        wire = np.array(lock["points_m"])
        interp = (
            wire[:-1, None]
            + np.diff(wire, axis=0)[:, None] * np.linspace(0, 1, 9)[None, :, None]
        )
        distances.append(cKDTree(interp.reshape(-1, 3)).query(cent)[0])
    owners = np.argmin(distances, axis=0)
    labels[rows] = np.asarray(keys)[owners]
    for k, lock in enumerate(out):
        lock["face_count"] = int(np.sum(owners == k))
        if not lock["face_count"]:
            raise ValueError("Measured branch has no source faces")
    doc["locks"] = [l if l["lock_id"] != idx else out[0] for l in doc["locks"]] + out[
        1:
    ]
    doc["next_lock_id"] = max(keys + [doc["next_lock_id"] - 1]) + 1
    return qualified


def silhouette_stats(predicted, ref, extra=0):
    return {
        "iou": float(
            np.count_nonzero(predicted & ref)
            / max(1, np.count_nonzero(predicted | ref) + extra)
        ),
        "extra_px": int(np.count_nonzero(predicted & ~ref)),
        "missing_px": int(np.count_nonzero(ref & ~predicted)) + extra,
    }


class TrainingOccupancy:
    """Compare visible macro envelopes against both native geometry and four authored photo masks."""

    def __init__(self, folder, mesh):
        from PIL import Image

        self.fields = {}
        self.exterior_photo = {}
        self.folder = Path(folder)
        cameras = json.loads((self.folder / "cameras.json").read_text(encoding="utf8"))
        source = Mesh(mesh["hair_xyz"], mesh["hair_tri"])
        head = Mesh(mesh["xyz"], mesh["triangles"])
        for name in fit_views(folder):
            cam = cameras[name]
            box = crop_box(cam, source.xyz, 0.16)
            x, y, X, Y = box
            _, hd = head.raster(cam, box)
            si, sd = source.raster(cam, box)
            hair = (si >= 0) & (sd > hd)
            full = (
                np.asarray(
                    Image.open(self.folder / "refs" / (name + "_mask.png")).convert("L")
                )
                > 127
            )
            reference = full[y:Y, x:X]
            self.exterior_photo[name] = int(full.sum() - reference.sum())
            self.fields[name] = cam, box, hd, hair, reference

    def measure(self, doc, save=False):
        from PIL import Image

        tube, label = loft(doc["locks"], doc["profile_frame"]["origin_m"])
        results = {}
        scores = {}
        for name, (camera, box, head, actual, photo) in self.fields.items():
            ids, d = tube.raster(camera, box)
            predicted = (ids >= 0) & (d > head)
            lid = np.where(predicted, label[ids], -1)
            # One native-pixel registration guard around both silhouettes.
            exterior = (
                predicted
                & ~ndimage.binary_dilation(actual)
                & ~ndimage.binary_dilation(photo)
            )
            labels, px = np.unique(lid[exterior], return_counts=True)
            for l, count in zip(labels, px):
                exposure = int(np.count_nonzero(lid == l))
                rows = scores.setdefault(int(l), {})
                rows[name] = {
                    "false_fill_px": int(count),
                    "visible_px": exposure,
                    "false_fraction": float(count / exposure),
                    "false_fill_mm2": float(
                        count / (camera["pixel_scale_per_m"] * 0.001) ** 2
                    ),
                }

            results[name] = {
                "photo": silhouette_stats(predicted, photo, self.exterior_photo[name]),
                "original_mesh": silhouette_stats(predicted, actual),
                "unsupported_px": int(exterior.sum()),
            }
            traces = [
                lock["trace"]["pixels"]
                for lock in doc["locks"]
                if lock.get("trace", {}).get("view") == name
            ]
            if traces:
                points = np.vstack(traces) - np.asarray(box[:2])
                margin = round(camera["pixel_scale_per_m"] * 0.011)
                xmin, ymin = np.maximum(0, np.floor(points.min(0) - margin).astype(int))
                xmax, ymax = np.minimum(
                    np.ceil(points.max(0) + margin).astype(int) + 1, photo.shape[::-1]
                )
                area = np.s_[ymin:ymax, xmin:xmax]
                a, b, c = predicted[area], actual[area], photo[area]
                results[name]["wisp_crop"] = {
                    "source_rect": [
                        int(xmin + box[0]),
                        int(ymin + box[1]),
                        int(xmax + box[0]),
                        int(ymax + box[1]),
                    ],
                    "unsupported_px": int(exterior[area].sum()),
                    "source_iou": float(np.sum(a & b) / max(1, np.sum(a | b))),
                    "photo_iou": float(np.sum(a & c) / max(1, np.sum(a | c))),
                    "source_extra_px": int(np.sum(a & ~b)),
                    "source_missing_px": int(np.sum(b & ~a)),
                }
            if save:
                # Native-pixel diagnostic: white is occupied by tube and original,
                # orange marks unsupported fill, blue is missing original hair.
                rgb = np.zeros((*photo.shape, 3), np.uint8)
                rgb[actual] = (44, 132, 204)
                rgb[predicted] = (178, 178, 178)
                rgb[exterior] = (253, 135, 31)
                Image.fromarray(rgb).save(
                    self.folder / f"section-occupancy-{save}-{name}.png"
                )
        return results, scores


def study(folder):
    """Rank all visible ground-truth violations, without loading validation photographs."""
    folder = Path(folder)
    doc = json.loads((folder / "locks.json").read_text(encoding="utf8"))
    with np.load(folder / "geometry.npz") as g:
        scene = TrainingOccupancy(folder, g)
        whole, per_lock = scene.measure(doc)
    return whole, sorted(
        per_lock.items(),
        key=lambda x: sum(w["false_fill_mm2"] for w in x[1].values()),
        reverse=True,
    )


def comparison(folder, control, candidate):
    """Write full native training-view panels and an unscaled photo-wisp crop before promotion."""
    from PIL import Image

    from .review import color, panel

    folder = Path(folder)
    with np.load(folder / "geometry.npz") as g:
        scene = TrainingOccupancy(folder, g)
    refs = json.loads((folder / "case.json").read_text(encoding="utf8"))["references"]
    before, _ = scene.measure(control, "before")
    after, _ = scene.measure(candidate, "after")
    tubes = [
        loft(doc["locks"], doc["profile_frame"]["origin_m"])
        for doc in (control, candidate)
    ]
    luts = []
    for doc in (control, candidate):
        colors = np.zeros((max(l["lock_id"] for l in doc["locks"]) + 1, 3), np.uint8)
        for l in doc["locks"]:
            colors[l["lock_id"]] = np.asarray(l["rgba"][:3]) * 255
        luts.append(colors)
    for n, (c, b, hd, actual, _) in scene.fields.items():
        photo = Image.open(refs[n]).convert("RGB").crop(tuple(b))
        plate = [photo, color(photo, actual, np.array([22, 179, 182]), 0.52)]
        for (tube, ids), lut in zip(tubes, luts):
            hit, d = tube.raster(c, b)
            visible = (hit >= 0) & (d > hd)
            plate.append(color(photo, visible, lut[ids[hit[visible]]], 0.55))
        labels = [
            "Original photo",
            "Untouched volume",
            "Before contour split",
            "After contour split",
        ]
        panel(folder / f"section-compare-{n}.png", plate, labels)
        if "wisp_crop" in before[n]:
            rect = np.asarray(before[n]["wisp_crop"]["source_rect"]) - np.tile(b[:2], 2)
            panel(
                folder / f"section-compare-{n}-crop.png",
                [im.crop(tuple(rect)) for im in plate],
                labels,
            )
    return before, after
