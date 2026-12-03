"""Trim bound artist follicles from multi-view photographic brush observations."""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial import cKDTree

from ..hair_author.projection import Mesh, project
from ..strand_binding import Surface, frame
from ..trials import fingerprint
from .adapt_fit import ramp, streams


def brush_field(nodes, side):
    """Evaluate a feathered stroke with a photographed centre and half-width at each station."""
    nodes = np.asarray(nodes, float)
    distance = np.r_[
        0, np.cumsum(np.linalg.norm(np.diff(nodes[:, :2], axis=0), axis=1))
    ]
    if len(nodes) < 2 or np.any(np.diff(distance) <= 0) or np.min(nodes[:, 2]) <= 0:
        raise ValueError("Invalid photographic stroke")
    samples = PchipInterpolator(distance, nodes)(
        np.linspace(0, distance[-1], int(distance[-1] * 2) + 2)
    )
    lo = np.maximum(0, np.floor((samples[:, :2] - 1.3 * samples[:, 2:]).min(0))).astype(
        int
    )
    hi = np.minimum(
        side, np.ceil((samples[:, :2] + 1.3 * samples[:, 2:]).max(0)) + 1
    ).astype(int)
    field = np.zeros((side, side), "f4")
    if (hi <= lo).any():
        return field
    y, x = np.mgrid[lo[1] : hi[1], lo[0] : hi[0]]
    dist, ix = cKDTree(samples[:, :2]).query(
        np.c_[x.ravel(), y.ravel()], k=min(9, len(samples))
    )
    normalized = (dist / samples[ix, 2]).min(axis=1)
    field[lo[1] : hi[1], lo[0] : hi[0]] = ramp((1.22 - normalized) / 0.75).reshape(
        x.shape
    )
    return field


def photo_fields(cfg, traces, view, output):
    source = Path(cfg["face"]) / "sheet-inspection" / (view + ".png")
    with Image.open(source) as im:
        photo = np.asarray(im.convert("RGB"), dtype="f4")
    side = cfg["sensor_px"]
    if photo.shape[:2] != (side, side):
        raise ValueError(f"Unexpected native photo dimensions for {view}")
    y = photo @ np.array([0.2126, 0.7152, 0.0722], dtype="f4")
    relative = gaussian_filter(np.maximum(0, maximum_filter(y, size=5) - y), 1.6)
    support = 0.81 + 0.19 * np.clip(relative / 23, 0, 1)
    result = {}
    traces_by_kind = {}
    for label, nodes in traces[view].items():
        zone = cfg.get("zone_aliases", {}).get(label, label)
        prob, limit = cfg["trim"][zone]
        brush = brush_field(nodes, side)
        coverage = brush * prob * support
        values = result.setdefault(zone, np.zeros((side, side, 2), "f4"))
        take = coverage > values[:, :, 0]
        values[:, :, 0][take] = coverage[take]
        values[:, :, 1][take] = limit * (0.46 + 0.54 * brush[take])
        traces_by_kind[zone] = np.maximum(traces_by_kind.get(zone, 0), brush)
    photo_overlay = photo.copy()
    footprint = np.max([a[:, :, 0] for a in result.values()], axis=0)
    alpha = (0.28 * footprint)[:, :, None]
    overlay = photo_overlay * (1 - alpha) + np.array([0, 200, 136]) * alpha
    Image.fromarray(overlay.astype("u1")).save(output / (view + "-photo-trace.png"))
    np.savez_compressed(output / (view + "-zones.npz"), **traces_by_kind)
    return result


def sample(image, xy):
    return map_coordinates(image, xy.T[::-1], order=1, mode="nearest", prefilter=False)


def donor_xy(model_xy, registration, field):
    """The recorded skin-to-skin fit samples the plate. It never changes the render camera."""
    scale = registration["uniform_scale"]
    offset = np.asarray(registration["translation_xy"])
    # Input model pixels use the aligned 640px camera. Return native sheet coordinates.
    mapped = np.column_stack([sample(field[:, :, k], model_xy) for k in range(2)])
    return (mapped - offset) / scale


def blend_roots(feet, normals, zone_weights, observations, soft_exclusions=None):
    votes = np.zeros(len(feet))
    quantity = np.zeros(len(feet))
    length = np.zeros(len(feet))
    for cam, reg, mapping, depth, fields in observations:
        xy = project(cam, feet)
        side = depth.shape[0]
        px = np.rint(xy).astype(int).clip(0, side - 1)
        axis = np.asarray(cam["toward_camera"])
        # At a silhouette subpixel, the nearest framebuffer pixel can be background.
        z = depth[px[:, 1], px[:, 0]]
        facing = np.clip(normals @ axis, 0, 1)
        visible = ((z - feet @ axis) < 0.0035) & ((xy >= 0) & (xy < side)).all(axis=1)
        w = facing**2 * visible
        photo = donor_xy(xy, reg, mapping)
        direct = (xy - reg["translation_xy"]) / reg["uniform_scale"]
        weight, limit = np.zeros(len(feet)), np.zeros(len(feet))
        for zone, multiplier in zone_weights.items():
            pigment, extent = fields[zone].transpose(2, 0, 1)
            strength = sample(pigment, photo)
            length_mm = sample(extent, photo)
            if zone == "side":
                # The upper sideburn is partly hidden by the scalp in the photograph.
                # Accommodate up to half the measured ear-to-ear registration residual.
                mid = (photo + direct) * 0.5
                alternate = 0.88 * sample(pigment, mid)
                use = alternate > strength
                strength[use] = alternate[use]
                length_mm[use] = sample(extent, mid[use])
            strength *= multiplier
            take = strength > weight
            weight[take], limit[take] = strength[take], length_mm[take]
        for zone, amount in (soft_exclusions or {}).items():
            weight *= 1 - amount * sample(fields[zone][:, :, 0], photo)
        votes += w
        quantity += w * weight
        length += w * weight * limit
    cap = length / np.maximum(quantity, 1e-9)
    keep = quantity / np.maximum(votes, 1e-9)
    # Under the chin, extend only an adjacent measured edge across a short arc of skin.
    reliable = votes > 0.16
    marginal = votes < 0.16
    if reliable.any() and marginal.any():
        good = np.flatnonzero(reliable)
        dist, idx = cKDTree(feet[good]).query(feet[marginal], k=min(5, len(good)))
        dist = dist.reshape(marginal.sum(), -1)
        idx = idx.reshape(marginal.sum(), -1)
        w = np.exp(-((dist / 0.004) ** 2))
        summed = np.maximum(w.sum(1), 1e-8)
        fade = np.exp(-((dist[:, 0] / 0.006) ** 2))
        blend = ramp((0.16 - votes[marginal]) / 0.16)
        keep[marginal] = (1 - blend) * keep[marginal] + blend * fade * (
            w * keep[good[idx]]
        ).sum(1) / summed
        cap[marginal] = (1 - blend) * cap[marginal] + blend * (w * cap[good[idx]]).sum(
            1
        ) / summed
    return np.clip(keep, 0, 1), cap


def cut_strands(counts, xyz, radii, arc, selected, limits):
    """Cut the existing shaft in arc length, interpolate its tip and taper the cut ends."""
    starts = np.cumsum(counts, dtype="i8") - counts
    parts, widths = [], []
    for index in selected:
        i, n = starts[index], counts[index]
        path = xyz[i : i + n]
        original = np.maximum(radii[i : i + n], 0) * 0.01
        a = arc[i : i + n]
        limit = min(a[-1], limits[index] * 0.001)
        if limit <= 0 or len(path) < 2:
            raise ValueError("Selected an empty native fibre")
        if limit < a[-1] - 1e-8:
            j = np.searchsorted(a, limit, side="left").clip(1, n - 1)
            t = (limit - a[j - 1]) / max(1e-12, a[j] - a[j - 1])
            p = np.concatenate((path[:j], (path[j - 1] * (1 - t) + path[j] * t)[None]))
            rr = np.r_[original[:j], 0.0]
            rr[:-1] *= 1 - ramp((a[:j] / limit - 0.7) / 0.3)
        else:
            p, rr = path, original
        parts.append(p)
        widths.append(rr)
    if not parts:
        raise ValueError("Photographic trim retained no eligible native strands")
    return (
        np.array([len(p) for p in parts], "i4"),
        np.concatenate(parts).astype("f4"),
        np.concatenate(widths).astype("f4"),
    )


def brow_trim(points, camera, contour, settings):
    p = project(camera, points)
    upper = project(camera, contour)
    outer = upper[-1, 0]
    span = upper[0, 0] - outer
    if abs(span) < 1:
        raise ValueError("Too little lateral span in the selected brow camera")
    order = np.argsort(upper[:, 0])
    y = np.interp(p[:, :, 0], upper[order, 0], upper[order, 1])
    fraction = (p[:, :, 0] - outer) / span
    tail = (fraction >= -0.08) & (fraction <= settings["outer_fraction"])
    root_outside = tail[:, 0] & (p[:, 0, 1] < y[:, 0] - settings["root_margin_px"])
    stray_tip = (tail & (p[:, :, 1] < y - settings["tip_margin_px"])).any(1)
    return ~(root_outside | stray_tip)


def vermilion_roots(roots, camera, outer, inner):
    """Identify roots inside the closed upper vermilion. Shaft tips are never tested."""
    xy = project(camera, roots)
    top, seal = project(camera, outer), project(camera, inner)
    top, seal = top[np.argsort(top[:, 0])], seal[np.argsort(seal[:, 0])]
    y0 = np.interp(xy[:, 0], top[:, 0], top[:, 1])
    y1 = np.interp(xy[:, 0], seal[:, 0], seal[:, 1])
    return (
        (xy[:, 0] > top[0, 0])
        & (xy[:, 0] < top[-1, 0])
        & (xy[:, 1] >= y0)
        & (xy[:, 1] <= y1)
    )


def fit(config):
    cfg_path = Path(config)
    root = cfg_path.parent
    cfg = json.loads(cfg_path.read_text(encoding="utf8"))
    floor, face, refs = map(Path, (cfg["floor"], cfg["face"], cfg["reference"]))
    matched = json.loads((refs / "epipolar-audit.json").read_text())
    face_record = json.loads((face / "case.json").read_text())
    if (
        fingerprint(floor / "veteran_head.dna") != face_record["dna_sha256"]
        or matched["source_sha256"] != cfg["references_sha256"]
    ):
        raise ValueError("The locked head or photographed roll changed")
    cams = json.loads((face / "studio-cameras.json").read_text())
    dst = root / "trim"
    dst.mkdir(exist_ok=True)
    traces = json.loads((root / "photographic-traces.json").read_text())
    with (
        np.load(floor / "poses/neutral.npz") as pose,
        np.load(floor / "pose-topology.npz") as topology,
    ):
        head, tri = pose["head"], topology["head"]
    surface = Surface(head, tri)
    mesh = Mesh(head, tri)
    observations = []
    for v in cfg["views"]:
        cam = cams[v]
        w, h = cam["size"]
        _, depth = mesh.raster(cam, (0, 0, w, h))
        with np.load(face / "fields" / (v + ".npz")) as field:
            mapping = field["correspondence"]
        obs = photo_fields(cfg, traces, v, dst)
        observations.append((cam, matched["views"][v], mapping, depth, obs))
    stats = {}
    previous = []
    for source, zone_weights in cfg["source_zones"].items():
        base = root / "native" / cfg["families"][source] / source
        files = sorted(base.glob("*_strands.bin"))
        if len(files) != 1:
            raise ValueError(f"Expected one native strand group for {source}")
        with np.load(cfg["mount"]) as mount:
            counts, starts, points, arc, _, radii = streams(files[0], mount)
        roots = points[starts]
        ids, feet, bar = surface.nearest(roots)
        basis = frame(head[tri[ids]])
        keep, limit = blend_roots(
            feet,
            basis[:, 2],
            zone_weights,
            observations,
            cfg.get("soft_exclusions", {}).get(source),
        )
        detail = cfg.get("rim_support", {}).get(source)
        forbidden = np.zeros(len(keep), bool)
        if detail:
            # A photographic registration offset at the lip must not shave a line
            # through the native moustache. Restore only its own rim-adjacent roots.
            with np.load(floor / "scan-landmarks.npz") as marks:
                lines = [marks[key] for key in detail["curves"]]
                outer, inner = [
                    np.concatenate([marks[key] for key in detail[part]])
                    for part in ("outer", "inner")
                ]
            edges = np.concatenate(
                [
                    np.concatenate([np.linspace(a, b, 12) for a, b in pairwise(line)])
                    for line in lines
                ]
            )
            near = cKDTree(edges).query(feet)[0] * 1000
            band = ramp(1 - near / detail["falloff_mm"])
            keep = np.maximum(keep, detail["minimum_keep"] * band)
            limit = np.maximum(
                limit,
                detail["length_fraction"] * arc[starts + counts - 1] * 1000 * band,
            )
            forbidden = vermilion_roots(roots, cams["front"], outer, inner)
            keep[forbidden] = 0
        if previous:
            # Do not stack multiple native wardrobe follicles at the exact same root.
            clearance = cKDTree(np.concatenate(previous)).query(roots)[0]
            keep *= ramp(clearance / 0.00012)
        rng = np.random.default_rng(1783)
        select = np.flatnonzero((rng.random(len(counts)) < keep) & (limit > 0.3))
        previous.append(roots[select])
        limits = limit * (0.80 + 0.40 * rng.random(len(counts)))
        n, p, rad = cut_strands(counts, points, radii, arc, select, limits)
        local = np.einsum("nij,nj->ni", basis[select], roots[select] - feet[select])
        np.savez_compressed(
            dst / (source + ".npz"),
            counts=n,
            xyz=p,
            radius=rad,
            source_id=select,
            host=ids[select],
            barycentric=bar[select],
            root_frame_offset=local,
            native_sha256=fingerprint(files[0]),
        )
        new_roots = p[np.cumsum(n, dtype="i8") - n]
        if not np.array_equal(new_roots, roots[select]):
            raise ValueError("Trimming moved authored roots")
        stats[source] = {
            "native": len(counts),
            "retained": len(select),
            "native_file": files[0].name,
            "max_root_shift_mm": 0.0,
            "median_selected_limit_mm": float(np.median(limits[select])),
            "native_roots_on_vermilion": int(forbidden.sum()),
            "retained_roots_on_vermilion": int(forbidden[select].sum()),
        }
    with (
        np.load(face / "facial-hair/attachment.npz") as old,
        np.load(floor / "scan-landmarks.npz") as marks,
    ):
        setup = cfg["brow"]
        points = old["Brows"]
        keep = brow_trim(
            points, cams["front"], marks["crv_brow_upper_" + setup["side"]], setup
        )
        np.savez_compressed(
            dst / "brows.npz",
            xyz=points[keep],
            radius=old["Brows_radius"][keep],
            host=old["Brows_host"][keep],
            bind=old["Brows_bind"][keep],
            source_id=np.flatnonzero(keep),
        )
        stats["Brows"] = {
            "native": len(keep),
            "retained": int(keep.sum()),
            "removed": int((~keep).sum()),
        }
    (dst / "trim.json").write_text(json.dumps(stats, indent=2))
    return stats
