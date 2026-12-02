"""Measure artist-picked lock corridors on native triangles; retain every measured cut."""

from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from ..strand_binding import unit
from ..strand_lss import json_file
from .heat import field
from .registration import case, read, surfaces
from .surface import project


def path_samples(points, n):
    p = np.asarray(points, float)
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1.0e-9]]
    if len(p) < 2:
        raise ValueError("A lock trace needs two distinct positions")
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return PchipInterpolator(s / s[-1], p)(np.linspace(0, 1, n))


def fill(points, hit):
    if hit.sum() < 2:
        raise ValueError("A lock corridor needs two native clay hits")
    x = np.arange(len(hit))
    return np.stack([np.interp(x, x[hit], p[hit]) for p in points.T], axis=1)


def normal_cuts(
    clay, head, cam, trace, *, photographic_tip=False, seated_hairline=False
):
    host, _, hits = clay.image_points(cam, trace)
    scalp, _, skin = head.image_points(cam, trace)
    axis = np.array(cam["toward_camera"])
    ok = (host >= 0) & ((scalp < 0) | (((hits - skin) @ axis) > 0))
    proximal = ok[: max(3, round(len(ok) * 0.38))]
    supported_tip = photographic_tip and proximal.mean() >= 0.80 and ok.mean() >= 0.5
    # A photographed part can emerge on exposed LOD0 and cross a gap between
    # clay ridges. Both the body and distal lobe must have observed support.
    seated = (
        seated_hairline
        and scalp[0] >= 0
        and ok.mean() >= 0.50
        and ok[len(ok) // 4 : len(ok) // 2].mean() >= 0.80
        and ok[-9:].sum() >= 3
    )
    if ok.mean() < 0.65 and not (supported_tip or seated):
        raise ValueError(
            "The lock trace mostly sees the far side of the clay through the head"
        )
    fill_depth = np.interp(np.arange(len(ok)), np.flatnonzero(ok), hits[ok] @ axis)
    m = np.asarray(cam["projection"])
    plane = (trace - m[:, 3]) @ np.linalg.pinv(m[:, :3]).T
    hits = plane + (fill_depth - plane @ axis)[:, None] * axis
    centers = gaussian_filter1d(
        median_filter(hits, size=(5, 1)), 1.5, axis=0, mode="nearest"
    )
    tangent = unit(np.gradient(centers, axis=0))
    normal = clay.normal[host].copy()
    normal[np.sum(normal * axis, axis=1) < 0] *= -1
    normal = unit(gaussian_filter1d(fill(normal, ok), 3, axis=0, mode="nearest"))
    wide = unit(np.cross(normal, tangent))
    up = unit(np.cross(tangent, wide))
    offsets = np.linspace(-0.009, 0.009, 55)
    plane = centers[:, None] + offsets[None, :, None] * wide[:, None]
    dirs = np.broadcast_to(-up[:, None], plane.shape)
    fid, _, contact = clay.query(plane + 0.011 * up[:, None], dirs.reshape(-1, 3))
    fid = fid.reshape(plane.shape[:2])
    contact = contact.reshape(plane.shape)
    depth = np.sum((contact - plane) * up[:, None], axis=2)
    cut_norm = clay.normal[fid]
    aligned = np.where(
        (cut_norm * up[:, None]).sum(2, keepdims=True) < 0, -cut_norm, cut_norm
    )
    slope = np.sum(aligned * wide[:, None], axis=2)
    widths = []
    heights = []
    mid = []
    valid = []
    crest_id = []
    bounds = []
    curv = []
    for i in range(len(trace)):
        good = (fid[i] >= 0) & (abs(depth[i]) < 0.009)
        x = np.arange(len(offsets))
        if not ok[i] or good.sum() < 5:
            widths.append(np.nan)
            heights.append(np.nan)
            mid.append(0.0)
            valid.append(False)
            crest_id.append(-1)
            bounds.append((-1, -1))
            curv.append(0.0)
            continue
        z = gaussian_filter1d(np.interp(x, x[good], depth[i, good]), 1.5)
        k = gaussian_filter1d(np.interp(x, x[good], slope[i, good]), 2, order=1) / (
            offsets[1] - offsets[0]
        )
        peaks = find_peaks(z, prominence=0.00007)[0]
        candidates = peaks[(abs(offsets[peaks]) < 0.0045) & good[peaks]]
        center = (
            int(candidates[np.argmin(abs(offsets[candidates]))])
            if len(candidates)
            else int(x[good][np.argmin(abs(offsets[good]))])
        )
        valleys = find_peaks(-z, prominence=0.00006)[0]
        left = valleys[(valleys < center - 1) & good[valleys]]
        right = valleys[(valleys > center + 1) & good[valleys]]
        l = left[-1] if len(left) else max(x[good][0], center - 12)
        h = right[0] if len(right) else min(x[good][-1], center + 12)
        measured = len(candidates) > 0 and len(left) > 0 and len(right) > 0
        valid.append(bool(measured))
        mid.append(offsets[center])
        widths.append(np.clip((offsets[h] - offsets[l]) * 0.5, 0.0007, 0.0065))
        heights.append(
            np.clip((z[center] - 0.5 * (z[l] + z[h])) * 0.5, 0.00015, 0.0018)
        )
        crest_id.append(fid[i, center])
        bounds.append((fid[i, l], fid[i, h]))
        curv.append(k[center])
    widths = np.asarray(widths)
    heights = np.asarray(heights)
    if not np.isfinite(widths).any():
        raise ValueError("No measurable native sections")
    for values in (widths, heights):
        finite = np.isfinite(values)
        values[:] = gaussian_filter1d(
            np.interp(np.arange(len(values)), np.flatnonzero(finite), values[finite]), 2
        )
    centers += gaussian_filter1d(mid, 2)[:, None] * wide
    return dict(
        c=centers,
        e1=wide,
        e2=up,
        a=widths,
        b=heights,
        observed=valid,
        crest=crest_id,
        valley=bounds,
        curvature=curv,
        visible_clay=ok,
    )


def measure(root):
    root = Path(root)
    cfg = case(root)
    cams = read(cfg["camera_file"])
    head, clay, _ = surfaces(root)
    a = cfg["patches"]["A"]
    cam = cams[a["view"]]
    line = path_samples(a["hairline"], 241)
    host, _, positions = head.image_points(cam, line)
    if np.any(host < 0):
        raise ValueError("Photo hairline misses the locked LOD0")
    seeds = np.unique(head.tri[host])
    dist, _ = field(head.xyz, head.tri, seeds)
    # Within triangles cut by the constraint, retain actual sub-triangle
    # source locations instead of turning the entire seed strip into zeros.
    nearest, idx = cKDTree(positions).query(head.xyz)
    vxy = project(cam, head.xyz)
    boundary = np.interp(vxy[:, 0], line[:, 0], line[:, 1])
    dist += nearest[seeds].mean()
    dist[seeds] = nearest[seeds]
    dist *= np.where(vxy[:, 1] <= boundary, 1, -1)
    b = cfg["patches"]["B"]
    bcam = cams[b["view"]]
    top = np.array([path[0] for path in b["paths"][: b.get("secondary_from")]])
    top = top[np.argsort(top[:, 0])]
    bh, _, _ = head.image_points(bcam, path_samples(top, 100))
    bd, bflow = field(head.xyz, head.tri, np.unique(head.tri[bh[bh >= 0]]))
    np.savez(
        root / "intrinsic.npz",
        hairline_m=dist,
        hairline_points=positions,
        rear_m=bd,
        rear_flow=bflow,
        tri=head.tri,
    )
    data = {}
    report = {}
    for patch, spec in cfg["patches"].items():
        for i, path in enumerate(spec["paths"]):
            key = patch + str(i)
            secondary = i >= spec.get("secondary_from", len(spec["paths"]))
            cuts = normal_cuts(
                clay,
                head,
                cams[spec["view"]],
                path_samples(path, 49),
                photographic_tip=secondary,
                seated_hairline="hairline" in spec,
            )
            data.update({key + "_" + k: np.asarray(v) for k, v in cuts.items()})
            report[key] = {
                "trace_native_px": path,
                "bracketed_native_stations": int(np.sum(cuts["observed"])),
                "stations": len(cuts["a"]),
                "visible_clay_stations": int(np.sum(cuts["visible_clay"])),
                "photographic_tip": secondary,
                "a_mm_median": float(np.median(cuts["a"]) * 1000),
                "b_mm_median": float(np.median(cuts["b"]) * 1000),
            }
    np.savez(root / "native-sections.npz", **data)
    json_file(root / "section-audit.json", report)
