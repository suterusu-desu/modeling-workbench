"""Independent final-geometry checks in the locked rest frame and photograph cameras."""

from pathlib import Path
import tempfile
import numpy as np
import warp as wp
from ..strand_binding import unit
from ..strand_clearance import Probe
from ..strand_lss import json_file
from .registration import case, read, surfaces
from .surface import project
from .collision import hero_contacts, interlayer_contacts
from .fibres import LAYERS


@wp.kernel
def _segments(
    mesh: wp.uint64, p: wp.array(dtype=wp.vec3), k: int, out: wp.array(dtype=int)
):
    s = wp.tid()
    base = (s // (k - 1)) * k + s % (k - 1)
    d = p[base + 1] - p[base]
    length = wp.length(d)
    ray = wp.normalize(d)
    # Remove numerical coincidence with the attachment face at the origin.
    if length > 0.000002:
        hit = wp.mesh_query_ray(mesh, p[base] + ray * 0.000001, ray, length - 0.000002)
        if hit.result:
            out[s] = 1


def crossings(head, p):
    n, k = p.shape[:2]
    hits = wp.zeros(n * (k - 1), int, device="cpu")
    v = wp.array(np.ascontiguousarray(p).reshape(-1, 3), dtype=wp.vec3, device="cpu")
    wp.launch(_segments, len(hits), [head.warp.id, v, k, hits], device="cpu")
    return hits.numpy().reshape(n, k - 1).astype(bool)


def crossing_depth(cam, p, rad, families, cfg):
    """Minimum and frontmost fibre depth on shared subpixel rays through the crossing."""
    xy = np.array(cfg["photo_xy"])
    offsets = np.arange(-2.0, 2.01, 0.25)
    uv = xy + np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    axis = np.array(cam["toward_camera"])
    samples = []
    for lock in (cfg["over"], cfg["under"]):
        chosen = families // 10 == 100 + int(lock[1:])
        pos = p[chosen]
        radius = rad[chosen]
        pp = project(cam, pos)
        a = pp[:, :-1].reshape(-1, 2)
        d = np.diff(pp, axis=1).reshape(-1, 2)
        near = (np.minimum(a, a + d) < (xy + 7)).all(1) & (
            np.maximum(a, a + d) > (xy - 7)
        ).all(1)
        a, d = a[near], d[near]
        dz = np.diff(pos @ axis, axis=1).ravel()[near]
        z = (pos[:, :-1] @ axis).ravel()[near]
        r = radius[:, :-1].ravel()[near]
        dr = np.diff(radius, axis=1).ravel()[near]
        depths = []
        for v in uv:
            t = np.clip(
                np.sum((v - a) * d, axis=1) / np.maximum((d * d).sum(1), 1e-14), 0, 1
            )
            off2 = (
                np.sum((v - a - t[:, None] * d) ** 2, axis=1)
                / cam["pixel_scale_per_m"] ** 2
            )
            rr = (r + t * dr) ** 2
            hit = off2 <= rr
            if hit.any():
                delta = np.sqrt(rr[hit] - off2[hit])
                zv = (z + t * dz)[hit]
                depths.append((min(zv - delta), max(zv + delta)))
            else:
                depths.append((np.nan, np.nan))
        samples.append(np.array(depths))
    ok = np.isfinite(samples[0][:, 0] + samples[1][:, 0])
    if not ok.any():
        raise ValueError("No shared physical rays through the declared crossing")
    sep = (samples[0][ok, 0] - samples[1][ok, 1]) * 1000
    return dict(
        common_subpixel_rays=int(ok.sum()),
        reversed_or_touching=int((sep <= 0).sum()),
        minimum_clearance_mm=float(sep.min()),
        median_clearance_mm=float(np.median(sep)),
    )


def geometry(root):
    root = Path(root)
    cfg = case(root)
    cams = read(cfg["camera_file"])
    head, clay, _ = surfaces(root)
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    receipt = {}
    cross = read(root / "expansion.json")["crossing"]
    with np.load(root / "bound.npz") as file:
        for group in LAYERS:
            p = file[group]
            r = file[group + "_radius"]
            h = file[group + "_host"]
            tang = unit(np.diff(p, axis=1))
            normal = head.normal[h]
            ang = np.rad2deg(np.arcsin(np.clip((tang[:, 0] * normal).sum(1), -1, 1)))
            turn = np.rad2deg(
                np.arccos(np.clip((tang[:, :-1] * tang[:, 1:]).sum(2), -1, 1))
            )
            hit = crossings(head, p)
            sweep = probe.query(head.xyz, head.tri, p, r)
            receipt[group] = dict(
                centerline_segments_crossing=int(hit.sum()),
                swept_radius_contacts_after_root_seat=int(sweep.sum()),
                inward_emergences=int((ang < -0.05).sum()),
                emergence_min_median_max_deg=np.percentile(ang, [0, 50, 100]).tolist(),
                max_joint_turn_deg=float(turn.max()),
                p99_joint_turn_deg=float(np.percentile(turn, 99)),
            )
            if group == "Heroes":
                receipt[group]["self_or_pair_intersections"] = len(hero_contacts(p, r))
        receipt["Heroes"]["interlayer_intersections"] = {
            k: len(
                interlayer_contacts(
                    file["Heroes"], file["Heroes_radius"], file[k], file[k + "_radius"]
                )
            )
            for k in LAYERS[:2]
        }
        p = file["DampRibbons"]
        r = file["DampRibbons_radius"]
        receipt["rear_crossing"] = crossing_depth(
            cams["back"], p, r, file["DampRibbons_lock"], cross
        )
        rear = file["DampRibbons_patch"] == 1
        bridge = p[rear, :9]
        ch, _, skin = head.query(bridge[:, -1])
        sep = np.linalg.norm(bridge[:, -1] - skin, axis=1)
        cam = cams["back"]
        cf, _, shell = clay.image_points(cam, project(cam, bridge[:, 1:8]))
        diff = (shell - bridge[:, 1:8].reshape(-1, 3)) @ cam["toward_camera"]
        receipt["underpass"] = dict(
            median_native_scalp_to_surface_mm=float(np.median(sep) * 1000),
            median_continuous_root_to_crest_arc_mm=float(
                np.median(np.linalg.norm(np.diff(bridge, axis=1), axis=2).sum(1)) * 1000
            ),
            percent_hidden_behind_observed_shell=float(
                100 * (diff[cf >= 0] > 0).mean()
            ),
            unmeasured_bridge_samples=int((cf < 0).sum()),
        )
        rows = {}
        for pop, name in enumerate(("baby", "transition", "terminal")):
            observed = []
            dist = []
            for group in LAYERS:
                keep = (file[group + "_patch"] == 0) & (file[group + "_pop"] == pop)
                observed.extend(file[group + "_radius"][keep, 0] * 1.0e6)
                dist.extend(file[group + "_distance"][keep] * 1000)
            rows[name] = dict(
                count=len(dist),
                root_radius_um=np.percentile(observed, [0, 100]).tolist(),
                signed_root_mm=np.percentile(dist, [0, 50, 100]).tolist(),
            )
        receipt["front_populations"] = rows
    json_file(root / "geometry-checks.json", receipt)
    return receipt
