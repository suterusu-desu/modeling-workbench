"""Partition registered source triangles into measured macro locks and trace loose photo wisps."""

import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ..strand_binding import Surface, rooted
from ..strand_clearance import Probe, adjust, check
from .edits import atomic
from .geometry import fit_views, digest
from .lock_graph import border_alignment, surface_graph, watershed
from .lock_profiles import (
    face_partition,
    measure_proximal_envelopes,
    measured_lock,
    upstream_tree,
)


def read_fields(folder):
    cameras = json.loads((folder / "cameras.json").read_text(encoding="utf8"))
    fields = []
    for view in fit_views(folder):
        file = folder / "refs" / view
        theta = np.load(str(file) + "_orientation.npy")
        confidence = np.load(str(file) + "_confidence.npy")
        mask = np.asarray(Image.open(str(file) + "_mask.png").convert("L")) > 127
        if theta.shape != mask.shape or confidence.shape != mask.shape:
            raise ValueError(
                f"{view} orientation, confidence and mask dimensions disagree"
            )
        valid = np.isfinite(theta) & np.isfinite(confidence)
        fields.append(
            (
                cameras[view],
                np.nan_to_num(theta),
                np.where(valid, confidence, 0).clip(0, 1),
                mask,
            )
        )
    return fields


def measure_candidate(vertices, tri, mesh, fields, count, scalp, method):
    nodes = watershed(
        mesh, fields, count, method != "topology", trace=method == "streamlines"
    )
    labels = face_partition(mesh, vertices, tri, nodes)
    scalar = mesh.distance[mesh.vertex_nodes]
    parent = upstream_tree(mesh)
    floor = np.quantile(mesh.points[:, 2], 0.55)
    scalp_route = upstream_tree(mesh, np.flatnonzero(mesh.points[:, 2] >= floor))
    tree = cKDTree(mesh.points)
    order = np.argsort(labels, kind="stable")
    splits = np.split(order, np.cumsum(np.bincount(labels))[:-1])
    observable = mesh.measure_vertices[tri].all(1)
    locks = []
    for i, ids in enumerate(splits):
        observed = ids[observable[ids]]
        lock = measured_lock(
            i,
            vertices,
            tri[observed],
            scalar,
            mesh,
            parent,
            tree,
            scalp,
            scalp_route,
            floor,
        )
        lock["face_count"] = len(ids)
        lock["exterior_measurement_faces"] = len(observed)
        locks.append(lock)
    # Underfill is the portion most strongly owned by concealed original faces;
    # the designation follows the actual volume, independent of its global shape.
    ratios = [
        1 - lock["exterior_measurement_faces"] / lock["face_count"] for lock in locks
    ]
    cutoff = max(0.35, float(np.quantile(ratios, 0.70)))
    for lock, buried in zip(locks, ratios):
        if lock["role"] == "main" and buried >= cutoff:
            lock["role"] = "underfill"
    angles = []
    for cam, theta, conf, mask in fields:
        m = np.asarray(cam["projection"])
        view = np.asarray(cam["toward_camera"])
        for lock in locks:
            pts = np.asarray(lock["points_m"])
            xy = pts @ m[:, :3].T + m[:, 3]
            d = np.diff(xy, axis=0)
            col, row = np.rint((xy[1:] + xy[:-1]) / 2).astype(int).T
            h, w = mask.shape
            ci, ri = col.clip(0, w - 1), row.clip(0, h - 1)
            okay = (ci == col) & (ri == row) & mask[ri, ci] & (conf[ri, ci] > 0.20)
            okay &= ((pts[:-1] - mesh.origin) @ view > 0) & (
                np.linalg.norm(d, axis=1) > 1
            )
            diff = np.abs(np.cos(np.arctan2(d[:, 1], d[:, 0]) - theta[ri, ci]))
            angles.extend(np.rad2deg(np.arccos(np.clip(diff[okay], 0, 1))))
    widths = [np.median(x["width_mm"]) for x in locks]
    lengths = [
        1000 * np.linalg.norm(np.diff(x["points_m"], axis=0), axis=1).sum()
        for x in locks
    ]
    border, count = border_alignment(mesh, fields, nodes)
    metrics = {
        "median_visible_boundary_error_deg": border,
        "supported_boundary_samples": count,
        "median_visible_orientation_error_deg": float(np.median(angles))
        if angles
        else None,
        "supported_orientation_samples": len(angles),
        "count": len(locks),
        "median_width_mm": float(np.median(widths)),
        "median_arc_length_mm": float(np.median(lengths)),
        "min_face_count": min(x["face_count"] for x in locks),
        "zero_unassigned_faces": bool(np.all(labels >= 0)),
    }
    return locks, labels, metrics


def qualify_wires(locks, scalp, exterior=None):
    """Seat wires outside the native triangles before their proximal arc is edit-locked."""
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    points = np.asarray([l["points_m"] for l in locks])
    host = np.asarray([l["_HOST"] for l in locks])
    original = points.copy()
    # Signed distances detect segments already living inside, which an entry-only ray misses.
    v, t = scalp.vertices, scalp.faces
    for _ in range(5):
        feet_ids, feet, _ = scalp.nearest(points[:, 1:].reshape(-1, 3))
        normal = scalp.normals[feet_ids]
        signed = np.sum((points[:, 1:].reshape(-1, 3) - feet) * normal, axis=1)
        if exterior is not None:
            signed = exterior(
                points[:, 1:], signed.reshape(points.shape[0], -1)
            ).ravel()
        hit = signed < 0.00035
        if not hit.any():
            break
        correction = np.maximum(0, 0.00060 - signed)[:, None] * normal
        points[:, 1:] += correction.reshape(points[:, 1:].shape)
    r = np.full(points.shape[:2], 0.00002)
    for i in range(8):
        bad, stats = check(probe, points, r, host, v, t)
        if not bad.any():
            break
        if i < 7:
            points = adjust(probe, points, r, host, v, t, bad, 0.00016 * (1.6**i))
    bind = np.asarray([l["_BIND"] for l in locks])
    for l, p in zip(locks, points):
        l["points_m"] = p.tolist()
    ids, feet, _ = scalp.nearest(points[:, 1:].reshape(-1, 3))
    signed = np.sum((points[:, 1:].reshape(-1, 3) - feet) * scalp.normals[ids], axis=1)
    if exterior is not None:
        signed = exterior(points[:, 1:], signed.reshape(points.shape[0], -1)).ravel()
    stats["interior_stations"] = int(np.count_nonzero(signed < -0.00005))
    if stats["affected_strands"] or stats["interior_stations"]:
        raise ValueError(f"Wire clearance failed before root protection: {stats}")
    shift = np.linalg.norm(points - original, axis=2).max(axis=1) * 1000
    return {
        **stats,
        "root_max_error_mm": float(
            np.linalg.norm(rooted(v, t, host, bind) - points[:, 0], axis=1).max() * 1000
        ),
        "clearance_adjustment_p95_mm": float(np.quantile(shift, 0.95)),
        "clearance_adjustment_max_mm": float(shift.max()),
    }


def comparison_image(folder, geometry, options, fields):
    from PIL import ImageDraw

    from ..skin_transfer import EmbreeScene, TriangleMesh, cast

    v, t = geometry["hair_xyz"], geometry["hair_tri"]
    scene = EmbreeScene()
    handle = TriangleMesh(
        scene, np.ascontiguousarray(v, "f4"), np.ascontiguousarray(t, "i4")
    )
    body = EmbreeScene()
    head_mesh = TriangleMesh(
        body,
        np.ascontiguousarray(geometry["xyz"], "f4"),
        np.ascontiguousarray(geometry["triangles"], "i4"),
    )
    page = Image.new("RGB", (3 * 420, len(options) * 440), (20, 23, 28))
    draw = ImageDraw.Draw(page)
    for column, (index, view) in enumerate(((0, "face"), (1, "left"), (3, "back"))):
        cam = fields[index][0]
        m = np.asarray(cam["projection"])
        toward = np.asarray(cam["toward_camera"])
        uv = v @ m[:, :3].T + m[:, 3]
        low, high = np.quantile(uv, [0.001, 0.999], axis=0)
        scale = np.max(high - low) * 1.08 / 420
        yy, xx = np.mgrid[:420, :420]
        pixels = (
            np.column_stack((xx.ravel() - 210, yy.ravel() - 210)) * scale
            + (low + high) * 0.5
        )
        origin = (pixels - m[:, 3]) @ np.linalg.pinv(m[:, :3]).T + toward * (
            np.max(v @ toward) + 0.2
        )
        direction = np.broadcast_to(-toward, origin.shape)
        ids, _, d = cast(scene, origin, direction)
        head, _, head_depth = cast(body, origin, direction)
        valid = (ids >= 0) & ((head < 0) | (d < head_depth))

        for row, (name, (locks, labels, _)) in enumerate(options.items()):
            colors = np.uint8(np.array([l["rgba"][:3] for l in locks]) * 255)
            rgb = np.full((len(ids), 3), 28, np.uint8)
            rgb[head >= 0] = [86, 84, 82]
            rgb[valid] = colors[labels[ids[valid]]]
            page.paste(
                Image.fromarray(rgb.reshape(420, 420, 3)), (420 * column, 440 * row)
            )
            draw.text(
                (420 * column + 8, 440 * row + 424), f"{name} / {view}", fill="white"
            )
    page.save(folder / "decomposition-options.png")
    del handle, head_mesh


def decompose(folder):
    folder = Path(folder)
    fields = read_fields(folder)
    case = json.loads((folder / "case.json").read_text(encoding="utf8"))
    count = case.get("macro_lock_count", 64)
    if type(count) is not int or not 40 <= count <= 120:
        raise ValueError("macro_lock_count must be an integer from 40 through 120")
    ridge = np.asarray(
        json.loads((folder / "parting.json").read_text(encoding="utf8"))["points_m"]
    )
    with np.load(folder / "geometry.npz") as geometry:
        v, t, head, headtri = (
            geometry[k] for k in ("hair_xyz", "hair_tri", "xyz", "triangles")
        )
        scalp = Surface(head, headtri)
        mesh = surface_graph(v, t, ridge, scalp=scalp)
        options = {
            k: measure_candidate(v, t, mesh, fields, count, scalp, k)
            for k in ("topology", "guided", "streamlines")
        }
        comparison_image(folder, geometry, options, fields)
        # Both parts of the decomposition must follow the observed locks. Score
        # the centerlines and the actual mesh boundaries separately: long scalp
        # continuations happen to face down even if a partition cuts across a wave.
        for _, _, metrics in options.values():
            observed = [
                metrics[key]
                for key in (
                    "median_visible_boundary_error_deg",
                    "median_visible_orientation_error_deg",
                )
                if metrics[key] is not None
            ]
            metrics["mean_boundary_and_wire_error_deg"] = (
                float(np.mean(observed)) if observed else None
            )
        if not any(
            x[2]["mean_boundary_and_wire_error_deg"] is not None
            for x in options.values()
        ):
            raise ValueError(
                "Registered authoring views have no visible orientation support"
            )
        chosen = min(
            options,
            key=lambda name: (
                options[name][2]["mean_boundary_and_wire_error_deg"]
                if options[name][2]["mean_boundary_and_wire_error_deg"] is not None
                else float("inf")
            ),
        )
        locks, labels, _ = options[chosen]
        measure_proximal_envelopes(locks, labels, v, t, mesh)
        from .wisps import trace_wisps

        wisps = trace_wisps(folder, geometry, fields, locks)[: 120 - count]
        locks = locks + wisps
        result = {
            "locks": locks,
            "face_labels": "face-labels.npy",
            "root_anchor_mm": 40.0,
            "profile_frame": {
                "origin_m": mesh.origin.tolist(),
                "lateral": "unit(cross(tangent, point-origin))",
                "depth": "cross(tangent,lateral)",
                "twist": "major axis from lateral toward depth; radians",
            },
            "decomposition": {
                "selected": chosen,
                "inputs": {
                    "geometry_sha256": digest(folder / "geometry.npz"),
                    "parting_sha256": digest(folder / "parting.json"),
                    "training_views": list(fit_views(folder)),
                    "fields_sha256": {
                        view: {
                            kind: digest(folder / "refs" / (view + "_" + kind + ext))
                            for kind, ext in (
                                ("mask", ".png"),
                                ("orientation", ".npy"),
                                ("confidence", ".npy"),
                            )
                        }
                        for view in fit_views(folder)
                    },
                    "camera_sha256": hashlib.sha256(
                        json.dumps(
                            {
                                view: field[0]
                                for view, field in zip(fit_views(folder), fields)
                            },
                            sort_keys=True,
                        ).encode()
                    ).hexdigest(),
                    "references_sha256": {
                        view: digest(case["references"][view])
                        for view in fit_views(folder)
                    },
                },
                "input_face_count": len(t),
                "metric_nodes": len(mesh.points),
                "section_measurement_faces": sum(
                    lock.get("exterior_measurement_faces", 0) for lock in locks
                ),
                "ownership": "Original face order; below-skin, hidden and cut-cap triangles inherit their nearest exterior watershed by native mesh-edge distance",
                "proximal_profiles": "Direct section of nearest visible patch where a proximal branch passes beneath another lock. section_patch identifies the measured overlying owner; the buried branch width itself is unobservable",
                "voxel_size_mm": mesh.cell * 1000,
                "disconnected_island_bridges": mesh.bridges,
                "options": {k: x[2] for k, x in options.items()},
                "hero_wisps": len(wisps),
            },
        }
        if case.get("scan_carve"):
            # Preserve the measured source before collision repair. This is a
            # reproducible input to guide fitting, never a qualified manifest.
            raw = folder / "measured-guides.json"
            atomic(raw, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
            np.save(folder / "measured-labels.npy", labels)
            from .scan_guides import finish

            finish(folder)
            return json.loads((folder / "locks.json").read_text())
        result["wire_clearance"] = qualify_wires(locks, scalp)
    payload = io.BytesIO()
    np.save(payload, labels, allow_pickle=False)
    atomic(folder / "face-labels.npy", payload.getvalue())
    atomic(
        folder / "locks.json",
        (json.dumps(result, indent=2, allow_nan=False) + "\n").encode(),
    )
    return result
