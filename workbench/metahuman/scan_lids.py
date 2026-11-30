"""Measure the live iris opening against the scan's ray-registered tracking curves."""

from pathlib import Path
import json
import numpy as np


def margins(head, tri, globe, globe_tri, upper, lower):
    from mathutils.bvhtree import BVHTree

    skin = BVHTree.FromPolygons(head.tolist(), tri.tolist(), all_triangles=True)
    eye = BVHTree.FromPolygons(globe.tolist(), globe_tri.tolist(), all_triangles=True)
    curves = [q[np.argsort(q[:, 1])] for q in (upper, lower)]
    c = globe.mean(0)
    r = np.ptp(globe[:, 1]) / 2
    ylo = max(curves[0][0, 1], curves[1][0, 1], c[1] - 0.75 * r)
    yhi = min(curves[0][-1, 1], curves[1][-1, 1], c[1] + 0.75 * r)
    rows = []
    for y in np.linspace(ylo, yhi, 27):
        visible = []
        for z in np.linspace(c[2] - 0.72 * r, c[2] + 0.76 * r, 170):
            origin = (0.6, y, z)
            a = skin.ray_cast(origin, (-1, 0, 0))[3]
            b = eye.ray_cast(origin, (-1, 0, 0))[3]
            if b is not None and (a is None or b < a):
                visible.append(z)
        if len(visible) < 3:
            continue
        rows.append(
            [
                y,
                max(visible),
                min(visible),
                *[np.interp(y, q[:, 1], q[:, 2]) for q in curves],
            ]
        )
    if len(rows) < 12:
        raise ValueError("Insufficient visible globe samples to measure the lid rims")
    return np.asarray(rows)


def inspect(root):
    from .calibration import NativePerformer
    from .scan_fit import scan_object
    from mathutils.bvhtree import BVHTree

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    p = NativePerformer(cfg["bindings"], root / "veteran_head.dna", root)
    g = p.evaluate({})[0]
    curves = np.load(root / "scan-landmarks.npz")
    scan = scan_object(root)
    head = BVHTree.FromPolygons(
        g["head"].tolist(), p.tri["head"].tolist(), all_triangles=True
    )
    out = {}
    for side, role in (("l", "eyeLeft"), ("r", "eyeRight")):
        v = margins(
            g["head"],
            p.tri["head"],
            g[role],
            p.tri[role],
            curves["crv_eyelid_upper_" + side],
            curves["crv_eyelid_lower_" + side],
        )
        samples = v[len(v) // 3 : 2 * len(v) // 3]
        out[role] = {
            "center_aperture_mm": float(
                np.median(samples[:, 1] - samples[:, 2]) * 1000
            ),
            "tracked_aperture_mm": float(
                np.median(samples[:, 3] - samples[:, 4]) * 1000
            ),
            "median_margin_error_mm": (
                1000 * np.median(v[:, 1:3] - v[:, 3:5], axis=0)
            ).tolist(),
            "samples_m": v.tolist(),
        }
        # Profile rays are independent of the native front aperture measurement.
        # Label scan hits inside the tracked 3D rims only when on the exposed front surface.
        globe = BVHTree.FromPolygons(
            g[role].tolist(), p.tri[role].tolist(), all_triangles=True
        )
        rims = [
            curves["crv_eyelid_" + name + "_" + side] for name in ("upper", "lower")
        ]
        upper, lower = [q[np.argsort(q[:, 1])] for q in rims]
        sign = np.sign(upper[:, 1].mean())
        direction = (0, -sign, 0)
        ring = curves["crv_iris_" + side].mean(0)
        openings = []
        for x in np.arange(ring[0] - 0.012, ring[0] + 0.005, 0.00015):
            heights = [[], []]
            for z in np.arange(
                lower[:, 2].min() - 0.001, upper[:, 2].max() + 0.001, 0.0001
            ):
                origin = (x, sign * 0.4, z)
                ok, hit, _, _ = scan.ray_cast(origin, direction)
                if (
                    ok
                    and lower[0, 1] <= hit.y <= lower[-1, 1]
                    and np.interp(hit.y, lower[:, 1], lower[:, 2])
                    < z
                    < np.interp(hit.y, upper[:, 1], upper[:, 2])
                ):
                    front, first, _, _ = scan.ray_cast((0.5, hit.y, z), (-1, 0, 0))
                    if front and abs(first.x - x) < 0.00012:
                        heights[0].append(z)
                b = globe.ray_cast(origin, direction)[3]
                if b is not None:
                    a = head.ray_cast(origin, direction)[3]
                    if a is None or b < a:
                        heights[1].append(z)
            openings.append([np.ptp(h) if len(h) > 1 else 0 for h in heights])
        out[role]["profile_peak_opening_mm"] = dict(
            zip(
                ("tracked_scan", "native_globe"),
                (1000 * np.max(openings, axis=0)).tolist(),
            )
        )
    (root / "lid-aperture.json").write_text(json.dumps(out, indent=2))
    # Compare the first visible surface in the actual portrait frame, including
    # globe hits at the opening and excluding the native mesh below the scan cut.
    from .scan_portraits import VIEWS, camera_frame

    center, width = camera_frame(root)
    optical = [
        BVHTree.FromPolygons(g[name].tolist(), p.tri[name].tolist(), all_triangles=True)
        for name in ("eyeLeft", "eyeRight")
    ]
    report = {}
    for name, angle in VIEWS.items():
        theta = np.radians(angle)
        ray = np.array([np.cos(theta), np.sin(theta), 0])
        lateral = np.array([-ray[1], ray[0], 0])
        dz, dy = np.mgrid[-0.5:0.5:160j, -0.5:0.5:160j] * width
        origins = center + 0.5 * ray + dy[:, :, None] * lateral
        origins[:, :, 2] += dz
        gaps = []
        for origin in origins.reshape(-1, 3):
            seen, hit, _, _ = scan.ray_cast(origin, -ray)
            if not seen:
                continue
            distances = [tree.ray_cast(origin, -ray)[3] for tree in [head, *optical]]
            valid = [d for d in distances if d is not None]
            if valid:
                gaps.append(
                    1000 * abs(np.linalg.norm(origin - np.asarray(hit)) - min(valid))
                )
        report[name] = dict(
            samples=len(gaps), p50_p95_mm=np.percentile(gaps, [50, 95]).tolist()
        )
    (root / "exterior-depth.json").write_text(json.dumps(report, indent=2))
