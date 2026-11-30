"""Bake an unlit scan and sample a reopened native performance at review poses."""

import json
from pathlib import Path

import numpy as np


def bake(root):
    import bpy

    from ..concept_lock import export_object
    from ..face_fit import points
    from ..strand_studio import local_cycles_device
    from .cage_project import bake_skin
    from .calibration import NativePerformer
    from .scan_fit import scan_object
    from .smoke import _mesh

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    p = NativePerformer(cfg["bindings"], root / "veteran_head.dna", root)
    scan = scan_object(root)
    target = _mesh(p.parts["head"], p.rt, root / "lookdev")
    head = p.rest["head"]
    target.data.vertices.foreach_set("co", head.astype("f4").ravel())
    target.data.update()
    bpy.context.view_layer.update()
    export_object(target, root / "lookdev/surface.npz")
    # Derive projection reach on exterior forward-facing vertices above the chin.
    eligible = (head[:, 0] > np.mean(p.rest["eyeLeft"][:, 0]) - 0.01) & (head[:, 2] > 0)
    sample = head[eligible][::4]
    gaps = np.array(
        [
            np.linalg.norm(np.asarray(scan.closest_point_on_mesh(v)[1]) - v)
            for v in sample
        ]
    )
    reach = max(0.0025, min(0.009, 1.3 * np.quantile(gaps, 0.95)))
    devices = local_cycles_device(bpy.context.scene)
    if devices == ["CPU"]:
        raise RuntimeError("OptiX unavailable")
    out = root / "lookdev"
    maps = bake_skin(scan, target, out, reach_m=reach, surface_maps=True, direct=True)
    xyz = points(scan)
    (out / "scan-pbr.json").write_text(
        json.dumps(
            dict(
                devices=devices,
                maps=maps,
                source_sha256=cfg["source_sha256"],
                reach_m=reach,
                neck_z_m=float(np.quantile(xyz[:, 2], 0.002)),
                fit_p50_p95_mm=np.percentile(gaps * 1000, [50, 95]).tolist(),
            ),
            indent=2,
        )
    )


def poses(root, *, verify=False, report_dir=None, blink_samples=None):
    from mathutils import Quaternion
    from mathutils.bvhtree import BVHTree
    from .calibration import NativePerformer
    from .performance import performance, FPS

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    speech = json.loads((Path(cfg["floor"]) / "speech.json").read_text())
    p = NativePerformer(cfg["bindings"], root / "veteran_head.dna", root)
    names = [
        p.rt.reader.getAnimatedMapName(i)
        for i in range(p.rt.reader.getAnimatedMapCount())
    ]
    if len(names) != 82 or str(p.rt.version) != "13.5.2":
        raise ValueError(
            f"Unexpected native version or wrinkle layout {p.rt.version} / {len(names)}"
        )
    out = root / "poses"
    out.mkdir(exist_ok=True)
    groups = {
        "neutral": ({}, {}),
        "blink": (
            {"CTRL_expressions.eyeBlinkL": 1, "CTRL_expressions.eyeBlinkR": 1},
            {},
        ),
        "jaw-open": ({"CTRL_expressions.jawOpen": 0.45}, {}),
        "speech": performance(277 / FPS, FPS, speech),
    }
    # Derive the joint-local yaw axis from its neutral parent frame and the metric registration.
    bind = p.rt.global_joints(p.rt.evaluate({})[0])
    axis = np.linalg.solve(
        bind[p.rt.parents[p.neck["head"]], :3, :3],
        np.array([0, 0, 1]) @ np.linalg.inv(p.basis),
    )
    groups["head-turn-35"] = (
        {},
        {"head": Quaternion(axis / np.linalg.norm(axis), np.deg2rad(35))},
    )
    results = {}
    if verify:
        if blink_samples is not None and blink_samples < 3:
            raise ValueError("A blink sweep requires at least three samples")
        fractions = (np.linspace(0, 1, blink_samples)[1:-1] if blink_samples is not None
                     else np.arange(5, 100, 5) / 100)
        for fraction in fractions:
            groups[f"blink-{fraction * 100:.8g}"] = (
                {f"CTRL_expressions.eyeBlink{side}": float(fraction) for side in "LR"},
                {},
            )
    for label, (raw, quats) in groups.items():
        geo, values, _ = p.evaluate(raw, quats)
        file = out / (label + ".npz")
        arrays = dict(geo, weights=values[3])
        if verify and not label.startswith("blink-"):
            with np.load(file) as previous:
                if set(previous.files) != set(arrays) or any(
                    not np.array_equal(previous[key], value)
                    for key, value in arrays.items()
                ):
                    raise ValueError(f"Standalone DNA replay differs at {label}")
        elif not verify:
            np.savez(file, **arrays)
        tree = BVHTree.FromPolygons(
            geo["head"].tolist(), p.tri["head"].tolist(), all_triangles=True
        )
        contacts = {}
        for role in ("eyeLeft", "eyeRight"):
            pts, tri = geo[role], p.tri[role]
            other = BVHTree.FromPolygons(pts.tolist(), tri.tolist(), all_triangles=True)
            pairs = np.asarray(tree.overlap(other), dtype=int).reshape(-1, 2)
            normal = (pts.max(0) + pts.min(0)) / 2
            if label == "head-turn-35":
                from .scan_calibration import iris_ring

                direction = iris_ring(pts, p.parts[role]).mean(0) - normal
                direction /= np.linalg.norm(direction)
            else:
                direction = np.array([1.0, 0, 0])
            d = (pts - normal) @ direction
            anterior = d[tri].mean(1) > d.min() + 2 * np.ptp(d) / 3
            contacts[role] = dict(
                total=len(pairs), anterior=int(anterior[pairs[:, 1]].sum())
            )
        results[label] = dict(
            active_wrinkle_outputs=int(np.count_nonzero(values[3])), eyes=contacts,
            eye_blink_lr=[float(raw.get("CTRL_expressions.eyeBlink"+side,0)) for side in "LR"]
        )
    receipt = "replay.json" if verify else "native.json"
    destination = Path(report_dir) if report_dir is not None else out
    destination.mkdir(parents=True, exist_ok=True)
    (destination / receipt).write_text(
        json.dumps(
            dict(
                version=p.rt.version,
                raw_controls=len(p.rt.names),
                joints=p.rt.reader.getJointCount(),
                psds=p.rt.reader.getPSDCount(),
                blendshapes=p.rt.reader.getBlendShapeChannelCount(),
                maps=names,
                poses=results,
            ),
            indent=2,
        )
    )
