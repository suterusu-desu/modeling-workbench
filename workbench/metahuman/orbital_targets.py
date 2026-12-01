"""Measure native lid clearance and prepare a pre-rig UE Character fit target."""

import json
from pathlib import Path

import numpy as np


def prepare(root, destination, cap_mm=1.5):
    import bpy
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    from ..blender import load_asset
    from ..face_fit import points
    from .calibration import NativePerformer
    from .scan_clearance import socket_chart

    root, destination = Path(root), Path(destination)
    destination.mkdir(exist_ok=True)
    cfg = json.loads((root / "pass.json").read_text())
    rig = NativePerformer(cfg["bindings"], root / "veteran_head.dna", root)
    eyes = ("eyeLeft", "eyeRight")
    head = rig.rest["head"]
    tri = rig.tri["head"]
    exterior = np.ones(len(tri), bool)
    for eye in eyes:
        _, v, ids, _ = socket_chart(rig.parts["head"], head, rig.rest[eye])
        exterior &= ~np.all(np.isin(tri, v[ids]), axis=1)
    triangles = {}
    for eye in eyes:
        near = np.linalg.norm(head[tri].mean(1) - rig.rest[eye].mean(0), axis=1) < 0.035
        triangles[eye] = tri[near & exterior].tolist()

    def radial(skin, globe):
        center = (globe.min(0) + globe.max(0)) / 2
        r = skin - center
        length = np.linalg.norm(r, axis=1)
        radius = np.linalg.norm(globe - center, axis=1).max()
        mix = np.clip((2.2 * radius - length) / (0.95 * radius), 0, 1)
        return (
            r
            / np.sqrt(length[:, None] ** 2 + (radius * 0.15) ** 2)
            * ((3 - 2 * mix) * mix**2)[:, None]
        )

    # Read-only collision sensitivity across the sweep. UE will do the actual fit.
    poses = []
    for weight in (0, 1, 0.5, 0.25, 0.75, *np.arange(0.05, 1, 0.10)):
        g, _, _ = rig.evaluate(
            {f"CTRL_expressions.eyeBlink{s}": weight for s in "LR"}, {}
        )
        poses.append((g, {eye: radial(g["head"], g[eye]) for eye in eyes}))
    steps = np.r_[np.arange(0, cap_mm, 0.25), cap_mm]
    trials = sorted(
        ((t, p) for t in steps for p in steps),
        key=lambda pair: (max(pair), sum(pair), pair[0]),
    )
    for tissue, posterior in trials:
        passed = True
        for g, axes in poses:
            for eye in eyes:
                # Registered space uses positive X forward.
                globe = g[eye] - [posterior * 0.001, 0, 0]
                skin = g["head"] + tissue * 0.001 * axes[eye]
                region = BVHTree.FromPolygons(
                    skin.tolist(), triangles[eye], all_triangles=True
                )
                other = BVHTree.FromPolygons(
                    globe.tolist(), rig.tri[eye].tolist(), all_triangles=True
                )
                if region.overlap(other):
                    passed = False
                    break
            if not passed:
                break
        if passed:
            break
    else:
        raise ValueError(
            "No pre-rig orbital target cleared the measured pose samples within the displacement cap"
        )

    # Recover actual pre-rig FBX positions in DNA topology order. Rig vertices
    # are correspondence keys only. Refuse a different FBX or fused globe.
    preview = json.loads((root / "reopen-ue.json").read_text())["preview"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    load_asset(Path(preview))
    (obj,) = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    xyz = points(obj)
    fit = {}
    correspondence = {}
    for role in ("head", *eyes):
        slots = [
            i
            for i, s in enumerate(obj.material_slots)
            if ("GrayTexture_Head" if role == "head" else "GrayTexture_Eyes") in s.name
        ]
        indices = sorted(
            {
                i
                for f in obj.data.polygons
                if f.material_index in slots
                for i in f.vertices
            }
        )
        tree = KDTree(len(indices))
        for i in indices:
            tree.insert(xyz[i], i)
        tree.balance()
        probe = rig.parts[role].rest[:, [0, 2, 1]] * [0.01, -0.01, 0.01]
        hits = [tree.find(p) for p in probe]
        correspondence[role] = float(1000 * max(h[2] for h in hits))
        if correspondence[role] > 0.10:
            raise ValueError(
                f"Pre-rig {role} correspondence differs by {correspondence[role]:.3f} mm"
            )
        ue = xyz[[h[1] for h in hits]] * [100, -100, 100]
        shift = (
            sum(radial(head, rig.rest[e]) for e in eyes) * tissue * 0.001
            if role == "head"
            else np.broadcast_to([-posterior * 0.001, 0, 0], (len(ue), 3))
        )
        ue += (shift @ np.linalg.inv(rig.basis))[:, [0, 2, 1]]
        fit[role] = ue.tolist()
    (destination / "orbital-fit.json").write_text(
        json.dumps(fit, separators=(",", ":"))
    )
    report = dict(
        tissue_mm=float(tissue),
        posterior_mm=float(posterior),
        cap_mm=cap_mm,
        pre_rig_fbx=preview,
        registration_max_mm=correspondence,
        pose_samples=len(poses),
    )
    (destination / "orbital-fit-audit.json").write_text(json.dumps(report, indent=2))
    return report


def readback(root, destination):
    """Compare freshly reopened FBX geometry to the requested pre-rig target."""
    import bpy
    from mathutils.kdtree import KDTree
    from ..blender import load_asset
    from ..face_fit import points

    root, destination = Path(root), Path(destination)
    requested = json.loads((destination / "orbital-fit.json").read_text())
    meshes = {}
    for label, folder in (("before", root), ("after", destination)):
        asset = json.loads((folder / "reopen-ue.json").read_text())["preview"]
        bpy.ops.wm.read_factory_settings(use_empty=True)
        load_asset(Path(asset))
        (obj,) = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        xyz = points(obj) * [100, -100, 100]
        meshes[label] = {}
        for role in requested:
            tag = "GrayTexture_Head" if role == "head" else "GrayTexture_Eyes"
            slots = [i for i, s in enumerate(obj.material_slots) if tag in s.name]
            ids = {
                i
                for f in obj.data.polygons
                if f.material_index in slots
                for i in f.vertices
            }
            q = xyz[sorted(ids)]
            if role.startswith("eye"):
                q = q[q[:, 0] > 0] if role == "eyeLeft" else q[q[:, 0] < 0]
            meshes[label][role] = q
    audit = {}
    for role, vertices in requested.items():
        desired = np.asarray(vertices)

        def distances(coordinates):
            tree = KDTree(len(coordinates))
            for i, v in enumerate(coordinates):
                tree.insert(v, i)
            tree.balance()
            return np.array([10 * tree.find(p)[2] for p in desired])

        before, after = [distances(meshes[k][role]) for k in ("before", "after")]
        prior, later = [meshes[k][role] for k in ("before", "after")]
        delta = 10 * ((later.min(0) + later.max(0)) - (prior.min(0) + prior.max(0))) / 2
        moved = before > 0.4
        audit[role] = dict(
            target_p95_error_mm=float(np.percentile(after, 95)),
            moved_target_before_mm=float(np.median(before[moved])),
            moved_target_after_mm=float(np.median(after[moved])),
            bounds_center_translation_mm=delta.tolist(),
        )
    (destination / "reopened-fit-audit.json").write_text(json.dumps(audit, indent=2))
    return audit
