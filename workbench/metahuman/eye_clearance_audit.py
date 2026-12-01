"""Distinguish exterior lid contacts from internal pocket contacts on the native rig."""

import json
from pathlib import Path

import numpy as np

from ..strand_binding import triangle_feet


def closest_radius(xyz, tri, center):
    surface = xyz[tri]
    point, _ = triangle_feet(np.broadcast_to(center, (len(tri), 3)), surface)
    return np.linalg.norm(point - center, axis=1)


def visible_lining(center, radius, head_tree, globe_tree, pocket):
    result = {}
    offsets = np.linspace(-1.35 * radius, 1.35 * radius, 113)
    for angle in (-90, -35, 0, 35, 90):
        yaw = np.deg2rad(angle)
        toward = np.array([np.cos(yaw), np.sin(yaw), 0])
        lateral = np.array([-toward[1], toward[0], 0])
        count = 0
        for dx in offsets:
            origin = center + toward * 0.45 + lateral * dx
            for dz in offsets:
                ray = (origin[0], origin[1], origin[2] + dz)
                _, _, tri, dist = head_tree.ray_cast(ray, -toward)
                if tri is not None and pocket[tri]:
                    eye_dist = globe_tree.ray_cast(ray, -toward)[3]
                    count += int(eye_dist is None or dist < eye_dist)
        result[str(angle)] = {"rays": len(offsets) ** 2, "lining_first_hits": count}
    return result


def inspect(root):
    from mathutils.bvhtree import BVHTree
    from .calibration import NativePerformer
    from .scan_clearance import socket_chart

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    performer = NativePerformer(cfg["bindings"], root / "veteran_head.dna", root)
    topology = performer.tri["head"]
    report = {}
    for role in ("eyeLeft", "eyeRight"):
        eye_tri = performer.tri[role]
        chart = socket_chart(
            performer.parts["head"], performer.rest["head"], performer.rest[role]
        )
        pocket = np.all(np.isin(topology, chart[1][chart[2]]), axis=1)
        for pose in ("neutral", "blink", "speech"):
            with np.load(root / "poses" / (pose + ".npz")) as data:
                head, eye = data["head"], data[role]
            head_tree = BVHTree.FromPolygons(
                head.tolist(), topology.tolist(), all_triangles=True
            )
            globe_tree = BVHTree.FromPolygons(
                eye.tolist(), eye_tri.tolist(), all_triangles=True
            )
            hits = np.asarray(head_tree.overlap(globe_tree), int).reshape(-1, 2)
            center = (eye.max(0) + eye.min(0)) / 2
            radius = closest_radius(eye, eye_tri, center).min()
            groups = {}
            for name, mask in (("exterior", ~pocket), ("socket_lining", pocket)):
                triangles = topology[mask]
                dist = closest_radius(head, triangles, center)
                i = int(np.argmin(dist))
                # A point initially inside a sphere by more than the total
                # permitted two-surface motion cannot leave it under that bound.
                groups[name] = {
                    "triangle_pairs": int(mask[hits[:, 0]].sum()),
                    "deepest_face": int(np.flatnonzero(mask)[i]),
                    "depth_inside_inscribed_globe_mm": float(
                        max(0, radius - dist[i]) * 1000
                    ),
                }
            report.setdefault(pose, {})[role] = {
                "inscribed_radius_mm": float(radius * 1000),
                "components": groups,
                "visibility": visible_lining(
                    center, radius, head_tree, globe_tree, pocket
                ),
            }
    (root / "eye-clearance-audit.json").write_text(json.dumps(report, indent=2))
    return report


def reopened_sweep(
    root, *, performance_frames=False, destination=None, archived_poses=()
):
    from mathutils.bvhtree import BVHTree
    from .calibration import NativePerformer
    from .scan_clearance import socket_chart
    from .performance import FPS, performance

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    p = NativePerformer(cfg["bindings"], root / "veteran_head.dna", root)
    tri = p.tri["head"]
    exterior = np.ones(len(tri), bool)
    eyes = ("eyeLeft", "eyeRight")
    for eye in eyes:
        _, v, ids, _ = socket_chart(p.parts["head"], p.rest["head"], p.rest[eye])
        exterior &= ~np.all(np.isin(tri, v[ids]), axis=1)
    observations = {}
    speech = json.loads((Path(cfg["floor"]) / "speech.json").read_text())
    groups = {
        f"blink-{i}": ({f"CTRL_expressions.eyeBlink{s}": i / 100 for s in "LR"}, {})
        for i in range(0, 101, 5)
    }
    groups["speech"] = performance(277 / FPS, FPS, speech)
    if performance_frames:
        groups = {
            str(i): performance(i / FPS, FPS, speech) for i in range(round(7.5 * FPS))
        }
    if archived_poses:
        groups = dict.fromkeys(archived_poses)
    for label, control_pair in groups.items():
        if archived_poses:
            with np.load(root / "poses" / (label + ".npz")) as archive:
                g = {k: archive[k] for k in ("head", *eyes)}
                active = int(np.count_nonzero(archive["weights"]))
        else:
            g, values, _ = p.evaluate(*control_pair)
            active = int(np.count_nonzero(values[3]))
        skin = BVHTree.FromPolygons(
            g["head"].tolist(), tri[exterior].tolist(), all_triangles=True
        )
        pairs = [
            len(
                skin.overlap(
                    BVHTree.FromPolygons(
                        g[k].tolist(), p.tri[k].tolist(), all_triangles=True
                    )
                )
            )
            for k in eyes
        ]
        observations[label] = {
            "exterior_contacts_lr": pairs,
            "active_wrinkles": active,
        }
    receipt = (
        "performance-clearance.json" if performance_frames else "exterior-replay.json"
    )
    if archived_poses:
        receipt = "posed-exterior.json"
    (Path(destination or root) / receipt).write_text(json.dumps(observations, indent=2))
    if any(any(row["exterior_contacts_lr"]) for row in observations.values()):
        raise ValueError("Reopened DNA exterior lid contacts in the native sweep")


def lining_plate(root):
    """Isolate the optical contribution of the pocket using the production macro camera."""
    import bpy
    from .calibration import NativePerformer
    from .scan_clearance import socket_chart
    from .scan_portraits import build, lights
    from .conform import view

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    p = NativePerformer(cfg["bindings"], root / "veteran_head.dna", root)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    apply = build(root)
    obj = next(o for o in bpy.context.scene.objects if o.get("riglogic_role") == "head")
    chart = socket_chart(p.parts["head"], p.rest["head"], p.rest["eyeLeft"])
    verts = set(int(v) for v in chart[1][chart[2]])
    marker = bpy.data.materials.new("Inner socket identification")
    marker.use_nodes = True
    nt = marker.node_tree
    emitting = nt.nodes.new("ShaderNodeEmission")
    emitting.inputs[0].default_value = (0, 1, 0, 1)
    nt.links.new(emitting.outputs[0], nt.nodes.get("Material Output").inputs[0])
    obj.data.materials.append(marker)
    for face in obj.data.polygons:
        if verts.issuperset(face.vertices):
            face.material_index = len(obj.data.materials) - 1
    with np.load(root / "scan-landmarks.npz") as f:
        eye = f["crv_iris_l"].mean(0)
    scene = lights(eye, 0.052, "overcast", 512, 12)
    view(scene, eye, 0.052, 0)
    out = root / "optical-isolation"
    out.mkdir(exist_ok=True)
    for label in ("neutral", "blink"):
        apply(label)
        scene.render.filepath = str(out / (label + "-lining.png"))
        bpy.ops.render.render(write_still=True)
