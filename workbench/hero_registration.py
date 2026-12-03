"""Register an approved portrait against its native body without scaling or fitting by eye."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .metahuman import wrinkles
from .metahuman.cage_project import rigid


def register(capture, rest, graph, destination):
    with np.load(capture) as n, np.load(rest) as portrait:
        head = n["head_cm"].astype(float) * 0.01
        points = portrait["head"].astype(float)
        if points.shape != head.shape:
            raise ValueError("Locked portrait and native head vertex order must match")
        rot, off = rigid(points, head)
        fit = float(np.max(np.linalg.norm(points @ rot + off - head, axis=1)) * 1000)
        if fit > 0.1:
            raise ValueError(
                f"Locked portrait differs from the native rest by {fit:.5f} mm"
            )
        hb = n["head_border"]
        bb = n["body_border"]
        body = n["positions"].astype(float)
        distances, near = cKDTree(body[bb]).query(head[hb])
        if len(bb) != len(hb) or len(set(near)) != len(hb) or max(distances) > 0.001:
            raise ValueError(
                "The native head and body openings lack a matching bind border"
            )
        np.savez(
            destination,
            body_frames=n["frames"],
            body_joints=n["joint_names"],
            head_cm=n["head_cm"],
            body_cm=body * 100,
            head_border=hb,
            body_correspondence=bb[near],
            portrait_to_dna_rotation=rot,
            portrait_to_dna_translation=off,
        )
        body_ids = {str(name): i for i, name in enumerate(n["joint_names"])}
        hi = [i for i, name in enumerate(n["head_joints"]) if name in body_ids]
        bi = [body_ids[n["head_joints"][i]] for i in hi]
        hframes = n["head_frames"][hi]
        bframes = n["frames"][bi]
        rotations = Rotation.from_matrix(
            hframes[:, :3, :3]
        ).inv() * Rotation.from_matrix(bframes[:, :3, :3])
        pos = np.linalg.norm(hframes[:, :3, 3] - bframes[:, :3, 3], axis=1) * 10
        turn = np.rad2deg(rotations.magnitude())
        if np.max(pos) > 1 or np.max(turn) > 1:
            raise ValueError("Native joint attachment exceeds 1 mm or 1 degree")
        # The installed material-function graph supplies the mask index and its channel.
        routing = {}
        for group, tex, chan, param in wrinkles.channels(graph):
            suffix = param.split("_normal_", 1)[-1]
            for kind, family, prefix in (
                ("normal", "normal", "wm"),
                ("colour", "color", "cm"),
            ):
                key = f"head_{prefix}{group}_{family}." + suffix
                routing[key] = {
                    "name": key,
                    "kind": kind,
                    "group": group,
                    "mask": "maps/masks/" + tex + ".tga",
                    "channel": "RGBA"[chan],
                }
        outputs = [routing[str(k)] for k in n["animated"]]
        return {
            "meshes": dict(zip(n["head_roles"], n["head_mesh_names"], strict=True)),
            "outputs": outputs,
            "controls": n["raw_controls"].tolist(),
            "runtime": str(n["version"]),
            "common_joints": dict(zip(n["head_joints"][hi], pos, strict=True)),
            "joint_rotation_max_deg": float(max(turn)),
            "portrait_max_mm": fit,
            "border_vertices": len(hb),
            "morph_entries_per_role": {
                k: {"authored": int(t), "above_floor": int(a)}
                for k, (t, a) in zip(
                    n["head_roles"], n["native_morph_rows"], strict=True
                )
            },
        }
