"""Fit and measure the actual globe opening independently of pigment and tearline color."""

import json
from pathlib import Path

import numpy as np

from ..concept_lock import axes
from .portrait_fit import orbital_roll


def surface(points, triangles):
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)


def opening(skin, globe, item, camera):
    u, v, w = axes(camera["angle"])
    pitch = camera["width_m"] / camera["size"]
    center = np.array(camera["center_m"])
    origin = center + w + pitch * (item["x"] + 0.5 - camera["size"] / 2) * u

    def visible(y):
        start = origin + pitch * (y + 0.5 - camera["size"] / 2) * v
        head = skin.ray_cast(start, -w)[3]
        eye = globe.ray_cast(start, -w)[3]
        return eye is not None and (head is None or eye < head)

    middle = np.mean(item["source_edges_px"])
    if not visible(middle):
        raise ValueError(f"No visible neutral globe at {item['name']}")
    edges = []
    for outside in item["range_px"]:
        inside = middle
        if visible(outside):
            raise ValueError("Search range must enclose the lid aperture")
        for _ in range(15):
            y = (inside + outside) / 2
            if visible(y):
                inside = y
            else:
                outside = y
        edges.append((inside + outside) / 2)
    return np.array(edges)


def evaluate(bindings, dna, root, spec_path, output, solve=False):
    from .calibration import NativePerformer

    rig = NativePerformer(bindings, dna, root)
    geometry = rig.evaluate({})[0]
    spec = json.loads(Path(spec_path).read_text())
    result = {}
    for role in ("eyeLeft", "eyeRight"):
        items = [v for v in spec["aperture_columns"] if v["eye"] == role]
        if not items:
            continue
        eye = geometry[role]
        globe = surface(eye, rig.tri[role])
        head = geometry["head"]
        # Discard the contralateral eye and back of skull. Preserve whole triangles.
        triangles = rig.tri["head"]
        radius = np.ptp(eye[:, 1]) / 2
        near = np.linalg.norm(head - eye.mean(0), axis=1) < 2.7 * radius
        ids, inverse = np.unique(triangles[near[triangles].all(1)], return_inverse=True)
        local = head[ids]
        tri = inverse.reshape(-1, 3)
        fit = spec["orbital_roll"][role]

        def observe(roll):
            skin = local
            if roll is not None:
                settings = {**fit, "roll_mm": np.pad(roll, (0, 8 - len(roll)))}
                skin = local + orbital_roll(
                    local, eye, settings, spec["cameras"]["front"]
                )
            tree = surface(skin, tri)
            return np.concatenate(
                [
                    opening(tree, globe, item, spec["cameras"][item["view"]])
                    for item in items
                ]
            )

        observed = observe(None)
        if solve:
            target = np.concatenate([i["source_edges_px"] for i in items])
            roll = np.zeros(8 if len(items) > 1 else 2)
            limits = np.asarray(
                fit.get("limits_mm", [2.0, 2.0, 1.15, 1.15, 2.2, 1.6, 1.8, 2.2])
            )[: len(roll)]

            def objective(values):
                importance = np.array([i.get("weight", 1.0) for i in items])
                pairs = values.reshape(-1, 2) * importance[:, None]
                return np.r_[pairs.ravel(), 3 * (pairs[:, 1] - pairs[:, 0])]

            for _ in range(10):
                residual = objective(target - observed)
                if max(abs(residual)) < 0.12:
                    break
                h = 0.12
                jac = np.stack(
                    [
                        objective(observe(roll + step) - observed) / h
                        for step in h * np.eye(len(roll))
                    ],
                    axis=1,
                )
                step = np.linalg.lstsq(
                    jac.T @ jac + 0.02 * np.eye(len(roll)), jac.T @ residual, rcond=None
                )[0]
                proposals = [
                    np.clip(roll + scale * step, -limits, limits)
                    for scale in (1, 0.5, 0.2)
                ]
                samples = [observe(p) for p in proposals]
                best = int(
                    np.argmin([np.linalg.norm(objective(target - s)) for s in samples])
                )
                if np.linalg.norm(objective(target - samples[best])) >= np.linalg.norm(
                    residual
                ):
                    break
                roll, observed = proposals[best], samples[best]
            # At an active bound a clipped Newton step can reject improvements
            # along free coordinates. Refine those coordinates on the feasible box.
            for h in (0.4, 0.16, 0.06):
                for _ in range(4):
                    improved = False
                    for axis in range(len(roll)):
                        base = roll.copy()
                        cost = np.linalg.norm(objective(target - observed))
                        for step in (-h, h):
                            trial = base.copy()
                            trial[axis] = np.clip(
                                trial[axis] + step, -limits[axis], limits[axis]
                            )
                            if trial[axis] == base[axis]:
                                continue
                            sample = observe(trial)
                            score = np.linalg.norm(objective(target - sample))
                            if score < cost:
                                cost, roll, observed, improved = (
                                    score,
                                    trial,
                                    sample,
                                    True,
                                )
                    if not improved:
                        break
            fit["roll_mm"] = np.pad(roll, (0, 8 - len(roll))).tolist()
        for item, edge in zip(items, observed.reshape(-1, 2), strict=True):
            result[item["name"]] = dict(
                edges_px=edge.tolist(),
                source_edges_px=item["source_edges_px"],
                height_px=float(edge[1] - edge[0]),
                error_px=float(np.diff(edge)[0] - np.diff(item["source_edges_px"])[0]),
            )
    if solve:
        temp = Path(spec_path).with_suffix(".pending.json")
        temp.write_text(json.dumps(spec, indent=2))
        temp.replace(spec_path)
    Path(output).write_text(json.dumps(result, indent=2))
