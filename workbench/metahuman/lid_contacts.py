"""Check which orbital contact segments reach the visible skin at the review cameras."""

import json
from pathlib import Path

import numpy as np


def visible_contacts(points, tri, pairs, directions):
    """Count intersection segments visible from each orthographic review camera."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.geometry import intersect_ray_tri

    if not len(pairs):
        return dict.fromkeys(directions, 0), 0
    tree = BVHTree.FromPolygons(points.tolist(), tri.tolist(), all_triangles=True)
    visible = dict.fromkeys(directions, 0)
    unresolved = 0
    for pair in pairs:
        # Intersect in millimeters to resolve submillimeter eyelid triangles.
        a, b = [[Vector(v) for v in face] for face in 1000 * points[tri[pair]]]
        hits = []
        for edges, face in ((a, b), (b, a)):
            for i, start in enumerate(edges):
                edge = edges[(i + 1) % 3] - start
                if edge.length < 1e-10:
                    continue
                hit = intersect_ray_tri(*face, edge.normalized(), start, True)
                if hit is not None and (hit - start).length <= edge.length + 1e-8:
                    hits.append(hit * 0.001)
        if not hits:
            unresolved += 1
            continue
        middle = sum(hits, Vector()) / len(hits)
        for view, direction in directions.items():
            direction = Vector(direction)
            for site in (middle, *hits):
                front = tree.ray_cast(site + direction, -direction)[0]
                if front is not None and (front - site).length <= 0.00002:
                    visible[view] += 1
                    break
    return visible, unresolved


def audit(bindings, dna, root):
    from ..layer_review import contact_pairs
    from .calibration import NativePerformer

    root = Path(root)
    performer = NativePerformer(bindings, dna, root)
    tri = performer.tri["head"]
    receipt = {}
    directions = {
        "front": (1, 0, 0),
        "three-quarter": (2**-0.5, 2**-0.5, 0),
        "left-profile": (0, 1, 0),
        "right-profile": (0, -1, 0),
    }
    for phase in ("neutral", "32", "40"):
        with np.load(root / "poses" / (phase + ".npz")) as geom:
            points = geom["head"]
            centers = points[tri].mean(1)
            orbital = np.zeros(len(tri), bool)
            for side in ("eyeLeft", "eyeRight"):
                eye = geom[side]
                c = eye.mean(0)
                rad = np.max(np.linalg.norm(eye - c, axis=1))
                orbital |= (np.linalg.norm(centers - c, axis=1) < 1.6 * rad) & (
                    centers[:, 0] > c[0]
                )
        pairs = contact_pairs(points, tri)
        pairs = pairs[orbital[pairs].all(1)]
        visible, unresolved = visible_contacts(points, tri, pairs, directions)
        receipt[phase] = dict(
            orbital_pairs=len(pairs),
            visible_skin_pairs=visible,
            unresolved_segments=unresolved,
        )
    return receipt


def compare(bindings, dna, root, baseline_dna, baseline):
    data = {
        "tolerance_mm": 0.02,
        "surfaces": "head skin including the interior lining",
        "baseline": audit(bindings, baseline_dna, baseline),
        "current": audit(bindings, dna, root),
    }
    (Path(root) / "orbital-visibility.json").write_text(json.dumps(data, indent=2))
