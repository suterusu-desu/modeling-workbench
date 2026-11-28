"""Pick a closed landing using the exposed globe and unfiltered triangle contacts."""

import json
from pathlib import Path
import numpy as np
from .showcase_geometry import Performer
from .dna_runtime import controls
from .layer_review import contact_pairs


def select(bindings, dna, root):
    from mathutils.bvhtree import BVHTree

    p = Performer(bindings, dna, root)
    raw = controls(44)

    def tree(xyz, key):
        return BVHTree.FromPolygons(
            xyz.tolist(), p.tri[key].tolist(), all_triangles=True
        )

    records = []
    for scale in (0.86, 0.90, 0.94, 0.97, 1.0):
        p.cal["blink_stop"] = scale
        geo, _, _ = p.evaluate(raw)
        head = geo["head"]
        skin = tree(head, "head")
        tris = p.tri["head"]
        centers = head[tris].mean(1)
        pairs = contact_pairs(head, tris)
        envelope = np.zeros(len(tris), bool)
        exposed = total = 0
        contacts = []
        for k in ("eyeLeft", "eyeRight"):
            eye = geo[k]
            c = eye.mean(0)
            radius = np.linalg.norm(eye - c, axis=1).max()
            envelope |= (np.linalg.norm(centers - c, axis=1) < 1.6 * radius) & (
                centers[:, 0] > c[0]
            )
            g = tree(eye, k)
            hits = np.array(skin.overlap(g), int).reshape(-1, 2)
            anterior = (
                eye[p.tri[k]].mean(1)[:, 0]
                > eye[:, 0].min() + np.ptp(eye[:, 0]) * 2 / 3
            )
            contacts.append(int(anterior[hits[:, 1]].sum()))
            for y in np.linspace(c[1] - 0.83 * radius, c[1] + 0.83 * radius, 89):
                for z in np.linspace(c[2] - 0.60 * radius, c[2] + 0.45 * radius, 119):
                    a = skin.ray_cast((1, y, z), (-1, 0, 0))[3]
                    b = g.ray_cast((1, y, z), (-1, 0, 0))[3]
                    total += b is not None
                    exposed += b is not None and (a is None or b < a)
        records.append(
            dict(
                stop=scale,
                interior=int(envelope[pairs].all(1).sum()),
                anterior=contacts,
                exposed=exposed,
                rays=total,
            )
        )
    minimum = min(x["exposed"] for x in records)
    best = min(
        (x for x in records if x["exposed"] == minimum),
        key=lambda x: x["interior"] + sum(x["anterior"]),
    )
    p.cal["blink_stop"] = best["stop"]
    p.cal["socket_translation_mm"] = p.socket
    p.cal["closed_candidates"] = records
    p.cal["iris_coverage_after"] = p.aperture(p.evaluate({})[0])
    (Path(root) / "calibration.json").write_text(json.dumps(p.cal, indent=2))
