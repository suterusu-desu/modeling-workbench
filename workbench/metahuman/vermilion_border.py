"""Metric, signed clearance from a closed vermilion outline in the head-local frontal plane."""

import cv2
import numpy as np


def root_margin(roots, upper, lower):
    """Positive outside. Distances include both lateral commissures."""
    up = upper[np.argsort(upper[:, 1]), 1:]
    lo = lower[np.argsort(-lower[:, 1]), 1:]
    # Work in millimetres to retain sub-millimetre margins after head rotation.
    polygon = np.ascontiguousarray(np.concatenate((up, lo)) * 1000, dtype="f4")
    xy = np.asarray(roots[:, 1:] * 1000, dtype="f4")
    return np.fromiter(
        (-cv2.pointPolygonTest(polygon, tuple(map(float, p)), True) for p in xy),
        dtype=float,
        count=len(xy),
    )


def proximal_contacts(probe, shafts, radii, rot, contours, vertices, faces):
    """Check all root-end swept radii that could touch the projected lip boundary."""
    margin = root_margin(shafts[:, 0] @ rot, *contours)
    near = margin <= 0.5 + 1000 * radii.max(axis=1)
    points, radius = shafts[near], radii[near]
    pieces, gauges = [], []
    start = np.zeros(len(points))
    for i in range(points.shape[1] - 1):
        step = points[:, i + 1] - points[:, i]
        distance = np.linalg.norm(step, axis=1)
        rows = np.flatnonzero((start < 0.0005) & (distance > 1e-10))
        if not len(rows):
            break
        fraction = np.minimum(1, (0.0005 - start[rows]) / distance[rows])
        t = np.linspace(0, 1, 17)[None, :] * fraction[:, None]
        sample = points[rows, i, None] + t[:, :, None] * step[rows, None]
        rr = (
            radius[rows, i, None] + t * (radius[rows, i + 1] - radius[rows, i])[:, None]
        )
        ends = root_margin((sample @ rot).reshape(-1, 3), *contours).reshape(
            sample.shape[:2]
        )
        # Signed distance is 1-Lipschitz. Reject a piece only when its entire
        # tapered sweep is farther from the contour than it can possibly travel.
        bound = 1000 * (
            np.maximum(rr[:, 1:], rr[:, :-1])
            + np.linalg.norm(np.diff(sample, axis=1), axis=2)
        )
        maybe = np.minimum(ends[:, :-1], ends[:, 1:]) <= bound
        if maybe.any():
            pieces.append(
                np.stack((sample[:, :-1][maybe], sample[:, 1:][maybe]), axis=1)
            )
            gauges.append(np.stack((rr[:, :-1][maybe], rr[:, 1:][maybe]), axis=1))
        start += distance
    if not pieces:
        return 0, 0
    segments = np.concatenate(pieces)
    hits = probe.query(vertices, faces, segments, np.concatenate(gauges), seated=False)
    return len(segments), int(hits.sum())


def verify(root):
    import tempfile
    from pathlib import Path
    from ..strand_binding import triangle_feet, transport
    from ..strand_clearance import Probe
    from ..tripo_workflow import packs

    root = Path(root)
    floor = Path(packs.read(root / "case.json")["floor"])
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    with np.load(floor / "lookdev/surface.npz") as disk:
        v, t = disk["xyz"], disk["triangles"]
    bound = []
    with np.load(floor / "scan-landmarks.npz") as lm:
        for part in ("upper", "lower"):
            c = np.vstack([lm[f"crv_lip_{part}_outer_{s}"] for s in "lr"])
            ids = probe.query(v, t, c[:, None])[:, 0]
            _, b = triangle_feet(c, v[t[ids]])
            bound.append((ids, b))
    fixed = (v[:, 2] > 0.15) & (v[:, 0] < 0.03)
    checked = packs.read(root / "facial-hair/verification.json")
    rows = {}
    with np.load(root / "facial-hair/attachment.npz") as data:
        for pose in ("neutral", "blink", "speech", "jaw-open", "head-turn-35"):
            with np.load(floor / "poses" / (pose + ".npz")) as geo:
                posed = geo["head"]
            u, _, vt = np.linalg.svd(
                (posed[fixed] - posed[fixed].mean(0)).T @ (v[fixed] - v[fixed].mean(0))
            )
            rot = u @ vt
            borders = [
                np.einsum("ij,ijk->ik", b, posed[t[ids]]) @ rot for ids, b in bound
            ]
            rows[pose] = {}
            for name in ("Moustache", "Goatee", "JawStubble"):
                shaft = transport(
                    data[name], data[name + "_host"], data[name + "_bind"], v, posed, t
                )
                tests, hits = proximal_contacts(
                    probe, shaft, data[name + "_radius"], rot, borders, posed, t
                )
                distal = checked[name]["poses"][pose]["contacts"]
                rows[pose][name] = dict(
                    proximal_pieces=tests,
                    proximal_hits=hits,
                    whole_head_shaft_hits=distal,
                )
    result = dict(
        dna_sha256=packs.sha(floor / "veteran_head.dna"),
        attachment_sha256=packs.sha(root / "facial-hair/attachment.npz"),
        poses=rows,
        passed=all(
            not (v["proximal_hits"] or v["whole_head_shaft_hits"])
            for p in rows.values()
            for v in p.values()
        ),
    )
    packs.write(root / "facial-hair/lip-clearance.json", result)
    if not result["passed"]:
        raise ValueError("A proximal swept radius reaches the posed lip surface")
    return result
