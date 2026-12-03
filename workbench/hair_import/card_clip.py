"""Trim only covered card surface against the union of the registered pose corridors."""

import tempfile
from pathlib import Path

import numpy as np

from ..strand_clearance import Probe
from ..strand_lss import json_file
from .asset_scene import load_case
from .corridors import Skin, card_crossings, read_poses, scalp_frame, signed, surface


def trim_halfspace(b, d, face):
    """Clip one source triangle in barycentric space, preserving texture interpolation."""
    polygon = []
    for i in range(3):
        j = (i + 1) % 3
        if d[i] >= 0:
            polygon.append(b[i])
        if (d[i] >= 0) != (d[j] >= 0):
            u = d[i] / (d[i] - d[j])
            polygon.append((1 - u) * b[i] + u * b[j])
    return [
        (face, [polygon[0], polygon[i], polygon[i + 1]])
        for i in range(1, len(polygon) - 1)
    ]


def split_triangles(source, weights):
    a, b, c = weights.transpose(1, 0, 2)
    ab = (a + b) * 0.5
    bc = (b + c) * 0.5
    ca = (c + a) * 0.5
    split = np.stack(
        [
            np.stack(t, axis=1)
            for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
        ],
        axis=1,
    )
    return np.repeat(source, 4), split.reshape(-1, 3, 3)


def cards(path):
    root, cfg = load_case(path)
    rest = surface(cfg)
    v, t = rest["xyz"], rest["triangles"]
    skins = []
    for posed in read_poses(cfg, v).values():
        r, p, _ = scalp_frame(v, posed, cfg)
        skins.append(Skin((posed - p) @ r.T, t))
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    dst = root / "corridors"
    dst.mkdir(exist_ok=True)
    margin = cfg.get("card_clearance_mm", 0.2) * 0.001

    def clearance(x):
        u, ix = np.unique(x.reshape(-1, 3), axis=0, return_inverse=True)
        values = np.min([signed(probe, s, u)[0] for s in skins], axis=0)
        return values[ix.ravel()].reshape(x.shape[:-1]) - margin

    stats = {}
    for layer in cfg["layers"]:
        if layer["role"] != "cards":
            continue
        for name in layer["objects"]:
            with np.load(root / "geometry" / (name + ".npz")) as z:
                tri = z["tri"]
                verts = z["xyz"][tri]
            sources = np.arange(len(tri))
            weights = np.tile(np.eye(3), (len(tri), 1, 1))
            output_i = []
            output_w = []
            dropped = 0
            for level in range(5):
                pts = weights @ verts[sources]
                distance = clearance(pts)
                whole = (distance >= 0).all(1)
                partial = (distance >= 0).any(1) & ~whole
                records = []
                for i in np.flatnonzero(partial):
                    records.extend(trim_halfspace(weights[i], distance[i], sources[i]))
                ids = sources[whole]
                w = weights[whole]
                if records:
                    indices, ws = zip(*records)
                    ids = np.r_[ids, indices]
                    w = np.concatenate((w, np.asarray(ws)))
                if not len(ids):
                    break
                pts = (w @ verts[ids]).astype("f4")
                faces = np.arange(pts.size // 3).reshape(-1, 3)
                bad = np.zeros(len(ids), bool)
                for skin in skins:
                    intersect, _, _ = card_crossings(skin, pts.reshape(-1, 3), faces)
                    bad[intersect] = True
                output_i.append(ids[~bad])
                output_w.append(w[~bad])
                if not bad.any():
                    break
                if level == 4:
                    dropped = int(bad.sum())
                    break
                sources, weights = split_triangles(ids[bad], w[bad])
            if not output_i or not any(len(a) for a in output_i):
                raise ValueError("No exposed card surface survives this fit")
            ids = np.concatenate(output_i)
            w = np.concatenate(output_w).astype("f4")
            # Sub-follicle slivers from a grazing clip have no reliable exported
            # Mikk frame. Measure their physical altitude before discarding them.
            pts = w @ verts[ids]
            edges = pts - np.roll(pts, 1, axis=1)
            altitude = np.linalg.norm(
                np.cross(edges[:, 0], edges[:, 1]), axis=1
            ) / np.maximum(np.linalg.norm(edges, axis=2).max(1), 1e-12)
            valid = altitude >= cfg.get("min_card_altitude_um", 5.0) * 1e-6
            ids, w = ids[valid], w[valid]
            area = lambda x: np.linalg.norm(
                np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1
            ).sum()
            stats[name] = {
                "source_triangles": len(tri),
                "triangles": len(ids),
                "retained_surface_area": float(area(w @ verts[ids]) / area(verts)),
                "boundary_microtriangles_discarded": dropped,
                "sub_resolution_slivers": int((~valid).sum()),
                "clearance_mm": 1000 * margin,
            }
            np.savez_compressed(dst / (name + "-clip.npz"), faces=ids, weights=w)
            print(name, stats[name], flush=True)
    json_file(dst / "cards.json", stats)
    return stats
