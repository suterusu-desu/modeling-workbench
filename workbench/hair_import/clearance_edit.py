"""Add bounded shaft clearance to native artist geometry while pinning its follicles."""

import tempfile
from pathlib import Path

import numpy as np

from ..strand_binding import frame, rooted, unit
from ..strand_clearance import Probe
from ..strand_lss import json_file
from .asset_scene import load_case
from .corridors import Skin, read_poses, shaft_crossings, signed, surface


def shaft_offset(path, sweeps=5):
    root, cfg = load_case(path)
    rest = surface(cfg)
    v, t = rest["xyz"], rest["triangles"]
    skins = {name: Skin(pos, t) for name, pos in read_poses(cfg, v).items()}
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    dst = root / "corridors"
    dst.mkdir(exist_ok=True)
    results = {}
    for layer in cfg["layers"]:
        if layer["role"] == "cards":
            continue
        for name in layer["objects"]:
            with np.load(root / "geometry" / (name + ".npz")) as z:
                src = z["xyz"]
                counts = z["counts"]
                r = z["radius"]
            x = src.copy()
            with np.load(root / "source-bindings" / (name + ".npz")) as z:
                h, b = z["host"], z["bind"]
            st = np.cumsum(counts, dtype="i8") - counts
            owner = np.repeat(np.arange(len(counts)), counts)
            first = np.zeros(len(x), bool)
            first[st] = True
            seg = np.flatnonzero(np.arange(len(x)) != (st + counts - 1)[owner])
            fit = {
                k: (
                    rooted(s.v, t, h, b),
                    frame(v[t[h]]).transpose(0, 2, 1) @ frame(s.v[t[h]]),
                )
                for k, s in skins.items()
            }
            history = []
            for step in range(sweeps):
                total = 0
                for pose, skin in skins.items():
                    pos, q = fit[pose]
                    moved = (
                        pos[owner] + np.einsum("ij,ijk->ik", x - x[st[owner]], q[owner])
                    ).astype("f4")
                    hit, hitpos, _ = shaft_crossings(skin, moved, seg, owner)
                    if not len(hit):
                        continue
                    total += len(hit)
                    # Evaluate actual segment interiors as well as authored end points.
                    # The skin normal of a distant shoulder must never move a nape fibre.
                    edges = np.unique(hit)
                    samples = np.stack(
                        [
                            moved[edges] * (1 - u) + moved[edges + 1] * u
                            for u in (0, 0.25, 0.5, 0.75, 1)
                        ],
                        axis=1,
                    )
                    dist, normal = signed(probe, skin, samples.reshape(-1, 3))
                    dist = dist.reshape(-1, 5)
                    normal = normal.reshape(-1, 5, 3)
                    margin = min(0.00045, 0.00014 * (1.3**step))
                    j = np.argmin(dist, axis=1)
                    rows = np.arange(len(edges))
                    amount = np.maximum(margin + r[edges] - dist[rows, j], margin)
                    delta = normal[rows, j] * np.minimum(amount, 0.0015)[:, None]
                    field = np.zeros_like(x)
                    votes = np.zeros(len(x))
                    for shift, w in ((-1, 0.22), (0, 1), (1, 1), (2, 0.22)):
                        ids = (edges + shift).clip(0, len(x) - 1)
                        good = (owner[ids] == owner[edges]) & ~first[ids]
                        np.add.at(field, ids[good], delta[good] * w)
                        np.add.at(votes, ids[good], 1)
                    ids = np.flatnonzero(votes)
                    off = np.einsum(
                        "ij,ikj->ik", field[ids] / votes[ids, None], q[owner[ids]]
                    )
                    x[ids] += off.astype("f4")
                    # This control is a local clearance edit. Require larger changes to
                    # be handled by the explicit clipping tool or an artist.
                    delta = x[ids] - src[ids]
                    limit = cfg.get("max_shaft_offset_mm", 2.0) * 0.001
                    x[ids] = (
                        src[ids]
                        + unit(delta)
                        * np.minimum(np.linalg.norm(delta, axis=1), limit)[:, None]
                    )
                history.append(total)
                if not total:
                    break
            delta = x - src
            if np.any(delta[st]):
                raise ValueError("A native follicle moved")
            np.save(dst / (name + ".npy"), delta)
            d = np.linalg.norm(delta, axis=1) * 1000
            results[name] = {
                "points": len(x),
                "changed": int((d > 1e-4).sum()),
                "max_mm": float(d.max()),
                "sweep_contacts": history,
            }
            print(name, results[name], flush=True)
    json_file(dst / "edits.json", results)
    return results
