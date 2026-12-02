"""Fit a single broad 3D displacement to native artist curves using registered silhouette observations."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ..strand_ue_fit import read_curves
from .studio import VIEWS


def streams(path, mount):
    counts, points, radii, _, _ = read_curves(path)
    xyz = (
        (points - mount["shift"].astype("f4"))
        @ np.linalg.inv(mount["linear"]).astype("f4")
    ).astype("f4")
    counts = counts.astype("i4")
    starts = np.cumsum(counts, dtype=np.int64) - counts
    distances = np.zeros(len(xyz))
    distances[1:] = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    distances[starts] = 0
    arc = np.cumsum(distances)
    arc -= np.repeat(arc[starts], counts)
    total = arc[starts + counts - 1]
    progress = arc / np.maximum(np.repeat(total, counts), 1e-9)
    return counts, starts, xyz, arc, progress, radii


def ramp(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def influence(arc, progress):
    return ramp((arc - 0.012) / 0.028) * ramp((progress - 0.075) / 0.32)


def weights(x, handles):
    # One smooth three-dimensional field is observed from all six cameras.
    d = (x[:, None, :] - handles[None, :, :]) / np.array([0.085, 0.074, 0.092])
    v = np.exp(-0.5 * np.einsum("ijk,ijk->ij", d, d))
    return v / np.maximum(v.sum(1, keepdims=True), 1e-12)


def mask(path, alpha=False):
    with Image.open(path) as im:
        channel = im.getchannel("A") if alpha else im.convert("L")
        return np.asarray(channel) > 127


def envelopes(source, target):
    """Paired robust exterior and upper-forehead boundaries, in registered pixels."""
    h, w = source.shape
    for axis, extent in ((0, h), (1, w)):
        for pos in np.linspace(0.08 * extent, 0.93 * extent, 29).astype(int):
            bands = (source, target) if axis == 0 else (source.T, target.T)
            intervals = [
                np.nonzero(np.sum(a[pos - 2 : pos + 3], axis=0) >= 3)[0] for a in bands
            ]
            if min(map(len, intervals)) < 8:
                continue
            for side in (0, -1):
                src, tgt = (float(xs[side]) for xs in intervals)
                xy = (src, pos) if axis == 0 else (pos, src)
                yield xy, axis, tgt - src


def reference_score(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def fit_field(x, arc, s, cams, matte, targets):
    lo, hi = np.quantile(x, [0.02, 0.98], axis=0)
    grid = np.meshgrid(
        *[np.linspace(a, b, 3) for a, b in zip(lo, hi, strict=True)], indexing="ij"
    )
    handles = np.stack(grid, -1).reshape(-1, 3)
    # The silhouette is represented by nearby visible shaft samples. A hidden
    # rear strand on the same image ray must not drive the foreground.
    sample = np.arange(0, len(x), 5)
    rows = []
    values = []
    by_view = {}
    for name in VIEWS:
        cam = cams[name]
        m = np.asarray(cam["projection"])
        axis_to_camera = np.asarray(cam["toward_camera"])
        p = x[sample]
        pix = p @ m[:, :3].T + m[:, 3]
        tree = cKDTree(pix)
        src = mask(matte / (name + ".png"), True)
        tgt = mask(targets / (name + ".png"))
        by_view[name] = reference_score(src, tgt)
        for xy, axis, error in envelopes(src, tgt):
            ids = tree.query_ball_point(xy, 4)
            if not ids:
                continue
            ids = np.array(ids)
            depth = p[ids] @ axis_to_camera
            ids = ids[depth >= np.quantile(depth, 0.70)]
            idx = sample[ids]
            w = (weights(x[idx], handles) * influence(arc[idx], s[idx])[:, None]).mean(
                0
            )
            if w.sum() < 0.08:
                continue
            rows.append(np.outer(w, m[axis, :3] * 0.001).ravel())
            values.append(np.clip(error, -34, 34))
    a = np.asarray(rows)
    b = np.asarray(values)
    if len(b) < 100:
        raise ValueError("Insufficient common registered silhouette observations")
    # Fit handle displacements in mm with robust residuals and a first-difference prior.
    edges = cKDTree(handles).query_pairs(0.116, output_type="ndarray")
    d = np.eye(len(handles))[edges[:, 0]] - np.eye(len(handles))[edges[:, 1]]
    prior = np.vstack((1.1 * np.eye(a.shape[1]), 0.9 * np.kron(d, np.eye(3))))
    robust = np.ones(len(b))
    for _ in range(4):
        aa = a * robust[:, None]
        bb = b * robust
        fit = np.linalg.lstsq(
            np.vstack((aa, prior)), np.r_[bb, np.zeros(len(prior))], rcond=None
        )[0]
        robust = np.sqrt(np.minimum(1, 8 / np.maximum(np.abs(a @ fit - b), 1e-8)))
    v = fit.reshape(-1, 3)
    v *= np.minimum(1, 9 / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8))
    return handles, v * 0.001, by_view, len(b)


def point_field(x, arc, s, h, v):
    field = np.empty_like(x)
    for start in range(0, len(x), 32768):
        sub = slice(start, start + 32768)
        field[sub] = (weights(x[sub], h) @ v) * influence(arc[sub], s[sub])[:, None]
    return field


def sample_guides(x, starts, counts, s, n=33):
    q = np.linspace(0, 1, n)
    result = np.empty((len(starts), n, 3), dtype="f4")
    for i, (off, count) in enumerate(zip(starts, counts, strict=True)):
        span = slice(off, off + count)
        for axis in range(3):
            result[i, :, axis] = np.interp(q, s[span], x[span, axis])
    return result


def damp_offset(x, starts, counts, arc, s, guide):
    """Reduce transverse spread around the nearest compatible existing UE guide."""
    features = guide[:, [0, 16, 32]].copy()
    features[:, 1] *= 0.75
    features[:, 2] *= 0.6
    middle = starts + np.rint(0.5 * (counts - 1)).astype(int)
    f = np.concatenate(
        (x[starts], 0.75 * x[middle], 0.6 * x[starts + counts - 1]), axis=1
    )
    distance, ids = cKDTree(features.reshape(len(guide), 9)).query(f)
    followers = np.repeat(ids, counts)
    at = s * (guide.shape[1] - 1)
    j = np.minimum(at.astype(int), guide.shape[1] - 2)
    a = guide[followers, j]
    b = guide[followers, j + 1]
    v = b - a
    towards = a + (at - j)[:, None] * v - x
    t = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    towards -= t * np.einsum("ij,ij->i", towards, t)[:, None]
    # Leave flyaways and independent layers intact. Wet locks tighten only across
    # the shaft, with at most 0.8 mm of transverse attraction.
    strength = (
        0.23
        * influence(arc, s)
        * np.repeat(1 - ramp((distance - 0.012) / 0.014), counts)
    )
    delta = towards * strength[:, None]
    delta *= np.minimum(
        1, 0.0008 / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
    )
    return delta.astype("f4")


def fit(root, name, cameras):
    root = Path(root)
    src = root / name / "native"
    edit = root / name / "roll-02-edit"
    edit.mkdir(exist_ok=True)
    cams = json.loads(Path(cameras).read_text())
    with np.load(root / "mesh/mount.npz") as xf:
        entries = {}
        for kind in ("strands", "guides"):
            for path in sorted(src.glob("*_" + kind + ".bin")):
                entries[path.stem] = streams(path, xf)
        render = [data for key, data in entries.items() if key.endswith("_strands")]
        x, arc, s = [np.concatenate([a[i] for a in render]) for i in (2, 3, 4)]
        h, v, old, n = fit_field(
            x, arc, s, cams, root / name / "strands/matte", root / "reference-mattes"
        )
        np.savez(edit / "handles.npz", centres=h, offsets=v)
        moved = []
        flows = []
        for key, (counts, starts, p, arc, s, rad) in entries.items():
            field = point_field(p, arc, s, h, v)
            damp = np.zeros_like(p)
            if key.endswith("_strands"):
                g = entries[key.replace("_strands", "_guides")]
                damp = damp_offset(
                    p, starts, counts, arc, s, sample_guides(g[2], g[1], g[0], g[4])
                )
                moved.append(field)
                flows.append(damp)
            if np.any(field[starts]) or np.any(damp[starts]):
                raise ValueError("An authoring offset moved a follicle")
            np.savez(edit / (key + ".npz"), silhouette=field, damp=damp)
        # Cards retain their native vertices, UVs and topology. Interpolate the
        # same two 3D displacements from adjacent authored shafts.
        from .cards import read_card

        idx = np.arange(0, len(x), 3)
        tree = cKDTree(x[idx])
        moved = np.concatenate(moved)
        flows = np.concatenate(flows)
        for path in sorted(src.glob("card-g*-lod0.bin")):
            p = read_card(path)[0]
            p = (p - xf["shift"].astype("f4")) @ np.linalg.inv(xf["linear"]).astype(
                "f4"
            )
            dist, near = tree.query(p, k=8)
            w = 1 / np.maximum(dist, 1e-5) ** 2
            w /= w.sum(axis=1, keepdims=True)
            near = idx[near]
            np.savez(
                edit / (path.stem + ".npz"),
                silhouette=np.einsum("ij,ijk->ik", w, moved[near]).astype("f4"),
                damp=np.einsum("ij,ijk->ik", w, flows[near]).astype("f4"),
            )
    (edit / "fit.json").write_text(
        json.dumps(
            {
                "source_style": name,
                "observations": n,
                "stock_mask_iou": old,
                "follicle_unchanged": True,
                "protected_proximal_mm": 12,
                "max_handle_mm": float(1000 * np.linalg.norm(v, axis=1).max()),
                "max_transverse_clumping_mm": float(
                    1000 * np.linalg.norm(flows, axis=1).max()
                ),
            },
            indent=2,
        )
    )
