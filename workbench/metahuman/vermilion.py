"""Clip an attached mustache against the moving exterior lip border in the review cameras."""

import json
from pathlib import Path

import numpy as np

from ..concept_lock import axes
from .groom import unit

SAMPLES = 16
MARGIN = 0.00055
GRID = 0.0001


def allowed_prefix(line, centers, radius):
    """Conservative continuous swept-shaft clearance above or beside the lip."""
    # Densify each projected contour edge, including edges turned back in profile.
    ticks = max(1, int(np.ceil(np.abs(np.diff(line[:, 0])).max() / GRID)))
    u = np.arange(ticks) / ticks
    interior = line[:-1, None] + (line[1:] - line[:-1])[:, None] * u[None, :, None]
    curve = np.vstack((interior.reshape(-1, 2), line[-1:]))
    step = np.linalg.norm(np.diff(centers, axis=1), axis=2).max(axis=1) / SAMPLES
    guard = MARGIN + radius + step + GRID
    spread = int(np.ceil(guard.max() / GRID))
    left = curve[:, 0].min() - (spread + 2) * GRID
    bins = np.rint((curve[:, 0] - left) / GRID).astype(int)
    edge = np.full(bins.max() + spread + 3, -np.inf)
    np.maximum.at(edge, bins, curve[:, 1])
    # Upper envelope of the measured border, expanded by the shaft radius,
    # trace sampling error and required clearance. Include both commissures.
    edge = np.max(
        np.lib.stride_tricks.sliding_window_view(
            np.pad(edge, spread, constant_values=-np.inf), 2 * spread + 1
        ),
        axis=1,
    )
    t = np.linspace(0, 2, SAMPLES + 1)
    section = np.minimum(t.astype(int), 1)
    sample = (
        centers[:, section]
        + (centers[:, section + 1] - centers[:, section]) * (t - section)[None, :, None]
    )
    i = np.rint((sample[..., 0] - left) / GRID).astype(int)
    hit = (
        (i >= 0)
        & (i < len(edge))
        & (sample[..., 1] <= edge[np.clip(i, 0, len(edge) - 1)] + guard[:, None])
    )
    return np.where(hit.any(1), np.argmax(hit, axis=1) - 1, SAMPLES)


def pose_limits(head, strands, bary, rings, line_hosts, line_weights):
    a, b, c = head[strands].transpose(1, 0, 2)
    e, f = b - a, c - a
    basis = np.stack((e, f, unit(np.cross(e, f))), axis=2)
    roots = a + bary[:, :1] * e + bary[:, 1:] * f
    vertices = roots[:, None] + np.einsum("nij,nkj->nki", basis, rings)
    vertices = vertices.reshape(len(strands), 3, 3, 3)
    centers = vertices.mean(2)
    radius = np.linalg.norm(vertices - centers[:, :, None], axis=-1).max(axis=(1, 2))
    line = np.einsum("ij,ijk->ik", line_weights, head[line_hosts])
    limit = np.full(len(strands), SAMPLES)
    for angle in (0, 45, -45):
        plane = axes(angle)[:2].T.copy()
        plane[:, 1] *= -1
        limit = np.minimum(limit, allowed_prefix(line @ plane, centers @ plane, radius))
    return limit


def shorten(rings, fraction):
    """Preserve root diameter and re-taper the part of the shaft that fits."""
    rings = rings.reshape(-1, 3, 3, 3)
    center = rings.mean(2)
    radial = rings - center[:, :, None]
    t = fraction[:, None] * np.arange(3)
    seg = np.minimum(t.astype(int), 1)
    w = (t - seg)[..., None]
    i = np.arange(len(rings))[:, None]
    axis = center[i, seg] + w * (center[i, seg + 1] - center[i, seg])
    r = radial[i, seg] + w[..., None] * (radial[i, seg + 1] - radial[i, seg])
    taper = (1 - 0.475 * np.arange(3)) / (1 - 0.475 * t)
    return (axis[:, :, None] + r * taper[..., None, None]).reshape(-1, 9, 3)


def fit(bindings, dna, root):
    from .calibration import NativePerformer
    from .performance import COUNT, FPS, performance

    root = Path(root)
    folder = root / "appearance"

    def read(name):
        with np.load(folder / name) as archive:
            return {k: archive[k] for k in archive.files}

    groom = read("groom.npz")
    attach = read("attachment.npz")
    trace = read("vermilion.npz")
    selected = np.flatnonzero(trace["mustache"])
    if not len(selected):
        raise ValueError("No scan-supported mustache roots to verify")
    hosts = groom["hosts"][selected]
    all_ids, inv = np.unique(
        np.r_[hosts.ravel(), trace["hosts"].ravel()], return_inverse=True
    )
    host = inv[: hosts.size].reshape(hosts.shape)
    lip = inv[hosts.size :].reshape(trace["hosts"].shape)
    rt = NativePerformer(bindings, dna, root)
    speech = json.loads((root / "speech.json").read_text())
    manifest = json.loads((root / "poses/poses.json").read_text())["poses"]
    poses = {}
    for key in ("neutral", "jaw-open"):
        with np.load(root / "poses" / (manifest[key] + ".npz")) as pose:
            poses[key] = pose["head"][all_ids]
    for frame in range(COUNT):
        raw, neck = performance(frame / FPS, FPS, speech)
        poses[str(frame)] = rt.evaluate(raw, neck)[0]["head"][all_ids]

    def check(head, ids):
        return pose_limits(
            head,
            host[ids],
            groom["bary"][selected[ids]],
            groom["coeff"][selected[ids]],
            lip,
            trace["bary"],
        )

    ids = np.arange(len(selected))
    limits = np.minimum.reduce([check(head, ids) for head in poses.values()])
    keep = limits >= 3
    clip = keep & (limits < SAMPLES)
    groom["coeff"][selected[clip]] = shorten(
        groom["coeff"][selected[clip]], limits[clip] / SAMPLES
    )
    # Verify the finished two-segment reconstruction in the native poses. A
    # short chord at the old bend can graze the lip even when both endpoints clear.
    ids = ids[keep]
    if not len(ids):
        raise ValueError("No mustache shafts clear the posed upper lip")
    rows = {name: check(head, ids) < SAMPLES for name, head in poses.items()}
    keep[ids[np.logical_or.reduce(list(rows.values()))]] = False
    if not keep.any():
        raise ValueError("No reconstructed mustache shafts clear the posed upper lip")
    retain = np.ones(len(groom["hosts"]), bool)
    retain[selected[~keep]] = False
    attach["center_efn"][selected] = (
        groom["coeff"][selected].reshape(-1, 3, 3, 3).mean(2)
    )
    for name, data in (("groom.npz", groom), ("attachment.npz", attach)):
        np.savez_compressed(
            folder / name, **{k: v[retain] if v.ndim else v for k, v in data.items()}
        )
    trace["mustache"] = trace["mustache"][retain]
    np.savez_compressed(folder / "vermilion.npz", **trace)
    result = {
        "margin_mm": MARGIN * 1000,
        "cameras_deg": [0, 45, -45],
        "native_dialogue_frames": COUNT,
        "retained": int(keep.sum()),
        "culled_roots": int((~keep).sum()),
        "shortened": int((clip & keep).sum()),
        "crossing_strands": max(int(hits[keep[ids]].sum()) for hits in rows.values()),
        "poses": {
            label: int(rows[key][keep[ids]].sum())
            for label, key in (
                ("neutral", "neutral"),
                ("jaw-open", "jaw-open"),
                ("speech", "277"),
                ("wince", "334"),
            )
        },
    }
    (folder / "vermilion.json").write_text(json.dumps(result, indent=2))
