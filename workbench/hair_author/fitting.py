"""Bounded multi-view flow fitting with immutable follicles and protected root arcs."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from ..strand_binding import rooted
from ..strand_clearance import Probe, check
from .edits import arc, atomic, read_state, root_hold
from .envelopes import constrain, directions, signed_stations
from .geometry import FIT_VIEWS, digest
from .projection import Mesh, load_field, read_json


def costs(candidates, reference, fields):
    total = np.zeros(len(candidates))
    denom = np.zeros_like(total)
    for field in fields:
        error, w, dist, vis = field.sample(candidates)
        # Fixed support from the current guide prevents a candidate from winning
        # by sliding its visible samples behind the occluder.
        weight = w[0]
        visibility = vis[0]
        total += np.sum(
            weight * (1 - np.cos(2 * error)) + visibility * (dist / 0.004) ** 2,
            axis=(-2, -1),
        )
        denom += (weight + visibility).sum()
    photo = total / np.maximum(denom, 1)
    prior = np.mean(np.sum((candidates - reference) ** 2, axis=-1), axis=-1) / (
        0.010**2
    )
    return photo + prior


def optimize(points, center, fields, hold_mm):
    lateral, normal = directions(points, center)
    d = arc(points)
    u = np.maximum(0, d - hold_mm / 1000)
    u /= max(u[-1], 1e-8)
    free = root_hold(points, hold_mm)[:, None]
    modes = [
        free * b[:, None] * a
        for b in (u, np.sin(np.pi * u), np.sin(2 * np.pi * u))
        for a in (lateral, normal)
    ]
    current = points.copy()
    before = float(costs(points[None], points, fields)[0])
    for step in (0.0018, 0.0008, 0.00035):
        for mode in modes:
            options = np.stack([current, current + step * mode, current - step * mode])
            options = points + np.clip(options - points, -0.004, 0.004)
            options[:, free[:, 0] == 0] = points[free[:, 0] == 0]
            current = options[np.argmin(costs(options, points, fields))]
    return current, before, float(costs(np.array([points, current]), points, fields)[1])


def qualify(probe, p, hosts, v, t, exterior=None):
    # This is the centerline qualification, with a 20 micron numerical shaft.
    # Per-station macro widths are measured volume envelopes, not fiber radii.
    r = np.full(p.shape[:2], 0.00002)
    bad, counts = check(probe, p, r, hosts, v, t)
    signed = signed_stations(probe, p, v, t)
    if exterior is not None:
        signed = exterior(p, signed)
    inside = signed[:, 1:] < -0.00005
    bad |= inside
    counts["interior_stations"] = int(inside.sum())
    return bad.any(1), counts


def fit(folder):
    from filelock import FileLock

    folder = Path(folder)
    doc, _labels, revision = read_state(folder)
    path = folder / "locks.json"
    receipt = folder / "fit-report.json"
    cameras = read_json(folder / "cameras.json")
    inputs = {
        name: [
            digest(folder / "refs" / (name + s))
            for s in ("_mask.png", "_orientation.npy", "_confidence.npy")
        ]
        for name in FIT_VIEWS
    }
    camera_hash = hashlib.sha256(
        json.dumps({n: cameras[n] for n in FIT_VIEWS}, sort_keys=True).encode()
    ).hexdigest()
    stamps = {
        "fit_implementation": {
            name: digest(Path(__file__).with_name(name + ".py"))
            for name in ("fitting", "envelopes", "projection")
        },
        "fields": inputs,
        "cameras": camera_hash,
        "geometry": digest(folder / "geometry.npz"),
    }
    if receipt.exists():
        old = read_json(receipt)
        if old.get("output_revision") == revision and old.get("inputs") == stamps:
            return old
    g = np.load(folder / "geometry.npz")
    hair, head = Mesh(g["hair_xyz"], g["hair_tri"]), Mesh(g["xyz"], g["triangles"])
    fields = [load_field(folder, n, cameras[n], hair, head) for n in FIT_VIEWS]
    v, t = head.xyz.astype(float), head.tri
    center = np.percentile(hair.xyz, [2, 98], axis=0).mean(0)
    locks = doc["locks"]
    hold_mm = float(doc.get("root_anchor_m", 0.04)) * 1000
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-clearance")
    rows = []
    totals = {}
    for k in sorted({len(lock["points_m"]) for lock in locks}):
        group = [lock for lock in locks if len(lock["points_m"]) == k]
        orig = np.array([lock["points_m"] for lock in group])
        hosts = np.array([lock["_HOST"] for lock in group])
        binds = np.array([lock["_BIND"] for lock in group])
        root_reference = rooted(v, t, hosts, binds)
        discrepancy = np.linalg.norm(orig[:, 0] - root_reference, axis=-1)
        if np.any(discrepancy > 1e-6) or np.any(abs(binds[:, 2]) > 1e-7):
            raise ValueError("Detached input root; check the decomposition binding")
        choices = [optimize(p, center, fields, hold_mm) for p in orig]
        proposed = np.array(
            [
                entry[0] if entry[2] <= entry[1] else ref
                for entry, ref in zip(choices, orig)
            ]
        )
        for factor in (1, 0.5, 0.25, 0):
            cand = orig + (proposed - orig) * factor
            if factor == 1:
                fitted = cand.copy()
                remaining = np.ones(len(group), bool)
            if not remaining.any():
                break
            active = np.flatnonzero(remaining)
            bad, _ = qualify(probe, cand[active], hosts[active], v, t)
            fitted[active] = cand[active]
            remaining[active[~bad]] = False
        bad, counts = qualify(probe, fitted, hosts, v, t)
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value
        for i, lock in enumerate(group):
            p = fitted[i]
            protected = arc(orig[i]) <= hold_mm / 1000
            if not np.array_equal(orig[i, protected], p[protected]):
                raise ValueError("Root arc changed")
            err = costs(np.array([orig[i], p]), orig[i], fields)
            rows.append(
                {
                    "lock_id": lock["lock_id"],
                    "max_offset_mm": float(
                        np.linalg.norm(p - orig[i], axis=1).max() * 1000
                    ),
                    "detached_root_mm": float(discrepancy[i] * 1000),
                    "before": float(err[0]),
                    "after": float(err[1]),
                    "collision": bool(bad[i]),
                }
            )
            lock["points_m"] = p.tolist()
    envelope = constrain(locks, center, head, probe)
    with FileLock(str(folder / "locks.edit.lock"), timeout=10):
        if read_state(folder)[2] != revision:
            raise ValueError(
                "Guides changed while fitting; rerun on the updated manifest"
            )
        atomic(path, json.dumps(doc, indent=2, allow_nan=False).encode())
        new_revision = read_state(folder)[2]
    result = {
        "inputs": stamps,
        "training_views": list(FIT_VIEWS),
        "protected_root_mm": hold_mm,
        "input_revision": revision,
        "output_revision": new_revision,
        "locks": rows,
        "clearance": totals,
        "macro_profile_clearance": envelope,
        "max_root_error_mm": max(r["detached_root_mm"] for r in rows),
        "detached_roots": sum(r["detached_root_mm"] > 0.001 for r in rows),
        "method": "bounded lateral and normal tip, arch and S-wave modes, fixed support per proposal; full LOD0 triangle segment, swept 20 micron core and signed station tests",
    }
    atomic(receipt, json.dumps(result, indent=2).encode())
    return result
