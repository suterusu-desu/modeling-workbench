"""Allocate simulation guides across every physical family before spatial interpolation."""

import numpy as np
from scipy.spatial import cKDTree


def redundant_undercoat(curves, locks, populations, excess):
    """Thin near-duplicates only against a retained shaft of the same root population."""
    keep = np.ones(len(curves), bool)
    if excess <= 0:
        return keep
    labels = np.column_stack((locks, populations))
    pairs = []
    for label in np.unique(labels, axis=0):
        ids = np.flatnonzero((labels == label).all(1))
        if len(ids) < 2:
            continue
        q = curves[ids][:, [0, curves.shape[1] // 2, -1]].reshape(len(ids), 9)
        distance, near = cKDTree(q).query(q, k=2)
        # Identical curves can tie ahead of their own index.
        neighbor = np.where(near[:, 0] != np.arange(len(ids)), near[:, 0], near[:, 1])
        dist = np.where(
            near[:, 0] != np.arange(len(ids)), distance[:, 0], distance[:, 1]
        )
        pairs.extend(zip(dist, ids, ids[neighbor]))
    protected = set()
    for _, i, j in sorted(pairs):
        if i in protected or not keep[i] or not keep[j]:
            continue
        keep[i] = False
        protected.add(j)
        excess -= 1
        if not excess:
            return keep
    raise ValueError(
        "Undercoat redundancy is insufficient for the requested LSS budget"
    )


def allocate(data, groups, budget):
    family = []
    points = []
    owners = []
    for layer, name in enumerate(groups):
        roots = data[name][:, 0]
        family.extend(
            (layer, int(lock))
            for lock in data.get(name + "_lock", np.zeros(len(roots), int))
        )
        points.extend(roots)
        owners.extend((name, i) for i in range(len(roots)))
    if not family:
        raise ValueError("Empty groom")
    _, labels = np.unique(family, axis=0, return_inverse=True)
    counts = np.bincount(labels)
    budget = min(budget, len(labels))
    number = np.minimum(counts, 3)
    if number.sum() > budget:
        raise ValueError("Guide budget cannot cover the active families")
    while number.sum() < budget:
        room = number < counts
        quotas = (budget - number.sum()) * counts / np.sum(counts[room])
        extra = np.where(
            room, np.minimum(counts - number, np.floor(quotas).astype(int)), 0
        )
        if not extra.any():
            extra[np.argmax(np.where(room, counts / (1 + number), -1))] = 1
        number += extra
    pts = np.array(points)
    selected = []
    ids = np.zeros((len(labels), 3), "u4")
    weights = np.zeros_like(ids, dtype="f4")
    for f, n in enumerate(number):
        members = np.flatnonzero(labels == f)
        p = pts[members]
        # Farthest follicles within each family; a small family can have one
        # or two distinct guides, with exactly zero weight on padding.
        picked = [int(np.argmin(np.sum((p - p.mean(0)) ** 2, axis=1)))]
        distance = np.full(len(p), np.inf)
        for _ in range(1, n):
            distance = np.minimum(distance, np.sum((p - p[picked[-1]]) ** 2, axis=1))
            distance[picked] = -1
            picked.append(int(np.argmax(distance)))
        d, near = cKDTree(p[picked]).query(p, k=min(3, n))
        d = d.reshape(len(p), -1)
        near = near.reshape(len(p), -1)
        ids[members, : near.shape[1]] = len(selected) + near
        w = 1 / np.maximum(d, 1.0e-8) ** 2
        weights[members, : near.shape[1]] = w / w.sum(1, keepdims=True)
        selected.extend(members[picked])
    bindings = {}
    start = 0
    for name in groups:
        end = start + len(data[name])
        bindings[name] = (ids[start:end], weights[start:end])
        start = end
    if np.any((weights > 0) & (labels[np.array(selected)][ids] != labels[:, None])):
        raise ValueError("Cross-family guide weight")
    return [owners[i] for i in selected], bindings


def copy_selected(data, picks, points_per_guide):
    """Preserve end points, thickness and attachment across mixed point-count layers."""
    curves = []
    radii = []
    for group, i in picks:
        curve = data[group][i]
        radius = data[group + "_radius"][i]
        if len(curve) != points_per_guide:
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
            sample = np.linspace(0, arc[-1], points_per_guide)
            curve = np.column_stack([np.interp(sample, arc, axis) for axis in curve.T])
            radius = np.interp(sample, arc, radius)
        curves.append(curve)
        radii.append(radius)
    data["Guides"] = np.asarray(curves, "f4")
    data["Guides_radius"] = np.asarray(radii, "f4")
    for suffix in ("_host", "_bind"):
        data["Guides" + suffix] = np.asarray(
            [data[group + suffix][i] for group, i in picks]
        )
