"""Independent measurements of strand length, tortuosity and capillary packet spread."""

import argparse
from pathlib import Path

import numpy as np

from ..strand_lss import json_file
from ..trials import fingerprint


def quantiles(values):
    return np.percentile(values, [10, 50, 90]).round(4).tolist() if len(values) else []


def station(paths, arc, t):
    distance = t * arc[:, -1:]
    k = np.minimum((arc <= distance).sum(1) - 1, paths.shape[1] - 2)
    k = np.maximum(0, k)
    row = np.arange(len(k))
    segment = paths[row, k + 1] - paths[row, k]
    ds = arc[row, k + 1] - arc[row, k]
    position = (
        paths[row, k]
        + segment * ((distance[:, 0] - arc[row, k]) / np.maximum(ds, 1e-12))[:, None]
    )
    return position, segment / np.maximum(ds[:, None], 1e-12)


def section_at(paths, arc, t):
    points, tangents = station(paths, arc, t)
    centre = np.median(points, axis=0)
    direction = tangents.mean(0)
    if np.linalg.norm(direction) < 1e-6:
        return None
    direction /= np.linalg.norm(direction)
    distance = (paths - centre) @ direction
    crosses = (distance[:, :-1] <= 0) & (distance[:, 1:] >= 0)
    rows = np.where(crosses.any(1))[0]
    if len(rows) < 4:
        return None
    # A curved shaft can cross several times. Use the crossing nearest the
    # intended arc station, never a remote return pass near the silhouette.
    midarc = (arc[rows, :-1] + arc[rows, 1:]) / (2 * arc[rows, -1:])
    j = np.argmin(np.where(crosses[rows], abs(midarc - t), np.inf), axis=1)
    offset = distance[rows, j]
    u = -offset / np.maximum(distance[rows, j + 1] - offset, 1e-12)
    hit = paths[rows, j] + u[:, None] * (paths[rows, j + 1] - paths[rows, j])
    axes = np.linalg.eigh(np.cov((hit - centre).T))[1][:, ::-1]
    width, depth = np.ptp(
        np.percentile((hit - centre) @ axes[:, :2], [5, 95], axis=0), axis=0
    )
    spread = np.linalg.norm(points - centre, axis=1)
    return (
        1000 * width,
        1000 * depth,
        1000 * np.median(spread),
        len(rows) / len(paths),
    )


def measure(paths, locks, babies):
    delta = np.diff(paths, axis=1)
    arc = np.c_[np.zeros(len(paths)), np.cumsum(np.linalg.norm(delta, axis=2), axis=1)]
    length = arc[:, -1]
    tort = length / np.maximum(np.linalg.norm(paths[:, -1] - paths[:, 0], axis=1), 1e-9)
    by_family = {}
    order = np.argsort(locks, kind="stable")
    families = np.split(order, np.flatnonzero(np.diff(locks[order])) + 1)
    for fraction in (0.15, 0.20, 0.30, 0.5, 0.75, 0.90):
        values = []
        for ids in families:
            ids = ids[~babies[ids]]
            if len(ids) >= 4:
                record = section_at(paths[ids], arc[ids], fraction)
                if record is not None:
                    values.append(record)
        if values:
            q = np.array(values).T
            by_family[str(fraction)] = {
                "families": len(values),
                "width_5_95_mm": quantiles(q[0]),
                "thickness_5_95_mm": quantiles(q[1]),
                "equal_arc_median_radius_mm": quantiles(q[2]),
                "crossing_fraction": quantiles(q[3]),
            }
    return {
        "strands": len(paths),
        "tagged_babies": int(babies.sum()),
        "length_cm": quantiles(length * 100),
        "tortuosity": quantiles(tort),
        "non_baby_length_cm": quantiles(length[~babies] * 100),
        "non_baby_tortuosity": quantiles(tort[~babies]),
        "by_family": by_family,
    }


def audit(path, groups, output):
    report = {
        "source_sha256": fingerprint(path),
        "quantiles": ["p10", "median", "p90"],
        "width_definition": "5th to 95th percentile along both in-plane principal axes at a fixed 3D cross section. Equal-arc radii include axial stagger. Baby fibres are counted separately when tagged.",
    }
    with np.load(path) as data:
        for group in groups:
            paths = data[group]
            baby = data.get(group + "_baby", np.zeros(len(paths), bool)).astype(bool)
            report[group] = measure(paths, data[group + "_lock"], baby)
    json_file(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bound", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("groups", nargs="+")
    args = parser.parse_args()
    audit(args.bound, args.groups, args.output)


if __name__ == "__main__":
    main()
