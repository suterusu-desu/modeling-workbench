"""Expand independently rooted 3D guides into wet packets on native scalp triangles.

Coordinates, shaft radii, and section axes are in metres. Guide geometry owns the
haircut and its lift. This module owns follicle placement, shaft populations, and
the packing of individual round hairs across each guide's transverse section.
"""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

LAYERS = ("BaseNape", "MidParietal", "CrownCanopy", "OuterWisps")
LAYER_FRACTIONS = (0.18, 0.30, 0.45, 0.07)
BABY_BAND = (-0.002, 0.006)


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def gather(s):
    """Measured along the guide from its attached end. Never pinch the follicle."""
    s = np.asarray(s)
    return 0.88 * (-np.expm1(-np.square(s / 0.09))) + 0.09 * _smooth(s)


def _apportion(total, weights, capacity=None):
    """Largest remainder with optional integral capacity, preserving the total."""
    w = np.asarray(weights, dtype=float)
    cap = np.full(w.shape, total, dtype=int) if capacity is None else capacity
    count = np.zeros(len(w), dtype=int)
    while (left := total - count.sum()) > 0:
        available = (count < cap) & (w > 0)
        if not available.any():
            raise ValueError(
                "Requested hair population exceeds available scalp support"
            )
        p = np.where(available, w, 0)
        quota = left * (p / p.sum())
        increment = np.minimum(np.floor(quota).astype(int), cap - count)
        count += increment
        rest = total - count.sum()
        candidates = np.flatnonzero(available & (count < cap))
        order = candidates[np.argsort(-(quota - increment)[candidates], kind="stable")]
        count[order[:rest]] += 1
    return count


def _resample(curve, knots):
    arclength = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    if arclength[-1] < 1e-5:
        raise ValueError("A guide must have a measurable free length")
    return np.column_stack(
        [np.interp(np.linspace(0, arclength[-1], knots), arclength, c) for c in curve.T]
    )


def frames(curve, root_normal):
    """Rotation-minimizing transverse axes. The second axis faces out at birth."""
    t = _unit(np.gradient(curve, axis=0))
    u = np.empty_like(t)
    first = np.cross(root_normal, t[0])
    if np.linalg.norm(first) < 1e-7:
        first = np.cross(np.eye(3)[np.argmin(np.abs(t[0]))], t[0])
    u[0] = _unit(first)
    for j in range(1, len(t)):
        a, b = t[j - 1], t[j]
        axis = np.cross(a, b)
        dp = np.clip(a @ b, -1.0, 1.0)
        if dp < -0.99:
            raise ValueError("A guide reverses between adjacent arclength stations")
        v = u[j - 1]
        rotated = v + np.cross(axis, v) + np.cross(axis, np.cross(axis, v)) / (1.0 + dp)
        u[j] = _unit(rotated - (rotated @ b) * b)
    return t, u, np.cross(t, u)


def _support(scalp, guide_roots, guide_normals):
    """A soft nearest-guide partition integrates true native triangle area.

    Neighbouring funnels overlap at birth. Roots are chosen from triangles and
    barycentrics independently of the capillary disk they will later occupy.
    """
    ids = scalp.eligible
    n = len(guide_roots)
    tree = cKDTree(guide_roots)
    distance, owner = tree.query(scalp.centroids[ids], k=min(8, n))
    pitch = np.clip(tree.query(guide_roots, k=min(5, n))[0][:, -1] * 0.31, 0.002, 0.006)
    alignment = (scalp.head.normal[ids, None] * guide_normals[owner]).sum(-1)
    logits = -0.5 * np.square(distance / pitch[owner]) + 3.0 * (alignment - 1.0)
    alpha = np.exp(logits - logits.max(axis=1, keepdims=True))
    alpha /= alpha.sum(axis=1, keepdims=True)
    matrix = csr_matrix(
        (
            (scalp.weights[ids, None] * alpha).ravel(),
            (owner.ravel(), np.broadcast_to(ids[:, None], owner.shape).ravel()),
        ),
        shape=(n, len(scalp.weights)),
    )
    if (np.diff(matrix.indptr) == 0).any():
        raise ValueError("A guide has no actual native scalp triangle support")
    signed = scalp.signed[scalp.head.tri]
    potential = (signed.max(1) > BABY_BAND[0]) & (signed.min(1) < BABY_BAND[1])
    baby_mass = potential * np.exp(-0.5 * ((signed.mean(1) - 0.0015) / 0.0035) ** 2)
    return matrix, baby_mass


def _roots(scalp, ids, weights, count, rng, baby=False):
    if count == 0:
        return np.empty(0, dtype=int), np.empty((0, 3)), np.empty(0)
    if weights.sum() <= 0:
        raise ValueError("Required follicle population has zero native support")
    probability = weights / weights.sum()
    accepted, parts = 0, []
    for _ in range(80):
        n = max(20, 2 * (count - accepted))
        host = rng.choice(ids, n, p=probability)
        u, v = np.sqrt(rng.random(n)), rng.random(n)
        bary = np.column_stack([1.0 - u, u * (1.0 - v), u * v])
        dist = np.einsum("ij,ij->i", scalp.signed[scalp.head.tri[host]], bary)
        if baby:
            valid = (dist >= BABY_BAND[0]) & (dist <= BABY_BAND[1])
        else:
            density = _smooth((dist + 0.0035) / 0.0035) * (
                0.13 + 0.87 * _smooth((dist + 0.002) / 0.01)
            )
            valid = rng.random(n) < density
        parts.append((host[valid], bary[valid], dist[valid]))
        accepted += valid.sum()
        if accepted >= count:
            return tuple(np.concatenate(x)[:count] for x in zip(*parts))
    raise ValueError("Native follicle sampler exhausted its supported perimeter")


def _packed_lanes(offset, width, depth, rng):
    """Pack round shafts in a physical ellipse, then match lanes to follicles.

    Stretching a unit-disk spiral compresses its neighbours on the thin axis.
    An isotropic triangular lattice inside an ellipse retains real transverse
    inter-shaft spacing. Rotating the lattice per lock avoids aligned rows.
    """
    n = len(offset)
    axes = np.array([width, depth]) / 2
    spacing = np.sqrt(np.pi * np.prod(axes) / (n * np.sqrt(3) / 2))
    span = int(np.ceil(max(axes) / (spacing * 0.82))) + 3
    a, b = np.meshgrid(np.arange(-span, span + 1), np.arange(-span, span + 1))
    sites = spacing * np.column_stack(
        [(a + (b % 2) / 2).ravel(), (b * np.sqrt(3) / 2).ravel()]
    )
    phi = rng.uniform(0, np.pi / 3)
    sites = sites @ [[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]]
    sites += rng.uniform(-0.025, 0.025, sites.shape) * spacing
    radial = np.linalg.norm(sites / axes, axis=1)
    keep = np.argsort(radial)[:n]
    sites = sites[keep] / max(1, radial[keep[-1]])
    disk = sites / axes
    root = offset - np.median(offset, axis=0)
    root /= np.maximum(np.percentile(np.abs(root), 85, axis=0), 0.001)
    _, lane = linear_sum_assignment(cdist(root, disk, metric="sqeuclidean"))
    return sites[lane]


def _family(curve, root_normal, roots, normals, width, depth, rng):
    """Gather across a transported lens, preserving individually seated roots."""
    count, knots = len(roots), len(curve)
    t, u, v = frames(curve, root_normal)
    s = np.linspace(0, 1, knots)
    q = gather(s)
    delta = roots - curve[0]
    root_xy = np.column_stack([delta @ u[0], delta @ v[0]])
    lane = _packed_lanes(root_xy, width, depth, rng)
    taper = 1.0 - 0.965 * _smooth((s - 0.62) / 0.38)
    # By the main shaft, transverse coordinates are bounded by the liquid packet.
    # This removes long-radius outliers even when its follicle territory is wide.
    confine = _smooth((s - 0.11) / 0.13)
    free_fraction = (1.0 - q) * (1.0 - confine)
    xy = root_xy[:, None, :] * free_fraction[None, :, None]
    xy += lane[:, None, :] * ((1.0 - free_fraction) * taper)[None, :, None]
    # Longitudinal follicle offsets correspond to different starting stations.
    # Removing them as rapidly as *transverse* spread can reverse the shaft of
    # a root born farther along the lock. Ease away that phase independently.
    axial_fraction = 1.0 - _smooth((s - 0.025) / 0.34)
    tangential = (delta @ t[0])[:, None] * axial_fraction
    # Tip heights vary without changing the transverse footprint or adding sharp hooks.
    stagger = (
        rng.uniform(-0.021, 0.021, count)
        * np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()
    )
    tangential += stagger[:, None] * _smooth((s - 0.55) / 0.45)
    strands = curve + xy[:, :, :1] * u + xy[:, :, 1:] * v + tangential[:, :, None] * t
    # Each root emerges along its own scalp tangent, at the guide's anatomical lift.
    h = np.clip(t[0] @ root_normal, 0.12, 0.98)
    along = _unit(t[0] - (normals @ t[0])[:, None] * normals)
    birth_tangent = along * np.sqrt(1.0 - h * h) + normals * h
    length = np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()
    travel = s * length
    birth = roots[:, None, :] + travel[None, :, None] * birth_tangent[:, None, :]
    birth_mix = 1.0 - _smooth((travel - 0.003) / 0.009)
    return (strands + (birth - strands) * birth_mix[None, :, None]), (t, u, v)


def _babies(curve, root_normal, roots, normals, rng):
    """Short transition fibres follow a single shallow, outward-opening arc."""
    tangent = _unit(curve[1] - curve[0])
    across = _unit(tangent - (normals @ tangent)[:, None] * normals)
    length = rng.uniform(0.009, 0.028, len(roots))
    s = np.linspace(0, 1, len(curve))[None, :]
    outward = 0.19 * s + 0.04 * s * s
    return roots[:, None] + length[:, None, None] * (
        across[:, None] * s[..., None] + normals[:, None] * outward[..., None]
    )


def _trim_before_contact(points, contacts):
    """Finish a short perimeter hair before the first obstructing native face."""
    rows = np.flatnonzero(contacts.any(1))
    if not len(rows):
        return 0
    knots = points.shape[1]
    # Preserve the original single arc, stopping half a station before contact.
    endpoint = np.maximum(0.45, contacts[rows].argmax(1) - 0.5)
    stations = endpoint[:, None] * np.linspace(0, 1, knots)
    index = stations.astype(int)
    fraction = (stations - index)[:, :, None]
    p = points[rows]
    rid = np.arange(len(rows))[:, None]
    points[rows] = p[rid, index] + fraction * (p[rid, index + 1] - p[rid, index])
    return len(rows)


def _seat_roots(points, radius, normals):
    """Provide the normal component required to clear each finite follicle seat."""
    first = points[:, 1] - points[:, 0]
    minimum_cos = 0.035 + radius / 0.0005
    lift = np.maximum(
        0, minimum_cos * np.linalg.norm(first, axis=1) - np.sum(first * normals, axis=1)
    )
    points[:, 1] += lift[:, None] * normals
    points[:, 2] += 0.40 * lift[:, None] * normals


def _section(points, curve, basis, station):
    """Intersect individual segments with a common physical transverse plane."""
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    distance = station * lengths[-1]
    j = min(
        len(curve) - 2, max(0, np.searchsorted(lengths, distance, side="right") - 1)
    )
    between = (distance - lengths[j]) / max(lengths[j + 1] - lengths[j], 1e-12)
    sample = j + between
    center = (1 - between) * curve[j] + between * curve[j + 1]
    t, u, _ = (_unit((1 - between) * axis[j] + between * axis[j + 1]) for axis in basis)
    u = _unit(u - (t @ u) * t)
    v = np.cross(t, u)
    offset = points - center
    z = offset @ t
    crossings = (z[:, :-1] <= 0) & (z[:, 1:] >= 0)
    valid = crossings.any(1)
    if not valid.any():
        return [0.0, 0.0]
    j = np.where(
        crossings, np.abs(np.arange(len(curve) - 1) - sample + 0.5), 2 * len(curve)
    ).argmin(1)
    i = np.where(valid)[0]
    j = j[valid]
    alpha = np.clip(-z[i, j] / np.maximum(z[i, j + 1] - z[i, j], 1e-12), 0, 1)
    intersection = offset[i, j] + alpha[:, None] * (points[i, j + 1] - points[i, j])
    xy = np.column_stack([intersection @ u, intersection @ v])
    return (1000.0 * np.ptp(xy, axis=0)).tolist()


def _percentiles(data):
    return dict(
        zip(("p10", "median", "p90"), np.percentile(data, [10, 50, 90]).tolist())
    )


def synthesize(scalp, uv, guides, *, count=84000, knots=24, seed=33742):
    """Author native bound-LSS arrays from real scalp and editable layered XYZ guides."""
    curves = np.asarray(guides["meso"], dtype=float)
    normal = _unit(np.asarray(guides["root_normal"], dtype=float))
    layer, macro = (np.asarray(guides[key], dtype=int) for key in ("layer", "parent"))
    if set(layer) != set(range(4)) or count < 4 * len(layer) or knots < 12:
        raise ValueError(
            "All four anatomical layers, enough follicles, and at least twelve knots are required"
        )
    rng = np.random.default_rng(seed)
    support, baby_support = _support(scalp, curves[:, 0], normal)
    area = np.asarray(support.sum(axis=1)).ravel()
    perimeter = np.asarray(support @ baby_support).ravel()
    layer_total = _apportion(count, LAYER_FRACTIONS)
    n, babies = np.zeros(len(layer), dtype=int), np.zeros(len(layer), dtype=int)
    for i, total in enumerate(layer_total):
        family = np.flatnonzero(layer == i)
        weight = np.clip((area[family] / np.median(area[family])) ** 0.18, 0.88, 1.12)
        n[family] = _apportion(total, weight)
    permitted = (perimeter > max(perimeter.max() * 1e-3, 1e-15)) & (layer < 3)
    babies[:] = _apportion(
        round(count * 0.065),
        np.where(permitted, perimeter, 0),
        np.maximum(0, (0.70 * n).astype(int)),
    )
    # A perimeter baby is additional to its mature sub-lock. Taking it out
    # of that same sub-lock would leave the anatomical hairline wet packets sparse.
    for i, total in enumerate(layer_total):
        family = np.flatnonzero(layer == i)
        target = int(total - babies[family].sum())
        lower = min(round(0.72 * count / len(layer)), target // len(family))
        upper = max(
            round(1.20 * count / len(layer)), int(np.ceil(target / len(family)))
        )
        weight = np.clip((area[family] / np.median(area[family])) ** 0.18, 0.88, 1.12)
        long = lower + _apportion(
            target - lower * len(family), weight, np.full(len(family), upper - lower)
        )
        n[family] = long + babies[family]
    groups = {name: {} for name in LAYERS}
    families = []
    stations = (0.15, 0.20, 0.30, 0.50, 0.75, 0.90)
    for f, total in enumerate(n):
        g = groups[LAYERS[layer[f]]]
        sl = slice(support.indptr[f], support.indptr[f + 1])
        ids, weights = support.indices[sl], support.data[sl]
        grown = total - babies[f]
        a = _roots(scalp, ids, weights, grown, rng)
        b = _roots(scalp, ids, weights * baby_support[ids], babies[f], rng, baby=True)
        host, bary, dist = (np.concatenate(pair) for pair in zip(a, b))
        roots = np.einsum("fi,fij->fj", bary, scalp.head.xyz[scalp.head.tri[host]])
        uv_root = np.einsum("fi,fij->fj", bary, uv[host])
        curve = _resample(curves[f], knots)
        pop = np.where(np.arange(total) >= grown, 0, 1 if layer[f] == 3 else 2).astype(
            "u1"
        )
        limits = np.array([[16, 24], [24, 38], [42, 58]])[pop]
        shaft = rng.uniform(limits[:, 0], limits[:, 1]) * 1e-6
        width, depth = rng.uniform(1.65, 3.45) * 0.001, rng.uniform(0.65, 1.18) * 0.001
        # Reserve material area for the real circular shafts at the capture station.
        shaft_area = np.pi * np.square(shaft[:grown] * (1 - 0.94 * 0.25**1.7)).sum()
        occupied = shaft_area / (np.pi * width * depth / 4)
        enlargement = np.sqrt(max(1.0, occupied / 0.78))
        depth = min(0.0012, depth * enlargement)
        width = min(0.0035, max(width, 4 * shaft_area / (0.78 * np.pi * depth)))
        points, basis = _family(
            curve,
            normal[f],
            roots[:grown],
            scalp.head.normal[host[:grown]],
            width,
            depth,
            rng,
        )
        sections = [_section(points, curve, basis, station) for station in stations]
        families.append(
            {
                "family": f,
                "macro": int(macro[f]),
                "layer": LAYERS[layer[f]],
                "terminal_or_wisp": int(grown),
                "babies": int(babies[f]),
                "design_axis_mm": [1000 * width, 1000 * depth],
                "measured_section_mm": sections,
            }
        )
        if babies[f]:
            short = _babies(
                curve, normal[f], roots[grown:], scalp.head.normal[host[grown:]], rng
            )
            points = np.concatenate([points, short])
        _seat_roots(points, shaft, scalp.head.normal[host])
        s = np.linspace(0, 1, knots)
        radii = shaft[:, None] * (1.0 - 0.94 * s**1.7)
        values = {
            "": points.astype("f4"),
            "_radius": radii.astype("f4"),
            "_host": host.astype("u4"),
            "_bind": np.column_stack([bary[:, 1:], np.zeros(total)]).astype("f4"),
            "_uv": uv_root.astype("f4"),
            "_lock": np.full(total, f, "i4"),
            "_macro": np.full(total, macro[f], "i4"),
            "_optical": np.zeros(total, "u1"),
            "_pop": pop,
            "_baby": pop == 0,
            "_distance": dist.astype("f4"),
        }
        for k, value in values.items():
            g.setdefault(k, []).append(value)
    data = {
        name + suffix: np.concatenate(arrays)
        for name, group in groups.items()
        for suffix, arrays in group.items()
    }
    root_xyz = np.concatenate([data[name][:, 0] for name in LAYERS])
    tree = cKDTree(root_xyz)
    root_spacing = tree.query(root_xyz, k=2)[0][:, 1] * 1000.0
    area_sum = scalp.weights.sum()
    centroid_gap = tree.query(scalp.centroids[scalp.eligible])[0]
    layers = {}
    for name in LAYERS:
        p = data[name][~data[name + "_baby"]]
        lengths = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)
        straight = np.linalg.norm(p[:, -1] - p[:, 0], axis=1)
        layers[name] = {
            "all": len(data[name]),
            "long": len(p),
            "baby": len(data[name]) - len(p),
            "long_length_cm": _percentiles(lengths * 100),
            "long_tortuosity": _percentiles(lengths / straight),
        }
    observed = np.asarray([f["measured_section_mm"] for f in families])
    report = {
        "schema": "workbench.capillary-fibres/1",
        "strand_count": count,
        "macro_count": len(np.unique(macro)),
        "packet_count": len(layer),
        "baby_count": int(babies.sum()),
        "baby_region_signed_distance_m": list(BABY_BAND),
        "outer_wisp_count": int(layer_total[3]),
        "terminal_count": int(count - layer_total[3] - babies.sum()),
        "per_family_total": _percentiles(n),
        "per_family_long": _percentiles(n - babies),
        "per_family_long_range": [int((n - babies).min()), int((n - babies).max())],
        "families_with_120_to_200_long_shafts": int(
            np.sum((n - babies >= 120) & (n - babies <= 200))
        ),
        "native_scalp_area_cm2": float(area_sum * 10_000),
        "follicles_per_cm2": float(count / (area_sum * 10_000)),
        "scalp_triangle_area_with_follicle_within_2mm": float(
            scalp.weights[scalp.eligible][centroid_gap <= 0.002].sum() / area_sum
        ),
        "surface_follicle_nearest_neighbor_mm": _percentiles(root_spacing),
        "root_coordinate_duplicates": int(np.count_nonzero(root_spacing <= 1e-6)),
        "gather_at_s": {str(s): float(gather(s)) for s in (0, 0.15, 0.20, 0.50, 1)},
        "sections": {
            "method": "Transverse centerline plane, full min-max span of actual shaft centres; geometric radii excluded.",
            "stations": list(stations),
            "width_mm": [_percentiles(a) for a in observed[:, :, 0].T],
            "thickness_mm": [_percentiles(a) for a in observed[:, :, 1].T],
        },
        "layers": layers,
        "families": families,
    }
    return data, report


def author(root, guide_file=None, *, count=84000, knots=24, seed=33742):
    """Write authored.npz and physically measured synthesis.json beside case.json."""
    import tempfile

    from ..strand_clearance import Probe
    from ..strand_lss import json_file
    from .scalp import Scalp
    from .volume import head_mesh

    root = Path(root)
    cfg = json.loads((root / "case.json").read_text(encoding="utf-8-sig"))
    head, uv = head_mesh(cfg)
    scalp = Scalp(head, cfg["perimeter_m"], cfg["part_m"])
    with np.load(guide_file or root / "layer-guides.npz", allow_pickle=False) as g:
        data, report = synthesize(scalp, uv, g, count=count, knots=knots, seed=seed)
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    trimmed = {}
    for name in LAYERS:
        idx = np.flatnonzero(data[name + "_baby"])
        if len(idx):
            p = data[name][idx]
            blocked = probe.query(head.xyz, head.tri, p, data[name + "_radius"][idx])
            trimmed[name] = _trim_before_contact(p, blocked)
            data[name][idx] = p
    report["perimeter_hairs_shortened_at_native_obstruction"] = trimmed
    temp = root / "authored.tmp.npz"
    np.savez_compressed(temp, **data)
    temp.replace(root / "authored.npz")
    json_file(root / "synthesis.json", report)
    return report
