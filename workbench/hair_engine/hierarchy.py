"""Grow a full-head undercoat, forked wet canopy and loose strands in one metric volume."""

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from ..strand_binding import unit
from ..strand_lss import json_file
from ..trials import fingerprint
from .heat import distribution, smooth
from .registration import clay_arrays, read
from .scalp import FlowVolume, Scalp
from .surface import Surface
from .volume import head_mesh, sources

LAYERS = ("Undercoat", "DampRibbons", "Heroes")


def clump_factor(s, strength):
    """Continuously independent at the follicle and concentrated distally."""
    return np.asarray(strength)[..., None] * (1 - (1 - np.clip(s, 0, 1)) ** 2.25)


def recess_sublocks(volume, curves, parents, s):
    """Keep ridge families on the clay, carry neighbouring forks through its depth."""
    radial = unit(curves - volume.center)
    relief = volume.sample(volume.relief, radial)
    shoulder = (s >= 0.32) & (s <= 0.78)
    ridge = np.median(relief[:, shoulder], axis=1)
    recess = np.zeros(len(curves))
    for family in np.unique(parents):
        members = np.flatnonzero(parents == family)
        sorted_ids = members[np.argsort(ridge[members], kind="stable")]
        recess[sorted_ids] = 0.009 * np.linspace(1, 0, len(members)) ** 1.4
    capacity = np.maximum(
        0,
        np.linalg.norm(curves - volume.center, axis=-1)
        - volume.sample(volume.skin, radial)
        - 0.0015,
    )
    offset = np.minimum(0.7 * capacity, recess[:, None]) * smooth(s / 0.28)
    return curves - radial * offset[..., None]


def spaced(points, n):
    """Farthest-point initialization of a Voronoi partition followed by two Lloyd steps."""
    if not 0 < n <= len(points):
        raise ValueError(
            "The requested number of families exceeds the available follicle sites"
        )
    ids = [int(np.argmin(np.linalg.norm(points - points.mean(0), axis=1)))]
    dist = np.full(len(points), np.inf)
    for _ in range(1, n):
        dist = np.minimum(dist, ((points - points[ids[-1]]) ** 2).sum(1))
        ids.append(int(np.argmax(dist)))
    centers = points[ids]
    for _ in range(2):
        labels = cKDTree(centers).query(points)[1]
        centers = np.vstack([points[labels == i].mean(0) for i in range(n)])
    return np.asarray(cKDTree(points).query(centers)[1])


def families(roots, bank, nmacro=76, nmeso=510):
    # Part sides are distinct flow basins even when their roots are close.
    macro = np.empty(len(roots), int)
    starts, children = [], []
    nfirst = int(np.rint((bank == 0).mean() * nmacro))
    if (
        set(np.unique(bank)) != {0, 1}
        or nmacro < 2
        or nmeso < 3 * nmacro
        or nmeso > len(roots)
    ):
        raise ValueError(
            "Both part banks and at least three sublocks per macro family are required"
        )
    nfirst = min(max(nfirst, 1), nmacro - 1)
    offset = 0
    for side, n in ((0, nfirst), (1, nmacro - nfirst)):
        owners = np.flatnonzero(bank == side)
        step = 3 if len(owners[::3]) >= n else 1
        selected = owners[spaced(roots[owners][::step], n) * step]
        macro[owners] = offset + cKDTree(roots[selected]).query(roots[owners])[1]
        starts.extend(selected)
        offset += n
    meso = np.empty_like(macro)
    counts = np.bincount(macro)
    quotas = np.maximum(3, nmeso * counts / counts.sum())
    n = np.floor(quotas).astype(int)
    n = np.minimum(n, counts)
    if (counts < 3).any():
        raise ValueError("A macro family has fewer than three distinct follicle sites")
    while n.sum() > nmeso:
        n[np.argmax(np.where(n > 3, n - quotas, -np.inf))] -= 1
    while n.sum() < nmeso:
        eligible = np.flatnonzero(n < counts)
        rank = eligible[np.argsort((quotas - n)[eligible], kind="stable")[::-1]]
        n[rank[: nmeso - n.sum()]] += 1
    for i, number in enumerate(n):
        subset = np.flatnonzero(macro == i)
        seeds = subset[spaced(roots[subset], number)]
        meso[subset] = len(children) + cKDTree(roots[seeds]).query(roots[subset])[1]
        children.extend(seeds)
    return np.array(starts), np.array(children), macro, meso


def sampled_rows(paths, fraction):
    k = paths.shape[1]
    u = np.clip(fraction, 0, 1) * (k - 1)
    j = np.minimum(u.astype(int), k - 2)
    t = (u - j)[..., None]
    row = np.arange(len(paths))[:, None]
    return paths[row, j] * (1 - t) + paths[row, j + 1] * t


def stream(volume, roots, lengths, depth, s):
    """Follow the 3D clay while continuously emerging from the native seated root."""
    dirs, used = volume.trace(roots, lengths)
    # Emit from each actual follicle to the local shell shoulder before the
    # long lateral sweep. Advecting across the crown throughout emergence
    # systematically loses the lifted part even with a correctly fitted shell.
    timing = s * (0.18 + 0.82 * smooth(s / 0.27))
    f = used[:, None] / (dirs.shape[1] - 1) * timing
    d = unit(sampled_rows(dirs, f))
    ro = volume.sample(volume.radius, d)
    rs = volume.sample(volume.skin, d)
    # Use skin depth only for the inner bed. At ears, a missing shell on a ray
    # should never get replaced with a solid helmet over the pinna.
    space = np.maximum(ro - rs, 0.001)
    outer = ro - depth[:, None] * np.minimum(space * 0.74, 0.018)
    root_radius = np.linalg.norm(roots - volume.center, axis=1)[:, None]
    emerge = smooth(s / 0.17)
    radius = rs + (outer - rs) * emerge + (root_radius - rs[:, :1]) * (1 - emerge)
    radius = gaussian_filter1d(radius, 0.86, axis=1, mode="nearest")
    path = volume.center + d * radius[..., None]
    path[:, 0] = roots
    return path


def basis(curves, center):
    from .ribbon import frames

    frame = [frames(c, unit(c - center)) for c in curves]
    return tuple(np.stack(x) for x in zip(*frame))


def hooks(s, bend, tail):
    """Two cubic bends with independent handedness; no periodic crimp."""
    start = 0.63
    t = np.clip((s - start) / (1 - start), 0, 1)
    return bend[:, None] * 3 * (1 - t) * t**2 + tail[:, None] * t**3


def branch_geometry(curves, parent, volume, rng, s):
    m = len(curves)
    length = np.linalg.norm(np.diff(curves, axis=1), axis=2).sum(1)
    side, up = basis(curves, volume.center)
    fork = rng.uniform(0.34, 0.69, m)
    span = rng.uniform(0.13, 0.24, m)
    u = np.clip((s - fork[:, None]) / span[:, None] + 0.5, 0, 1)
    angle = rng.uniform(20.0, 50.0, m) * rng.choice([-1, 1], m)
    offset = np.tan(np.deg2rad(angle)) * length * span / 1.5
    lateral = offset[:, None] * (smooth(u) - 0.45 * smooth((s - 0.72) / 0.28))
    hook = rng.uniform(0.006, 0.022, m) * rng.choice([-1, 1], m)
    lateral += hooks(s, -hook, hook * rng.uniform(0.05, 0.90, m))
    depth = rng.uniform(-0.0036, 0.0036, m)[:, None] * smooth(u) + hooks(
        s, rng.uniform(-0.005, 0.004, m), rng.uniform(-0.004, 0.002, m)
    )
    # Each sub-lock borrows its own macro direction only through its middle.
    # Both the origin and the forked tip remain proper 3D surface trajectories.
    gather = 0.52 * smooth(s / 0.36) * (1 - smooth((s - 0.48) / 0.43))
    path = curves + gather[None, :, None] * (parent - curves)
    path += lateral[..., None] * side + depth[..., None] * up
    return path, angle


def radial_limit(points, volume, clearance, s):
    points = volume.collar(points, np.maximum(0.0014, clearance), s)
    d = unit(points - volume.center)
    r = np.linalg.norm(points - volume.center, axis=2)
    upper = volume.sample(volume.radius, d) + clearance
    lower = volume.sample(volume.skin, d) + 0.00075
    # Explicit native pinna shafts are subsequently checked and corrected in
    # every pose, including concave regions which have no single radial depth.
    r += (np.clip(r, np.minimum(lower, upper), upper) - r) * smooth(s / 0.17)
    return volume.center + r[..., None] * d


def canopy_paths(volume, child_roots, paths, rng, s):
    """Bidirectional 3D streamlines keep the crown lift and hanging hem occupied."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    directions = volume.directions
    points = volume.center + directions * volume.radius[..., None]
    n_az = directions.shape[0]
    # Locate the physical perimeter of the fitted volume. Stagger terminal
    # samples inward from the shell edge, retaining shorter secondary locks.
    edge = directions.shape[1] - 1 - np.argmax(volume.support[:, ::-1], axis=1)
    perimeter = points[np.arange(n_az), edge]
    available = np.flatnonzero(perimeter[:, 2] < volume.center[2] + 0.018)
    count = min(len(child_roots) // 2, len(available))
    a = available[np.linspace(0, len(available), count, endpoint=False).astype(int)]
    j = np.maximum(1, edge[a] - rng.integers(0, 10, count))
    tips = directions[a, j]
    # Uniform-area crown stations seat the lifted forelock over the part; the
    # true scalp-root inlet is assigned only after backtracing on the clay.
    eligible = points[
        volume.support & (points[..., 2] > np.percentile(points[volume.support, 2], 66))
    ]
    stations = eligible[spaced(eligible[::3], len(child_roots) // 3) * 3]
    anchors = np.vstack((tips, unit(stations - volume.center)))
    anchor_pos = (
        volume.center + anchors * volume.sample(volume.radius, anchors)[:, None]
    )
    rearward, used = volume.trace(
        anchor_pos, -rng.uniform(0.037, 0.101, len(anchors)), steps=45
    )
    rev = unit(sampled_rows(rearward, used[:, None] / 44 * np.linspace(0, 1, 24)))[
        :, ::-1
    ]
    fs, fu = volume.trace(
        anchor_pos[count:], rng.uniform(0.045, 0.119, len(stations)), steps=45
    )
    fwd = unit(sampled_rows(fs, fu[:, None] / 44 * np.linspace(0, 1, 24)))
    tracks = [*rev[:count], *np.concatenate((rev[count:], fwd[:, 1:]), axis=1)]
    starts = rev[:, 0]
    root_d = unit(child_roots - volume.center)
    dist = cdist(starts, root_d)
    rows, matched = linear_sum_assignment(dist)
    for k, idx in zip(rows, matched, strict=True):
        dirs = tracks[k]
        crest = (
            volume.center
            + dirs
            * (volume.sample(volume.radius, dirs) - rng.uniform(0.0004, 0.0018))[
                :, None
            ]
        )
        # Smoothly emerge from a surface follicle. An intermediate point follows
        # the same scalp meridian so a chord cannot cut through the cranium.
        root = child_roots[idx]
        rd = root_d[idx]
        mid = unit(0.52 * rd + 0.48 * dirs[0])
        rskin = volume.sample(volume.skin, mid)
        rshell = volume.sample(volume.radius, mid)
        midp = volume.center + mid * max(rskin + 0.001, 0.47 * rskin + 0.53 * rshell)
        track = np.vstack((root, midp, crest))
        arc = np.r_[0, np.linalg.norm(np.diff(track, axis=0), axis=1).cumsum()]
        paths[idx] = np.column_stack(
            [np.interp(s * arc[-1], arc, axis) for axis in track.T]
        )
    return matched


def perimeter_bed(scalp, volume, uv, root_map, rng, count, s):
    """Short, scalp-hugging filaments overlap across the whole follicular transition."""
    pool = []
    while sum(len(q[0]) for q in pool) < count:
        sample = scalp.sample(rng, max(count, 2048))
        d = sample[2]
        keep = (d < 0.018) & (
            rng.random(len(d)) < 0.22 + 0.78 * np.exp(-(((d - 0.004) / 0.006) ** 2))
        )
        pool.append(tuple(q[keep] for q in sample))
    host, b, edge, root = (np.concatenate(q)[:count] for q in zip(*pool))
    mesh = scalp.head
    n = mesh.normal[host]
    # Tangential direction along the anatomical hairline, signed by native flow.
    faces = mesh.xyz[mesh.tri[host]]
    distances = scalp.signed[mesh.tri[host]]
    e1, e2 = faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]
    grad = (distances[:, 1] - distances[:, 0])[:, None] * np.cross(e2, n) + (
        distances[:, 2] - distances[:, 0]
    )[:, None] * np.cross(n, e1)
    inward = unit(grad)
    along = unit(np.cross(n, inward))
    flow = volume.sample(volume.flow, unit(root - volume.center))
    along *= np.where((along * flow).sum(1, keepdims=True) < 0, -1, 1)
    direction = unit(
        along + rng.uniform(-0.34, 0.64, count)[:, None] * inward + 0.35 * flow
    )
    length = rng.uniform(0.010, 0.034, count)
    path = skin_path(mesh, root, direction, length, s)
    return bed_attributes(path, host, b, edge, root_map, uv, rng, s)


def whorl_bed(scalp, uv, root_map, rng, count, s):
    """Overlapping tangential roots beneath the divergence of the crown whorl."""
    delta = scalp.centroids - scalp.crown
    falloff = np.exp(-np.sum(delta * delta, axis=1) / (2 * 0.016**2))
    host, b, edge, root = scalp.sample(rng, count, regional_weight=falloff)
    normal = scalp.head.normal[host]
    from_axis = root - scalp.crown
    tangent = unit(np.cross(normal, from_axis))
    # Locally spiral beneath the emerging lock banks before descending.
    descent = np.array([0.0, 0.0, -1.0])
    down = descent - normal * (descent * normal).sum(1, keepdims=True)
    direction = unit(tangent + rng.uniform(0.12, 0.76, count)[:, None] * down)
    path = skin_path(scalp.head, root, direction, rng.uniform(0.022, 0.055, count), s)
    return bed_attributes(path, host, b, edge, root_map, uv, rng, s)


def temporal_bed(scalp, volume, uv, root_map, rng, count, s):
    """Dense tangential roots on both temporal bones beneath the part's diverging banks."""
    axes = unit(scalp.centroids - scalp.center)
    weight = (0.10 + 0.90 * smooth((abs(axes[:, 1]) - 0.28) / 0.49)) * smooth(
        (axes[:, 2] + 0.10) / 0.52
    )
    host, b, edge, roots = scalp.sample(rng, count, regional_weight=weight)
    n = scalp.head.normal[host]
    flow = volume.sample(volume.flow, unit(roots - volume.center))
    forward = unit(flow - n * (flow * n).sum(1, keepdims=True))
    sideways = np.cross(n, forward)
    direction = unit(forward + rng.uniform(-0.85, 0.85, count)[:, None] * sideways)
    path = skin_path(scalp.head, roots, direction, rng.uniform(0.028, 0.063, count), s)
    return bed_attributes(path, host, b, edge, root_map, uv, rng, s)


def deepest_shafts(paths, owner, center, count):
    """Allocate the optical budget from deep canopy shafts, preserving every lock."""
    radius = np.linalg.norm(paths[:, paths.shape[1] // 2] - center, axis=1)
    percentile = np.zeros(len(owner))
    for family in np.unique(owner):
        rows = np.flatnonzero(owner == family)
        ranked = rows[np.argsort(radius[rows], kind="stable")]
        percentile[ranked] = (np.arange(len(rows)) + 0.5) / len(rows)
        percentile[ranked[-1]] = np.inf
    if count < 0 or count > np.isfinite(percentile).sum():
        raise ValueError("The recessed layer budget would remove an entire wet lock")
    retain = np.ones(len(paths), bool)
    retain[np.argsort(percentile, kind="stable")[:count]] = False
    return retain


def bed_attributes(path, host, b, edge, root_map, uv, rng, s):
    count = len(host)
    pop = np.minimum(
        (rng.random(count)[:, None] > distribution(edge).cumsum(1)).sum(1), 2
    )
    radius = (
        rng.uniform(np.choose(pop, [16, 28, 42]), np.choose(pop, [24, 38, 58])) * 1e-6
    )
    return {
        "": path.astype("f4"),
        "_radius": (radius[:, None] * (0.045 + 0.955 * (1 - s) ** 0.72)).astype("f4"),
        "_host": host.astype("u4"),
        "_bind": np.column_stack((b[:, 1:], np.zeros(count))).astype("f4"),
        "_uv": np.einsum("ni,nij->nj", b, uv[host]).astype("f4"),
        "_lock": root_map.query(path[:, 0])[1].astype("i4"),
        "_pop": pop.astype("u1"),
        "_distance": edge.astype("f4"),
        "_optical": np.zeros(count, "i4"),
    }


def skin_path(mesh, root, direction, length, s):
    """Recessed bed on the physical skin, even below deep clay ridges."""
    guide = (
        root[:, None] + direction[:, None] * length[:, None, None] * s[None, :, None]
    )
    face, _, foot = mesh.query(guide)
    arc = length[:, None] * s
    lift = 0.00085 * (1 - np.exp(-arc / 0.003)) + 0.0003 * s
    path = (foot + mesh.normal[face] * lift.ravel()[:, None]).reshape(guide.shape)
    path[:, 0] = root
    return path


def author(root, *, count=64000, knots=31):
    root = Path(root)
    if knots < 17 or knots % 2 == 0:
        raise ValueError(
            "An odd knot count is required for nested undercoat subdivision"
        )
    cfg, cameras = sources(root)
    head, uv = head_mesh(cfg)
    shell_file = root / "volume/fitted.glb"
    if fingerprint(shell_file) != read(root / "volume/fit.json")["fitted_sha256"]:
        raise ValueError("Fitted clay changed since six-view qualification")
    scalp = Scalp(head, cfg["perimeter_m"], cfg["part_m"])
    shell = Surface(*clay_arrays(shell_file))
    volume = FlowVolume(scalp, shell)
    volume.constrain_tangents(shell, cameras, Path(cfg["haired"]))
    rng = np.random.default_rng(14627)
    host, bary, dist, roots = scalp.sample(rng, count)
    ids = cKDTree(scalp.part).query(roots)[1]
    bank = (roots[:, 1] > scalp.part[ids, 1]).astype(int)
    parents, children, macro, meso = families(roots, bank)
    who = rng.permutation(count)
    layer = np.ones(count, int)
    layer[who[: round(0.28 * count)]] = 0
    layer[who[-round(0.10 * count) :]] = 2
    prob = distribution(dist)
    pop = np.minimum((rng.random(count)[:, None] > prob.cumsum(1)).sum(1), 2)
    radii = (
        rng.uniform(np.choose(pop, [16, 28, 42]), np.choose(pop, [24, 38, 58])) * 1e-6
    )
    fine = (layer == 2) & (pop == 2)
    radii[fine] = 0.000028 + (radii[fine] - 0.000042) * 10 / 16
    pop[fine] = 1
    s = np.linspace(0, 1, knots)
    lengths = (0.102 + 0.16 * smooth((roots[:, 2] - 0.085) / 0.155)) * rng.uniform(
        0.66, 1.09, count
    )

    def base(ids):
        return stream(volume, roots[ids], lengths[ids], np.full(len(ids), 0.07), s)

    macro_curve = base(parents)
    base_curves = base(children)
    assigned = canopy_paths(volume, roots[children], base_curves, rng, s)
    parent_curves = macro_curve[macro[children]].copy()
    # Clay-constrained families inherit the macro tangent without changing the
    # height of the crest or pulling their lower ends back toward the neck.
    parent_curves[assigned] = (
        0.8 * base_curves[assigned] + 0.2 * parent_curves[assigned]
    )
    meso_curve, fork = branch_geometry(base_curves, parent_curves, volume, rng, s)
    meso_curve = radial_limit(meso_curve, volume, 0.0004, s)
    meso_curve = recess_sublocks(volume, meso_curve, macro[children], s)
    # Fair in physical arclength after the fit collars, retaining the section
    # footprint. It also removes corners where a backtraced inlet joins a crest.
    meso_root = meso_curve[:, 0].copy()
    meso_curve = gaussian_filter1d(meso_curve, 0.96, axis=1, mode="nearest")
    meso_curve[:, 0] = meso_root
    width = rng.uniform(0.0015, 0.004, len(children))
    strength = rng.uniform(0.90, 0.96, len(children))
    side, normal = basis(meso_curve, volume.center)
    lock_luma = rng.choice([1, 2, 3], len(children), p=[0.30, 0.51, 0.19])
    tangent = unit(np.gradient(meso_curve, axis=1))
    # Edit selectors keep physical classes and family membership available to DCC tools.
    data = {}
    for i, name in enumerate(LAYERS):
        members = np.flatnonzero(layer == i)
        pos = []
        for idx in np.array_split(members, max(1, int(np.ceil(len(members) / 3500)))):
            j = meso[idx]
            bed = i == 0
            wisp = i == 2
            travel = lengths[idx] * (
                rng.uniform(0.38, 0.89, len(idx))
                if bed
                else rng.uniform(0.89, 1.10, len(idx))
            )
            # Down at the true hairline, intermingle short vellus and longer terminal hairs.
            local = (pop[idx] == 0) & (rng.random(len(idx)) < 0.77)
            travel[local] = rng.uniform(0.004, 0.020, local.sum())
            depth = (
                rng.uniform(0.66, 1.0, len(idx))
                if bed
                else rng.uniform(0.055, 0.44, len(idx))
            )
            free = stream(volume, roots[idx], travel, depth, s)
            center = meso_curve[j].copy()
            if not bed:
                # Carry follicle separation in a moving 3D shaft frame. Blending
                # two unrelated world-space trajectories flattens the crest and
                # encourages widely spaced fibres to span the intervening air.
                offset = roots[idx] - center[:, 0]
                cross = (offset * side[j, 0]).sum(1)[:, None, None]
                lift = (offset * normal[j, 0]).sum(1)[:, None, None]
                along = (offset * tangent[j, 0]).sum(1)[:, None, None]
                transported = (
                    center + cross * side[j] + lift * normal[j] + along * tangent[j]
                )
                free += smooth(s / 0.26)[None, :, None] * (transported - free)
            transverse = rng.uniform(-1, 1, len(idx))[:, None] * width[j, None] * 0.5
            thickness = (
                rng.uniform(-0.32, 0.32, len(idx))[:, None] * width[j, None] * 0.5
            )
            envelope = 1 - 0.985 * smooth((s - 0.62) / 0.38)
            center += envelope[None, :, None] * (
                side[j] * transverse[..., None] + normal[j] * thickness[..., None]
            )
            gather = clump_factor(s, strength[j])
            if bed:
                gather = 0.11 * gather
                # The deep continuous bed ends inside the terminal silhouette.
                center = free + 0.42 * (center - free)
            if wisp:
                # Loose glossy S/C hooks leave their family late at independent
                # depths; roots and the damp main shaft share the same tangent flow.
                peel = smooth((s - rng.uniform(0.50, 0.72, len(idx))[:, None]) / 0.30)
                extent = rng.uniform(0.003, 0.012, len(idx)) * rng.choice(
                    [-1, 1], len(idx)
                )
                curl = side[j] * hooks(s, extent, -extent * 0.6)[..., None]
                direction = unit(center - volume.center)
                emergence = rng.uniform(0.001, 0.006, len(idx))[
                    :, None
                ] * peel - 0.0014 * smooth(s / 0.24) * (1 - peel)
                center += curl + direction * emergence[..., None]
            gather[local] = 0
            path = free + gather[..., None] * (center - free)
            allowance = (
                rng.uniform(0.0002, 0.005, len(idx))[:, None] if wisp else 0.0006
            )
            path = radial_limit(path, volume, allowance, s)
            # Fair the strand, then exactly restore the independently sampled follicle.
            path = gaussian_filter1d(path, 0.64, axis=1, mode="nearest")
            path[:, 0] = roots[idx]
            # Short vellus follows skin, growing a small measured distance from the LOD0.
            if local.any():
                v = np.flatnonzero(local)
                dh = unit(free[v, -1] - roots[idx[v]])
                n = head.normal[host[idx[v]]]
                tan = unit(dh - (dh * n).sum(1, keepdims=True) * n)
                path[v] = roots[idx[v], None, :] + travel[v, None, None] * (
                    tan[:, None, :] * s[None, :, None]
                    + n[:, None, :] * (0.20 * s + 0.09 * s**2)[None, :, None]
                )
            pos.append(path.astype("f4"))
        curves = np.concatenate(pos)
        data[name] = curves
        data[name + "_radius"] = (
            radii[members, None] * (0.045 + 0.955 * (1 - s) ** 0.72)
        ).astype("f4")
        data[name + "_host"] = host[members].astype("u4")
        data[name + "_bind"] = np.column_stack(
            (bary[members, 1:], np.zeros(len(members)))
        ).astype("f4")
        data[name + "_uv"] = np.einsum(
            "ni,nij->nj", bary[members], uv[host[members]]
        ).astype("f4")
        data[name + "_lock"] = meso[members].astype("i4")
        data[name + "_pop"] = pop[members].astype("u1")
        data[name + "_distance"] = dist[members].astype("f4")
        pigment = rng.random(len(members))
        if i == 0:
            mat = np.zeros(len(members), int)
        elif i == 1:
            nominal = lock_luma[meso[members]]
            mat = np.where(
                pigment < np.choose(nominal - 1, [0.76, 0.19, 0.08]),
                1,
                np.where(pigment > np.choose(nominal - 1, [0.98, 0.89, 0.50]), 3, 2),
            )
        else:
            mat = np.where(pigment < 0.53, 4, 2)
        data[name + "_optical"] = mat.astype("i4")
    # The short recessed layer uses half as many spans as the long canopy. The
    # subdivision is nested so each bed knot is also an exact simulation knot.
    # A deep crest may stand centimetres above the skull. Its short insulating
    # fibres should cross the scalp below it, independently of the clay radius.
    attached = np.arange(len(data["Undercoat"])) % 3 != 0
    bed_roots = data["Undercoat"][attached, 0]
    n = head.normal[data["Undercoat_host"][attached]]
    direction = volume.sample(volume.flow, unit(bed_roots - volume.center))
    direction = unit(direction - n * (direction * n).sum(1, keepdims=True))
    along = unit(np.cross(n, direction))
    direction = unit(
        direction + rng.uniform(-0.22, 0.22, len(bed_roots))[:, None] * along
    )
    lengths = rng.uniform(0.027, 0.064, len(bed_roots))
    data["Undercoat"][attached] = skin_path(head, bed_roots, direction, lengths, s)
    extra_count = round(count * 0.223)
    root_map = cKDTree(roots[children])
    extra = perimeter_bed(scalp, volume, uv, root_map, rng, extra_count, s[::2])
    whorl_count = round(count * 0.015)
    whorl = whorl_bed(scalp, uv, root_map, rng, whorl_count, s[::2])
    temporal_count = round(count * 0.075)
    temples = temporal_bed(scalp, volume, uv, root_map, rng, temporal_count, s[::2])
    retain = deepest_shafts(
        data["DampRibbons"], data["DampRibbons_lock"], volume.center, temporal_count
    )
    for key in tuple(data):
        if key == "DampRibbons" or key.startswith("DampRibbons_"):
            data[key] = data[key][retain]
    for suffix, values in extra.items():
        key = "Undercoat" + suffix
        existing = data[key][:, ::2] if suffix in ("", "_radius") else data[key]
        data[key] = np.concatenate((existing, values, whorl[suffix], temples[suffix]))
    np.savez(root / "authored.npz", **data)
    np.savez_compressed(
        root / "families.npz",
        macro=macro_curve,
        meso=meso_curve,
        parent=macro[children],
        width=width,
        tip_strength=strength,
        fork_degrees=fork,
        optical_class=lock_luma,
        part=scalp.part,
        perimeter=np.asarray(cfg["perimeter_m"]),
        scalp_signed=scalp.signed,
        clay_radius=volume.radius,
        radial_center=volume.center,
        support=volume.support,
        anchored_meso=assigned,
        surface_flow=volume.flow,
        photo_direction_weight=volume.photo_weight,
    )
    json_file(
        root / "hierarchy.json",
        {
            "macros": len(parents),
            "meso": len(children),
            "follicles": count + extra_count + whorl_count,
            "wet_width_design_mm": [
                float(width.min() * 1000),
                float(width.max() * 1000),
            ],
            "clump_at_root": 0.0,
            "wet_tip_clump_range": [float(strength.min()), float(strength.max())],
            "signed_fork_magnitude_deg": [
                float(abs(fork).min()),
                float(abs(fork).max()),
            ],
            "native_scalp_seed_area_cm2": float(scalp.weights.sum() * 1e4),
            "source_clay_sha256": fingerprint(shell_file),
            "roots_from_native_triangle_area": True,
            "guide_inputs": "native heat distance, part, crown whorl, pinna sweep, gravity and native clay principal curvature",
        },
    )
