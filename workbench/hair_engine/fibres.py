"""Expand the measured clay corridors into LOD0-bound native hair, in metres."""

from pathlib import Path
import tempfile
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.distance import cdist
from ..strand_binding import unit
from ..strand_clearance import Probe, adjust
from ..strand_lss import json_file
from .heat import distribution, smooth
from .registration import case, photo_mask, read, surfaces
from .image_flow import orientation_field, comb, feather_tips
from .surface import project
from .ribbon import fit, frames, flock, arc_fraction
from .sections import path_samples
from .optics import filament_classes, glint_field, lock_classes

LAYERS = ("Undercoat", "DampRibbons", "Heroes")
K = 49
T = np.linspace(0, 1, K)


def interp(values, fraction):
    u = np.clip(fraction, 0, 1) * (len(values) - 1)
    i = np.minimum(u.astype(int), len(values) - 2)
    w = (u - i).reshape(u.shape + (1,) * (values.ndim - 1))
    return values[i] * (1 - w) + values[i + 1] * w


def sheet_displacement(paths, root_x, y):
    """Continuous transverse interpolation under crossing locks without seams between families."""
    order = np.argsort([p[0][0] for p in paths])
    guides = [np.asarray(paths[i]) for i in order]
    origin = np.array([p[0, 0] for p in guides])
    lo = np.clip(np.searchsorted(origin, root_x) - 1, 0, len(guides) - 2)
    t = np.clip((root_x - origin[lo]) / (origin[lo + 1] - origin[lo]), 0, 1)[:, None]
    result = np.empty_like(y)
    for i in np.unique(lo):
        keep = lo == i
        a, b = guides[i : i + 2]
        left = np.interp(y[keep], a[:, 1], a[:, 0]) - a[0, 0]
        right = np.interp(y[keep], b[:, 1], b[:, 0]) - b[0, 0]
        result[keep] = (1 - t[keep]) * left + t[keep] * right
    return result


def depths(surface, cam, pixels, *, occluder=None):
    axis = np.array(cam["toward_camera"])
    m = np.array(cam["projection"])
    shape = pixels.shape
    host, _, hits = surface.image_points(cam, pixels)
    d = (hits @ axis).reshape(shape[:2])
    valid = host.reshape(d.shape) >= 0
    if occluder is not None:
        hid, _, skin = occluder.image_points(cam, pixels)
        valid &= ((hid < 0) | (((hits - skin) @ axis) > 0)).reshape(d.shape)
    # At the silhouette continue the measured last depth along the ray plane.
    for row in np.flatnonzero(~valid.all(1)):
        ix = np.flatnonzero(valid[row])
        if len(ix):
            d[row] = np.interp(np.arange(K), ix, d[row, ix])
        else:
            d[row] = np.nan
    d = gaussian_filter1d(median_filter(d, size=(1, 5)), 1.6, axis=1, mode="nearest")
    world = (pixels - m[:, 3]) @ np.linalg.pinv(m[:, :3]).T
    return world + (d - (world @ axis))[:, :, None] * axis


def seating(head, host, root, surface_points):
    """C1 root tangent and a hidden eased scalp-to-crest bridge."""
    n = head.normal[host]
    target = surface_points.copy()
    join = 8
    d = target[:, join] - root
    downstream = unit(target[:, join + 1] - target[:, join - 1])
    planar = d - (d * n).sum(1)[:, None] * n
    t0 = unit(unit(planar) + 0.19 * n)
    arc = np.maximum(np.linalg.norm(d, axis=1), 0.002)
    t = np.linspace(0, 1, join + 1)[None, :, None]
    target[:, : join + 1] = (
        (2 * t**3 - 3 * t**2 + 1) * root[:, None]
        + (t**3 - 2 * t**2 + t) * t0[:, None] * arc[:, None, None]
        + (-2 * t**3 + 3 * t**2) * surface_points[:, join, None]
        + (t**3 - t**2) * downstream[:, None] * arc[:, None, None] * 0.65
    )
    # Place the first segment explicitly on the emergence tangent; a bulky
    # bridge normal to the head must not turn this first chord into a spike.
    target[:, 1] = root + t0 * np.linalg.norm(target[:, 1] - root, axis=1)[:, None]
    return target


def safe_shafts(head, curves, radius):
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    host, _, _ = head.query(curves[:, 0])
    p = curves.astype("f4")
    for margin in (0.00022, 0.0004):
        bad = probe.query(head.xyz, head.tri, p, radius)
        if not bad.any():
            break
        p = adjust(probe, p, radius, host, head.xyz, head.tri, bad, margin)
    bad = probe.query(head.xyz, head.tri, p, radius).any(1)
    return p, ~bad


def cross_order(sections, patch, cam):
    cfg = patch["crossing"]
    o = "B" + str(cfg["over"])
    u = "B" + str(cfg["under"])
    p, q = sections[o + "_c"], sections[u + "_c"]
    axis = np.array(cam["toward_camera"])
    po, pu = project(cam, p), project(cam, q)
    xy = np.array(cfg["xy"])
    d = cdist(po, pu) + 0.055 * (
        np.linalg.norm(po - xy, axis=1)[:, None] + np.linalg.norm(pu - xy, axis=1)
    )
    i, j = np.unravel_index(d.argmin(), d.shape)
    # Bound the whole transverse ellipse in depth, including its wide axis
    # on a sloping neck. Centerline b alone fails even when both centers clear.
    xy = (po[i] + pu[j]) * 0.5
    radius_px = 2.85

    def envelope(key, points):
        e = sections[key + "_e1"]
        n = sections[key + "_e2"]
        a = sections[key + "_a"]
        b = sections[key + "_b"]
        depth = np.hypot(a * (e @ axis), b * (n @ axis))
        admit = np.linalg.norm(project(cam, points) - xy, axis=1) < (
            a * cam["pixel_scale_per_m"] + radius_px + 2.0
        )
        return depth, admit

    po_depth, over = envelope(o, p)
    pu_depth, under = envelope(u, q)
    near_limit = np.min((p @ axis - po_depth)[over])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    falloff = np.exp(-0.5 * ((s - s[j]) / 0.012) ** 2)
    delta = max(
        0,
        float(
            np.max(
                (
                    (q @ axis + pu_depth - near_limit + 0.001)
                    / np.maximum(falloff, 0.05)
                )[under]
            )
        ),
    )
    q -= delta * falloff[:, None] * axis
    desired = po_depth[i] + pu_depth[j] + 0.001
    return dict(
        over=o,
        under=u,
        stations=[int(i), int(j)],
        center_separation_mm=float(((p[i] - q[j]) @ axis) * 1000),
        required_center_mm=float(desired * 1000),
        underpass_depth_offset_mm=delta * 1000,
        photo_xy=xy.tolist(),
    )


def fair_bridge(p):
    """Fair constrained acute bends; retain actual root, emergence direction and tip."""
    for _ in range(22):
        t = unit(np.diff(p, axis=1))
        cos = (t[:, :-1] * t[:, 1:]).sum(2)
        sharp = smooth((0.991 - cos) / 0.12)
        # Arc-length-weight the neighbour average so closely spaced samples
        # at a crest are not pulled onto an adjacent longer span.
        lengths = np.linalg.norm(np.diff(p, axis=1), axis=2)
        f = lengths[:, :-1] / np.maximum(lengths[:, :-1] + lengths[:, 1:], 1.0e-9)
        midpoint = p[:, :-2] + f[:, :, None] * (p[:, 2:] - p[:, :-2])
        original_tangent = t[:, 0].copy()
        p[:, 1:-1] += 0.64 * sharp[:, :, None] * (midpoint - p[:, 1:-1])
        # Slide the second sample on its attachment tangent. Its successor
        # is free to turn gradually into the elevated crest.
        step = np.sum((p[:, 1] - p[:, 0]) * original_tangent, axis=1).clip(0.00001)
        p[:, 1] = p[:, 0] + original_tangent * step[:, None]
    return p


def sample_bends(p):
    """Use the existing point budget where the seated shaft actually bends."""
    d = np.diff(p, axis=1)
    lengths = np.linalg.norm(d, axis=2).clip(1.0e-9)
    tangent = d / lengths[:, :, None]
    turns = np.arccos(np.clip((tangent[:, :-1] * tangent[:, 1:]).sum(2), -1, 1))
    active = np.flatnonzero(turns.max(1) > np.deg2rad(21))
    if not len(active):
        return p
    q, lens, t = p[active], lengths[active], tangent[active]
    bend = np.pad(turns[active], ((0, 0), (1, 1))) * 0.5
    weight = lens / lens.sum(1, keepdims=True) + 0.60 * (
        bend[:, 1:] + bend[:, :-1]
    ) / np.maximum(turns[active].sum(1, keepdims=True), 0.25)
    s = np.pad(weight.cumsum(1), ((0, 0), (1, 0)))
    s /= s[:, -1:]
    f = np.stack([np.interp(T, row, np.arange(K)) for row in s])
    i = np.minimum(f.astype(int), K - 2)
    z = (f - i)[:, :, None]
    rows = np.arange(len(q))[:, None]
    derivative = np.concatenate(
        (t[:, :1], unit(t[:, :-1] + t[:, 1:]), t[:, -1:]), axis=1
    )
    h = lens[rows, i, None]
    sampled = (
        (1 - z) ** 2 * (1 + 2 * z) * q[rows, i]
        + z**2 * (3 - 2 * z) * q[rows, i + 1]
        + h
        * (
            z * (1 - z) ** 2 * derivative[rows, i]
            - z**2 * (1 - z) * derivative[rows, i + 1]
        )
    )
    sampled[:, 1] = (
        sampled[:, 0]
        + t[:, 0] * np.linalg.norm(sampled[:, 1] - sampled[:, 0], axis=1)[:, None]
    )
    p[active] = sampled
    return p


def round_emergence(p):
    """Ease steep follicle-to-crest turns with an actual tangent-continuous fillet."""
    directions = unit(np.diff(p[:, :3], axis=1))
    active = np.flatnonzero(
        (directions[:, 0] * directions[:, 1]).sum(1) < np.cos(np.deg2rad(23))
    )
    if not len(active):
        return p
    q = p[active]
    start = q[:, 0]
    tangent = directions[active, 0]
    stop = 9
    end = q[:, stop]
    end_tangent = unit(q[:, stop + 1] - q[:, stop - 1])
    chord = np.linalg.norm(end - start, axis=1)[:, None]
    first = start + tangent * np.minimum(0.00018, chord * 0.025)
    handles = np.stack(
        (first, first + 0.44 * chord * tangent, end - 0.32 * chord * end_tangent, end),
        axis=1,
    )
    t = np.linspace(0, 1, 81)[None, :, None]
    a, b, c, d = (handles[:, i, None] for i in range(4))
    curve = (
        (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t**2 * c + t**3 * d
    )
    step = np.diff(curve, axis=1)
    direction = unit(step)
    angles = np.arccos(np.clip((direction[:, 1:] * direction[:, :-1]).sum(2), -1, 1))
    arclen = np.linalg.norm(step, axis=2)
    monitor = arclen / arclen.sum(1, keepdims=True) + np.pad(
        angles, ((0, 0), (1, 0))
    ) / np.maximum(angles.sum(1, keepdims=True), 0.2)
    clock = np.pad(monitor.cumsum(1), ((0, 0), (1, 0)))
    clock /= clock[:, -1:]
    f = np.stack(
        [
            np.interp(np.linspace(0, 1, stop), s, np.linspace(0, 1, len(s)))
            for s in clock
        ]
    )[:, :, None]
    p[active, 1 : stop + 1] = (
        (1 - f) ** 3 * a + 3 * (1 - f) ** 2 * f * b + 3 * (1 - f) * f**2 * c + f**3 * d
    )
    return p


def expand(root):
    root = Path(root)
    cfg = case(root)
    cams = read(cfg["camera_file"])
    head, clay, uv = surfaces(root)
    rng = np.random.default_rng(71208)
    with np.load(root / "intrinsic.npz") as f:
        signed = f["hairline_m"]
        flow = f["rear_flow"]
    with np.load(root / "native-sections.npz") as f:
        cuts = dict(f)
    for patch, spec in cfg["patches"].items():
        for i, path in enumerate(spec["paths"]):
            key = patch + str(i)
            fit(
                cuts,
                key,
                path_samples(path, len(cuts[key + "_a"])),
                head,
                cams[spec["view"]],
                hairline=patch == "A",
                tail_pitch_px=spec["secondary_trace"]["spacing_px"]
                if i >= spec.get("secondary_from", len(spec["paths"]))
                and "secondary_trace" in spec
                else None,
            )
    crossing = cross_order(cuts, cfg["patches"]["B"], cams["back"])
    under = crossing["under"] + "_"
    cuts[under + "e1"], cuts[under + "e2"] = frames(
        cuts[under + "c"], cuts[under + "e2"]
    )
    # Re-parameterize the tapered section against the displaced physical arc.
    old_s = np.linspace(0, 1, len(cuts[under + "c"]))
    new_s = arc_fraction(cuts[under + "c"])
    for k in ("a", "b"):
        cuts[under + k] = np.interp(new_s, old_s, cuts[under + k])
    np.savez(root / "ordered-sections.npz", **cuts)
    nominal = lock_classes(cfg, cams, cuts)
    arrays = {}
    audit = {}
    for patch, spec in cfg["patches"].items():
        front = patch == "A"
        cam = cams[spec["view"]]
        axis = np.array(cam["toward_camera"])
        line = np.array(cfg["patches"]["A"]["hairline"])
        paths = spec["paths"]
        primary = spec.get("secondary_from", len(paths))
        out = {}
        photo, matte = photo_mask(Path(cfg["haired"]) / (spec["view"] + ".png"))
        glints = glint_field(photo)
        angles, conf = orientation_field(
            photo[:, :, ::-1].copy(), matte, np.ptp(np.where(matte)[1])
        )
        end_at_x = np.max(np.where(matte, np.arange(len(matte))[:, None], 0), axis=0)
        for layer, name in enumerate(LAYERS):
            pieces = []
            for lock, path in enumerate(paths):
                if layer == 0 and lock >= primary:
                    continue
                key = patch + str(lock)
                c = cuts[key + "_c"]
                wide = cuts[key + "_e1"]
                up = cuts[key + "_e2"]
                a = cuts[key + "_a"]
                b = cuts[key + "_b"]
                path = np.array(path)
                ribbon = layer == 1
                n = (
                    spec["undercoat_candidates_per_lock"]
                    if layer == 0
                    else (spec.get("ribbon_candidates_per_lock", 640) if ribbon else 32)
                )
                if ribbon and lock >= primary:
                    n = spec.get("secondary_candidates_per_lock", n)
                u = (np.arange(n) + rng.random(n)) / n * 2 - 1
                rng.shuffle(u)
                v = rng.uniform(-1, 1, n) * np.sqrt(np.maximum(0, 1 - u * u))
                dither = rng.uniform(-1, 1, n)
                if layer == 0:
                    centers = np.asarray([path[0][0] for path in paths[:primary]])
                    order = np.argsort(centers)
                    x = centers[order]
                    edges = np.r_[
                        x[0] - (x[1] - x[0]) * 0.5,
                        (x[1:] + x[:-1]) * 0.5,
                        x[-1] + (x[-1] - x[-2]) * 0.5,
                    ]
                    pos = np.flatnonzero(order == lock)[0]
                    rx = (edges[pos] + edges[pos + 1]) * 0.5 + u * (
                        edges[pos + 1] - edges[pos]
                    ) * 0.53
                else:
                    rx = path[0, 0] + u * (3 if front else 9)
                if front:
                    boundary = np.interp(rx, line[:, 0], line[:, 1])
                    inset = -5 + 77 * rng.beta(1.18, 1.75, n)
                    ry = (
                        boundary - inset
                        if layer == 0
                        else np.minimum(boundary - 1, path[0, 1] + dither * 2.0)
                    )
                else:
                    ry = path[0, 1] + (
                        rng.uniform(-15, 34, n) if layer == 0 else rng.uniform(-6, 6, n)
                    )
                pixels = np.stack((rx, ry), axis=1)
                host, bc, roots = head.image_points(cam, pixels)
                valid = host >= 0
                if not valid.any():
                    continue
                host, bc, roots, u, v, dither, pixels = [
                    x[valid] for x in (host, bc, roots, u, v, dither, pixels)
                ]
                n = len(roots)
                dist = np.einsum(
                    "ij,ij->i",
                    bc,
                    np.nan_to_num(signed[head.tri[host]], posinf=0.15, neginf=-0.15),
                )
                prob = distribution(dist) if front else np.tile([0, 0, 1], (n, 1))
                style = np.minimum(
                    2, (rng.random(n)[:, None] > np.cumsum(prob, axis=1)).sum(1)
                )
                rr = (
                    np.array([16, 28, 42])[style]
                    + rng.random(n) * np.array([8, 10, 16])[style]
                ) * 1e-6
                jitter = (
                    (1 - 0.085 * rng.beta(1.2, 3.0, n))
                    if layer
                    else rng.uniform(0.83, 1, n)
                )
                f = T[None, :] * jitter[:, None]
                if ribbon:
                    sub, w, height = flock(u, v, f, rng)
                    p = (
                        interp(c, f)
                        + interp(wide, f) * (interp(a, f) * w)[:, :, None]
                        + interp(up, f) * (interp(b, f) * height)[:, :, None]
                    )
                elif layer == 2:
                    sub = np.zeros(n, int)
                    # Ride the same transported surface to the tip, lifting in
                    # one low arc. A free cubic chord cuts across a curved part.
                    sway = np.sin(np.pi * f) ** 2
                    hook = np.arange(n) % 4 == 0
                    offset = interp(a, f) * u[:, None] + dither[:, None] * sway * (
                        0.0005 if front else 0.0038
                    )
                    turn = smooth((f - 0.74) / 0.26) * hook[:, None] * dither[:, None]
                    offset += turn * (0.0008 if front else 0.0028)
                    height = (
                        interp(b, f) + sway * (0.0007 if front else 0.0018) + 0.00055
                    )
                    p = (
                        interp(c, f)
                        + interp(wide, f) * offset[:, :, None]
                        + interp(up, f) * height[:, :, None]
                    )
                    if not front:
                        xy = project(cam, p)
                        traced = comb(xy, angles, conf, unit(xy[:, 1] - xy[:, 0]))
                        correction = gaussian_filter1d(traced - xy, 2, axis=1)
                        correction *= np.minimum(
                            1.0,
                            12 / np.maximum(np.linalg.norm(correction, axis=2), 1.0e-6),
                        )[:, :, None]
                        # A grazing fibre peels in one measured arc and comes
                        # back to its parent lock before its photographed tip.
                        p += (
                            correction
                            @ np.linalg.pinv(np.array(cam["projection"])[:, :3]).T
                        ) * (0.72 * sway)[:, :, None]
                else:
                    sub = np.zeros(n, int)
                    if front:
                        disp = path - path[0]
                        sample = interp(disp, f)
                        fraction = np.choose(style, [0.31, 0.63, 1.0])
                        xy = pixels[:, None] + sample * fraction[:, None, None]
                        xy[:, :, 0] += dither[:, None] * 4 * np.sin(np.pi * T)
                        bias = unit(xy[:, 1] - pixels)
                        xy = comb(xy, angles, conf, bias)
                    else:
                        rx, ry = pixels.T
                        # Heat-flow tangents on the actual posterior scalp set
                        # the emerging direction; photographed/clay locks steer
                        # the distal flow. Keep a continuous undercoat between locks.
                        mat = np.asarray(cam["projection"])[:, :3]
                        flowxy = flow[host] @ mat.T
                        slope = np.clip(
                            flowxy[:, 0]
                            / np.maximum(
                                abs(flowxy[:, 1]), 0.12 * cam["pixel_scale_per_m"]
                            ),
                            -1,
                            1,
                        )
                        tipx = (
                            rx
                            + 0.37
                            * sheet_displacement(
                                paths[:primary],
                                rx,
                                np.full((n, 1), photo.shape[0], dtype=float),
                            )[:, 0]
                        )
                        end = np.interp(
                            tipx,
                            np.arange(len(end_at_x)),
                            median_filter(end_at_x, size=3),
                        )
                        end = end - rng.beta(1, 3, n) * 16
                        y = ry[:, None] + (end - ry)[:, None] * T
                        x = rx[:, None] + 0.37 * sheet_displacement(
                            paths[:primary], rx, y
                        )
                        x += slope[:, None] * 22 * T * np.exp(-5 * T) + dither[
                            :, None
                        ] * 4 * np.sin(2 * np.pi * T)
                        xy = np.stack((x, y), axis=2)
                        traced = comb(xy, angles, conf, unit(xy[:, 1] - pixels))
                        # Keep the continuous base through the cross; comb the
                        # exposed outer half into distinct tapered nape locks.
                        xy[:, :, 0] += (
                            0.30
                            * (traced[:, :, 0] - xy[:, :, 0])
                            * smooth((T - 0.20) / 0.60)
                        )
                        xy = feather_tips(
                            xy, photo, matte, cam["pixel_scale_per_m"] * 0.0032
                        )
                        end = np.interp(
                            xy[:, -1, 0],
                            np.arange(len(end_at_x)),
                            median_filter(end_at_x, size=3),
                        ) - rng.uniform(3, 9, n)
                        xy[:, :, 1] += (end - xy[:, -1, 1])[:, None] * smooth(
                            (T - 0.62) / 0.38
                        )
                    coat = depths(clay, cam, xy, occluder=head)
                    scalp = depths(head, cam, xy)
                    good = np.isfinite(coat[:, 0, 0])
                    coat[~good] = scalp[~good]
                    # Measured inside of shell, with a finite skin clearance.
                    axis_depth = np.maximum(
                        (coat @ axis) - (0.0028 if front else 0.0075),
                        (scalp @ axis) + 0.0005,
                    )
                    p = np.where(np.isfinite(scalp), scalp, coat)
                    p += np.nan_to_num(axis_depth - (p @ axis))[:, :, None] * axis
                finite = np.isfinite(p).all((1, 2))
                if not np.any(finite):
                    continue
                p, roots, host, bc, rr, dist, sub, style = [
                    x[finite] for x in (p, roots, host, bc, rr, dist, sub, style)
                ]
                gap = np.linalg.norm(p[:, 8] - roots, axis=1)
                hook = hook[finite] if layer == 2 else np.zeros(len(roots), bool)
                if layer == 0:
                    p = gaussian_filter1d(p, 1.6, axis=1, mode="nearest")
                p = seating(head, host, roots, p)
                p = round_emergence(sample_bends(fair_bridge(p)))
                taper = 0.025 + 0.975 * (1 - smooth((T - 0.38) / 0.62)) ** 0.60
                rad = rr[:, None] * taper
                p, keep = safe_shafts(head, p, rad)
                # Keep genuine, smooth single-arc heroes; reject shafts which
                # would need a folded elbow or violate the scalp seating rule.
                tang = unit(np.diff(p, axis=1))
                turns = np.rad2deg(
                    np.arccos(np.clip((tang[:, :-1] * tang[:, 1:]).sum(2), -1, 1))
                ).max(1)
                keep &= turns < 33
                uvroot = np.einsum("ij,ijk->ik", bc, uv[host])
                fam = (0 if front else 1000) + lock * 10 + sub
                optical = (
                    filament_classes(p, cam, glints, fam, nominal)
                    if ribbon
                    else np.full(len(p), 0 if layer == 0 else 4, int)
                )
                wet_class = layer
                pieces.append(
                    {
                        k: v[keep]
                        for k, v in {
                            "": p,
                            "_host": host,
                            "_bind": np.column_stack((bc[:, 1:], np.zeros(len(bc)))),
                            "_radius": rad,
                            "_uv": uvroot,
                            "_lock": fam,
                            "_mat": np.full(len(p), wet_class, int),
                            "_optical": optical,
                            "_pop": style,
                            "_distance": dist,
                            "_gap": gap,
                            "_turn": turns,
                            "_hook": hook.astype(int),
                            "_patch": np.full(len(p), int(not front), int),
                        }.items()
                    }
                )
            if not pieces:
                raise ValueError("No qualified follicles in " + patch + " " + name)
            for suffix in pieces[0]:
                out[name + suffix] = np.concatenate([piece[suffix] for piece in pieces])
                arrays.setdefault(name + suffix, []).append(out[name + suffix])
            audit[patch + ":" + name] = {
                "strands": len(out[name]),
                "underpass_chord_mm_median": float(
                    np.median(out[name + "_gap"]) * 1000
                ),
                "max_joint_turn_deg": float(out[name + "_turn"].max()),
                "populations": np.bincount(out[name + "_pop"], minlength=3).tolist(),
            }
    all_data = {
        k: np.concatenate(v).astype("f4" if v[0].dtype.kind == "f" else "i4")
        for k, v in arrays.items()
    }
    from .collision import hero_contacts

    h = all_data["Heroes"]
    pairs = hero_contacts(h, all_data["Heroes_radius"])
    blocked = {}
    chosen = []
    for i, j in pairs:
        blocked.setdefault(int(j), set()).add(int(i))
        blocked.setdefault(int(i), set()).add(int(j))
    families = np.unique(all_data["Heroes_lock"])
    for fi, family in enumerate(families):
        for hook, quota in [
            (0, 84 // len(families) + int(fi < 84 % len(families))),
            (1, 1),
        ]:
            eligible = np.flatnonzero(
                (all_data["Heroes_lock"] == family) & (all_data["Heroes_hook"] == hook)
            )
            used = 0
            for i in eligible:
                if i in blocked.get(i, ()) or blocked.get(i, set()).intersection(
                    chosen
                ):
                    continue
                chosen.append(i)
                used += 1
                if used == quota:
                    break
    for key in all_data:
        if key.startswith("Heroes"):
            all_data[key] = all_data[key][chosen]
    for index, label in enumerate(("A", "B")):
        subset = all_data["Heroes_patch"] == index
        audit[label + ":Heroes"]["strands"] = int(subset.sum())
        audit[label + ":Heroes"]["single_arc_flyaways"] = int(
            (subset & (all_data["Heroes_hook"] == 0)).sum()
        )
        audit[label + ":Heroes"]["j_hooks"] = int(
            (subset & (all_data["Heroes_hook"] == 1)).sum()
        )
    np.savez(root / "expanded.npz", **all_data)
    json_file(
        root / "expansion.json",
        {"groups": audit, "crossing": crossing, "nominal_wet_classes": nominal},
    )
