"""An editable strip surface shared by textured cards and rooted tubular fibre packets."""

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from ..strand_binding import unit
from ..strand_lss import json_file
from ..trials import fingerprint
from .capillary_fibres import frames
from .heat import smooth
from .layer_guides import _LENGTHS, _anatomy, _families, _resample, _vertex_normals
from .layered_optics import LAYERS


def route(frame, root, normal, layer, side, lengths, peel, rng, knots):
    """Comb from the raised part around the shoulder of the vault into hanging curtains.

    Each strip has a separate anatomical endpoint, developmental length, broad bend
    and depth. Coordinate axes describe the actor, independent of any photograph.
    """
    n = len(root)
    high = layer >= 2
    center = frame.center.copy()
    center[2] = frame.top - frame.breadth * 1.28
    scale = np.array(
        [frame.depth * 1.075, frame.breadth * 1.035, frame.top - center[2]]
    )
    q = (root - center) / scale
    start = unit(q)
    # Map the rooted band into a continuum around the occiput. An anterior
    # fraction on the heavy side frames the face; intermediate bands sweep back.
    front = np.clip((root[:, 0] - center[0]) / scale[0], -1, 1)
    az = np.arccos(front)
    heavy = side == frame.heavy_side
    anterior = smooth((front - 0.22) / 0.65)
    rear_shift = np.where(layer == 0, 0.20, np.where(layer == 1, 0.47, 0.40))
    dest_az = (
        az + rear_shift * (1 - az / np.pi) + np.where(heavy, -0.28, 1.15) * anterior
    )
    occipital = smooth((-front - 0.18) / 0.61)
    dest_az += (np.pi - dest_az) * occipital * 0.88
    dest_az += rng.uniform(-0.12, 0.12, n)
    dest_az = np.clip(dest_az, 0.63, np.pi + 0.08)
    goal = np.c_[np.cos(dest_az), side * np.sin(dest_az), np.zeros(n)]
    cosine = (start * goal).sum(1).clip(-1, 1)
    angle = np.arccos(cosine)
    basis = unit(goal - cosine[:, None] * start)
    great_length = angle * np.mean(scale)
    below = root[:, 2] < center[2]
    # Low nape roots already point down the neck and do not climb to the vault.
    great_length[below] = 0
    distances = np.arange(170) * 0.0017
    progress = np.minimum(
        distances[None, :] / np.maximum(great_length[:, None], 1e-7), 1
    )
    theta = angle[:, None] * progress
    direction = (
        np.cos(theta)[:, :, None] * start[:, None]
        + np.sin(theta)[:, :, None] * basis[:, None]
    )
    delta = (np.linalg.norm(q, axis=1) - 1)[:, None] * np.exp(
        -distances[None, :] / 0.046
    )
    vault = center + direction * scale * (1 + delta[:, :, None])
    drape = np.maximum(0, distances[None, :] - great_length[:, None])
    low_phi = np.arctan2(start[:, 1], start[:, 0])
    drift = (
        side[:, None] * (0.38 + 0.36 * anterior[:, None]) * (1 - np.exp(-drape / 0.072))
    )
    phi = np.where(below, low_phi, side * dest_az)[:, None] + drift
    landing = np.stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)), -1)
    land_root = np.where(below[:, None], root, center + goal * scale)
    original = landing[:, :1].copy()
    # At a below-equator root, the reference meridian starts at that very follicle.
    initial_phi = np.where(below, low_phi, side * dest_az)
    original[:, 0, 0] = np.cos(initial_phi)
    original[:, 0, 1] = np.sin(initial_phi)
    curtain = land_root[:, None] + (landing - original) * scale
    curtain -= landing * (0.006 * smooth(drape / 0.094))[:, :, None]
    curtain[:, :, 2] -= drape
    positions = np.where((progress < 1)[:, :, None], vault, curtain)
    positions[below] = curtain[below]
    # Diffuse the change from the vault tangent into gravity over a physical
    # length, rather than introducing a hinge at the widest skull section.
    positions = gaussian_filter1d(positions, 4.1, axis=1, mode="nearest")
    positions += (root - positions[:, 0])[:, None] * np.exp(-distances / 0.012)[
        None, :, None
    ]
    tangent = unit(np.gradient(positions, axis=1))
    surf = unit(direction / scale)
    surf[below] = normal[below, None]
    birth_normal = unit(
        (1 - smooth(distances / 0.025))[None, :, None] * normal[:, None]
        + smooth(distances / 0.025)[None, :, None] * surf
    )
    desired_lift = np.choose(layer, [0.005, 0.013, 0.035, 0.035]) + peel
    # Lift only over the crest; near the pinnae the canopy lies close to the
    # temporal surface. Lower fibres occupy independent, recessed depths.
    upper = smooth((positions[:, :, 2] - center[2]) / (frame.top - center[2]))
    # Shingles overlap through the thickness of the hairstyle. Roots on the
    # heavy forelock support the crest. Lower locks fill underneath that crest.
    support = 0.47 + 0.53 * smooth((root[:, 2] - center[2]) / (frame.top - center[2]))
    support *= np.where(heavy, 1.0, 0.78)
    bed = desired_lift[:, None] * support[:, None] * (0.40 + 0.60 * upper)
    rise = np.tan(np.radians(np.choose(layer, [16.0, 26.0, 52.0, 50.0])))
    height = bed * (
        1 - np.exp(-distances[None, :] * rise[:, None] / np.maximum(bed, 1e-6))
    )
    positions += birth_normal * height[:, :, None]
    # The lifted part rises before leaving the vault. At the rear, the high
    # canopy extends over central nape locks instead of parting to both sides.
    bridge = high * smooth((root[:, 2] - center[2] - 0.030) / 0.061)
    positions[:, :, 2] += (
        bridge[:, None]
        * 0.017
        * (1 - np.exp(-((distances / 0.027) ** 2)))
        * np.exp(-((distances / 0.096) ** 2))
    )
    # Head-local pinna corridors. A lock reaching helix height must already
    # be turning past its anterior or posterior margin.
    ears = frame.ears.centers[(side > 0).astype(int)]
    radii = frame.ears.radii[(side > 0).astype(int)]
    ear_z = ears[:, 2] + radii[:, 2] + frame.ears.half_spines[(side > 0).astype(int)]
    gate = smooth((ear_z[:, None] + 0.046 - positions[:, :, 2]) / 0.055)
    gate *= smooth(
        (np.abs(positions[:, :, 1] - center[1]) - 0.67 * frame.breadth)
        / (0.27 * frame.breadth)
    )
    anterior_exit = (heavy & (front > 0.49) & high) | (
        (root[:, 2] < ear_z + 0.014) & (root[:, 0] > ears[:, 0])
    )
    exit_sign = np.where(anterior_exit, 1, -1)
    room = (positions[:, :, 0] - ears[:, None, 0]) * exit_sign[:, None]
    zone = np.exp(-(((positions[:, :, 0] - ears[:, None, 0]) / 0.047) ** 4))
    amount = (
        np.maximum(0, radii[:, None, 0] + 0.009 - room)
        * gate
        * zone
        * smooth(distances / 0.039)
    )
    positions[:, :, 0] += amount * exit_sign[:, None]
    lateral = unit(np.cross(tangent, birth_normal))
    # Smooth unequal bends. Half-wave stations are 4–7 cm apart and the
    # lateral excursion is 2–6 mm; the root and its derivative are preserved.
    for i in range(n):
        half = rng.uniform(0.044, 0.069)
        anchor = np.arange(0, distances[-1] + half, half)
        wave = rng.uniform(0.002, 0.0055, len(anchor)) * np.where(
            np.arange(len(anchor)) % 2, 1, -1
        )
        wave[0] = 0
        off = CubicSpline(anchor, wave, bc_type="natural")(distances) * smooth(
            distances / 0.038
        )
        positions[i] += lateral[i] * off[:, None]
    cut = frame.bottom - 0.040 + 0.020 * anterior
    seg = np.linalg.norm(np.diff(positions, axis=1), axis=2)
    arc = np.c_[np.zeros(n), np.cumsum(seg, axis=1)]
    for i in range(n):
        falling = np.flatnonzero((positions[i, :, 2] < cut[i]) & (distances > 0.040))
        if len(falling):
            lengths[i] = min(lengths[i], arc[i, falling[0]])
    return _resample(positions, lengths, knots)


def clearance_corridor(head, frame, surface):
    """Clear the full strip section against the outermost native scalp and pinna.

    A nearest point can sit on the inside fold of an ear. Cast from outside,
    sampling between adjacent rails and longitudinal stations. Lift the entire
    section smoothly so the textured card and every child lane share clearance.
    """
    result = surface.copy()
    center = frame.center.copy()
    center[2] = frame.top - frame.breadth * 1.33
    count, knots, width, _ = surface.shape
    for _ in range(4):
        mid = np.empty((count, 2 * knots - 1, 2 * width - 1, 3))
        mid[:, ::2, ::2] = result
        mid[:, ::2, 1::2] = (result[:, :, 1:] + result[:, :, :-1]) * 0.5
        mid[:, 1::2] = (mid[:, 2::2] + mid[:, :-2:2]) * 0.5
        radial = mid - center
        radial[..., 2] = np.maximum(radial[..., 2], 0) * 0.8
        radial = unit(radial)
        face, _, point = head.query(mid + 0.35 * radial, -radial.reshape(-1, 3))
        gap = ((mid - point.reshape(mid.shape)) * radial).sum(-1)
        margin = 0.00045 + 0.0024 * smooth(np.linspace(0, 1, mid.shape[1]) / 0.075)
        # Reserve a swept shoulder at the nape where neck skin slides during
        # native turns while a follicle follows its own host triangle.
        neck = 0.010 * smooth((frame.bottom + 0.018 - mid[..., 2]) / 0.046)
        need = (
            margin[None, :, None]
            + neck * smooth(np.linspace(0, 1, mid.shape[1]) / 0.18)[None, :, None]
        )
        lack = np.where(face.reshape(gap.shape) >= 0, np.maximum(0, need - gap), 0).max(
            -1
        )
        at = lack[:, ::2].copy()
        at[:, 1:] = np.maximum(at[:, 1:], lack[:, 1::2])
        at[:, :-1] = np.maximum(at[:, :-1], lack[:, 1::2])
        at = np.maximum(at, gaussian_filter1d(at, 1.25, axis=1))
        at[:, 0] = 0
        result += at[:, :, None, None] * radial[:, ::2, ::2]
    return result


def part_sites(part, count, rng):
    """Continuous, stratified arc-length stations on the authored 3D part."""
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(part, axis=0), axis=1))]
    station = (np.arange(count) + rng.uniform(0.12, 0.88, count)) * arc[-1] / count
    return np.column_stack([np.interp(station, arc, col) for col in part.T])


def author_guides(root, output=None, *, strips=188, packets=528, knots=49, seed=7319):
    from .quality import crossings
    from .scalp import Scalp
    from .volume import head_mesh, sources

    root = Path(root)
    output = Path(output or root)
    cfg, _ = sources(root)
    head, uv = head_mesh(cfg)
    scalp = Scalp(head, cfg["perimeter_m"], cfg["part_m"])
    with np.load(Path(cfg["floor"]) / "scan-landmarks.npz") as marks:
        ears = [
            marks[k].reshape(-1, 3)
            for k in marks
            if "ear_" in k
            and any(x in k for x in ("central", "helix", "lobule"))
            and marks[k].size
        ]
    frame = _anatomy(scalp, np.concatenate(ears) if ears else None)
    rng = np.random.default_rng(seed)
    host, bary, roots, side, parent, layers, representative = _families(
        scalp, frame, rng, strips, packets
    )
    vn = _vertex_normals(head)
    idx = representative
    band = layers[idx]
    # Allocate a continuous double bank of actually rooted part ribbons.
    # Remaining canopy ribbons originate over the crown and temporal vault.
    for sign in (-1, 1):
        choice = idx[(band == 2) & (side[idx] == sign)]
        near = np.linalg.norm(roots[choice, None] - scalp.part[None], axis=2).min(1)
        bank = choice[np.argsort(near)[: min(24, len(choice))]]
        # Keep each packet near the follicle territory it already owns.
        bank = bank[np.argsort(-roots[bank, 0])]
        sites = part_sites(scalp.part, len(bank), rng)
        sites[:, 1] += sign * rng.uniform(0.0004, 0.0040, len(bank))
        host[bank], bary[bank], roots[bank] = head.query(sites)
    normal = unit(np.einsum("ni,nij->nj", bary, vn[head.tri[host]]))
    a, b = _LENGTHS[band].T
    # Higher roots have room for longer overlying hair; lower nape roots
    # taper into the same neck-length cut without marching artificially low.
    elevation = np.clip(
        (roots[idx, 2] - frame.bottom) / (frame.top - frame.bottom), 0, 1
    )
    lengths = a + (b - a) * (0.09 + 0.48 * elevation + 0.34 * rng.random(strips))
    peel = np.where(band == 3, rng.uniform(0.002, 0.008, strips), 0)
    centerlines = route(
        frame, roots[idx], normal[idx], band, side[idx], lengths, peel, rng, knots
    )
    s = np.linspace(0, 1, knots)
    # Face each strip along the local scalp fall. A mild crown across the
    # transverse section supplies independent normals and depth to its fibres.
    side_axis = np.empty_like(centerlines)
    normal_axis = np.empty_like(centerlines)
    for j, line in enumerate(centerlines):
        tangent, u, v = frames(line, normal[idx[j]])
        exterior = line - frame.center
        exterior[:, 2] = np.maximum(line[:, 2] - (frame.top - frame.breadth * 1.3), 0)
        outward = unit(exterior - tangent * (exterior * tangent).sum(1, keepdims=True))
        aligned = unit(np.cross(outward, tangent))
        for k in range(1, len(aligned)):
            if aligned[k] @ aligned[k - 1] < 0:
                aligned[k] *= -1
        if aligned[0] @ u[0] < 0:
            aligned *= -1
        side_axis[j] = unit(gaussian_filter1d(aligned, 2, axis=0, mode="nearest"))
        normal_axis[j] = unit(np.cross(tangent, side_axis[j]))
    widths = np.choose(band, [0.018, 0.019, 0.014, 0.004]) * rng.uniform(
        0.82, 1.23, strips
    )
    taper = 1 - 0.91 * smooth((s - 0.52) / 0.48)
    u = np.linspace(-1, 1, 5)
    cols = (
        centerlines[:, :, None]
        + (
            widths[:, None, None, None]
            * 0.5
            * taper[None, :, None, None]
            * u[None, None, :, None]
        )
        * side_axis[:, :, None]
    )
    cols += (
        (0.0015 * (1 - u * u)[None, None, :, None])
        * taper[None, :, None, None]
        * normal_axis[:, :, None]
    )
    # Attach each longitudinal rail to an actual scalp face. The render surface
    # starts just above the skin; the independent LSS follicles start on it.
    rail_h, rail_b, rail_root = head.query(cols[:, 0])
    rail_root = rail_root.reshape(strips, len(u), 3)
    rail_n = head.normal[rail_h].reshape(rail_root.shape)
    seated = rail_root + rail_n * 0.00045
    cols += (seated - cols[:, 0])[:, None] * (1 - smooth(s / 0.18))[None, :, None, None]
    cols = clearance_corridor(head, frame, cols)
    lane = np.empty(packets)
    for j in range(strips):
        rows = np.flatnonzero(parent == j)
        order = np.argsort((roots[rows] - roots[idx[j]]) @ side_axis[j, 0])
        lane[rows[order]] = np.linspace(-0.80, 0.80, len(rows)) if len(rows) > 1 else 0
    loc = (lane + 1) * 2
    i = np.floor(loc).astype(int).clip(0, 3)
    w = (loc - i)[:, None, None]
    on_strip = (1 - w) * cols[parent, :, i] + w * cols[parent, :, i + 1]
    # Bind lanes to nearby native follicles; midshaft and distal geometry come
    # directly from the editable strip, including the cambered section.
    h, bary, starts = head.query(on_strip[:, 0])
    routes = (
        on_strip
        + (starts - on_strip[:, 0])[:, None] * (1 - smooth(s / 0.14))[None, :, None]
    )
    normals = unit(np.einsum("ni,nij->nj", bary, vn[head.tri[h]]))
    output.mkdir(exist_ok=True, parents=True)
    rig = output / "ribbon-rig.npz"
    np.savez_compressed(
        rig,
        surface=cols.astype("f4"),
        layer=band,
        perimeter=scalp.signed,
        centerlines=cols[:, :, 2],
        rail_host=rail_h.reshape(strips, -1),
        rail_bary=rail_b.reshape(strips, -1, 3),
        layers=np.array(LAYERS),
        ear_centers=frame.ears.centers,
        ear_radii=frame.ears.radii,
        ear_spines=frame.ears.half_spines,
    )
    np.savez_compressed(
        output / "layer-guides.npz",
        meso=routes.astype("f4"),
        macro=cols[:, :, 2].astype("f4"),
        parent=parent,
        layer=layers,
        macro_layer=band,
        macro_family=idx,
        lane=lane,
        host=h,
        barycentric=bary,
        root_normal=normals,
        layer_names=np.array(LAYERS),
        heavy_side=frame.heavy_side,
        rig_sha256=fingerprint(rig),
    )
    length = np.linalg.norm(np.diff(routes, axis=1), axis=2).sum(1)
    chord = np.linalg.norm(routes[:, -1] - routes[:, 0], axis=1)
    tangent = unit(routes[:, 1] - routes[:, 0])
    lift = np.degrees(np.arcsin(np.clip((tangent * normals).sum(1), -1, 1)))
    report = {
        "rig_sha256": fingerprint(rig),
        "strips": strips,
        "lanes": packets,
        "reference_policy": "Six views supply art direction and evaluation only. No photo ray or legacy groom enters the rig.",
        "crown_above_native_mm": float(
            (cols[:, :, :, 2].max() - head.xyz[:, 2].max()) * 1000
        ),
        "neutral_guide_crossings": int(crossings(head, routes).sum()),
        "layers": {},
    }
    for j, name in enumerate(LAYERS):
        selected = layers == j
        report["layers"][name] = {
            "length_cm_p10_p50_p90": np.percentile(
                length[selected] * 100, [10, 50, 90]
            ).tolist(),
            "tortuosity_p10_p50_p90": np.percentile(
                (length / chord)[selected], [10, 50, 90]
            ).tolist(),
            "root_lift_deg_p10_p50_p90": np.percentile(
                lift[selected], [10, 50, 90]
            ).tolist(),
        }
    json_file(output / "layer-guides.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(author_guides(p.parse_args().root))
