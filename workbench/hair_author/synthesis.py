"""Expand measured lock sections and photographed root density into bound damp hair curves."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ..strand_binding import GROUPS, rooted, triangle_feet, unit
from ..strand_clearance import Probe, finish_candidate, qualify
from .edits import arc, atomic
from .envelopes import directions

LAYERS = ("underfill", "main", "front", "back")


@dataclass(frozen=True)
class Budget:
    underfill: int = 24500
    main: int = 53500
    front: int = 3350
    back: int = 2420
    guides: int = 2300
    points: int = 24
    seed: int = 42517

    @property
    def render(self):
        return self.underfill + self.main + self.front + self.back


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def allocation(total, weights, minimum=0):
    weights = np.array(weights, dtype=float)
    minimum = np.broadcast_to(np.asarray(minimum, dtype=int), weights.shape)
    spare = total - minimum.sum()
    if spare < 0 or weights.sum() <= 0 or np.any(weights < 0):
        raise ValueError("Insufficient assembly budget for lock families")
    ideal = spare * weights / weights.sum()
    shares = np.floor(ideal).astype(int)
    order = np.argsort(-(ideal - shares), kind="stable")
    shares[order[: spare - shares.sum()]] += 1
    return shares + minimum


def sample_uv(image, uv):
    from scipy.ndimage import map_coordinates

    h, w = image.shape[:2]
    xy = np.array(
        [(1 - np.clip(uv[:, 1], 0, 1)) * (h - 1), np.clip(uv[:, 0], 0, 1) * (w - 1)]
    )
    if image.ndim == 3:
        return np.column_stack(
            [
                map_coordinates(c, xy, order=1, mode="nearest")
                for c in image.transpose(2, 0, 1)
            ]
        )
    return map_coordinates(image, xy, order=1, mode="nearest")


def sample_faces(area, count, rng):
    """Draw uniform-area barycentric points from weighted triangles."""
    host = rng.choice(len(area), count, p=area / area.sum())
    a, b = rng.random((2, count))
    r = np.sqrt(a)
    bary = np.stack([1 - r, r * (1 - b), r * b], axis=1)
    return host, bary


class Follicles:
    """Area-weighted scalp triangle samples with exact barycentrics, independent of UV texel area."""

    def __init__(self, rest, density, flow, part, count, rng):
        tri = rest["triangles"]
        self.v = rest["xyz"]
        self.tri = tri
        xyz = self.v[tri]
        uv = rest["uv"]
        self.face_uv = uv
        self.mask = density
        cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        sizes = np.linalg.norm(cross, axis=1)
        # Boundary triangles can contain the hairline even when their center is outside.
        area = sizes * np.maximum.reduce(
            [sample_uv(density, uv[:, i]) for i in range(3)]
            + [sample_uv(density, uv.mean(1))]
        )
        if area.sum() <= 0:
            raise ValueError("The hairline atlas has no occupied scalp triangles")
        host, bary = sample_faces(area, count, rng)
        root_uv = np.einsum("ni,nij->nj", bary, uv[host])
        weight = sample_uv(density, root_uv)
        valid = np.flatnonzero(weight > 0.01)
        if len(valid) < 3:
            raise ValueError("Density atlas has inadequate support for a bound groom")
        self.host = host[valid].astype("u4")
        self.bind = np.column_stack([bary[valid, 1:], np.zeros(len(valid))]).astype(
            "f4"
        )
        self.uv = root_uv[valid].astype("f4")
        self.density = weight[valid]
        self.p = rooted(self.v, tri, self.host, self.bind)
        self.n = unit(cross[self.host])
        self.tree = cKDTree(self.p)
        part_tree = cKDTree(part)
        part_dist, i = part_tree.query(self.p)
        away = self.p - part[i]
        self.away = unit(away - self.n * np.sum(away * self.n, axis=1)[:, None])
        self.part_dist = part_dist
        axial = sample_uv(flow, self.uv)
        theta = 0.5 * np.arctan2(axial[:, 1], axial[:, 0])
        uv_tangent = np.column_stack([np.cos(theta), np.sin(theta)])
        # UV tangent from the actual mirrored/split face UV, transported in metres.
        uve = uv[self.host, 1:] - uv[self.host, :1]
        basis = np.einsum(
            "nij,njk->nik", np.linalg.pinv(uve), xyz[self.host, 1:] - xyz[self.host, :1]
        )
        self.flow = unit(np.einsum("ni,nij->nj", uv_tangent, basis))
        self.conf = (
            np.clip(axial[:, 2], 0, 1) if axial.shape[1] >= 3 else np.ones(len(valid))
        )

    def jitter(self, ids, rng):
        host = self.host[ids]
        b = self.bind[ids].copy()
        u = np.sqrt(rng.random(len(ids)))
        v = rng.random(len(ids))
        alpha = rng.uniform(0.10, 0.43, len(ids))
        b[:, :2] = (
            b[:, :2] * (1 - alpha[:, None])
            + np.column_stack((u * (1 - v), u * v)) * alpha[:, None]
        )
        uv = np.einsum(
            "ni,nij->nj", np.c_[1 - b[:, :2].sum(1), b[:, :2]], self.face_uv[host]
        ).astype("f4")
        # Preserve independent roots inside the measured density even at a UV boundary.
        outside = sample_uv(self.mask, uv) <= 0.01
        for _ in range(8):
            if not outside.any():
                break
            b[outside, :2] = (b[outside, :2] + self.bind[ids[outside], :2]) * 0.5
            uv[outside] = np.einsum(
                "ni,nij->nj",
                np.c_[1 - b[outside, :2].sum(1), b[outside, :2]],
                self.face_uv[host[outside]],
            )
            outside = sample_uv(self.mask, uv) <= 0.01
        if outside.any():
            b[outside], uv[outside] = self.bind[ids[outside]], self.uv[ids[outside]]
        return host, b, uv, rooted(self.v, self.tri, host, b)

    def choose(self, n, weight, rng):
        weight = np.maximum(weight, 0)
        if np.count_nonzero(weight) < 1:
            raise ValueError("Empty root field for this layer")
        return rng.choice(len(weight), n, p=weight / weight.sum())

    def local(self, lock, n, rng):
        p = np.asarray(lock["points_m"])
        reach = max(0.003, np.median(np.asarray(lock["width_mm"])) * 0.0004)
        idx = np.array(
            self.tree.query_ball_point(p[0], min(0.023, max(0.009, 2 * reach))),
            dtype=int,
        )
        if len(idx) < 12:
            idx = np.atleast_1d(self.tree.query(p[0], k=min(100, len(self.p)))[1])
        d = np.linalg.norm(self.p[idx] - p[0], axis=1)
        w = self.density[idx] * np.exp(-0.5 * ((d - d.min()) / max(reach, 0.004)) ** 2)
        return rng.choice(idx, n, p=w / w.sum())


def metadata(p, attachments, layer, lock, clump, fly, rng):
    host, bind, uv, _ = attachments
    n, k = p.shape[:2]
    upper = 35e-6 if layer >= 2 else 52e-6
    lower = 18e-6 if layer >= 2 else 32e-6
    roots = rng.uniform(lower, upper, (n, 1))
    tips = rng.uniform(4e-6, 8e-6, (n, 1))
    rad = tips + (roots - tips) * (1 - np.linspace(0, 1, k)) ** 0.70
    return {
        "": p.astype("f4"),
        "_radius": rad.astype("f4"),
        "_host": host,
        "_bind": bind,
        "_uv": uv,
        "_silver": rng.random(n) < 0.0045,
        "_roughness": np.clip(rng.normal(0.21, 0.016, n), 0.15, 0.28).astype("f4"),
        "_pigment": np.clip(rng.lognormal(-0.005, 0.11, n), 0.69, 1.39).astype("f4"),
        "_layer": np.full(n, layer, "u1"),
        "_lock": np.broadcast_to(lock, (n,)).astype("i4"),
        "_subclump": np.broadcast_to(clump, (n,)).astype("i2"),
        "_flyaway": np.asarray(fly, bool),
        "_micro_wisp": np.full(n, -1, "i4"),
        "_escape_m": np.zeros(n, "f4"),
    }


def interpolate(axis, values, t):
    arr = np.asarray(values)
    if arr.ndim == 1:
        return np.interp(t, axis, arr)
    return np.stack([np.interp(t, axis, a) for a in arr.T], axis=-1)


def escape_arcs(
    shaft, axis, lateral, depth, width, thickness, clump, root, center, rng
):
    """Arc outside each lock envelope, including pairs/triples sharing a flight path."""
    n, k = shaft.shape[:2]
    selected = rng.random(n) < 0.050
    family = np.full(n, -1, "i4")
    amplitude = np.zeros(n)
    t = np.linspace(0, 1, k)
    ramp = np.sin(np.pi * ease((t - 0.27) / 0.76) * 0.82) ** 1.5
    leader = np.arange(n)
    for ci in np.unique(clump[selected]):
        ix = np.flatnonzero(selected & (clump == ci))
        rng.shuffle(ix)
        pair_count = int(np.ceil(len(ix) * 0.47))
        while pair_count >= 2 and len(ix) >= 2:
            lead = ix[0]
            size = 2 if pair_count == 2 else rng.integers(2, min(3, len(ix)) + 1)
            # Shared micro-wisps use nearby rooted daughters within the same bundle.
            nearest = np.argsort(np.linalg.norm(root[ix] - root[lead], axis=1))[:size]
            members = ix[nearest]
            family[members] = lead
            leader[members] = lead
            ix = np.delete(ix, nearest)
            pair_count -= size
    active = np.flatnonzero(selected)
    if len(active):
        unique = np.unique(leader[active])
        amplitude[unique] = 0.005 + 0.0145 * rng.beta(1.15, 3.8, len(unique))
        amplitude[active] = amplitude[leader[active]]
        source = leader[active]
        original = shaft[active].copy()
        guide = shaft[source]
        transit = ease(t / 0.44)
        # The crown-outward direction is transverse to this section's tangent.
        outward = axis[source] - center
        da = np.sum(outward * lateral[source], axis=2)
        db = np.sum(outward * depth[source], axis=2)
        outward = unit(
            da[:, :, None] * lateral[source] + db[:, :, None] * depth[source]
        )
        la = np.sum(outward * lateral[source], axis=2)
        lb = np.sum(outward * depth[source], axis=2)
        edge = np.sqrt((la * width[source]) ** 2 + (lb * thickness[source]) ** 2)
        from_axis = np.sum((guide - axis[source]) * outward, axis=2)
        lift = (amplitude[active, None] + np.maximum(0, edge - from_axis)) * ramp
        # Retain separate roots with fine (sub-mm) spread toward the shared arc.
        shaft[active] = original + (guide - original) * (0.95 * transit[None, :, None])
        shaft[active] += lift[:, :, None] * outward
    return selected, family, amplitude.astype("f4")


def macro(
    lock, layout, counts, fol, center, k, rng, guide=False, sections=None, support=None
):
    from scipy.interpolate import PchipInterpolator

    p = np.array(lock["points_m"])
    s = arc(p)
    s /= s[-1]
    lateral, depth = directions(p, center)
    angle = np.asarray(lock["twist_rad"])
    a = np.cos(angle[:, None]) * lateral + np.sin(angle[:, None]) * depth
    b = -np.sin(angle[:, None]) * lateral + np.cos(angle[:, None]) * depth
    clearance = np.asarray(lock.get("profile_clearance_scale", np.ones(len(p))))
    wa = np.asarray(lock["width_mm"]) * 0.0005 * clearance
    wb = np.asarray(lock["thickness_mm"]) * 0.0005 * clearance
    n = sum(counts)
    clus = np.repeat(np.arange(len(counts)), counts)
    rng.shuffle(clus)
    ids = fol.local(lock, n, rng)
    t = np.linspace(0, 1, k)[None, :]
    # Each wet bundle has a coherent tip length, low-frequency twist and wave phase.
    # Central fibers reach the donor tip. The periphery dies away progressively
    # within the measured silhouette instead of extending past the source.
    radial = np.sqrt(rng.random(n))[:, None]
    stagger = rng.uniform(0.15, 0.35, len(layout))
    extent = layout[clus, 3] * (1 - stagger[clus] * radial[:, 0] ** 2)
    arc_sample = np.repeat(t, n, axis=0)
    arc_sample[:, 1:-1] += rng.uniform(-0.34, 0.34, (n, k - 2)) / (k - 1)
    u = np.minimum(arc_sample * extent[:, None], 1)
    axis = PchipInterpolator(s, p)(u)
    axis += (
        np.maximum(0, arc_sample * extent[:, None] - 1)[:, :, None]
        * (p[-1] - p[-2])
        / (s[-1] - s[-2])
    )
    A = unit(interpolate(s, a, u))
    B = unit(interpolate(s, b, u))
    w = interpolate(s, wa, u)
    h = interpolate(s, wb, u)
    ph = layout[clus, 2, None]
    twist = 0.028 * np.sin(2 * np.pi * u + ph) * np.sin(np.pi * u)
    section_xy = np.empty((n, k, 2))
    if sections is None:
        section_xy[:] = layout[clus, None, :2]
        border = np.zeros_like(u)
    else:
        tracks, edge_shift, border = sections
        border = interpolate(s, border, u)
        axis += interpolate(s, edge_shift, u) * ease(u / 0.22)[:, :, None]
        for j in range(len(layout)):
            pick = clus == j
            physical = PchipInterpolator(s, tracks[:, j], axis=0)(u[pick])
            section_xy[pick] = physical / np.maximum(
                0.0001, np.stack((w[pick], h[pick]), axis=-1)
            )
    cx, cy = section_xy[:, :, 0], section_xy[:, :, 1]
    # Local spread collapses into an individual bundle tip from 55% onward.
    pinch = 1 - 0.92 * ease((arc_sample - 0.55) / 0.45)
    angle = rng.uniform(0, 2 * np.pi, n)[:, None]
    spread = 0.61 / np.sqrt(len(counts))
    gx = (cx * np.cos(twist) - cy * np.sin(twist)) + spread * radial * np.cos(
        angle
    ) * pinch
    gy = (cx * np.sin(twist) + cy * np.cos(twist)) + spread * radial * np.sin(
        angle
    ) * pinch
    # Independent long and short waves rotate the daughter tangents inside the
    # parent profile. Linear stations sample different points on each smooth arc.
    metres = u * arc(p)[-1]
    strand_phase = rng.uniform(0, 2 * np.pi, (n, 1))
    strand_length = rng.uniform(0.09, 0.18, (n, 1))
    parent_length = 0.145 + 0.025 * np.cos(ph)
    strand_wave = 2 * np.pi * metres / strand_length + strand_phase
    parent_wave = 2 * np.pi * metres / parent_length + ph
    varying = np.sin(np.pi * np.minimum(u / 1.03, 1)) ** 0.58

    # Cap slopes in physical space. Scaling a short wave by a 50-mm crown width
    # introduced >70-degree bends on broad sections with the same intended flow.
    def amplitude(frac, span, period, slope):
        return np.minimum(frac, period * slope / (2 * np.pi * np.maximum(span, 1e-6)))

    gx += varying * (
        amplitude(0.11, w, parent_length, 0.09) * np.sin(parent_wave)
        + amplitude(0.035, w, strand_length, 0.04) * np.sin(strand_wave)
    )
    gy += varying * (
        amplitude(0.10, h, parent_length, 0.07) * np.cos(parent_wave + 0.47)
        + amplitude(0.035, h, strand_length, 0.035) * np.cos(strand_wave)
    )
    lift = ease(u / 0.13)
    shaft = (
        axis + (A * (gx * w)[:, :, None] + B * (gy * h)[:, :, None]) * lift[:, :, None]
    )
    attachments = fol.jitter(ids, rng)
    root = attachments[3]
    normal = fol.n[ids]
    shaft += (root - shaft[:, 0])[:, None, :] * (1 - ease(u / 0.29))[:, :, None]
    shaft += (
        normal[:, None, :]
        * (0.003 * np.sin(np.pi * np.minimum(1, u / 0.35)))[:, :, None]
    )
    if sections is not None and lock["role"] != "hero_wisp":
        # Seat the dense part of a visible rim along its measured hairline.
        influence = np.maximum(
            (1 - ease(u / 0.24)) * 0.70,
            border**1.4 * (1 - ease((u - 0.67) / 0.26)) * 0.90,
        )
        pick = influence > 0.10
        _, near = fol.tree.query(shaft[pick])
        nr = fol.n[near]
        high = ((shaft[pick] - fol.p[near]) * nr).sum(1)
        shaft[pick] -= (
            nr
            * (
                influence[pick]
                * np.maximum(0, high - 0.0008 - 0.0014 * ease(u[pick] / 0.30))
            )[:, None]
        )
    if support is not None:
        from .photo_flow import apply_photo_flow

        shaft = apply_photo_flow(shaft, root, lock, support)
    if lock["role"] == "hero_wisp" and getattr(support, "coat", None) is not None:
        # A traced dark ridge consists of separate fine fibers. Fan a small
        # number of damp sisters through its measured transverse breadth.
        offset = rng.uniform(-1, 1, (n, 1))
        fan = ease(u / 0.22) * (0.5 + np.sin(np.pi * u) ** 2)
        shaft += A * (offset * fan * np.minimum(0.0022, 1.9 * w))[:, :, None]
        shaft += B * (0.36 * offset * fan * h)[:, :, None]
    output = metadata(
        shaft, attachments, 1, lock["lock_id"], clus, np.zeros(n, bool), rng
    )
    if not guide:
        fly, family, amplitude = escape_arcs(
            shaft, axis, A, B, w, h, clus, root, center, rng
        )
        output["_flyaway"], output["_micro_wisp"], output["_escape_m"] = (
            fly,
            family,
            amplitude,
        )
    if not guide and fly.any():
        radii = output["_radius"][fly]
        tip = radii[:, -1:]
        roots = radii[:, :1]
        factor = (np.minimum(roots, 37e-6) - tip) / (roots - tip)
        output["_radius"][fly] = tip + (radii - tip) * factor
    shaft[:, 0] = root
    output[""] = shaft.astype("f4")
    return output


def short_layer(layer, n, fol, part, locks, probe, k, rng):
    p = fol.p
    weight = fol.density
    front = (p[:, 0] - np.median(p[:, 0])) / max(0.001, np.ptp(p[:, 0]))
    low = 1 - (p[:, 2] - np.quantile(p[:, 2], 0.03)) / max(0.001, np.ptp(p[:, 2]))
    if layer == 0:
        w = weight * (1 + 0.70 * np.exp(-0.5 * (fol.part_dist / 0.009) ** 2))
    else:
        edge = np.maximum(0.045, 4 * weight * (1 - weight))
        sector = (
            ease((front + 0.22) / 0.34) if layer == 2 else ease((0.15 - front) / 0.32)
        )
        w = weight**0.5 * edge**2 * sector * (0.12 + np.clip(low, 0, 1) ** 1.4)
    ids = fol.choose(n, w, rng)
    attachments = fol.jitter(ids, rng)
    root = attachments[3]
    axis = fol.flow[ids]
    normal = fol.n[ids]
    paths = [np.array(l["points_m"]) for l in locks]
    root_tree = cKDTree(np.vstack(paths))
    _, near = root_tree.query(root)
    tangent = unit(np.vstack([np.gradient(a, axis=0) for a in paths])[near])
    preferred = unit(0.68 * tangent + 0.48 * fol.away[ids])
    axis = np.where((axis * preferred).sum(1)[:, None] < 0, -axis, axis)
    tangent = unit(axis * fol.conf[ids, None] + preferred * (1 - fol.conf[ids, None]))
    tangent = unit(tangent - normal * (tangent * normal).sum(1)[:, None])
    if hasattr(fol, "canopy"):
        # The first few millimetres at the front hairline grow into the cap.
        # Determine the sign of the photographed axis from occupied neighbours,
        # so a high-confidence horizontal edge cannot lay the undercoat on skin.
        xyz = fol.p[ids]
        _, ahead = fol.tree.query(xyz + tangent * 0.005)
        _, behind = fol.tree.query(xyz - tangent * 0.005)
        reverse = (
            (weight[ids] < 0.67)
            & (front[ids] > 0.12)
            & (weight[behind] > weight[ahead] + 0.06)
        )
        tangent[reverse] *= -1
    # Part crossing occurs locally at the ridge, not by stripping out follicles.
    if layer == 0:
        opposite = (fol.part_dist[ids] < 0.008) & (rng.random(n) < 0.31)
        tangent[opposite] *= -1
        if hasattr(fol, "underfill_tangent"):
            tangent = fol.underfill_tangent(ids, tangent, normal, rng)
    cross = unit(np.cross(normal, tangent))
    xi = np.linspace(0, 1, 7)[None, :]
    length = rng.uniform(
        *(
            ((0.060, 0.104) if hasattr(fol, "canopy") else (0.029, 0.071))
            if layer == 0
            else (0.004, 0.019)
            if layer == 2
            else (0.009, 0.034)
        ),
        n,
    )
    end = length[:, None] * xi
    pilot = (
        root[:, None, :]
        + tangent[:, None, :] * end[:, :, None]
        + cross[:, None, :]
        * (0.16 * end * np.sin(np.pi * xi) * rng.uniform(-1, 1, n)[:, None])[:, :, None]
    )
    host = probe.query(fol.v, fol.tri, pilot)
    tr = fol.v[fol.tri[host]]
    feet, bary = triangle_feet(pilot.reshape(-1, 3), tr.reshape(-1, 3, 3))
    normals = unit(np.cross(tr[:, :, 1] - tr[:, :, 0], tr[:, :, 2] - tr[:, :, 0]))
    clearance = 0.00048 * (1 - np.exp(-xi / 0.065)) + (
        rng.uniform(0.0012, 0.0054, n)[:, None]
        if layer == 0
        else rng.uniform(0.00045, 0.0025, n)[:, None]
    ) * np.sin(np.pi * xi * 0.8)
    arcpts = feet.reshape(pilot.shape) + normals * clearance[:, :, None]
    arcpts[:, 0] = root
    from scipy.interpolate import PchipInterpolator

    # A long underfill curve crossing a hairline otherwise drapes over the bare ear
    # or forehead. Find the first UV threshold crossing along the true surface path.
    pilot_uv = np.einsum("ni,nij->nj", bary, fol.face_uv[host.ravel()])
    mask = getattr(fol, "canopy", fol.mask) if layer == 0 else fol.mask
    density = sample_uv(mask, pilot_uv).reshape(n, -1)
    density[:, 0] = sample_uv(fol.mask, attachments[2])
    edge_weight = (
        rng.uniform(0.09, 0.25, (n, 1))
        if hasattr(fol, "canopy")
        else np.full((n, 1), 0.025)
    )
    low_support = density[:, 1:] < edge_weight
    edge = np.argmax(low_support, axis=1)
    rows = np.arange(n)
    boundary_rows = rows[low_support.any(1)]
    terminal = np.ones(n)
    if len(boundary_rows):
        # Refine the bracket on actual scalp triangles, including UV-chart seams.
        lo = np.zeros(len(boundary_rows))
        hi = np.ones(len(boundary_rows))
        e = edge[boundary_rows]
        surface = feet.reshape(pilot.shape)
        start, end = surface[boundary_rows, e], surface[boundary_rows, e + 1]
        for _ in range(5):
            fraction = (lo + hi) * 0.5
            q = start + (end - start) * fraction[:, None]
            faces = probe.query(fol.v, fol.tri, q[:, None])[:, 0]
            _, coordinates = triangle_feet(q, fol.v[fol.tri[faces]])
            uv = np.einsum("ni,nij->nj", coordinates, fol.face_uv[faces])
            inside = sample_uv(mask, uv) >= edge_weight[boundary_rows, 0]
            lo = np.where(inside, fraction, lo)
            hi = np.where(inside, hi, fraction)
        terminal[boundary_rows] = (e + lo) / (xi.shape[1] - 1)
    # Individual baby tips can extend several millimetres onto the photographed fade.
    fringe = rng.uniform(0.0005, 0.0025 if layer == 0 else 0.005, n)
    terminal = np.where(
        low_support.any(1), np.minimum(1, terminal + fringe / length), 1
    )
    t = terminal[:, None] * np.linspace(0, 1, k)
    # Per-strand PCHIP evaluation; each root/tip keeps its full native point count.
    cubic = PchipInterpolator(xi[0], arcpts, axis=1).c
    spans = np.minimum((t * (xi.shape[1] - 1)).astype(int), xi.shape[1] - 2)
    dx = (t - xi[0, spans])[:, :, None]
    a, b, c, d = cubic[:, spans, rows[:, None], :]
    shaft = d + dx * (c + dx * (b + dx * a))
    return metadata(shaft, attachments, layer, -1, -1, np.zeros(n, bool), rng)


def assemble(
    rest,
    locks,
    origin,
    density,
    flow,
    part,
    budget=Budget(),
    roughness=0.21,
    *,
    support=None,
    training_folder=None,
):
    """Numerical authoring entry. Fixture budgets are accepted here for cheap known-geometry tests."""
    rng = np.random.default_rng(budget.seed)
    fol = Follicles(rest, density, flow, part, max(12000, budget.render * 5), rng)
    fol.training_folder = training_folder
    if (
        training_folder is not None
        and (Path(training_folder) / "canopy-support.png").is_file()
    ):
        fol.canopy = (
            np.array(
                Image.open(Path(training_folder) / "canopy-support.png").convert("L"),
                dtype="f4",
            )
            / 255
        )
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    coat = getattr(support, "coat", None)
    if coat is not None:
        coat.set_follicles(fol)
    mass = []
    layouts = []
    for lock in locks:
        w = np.asarray(lock["width_mm"])
        d = np.asarray(lock["thickness_mm"])
        weight = max(0.3, np.percentile(w, 68)) * np.sqrt(max(0.25, np.mean(d)))
        if lock["role"] == "hero_wisp":
            weight = max(0.02, weight) * 0.65
        mass.append(weight)
    if support is not None:
        # Allocate for the original *visible* physical breadth represented by the
        # lock, including thin nape panels whose small thickness suppresses volume.
        widths = np.array(
            [
                support.visible_area[l["lock_id"]]
                / max(0.012, arc(np.asarray(l["points_m"]))[-1])
                if l["lock_id"] < len(support.visible_area) and l["role"] != "hero_wisp"
                else 0
                for l in locks
            ]
        )
        rates = widths / np.maximum(0.01, mass)
        visible = rates > 0
        if visible.any():
            scale = np.ones(len(mass))
            scale[visible] = np.clip(
                rates[visible] / np.median(rates[visible]), 0.55, 2.8
            )
            mass = np.array(mass) * (0.50 + 0.50 * scale)
    med = np.median(mass)
    subcounts = []
    for i, lock in enumerate(locks):
        # Cross-section shape evolves coherently within a lock, including its outermost sub-bundles.
        C = (
            3
            if lock["role"] == "hero_wisp"
            else int(np.clip(np.rint(3 + 2 * np.sqrt(mass[i] / med)), 3, 8))
        )
        subcounts.append(C)
    short_guides = np.maximum(
        3, np.rint(np.array([0.12, 0.03, 0.03]) * budget.guides).astype(int)
    )
    main_guide_budget = budget.guides - int(short_guides.sum())
    subcounts = np.asarray(subcounts)
    if main_guide_budget < 9 * len(locks):
        raise ValueError(
            "Insufficient guides for three XPBD neighbours per physical bundle"
        )
    while subcounts.sum() * 3 > main_guide_budget:
        subcounts[np.argmax(subcounts)] -= 1
    for C in subcounts:
        phi = rng.uniform(-np.pi, np.pi) + 2.39996 * np.arange(C)
        radial = 0.88 * np.sqrt((np.arange(C) + 0.45) / C)
        layouts.append(
            np.stack(
                [
                    radial * np.cos(phi),
                    radial * np.sin(phi),
                    rng.uniform(0, 2 * np.pi, C),
                    rng.uniform(0.90, 1.0, C),
                ],
                1,
            )
        )
    mass = np.array(mass)
    if coat is not None:
        # Allocation follows each region's measured hair-bearing surface area.
        amounts = np.array([len(coat.roots.get(l["lock_id"], ())) for l in locks])
        active = amounts > 0
        mass[active] = amounts[active] / amounts[active].sum() * mass.sum()
        for i, lock in enumerate(locks):
            if lock["role"] == "hero_wisp":
                width = float(np.median(lock["width_mm"]))
                mass[i] = max(mass[i], mass.sum() * width / (budget.main * 0.014))
    counts = allocation(
        budget.main, mass, minimum=np.array([max(6, len(l) * 2) for l in layouts])
    )
    per_family = min(4, main_guide_budget // subcounts.sum())
    gcounts = allocation(main_guide_budget, mass, minimum=per_family * subcounts)
    main = []
    guides = [
        short_layer(i, n, fol, part, locks, probe, budget.points, rng)
        for i, n in zip((2, 3), short_guides[1:])
    ]
    for lock, layout, m, g in zip(locks, layouts, counts, gcounts):
        if coat is not None and lock["role"] != "hero_wisp":
            for batches, size, minimum, guide in (
                (main, m, 1, False),
                (guides, g, 3, True),
            ):
                counts = allocation(size, np.ones(len(layout)), minimum)
                batches.append(
                    coat.bundle(lock, layout, counts, fol, budget.points, rng, guide)
                )
            continue
        sections = (
            support.sections(lock, origin, layout) if support is not None else None
        )
        main.append(
            macro(
                lock,
                layout,
                allocation(m, np.ones(len(layout)), 1),
                fol,
                origin,
                budget.points,
                rng,
                sections=sections,
                support=support,
            )
        )
        guides.append(
            macro(
                lock,
                layout,
                allocation(g, np.ones(len(layout)), 3),
                fol,
                origin,
                budget.points,
                rng,
                True,
                sections=sections,
                support=support,
            )
        )
    if training_folder is not None and coat is None:
        from .coverage_deficit import underfill

        cover = underfill(
            fol, part, locks, main, probe, budget.underfill, budget.points, rng
        )
        cover_guides = underfill(
            fol,
            part,
            locks,
            main,
            probe,
            int(short_guides[0]),
            budget.points,
            rng,
            guide=True,
        )
    else:
        cover = short_layer(
            0, budget.underfill, fol, part, locks, probe, budget.points, rng
        )
        cover_guides = short_layer(
            0, short_guides[0], fol, part, locks, probe, budget.points, rng
        )
    main.insert(0, cover)
    guides.insert(0, cover_guides)
    batches = [
        main,
        [short_layer(2, budget.front, fol, part, locks, probe, budget.points, rng)],
        [short_layer(3, budget.back, fol, part, locks, probe, budget.points, rng)],
        guides,
    ]
    result = {
        name + key: np.concatenate([group[key] for group in groups])
        for name, groups in zip(GROUPS, batches)
        for key in groups[0]
    }
    for name in GROUPS:
        result[name + "_roughness"] += roughness - 0.21
    return result


def seat_native_profiles(data, rest, probe, center=None, *, trace_limit=None):
    """Seat interpolated source sections on the admissible side of the actual host."""
    from scipy.ndimage import gaussian_filter1d

    from ..skin_transfer import cast
    from ..strand_clearance import check
    from .projection import Mesh

    v, t = rest["xyz"], rest["triangles"]
    shell = Mesh(v, t)
    if center is None:
        center = np.median(v, axis=0)
    counts = {}
    for name in ("HairMain", "Guides"):
        selected = np.flatnonzero(data[name + "_layer"] == 1)
        max_shift = 0.0
        rerouted = 0
        adjusted = 0
        for indices in np.array_split(selected, max(1, len(selected) // 1800)):
            if not len(indices):
                continue
            p = data[name][indices]
            host = probe.query(v, t, p)
            tri = v[t[host]]
            feet, _ = triangle_feet(p.reshape(-1, 3), tri.reshape(-1, 3, 3))
            normal = unit(
                np.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0])
            )
            signed = ((p - feet.reshape(p.shape)) * normal).sum(2)
            travel = np.pad(
                np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2), axis=1),
                ((0, 0), (1, 0)),
            )
            margin = np.minimum(0.0009, 0.20 * travel)
            lack = np.maximum(0, margin - signed)
            lack[:, 0] = 0
            smooth = gaussian_filter1d(
                normal * lack[:, :, None], 0.72, axis=1, mode="nearest"
            )
            # Smoothing may ease below the surface at a convex ear rim. Enforce
            # the original signed clearance after spreading it to adjacent stations.
            dis = (
                smooth
                + normal * np.maximum(0, lack - (smooth * normal).sum(2))[:, :, None]
            )
            dis[:, 0] = 0
            adjusted += int(np.count_nonzero((lack > 1e-6).any(1)))
            if trace_limit is not None:
                dis *= np.minimum(
                    1, trace_limit / np.maximum(1e-9, np.linalg.norm(dis, axis=2))
                )[:, :, None]
            lifted = p + dis
            rad = data[name + "_radius"][indices]
            root_host = data[name + "_host"][indices]
            # Two points can be individually outside on opposite sides of a thin
            # ear fold. Resolve the entire obstructed chord on one outward side.
            for _ in range(2):
                bad, _ = check(probe, lifted, rad, root_host, v, t)
                rows, cols = np.nonzero(bad)
                if not len(rows):
                    break
                start = lifted[rows, cols]
                end = lifted[rows, cols + 1]
                q = (
                    start[:, None, :]
                    + np.linspace(0, 1, 11)[None, :, None] * (end - start)[:, None, :]
                )
                direction = unit(q - center)
                far = np.ptp(v, axis=0).max() * 1.5
                hits, _, dist = cast(
                    shell.scene,
                    (q + far * direction).reshape(-1, 3),
                    -direction.reshape(-1, 3),
                )
                required = (
                    np.where(hits >= 0, far - dist + 0.0012, 0)
                    .reshape(q.shape[:2])
                    .max(1)
                )
                outward = np.zeros(lifted.shape[:2])
                for j in (0, 1):
                    np.maximum.at(outward, (rows, cols + j), np.maximum(0, required))
                outward = np.maximum(
                    outward, gaussian_filter1d(outward, 0.65, axis=1, mode="nearest")
                )
                outward[:, 0] = 0
                if trace_limit is not None:
                    outward = np.minimum(outward, trace_limit)
                raised = unit(lifted - center) * outward[:, :, None]
                rerouted += len(np.unique(rows[outward[rows, cols + 1] > 0.00001]))
                lifted += raised
            data[name][indices] = lifted
            max_shift = max(max_shift, float(np.linalg.norm(lifted - p, axis=2).max()))
        counts[name] = {
            "shafts": adjusted,
            "chord_reroutes": rerouted,
            "max_mm": 1000 * max_shift,
        }
    return counts


def family_keys(data, name):
    return np.column_stack(
        [data[name + key] for key in ("_layer", "_lock", "_subclump")]
    ).astype(int)


def repair_sparse_guides(data):
    """Retain three independent XPBD roots in a family after individual contact trims."""
    guide_keys = family_keys(data, "Guides")
    counts = {}
    for row in guide_keys:
        key = tuple(row)
        counts[key] = counts.get(key, 0) + 1
    supplements = []
    for name in GROUPS[:-1]:
        keys = family_keys(data, name)
        for key in np.unique(keys, axis=0):
            need = 3 - counts.get(tuple(key), 0)
            if need <= 0:
                continue
            indices = np.flatnonzero(np.all(keys == key, axis=1))
            stable = indices[~data[name + "_flyaway"][indices]]
            if len(stable) < need:
                raise ValueError(
                    f"Insufficient collision-free guides or shafts in {name}, {key.tolist()}"
                )
            # Qualified render shafts are legitimate guide rest shapes. Sample separate
            # follicle sites across the family rather than making copies of one guide.
            roots = data[name][stable, 0]
            delta = np.linalg.norm(roots - np.mean(roots, axis=0), axis=1)
            selected = [delta.argmin()]
            distance = np.linalg.norm(roots - roots[selected[0]], axis=1)
            for _ in range(need - 1):
                pick = distance.argmax()
                selected.append(pick)
                distance = np.minimum(
                    distance, np.linalg.norm(roots - roots[pick], axis=1)
                )
            supplements.append((name, stable[selected]))
    if supplements:
        for key in [k for k in data if k == "Guides" or k.startswith("Guides_")]:
            suffix = key[len("Guides") :]
            data[key] = np.concatenate(
                [data[key]] + [data[n + suffix][ix] for n, ix in supplements]
            )
    return sum(len(ix) for _, ix in supplements)


def guide_bindings(data):
    """Exact three-neighbour rest weights within the same lock and physical sub-bundle."""
    out = {}
    guide = data["Guides"]
    for name in GROUPS[:-1]:
        n = len(data[name])
        ids = np.empty((n, 3), "u4")
        weights = np.empty((n, 3), "f4")
        fiber = data[name]

        def descriptor(curves):
            root = curves[:, 0]
            mid = curves[:, curves.shape[1] // 2] - root
            tip = curves[:, -1] - root
            return np.column_stack([root, 0.28 * mid, 0.40 * tip])

        gf = family_keys(data, "Guides")
        sf = family_keys(data, name)
        for f in np.unique(sf, axis=0):
            rows = np.flatnonzero(np.all(sf == f, 1))
            match = np.flatnonzero(np.all(gf == f, 1))
            if len(match) < 3:
                raise ValueError(
                    f"Fewer than three surviving guides for {name} family {f.tolist()}"
                )
            dist, indices = cKDTree(descriptor(guide[match])).query(
                descriptor(fiber[rows]), k=3
            )
            ids[rows] = match[indices]
            inv = 1 / np.maximum(dist, 1e-8) ** 2
            weights[rows] = inv / inv.sum(1)[:, None]
        out[name + "_guides"] = ids
        out[name + "_guide_weights"] = weights
    return out


def motion(case, rest):
    file = Path(case["native_poses"])
    with np.load(file) as poses:
        names = ["head-turn-35", "speech-frame"]
        if "blink_head" in poses:
            names.append("blink")
        result = {"neutral": rest["xyz"], **{k: poses[k + "_head"] for k in names}}
    if any(
        p.shape != rest["xyz"].shape or not np.isfinite(p).all()
        for p in result.values()
    ):
        raise ValueError(
            "Motion sample and signed LOD0 positions differ in shape or contain non-finite values"
        )
    return result


def source_fingerprint(folder, doc):
    from .geometry import fit_views

    case_path = folder / "case.json"
    case = json.loads(case_path.read_text()) if case_path.exists() else {}
    guide_report = (
        "guide-measurement.json" if case.get("scan_carve") else "refinement-report.json"
    )
    label = doc["face_labels"]
    if Path(label).name != label:
        raise ValueError(
            "Face labels must name the manifest revision in this authoring folder"
        )
    return {
        n: sha(folder / n)
        for n in (
            "locks.json",
            "hairline_density.png",
            "parting.json",
            "scalp-flow-uv.npy",
            "geometry.npz",
            "cameras.json",
            *(
                f"refs/{view}_{suffix}"
                for view in fit_views(folder)
                for suffix in ("mask.png", "orientation.npy", "confidence.npy")
            ),
            "appearance-calibration.json",
            label,
            guide_report,
            *(
                n
                for n in ("canopy-support.png", "root-shadow.png")
                if (folder / n).is_file()
            ),
        )
    }


def synthesize(folder):
    folder = Path(folder)
    case = json.loads((folder / "case.json").read_text())
    doc = json.loads((folder / "locks.json").read_text())
    fingerprint = source_fingerprint(folder, doc)
    pose_hash = sha(case["native_poses"])
    dna_hash = sha(case["dna"])
    with np.load(folder / "geometry.npz") as z:
        rest = {k: z[k] for k in ("xyz", "triangles", "uv")}
    density = (
        np.array(Image.open(folder / "hairline_density.png").convert("L"), dtype="f4")
        / 255
    )
    flow = np.load(folder / "scalp-flow-uv.npy")
    part = np.asarray(json.loads((folder / "parting.json").read_text())["points_m"])
    from .bundle_paths import BundleSupport
    from .photo_flow import make_photo_flow

    with np.load(folder / "geometry.npz") as geom:
        volume = (geom["hair_xyz"], geom["hair_tri"])
        support = BundleSupport(
            folder,
            rest,
            doc["locks"],
            volume,
            np.load(folder / doc["face_labels"]),
        )
        make_photo_flow(folder, support, volume)
        if case.get("scan_carve"):
            from .surface_coat import SurfaceCoat

            support.coat = SurfaceCoat(
                volume[0], doc["profile_frame"]["origin_m"], doc["locks"], support
            )
    data = assemble(
        rest,
        doc["locks"],
        np.asarray(doc["profile_frame"]["origin_m"]),
        density,
        flow,
        part,
        support=support,
        training_folder=folder,
        roughness=json.loads((folder / "appearance-calibration.json").read_text())[
            "cycles"
        ]["roughness"],
    )
    seated = seat_native_profiles(
        data,
        rest,
        Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe"),
        np.asarray(doc["profile_frame"]["origin_m"]),
        trace_limit=0.003 if case.get("scan_carve") else None,
    )
    poses = motion(case, rest)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".strand-build-") as tmp:
        stage = Path(tmp)
        np.savez(stage / "bound.npz", **data)
        if case.get("scan_carve"):
            # Preserve the exact pre-repair arm for stage bisection. It can be
            # previewed in isolation but cannot satisfy export qualification.
            construction = folder / "construction"
            construction.mkdir(exist_ok=True)
            import shutil

            shutil.copyfile(stage / "bound.npz", construction / "forming.npz")
            os.replace(construction / "forming.npz", construction / "bound.npz")
            atomic(
                construction / "construction.json",
                json.dumps(
                    {
                        "bound_sha256": sha(construction / "bound.npz"),
                        "dna_sha256": dna_hash,
                        "surface_seat": seated,
                        "sources": fingerprint,
                    },
                    indent=2,
                ).encode(),
            )
        del data
        report = qualify(
            stage,
            rest,
            poses,
            repair=True,
            maximum_repair_m=0.003 if case.get("scan_carve") else None,
        )
        if not report["passed"]:
            if case.get("scan_carve"):
                atomic(
                    construction / "repair.json", json.dumps(report, indent=2).encode()
                )
            finish_candidate(stage, rest, poses, maximum_trim_fraction=0.045)
        else:
            os.replace(stage / "clearance-candidate.npz", stage / "bound.npz")
        with np.load(stage / "bound.npz") as file:
            data = dict(file)
        stretched = {}
        if case.get("scan_carve"):
            for group in GROUPS:
                lengths = np.linalg.norm(np.diff(data[group], axis=1), axis=2)
                keep = lengths.max(1) < np.maximum(
                    0.025, 5 * np.median(lengths, axis=1)
                )
                stretched[group] = np.flatnonzero(~keep).tolist()
                if not keep.all():
                    if keep.mean() < 0.995:
                        raise ValueError(f"Excessive segment stretch in {group}")
                    for key in data:
                        if key == group or key.startswith(group + "_"):
                            data[key] = data[key][keep]
        try:
            supplemented = repair_sparse_guides(data)
        except ValueError as error:
            hold = {
                "reason": str(error),
                "sources": fingerprint,
                "surface_seat": seated,
            }
            for name in ("clearance-candidate.json", "intersection-trim.json"):
                if (stage / name).exists():
                    hold[name] = json.loads((stage / name).read_text())
            atomic(folder / "synthesis-hold.json", json.dumps(hold, indent=2).encode())
            raise
        if supplemented or any(stretched.values()):
            np.savez(stage / "bound.npz", **data)
        final = qualify(stage, rest, poses)
        if not final["passed"]:
            raise ValueError("The final posed hair has scalp or face penetrations")
        guide = guide_bindings(data)
        np.savez(stage / "guide-bindings.npz", **guide)
        layers = np.bincount(
            np.concatenate([data[k + "_layer"] for k in GROUPS[:-1]]), minlength=4
        )
        segments = sum(len(data[k]) * (data[k].shape[1] - 1) for k in GROUPS)
        if not (
            15000 <= layers[0] <= 25000
            and 45000 <= layers[1] <= 65000
            and 4000 <= sum(layers[2:]) <= 8000
            and 60000 <= sum(layers) <= 95000
            and 1500 <= len(data["Guides"]) <= 3000
            and segments <= 2_000_000
        ):
            raise ValueError(
                f"Post-clearance layers fall outside the production budget: {layers}"
            )
        root_errors = {
            k: float(
                np.linalg.norm(
                    data[k][:, 0]
                    - rooted(
                        rest["xyz"],
                        rest["triangles"],
                        data[k + "_host"],
                        data[k + "_bind"],
                    ),
                    axis=1,
                ).max()
                * 1000
            )
            for k in GROUPS
        }
        if max(root_errors.values()) > 0.001:
            raise ValueError(f"Lost a scalp attachment: {root_errors}")
        flyaways = data["HairMain_flyaway"]
        fraction = float(flyaways.sum() / layers.sum())
        if not 0.03 <= fraction <= 0.06:
            raise ValueError(f"Escaping fibers outside 3â€“6% budget: {fraction:.3%}")
        if not (stage / "intersection-trim.json").exists():
            counts = {
                g: {
                    "initial": len(data[g]),
                    "retained": len(data[g]),
                    "removed_source_indices": [],
                }
                for g in GROUPS
            }
            atomic(
                stage / "intersection-trim.json", json.dumps(counts, indent=2).encode()
            )
        families = {
            int(i): len(
                np.unique(data["HairMain_subclump"][data["HairMain_lock"] == i])
            )
            for i in np.unique(data["HairMain_lock"])
            if i >= 0
        }
        if set(families) != {int(l["lock_id"]) for l in doc["locks"]} or not all(
            3 <= n <= 8 for n in families.values()
        ):
            raise ValueError(
                "A measured macro lock lost its authored sub-bundles during qualification"
            )
        result = {
            "subclumps_by_lock": families,
            "sources": fingerprint,
            "locks_sha256": fingerprint["locks.json"],
            "density_sha256": fingerprint["hairline_density.png"],
            "parting_sha256": fingerprint["parting.json"],
            "bound_sha256": sha(stage / "bound.npz"),
            "guide_bindings_sha256": sha(stage / "guide-bindings.npz"),
            "native_poses_sha256": pose_hash,
            "dna_sha256": dna_hash,
            "clearance_sha256": sha(stage / "clearance.json"),
            "root_max_mm": root_errors,
            "layers": dict(zip(LAYERS, map(int, layers))),
            "flyaway_count": int(flyaways.sum()),
            "flyaway_fraction": fraction,
            "micro_wisp_fibers": int((data["HairMain_micro_wisp"] >= 0).sum()),
            "guides": len(data["Guides"]),
            "guides_recovered_from_qualified_shafts": supplemented,
            "total_segments": segments,
            "surface_seat": seated,
            "post_clearance_stretch_culls": stretched,
        }
        if (
            any(sha(folder / n) != v for n, v in fingerprint.items())
            or sha(case["native_poses"]) != pose_hash
            or sha(case["dna"]) != dna_hash
        ):
            raise ValueError("Authoring guides changed during synthesis")
        for n in (
            "bound.npz",
            "guide-bindings.npz",
            "clearance.json",
            "clearance-candidate.json",
            "intersection-trim.json",
        ):
            if (stage / n).exists():
                os.replace(stage / n, folder / n)
        atomic(folder / "synthesis.json", json.dumps(result, indent=2).encode())
    return result
