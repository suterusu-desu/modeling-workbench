"""Place scalp underfill by measured finite-shaft coverage in calibrated views."""

import copy

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

from .geometry import fit_views
from .projection import Mesh, read_json


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-12)


class CoverageView:
    """Neutral scalp depth and projected physical strand area on a roughly millimetre grid."""

    def __init__(self, mesh, follicles, basis, toward, source=None):
        self.basis = _unit(np.asarray(basis, float))
        self.view = _unit(np.asarray(toward, float))
        xy = follicles @ self.basis.T
        lo, hi = xy.min(0) - 0.006, xy.max(0) + 0.006
        self.scale = min(1400.0, 320 / (hi - lo).max())
        self.matrix = self.basis * self.scale
        self.origin = -lo * self.scale
        w, h = np.ceil((hi - lo) * self.scale).astype(int) + 1
        camera = {
            "toward_camera": self.view,
            "projection": np.c_[self.matrix, self.origin],
        }
        _, self.depth = mesh.raster(camera, (0, 0, int(w), int(h)))
        self.target = np.isfinite(self.depth)
        self.photographed = bool(source)
        if source:
            source_cam, mask = source
            yy, xx = np.indices(self.depth.shape)
            plane = (
                np.column_stack([xx.ravel(), yy.ravel()]) - self.origin
            ) @ np.linalg.pinv(self.matrix).T
            pos = (
                plane
                + np.where(self.target, self.depth, 0).ravel()[:, None] * self.view
            )
            m = np.asarray(source_cam["projection"])
            ix, iy = np.rint(pos @ m[:, :3].T + m[:, 3]).astype(int).T
            actual = (ix >= 0) & (ix < mask.shape[1]) & (iy >= 0) & (iy < mask.shape[0])
            self.target &= (
                actual
                & mask[iy.clip(0, mask.shape[0] - 1), ix.clip(0, mask.shape[1] - 1)]
            ).reshape(h, w)
        self.mass = np.zeros((h, w), np.float32)
        self.interior = distance_transform_edt(self.target) / self.scale

    def index(self, p, tolerance):
        xy = np.rint(p @ self.matrix.T + self.origin).astype(np.int32)
        h, w = self.depth.shape
        x, y = xy[..., 0], xy[..., 1]
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x = x.clip(0, w - 1)
        y = y.clip(0, h - 1)
        visible = (
            valid & self.target[y, x] & (p @ self.view >= self.depth[y, x] - tolerance)
        )
        return y * w + x, visible

    def deposit(self, points, radii, samples=4):
        h, w = self.mass.shape
        # Integrated projected shaft area in physical pixel units. A group of nearly
        # coincident fibers increases optical depth without equally enlarging coverage.
        for begin in range(0, len(points), 4096):
            p = points[begin : begin + 4096]
            r = radii[begin : begin + 4096]
            delta = np.diff(p, axis=1)
            length = np.linalg.norm(delta @ self.matrix.T, axis=-1)
            for f in (np.arange(samples) + 0.5) / samples:
                q = p[:, :-1] + f * delta
                idx, see = self.index(q, 0.00035)
                area = (
                    (2 * self.scale / samples)
                    * length
                    * ((1 - f) * r[:, :-1] + f * r[:, 1:])
                )
                mass = np.bincount(idx[see], weights=area[see], minlength=h * w)
                self.mass += mass.reshape(h, w).astype(np.float32)

    def missing(self):
        # Beer coverage of a finite optical footprint. Blend two patch sizes so a
        # thin parting and a broader crown opening can both influence distribution.
        sig = max(0.7, self.scale * 0.0018)
        local = gaussian_filter(self.mass, sig)
        surrounding = gaussian_filter(self.mass, 7.0 * sig)
        # Isolated holes enclosed by overlapping locks deserve more of the fixed
        # budget than an entire sparsely covered boundary region. A log ratio
        # is comparable between the crown and flatter, denser projected sides.
        hole = np.maximum(0.0, np.log((surrounding + 0.35) / (local + 0.35)))
        return (0.75 * np.exp(-local * 0.65) + 0.25 * np.exp(-surrounding * 0.65)) * (
            0.45 + 2.8 * hole
        )


def follicle_transition(density, support, valid):
    """Fair the photographed boundary within its supported UV island."""
    from scipy.ndimage import gaussian_filter

    sigma = max(1.0, min(density.shape) * 0.003)
    coverage = gaussian_filter(valid.astype("f4"), sigma)
    smooth = gaussian_filter(density * valid, sigma) / np.maximum(coverage, 1e-7)
    # Fade the correction out in the measured interior and on exposed skin.
    weight = np.clip(4 * support * (1 - support), 0, 1)
    return np.where(valid & (support > 0), density + weight * (smooth - density), 0)


def scalp_interior(density, support, valid):
    """Canopy may span low-contact lock boundaries only on documented hair-bearing skin."""
    from scipy.ndimage import grey_closing

    radius = max(2, round(min(density.shape) * 0.004))
    bridged = grey_closing(density, size=(radius * 2 + 1,) * 2)
    canopy = np.where(valid, np.maximum(density, np.minimum(support, bridged)), 0)
    # Distance is to exposed skin. Using a high confidence cutoff here enlarged
    # a single moderate-confidence texel into a circular unshadowed patch.
    interior = valid & (canopy > 0.10) & (support > 0.20)
    distance = distance_transform_edt(interior)
    fade = np.clip((distance - 1.5 * radius) / (3 * radius), 0, 1)
    confidence = np.clip((support - 0.20) / 0.56, 0, 1)
    shade = np.clip((canopy - 0.10) / 0.74, 0, 1)
    shadow = fade**2 * (3 - 2 * fade) * confidence**2 * (3 - 2 * confidence) * shade
    return canopy.astype("f4"), shadow.astype("f4")


def _views(fol):
    mesh = Mesh(fol.v, fol.tri)
    folder = getattr(fol, "training_folder", None)
    axes = [
        ([0, 1, 0], [0, 0, -1], [1, 0, 0]),
        ([1, 0, 0], [0, 0, -1], [0, 1, 0]),
        ([-1, 0, 0], [0, 0, -1], [0, -1, 0]),
        ([0, -1, 0], [0, 0, -1], [-1, 0, 0]),
    ]
    views = []
    if folder:
        from pathlib import Path

        folder = Path(folder)
        cameras = read_json(folder / "cameras.json")
        for name in fit_views(folder):
            camera = cameras[name]
            with Image.open(folder / "refs" / (name + "_mask.png")) as im:
                mask = np.asarray(im.convert("L")) > 127
            views.append(
                CoverageView(
                    mesh,
                    fol.p,
                    np.asarray(camera["projection"])[:, :3],
                    camera["toward_camera"],
                    (camera, mask),
                )
            )
    else:
        for a, b, c in axes:
            views.append(CoverageView(mesh, fol.p, [a, b], c))
    # The crown camera is fixed by the mesh upright axis before evaluating coverage.
    # No held-out image, mask, or observed defect pixel fixes its orientation or region.
    views.append(CoverageView(mesh, fol.p, [[0, 1, 0], [1, 0, 0]], [0, 0, 1]))
    for toward in ([0.4, 0, 1], [-0.4, 0, 1]):
        direction = _unit(np.asarray(toward, float))
        right = np.array([0, 1, 0])
        downward = np.cross(right, direction)
        views.append(CoverageView(mesh, fol.p, [right, downward], direction))
    return views


def _demand(views, p, n=None):
    total = np.zeros(p.shape[:-1])
    weight = np.zeros_like(total)
    strongest = np.zeros_like(total)
    for view in views:
        pixel, visible = view.index(p, 0.0018)
        facing = np.clip(n @ view.view, 0, 1) if n is not None else 1.0
        w = visible * facing
        value = view.missing().ravel()[pixel]
        total += w * value
        strongest = np.maximum(strongest, w * value)
        weight += w
    mean = np.divide(total, weight, out=np.zeros_like(total), where=weight > 0.025)
    return 0.4 * mean + 0.6 * strongest


def _sampling_field(fol, main_batches):
    views = _views(fol)
    for v in views:
        for batch in main_batches:
            v.deposit(batch[""], batch["_radius"])
    base = [v.mass.copy() for v in views]
    return views, base


def _attractors(fol, demand):
    """Estimate missing-area peaks and lateral approach directions on the sampled scalp."""
    cell = 0.003
    origin = fol.p.min(0)
    _, ix = np.unique(
        np.floor((fol.p - origin) / cell).astype(np.int32), axis=0, return_inverse=True
    )
    counts = np.bincount(ix)
    centers = np.column_stack(
        [np.bincount(ix, weights=xyz) / counts for xyz in fol.p.T]
    )
    values = (
        np.bincount(
            ix, weights=demand * np.clip((fol.density - 0.25) / 0.55, 0, 1) ** 2
        )
        / counts
    )
    order = np.argsort(-values, kind="stable")
    tree = cKDTree(centers)
    selected = []
    available = np.ones(len(centers), bool)
    threshold = max(0.08, np.median(values))
    for i in order:
        if values[i] <= threshold:
            break
        if available[i]:
            selected.append(i)
            available[tree.query_ball_point(centers[i], 0.019)] = False
    if not selected:
        return np.zeros_like(fol.p), np.zeros(len(ix))
    peaks = centers[selected]
    # Each source gap attracts surrounding shafts from multiple sides. Dense
    # roots inside the hole alone would send their shafts outward, exposing it again.
    lengths, indices = cKDTree(peaks).query(centers, k=min(4, len(peaks)))
    if lengths.ndim == 1:
        lengths, indices = lengths[:, None], indices[:, None]
    attraction = values[np.asarray(selected)][indices] * np.exp(
        -0.5 * (lengths / 0.016) ** 2
    )
    chosen = np.argmax(attraction, axis=1)
    inds = indices[np.arange(len(centers)), chosen]
    delta = peaks[inds[ix]] - fol.p
    tangent = delta - np.sum(delta * fol.n, axis=1)[:, None] * fol.n
    dist = np.linalg.norm(tangent, axis=1)
    gain = (1 - np.exp(-dist / 0.004)) * np.exp(-0.5 * (dist / 0.031) ** 2)
    gain *= np.exp(-0.5 * (np.sum(delta * fol.n, axis=1) / 0.009) ** 2)
    return _unit(tangent), gain


def _open_scalp(views, p, normals=None):
    """Estimate skin transmittance inside measured hair, excluding silhouette fade."""
    score = np.zeros(p.shape[:-1])
    for v in views:
        idx, visible = v.index(p, 0.0015)
        facing = 1.0 if normals is None else np.clip(normals @ v.view, 0, 1)
        opacity_gap = np.exp(
            -gaussian_filter(v.mass, max(0.85, v.scale * 0.0015)) * 0.9
        )
        inner = np.clip(v.interior / 0.009, 0, 1) ** 2
        score = np.maximum(score, visible * facing * (inner * opacity_gap).ravel()[idx])
    return score


def _bridge(views, batch, fol, part, locks, probe, k, rng):
    """Replace redundant shafts with follicle-bound paths traversing exposed photograph regions."""
    from .synthesis import short_layer

    total = len(batch[""])
    count = int(total * 0.29)
    if count < 1:
        return batch
    train = [view for view in views if view.photographed]
    if not train:
        return batch
    # Retain shafts contributing to the photographed part or crown even when
    # another viewing angle already has sufficient overlap over the same roots.
    useful = _open_scalp(views, batch[""][:, :: max(1, k // 8)]).mean(axis=1)
    # The upper canopy was qualified independently. Preserve every shaft that
    # traverses the crown while repairing lower peripheral scalp exposures.
    crown_height = np.quantile(fol.p[:, 2], 0.62)
    eligible = np.flatnonzero(batch[""][:, :, 2].max(1) < crown_height)
    if not len(eligible):
        return batch
    count = min(count, len(eligible))
    least = eligible[np.argpartition(useful[eligible], count - 1)[:count]]
    near = _open_scalp(train, fol.p, fol.n)
    weight = (
        (near**2)
        * np.clip((fol.density - 0.08) / 0.48, 0, 1) ** 2
        * (fol.p[:, 2] < crown_height)
    )
    if weight.sum() <= 1e-10:
        return batch
    targets = rng.choice(len(weight), count, p=weight / weight.sum())
    normal = fol.n[targets]
    axis = fol.flow[targets].copy()
    # Point the growth toward the nearest measured macro shaft's native growth
    # direction. A minority of crossing entries provide overlap in porous valleys.
    lines = np.concatenate([np.asarray(lock["points_m"]) for lock in locks])
    tangents = np.concatenate(
        [np.gradient(np.asarray(lock["points_m"]), axis=0) for lock in locks]
    )
    _, closest = cKDTree(lines).query(fol.p[targets])
    axis *= np.where((axis * tangents[closest]).sum(1) < 0, -1.0, 1.0)[:, None]
    angle = rng.uniform(-0.86, 0.86, count)
    axis = _unit(
        np.cos(angle)[:, None] * axis + np.sin(angle)[:, None] * np.cross(normal, axis)
    )
    # Target one third of the observed 29â€“71 mm root-to-tip length. Placing
    # the root on a gap would put the densest shafts just outside its footprint.
    incoming = fol.p[targets] - axis * rng.uniform(0.012, 0.021, count)[:, None]
    _, roots = fol.tree.query(incoming)
    dest = fol.p[targets] - fol.p[roots]

    class BridgeFollicles:
        def __getattr__(self, name):
            return getattr(fol, name)

        def choose(self, n, weight, rng):
            if n != len(roots):
                raise ValueError("Mismatch between directed roots and destinations")
            return roots

        def underfill_tangent(self, ids, tangent, normal, rng):
            local = dest - normal * np.sum(dest * normal, axis=1)[:, None]
            available = np.linalg.norm(local, axis=1) > 0.001
            return np.where(available[:, None], _unit(local), tangent)

    extra = short_layer(0, count, BridgeFollicles(), part, locks, probe, k, rng)
    for key in batch:
        batch[key][least] = extra[key]
    return batch


def underfill(fol, part, locks, main_batches, probe, count, k, rng, *, guide=False):
    """Spend a fixed strand budget on uncovered hair-bearing scalp, retaining the measured fade."""
    from .synthesis import short_layer

    if not hasattr(fol, "underfill_field"):
        fol.underfill_field = _sampling_field(fol, main_batches)
    views, base = fol.underfill_field
    for v, mass in zip(views, base, strict=True):
        v.mass = mass.copy()
    # Guide roots see the same main-shaft deficit that selected the render roots.
    if guide and hasattr(fol, "underfill_root_weights"):
        demand = fol.underfill_root_weights
    else:
        demand = _demand(views, fol.p, fol.n)
        fol.underfill_root_weights = demand.copy()
    proxy = copy.copy(fol)
    # Concentrate oversampling inside established scalp support. At a feathered
    # boundary a perfect closing of all visible skin is intentionally undesirable.
    inner = np.clip((fol.density - 0.18) / 0.64, 0, 1)
    proxy.density = fol.density * (0.65 + 0.8 * np.minimum(demand, 2) * inner**2)
    # Open directions vary across the measured surface. A bounded spread in the
    # tangent plane breaks one-direction striping without lifting shafts off scalp.
    lateral = _unit(np.cross(fol.n, fol.flow))
    theta = rng.normal(
        0.0, np.deg2rad(10 + 29 * np.minimum(demand, 1)), len(demand)
    ).clip(-0.98, 0.98)
    proxy.flow = _unit(
        np.cos(theta)[:, None] * fol.flow + np.sin(theta)[:, None] * lateral
    )
    towards, gain = _attractors(fol, demand)

    def underfill_tangent(ids, tangent, normal, rng):
        g = gain[ids]
        choose = rng.random(len(ids)) < 0.81 * g
        # A mix of shared source flow and independently entering strands gives
        # the crown overlapping trajectories without changing the authored part.
        steered = _unit(tangent * 0.17 + towards[ids])
        return np.where(choose[:, None], steered, tangent)

    proxy.underfill_tangent = underfill_tangent
    batches = []
    for take in np.array_split(np.arange(count), 1 if guide else 3):
        if not len(take):
            continue
        n = len(take)
        # Oversupply candidates only. Score traversed SHAFT area, not root count.
        # Overlapping candidates progressively lose demand after each admitted batch.
        paths = short_layer(0, n + max(1, n // 2), proxy, part, locks, probe, k, rng)
        tips = paths[""][:, 1 :: max(1, k // 6)]
        scores = _demand(views, tips).mean(1)
        probability = 0.55 + np.minimum(scores, 2.0) ** 1.25 * 1.35
        idx = rng.choice(len(tips), n, replace=False, p=probability / probability.sum())
        batch = {key: val[idx] for key, val in paths.items()}
        batches.append(batch)
        if not guide:
            for v in views:
                v.deposit(batch[""], batch["_radius"], samples=2)
    batch = {
        name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]
    }
    return _bridge(views, batch, fol, part, locks, probe, k, rng)
