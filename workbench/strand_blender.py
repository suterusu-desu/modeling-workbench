"""Measure a registered hair volume and author interpolation guides on the LOD0 scalp.

Inputs are private project paths and measured camera/part-line landmarks. The scan
is used for depth and orientation. Rendered and exported geometry is native curves.
"""

import json
from pathlib import Path

import numpy as np

from .concept_lock import unit


def read_scan(case_path):
    """Read a chosen original GLB primitive through Blender's coordinate importer."""
    import bpy

    from .blender import load_asset
    from .face_fit import points

    case_path = Path(case_path)
    spec = json.loads(case_path.read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    load_asset(Path(spec["volume"]))
    o = bpy.data.objects[spec["volume_part"]]
    o.data.calc_loop_triangles()
    tri = np.empty(len(o.data.loop_triangles) * 3, "i4")
    o.data.loop_triangles.foreach_get("vertices", tri)
    reg = json.loads(Path(spec["volume_registration"]).read_text())
    donor = json.loads(Path(spec["source_registration"]).read_text())
    xf = np.array(json.loads(Path(spec["export_frame"]).read_text())["frame"])
    pos = (points(o) * reg["scale"] + reg["translation"]) * donor["scale"] + donor[
        "translation"
    ]
    pos = pos @ xf[:3, :3].T + xf[:3, 3]
    np.savez_compressed(
        case_path.parent / "volume-measurement.npz",
        xyz=pos.astype("f4"),
        tri=tri.reshape(-1, 3),
    )


def polar_dirs(a, p):
    return np.stack(
        np.broadcast_arrays(np.cos(a) * np.sin(p), np.sin(a) * np.sin(p), np.cos(p)),
        axis=-1,
    )


def shell_samples(pos, tri, origin, directions):
    from .skin_transfer import EmbreeScene, TriangleMesh, cast

    scene = EmbreeScene()
    _mesh = TriangleMesh(scene, pos.astype("f4"), tri.astype("i4"))
    d = directions.reshape(-1, 3)
    ix, _, dist = cast(scene, origin + 0.40 * d, -d)
    return np.where((ix >= 0) & (dist < 0.375), 0.40 - dist, np.nan).reshape(
        directions.shape[:-1]
    )


class Scalp:
    def __init__(self, spec, folder):
        from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter

        from .skin_transfer import EmbreeScene, TriangleMesh

        self.origin = np.array(spec["radial_origin"])
        self.parts = np.array(spec["part_line"])
        self.hairline = np.array(spec["scalp_line"])
        head = np.load(spec["neutral"])["head"]
        tri = np.load(spec["rest"])["triangles"]
        self.scene = EmbreeScene()
        # DNA LOD0 includes shoulders and the open bust bottom below the nape.
        # Keep the actual head and ears and exclude those unrelated ray hits.
        tri = tri[np.min(head[tri, 2], axis=1) > spec["cervical_plane"]]
        self._skull = TriangleMesh(self.scene, head.astype("f4"), tri.astype("i4"))
        geom = np.load(folder / "volume-measurement.npz")
        self.volume_scene = EmbreeScene()
        self._volume_mesh = TriangleMesh(self.volume_scene, geom["xyz"], geom["tri"])

        aa = np.linspace(-np.pi, np.pi, 480, endpoint=False)[:, None]
        pp = np.linspace(0, 2.87, 260)[None, :]
        ray = polar_dirs(aa, pp)
        H = shell_samples(head, tri, self.origin, ray)
        V = shell_samples(geom["xyz"], geom["tri"], self.origin, ray)
        mask = np.isfinite(V)
        H = np.where(H < 0.178, H, np.nan)
        self.pmax = pp.max()
        trim = []
        for i, row in enumerate(mask):
            supported = np.where(
                np.convolve(row.astype(float), np.ones(5), "same") >= 3
            )[0]
            trim.append(pp[0, supported[-1]] if len(supported) else 1.0)
            for x in (H, V):
                ok = np.nonzero(np.isfinite(x[i]))[0]
                if not len(ok):
                    raise ValueError(
                        "Registered volume misses an entire scalp meridian"
                    )
                x[i] = np.interp(np.arange(x.shape[1]), ok, x[i, ok])
        self.limit = gaussian_filter1d(
            median_filter(trim, 7, mode="wrap"), 2, mode="wrap"
        )
        self.skin = gaussian_filter(H, 1.0, mode=("wrap", "nearest"))
        self.volume_low = geom["xyz"][:, 2].min()
        # Keep the band of measured lock relief and estimate its axial tangent.
        smooth = lambda q, s: gaussian_filter(q, s, mode=("wrap", "nearest"))
        self.volume = smooth(V, 1.6)
        relief = smooth(V, 1.7) - smooth(V, 6.0)
        da, dp = np.gradient(relief, 2 * np.pi / len(aa), pp[0, 1])
        da = da / np.maximum(np.sin(pp), 0.22)
        xx, xy, yy = (smooth(x, 4) for x in (da * da, da * dp, dp * dp))
        self.ridge_axis = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
        self.coherence = np.clip(
            np.sqrt((xx - yy) ** 2 + 4 * xy * xy) / np.maximum(xx + yy, 1.0e-12), 0, 1
        )
        self.nape = np.array(spec["nape_silhouette"])
        self.photo_specs = spec["flow_photos"]
        self.photos = self.photo_fields()
        self.ext = np.array([len(aa), pp.size - 1])

    def photo_fields(self):
        from PIL import Image
        from scipy.ndimage import gaussian_filter

        fields = []
        for cam in self.photo_specs:
            im = np.asarray(Image.open(cam["image"]).convert("L"), float) / 255
            bl = gaussian_filter(im, 1.2)
            dy, dx = np.gradient(bl)
            xx, xy, yy = (
                gaussian_filter(a, cam["tensor_radius_px"])
                for a in (dx * dx, dx * dy, dy * dy)
            )
            theta = np.arctan2(2 * xy, xx - yy) + np.pi
            coh = np.sqrt((xx - yy) ** 2 + 4 * xy * xy) / np.maximum(xx + yy, 1.0e-8)
            fields.append(
                np.stack(
                    [
                        np.cos(theta) * coh,
                        np.sin(theta) * coh,
                        np.clip((0.64 - im) / 0.17, 0, 1),
                    ],
                    axis=0,
                )
            )
        return fields

    def sample(self, grid, a, p):
        from scipy.ndimage import map_coordinates

        coords = [
            (np.asarray(a) + np.pi) % (2 * np.pi) / (2 * np.pi) * grid.shape[0],
            np.clip(p / self.pmax * (grid.shape[1] - 1), 0, grid.shape[1] - 1),
        ]
        return map_coordinates(grid, coords, order=1, mode="grid-wrap")

    def radius(self, xy):
        p = np.linalg.norm(xy, axis=-1)
        a = np.arctan2(xy[..., 1], xy[..., 0])
        ray = polar_dirs(a, p)
        return a, p, ray, self.sample(self.skin, a, p), self.sample(self.volume, a, p)

    def bounds(self, xy):
        a = np.arctan2(xy[..., 1], xy[..., 0])
        return np.interp(
            (a + np.pi) % (2 * np.pi) / (2 * np.pi) * len(self.limit),
            np.arange(len(self.limit) + 1),
            np.r_[self.limit, self.limit[0]],
        )

    def scalp_limit(self, a):
        z = np.interp(np.abs(np.degrees(a)), self.hairline[:, 0], self.hairline[:, 1])
        lo = np.zeros_like(a)
        hi = np.full_like(a, 2.7)
        for _ in range(14):
            p = (lo + hi) / 2
            high = (self.origin[2] + self.sample(self.skin, a, p) * np.cos(p)) > z
            lo = np.where(high, p, lo)
            hi = np.where(high, hi, p)
        return (lo + hi) * 0.5

    def project_roots(self, xy):
        from .skin_transfer import cast

        _a, _p, d, _s, _v = self.radius(xy)
        ix, _, dist = cast(self.scene, self.origin + 0.40 * d, -d)
        if np.any((ix < 0) | (dist > 0.375)):
            raise ValueError("Root rays miss the LOD0 head")
        return self.origin + (0.40 - dist)[:, None] * d

    def trim_nape(self, curves, rng):
        """End occipital locks at the observed rear silhouette, with staggered wisps."""
        camera = next(v for v in self.photo_specs if v["depth"] == [-1, 0, 0])
        delta = curves - np.asarray(camera["origin"])
        x = delta @ camera["right"] / camera["metres_per_pixel"][0] + camera["pivot"][0]
        y = np.interp(x, self.nape[:, 0], self.nape[:, 1])
        raised = rng.uniform(-0.007, 0.004, len(curves))[:, None]
        lower = (
            camera["origin"][2]
            - (y - camera["pivot"][1]) * camera["metres_per_pixel"][1]
            + raised
        )
        over = (curves[:, :, 0] < self.origin[0] - 0.021) & (curves[:, :, 2] < lower)
        for i in np.nonzero(over.any(1))[0]:
            j = np.flatnonzero(over[i])[0]
            if j < 2:
                continue
            a = curves[i, j - 1]
            b = curves[i, j]
            t = np.clip((a[2] - lower[i, j]) / max(1.0e-8, a[2] - b[2]), 0, 1)
            end = (1 - t) * a + t * b
            shorter = np.vstack([curves[i, :j], end])
            distances = np.r_[
                0, np.cumsum(np.linalg.norm(np.diff(shorter, axis=0), axis=1))
            ]
            target = np.linspace(0, distances[-1], curves.shape[1])
            curves[i] = np.stack(
                [np.interp(target, distances, line) for line in shorter.T], axis=1
            )
        return curves

    def clear_shafts(self, curves, margin=0.0012):
        """Resolve nape on same-height neck sections and skull on radial sections.

        Along an oblique ear edge, endpoints alone can miss a pinna. Evaluate
        interior segment witnesses, then distribute the correction to incident controls.
        """
        from .skin_transfer import cast

        xyz = curves.copy()
        for _ in range(4):
            correction = np.zeros_like(xyz)
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                q = (xyz[:, :-1] * (1 - t) + xyz[:, 1:] * t).reshape(-1, 3)
                ray = q - self.origin
                ray[:, 2] *= np.clip((q[:, 2] - (self.origin[2] - 0.002)) / 0.045, 0, 1)
                ray = unit(ray)
                ix, _, d = cast(self.scene, q + ray * 0.32, -ray)
                penetration = np.where(ix >= 0, np.maximum(0.32 - d + margin, 0), 0)
                off = (np.minimum(penetration, 0.012)[:, None] * ray).reshape(
                    xyz.shape[0], -1, 3
                )
                for sl in (slice(0, -1), slice(1, None)):
                    current = correction[:, sl]
                    take = np.sum(off * off, axis=2) > np.sum(current * current, axis=2)
                    current[take] = off[take]
            correction[:, 0] = 0
            xyz += correction
            if abs(correction).max() < 0.000025:
                break
        return xyz

    def reference_heading(self, xy, heading):
        """Choose the measured axial directions closest to the signed scalp flow."""
        from scipy.ndimage import map_coordinates

        a, p, ray, _sk, rr = self.radius(xy)
        c, s = np.cos(a), np.sin(a)
        tang_a = np.c_[-s, c, np.zeros_like(s)]
        tang_p = np.c_[c * np.cos(p), s * np.cos(p), -np.sin(p)]
        local_a = np.c_[-s, c]
        local_p = np.c_[c, s]
        theta = self.sample(self.ridge_axis, a, p)
        ridge = local_a * np.cos(theta)[:, None] + local_p * np.sin(theta)[:, None]
        ridge *= np.where((ridge * heading).sum(1) < 0, -1, 1)[:, None]
        weight = 0.24 * self.sample(self.coherence, a, p)
        total = heading + weight[:, None] * ridge
        xyz = self.origin + ray * rr[:, None]
        for v, fields in zip(self.photo_specs, self.photos):
            camera = np.array(v["depth"])
            right = np.array(v["right"])
            f = np.maximum(ray @ camera, 0) ** 1.6
            if f.max() < 0.05:
                continue
            delta = xyz - np.array(v["origin"])
            sx, sy = v["metres_per_pixel"]
            X = delta @ right / sx + v["pivot"][0]
            Y = -delta[:, 2] / sy + v["pivot"][1]
            vx, vy, coverage = [
                map_coordinates(channel, [Y, X], order=1, mode="constant")
                for channel in fields
            ]
            angle = 0.5 * np.arctan2(vy, vx)
            # Lift the axial image tangent into the tangent plane of this point.
            tang = np.cos(angle)[:, None] * right - np.sin(angle)[:, None] * np.array(
                [0, 0, 1]
            )
            tang -= (
                camera
                * (np.sum(tang * ray, axis=1) / np.maximum(0.14, ray @ camera))[:, None]
            )
            planar = unit(
                local_a * np.sum(tang * tang_a, axis=1)[:, None]
                + local_p * np.sum(tang * tang_p, axis=1)[:, None]
            )
            dot = np.sum(planar * heading, axis=1)
            w = f * coverage * np.hypot(vx, vy) * (0.50 + 0.75 * np.abs(dot))
            total += planar * (np.sign(dot) * w)[:, None]
        return unit(total)


def follicles(scalp, n, rng, boundary=None):
    results = []
    while sum(map(len, results)) < n:
        a = rng.uniform(-np.pi, np.pi, n)
        maximum = scalp.scalp_limit(a)
        if boundary is None:
            p = np.arccos(1 - rng.random(n) * (1 - np.cos(maximum)))
            # Uniform solid angle alone oversamples the short forehead meridians.
            keep = rng.random(n) < (1 - np.cos(maximum)) / 2
        else:
            keep = np.cos(a) > (-0.30) if boundary == "front" else np.cos(a) < -0.30
            p = maximum - rng.uniform(-0.013, 0.067, n)
        xy = np.stack([p * np.cos(a), p * np.sin(a)], axis=1)
        part = np.interp(xy[:, 0], scalp.parts[:, 0], scalp.parts[:, 1])
        keep &= ~((abs(xy[:, 1] - part) < 0.002) & (xy[:, 0] > 0.51) & (xy[:, 0] < 1.0))
        results.append(xy[keep])
    return np.vstack(results)[:n]


def main_roots(scalp, count, rng):
    """Distribute a frontal transition into an area-weighted whole-scalp seed."""
    band = int(count * 0.092)
    a = rng.uniform(-1.04, 0.91, band)
    p = scalp.scalp_limit(a) - rng.uniform(0.003, 0.255, band)
    extra = np.stack([p * np.cos(a), p * np.sin(a)], axis=1)
    return np.concatenate([follicles(scalp, count - band, rng), extra])


def flow_curves(scalp, roots, rng, k, category="main"):
    """Grow physical guide splines along the target's lock field and section depths."""
    xy = roots.copy()
    size = len(roots)
    az, p, _, _, _ = scalp.radius(xy)
    rim_distance = scalp.scalp_limit(az) - p
    rim_launch = np.clip((0.33 - rim_distance) / 0.27, 0, 1) * np.clip(
        (np.cos(az) - 0.34) / 0.53, 0, 1
    )
    launch_direction = unit(
        -unit(xy) + np.c_[np.zeros(size), np.tanh(xy[:, 1] * 3) * 0.57]
    )
    side = np.where(
        xy[:, 1] > np.interp(xy[:, 0], scalp.parts[:, 0], scalp.parts[:, 1]), 1.0, -1.0
    )
    # Shared continuous fields give groups a comb direction and a curl, while
    # individual guides vary in length and phase inside their larger damp lock.
    fr = np.clip((xy[:, 0] + 0.25) / 1.35, 0, 1)
    long_face = (side < 0) * fr * np.clip(1 - np.abs(xy[:, 1] + 0.58) / 0.97, 0, 1)
    length = (1.27 - 0.29 * np.clip(p / 2, 0, 1) + 0.38 * long_face) * rng.uniform(
        0.78, 1.22, size
    )
    if category != "main":
        length = (
            rng.uniform(0.074, 0.24, size)
            if category == "front"
            else rng.uniform(0.16, 0.37, size)
        )
    phase = (
        1.8 * np.sin(3.3 * xy[:, 0] - 2.1 * xy[:, 1])
        + 1.2 * np.cos(4.5 * xy[:, 1])
        + rng.uniform(-0.51, 0.51, size)
    )
    seed_amp = rng.uniform(0.60, 1.28, size)
    phase2 = rng.random(size) * 2 * np.pi
    paths = [xy.copy()]
    for j in range(1, k):
        t = (j - 0.5) / (k - 1)
        x, y = xy.T
        fore = np.clip((x + 0.43) / 1.41, 0, 1)
        lateral = np.clip(abs(y) / 1.33, 0, 1)
        # The asymmetric foreground lock wraps over the subject's right temple;
        # opposite temple combs back behind the ear before the nape drops.
        vx = (
            -0.95
            + 1.28 * fore * (1 - 0.67 * lateral) * (side < 0)
            + 0.39 * fore * (side > 0)
        )
        vy = side * (0.86 + 0.64 * fore - 0.22 * lateral)
        # Only the short anterior crown parts. An uninterrupted posterior
        # stream crosses the sagittal plane and follows the occipital whorl.
        parted = np.clip((x + 0.16) / 0.67, 0, 1)
        parted = parted * parted * (3 - 2 * parted)
        whorl = 0.14 + 0.72 * np.sin(3.3 * x + 1.72 * y + 0.48 * phase + 2.45 * t)
        vy = parted * vy + (1 - parted) * whorl
        vx += 0.27 * (1 - parted) * np.sin(3.5 * y + phase * 0.41)

        v = unit(np.c_[vx, vy])
        if category == "main":
            v = scalp.reference_heading(xy, v)
            # Frontal follicles grow up into the swept crest before following
            # the lock sideways. Flat radial departures expose a stripe of scalp.
            launch = rim_launch * np.clip(1 - t / 0.47, 0, 1) ** 1.3
            v = unit(v * (1 - launch[:, None]) + launch_direction * launch[:, None])
            curl = (
                0.19 * np.sin(6.2 * t + phase) + 0.16 * np.sin(9.0 * t + phase2)
            ) * seed_amp
        else:
            curl = 0.32 * np.sin(4.8 * t + phase)
        v = unit(v + np.stack([-v[:, 1], v[:, 0]], axis=1) * curl[:, None])
        xy = xy + v * (length / (k - 1))[:, None]
        # On the visible ear, deflect underlayers towards the rear of the pinna.
        aq = np.arctan2(xy[:, 1], xy[:, 0])
        side_ear = np.exp(-(((abs(aq) - 1.65) / 0.36) ** 2))
        pnow = np.linalg.norm(xy, axis=1)
        excess = np.maximum(pnow - (1.63 + 0.15 * (1 - side_ear)), 0) * side_ear
        xy[:, 0] -= excess * 0.13
        limit = scalp.bounds(xy) + 0.045 * np.sin(phase + t * 3)
        excess = np.maximum(np.linalg.norm(xy, axis=1) - limit, 0)
        xy -= unit(xy) * excess[:, None] * 0.72
        paths.append(xy.copy())
    paths = np.stack(paths, 1)
    _a, _p, ray, skin, shell = scalp.radius(paths)
    t = np.linspace(0, 1, k)[None, :]
    # Roots emerge from the actual cranium. Layers have different exposure at
    # the crown; the outer guide surface is approached smoothly, including tips.
    rise = np.clip(t / rng.uniform(0.18, 0.42, size)[:, None], 0, 1)
    rise = rise * rise * (3 - 2 * rise)
    coat = (
        rng.uniform(0.58, 1.02, size)[:, None]
        if category == "main"
        else rng.uniform(0.02, 0.32, size)[:, None]
    )
    rr = skin + rise * (
        np.maximum(shell - skin, 0.002) * coat + 0.0014 * np.sin(np.pi * t)
    )
    rr += rise * (
        0.0025 * np.sin(5.4 * t + phase[:, None])
        + 0.0015 * np.sin(11 * t + phase2[:, None])
    )

    # Near the open neck the outer isosurface can end before hair does.
    # Continue the measured hair envelope below the skull without following
    # missing, extrapolated cervical skin back towards the radial origin.
    rr = np.clip(
        rr,
        np.minimum(skin + 0.0013 * (t > 0), shell + 0.0015),
        np.maximum(shell + 0.005, skin + 0.002),
    )
    xyz = scalp.origin + ray * rr[:, :, None]
    xyz[:, 0] = scalp.project_roots(roots)
    return scalp.clear_shafts(
        scalp.trim_nape(xyz, rng), 0.00115 if category == "main" else 0.00055
    ).astype("f4")


def traced_locks(scalp, spec, rng, k):
    """Lift observed curls from calibrated photographs onto the original scan.

    Hidden parts root on actual scalp. Visible sections use the outermost hair
    surface of the measured Tripo primitive, with continuous depth across wisps
    that project on bare skin outside the scan envelope.
    """
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d

    from .skin_transfer import cast

    guides = []
    family = []
    mass = []
    packet = 0
    t = np.linspace(0, 1, k)
    for v in spec["trace_views"]:
        camera = spec["flow_photos"][v["view"]]
        origin = np.array(camera["origin"])
        axis = np.array(camera["depth"])
        right = np.array(camera["right"])
        up = np.array([0, 0, 1])
        scale = np.asarray(camera["metres_per_pixel"])
        for lock in v["locks"]:
            coords = np.asarray(lock["path"], float)
            distance = np.r_[
                0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))
            ]
            trace = PchipInterpolator(distance / distance[-1], coords, axis=0)(t)
            tangent = unit(np.gradient(trace, axis=0))
            perp = np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)
            count = max(7, min(16, round(lock["width_px"] * scale[0] / 0.00072)))
            q = (trace - np.array(camera["pivot"])) * scale
            plane = origin + q[:, :1] * right - q[:, 1:] * up
            dirs = np.broadcast_to(-axis, plane.shape)
            hi, _, hd = cast(scalp.scene, plane + 0.35 * axis, dirs)
            vi, _, vd = cast(scalp.volume_scene, plane + 0.35 * axis, dirs)
            surface = np.where(hi >= 0, 0.35 - hd, -0.185)
            good = (vi >= 0) & ((0.35 - vd) >= surface - 0.004)
            if not good.any():
                continue
            depth = gaussian_filter1d(
                np.interp(t, t[good], (0.35 - vd)[good]), 1.20, mode="nearest"
            )
            # Lift surface locks a little above the undercoat and stagger them
            # in the original lock direction instead of projecting a flat sheet.
            depth = (
                np.maximum(depth, surface + 0.0018) + 0.0055 * np.sin(np.pi * t) ** 0.55
            )
            center = plane + depth[:, None] * axis
            for i in range(count):
                lateral = (i + 0.38 * rng.random()) / max(1, count - 1) - 0.5
                span = (0.7 + 0.40 * np.sin(np.pi * t)) * (1 - 0.83 * t**3)
                drift = 0.12 * np.sin(6 * t + rng.uniform(0, 2 * np.pi))
                off = (
                    perp
                    * (lock["width_px"] * (lateral * span + drift))[:, None]
                    * scale
                )
                track = center + off[:, :1] * right - off[:, 1:] * up
                depth_variation = rng.uniform(-0.0008, 0.0028) + 0.0016 * np.sin(
                    t * 5 + rng.uniform(0, 2 * np.pi)
                )
                track += depth_variation[:, None] * axis
                # The traced anterior arc already leaves the hairline. A lead-in
                # which first returns to that visible point puts a U-bend on the
                # forehead. Disperse follicles along the observed initial arc.
                anterior = v["view"] == 0
                start = rng.uniform(0, 0.24 if anterior else 0.115)
                end = rng.uniform(0.969, 1.035) if anterior else rng.uniform(0.87, 1.0)
                track = PchipInterpolator(t, track, axis=0)(start + (end - start) * t)
                n = unit(track[0] - scalp.origin)
                a = np.array([np.arctan2(n[1], n[0]) + rng.uniform(-0.060, 0.060)])
                p = np.minimum(
                    np.arccos(n[2]) + rng.uniform(-0.044, 0.027),
                    scalp.scalp_limit(a) - 0.006,
                )
                root = scalp.project_roots(
                    np.stack([p * np.cos(a), p * np.sin(a)], axis=1)
                )[0]
                attach = np.clip(t / rng.uniform(0.24, 0.44), 0, 1)
                attach = attach * attach * (3 - 2 * attach)
                track += (1 - attach[:, None]) * (root - track[0])
                guides.append(track)
                family.append(packet)
            mass.append(lock["width_px"] * scale[0] * np.sqrt(distance[-1] * scale[0]))
            packet += 1
    pool = scalp.clear_shafts(scalp.trim_nape(np.array(guides), rng), 0.00130).astype(
        "f4"
    )
    return pool, np.array(family), np.asarray(mass)


def prepare(case_path):
    """Place guides and nonuniform clump memberships on the locked neutral scalp."""
    from scipy.spatial import cKDTree

    case_path = Path(case_path)
    spec = json.loads(case_path.read_text())
    out = case_path.parent
    rng = np.random.default_rng(spec["seed"])
    s = Scalp(spec, out)
    k = spec["points"]
    traced, family, mass = traced_locks(s, spec, rng, k)
    roots = main_roots(s, spec["guides"] - len(traced), rng)
    guide = flow_curves(s, roots, rng, k)
    part = np.interp(roots[:, 0], s.parts[:, 0], s.parts[:, 1])
    side = np.where(roots[:, 0] < 0.03, 0, np.where(roots[:, 1] > part, 1, -1))
    # Weighted scalp-space Voronoi cells form large locks; each contains local
    # micro-clumps. The part boundary always separates opposing growth flows.
    macro_index = []
    for sign in (-1, 0, 1):
        ix = np.where(side == sign)[0]
        first = ix[np.argmax(roots[ix, 0])]
        selected = [first]
        closest = np.full(len(ix), np.inf)
        for _ in range(max(1, int(len(ix) / 11))):
            closest = np.minimum(
                closest, np.linalg.norm(guide[ix, 0] - guide[selected[-1], 0], axis=1)
            )
            selected.append(ix[np.argmax(closest)])
        macro_index += selected
    macro_index = np.array(macro_index)

    def assign(x, r):
        signs = np.where(
            x[:, 0] < 0.03,
            0,
            np.where(x[:, 1] > np.interp(x[:, 0], s.parts[:, 0], s.parts[:, 1]), 1, -1),
        )
        group = np.empty(len(r), "i4")
        micro = np.empty_like(group)
        for sign in (-1, 0, 1):
            hit = signs == sign
            mc = macro_index[side[macro_index] == sign]
            group[hit] = mc[cKDTree(guide[mc, 0]).query(r[hit])[1]]
            refs = np.flatnonzero(side == sign)
            micro[hit] = refs[cKDTree(guide[refs, 0]).query(r[hit])[1]]
        return group, micro

    group, _ = assign(roots, guide[:, 0])
    ntraced = int(spec["strands"] * spec["traced_fraction"])
    x = main_roots(s, spec["strands"] - ntraced, rng)
    r = s.project_roots(x).astype("f4")
    child_group, micro = assign(x, r)
    # Each photographed macro lock has its own GN interpolation island. Root
    # positions spread across its full packet on the actual head surface.
    gids = np.arange(len(traced)) + len(guide)
    families = np.unique(family)
    macro = np.array(
        [
            gids[np.where(family == int(f))[0][np.where(family == int(f))[0].size // 2]]
            for f in families
        ]
    )
    owner = rng.choice(families, ntraced, p=mass / mass.sum())
    child_micro = np.empty(ntraced, dtype=int)
    for fam in families:
        ix = np.where(owner == fam)[0]
        child_micro[ix] = rng.choice(np.where(family == fam)[0], len(ix))
    xy_root = traced[child_micro, 0] + rng.normal(0, 0.0033, (ntraced, 3))
    d = unit(xy_root - s.origin)
    a = np.arctan2(d[:, 1], d[:, 0])
    p = np.minimum(np.arccos(d[:, 2]), s.scalp_limit(a) - 0.002)
    r = np.concatenate(
        [r, s.project_roots(np.c_[p * np.cos(a), p * np.sin(a)]).astype("f4")]
    )
    child_group = np.r_[child_group, macro[owner]].astype("i4")
    micro = np.r_[micro, gids[child_micro]].astype("i4")
    group = np.r_[group, macro[family]].astype("i4")
    guide = np.concatenate([guide, traced])
    frizz = rng.random(len(r)) < 0.04
    front = flow_curves(
        s, follicles(s, spec["baby_front"], rng, "front"), rng, k, "front"
    )
    back = flow_curves(s, follicles(s, spec["baby_back"], rng, "back"), rng, k, "back")
    np.savez_compressed(
        out / "follicles.npz",
        guides=guide,
        group=group,
        roots=r,
        child_group=child_group,
        micro=micro,
        flyaway=frizz.astype("f4"),
        phase=rng.uniform(-np.pi, np.pi, (len(r), 3)).astype("f4"),
        strength=np.r_[
            rng.uniform(0.55, 0.94, len(r) - ntraced), rng.uniform(0.23, 0.63, ntraced)
        ].astype("f4"),
        length=np.r_[
            rng.uniform(0.76, 1.0, len(r) - ntraced), rng.uniform(0.950, 1.0, ntraced)
        ].astype("f4"),
        radius=rng.uniform(0.000033, 0.000052, len(r)).astype("f4"),
        BabyHairFront=front,
        BabyHairBack=back,
    )


def run(case_path):
    """Regenerate the source field and native editable groom from a private case."""
    from .trials import run_native

    case_path = Path(case_path).resolve(strict=True)
    if not case_path.is_file():
        raise ValueError("Expected a private strand case JSON")
    run_native(
        None,
        "from workbench.strand_blender import read_scan; read_scan(sys.argv[-1])",
        [case_path],
        threads=6,
        timeout=120,
    )
    prepare(case_path)
    return run_native(
        None,
        "from workbench.strand_blender_nodes import author; author(sys.argv[-1])",
        [case_path],
        threads=8,
        timeout=200,
        progress_dir=case_path.parent,
        stall_timeout=90,
    )


def underfill_density(rest, views, mattes):
    """Deproject optically exposed target scalp to a fixed-budget follicle density."""
    from .hair_author.projection import Mesh

    if set(mattes) != set(views):
        raise ValueError("Match every calibrated view to its measured opacity")
    native = Mesh(rest["xyz"], rest["triangles"])
    scores = np.zeros(len(native.tri))
    for name, view in views.items():
        alpha = np.asarray(mattes[name], dtype=float)
        target = np.asarray(view["alpha"])
        if (
            alpha.shape != target.shape
            or not np.isfinite(alpha).all()
            or np.any((alpha < 0) | (alpha > 1))
        ):
            raise ValueError("Use a finite, calibrated opacity image in [0, 1]")
        h, w = alpha.shape
        face, _ = native.raster(view["camera"], (0, 0, w, h))
        valid = (face >= 0) & rest["scalp_mask"][face] & (target >= 0.5)
        seen = face[valid]
        support = np.bincount(seen, minlength=len(scores))
        deficit = np.maximum(0.0, (0.85 - alpha[valid]) / 0.85)
        gaps = np.bincount(seen, weights=deficit, minlength=len(scores))
        # Keep the most exposed view of a face. Partial coverage gets credit,
        # and tiny grazing-angle observations have less influence.
        scores = np.maximum(scores, gaps / (support + 4.0))
    return scores


def plant_guide_layers(
    rest, guides, *, counts=(43000, 19000, 1000, 1000), seed=715, density=None
):
    """Plant native follicles and assign guide families to editable node inputs."""
    from scipy.spatial import cKDTree

    from .hair_author.synthesis import sample_faces

    if len(counts) != 4 or min(counts) < 1 or len(guides) < 4:
        raise ValueError("Supply four positive layer counts and at least four guides")
    rng = np.random.default_rng(seed)
    tri = rest["triangles"]
    xyz = rest["xyz"]
    cap = rest["scalp_mask"]
    triangles = xyz[tri]
    areas = (
        np.linalg.norm(
            np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            ),
            axis=1,
        )
        * cap
    )
    edges, frequency = np.unique(
        np.sort(tri[cap][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
        axis=0,
        return_counts=True,
    )
    rim = xyz[edges[frequency == 1]]
    if not len(rim):
        raise ValueError("A scalp cap needs a hairline boundary")
    rim_tree = cKDTree(
        np.concatenate(
            [
                np.linspace(
                    r[0], r[1], max(2, int(np.linalg.norm(r[1] - r[0]) / 0.001) + 1)
                )
                for r in rim
            ]
        )
    )

    def plant(count):
        faces, bary = sample_faces(areas, count, rng)
        return np.einsum("ni,nij->nj", bary, triangles[faces])

    main, under, front, back = counts
    roots = plant(main + under)
    if density is not None:
        weights = np.asarray(density, dtype=float)
        if (
            weights.shape != areas.shape
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
        ):
            raise ValueError("Supply one nonnegative underfill weight per native face")
        if (areas @ weights) > 0:
            # Reserve one third of the undercoat as area-uniform shingling.
            adaptive = 2 * under // 3
            faces, bary = sample_faces(
                areas * weights, adaptive, np.random.default_rng(seed + 1)
            )
            roots[main : main + adaptive] = np.einsum(
                "ni,nij->nj", bary, triangles[faces]
            )
    pool = plant(max(5000, 15 * (front + back)))
    rim_dist = rim_tree.query(pool)[0]
    forward = pool @ unit(rest["anterior"])
    babies = []
    for region, count in (
        (forward >= np.median(forward), front),
        (forward < np.median(forward), back),
    ):
        ids = np.flatnonzero(region)
        priority = rng.exponential(size=len(ids)) * (0.0006 + rim_dist[ids]) ** 2
        babies.append(pool[ids[np.argsort(priority)[:count]]])
    roots = np.vstack((roots, *babies))
    total = len(roots)
    normals = unit(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    )
    face = cKDTree(triangles[cap].mean(1)).query(guides[:, 0])[1]
    heading = unit(guides[:, max(2, guides.shape[1] // 5)] - guides[:, 0])
    sideways = unit(np.cross(normals[cap][face], heading))
    # Cluster in position and early heading so crossing locks stay separate.
    extent = np.linalg.norm(np.ptp(guides[:, 0], axis=0))
    features = np.c_[guides[:, 0], heading * (0.055 * extent)]
    centres = [int(np.argmax(guides[:, 0, 2]))]
    distances = np.full(len(guides), np.inf)
    for _ in range(max(1, len(guides) // 18) - 1):
        distances = np.minimum(
            distances, np.linalg.norm(features - features[centres[-1]], axis=1)
        )
        centres.append(int(np.argmax(distances)))
    centres = np.asarray(centres)
    group = centres[cKDTree(features[centres]).query(features)[1]]
    micro = cKDTree(guides[:, 0]).query(roots)[1]
    owner = group[micro]
    underfill = np.zeros(total, bool)
    underfill[main : main + under] = True
    baby = np.arange(total) >= main + under
    fly = np.zeros(total, bool)
    fly[rng.choice(main, min(main, round(0.045 * total)), replace=False)] = True
    fringe = np.clip(rim_tree.query(roots)[0] / 0.006, 0, 1)
    strength = np.where(underfill, 0.055, rng.uniform(0.78, 0.94, total)) * (
        0.70 + 0.30 * fringe
    )
    strength[fly | baby] *= 0.25
    phase = rng.uniform(-np.pi, np.pi, len(guides))
    length = rng.uniform(0.90, 1.0, total)
    length[underfill] = rng.uniform(0.76, 1.0, under)
    length[baby] = rng.uniform(0.08, 0.24, front + back)
    return {
        "guides": guides,
        "group": group,
        "roots": roots.astype("f4"),
        "child_group": owner,
        "micro": micro,
        "render_group": np.repeat([0, 1, 2], [main + under, front, back]),
        "underfill": underfill,
        "wave_axis": sideways[owner],
        "wave_phase": phase[owner],
        "wave_amplitude": np.where(underfill | baby, 0.00045, 0.0032),
        "phase": rng.uniform(-np.pi, np.pi, (total, 3)),
        "flyaway": fly,
        "strength": strength,
        "length": length,
        "radius": np.where(
            baby, rng.uniform(28e-6, 38e-6, total), rng.uniform(60e-6, 65e-6, total)
        ),
        "tip_radius": np.where(
            baby, rng.uniform(3e-6, 8e-6, total), rng.uniform(18e-6, 24e-6, total)
        ),
    }


LAYER_RADIUS_UM = {
    "HairMain": (60, 65),
    "Guides": (30, 55),
    "BabyHairFront": (28, 38),
    "BabyHairBack": (28, 38),
}


def replant_exposed_underfill(
    rest, previous, observations, *, seed=715, extra=0, feather_front=False
):
    """Redistribute low-impact undercoat roots to photographed gaps at native pixel scale."""
    from scipy.spatial import cKDTree

    from .hair_author.projection import Mesh
    from .strand_binding import triangle_feet

    native = Mesh(rest["xyz"], rest["triangles"])
    rng = np.random.default_rng(seed)
    slots = np.flatnonzero(previous["underfill"])
    if type(extra) is not int or extra < 0 or (extra and not len(slots)):
        raise ValueError(
            "Additional underfill requires an existing undercoat and a nonnegative count"
        )
    if feather_front and extra:
        raise ValueError("Feathering uses existing anterior baby follicles")
    if feather_front:
        slots = np.flatnonzero(previous["render_group"] == 1)
    budget = len(slots) // 2 if feather_front else extra or len(slots) // 3
    points, importance = [], []
    for camera, opacity, target, box in observations:
        alpha = np.asarray(opacity, dtype=float)
        if (
            alpha.shape != target.shape
            or not np.isfinite(alpha).all()
            or np.any((alpha < 0) | (alpha > 1))
        ):
            raise ValueError("Register opacity and target to the same pixels")
        h, w = alpha.shape
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("Requested scalp measurement lies outside the camera")
        ids, depth = native.raster(camera, box)
        support = (ids >= 0) & rest["scalp_mask"][ids] & target[y0:y1, x0:x1]
        deficit = np.maximum(0, 0.72 - alpha[y0:y1, x0:x1]) * support
        y, x = np.nonzero(deficit)
        if not len(x):
            continue
        # Subpixel sampling on the actual visible native triangle keeps nearby
        # follicles distinct even if several are needed to cover the same pixel.
        xy = np.column_stack((x + x0, y + y0))
        matrix = np.asarray(camera["projection"])
        plane = (xy - matrix[:, 3]) @ np.linalg.pinv(matrix[:, :3]).T
        world = plane + depth[y, x, None] * np.asarray(camera["toward_camera"])
        points.append((world, ids[y, x], np.linalg.pinv(matrix[:, :3]).T))
        importance.append(deficit[y, x] / support.sum())
    packet = dict(previous)
    if not points or not budget:
        return packet, 0
    weight = np.concatenate(importance)
    choices = rng.choice(len(weight), budget, replace=True, p=weight / weight.sum())
    world = np.concatenate([p for p, _, _ in points])
    faces = np.concatenate([f for _, f, _ in points])
    which = np.repeat(np.arange(len(points)), [len(p) for p, _, _ in points])[choices]
    inv = np.stack([m for _, _, m in points])[which]
    jitter = np.einsum("ni,nij->nj", rng.uniform(-0.45, 0.45, (budget, 2)), inv)
    triangles = rest["xyz"][rest["triangles"][faces[choices]]].astype(float)
    _, bary = triangle_feet(world[choices] + jitter, triangles)
    # A clipped subpixel sample can land exactly on a shared hairline edge.
    # Keep a margin larger than float32 coordinate roundoff inside its host.
    bary = np.maximum(bary, 0.0002)
    new = np.einsum("ni,nij->nj", bary / bary.sum(1, keepdims=True), triangles)
    roots = previous["roots"]
    if extra:
        # Inherit the physical and length distributions of the existing undercoat.
        # Append to preserve the input indices of all already evaluated curves.
        donors = rng.choice(slots, extra)
        for key, value in previous.items():
            if key not in ("guides", "group"):
                packet[key] = np.concatenate((value, value[donors]))
        move = np.arange(len(roots), len(roots) + extra)
    else:
        # Retain the roots near exposed areas. Move crowded, well-covered roots first.
        nearest_gap = cKDTree(world).query(roots[slots])[0]
        spacing = cKDTree(roots).query(roots[slots], k=3)[0][:, -1]
        priority = np.minimum(nearest_gap, 0.012) / np.maximum(spacing, 0.00015)
        move = slots[np.argsort(priority)[-budget:]]
    micro = cKDTree(previous["guides"][:, 0]).query(new)[1]
    owner = previous["group"][micro]
    for key, values in (("roots", new), ("micro", micro), ("child_group", owner)):
        if not extra:
            packet[key] = previous[key].copy()
        packet[key][move] = values
    # Carry each receiving macro lock's shared wave into its new members.
    keys, first = np.unique(previous["child_group"], return_index=True)
    donor = cKDTree(roots).query(new)[1]
    index = np.searchsorted(keys, owner).clip(0, len(keys) - 1)
    donor = np.where(keys[index] == owner, first[index], donor)
    for key in ("wave_phase", "wave_axis"):
        if not extra:
            packet[key] = previous[key].copy()
        packet[key][move] = previous[key][donor]
    if feather_front:
        # The cap border is an oriented edge of its sole incident native triangle.
        # Its in-plane outward and edge tangent give short baby hairs a feathered,
        # oblique emergence before turning back into the parent lock.
        cap = native.tri[rest["scalp_mask"]]
        edges = cap[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        _, first, counts = np.unique(
            np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
        )
        border = first[counts == 1]
        if not len(border):
            raise ValueError("A feathered hairline requires a native scalp boundary")
        segment = native.xyz[edges[border]]
        nearest = cKDTree(segment.mean(1)).query(new)[1]
        tangent = unit(segment[nearest, 1] - segment[nearest, 0])
        face = native.xyz[cap[border[nearest] // 3]]
        normal = unit(np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0]))
        outward = unit(np.cross(tangent, normal))
        heading = previous["guides"][micro, 2] - previous["guides"][micro, 0]
        tangent *= np.where((heading * tangent).sum(1) < 0, -1.0, 1.0)[:, None]
        launch = unit(
            0.85 * tangent + 0.52 * outward + np.tan(np.deg2rad(28.0)) * normal
        )
        packet["fringe_launch"] = previous.get(
            "fringe_launch", np.zeros_like(roots)
        ).copy()
        packet["fringe_launch"][move] = launch
    return packet, budget


def synthesize_guides(
    folder,
    rest_path,
    guide_data,
    *,
    counts=(43000, 19000, 1000, 1000),
    seed=715,
    density=None,
    follicles=None,
):
    """Build live Blender nodes, evaluate their output and recover exact native bindings."""
    from . import strand_binding
    from .trials import run_native

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rest_path = Path(rest_path).resolve(strict=True)
    with np.load(rest_path) as src:
        rest = dict(src)
    if follicles is None:
        packet = plant_guide_layers(
            rest, guide_data["Guides"], counts=counts, seed=seed, density=density
        )
    else:
        if not np.array_equal(follicles["guides"], guide_data["Guides"]):
            raise ValueError(
                "Follicles and refined guides must come from the same synthesis"
            )
        packet = follicles
    np.savez_compressed(folder / "follicles.npz", **packet)
    centre = np.median(
        rest["xyz"][np.unique(rest["triangles"][rest["scalp_mask"]])], axis=0
    )
    centre[2] = np.quantile(guide_data["Guides"][:, 0, 2], 0.22)
    case = folder / "nodes.json"
    case.write_text(
        json.dumps({"rest": str(rest_path), "radial_origin": centre.tolist()}),
        encoding="utf8",
    )
    run_native(
        None,
        "from workbench.strand_blender_nodes import author; author(sys.argv[-1])",
        [case.resolve()],
        threads=4,
        timeout=240,
    )
    with np.load(folder / "groups.npz") as src:
        groups = dict(src)
    data, receipt = strand_binding.bind_groups(
        groups, rest, seed, radius_bounds_um=LAYER_RADIUS_UM
    )
    data["HairMain_layer"] = groups["HairMain_layer"]
    for name in strand_binding.GROUPS:
        data[name][:, 0] = strand_binding.rooted(
            rest["xyz"], rest["triangles"], data[name + "_host"], data[name + "_bind"]
        )
        if not rest["scalp_mask"][data[name + "_host"]].all():
            raise ValueError("A planted follicle rebound outside the native cap")
    for key, value in guide_data.items():
        if key.startswith("Guides"):
            data[key] = value
    np.savez(folder / "bound.npz", **data)
    return receipt


def retain_shell_nodes(source, final, output):
    """Save both the live node graph and certified fibres. Independently reopen both."""
    from .trials import run_native

    final = Path(final).resolve()
    output = Path(output).resolve()
    if not output.parent.is_dir():
        raise ValueError("Create the intended editable scene directory first")
    bounds = {
        n: tuple(x * 1e-6 for x in limits) for n, limits in LAYER_RADIUS_UM.items()
    }
    expr = (
        "from workbench.strand_blender_nodes import retain_bound; "
        f"retain_bound(sys.argv[-2],radius_ranges={bounds!r},filename=sys.argv[-1])"
    )
    run_native(
        Path(source) / "editable-strands.blend",
        expr,
        [final, output],
        threads=4,
        timeout=150,
    )
    run_native(
        output,
        "from workbench.strand_blender_nodes import verify_retained; verify_retained(sys.argv[-1])",
        [final],
        threads=4,
        timeout=150,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    print(run(parser.parse_args().case))
