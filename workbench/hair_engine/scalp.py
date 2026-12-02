"""Surface-area follicles and a shared three-dimensional flow inside a fitted scalp shell."""

import itertools

import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from ..strand_binding import unit
from .heat import field, smooth


def angles(p, center):
    delta = p - center
    return np.arctan2(delta[..., 1], delta[..., 0]), np.arctan2(
        np.hypot(delta[..., 0], delta[..., 1]), delta[..., 2]
    )


class Scalp:
    def __init__(self, head, perimeter, part):
        self.head = head
        v, t = head.xyz, head.tri
        perimeter = np.asarray(perimeter)
        part = np.asarray(part)
        # A head-local origin inside the vault. No camera enters follicle placement or combing.
        self.center = np.array(
            [
                0.5 * (perimeter[:, 0].min() + perimeter[:, 0].max()) - 0.012,
                np.median(perimeter[:, 1]),
                np.median(perimeter[:, 2]),
            ]
        )
        az, _ = angles(perimeter, self.center)
        order = np.argsort(az)
        az, z = az[order], perimeter[order, 2]
        height = PchipInterpolator(
            np.r_[az - 2 * np.pi, az, az + 2 * np.pi], np.tile(z, 3)
        )
        self.centroids = v[t].mean(1)
        inside = v[:, 2] >= height(angles(v, self.center)[0])
        mixed = inside[t]
        seam = np.unique(t[mixed.any(1) & ~mixed.all(1)])
        dist, _ = field(v, t, seam)
        limit = v[:, 2] - height(angles(v, self.center)[0])
        # A heat seed covers a native triangle. Recover the continuous subtriangle
        # boundary in that last ring; do not give every boundary vertex distance zero.
        dist = np.where(inside, 1, -1) * np.minimum(np.abs(dist), 0.2)
        self.signed = np.where(abs(dist) < 0.005, 0.6 * limit + 0.4 * dist, dist)
        self.signed = np.clip(self.signed, -0.2, 0.2)
        area = (
            np.linalg.norm(
                np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1
            )
            / 2
        )
        outward = ((self.centroids - self.center) * head.normal).sum(1)
        self.weights = area * (self.signed[t].max(1) > -0.0035) * (outward > 0.012)
        mid = np.vstack(
            [np.linspace(a, b, 16, endpoint=False) for a, b in itertools.pairwise(part)]
            + [part[-1:]]
        )
        _tri_id, _, self.part = head.query(mid)
        nearest = cKDTree(v).query(self.part)[1]
        self.part_distance, self.away = field(v, t, np.unique(nearest))
        self.crown = self.part[-1]
        self.nearest = cKDTree(self.centroids[self.weights > 0])
        self.eligible = np.flatnonzero(self.weights > 0)

    def sample(self, rng, count, *, regional_weight=None):
        """Weight by actual triangle area; the part divides flow only after follicles exist."""
        batch = int(1.25 * count)
        pool = []
        weight = (
            self.weights if regional_weight is None else self.weights * regional_weight
        )
        if not np.all(np.isfinite(weight)) or weight.sum() <= 0:
            raise ValueError("The selected region has no native scalp area")
        probability = weight / weight.sum()
        while sum(len(x[0]) for x in pool) < count:
            host = rng.choice(len(weight), batch, p=probability)
            u = np.sqrt(rng.random(batch))
            v = rng.random(batch)
            b = np.column_stack((1 - u, u * (1 - v), u * v))
            dist = np.einsum("ni,ni->n", b, self.signed[self.head.tri[host]])
            root = np.einsum("ni,nij->nj", b, self.head.xyz[self.head.tri[host]])
            accept = rng.random(batch) < (
                0.10 + 0.90 * smooth((dist + 0.003) / 0.012)
            ) * smooth((dist + 0.0035) / 0.0035)
            pool.append(tuple(x[accept] for x in (host, b, dist, root)))
        return tuple(np.concatenate(a)[:count] for a in zip(*pool))


class FlowVolume:
    """Intrinsic scalp flow lifted through a radial depth atlas of the native shell.

    Each atlas texel is a 3D ray through the fitted clay. A periodic chart makes
    depth and direction lookup cheap while integrating XYZ curves. Its poles and
    seam are independent of the six photographic cameras.
    """

    def __init__(self, scalp, shell, resolution=(340, 205)):
        self.scalp = scalp
        self.center = scalp.center
        na, npolar = resolution
        self.shape = resolution
        az = np.arange(na) * 2 * np.pi / na - np.pi
        polar = np.linspace(0.001, np.pi - 0.001, npolar)
        a, p = np.meshgrid(az, polar, indexing="ij")
        dirs = np.stack((np.cos(a) * np.sin(p), np.sin(a) * np.sin(p), np.cos(p)), -1)
        u = dirs.reshape(-1, 3)
        src = self.center + 0.42 * u
        ci, _, clay = shell.query(src, -u)
        hi, _, skin = scalp.head.query(src, -u)
        cr = ((clay - self.center) * u).sum(1).reshape(na, npolar)
        hr = ((skin - self.center) * u).sum(1).reshape(na, npolar)
        self.skin = np.where((hi >= 0).reshape(na, npolar), hr, 0.025)
        valid = (
            (ci >= 0).reshape(na, npolar)
            & (cr > 0.035)
            & (((hi < 0).reshape(na, npolar)) | (cr > hr - 0.002))
        )
        # A single straggling clay triangle cannot set the drape length.
        support = (
            ndimage.gaussian_filter(
                valid.astype(float), (2.0, 1.8), mode=("wrap", "nearest")
            )
            > 0.46
        )
        # Only the externally connected crown, plus actual ear-tuck gaps, is usable.
        support[:, :3] = True
        periodic = np.tile(support, (3, 1))
        labels, _ = ndimage.label(periodic)
        support = (labels == labels[na, 0])[na : 2 * na]
        if not np.all(support[:, 0]) or not np.any(~support):
            raise ValueError("Unable to identify a finite crown-connected clay volume")
        genuine = valid & support
        periodic = np.tile(genuine, (3, 1))
        near = ndimage.distance_transform_edt(
            ~periodic, return_distances=False, return_indices=True
        )
        filled = np.tile(cr, (3, 1))[tuple(near)][na : 2 * na]
        padded = np.pad(filled, ((1, 1), (0, 0)), mode="wrap")
        filtered = ndimage.median_filter(padded, size=3, mode="nearest")[1:-1]
        self.radius = ndimage.gaussian_filter(filtered, 1.35, mode=("wrap", "nearest"))
        # Rays between the sculpt's raised ridges see an inner shell. Recover
        # measured crest support in solid angle, including at both chart poles.
        native = shell.xyz[::4] - self.center
        lengths = np.linalg.norm(native, axis=1)
        tree = cKDTree(unit(native))
        for start in range(0, len(u), 4096):
            d0 = u[start : start + 4096]
            distances, nearby = tree.query(d0, k=64)
            crest = np.percentile(lengths[nearby], 90, axis=1)
            take = distances[:, -1] < 0.080
            original = self.radius.flat[start : start + len(d0)]
            self.radius.flat[start : start + len(d0)] = np.where(
                take, np.maximum(original, crest), original
            )
        self.set_support(support, dirs)
        outer = self.center + dirs * self.radius[..., None]
        # Fitted relief provides a preferred tangent (principal curvature in the
        # local spherical metric); the part and gravity resolve its sign.
        smooth_radius = ndimage.gaussian_filter(
            self.radius, 2.6, mode=("wrap", "nearest")
        )
        arc = np.maximum(np.sin(p), 0.22)
        da, dp = 2 * np.pi / na, np.pi / (npolar - 1)
        ea = np.stack((-np.sin(a), np.cos(a), np.zeros_like(a)), -1)
        ep = np.stack((np.cos(a) * np.cos(p), np.sin(a) * np.cos(p), -np.sin(p)), -1)

        def along_az(array):
            return (np.roll(array, -1, axis=0) - np.roll(array, 1, axis=0)) / (2 * da)

        g1, g2 = along_az(smooth_radius) / arc, np.gradient(smooth_radius, dp, axis=1)
        h11, h22 = along_az(g1) / arc, np.gradient(g2, dp, axis=1)
        h12 = 0.5 * (along_az(g2) / arc + np.gradient(g1, dp, axis=1))
        mat = np.stack((h11, h12, h12, h22), -1).reshape(na, npolar, 2, 2)
        eig, vec = np.linalg.eigh(mat)
        select = np.argmin(abs(eig), axis=-1)
        v = np.take_along_axis(vec, select[..., None, None], axis=-1)[..., 0]
        crest = v[..., :1] * ea + v[..., 1:] * ep
        hi_near = scalp.eligible[scalp.nearest.query(outer.reshape(-1, 3))[1]]
        _, part_index = cKDTree(scalp.part).query(outer.reshape(-1, 3))
        part = scalp.part[part_index].reshape(outer.shape)
        side = np.sign(outer[..., 1] - part[..., 1])
        gravity = np.array([0.0, 0.0, -1.0])
        away = scalp.away[hi_near].reshape(outer.shape)

        def tangent(x):
            return x - (x * dirs).sum(-1, keepdims=True) * dirs

        temple = np.exp(-(((outer[..., 2] - (self.center[2] + 0.015)) / 0.060) ** 2))
        front = smooth((outer[..., 0] - self.center[0] + 0.012) / 0.10)
        # On the heavy forelock bank, the part lifts forward and outward before
        # sweeping back around the temple. The other bank sweeps behind the pinna.
        sweep = (
            -0.62
            - 0.80 * temple * front
            + 0.75 * front * (side < 0) * smooth((outer[..., 2] - 0.18) / 0.05)
        )
        directional = np.stack((sweep, 1.10 * side, np.zeros_like(side)), -1)
        occiput = smooth((self.center[0] - 0.015 - outer[..., 0]) / 0.056)[..., None]
        lateral_sweep = 0.65 * away + directional
        geodesic = unit(
            tangent(
                (1 - occiput) * lateral_sweep
                + occiput * np.array([-0.30, 0.16, 0.0])
                + gravity * (1.0 + 1.75 * temple[..., None] + 1.8 * occiput)
            )
        )
        whorl = outer - scalp.crown
        swirl = unit(tangent(np.cross(dirs, whorl)))
        w = 0.62 * np.exp(-np.sum(whorl**2, axis=-1) / (0.048**2))
        geodesic = unit(geodesic + w[..., None] * swirl)
        sign = np.where((geodesic * crest).sum(-1, keepdims=True) < 0, -1, 1)
        strength = np.clip(np.max(abs(eig), axis=-1) / 0.09, 0, 1)
        self.flow = unit(geodesic + 0.58 * strength[..., None] * crest * sign)
        self.relief = self.radius - ndimage.gaussian_filter(
            self.radius, 4, mode=("wrap", "nearest")
        )
        self.directions = dirs

    def set_support(self, support, dirs):
        self.support = support
        na, npolar = support.shape
        occ = np.tile(support, (3, 1))
        self.margin = (
            (
                ndimage.distance_transform_edt(occ)
                - ndimage.distance_transform_edt(~occ)
            )[na : 2 * na]
            * np.pi
            / npolar
        )
        self.valid_directions = dirs[support]
        self.valid_tree = cKDTree(self.valid_directions)

    def constrain_tangents(self, shell, cameras, pack):
        """Solve one unoriented tangent per 3D location from visible photo line evidence."""
        from .image_flow import orientation_field
        from .registration import photo_mask
        from .surface import project

        d = self.directions
        outer = self.center + self.radius[..., None] * d
        # The projected tangent must be perpendicular to each photographed line
        # normal. Fuse all observations on the same 3D surface before tracing.
        e1 = unit(np.cross(d, np.array([0.0, 0.0, 1.0])))
        e2 = unit(np.cross(d, e1))
        metric = np.zeros((*self.shape, 2, 2))
        weight = np.zeros(self.shape)
        visible = np.zeros(self.shape)
        hair = np.zeros(self.shape)
        for view, cam in cameras.items():
            im, mask = photo_mask(pack / (view + ".png"))
            angle, conf = orientation_field(
                im[:, :, ::-1], mask, np.ptp(np.where(mask)[1])
            )
            xy = project(cam, outer).reshape(-1, 2)
            cid, _, depth = shell.image_points(cam, xy)
            axis = np.asarray(cam["toward_camera"])
            screen = np.rint(xy).astype(int)
            x, y = (
                screen[:, 0].clip(0, im.shape[1] - 1),
                screen[:, 1].clip(0, im.shape[0] - 1),
            )
            theta = angle[y, x].reshape(self.shape)
            exposure = (
                (cid >= 0)
                * np.exp(-(((depth - outer.reshape(-1, 3)) @ axis / 0.009) ** 2))
            ).reshape(self.shape)
            exposure *= np.maximum(0, d @ axis) ** 1.6
            seen = ndimage.gaussian_filter(mask.astype(float), 2)[y, x].reshape(
                self.shape
            )
            hair += exposure * seen
            visible += exposure
            local = conf[y, x].reshape(self.shape) * exposure
            proj = np.asarray(cam["projection"])[:, :3] / cam["pixel_scale_per_m"]
            n = -np.sin(theta)[..., None] * proj[0] + np.cos(theta)[..., None] * proj[1]
            v = np.stack(((e1 * n).sum(-1), (e2 * n).sum(-1)), -1)
            metric += local[..., None, None] * v[..., None] * v[..., None, :]
            weight += local
        metric = ndimage.gaussian_filter(
            metric, (1.25, 1.25, 0, 0), mode=("wrap", "nearest", "nearest", "nearest")
        )
        eig, vec = np.linalg.eigh(metric)
        axial = vec[..., 0, 0, None] * e1 + vec[..., 1, 0, None] * e2
        axial *= np.where((axial * self.flow).sum(-1, keepdims=True) >= 0, 1, -1)
        confidence = (eig[..., 1] - eig[..., 0]) / (eig.sum(-1) + 0.12)
        self.flow = unit(self.flow + 3.6 * confidence[..., None] * axial)
        self.photo_weight = weight
        # Only trim freely hanging clay where the locked, depth-visible views
        # consistently see face/background. Roots inside the native scalp remain.
        host, bary, _ = self.scalp.head.query(outer.reshape(-1, 3))
        native = np.einsum(
            "ni,ni->n", bary, self.scalp.signed[self.scalp.head.tri[host]]
        ).reshape(self.shape)
        reject = (visible > 0.25) & (hair < 0.23 * visible) & (native < -0.004)
        support = self.support & ~reject
        self.set_support(support, d)

    def coordinates(self, dirs):
        a, p = angles(dirs, np.zeros(3))
        return (
            (a + np.pi) * self.shape[0] / (2 * np.pi),
            np.clip(
                (p - 0.001) * (self.shape[1] - 1) / (np.pi - 0.002),
                0,
                self.shape[1] - 1,
            ),
        )

    def sample(self, table, d):
        i, j = self.coordinates(d)
        a = np.floor(i).astype(int)
        b = np.floor(j).astype(int)
        fa, fb = i - a, j - b
        a %= self.shape[0]
        c, e = (a + 1) % self.shape[0], np.minimum(b + 1, self.shape[1] - 1)
        if table.ndim == 3:
            fa, fb = fa[..., None], fb[..., None]
        return (1 - fa) * ((1 - fb) * table[a, b] + fb * table[a, e]) + fa * (
            (1 - fb) * table[c, b] + fb * table[c, e]
        )

    def trace(self, roots, lengths, steps=62):
        """One vector field, advanced in head-local metres; stop at the actual clay edge."""
        d = unit(roots - self.center)
        rows = [d]
        used = np.full(len(d), steps - 1)
        previous = unit(self.sample(self.flow, d))
        for k in range(1, steps):

            def direction(x):
                u = self.sample(self.flow, x)
                return unit(u - (u * x).sum(1, keepdims=True) * x)

            ds = (
                lengths / (steps - 1) / np.maximum(self.sample(self.radius, d), 0.045)
            )[:, None]
            mid = unit(d + 0.5 * ds * direction(d))
            proposed = direction(mid)
            # A photographic principal axis is unoriented. Transport the last
            # directed tangent through a whorl or a nearly isotropic observation.
            prev = unit(previous - (previous * d).sum(1, keepdims=True) * d)
            proposed *= np.where((proposed * prev).sum(1, keepdims=True) < 0, -1, 1)
            delta = proposed - prev
            previous = unit(
                prev
                + delta
                * np.minimum(
                    1,
                    0.30
                    / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-7),
                )
            )
            d = unit(d + ds * previous)
            margin = self.sample(self.margin, d)
            stop = (margin < -0.020) & (used == steps - 1) & (k >= 4)
            used[stop] = k
            rows.append(d)
        return np.stack(rows, axis=1), used

    def collar(self, points, allowance, s):
        """Keep shafts in the measured angular domain, with a narrow free wisp margin."""
        d = unit(points - self.center)
        r = np.linalg.norm(points - self.center, axis=-1)
        outside = self.sample(self.margin, d) * r < -allowance
        outside[:, 0] = False
        if outside.any():
            old = d[outside]
            distance, near = self.valid_tree.query(old)
            support = self.valid_directions[near]
            slack = np.broadcast_to(allowance, r.shape)[outside]
            ratio = np.minimum(1, slack / np.maximum(distance * r[outside], 1.0e-9))
            target = unit(support + ratio[:, None] * (old - support))
            # The root underpass can originate behind the volume. Protect its
            # emergence before constraining the visible part of the shaft.
            phase = np.broadcast_to(smooth(s / 0.16), r.shape)[outside, None]
            d[outside] = unit(old + phase * (target - old))
        return self.center + r[..., None] * d
