"""Trace continuous damp locks on the signed donor envelope using six photo tangents."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from ..strand_binding import unit
from .edits import arc


class SurfaceCoat:
    """A spherical chart around the cranium shared across all macro-lock boundaries."""

    def __init__(self, vertices, center, locks, support, resolution=160):
        self.center = np.asarray(center)
        self.views = getattr(support, "views", ())
        self.shape = (resolution, 2 * resolution)
        vectors = vertices - center
        # A cranial ray pointed down through the open neck can hit the distant
        # scan bib. Keep the lower edge in cylindrical space, where it is
        # single-valued even at the nape. Isolated photo wisps are separate.
        azimuth = (np.arctan2(vectors[:, 1], vectors[:, 0]) + np.pi) / (2 * np.pi)
        bins = np.floor(azimuth * self.shape[1]).astype(int) % self.shape[1]
        order = np.argsort(bins)
        slices = np.searchsorted(bins[order], np.arange(self.shape[1] + 1))
        heights = [
            np.quantile(vertices[order[a:b], 2], 0.003) if b > a else np.nan
            for a, b in zip(slices[:-1], slices[1:])
        ]
        where = np.flatnonzero(np.isfinite(heights))
        self.hem = gaussian_filter(
            np.interp(
                np.arange(self.shape[1]),
                where,
                np.asarray(heights)[where],
                period=self.shape[1],
            ),
            1.4,
            mode="wrap",
        )
        row, col = self.coordinates(unit(vectors)).round().astype(int)
        col %= self.shape[1]
        radii = np.zeros(self.shape)
        np.maximum.at(radii, (row, col), np.linalg.norm(vectors, axis=1))
        known = radii > 0
        # Pad periodically so that the rear midline has the same evidence on both sides.
        extended = np.tile(radii, (1, 3))
        dist, nearest = distance_transform_edt(extended == 0, return_indices=True)
        continuous = extended[tuple(nearest)]
        self.radius = gaussian_filter(continuous, 1.65)[
            :, resolution * 2 : resolution * 4
        ]
        self.margin = np.where(
            known,
            distance_transform_edt(np.tile(known, (1, 3)))[
                :, resolution * 2 : resolution * 4
            ],
            -dist[:, resolution * 2 : resolution * 4],
        )
        rows, cols = np.indices(self.shape)
        phi = rows * np.pi / (resolution - 1)
        az = cols * (2 * np.pi) / self.shape[1] - np.pi
        radial = np.stack(
            [np.sin(phi) * np.cos(az), np.sin(phi) * np.sin(az), np.cos(phi)], axis=-1
        )
        pts = self.center + radial * self.radius[:, :, None]
        samples, tangents, parents = [], [], []
        for lock in locks:
            if lock["role"] == "hero_wisp":
                continue
            p = np.asarray(lock["points_m"])
            s = arc(p)
            u = np.linspace(0, s[-1], max(3, round(s[-1] / 0.003)))
            line = np.column_stack([np.interp(u, s, col) for col in p.T])
            samples.extend(line)
            tangents.extend(unit(np.gradient(line, axis=0)))
            parents.extend([lock["lock_id"]] * len(line))
        self.tree = cKDTree(samples)
        self.parents = np.asarray(parents)
        q = pts.reshape(-1, 3)
        d, ids = self.tree.query(q, k=24)
        weight = 1 / (0.009**2 + d * d) ** 1.6
        flow = unit(np.sum(np.asarray(tangents)[ids] * weight[:, :, None], axis=1))
        n = radial.reshape(-1, 3)
        down = np.array([0, 0, -1.0])
        downhill = unit(down - n * (n @ down)[:, None])
        # Long locks leave the part and descend. Suppress reversed tangents of
        # short guide root extensions when they disagree with the surrounding fall.
        descent = np.clip((0.68 - n[:, 2]) / 0.75, 0, 1)
        flow = unit(flow + downhill * (0.20 + descent * 0.90)[:, None])
        normal = unit(
            np.cross(
                np.gradient(pts, axis=0),
                np.roll(pts, -1, axis=1) - np.roll(pts, 1, axis=1),
            )
        ).reshape(-1, 3)
        normal = np.where((normal * n).sum(1, keepdims=True) < 0, -normal, normal)
        # An image tangent defines a plane in 3D. Intersect it with the
        # envelope tangent plane and orient its two possible signs by the guides.
        from .projection import project

        accum = np.zeros_like(flow)
        total = np.zeros(len(flow))
        for camera, basis, box, head_z, hair_z, _, axial in support.photo_flow:
            xy = project(camera, q) - box[:2]
            yx = xy[:, ::-1].T
            x, y = np.rint(xy).astype(int).T
            inside = (x >= 0) & (x < hair_z.shape[1]) & (y >= 0) & (y < hair_z.shape[0])
            x = np.clip(x, 0, hair_z.shape[1] - 1)
            y = np.clip(y, 0, hair_z.shape[0] - 1)
            facing = np.maximum(0, normal @ camera["toward_camera"])
            hz = hair_z[y, x]
            depth = q @ camera["toward_camera"]
            weight = (
                inside
                * np.where(
                    np.isfinite(hz) & (depth > head_z[y, x] - 0.004),
                    np.exp(-(((depth - hz) / 0.014) ** 2)),
                    0,
                )
                * facing**2
            )
            vec = np.column_stack(
                [
                    map_coordinates(
                        gaussian_filter(a, 3.0), yx, order=1, mode="nearest"
                    )
                    for a in axial.transpose(2, 0, 1)
                ]
            )
            theta = 0.5 * np.arctan2(vec[:, 1], vec[:, 0])
            plane = (
                -np.sin(theta)[:, None] * basis[0] + np.cos(theta)[:, None] * basis[1]
            )
            observed = unit(np.cross(plane, normal))
            observed *= np.where((observed * flow).sum(1) < 0, -1, 1)[:, None]
            w = weight * np.linalg.norm(vec, axis=1)
            accum += observed * w[:, None]
            total += w
        observed = unit(accum)
        mix = 0.80 * (1 - np.exp(-3 * total))
        flow = unit(flow * (1 - mix[:, None]) + observed * mix[:, None])
        flow = unit(flow - n * (flow * n).sum(1, keepdims=True))
        self.flow = np.stack(
            [
                gaussian_filter(a.reshape(self.shape), 1.5, mode=("nearest", "wrap"))
                for a in flow.T
            ],
            axis=-1,
        )

    def coordinates(self, directions):
        return np.stack(
            (
                np.arccos(np.clip(directions[..., 2], -1, 1))
                * (self.shape[0] - 1)
                / np.pi,
                (np.arctan2(directions[..., 1], directions[..., 0]) + np.pi)
                * self.shape[1]
                / (2 * np.pi)
                % self.shape[1],
            )
        )

    def sample(self, field, dirs):
        xy = self.coordinates(dirs)
        # The longitude endpoint repeats column zero; latitude stops at the poles.
        return map_coordinates(
            np.concatenate([field, field[:, :1]], axis=1), xy, order=1, mode="nearest"
        )

    def set_follicles(self, fol):
        from .projection import Mesh

        dirs = unit(fol.p - self.center)
        shell = self.center + dirs * self.sample(self.radius, dirs)[:, None]
        d, ids = self.tree.query(shell)
        self.family = self.parents[ids]
        self.roots = {}
        self.skin = Mesh(fol.v, fol.tri)
        depth = self.outer_skin(dirs)
        visible = np.linalg.norm(fol.p - self.center, axis=1) >= depth - 0.00025
        visible &= (fol.n * dirs).sum(1) > 0.18
        self.eligible = np.flatnonzero(visible & (fol.density > 0.15))
        self.skin_dirs = cKDTree(dirs[self.eligible])
        for i in np.unique(self.parents):
            candidates = np.flatnonzero((self.family == i) & (fol.density > 0.15))
            if len(candidates) < 30:
                stations = self.tree.data[self.parents == i]
                _, near = fol.tree.query(stations, k=32)
                candidates = np.unique(near)
            self.roots[i] = candidates

    def outer_skin(self, directions):
        from ..skin_transfer import cast

        d = directions.reshape(-1, 3)
        start = self.sample(self.radius, d) + 0.008
        hit, _, depth = cast(self.skin.scene, self.center + d * start[:, None], -d)
        return np.where(hit >= 0, start - depth, 0).reshape(directions.shape[:-1])

    def visible_overrun(self, path):
        """Distance outside photographed hair for points in front of native skin."""
        from .projection import project

        p = path.reshape(-1, 3)
        overrun = np.zeros(len(p))
        for camera, _, _, signed, _, _, box, head_depth in self.views:
            xy = np.rint(project(camera, p)).astype(int)
            x, y = np.clip(xy, 0, np.array(signed.shape[::-1]) - 1).T
            a, b = np.clip(xy - box[:2], 0, np.array(head_depth.shape[::-1]) - 1).T
            visible = (p @ camera["toward_camera"]) >= head_depth[b, a] - 0.001
            overrun = np.maximum(overrun, np.where(visible, -signed[y, x], 0))
        return overrun.reshape(path.shape[:-1])

    def bundle(self, lock, layout, counts, fol, k, rng, guide):
        from .synthesis import ease, metadata

        n = sum(counts)
        family = np.repeat(np.arange(len(counts)), counts)
        rng.shuffle(family)
        pool = self.roots[lock["lock_id"]]
        weight = np.maximum(0.01, fol.density[pool])
        ids = rng.choice(pool, n, p=weight / weight.sum())
        anchor = fol.p[ids]
        # Capillary groups gather neighbouring shafts around the same middle
        # station. Leave an independent population between damp ribbons.
        centers = anchor[rng.choice(n, max(1, n // 11), replace=False)]
        distance, nearest = cKDTree(centers).query(anchor)
        gathered = (distance < 0.006) & (rng.random(n) < 0.67)
        anchor = anchor + (centers[nearest] - anchor) * gathered[:, None] * rng.uniform(
            0.62, 0.86, (n, 1)
        )
        middle = unit(anchor - self.center)
        stations = np.asarray(lock["points_m"])
        length = (
            np.clip(arc(stations)[-1], 0.065, 0.18)
            * rng.uniform(0.75, 1.20, len(layout))[family]
        )
        length *= 1 - rng.uniform(0.15, 0.35, len(layout))[family] * rng.random(n)
        # Millimetric long waves share a phase locally; neighbouring fibers
        # have different radii and tips without turning into isolated ropes.
        phase = 70 * anchor[:, 0] + 110 * anchor[:, 1] + 35 * anchor[:, 2]
        phase += rng.uniform(-np.pi, np.pi, len(centers))[nearest] * gathered
        fly = np.zeros(n, bool) if guide else rng.random(n) < 0.052
        lift = (0.005 + 0.016 * rng.beta(1.2, 2.8, n)) * fly
        under = rng.uniform(0.0007, 0.009, n)
        # Place the middle of the coat on the measured shell and trace upstream
        # for the follicle. Root-only sampling leaves a bare spot wherever
        # streams diverge at a whorl, regardless of how many roots are sampled.
        mid = k // 3
        ds = length / (k - 1)
        path = np.empty((n, k, 3))
        path[:, mid] = (
            self.center + middle * (self.sample(self.radius, middle) - under)[:, None]
        )
        for sign, stop in ((-1, -1), (1, k)):
            d = middle.copy()
            prev = None
            limit = np.ones(n)
            limit_radius = self.sample(self.radius, d)
            for j in range(mid + sign, stop, sign):
                u = j / (k - 1)
                tgt = unit(
                    np.column_stack(
                        [self.sample(a, d) for a in self.flow.transpose(2, 0, 1)]
                    )
                )
                if prev is not None:
                    # Axial photo measurements cannot tell which end is the root.
                    # Parallel transport the last heading through a change of sign.
                    tgt *= np.where((tgt * prev).sum(1) < 0, -1, 1)[:, None]
                    tgt = unit(0.63 * tgt + 0.37 * prev)
                cross = unit(np.cross(d, tgt))
                tangent = unit(
                    tgt
                    + cross
                    * (0.20 * np.sin(phase + u * length * 2 * np.pi / 0.14))[:, None]
                )
                r = self.sample(self.radius, d)
                d = unit(d + tangent * (sign * ds / np.maximum(r, 0.02))[:, None])
                target_radius = self.sample(self.radius, d)
                limit = np.minimum(
                    limit, np.clip((self.sample(self.margin, d) + 1) / 3, 0, 1)
                )
                limit_radius += np.clip(
                    target_radius - limit_radius, -ds * 0.75, ds * 0.75
                )
                radius = limit_radius - under
                shell = self.center + d * radius[:, None]
                if prev is not None:
                    prior = path[:, j - sign]
                    incoming = unit(prior - path[:, j - 2 * sign])
                    free = prior + incoming * ds[:, None]
                    shell = limit[:, None] * shell + (1 - limit[:, None]) * free
                path[:, j] = shell
                prev = tangent
        _, nearest = self.skin_dirs.query(unit(path[:, 0] - self.center))
        roots = self.eligible[nearest]
        att = fol.jitter(roots, rng)
        path += (att[3] - path[:, 0])[:, None, :] * (
            1 - ease(np.linspace(0, 1, k) / 0.39)
        )[None, :, None]
        path[:, 0] = att[3]
        # At a nape or ear silhouette a hanging shaft leaves the radial chart.
        # Terminate continuously at the photo envelope and redistribute its
        # stations over the surviving arc, so the exported tip keeps its taper.
        excess = self.visible_overrun(path)
        threshold = (rng.uniform(0.001, 0.0045, n) + 0.55 * lift)[:, None]
        theta = self.coordinates(unit(path - self.center))[1]
        hem = np.interp(theta, np.arange(len(self.hem)), self.hem, period=len(self.hem))
        outside = (excess > threshold) | (
            path[:, :, 2] < hem + rng.uniform(-0.003, 0.004, n)[:, None]
        )
        outside[:, :2] = False
        first = np.where(outside.any(1), outside.argmax(1), k - 1)
        terminal = np.maximum(1.5, first - rng.uniform(0.0, 1.3, n))
        t = terminal[:, None] * np.linspace(0, 1, k)
        i = t.astype(int).clip(0, k - 2)
        frac = (t - i)[:, :, None]
        row = np.arange(n)[:, None]
        path = path[row, i] * (1 - frac) + path[row, i + 1] * frac
        # A concave pinna or a scan seam may put an otherwise smooth path
        # underneath the true skin. Seat the entire shaft on the *outer* layer.
        # Querying the nearest triangle alone can choose the interior ear wall.
        radial = unit(path - self.center)
        rr = np.linalg.norm(path - self.center, axis=2)
        margin = 0.0018 * np.minimum(1, np.arange(k) / 2)
        needed = np.clip(self.outer_skin(radial) + margin - rr, 0, 0.006)
        from scipy.ndimage import maximum_filter1d, gaussian_filter1d

        smooth = gaussian_filter1d(maximum_filter1d(needed, 3, axis=1), 1.0, axis=1)
        path += radial * np.maximum(needed, smooth)[:, :, None]
        path[:, 0] = att[3]
        # One long outer ribbon per measured lock retains the sculpted crown
        # lift and asymmetric forelock outside the continuous underlying coat.
        # Use a parallel-transported frame instead of independently rotating
        # each cross-section around a near-radial tangent.
        selected = np.flatnonzero(family == 0)
        if len(selected):
            ribbon, bound = guide_ribbon(
                stations,
                lock,
                fol,
                len(selected),
                k,
                rng,
                np.zeros(len(selected), bool),
            )
            path[selected] = ribbon
            for values, chosen in zip(att, bound, strict=True):
                values[selected] = chosen
        leader, wet, fly = capillary_groups(path, family, int(fly.sum()), rng)
        if guide:
            wet[:] = False
        u = np.linspace(0, 1, k)
        taper = 1 - rng.uniform(0.02, 0.15, n)
        at = u[None, :] * taper[:, None] * (k - 1)
        j = np.minimum(at.astype(int), k - 2)
        frac = (at - j)[:, :, None]
        parent = (
            path[leader[:, None], j] * (1 - frac) + path[leader[:, None], j + 1] * frac
        )
        strength = np.where(fly, 0.985, 0.88) * wet
        path += (parent - path) * (strength[:, None] * ease((u - 0.05) / 0.42))[
            :, :, None
        ]
        free = np.flatnonzero(fly)
        if len(free):
            # An escaping filament must leave the *outer* surface; raising a
            # strand inside a dense ribbon by its depth produces no visible wisp.
            # Work transversely to the measured path, preserving the root.
            line = path[leader[free]]
            outward = unit(line - self.center)
            tangent = unit(np.gradient(line, axis=1))
            sideways = unit(np.cross(tangent, outward))
            u = np.linspace(0, 1, k)
            arch = ease((u - 0.19) / 0.64) * np.sin(np.pi * (0.10 + 0.73 * u))
            gap = self.sample(self.radius, outward.reshape(-1, 3)).reshape(
                len(free), k
            ) - np.linalg.norm(line - self.center, axis=2)
            lift = (0.004 + 0.013 * rng.beta(1.4, 2.4, n))[leader] * fly
            throw = np.clip(gap, 0, 0.006) + lift[free, None]
            path[free] += outward * (throw * arch)[:, :, None]
            path[free] += (
                sideways
                * (
                    0.55
                    * lift[free, None]
                    * np.sin(phase[leader[free], None] + 4 * u)
                    * arch
                )[:, :, None]
            )
        out = metadata(path, att, 1, lock["lock_id"], family, fly, rng)
        out["_micro_wisp"] = np.where(fly, leader, -1).astype("i4")
        out["_escape_m"] = lift.astype("f4")
        return out


def capillary_groups(paths, family, escapes, rng):
    """Wet neighbours share a lengthwise trajectory and keep their own follicles."""
    n, stations = paths.shape[:2]
    descriptor = paths[:, [stations // 4, stations // 2, -1]].reshape(n, -1)
    leader = np.arange(n)
    for label in np.unique(family):
        members = np.flatnonzero(family == label)
        cores = rng.choice(members, max(1, len(members) // 12), replace=False)
        _, nearest = cKDTree(descriptor[cores]).query(descriptor[members])
        leader[members] = cores[nearest]
    wet = rng.random(n) < 0.73
    fly = np.zeros(n, bool)
    remaining = escapes
    for core in rng.permutation(np.unique(leader)):
        if remaining <= 0:
            break
        group = np.flatnonzero(leader == core)
        distance = np.linalg.norm(descriptor[group] - descriptor[core], axis=1)
        take = min(remaining, len(group), rng.integers(5, 13))
        fly[group[np.argsort(distance)[:take]]] = True
        remaining -= take
    return leader, wet | fly, fly


def guide_ribbon(stations, lock, fol, count, k, rng, escape):
    """Feather one macro ribbon around a source wire without a twisting frame."""
    from scipy.interpolate import PchipInterpolator
    from .synthesis import ease

    distance = arc(stations)
    u = distance / distance[-1]
    tangent = unit(np.gradient(stations, axis=0))
    lateral = np.empty_like(tangent)
    preferred = np.eye(3)[np.abs(tangent[0]).argmin()]
    lateral[0] = unit(np.cross(tangent[0], preferred))
    for i in range(1, len(stations)):
        lateral[i] = unit(
            lateral[i - 1] - tangent[i] * np.dot(lateral[i - 1], tangent[i])
        )
    second = unit(np.cross(tangent, lateral))
    t = np.linspace(0, 1, k)
    lateral_seed = rng.uniform(-1, 1, (count, 1))
    end = 1 - abs(lateral_seed) * rng.uniform(0.15, 0.35, (count, 1))
    s = t * end
    line = PchipInterpolator(u, stations)(s)
    a = PchipInterpolator(u, lateral)(s)
    b = PchipInterpolator(u, second)(s)
    w = np.clip(np.interp(s, u, lock["width_mm"]) * 0.00027, 0.00045, 0.006)
    spread = (0.8 + 0.20 * np.cos(t * np.pi)) * (1 - 0.75 * ease((t - 0.72) / 0.28))
    line += (
        a * lateral_seed[:, :, None] + b * rng.uniform(-0.40, 0.40, (count, 1, 1))
    ) * (w * spread)[:, :, None]
    line += (
        b
        * (escape[:, None] * rng.uniform(0.003, 0.010, (count, 1)) * np.sin(np.pi * t))[
            :, :, None
        ]
    )
    root = fol.jitter(fol.local(lock, count, rng), rng)
    line += (root[3] - line[:, 0])[:, None, :] * (1 - ease(t / 0.30))[None, :, None]
    line[:, 0] = root[3]
    return line, root
