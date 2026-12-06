"""Register strand roots to native scalp triangles and transport their rest frames."""

import argparse
import json
from pathlib import Path

import numpy as np

GROUPS = ("HairMain", "BabyHairFront", "BabyHairBack", "Guides")


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.0e-15)


def triangle_feet(points, triangles):
    """Closest point and barycentrics, including obtuse triangles and edge regions."""
    a, b, c = triangles.transpose(1, 0, 2)
    e, f, q = b - a, c - a, points - a
    dot = lambda u, v: np.einsum("ij,ij->i", u, v)
    ee, ef, ff, qe, qf = dot(e, e), dot(e, f), dot(f, f), dot(q, e), dot(q, f)
    den = np.maximum(ee * ff - ef * ef, 1.0e-32)
    u, v = (qe * ff - qf * ef) / den, (qf * ee - qe * ef) / den
    bary = np.stack((1 - u - v, u, v), axis=1)
    outside = (bary < 0).any(1)
    nearest = np.einsum("ij,ijk->ik", bary, triangles)
    if outside.any():
        p = points[outside]
        t = triangles[outside]
        ends = np.roll(t, -1, axis=1) - t
        ratios = np.clip(
            np.sum((p[:, None] - t) * ends, axis=2)
            / np.maximum(np.sum(ends * ends, axis=2), 1.0e-30),
            0,
            1,
        )
        feet = t + ratios[:, :, None] * ends
        side = np.argmin(np.sum((feet - p[:, None]) ** 2, axis=2), axis=1)
        rows = np.arange(len(side))
        r = ratios[rows, side]
        weights = np.zeros_like(t[:, :, 0])
        weights[rows, side] = 1 - r
        weights[rows, (side + 1) % 3] = r
        nearest[outside] = feet[rows, side]
        bary[outside] = weights
    return nearest, bary


class Surface:
    """Exact nearest-triangle queries using centroid bounds partitioned by triangle size."""

    def __init__(self, vertices, triangles):
        from scipy.spatial import cKDTree

        self.vertices = np.asarray(vertices, dtype=float)
        self.faces = np.asarray(triangles, dtype=int)
        self.t = self.vertices[self.faces]
        self.centers = self.t.mean(axis=1)
        cross = np.cross(self.t[:, 1] - self.t[:, 0], self.t[:, 2] - self.t[:, 0])
        self.normals = unit(cross)
        valid = np.flatnonzero(np.linalg.norm(cross, axis=1) > 1e-14)
        self.ids = valid
        self.tree = cKDTree(self.centers[valid])
        radii = np.linalg.norm(self.t - self.centers[:, None], axis=2).max(1)
        sizes = np.floor(np.log2(np.maximum(1e-12, radii[valid]))).astype(int)
        self.buckets = []
        for power in np.unique(sizes):
            ids = valid[sizes == power]
            self.buckets.append(
                (ids, cKDTree(self.centers[ids]), float(radii[ids].max()))
            )

    def nearest(self, points):
        points = np.asarray(points, dtype=float)
        ids = self.ids[self.tree.query(points)[1]]
        feet, bary = triangle_feet(points, self.t[ids])
        best = np.linalg.norm(points - feet, axis=1)
        for members, tree, radius in self.buckets:
            # Bounding spheres rule out every triangle incapable of improving the current foot.
            for start in range(0, len(points), 1024):
                stop = min(start + 1024, len(points))
                cand = tree.query_ball_point(
                    points[start:stop], best[start:stop] + radius + 1e-12
                )
                counts = np.fromiter(map(len, cand), dtype=int, count=len(cand))
                if not counts.sum():
                    continue
                rows = np.repeat(np.arange(start, stop), counts)
                face = members[np.concatenate([i for i in cand if len(i)]).astype(int)]
                pt, wt = triangle_feet(points[rows], self.t[face])
                dist = np.linalg.norm(pt - points[rows], axis=1)
                order = np.lexsort((face, dist, rows))
                win = order[np.r_[True, np.diff(rows[order]) != 0]]
                win = win[dist[win] < best[rows[win]]]
                select = rows[win]
                ids[select], feet[select], bary[select], best[select] = (
                    face[win],
                    pt[win],
                    wt[win],
                    dist[win],
                )
        return ids, feet, bary


def frame(tri):
    tangent = unit(tri[:, 1] - tri[:, 0])
    normal = unit(np.cross(tangent, tri[:, 2] - tri[:, 0]))
    return np.stack((tangent, np.cross(normal, tangent), normal), axis=1)


def rooted(vertices, triangles, host, bind):
    t = vertices[triangles[host]]
    return (
        t[:, 0]
        + (t[:, 1] - t[:, 0]) * bind[:, 0, None]
        + (t[:, 2] - t[:, 0]) * bind[:, 1, None]
        + unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])) * bind[:, 2, None]
    )


def transport(points, host, bind, rest, posed, triangles):
    """Rotate shaft offsets with the deformed triangle, anchoring the root by its affine binding."""
    indices = triangles[host]
    r, d = frame(rest[indices]), frame(posed[indices])
    rotation = r.transpose(0, 2, 1) @ d
    return (
        rooted(posed, triangles, host, bind)[:, None]
        + (points - points[:, :1]) @ rotation
    ).astype("f4")


def contacts(points, vertices, triangles):
    """Intersect finite shaft segments with the complete LOD0 head including the pinnae."""
    from .skin_transfer import EmbreeScene, TriangleMesh, cast

    scene = EmbreeScene()
    handle = TriangleMesh(
        scene,
        np.ascontiguousarray(vertices, "f4"),
        np.ascontiguousarray(triangles, "i4"),
    )
    delta = np.diff(points, axis=1)
    size = np.linalg.norm(delta, axis=-1)
    direction = unit(delta)
    hits = np.zeros(size.shape, dtype=bool)
    for i in range(0, len(points), 2048):
        part = slice(i, i + 2048)
        d = direction[part].reshape(-1, 3)
        origin = points[part, :-1].reshape(-1, 3) + d * 0.000001
        ids, _, dist = cast(scene, origin, d)
        hits[part] = ((ids >= 0) & (dist < size[part].ravel() - 0.000001)).reshape(
            hits[part].shape
        )
    del handle
    return hits


def bind_groups(
    groups,
    rest,
    seed=715,
    correction_limit=0.006,
    *,
    names=GROUPS,
    radius_bounds_um=None,
):
    v, t, uv = rest["xyz"], rest["triangles"], rest["uv"]
    surf = Surface(v, t)
    rng = np.random.default_rng(seed)
    out, report = {}, {}
    for name in names:
        p = np.asarray(groups[name], "f4").copy()
        if (
            p.ndim != 3
            or p.shape[2] != 3
            or p.shape[1] < 2
            or not len(p)
            or not np.isfinite(p).all()
        ):
            raise ValueError("Invalid strand samples in " + name)
        host, feet, bar = surf.nearest(p[:, 0])
        delta = feet - p[:, 0]
        # A remote mesh or unit mismatch should be fixed at grooming/registration time.
        if np.max(np.linalg.norm(delta, axis=1)) > correction_limit:
            raise ValueError(
                f"{name} root displacement exceeds fitted volume allowance: {np.linalg.norm(delta, axis=1).max() * 1000:.3f} mm"
            )
        fade = np.maximum(0, 1 - np.linspace(0, 1, p.shape[1]) * 3) ** 2
        p += delta[:, None] * fade[None, :, None]
        radius = groups.get(name + "_radius")
        if radius is None:
            roots = (
                rng.uniform(30e-6, 55e-6, len(p))
                if name in ("HairMain", "Guides")
                else rng.uniform(30e-6, 37e-6, len(p))
            )
            radius = roots[:, None] * (
                0.045 + 0.955 * (1 - np.linspace(0, 1, p.shape[1])) ** 0.71
            )
        radius = np.asarray(radius, "f4")
        if (
            radius.shape != p.shape[:2]
            or not np.isfinite(radius).all()
            or radius.min() <= 0
        ):
            raise ValueError(name + " invalid radius")
        # Match the requested physical fibre range, preserving the measured relative taper.
        low, high = (radius_bounds_um or {}).get(name, (30, 55))
        if not 0 < low <= high:
            raise ValueError("Expected positive ordered radius bounds")
        radius = np.minimum.accumulate(
            radius / np.maximum(radius[:, :1], 1e-12), axis=1
        ) * np.clip(radius[:, :1], low * 1e-6, high * 1e-6)
        bind = np.c_[bar[:, 1:], np.zeros(len(p))].astype("f4")
        out[name] = p
        out[name + "_host"] = host.astype("u4")
        out[name + "_bind"] = bind
        out[name + "_uv"] = np.einsum("ij,ijk->ik", bar, uv[host]).astype("f4")
        out[name + "_radius"] = radius.astype("f4")
        out[name + "_silver"] = np.asarray(
            groups.get(name + "_silver", rng.random(len(p)) < 0.008), bool
        )
        diff = np.linalg.norm(p[:, 0] - rooted(v, t, host, bind), axis=1)
        hits = contacts(p, v, t)
        report[name] = {
            "curves": len(p),
            "points": p.shape[1],
            "root_max_mm": float(diff.max() * 1000),
            "registration_max_mm": float(np.linalg.norm(delta, axis=1).max() * 1000),
            "shaft_triangle_crossings": int(hits.sum()),
            "crossing_strands": int(hits.any(1).sum()),
        }
    return out, report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rest", type=Path)
    ap.add_argument("arm", type=Path)
    args = ap.parse_args()
    with np.load(args.arm / "groups.npz") as data, np.load(args.rest) as rest:
        bound, report = bind_groups(data, rest)
    np.savez(args.arm / "bound.npz", **bound)
    (args.arm / "binding.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
