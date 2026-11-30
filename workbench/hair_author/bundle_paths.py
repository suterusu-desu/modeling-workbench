"""Photo-constrained, measured transverse routing of damp sub-bundles."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ..strand_binding import triangle_feet, unit
from ..strand_clearance import Probe
from .envelopes import directions
from .geometry import fit_views
from .lock_profiles import contour
from .projection import Mesh, crop_box, project, read_json


class BundleSupport:
    def __init__(self, folder, rest, locks, volume, labels):
        self.views = []
        self.visible_area = np.zeros(int(labels.max()) + 1)
        original = Mesh(*volume)
        cams = read_json(folder / "cameras.json")
        head = Mesh(rest["xyz"], rest["triangles"])
        for name in fit_views(folder):
            cam = cams[name]
            p = np.asarray(cam["projection"])[:, :3]
            scale = np.linalg.norm(p[0])
            mask = np.asarray(Image.open(folder / "refs" / (name + "_mask.png"))) > 127
            signed = (
                distance_transform_edt(mask) - distance_transform_edt(~mask)
            ).astype("f4") / scale
            # A damp hairline follows the photographic envelope, including interior forehead.
            sm = cv2.GaussianBlur(signed, (0, 0), max(1.2, scale * 0.0014))
            dy, dx = np.gradient(sm)
            box = crop_box(cam, head.xyz, margin=0.12)
            _, z = head.raster(cam, box)
            ids, source_z = original.raster(cam, box)
            x0, y0, x1, y1 = box
            inside = (ids >= 0) & (source_z >= z) & mask[y0:y1, x0:x1]
            source_ids = labels[ids[inside]]
            self.visible_area += (
                np.bincount(
                    source_ids[source_ids >= 0], minlength=len(self.visible_area)
                )
                / scale**2
            )
            self.views.append((cam, p, scale, sm, dx, dy, box, z))
        v, tri = volume
        centers = v[tri].mean(1)
        # A coincident sculpted scan can pass inside the signed native ear and scalp.
        # Carry true signed-host clearance through the physical contour intersection.
        probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
        signed = np.empty(len(v), "f4")
        for start in range(0, len(v), 100_000):
            pv = v[start : start + 100_000]
            host = probe.query(head.xyz, head.tri, pv[:, None])[:, 0]
            ht = head.xyz[head.tri[host]]
            feet, _ = triangle_feet(pv, ht)
            normal = unit(np.cross(ht[:, 1] - ht[:, 0], ht[:, 2] - ht[:, 0]))
            signed[start : start + len(pv)] = np.sum((pv - feet) * normal, axis=1)
        qualified_vertices = np.column_stack((v, signed))
        order = np.argsort(labels)
        sorted_labels = labels[order]
        self.patches = {}
        patches = {int(l["lock_id"]) for l in locks} | {
            int(k) for l in locks for k in l.get("section_patch", ())
        }
        for pid in patches:
            lo, hi = np.searchsorted(sorted_labels, [pid, pid + 1])
            if hi - lo > 3:
                ids = order[lo:hi]
                self.patches[pid] = (centers[ids], qualified_vertices[tri[ids]])

    def interior(self, points, lateral, radial, width, thickness):
        """Move a section's dense core inside the photographed hairline, in its own plane."""
        shift = np.zeros_like(points)
        border = np.zeros(len(points))
        for cam, p, scale, sdf, dx, dy, box, z in self.views:
            xy = project(cam, points)
            q = np.rint(xy - box[:2]).astype(int)
            q = np.clip(q, 0, np.array(z.shape[::-1]) - 1)
            depth = points @ cam["toward_camera"]
            skin = z[q[:, 1], q[:, 0]]
            visible = np.isfinite(skin) & (depth >= skin - 0.0015)

            def sample(img, coords=xy[:, ::-1].T):
                return map_coordinates(img, coords, order=1, mode="nearest")

            signed = sample(sdf)
            grad = unit(np.column_stack((sample(dx), sample(dy))) @ (p / scale))
            la = (grad * lateral).sum(1)
            lb = (grad * radial).sum(1)
            # Transverse support distance in the gradient direction of the photo boundary.
            radius = np.sqrt((width * la) ** 2 + (thickness * lb) ** 2)
            weight = visible * np.clip(
                1 - signed / np.maximum(0.004, 1.25 * radius), 0, 1
            )
            border = np.maximum(border, weight)
            dist = np.minimum(
                0.82 * radius, np.maximum(0, 0.86 * radius + 0.00045 - signed)
            )
            shift += (
                weight[:, None]
                * dist[:, None]
                * unit(la[:, None] * lateral + lb[:, None] * radial)
            )
        return gaussian_filter1d(shift, 1, axis=0, mode="nearest"), gaussian_filter1d(
            border, 1, mode="nearest"
        )

    def sections(self, lock, center, seed):
        """Track the source patch's local cross-sectional lobes from root to tip."""
        p = np.asarray(lock["points_m"])
        lateral, radial = directions(p, center)
        angle = np.asarray(lock["twist_rad"])
        a = lateral * np.cos(angle[:, None]) + radial * np.sin(angle[:, None])
        b = -lateral * np.sin(angle[:, None]) + radial * np.cos(angle[:, None])
        half = np.column_stack((lock["width_mm"], lock["thickness_mm"])) * 0.0005
        half *= np.asarray(lock.get("profile_clearance_scale", np.ones(len(p))))[
            :, None
        ]
        seeds = seed[:, :2]
        c = len(seeds)
        tracks = half[:, None, :] * seeds[None]
        if lock["role"] == "hero_wisp":
            return tracks, np.zeros_like(p), np.zeros(len(p))
        tangent = unit(np.gradient(p, axis=0))
        patches = lock.get("section_patch", [lock["lock_id"]] * len(p))
        station_cache = {}
        station_tree = cKDTree(p)
        measured = np.zeros(len(p), bool)
        for j, pid in enumerate(patches):
            if pid not in self.patches or j == 0:
                continue
            centers, triangles = self.patches[pid]
            if pid not in station_cache:
                station_cache[pid] = station_tree.query(centers)[1]
            # A transverse plane can also cut a remote returning limb. Keep only
            # the source faces closest to this portion of the *same* macro wire.
            nearby = abs(station_cache[pid] - j) <= 2
            local = triangles[nearby]
            if not len(local):
                continue
            cross = contour(local, (local[:, :, :3] - p[j]) @ tangent[j], 0.0)
            if cross is None or len(cross) < c:
                continue
            if cross.shape[1] == 4:
                cross = cross[cross[:, 3] > 0.00125, :3]
            offset = cross - p[j]
            reach = max(0.021, np.max(half[max(0, j - 2) : j + 3]) * 1.75)
            offset = offset[np.linalg.norm(offset, axis=1) <= reach]
            if len(offset) < c:
                continue
            sample = np.column_stack((offset @ a[j], offset @ b[j]))
            lo, hi = np.quantile(sample, [0.018, 0.982], axis=0)
            sample = np.clip(sample, lo, hi)
            # Only initialization is normalized. Centres remain measured offsets
            # in metres; a small piece of nearby mesh can never inflate to a full ribbon.
            midpoint = (hi + lo) * 0.5
            coords = midpoint + seeds * (hi - lo) * 0.5
            for _ in range(5):
                ids = np.square(sample[:, None] - coords).sum(2).argmin(1)
                for n in range(c):
                    if np.any(ids == n):
                        coords[n] = np.mean(sample[ids == n], axis=0)
            # A mean of two admissible points can fall inside a concave pinna.
            # Track the nearest actually observed contour sample to each centroid.
            coords = sample[cKDTree(sample).query(coords)[1]]
            prior = tracks[j - 1] if measured[j - 1] else tracks[j]
            rows, cols = linear_sum_assignment(
                np.square(prior[:, None] - coords).sum(2)
            )
            tracks[j, rows] = coords[cols]
            measured[j] = True
        # Preserve the sampled anatomical wire where the true source has no
        # corresponding transverse cut, e.g. the hidden proximal extension.
        tracks = gaussian_filter1d(tracks, 1.0, axis=0, mode="nearest")
        tracks[0] = 0
        shift, border = self.interior(p, a, b, half[:, 0], half[:, 1])
        return tracks, shift, border
